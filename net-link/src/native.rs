//! The native platform half: a tokio runtime OWNED by the session, direct LAN
//! addressing + mDNS discovery, plus the n0 defaults — relay on, pkarr publish/DNS
//! lookup — so a BROWSER peer can dial us by bare join code through the relay
//! (rl#412 cross-play). One posture, not an opt-in fork: LAN pairs still converge on
//! direct paths (mDNS hands out direct addrs and QUIC prefers them once holepunched);
//! the relay is the fallback lane browsers require. A session still binds instantly —
//! relay home + pkarr publish are background tasks — and solo play binds nothing.

use std::time::Duration;

use anyhow::{Context, Result};
use iroh::Endpoint;
use iroh::endpoint::presets;
use iroh_mdns_address_lookup::{DiscoveryEvent, MdnsAddressLookup};
use n0_future::StreamExt;
use tokio::sync::mpsc;

use crate::{Discovery, Links, Session, locked, spawn_router, transport_config, wire_connection};

static SERVICE_NAME: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn service_name() -> &'static str {
    SERVICE_NAME.get_or_init(|| "bddap-rl-game".to_string())
}

/// Confine this process's mDNS discovery to a service name of its own, so real-network
/// tests running in concurrent processes on one machine — or a game in its lobby
/// there — never join each other's rosters. Takes effect only before the first session.
pub fn confine_discovery_to_process() {
    let _ = SERVICE_NAME.set(format!("rl-{}", std::process::id()));
}

const ADDR_WAIT: Duration = Duration::from_secs(10);

const PUBLISH_SETTLE: Duration = Duration::from_millis(300);

/// The native platform state a [`Session`] carries: the owned runtime every link task
/// runs on, the accept router, and the mDNS auto-dial task.
pub(crate) struct Guts {
    _router: iroh::protocol::Router,
    discovery: Option<tokio::task::JoinHandle<()>>,
    rt: tokio::runtime::Runtime,
}

impl Guts {
    /// The platform executor: dial futures and their link tasks run here.
    pub(crate) fn spawn<F>(&self, fut: F)
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        self.rt.spawn(fut);
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(task) = &self.guts.discovery {
            task.abort();
        }
        // Idempotent with an explicit `close` — the graceful paths close first; this
        // guarantees the endpoint never drops unclosed (iroh logs that at ERROR) even on
        // early-exit paths.
        self.guts.rt.block_on(self.endpoint.close());
    }
}

impl Session {
    /// Graceful teardown of the endpoint — every pre-round exit path ends through here
    /// (`Drop` backstops the paths that never call it).
    pub fn close(&self) {
        self.guts.rt.block_on(self.endpoint.close());
    }
}

/// The native face of [`crate::bind_session`]: the bind is sync here (a runtime we
/// own, local socket ops), so the pending resolves on its first poll.
pub(crate) struct Pending(Option<Result<Session>>);

pub(crate) fn begin_bind(mode: Discovery) -> Pending {
    Pending(Some(start(mode)))
}

impl Pending {
    pub(crate) fn poll(&mut self) -> Option<Result<Session>> {
        self.0.take()
    }
}

pub fn start_session() -> Result<Session> {
    start(Discovery::Lobby)
}

fn start(mode: Discovery) -> Result<Session> {
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    let (endpoint, mdns) = rt.block_on(bind_endpoint(mode))?;
    Ok(crate::assemble(endpoint, move |endpoint, inbox, links| {
        let guard = rt.enter();
        let router = spawn_router(endpoint, inbox.clone(), links.clone());
        let discovery = (mode == Discovery::Lobby)
            .then(|| tokio::spawn(discovery_task(mdns, endpoint.clone(), inbox, links)));
        drop(guard);
        Guts {
            _router: router,
            discovery,
            rt,
        }
    }))
}

/// mDNS auto-dial: connect to every discovered game peer, lower endpoint id dialing —
/// a rule both sides compute identically, so exactly one of a pair dials.
async fn discovery_task(
    mdns: MdnsAddressLookup,
    endpoint: Endpoint,
    inbox: mpsc::Sender<crate::FromPeer>,
    links: Links,
) {
    let my_id = endpoint.id();
    let mut events = mdns.subscribe().await;
    while let Some(ev) = events.next().await {
        if let DiscoveryEvent::Discovered { endpoint_info, .. } = ev {
            let peer = endpoint_info.endpoint_id;
            if peer == my_id {
                continue;
            }
            if my_id.as_bytes() >= peer.as_bytes() {
                continue;
            }
            if locked(&links).contains_key(&peer) {
                continue;
            }
            match endpoint.connect(peer, crate::ALPN).await {
                Ok(conn) => {
                    if let Err(e) =
                        wire_connection(my_id, conn, inbox.clone(), links.clone(), true).await
                    {
                        tracing::warn!(%peer, "dialing peer failed: {e:#}");
                    }
                }
                Err(e) => tracing::warn!(%peer, "connect to discovered peer failed: {e:#}"),
            }
        }
    }
}

async fn bind_endpoint(mode: Discovery) -> Result<(Endpoint, MdnsAddressLookup)> {
    let endpoint = Endpoint::builder(presets::N0)
        .transport_config(transport_config())
        .bind()
        .await
        .context("binding iroh endpoint")?;
    let mdns = MdnsAddressLookup::builder()
        .advertise(mode == Discovery::Lobby)
        .service_name(service_name())
        .build(endpoint.id())
        .context("starting mDNS discovery")?;
    endpoint
        .address_lookup()
        .context("endpoint has no address lookup registry")?
        .add(mdns.clone());

    if mode == Discovery::LookupOnly {
        return Ok((endpoint, mdns));
    }

    // Publish our LAN address once a direct addr exists — in the background, so "is
    // networking up?" is a discovery property, never a boot gate: a session binds
    // instantly and solo play needs no network at all. Peers can't mDNS-find us until
    // this lands, which is exactly discovery's own timeline.
    let ep = endpoint.clone();
    tokio::spawn(async move {
        if let Err(e) = publish_lan_addr(&ep).await {
            tracing::warn!("LAN address publish failed (undiscoverable until retry): {e:#}");
        }
    });
    Ok((endpoint, mdns))
}

/// Wait for a direct addr, then publish the service name for mDNS browsers.
async fn publish_lan_addr(endpoint: &Endpoint) -> Result<()> {
    wait_for_direct_addr(endpoint).await?;
    tokio::time::sleep(PUBLISH_SETTLE).await;
    let ud = iroh::endpoint_info::UserData::try_from(service_name().to_string())
        .context("building discovery user data")?;
    endpoint.set_user_data_for_address_lookup(Some(ud));
    Ok(())
}

async fn wait_for_direct_addr(endpoint: &Endpoint) -> Result<()> {
    use iroh::Watcher;
    let mut addrs = endpoint.watch_addr();
    let deadline = tokio::time::Instant::now() + ADDR_WAIT;
    loop {
        if addrs.get().ip_addrs().next().is_some() {
            return Ok(());
        }
        match tokio::time::timeout_at(deadline, addrs.updated()).await {
            Ok(Ok(_)) => continue,
            Ok(Err(_)) => anyhow::bail!("endpoint address watcher closed"),
            Err(_) => anyhow::bail!("no local IP address after {ADDR_WAIT:?} — is networking up?"),
        }
    }
}
