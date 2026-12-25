use anyhow::Result;
pub use iroh::EndpointId;

use crate::formation::{self, FormationDriver};
use crate::net_loop::{self, MatchResult, NetDriver};
use net_link::Session;
use net_proto::client::ClientSim;
use net_proto::membership::Role;

#[derive(Debug, Clone)]
pub enum StartChoice {
    Host,
    Join(Option<EndpointId>),
}

/// Where a [`Formation`] is in its life. The session bind is pollable — async on web,
/// resolved-on-first-poll native ([`net_link::bind_session`]) — so the lobby
/// has a pre-session phase on BOTH platforms: one path, no wasm fork (rl#412).
enum FormState {
    /// The session is still binding; everything the lobby needs once it lands.
    Binding { pending: net_link::PendingSession },
    Live {
        session: Session,
        // Boxed for variant-size parity with Binding (clippy::large_enum_variant).
        driver: Box<FormationDriver>,
    },
}

/// A lobby formation the render loop PUMPS: the session and the formation core live
/// right here, every accessor reads them directly, and the frame loop's `poll` drives
/// the bind, beats, roster, and agreement.
pub struct Formation {
    /// Consumed into the [`NetDriver`] when the match forms; `None` after resolution.
    state: Option<FormState>,
    role: Role,
    cancelled: bool,
    seed: u64,
    stamp: net_proto::SyncStamp,
}

impl Formation {
    /// One frame's pump. `None` while the lobby is still binding or forming.
    pub fn poll(&mut self) -> Option<Result<MatchResult>> {
        self.poll_on(Session::now_ms)
    }

    /// [`Self::poll`] with the formation clock read through `clock`.
    fn poll_on(&mut self, clock: impl Fn(&Session) -> u64) -> Option<Result<MatchResult>> {
        self.state.as_ref()?;
        if self.cancelled {
            println!("lobby cancelled by the player");
            if let Some(FormState::Live { session, .. }) = self.state.take() {
                session.close();
            }
            // A cancelled Binding state needs no teardown call: dropping the pending
            // drops its eventual Session, whose own Drop closes the endpoint.
            return Some(Ok(MatchResult::Cancelled));
        }
        if let Some(FormState::Binding { pending, .. }) = self.state.as_mut() {
            let bound = pending.poll()?;
            self.state = None;
            match bound {
                Ok(session) => {
                    if self.role
                        == (Role::Joiner {
                            host: Some(session.endpoint_id()),
                        })
                    {
                        tracing::warn!("join code is our own endpoint id — ignoring the self-dial");
                        self.role = Role::Joiner { host: None };
                    }
                    // Same frame: fall through and pump the fresh lobby below.
                    let now_ms = clock(&session);
                    self.state = Some(open_lobby(session, self.role, self.stamp, now_ms));
                }
                Err(e) => return Some(Err(e.context("binding the lobby session"))),
            }
        }
        let Some(FormState::Live { session, driver }) = self.state.as_mut() else {
            unreachable!("Binding resolved above, and an empty state returned early")
        };
        let now_ms = clock(session);
        let outcome = driver.pump(session, now_ms)?;
        let Some(FormState::Live { session, .. }) = self.state.take() else {
            unreachable!("matched Live above")
        };
        Some(match outcome {
            Ok(formation::Formation::Agreed(frozen)) => Ok(MatchResult::Joined(
                net_loop::joined_from_frozen(session, frozen, self.seed, self.stamp),
            )),
            Ok(formation::Formation::Alone) => {
                session.close();
                Ok(MatchResult::Alone)
            }
            Err(e) => {
                session.close();
                Err(e)
            }
        })
    }

    fn live_session(&self) -> Option<&Session> {
        match self.state.as_ref()? {
            FormState::Binding { .. } => None,
            FormState::Live { session, .. } => Some(session),
        }
    }

    fn live_driver(&self) -> Option<&FormationDriver> {
        match self.state.as_ref()? {
            FormState::Binding { .. } => None,
            FormState::Live { driver, .. } => Some(driver),
        }
    }

    /// This peer's own endpoint id — `None` while the session is still binding (the
    /// lobby UI shows the code once it lands) and after resolution consumed it.
    pub fn my_id(&self) -> Option<EndpointId> {
        self.live_session().map(Session::endpoint_id)
    }

    pub fn hosting(&self) -> bool {
        matches!(self.role, Role::Host)
    }

    pub fn display_code(&self) -> Option<EndpointId> {
        match self.role {
            Role::Host => self.my_id(),
            Role::Joiner { host } => host,
        }
    }

    pub fn roster(&self) -> Vec<EndpointId> {
        self.live_driver()
            .map(|d| d.roster().to_vec())
            .unwrap_or_default()
    }

    pub fn lobby_len(&self) -> usize {
        self.live_driver().map(|d| d.roster().len()).unwrap_or(0)
    }

    pub fn request_start(&mut self) {
        if let Some(FormState::Live { driver, .. }) = self.state.as_mut() {
            driver.set_starting();
        }
    }

    pub fn cancel(&mut self) {
        self.cancelled = true;
    }
}

impl Drop for Formation {
    fn drop(&mut self) {
        if let Some(FormState::Live { session, .. }) = self.state.take() {
            session.close();
        }
    }
}

/// Begin a lobby: kick off the session bind and return the pollable formation —
/// non-blocking and platform-free (the web bind rides the JS event loop; native's
/// resolves on the first poll). Errors, including a failed bind, surface through
/// [`Formation::poll`].
pub fn begin(choice: &StartChoice, seed: u64, stamp: net_proto::SyncStamp) -> Formation {
    let role = match choice {
        StartChoice::Host => Role::Host,
        StartChoice::Join(host) => Role::Joiner { host: *host },
    };
    Formation {
        state: Some(FormState::Binding {
            pending: net_link::bind_session(net_link::Discovery::Lobby),
        }),
        role,
        cancelled: false,
        seed,
        stamp,
    }
}

/// The bound-session half of [`begin`]: fire the join dial, open the formation core.
fn open_lobby(session: Session, role: Role, stamp: net_proto::SyncStamp, now_ms: u64) -> FormState {
    if let Role::Joiner { host: Some(host) } = role {
        // Fire-and-forget: a failed dial surfaces as a lobby that never fills (the
        // joiner cancels out), matching the discovery-may-still-find-them semantics.
        let _ = session.dial(host);
    }
    let driver = Box::new(FormationDriver::lobby(&session, role, 1, stamp, now_ms));
    FormState::Live { session, driver }
}

pub struct ReadyMatch {
    pub client: ClientSim,
    pub net: Option<NetDriver>,
}

pub fn ready_from(
    result: MatchResult,
    seed: u64,
    stamp: net_proto::SyncStamp,
) -> Option<ReadyMatch> {
    match result {
        MatchResult::Joined(joined) => {
            let (client, net) = *joined;
            Some(ReadyMatch {
                client,
                net: Some(net),
            })
        }
        MatchResult::Alone => Some(solo_round(seed, stamp)),
        MatchResult::Cancelled => None,
    }
}

pub fn solo_round(seed: u64, stamp: net_proto::SyncStamp) -> ReadyMatch {
    ReadyMatch {
        client: formation::solo_client_for(seed, stamp),
        net: None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChooserItem {
    Host,
    Solo,
    Join,
    JoinLive,
    Quit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LobbyItem {
    Start,
    Cancel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DisconnectedItem {
    Rejoin,
    Leave,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuInput {
    Up,
    Down,
    Confirm,
    Back,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuAction {
    None,
    Host,
    Join,
    JoinLive,
    StartNetworked,
    StartSolo,
    Cancel,
    Rejoin,
    /// The user declined the "Connection lost" rejoin offer — the app drops `last_host`
    /// so re-entering the menu lands on the chooser, not the dead offer.
    DismissRejoin,
    /// Close the whole app from the boot menu (rl#263 — the only way out used to be
    /// starting a round and quitting from inside it).
    Quit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MenuNav {
    Chooser { focus: ChooserItem },
    HostLobby { focus: LobbyItem },
    JoinLobby,
    Disconnected { focus: DisconnectedItem },
    Rejoining,
}

impl Default for MenuNav {
    fn default() -> Self {
        Self::new()
    }
}

impl MenuNav {
    pub fn new() -> Self {
        MenuNav::Chooser {
            focus: ChooserItem::Host,
        }
    }

    fn lobby(hosting: bool) -> Self {
        if hosting {
            MenuNav::HostLobby {
                focus: LobbyItem::Start,
            }
        } else {
            MenuNav::JoinLobby
        }
    }

    pub fn step(&mut self, input: MenuInput, lobby_len: usize) -> MenuAction {
        match self {
            MenuNav::Chooser { focus } => match input {
                MenuInput::Up => {
                    *focus = match focus {
                        ChooserItem::Host => ChooserItem::Quit,
                        ChooserItem::Solo => ChooserItem::Host,
                        ChooserItem::Join => ChooserItem::Solo,
                        ChooserItem::Quit => ChooserItem::JoinLive,
                        ChooserItem::JoinLive => ChooserItem::Join,
                    };
                    MenuAction::None
                }
                MenuInput::Down => {
                    *focus = match focus {
                        ChooserItem::Host => ChooserItem::Solo,
                        ChooserItem::Solo => ChooserItem::Join,
                        ChooserItem::Join => ChooserItem::JoinLive,
                        ChooserItem::JoinLive => ChooserItem::Quit,
                        ChooserItem::Quit => ChooserItem::Host,
                    };
                    MenuAction::None
                }
                MenuInput::Confirm => match focus {
                    ChooserItem::Host => {
                        *self = MenuNav::lobby(true);
                        MenuAction::Host
                    }
                    ChooserItem::Solo => {
                        *self = MenuNav::new();
                        MenuAction::StartSolo
                    }
                    ChooserItem::Join => {
                        *self = MenuNav::lobby(false);
                        MenuAction::Join
                    }
                    ChooserItem::JoinLive => {
                        *self = MenuNav::Rejoining;
                        MenuAction::JoinLive
                    }
                    ChooserItem::Quit => MenuAction::Quit,
                },
                // Console convention: Back at the root highlights Quit rather than
                // exiting outright — B is muscle-memory for leaving nested screens,
                // so a raw B here must not kill the app.
                MenuInput::Back => {
                    *focus = ChooserItem::Quit;
                    MenuAction::None
                }
            },
            MenuNav::HostLobby { focus } => match input {
                MenuInput::Up | MenuInput::Down => {
                    *focus = match focus {
                        LobbyItem::Start => LobbyItem::Cancel,
                        LobbyItem::Cancel => LobbyItem::Start,
                    };
                    MenuAction::None
                }
                MenuInput::Confirm => match focus {
                    LobbyItem::Start if lobby_len == 0 => MenuAction::None,
                    LobbyItem::Start => MenuAction::StartNetworked,
                    LobbyItem::Cancel => {
                        *self = MenuNav::new();
                        MenuAction::Cancel
                    }
                },
                MenuInput::Back => {
                    *self = MenuNav::new();
                    MenuAction::Cancel
                }
            },
            MenuNav::JoinLobby => match input {
                MenuInput::Up | MenuInput::Down => MenuAction::None,
                MenuInput::Confirm | MenuInput::Back => {
                    *self = MenuNav::new();
                    MenuAction::Cancel
                }
            },
            MenuNav::Disconnected { focus } => match input {
                MenuInput::Up | MenuInput::Down => {
                    *focus = match focus {
                        DisconnectedItem::Rejoin => DisconnectedItem::Leave,
                        DisconnectedItem::Leave => DisconnectedItem::Rejoin,
                    };
                    MenuAction::None
                }
                MenuInput::Confirm => match focus {
                    DisconnectedItem::Rejoin => {
                        *self = MenuNav::Rejoining;
                        MenuAction::Rejoin
                    }
                    DisconnectedItem::Leave => {
                        *self = MenuNav::new();
                        MenuAction::DismissRejoin
                    }
                },
                MenuInput::Back => {
                    *self = MenuNav::new();
                    MenuAction::DismissRejoin
                }
            },
            MenuNav::Rejoining => match input {
                MenuInput::Up | MenuInput::Down => MenuAction::None,
                MenuInput::Confirm | MenuInput::Back => {
                    *self = MenuNav::new();
                    MenuAction::Cancel
                }
            },
        }
    }

    pub fn focus_chooser(&mut self, item: ChooserItem) {
        if let MenuNav::Chooser { focus } = self {
            *focus = item;
        }
    }

    pub fn focus_lobby(&mut self, item: LobbyItem) {
        if let MenuNav::HostLobby { focus } = self {
            *focus = item;
        }
    }

    pub fn disconnected() -> Self {
        MenuNav::Disconnected {
            focus: DisconnectedItem::Rejoin,
        }
    }

    pub fn focus_disconnected(&mut self, item: DisconnectedItem) {
        if let MenuNav::Disconnected { focus } = self {
            *focus = item;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use net_proto::SyncStamp;
    use net_proto::membership::{BEAT_EVERY_MS, HostClaim, STABLE_FOR_MS};

    #[test]
    fn host_keeps_the_invite_open_for_late_join_and_return() {
        let _serial = crate::real_net_serial();
        let stamp = SyncStamp::local();
        let mut host = begin(&StartChoice::Host, 7, stamp);
        let mut clock = Lockstep::default();
        assert!(clock.poll(&mut [&mut host])[0].is_none());
        let code = host.display_code().unwrap();
        let mut nav = MenuNav::lobby(true);
        assert_eq!(nav.step(MenuInput::Confirm, 1), MenuAction::StartNetworked);
        host.request_start();
        let result = wait_for("host to start alone", || {
            clock.poll(&mut [&mut host]).remove(0)
        })
        .unwrap();
        let MatchResult::Joined(joined) = result else {
            panic!("lost the invitation")
        };
        let (mut client, net) = *joined;
        let mut host = net_loop::Coordinator::for_round(
            Some(net),
            client.peers(),
            client.me(),
            client.sim().clone(),
        );
        for _ in 0..2 {
            let observer = net_link::start_session().unwrap();
            let mut join = net_loop::JoinDriver::begin(8, code, stamp);
            let result = wait_for("live admission", || {
                host.exchange(client.submit_local_input(Default::default(), None))
                    .unwrap();
                host.server_mut().unwrap().step_next(Default::default());
                join.pump()
            })
            .unwrap();
            let net_loop::JoinResult::Joined(peer) = result else {
                panic!("join failed")
            };
            assert_ne!(peer.0.me(), client.me());
            assert_eq!(host.server().unwrap().roster().len(), 2);
            let witness = net_link::start_session().unwrap();
            wait_for("concurrent LAN discovery", || {
                (observer.connected_peers().contains(&witness.endpoint_id())
                    && observer.connected_peers().contains(&code))
                .then_some(())
            });
            assert_eq!(
                observer.connected_peers().len(),
                2,
                "only host and witness should be advertised"
            );
            drop(peer);
            wait_for("departure", || {
                host.exchange(client.submit_local_input(Default::default(), None))
                    .unwrap();
                host.server_mut().unwrap().step_next(Default::default());
                (host.server().unwrap().roster().len() == 1).then_some(())
            });
        }
    }

    /// Poll `f` until it yields, failing past the hang guard.
    fn wait_for<T>(what: &str, mut f: impl FnMut() -> Option<T>) -> T {
        let deadline = std::time::Instant::now() + crate::HANG_GUARD;
        loop {
            if let Some(v) = f() {
                return v;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "hung waiting for {what}"
            );
            std::thread::sleep(crate::formation::FORM_POLL);
        }
    }

    /// The lobby clock is the test's own, as in the formation test: it steps a beat only
    /// once every forming lobby holds every other's current beat, arrived at the current
    /// step, and the GO of every host that closed, so host speed can never fire a
    /// protocol timer. Until then each re-sends its beat.
    #[derive(Default)]
    struct Lockstep {
        t: u64,
        /// By lobby index, kept past resolution.
        ids: Vec<Option<EndpointId>>,
        closed_hosts: Vec<bool>,
    }

    impl Lockstep {
        fn poll(&mut self, lobbies: &mut [&mut Formation]) -> Vec<Option<Result<MatchResult>>> {
            self.ids.resize(lobbies.len(), None);
            self.closed_hosts.resize(lobbies.len(), false);
            let t = self.t;
            let results: Vec<_> = lobbies.iter_mut().map(|f| f.poll_on(|_| t)).collect();
            for (i, (f, r)) in lobbies.iter().zip(&results).enumerate() {
                self.ids[i] = self.ids[i].or(f.my_id());
                if f.hosting() && matches!(r, Some(Ok(MatchResult::Joined(_)))) {
                    self.closed_hosts[i] = true;
                }
            }
            let stepped = lobbies.iter().enumerate().all(|(r, f)| {
                let Some(core) = f.live_driver().map(FormationDriver::core) else {
                    return true;
                };
                (0..lobbies.len()).filter(|&p| p != r).all(|p| {
                    let Some(id) = self.ids[p] else {
                        return true;
                    };
                    match lobbies[p].live_driver() {
                        Some(peer) => {
                            crate::formation::holds_current_beat(core, &id, peer.core(), t)
                        }
                        None => {
                            !self.closed_hosts[p]
                                || core
                                    .last_direct_beat(&id)
                                    .is_some_and(|(_, _, claim)| claim == HostClaim::Started)
                        }
                    }
                })
            });
            if stepped {
                self.t += BEAT_EVERY_MS;
            } else {
                for f in lobbies.iter() {
                    if let (Some(session), Some(driver)) = (f.live_session(), f.live_driver()) {
                        session.broadcast(&driver.core().beat());
                    }
                }
            }
            results
        }
    }

    /// Share the host's code, join by it, and wait for both rosters to see 2 peers —
    /// the lobby state every scenario below starts from.
    fn two_peer_lobby() -> (Lockstep, Formation, Formation) {
        let mut clock = Lockstep::default();
        let mut host = begin(&StartChoice::Host, 7, SyncStamp::ZERO);
        assert!(host.hosting(), "Host formation is flagged hosting");
        // The bind is pollable (rl#412): the join code appears once the session lands —
        // on native, the first poll.
        let code = wait_for("the host session to bind", || {
            match clock.poll(&mut [&mut host]).remove(0) {
                None => (),
                Some(Ok(_)) => panic!("host formation resolved while binding"),
                Some(Err(e)) => panic!("host bind failed: {e:#}"),
            }
            host.display_code()
        });

        let mut join = begin(&StartChoice::Join(Some(code)), 7, SyncStamp::ZERO);
        assert!(!join.hosting(), "Join formation is not hosting");
        assert_eq!(
            join.display_code(),
            Some(code),
            "the joiner's lobby shows the code it is dialing"
        );

        // Resolving (either way) before the host presses Start is itself a failure.
        wait_for("both rosters to reach 2 peers", || {
            let results = clock.poll(&mut [&mut host, &mut join]);
            for (r, who) in results.into_iter().zip(["host", "joiner"]) {
                match r {
                    None => (),
                    Some(Ok(_)) => panic!("{who} formation resolved before Start"),
                    Some(Err(e)) => panic!("{who} formation failed: {e:#}"),
                }
            }
            (host.roster().len() == 2 && join.roster().len() == 2).then_some(())
        });
        (clock, host, join)
    }

    /// The full 2-peer lobby flow the egui menu drives, over real iroh on this box —
    /// exactly the objects `render::menu` holds: share the host's code, join by it,
    /// both rosters fill, only the host's Start forms the match (rl#94 liveness).
    #[test]
    fn two_peer_lobby_forms_one_match_on_host_start() {
        let _serial = crate::real_net_serial();
        let (mut clock, mut host, mut join) = two_peer_lobby();

        for (f, who) in [(&host, "host"), (&join, "joiner")] {
            let id = f.my_id().expect("bound at begin");
            assert!(
                f.roster().contains(&id),
                "the {who} finds itself in its roster (the \"(you)\" tag)"
            );
        }

        // A joiner's Start press must arm nothing — the structural guard lives in the
        // core (`Membership::set_starting` no-ops outside host mode, unit-tested there);
        // this presses it end-to-end.
        join.request_start();
        let past_the_hold = clock.t + STABLE_FOR_MS + BEAT_EVERY_MS;
        wait_for("the clock to pass the stability hold", || {
            assert!(
                clock
                    .poll(&mut [&mut host, &mut join])
                    .iter()
                    .all(Option::is_none),
                "nobody forms before the HOST presses Start"
            );
            (clock.t > past_the_hold).then_some(())
        });

        host.request_start();
        // Resolve BOTH formations before touching either result: unwrapping one drops its
        // NetDriver (endpoint and all), and the other peer may still be mid-barrier.
        let mut results = (None, None);
        wait_for("both formations after Start", || {
            let [h, j]: [_; 2] = clock
                .poll(&mut [&mut host, &mut join])
                .try_into()
                .unwrap_or_else(|_| unreachable!("two lobbies polled"));
            results.0 = results.0.take().or(h);
            results.1 = results.1.take().or(j);
            (results.0.is_some() && results.1.is_some()).then_some(())
        });
        let sim_of = |r: Option<Result<MatchResult>>, who: &str| -> ClientSim {
            match r.unwrap().expect(who) {
                MatchResult::Joined(joined) => joined.0,
                MatchResult::Alone => panic!("{who}: fell back to solo with a peer in the lobby"),
                MatchResult::Cancelled => panic!("{who}: cancelled without a cancel"),
            }
        };
        let h = sim_of(results.0, "host forms");
        let j = sim_of(results.1, "joiner forms");
        assert_eq!(h.peers(), j.peers(), "one match: identical rosters");
        assert_eq!(h.peers().len(), 2);
        assert_ne!(h.me(), j.me(), "distinct player ids");
    }

    /// Cancel from either role resolves that peer's formation as Cancelled (no round) —
    /// which `ready_from` maps back to the chooser.
    #[test]
    fn cancel_leaves_the_lobby_cleanly() {
        let _serial = crate::real_net_serial();
        let (mut clock, mut host, mut join) = two_peer_lobby();

        join.cancel();
        let result = wait_for("the joiner's formation to resolve", || {
            clock.poll(&mut [&mut host, &mut join]).remove(1)
        });
        assert!(
            matches!(
                result.expect("cancel is not an error"),
                MatchResult::Cancelled
            ),
            "a cancelled joiner resolves Cancelled"
        );
        assert!(
            ready_from(MatchResult::Cancelled, 7, net_proto::SyncStamp::local()).is_none(),
            "…which arms no round"
        );

        host.cancel();
        let result = wait_for("the host's formation to resolve", || {
            clock.poll(&mut [&mut host]).remove(0)
        });
        assert!(
            matches!(
                result.expect("cancel is not an error"),
                MatchResult::Cancelled
            ),
            "a cancelled host resolves Cancelled"
        );
    }

    #[test]
    fn alone_becomes_a_solo_round() {
        let seed = 0xABCD;
        let m = ready_from(MatchResult::Alone, seed, net_proto::SyncStamp::local())
            .expect("Alone is a playable solo round");
        assert!(m.net.is_none(), "Alone is offline — no NetDriver");
        assert_eq!(m.client.me().0, 0, "solo player is id 0");
    }

    #[test]
    fn cancelled_is_not_a_round() {
        assert!(
            ready_from(MatchResult::Cancelled, 0, net_proto::SyncStamp::local()).is_none(),
            "a cancelled lobby yields no round"
        );
    }

    #[test]
    fn chooser_cycles_in_display_order() {
        let mut nav = MenuNav::new();
        assert_eq!(
            nav,
            MenuNav::Chooser {
                focus: ChooserItem::Host
            }
        );
        for expected in [
            ChooserItem::Solo,
            ChooserItem::Join,
            ChooserItem::JoinLive,
            ChooserItem::Quit,
            ChooserItem::Host,
        ] {
            assert_eq!(nav.step(MenuInput::Down, 0), MenuAction::None);
            assert_eq!(nav, MenuNav::Chooser { focus: expected });
        }
        for expected in [
            ChooserItem::Quit,
            ChooserItem::JoinLive,
            ChooserItem::Join,
            ChooserItem::Solo,
            ChooserItem::Host,
        ] {
            assert_eq!(nav.step(MenuInput::Up, 0), MenuAction::None);
            assert_eq!(nav, MenuNav::Chooser { focus: expected });
        }
    }

    #[test]
    fn chooser_solo_starts_a_round_with_no_lobby() {
        // Down once from boot: Solo. Confirm arms straight away — no lobby screen,
        // no session — and the nav resets for the post-round menu return.
        let mut nav = MenuNav::new();
        nav.step(MenuInput::Down, 0);
        assert_eq!(nav.step(MenuInput::Confirm, 0), MenuAction::StartSolo);
        assert_eq!(nav, MenuNav::new());
    }

    #[test]
    fn chooser_quit_is_one_press_away_and_leaves_nav_intact() {
        // Up from boot wraps straight to Quit (rl#263).
        let mut nav = MenuNav::new();
        assert_eq!(nav.step(MenuInput::Up, 0), MenuAction::None);
        assert_eq!(
            nav,
            MenuNav::Chooser {
                focus: ChooserItem::Quit
            }
        );
        assert_eq!(nav.step(MenuInput::Confirm, 0), MenuAction::Quit);
        assert_eq!(
            nav,
            MenuNav::Chooser {
                focus: ChooserItem::Quit
            },
            "Quit doesn't change screens — the app is exiting"
        );

        // Back highlights Quit but never exits by itself — quitting stays two presses.
        let mut nav = MenuNav::new();
        assert_eq!(nav.step(MenuInput::Back, 0), MenuAction::None);
        assert_eq!(
            nav,
            MenuNav::Chooser {
                focus: ChooserItem::Quit
            }
        );
        assert_eq!(nav.step(MenuInput::Confirm, 0), MenuAction::Quit);
    }

    #[test]
    fn live_join_can_be_cancelled() {
        let mut nav = MenuNav::new();
        nav.step(MenuInput::Down, 0);
        nav.step(MenuInput::Down, 0);
        nav.step(MenuInput::Down, 0);
        assert_eq!(nav.step(MenuInput::Confirm, 0), MenuAction::JoinLive);
        assert_eq!(nav, MenuNav::Rejoining);
        assert_eq!(nav.step(MenuInput::Back, 0), MenuAction::Cancel);
    }

    #[test]
    fn confirm_host_or_join_enters_the_lobby_with_the_right_role() {
        let mut host = MenuNav::new();
        assert_eq!(host.step(MenuInput::Confirm, 0), MenuAction::Host);
        assert_eq!(
            host,
            MenuNav::HostLobby {
                focus: LobbyItem::Start
            }
        );

        let mut join = MenuNav::new();
        join.step(MenuInput::Down, 0); // Solo
        join.step(MenuInput::Down, 0); // Join
        assert_eq!(join.step(MenuInput::Confirm, 0), MenuAction::Join);
        assert_eq!(join, MenuNav::JoinLobby);
    }

    #[test]
    fn host_waits_for_bind_before_start() {
        let mut empty = MenuNav::lobby(true);
        assert_eq!(empty.step(MenuInput::Confirm, 0), MenuAction::None);

        let mut networked = MenuNav::lobby(true);
        assert_eq!(
            networked.step(MenuInput::Confirm, 2),
            MenuAction::StartNetworked
        );
        assert_eq!(
            networked,
            MenuNav::HostLobby {
                focus: LobbyItem::Start
            },
            "networked Start stays in the lobby until the match forms"
        );
    }

    #[test]
    fn host_lobby_navigates_and_cancels() {
        let mut nav = MenuNav::lobby(true);
        assert_eq!(nav.step(MenuInput::Down, 0), MenuAction::None);
        assert_eq!(
            nav,
            MenuNav::HostLobby {
                focus: LobbyItem::Cancel
            }
        );
        assert_eq!(nav.step(MenuInput::Confirm, 0), MenuAction::Cancel);
        assert_eq!(nav, MenuNav::new(), "Cancel returns to the chooser");

        let mut back = MenuNav::lobby(true);
        assert_eq!(back.step(MenuInput::Back, 5), MenuAction::Cancel);
        assert_eq!(back, MenuNav::new());
    }

    #[test]
    fn joiner_lobby_can_only_cancel() {
        let mut nav = MenuNav::lobby(false);
        assert_eq!(nav, MenuNav::JoinLobby);
        assert_eq!(nav.step(MenuInput::Down, 9), MenuAction::None);
        assert_eq!(nav, MenuNav::JoinLobby);
        assert_eq!(nav.step(MenuInput::Confirm, 9), MenuAction::Cancel);
        assert_eq!(nav, MenuNav::new());
    }

    #[test]
    fn disconnected_prompt_rejoins_or_leaves() {
        let mut nav = MenuNav::disconnected();
        assert_eq!(
            nav,
            MenuNav::Disconnected {
                focus: DisconnectedItem::Rejoin
            },
            "the prompt starts on the affirmative"
        );
        assert_eq!(nav.step(MenuInput::Down, 0), MenuAction::None);
        assert_eq!(
            nav,
            MenuNav::Disconnected {
                focus: DisconnectedItem::Leave
            }
        );
        assert_eq!(nav.step(MenuInput::Up, 0), MenuAction::None);
        assert_eq!(nav.step(MenuInput::Confirm, 0), MenuAction::Rejoin);
        assert_eq!(nav, MenuNav::Rejoining);

        assert_eq!(nav.step(MenuInput::Down, 0), MenuAction::None);
        assert_eq!(nav, MenuNav::Rejoining);
        assert_eq!(nav.step(MenuInput::Back, 0), MenuAction::Cancel);
        assert_eq!(
            nav,
            MenuNav::new(),
            "an abandoned rejoin lands on the chooser"
        );

        let mut decline = MenuNav::disconnected();
        decline.step(MenuInput::Down, 0);
        assert_eq!(
            decline.step(MenuInput::Confirm, 0),
            MenuAction::DismissRejoin
        );
        assert_eq!(decline, MenuNav::new());

        let mut backed = MenuNav::disconnected();
        assert_eq!(backed.step(MenuInput::Back, 0), MenuAction::DismissRejoin);
        assert_eq!(backed, MenuNav::new());
    }

    #[test]
    fn click_focuses_then_confirms_like_a_controller() {
        let mut nav = MenuNav::new();
        nav.focus_chooser(ChooserItem::Join);
        assert_eq!(nav.step(MenuInput::Confirm, 0), MenuAction::Join);

        let mut chooser = MenuNav::new();
        chooser.focus_lobby(LobbyItem::Cancel);
        assert_eq!(
            chooser,
            MenuNav::new(),
            "focus_lobby is inert on the chooser"
        );
    }
}
