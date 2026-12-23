use anyhow::Result;
use net::controls::Action;

#[derive(clap::Args)]
pub(crate) struct PilotActions {
    /// Request plane, ship or exit on a 1-based frame. Repeat for each change
    /// (e.g. --pilot-action 5:ship --pilot-action 40:exit). Drives forward by default while piloting.
    #[arg(long, value_name = "FRAME:ACTION", value_parser = parse_pilot_action)]
    pilot_action: Vec<(u64, Action)>,
}

impl PilotActions {
    pub(crate) fn schedule(self) -> Result<Vec<(u64, Action)>> {
        let mut frames = std::collections::HashSet::new();
        for &(frame, _) in &self.pilot_action {
            anyhow::ensure!(
                frames.insert(frame),
                "multiple pilot actions at frame {frame}"
            );
        }
        Ok(self.pilot_action)
    }
}

fn parse_pilot_action(spec: &str) -> Result<(u64, Action)> {
    let (frame, action) = spec
        .split_once(':')
        .ok_or_else(|| anyhow::anyhow!("expected FRAME:ACTION"))?;
    let frame = frame.parse::<std::num::NonZeroU64>()?;
    let action = match action {
        "plane" => Action::BoardPlane,
        "ship" => Action::BoardShip,
        "exit" => Action::ExitVehicle,
        _ => anyhow::bail!("expected plane, ship or exit"),
    };
    Ok((frame.get(), action))
}

/// The PINNED seed for byte-stable tooling — screenshots, where the same seed must
/// reproduce the same run (the spawn layout derives
/// from the seed, rl#305). Real play draws [`net_proto::sim::random_match_seed`] instead.
pub(crate) const MATCH_SEED: u64 = 0x6372_6162;

pub(crate) fn parse_join_dial(join: Option<&str>) -> Result<Option<iroh::EndpointId>> {
    Ok(match join {
        Some(code) if !code.trim().is_empty() => Some(code.trim().parse()?),
        _ => None,
    })
}

pub(crate) const DEFAULT_EXPECT: usize = 2;
pub(crate) const DEFAULT_DISCOVER_SECS: u64 = 4;

/// Scripted chord entry + map save for evidence shots (rl#330/rl#358), shared by the
/// solo and two-peer screenshot surfaces (rl#398 needs the chord map driven on a
/// JOINED peer) — one flag set, one validation, one wiring.
#[derive(clap::Args)]
pub(crate) struct ChordScriptArgs {
    /// Scripted chord entry (rl#330 evidence): hold the kb chord modifier
    /// (right mouse) from this frame — the combo map (rl#358) opens.
    #[arg(long)]
    chord_hold_at: Option<u64>,
    /// Release the scripted chord modifier at this frame, executing the typed code.
    /// Default: never — the menu stays open into the shot.
    #[arg(long)]
    chord_release_at: Option<u64>,
    /// Scripted code taps while held: `frame:dir`, comma-separated, dir ∈ U|D|L|R
    /// (e.g. `45:U,55:L`).
    #[arg(long, value_delimiter = ',')]
    chord_taps: Vec<String>,
    /// Extra modifier hold windows beyond --chord-hold-at/--chord-release-at:
    /// `from:to` pairs, `to` empty for never-release (e.g. `120:180,220:`) — lets one
    /// clip enter several codes (rl#358 map-growth evidence).
    #[arg(long, value_delimiter = ',')]
    chord_holds: Vec<String>,
    /// Load/persist the shot's discovered-code set here (default: unpersisted,
    /// empty — an evidence shot must never touch the real save).
    #[arg(long)]
    chord_map_file: Option<std::path::PathBuf>,
}

impl ChordScriptArgs {
    /// Validate and wire onto a built app: the [`net::render::ChordScript`] resource
    /// (if a hold is scripted) and the discovered-set save override.
    pub(crate) fn apply(self, app: &mut net::render::App) -> Result<()> {
        if let Some(hold_at) = self.chord_hold_at {
            let taps = self
                .chord_taps
                .iter()
                .map(|spec| parse_chord_tap(spec))
                .collect::<Result<Vec<_>>>()?;
            // The script's frame counter starts at 1 and the modifier must be down before
            // a tap can buffer — a spec that can't fire must fail loud, not shoot a blank
            // evidence frame.
            if hold_at == 0 || taps.iter().any(|&(at, _)| at <= hold_at) {
                anyhow::bail!("chord frames must be ≥1 and taps after --chord-hold-at");
            }
            if self.chord_release_at.is_some_and(|r| r <= hold_at) {
                anyhow::bail!("--chord-release-at must be after --chord-hold-at");
            }
            let mut seen = std::collections::HashSet::new();
            if let Some(dup) = taps.iter().find(|&&t| !seen.insert(t)) {
                anyhow::bail!(
                    "duplicate chord tap {}:{:?} (one edge, one tap)",
                    dup.0,
                    dup.1
                );
            }
            let holds = self
                .chord_holds
                .iter()
                .map(|spec| parse_hold(spec))
                .collect::<Result<Vec<_>>>()?;
            // The script holds the modifier on ANY covering window, so windows that
            // touch or overlap silently merge into one capture and the release edge —
            // the thing that executes the code — never fires between them. Demand a
            // ≥1-frame gap, in order, and a released primary window before extras.
            if !holds.is_empty() && self.chord_release_at.is_none() {
                anyhow::bail!("--chord-holds needs --chord-release-at to close the first window");
            }
            let mut windows = vec![(hold_at, self.chord_release_at)];
            windows.extend(holds.iter().copied());
            for pair in windows.windows(2) {
                let (prev, next) = (pair[0], pair[1]);
                match prev.1 {
                    Some(end) if next.0 > end => {}
                    _ => anyhow::bail!(
                        "chord hold windows must be in order with a ≥1-frame gap \
                         (got {:?} then {:?}) — touching windows merge into one capture",
                        prev,
                        next
                    ),
                }
            }
            app.insert_resource(
                net::render::ChordScript::new(hold_at, self.chord_release_at, taps)
                    .with_holds(holds),
            );
        } else if !self.chord_taps.is_empty()
            || self.chord_release_at.is_some()
            || !self.chord_holds.is_empty()
        {
            anyhow::bail!("--chord-taps/--chord-release-at/--chord-holds need --chord-hold-at");
        }
        if let Some(file) = self.chord_map_file {
            app.insert_resource(net::render::chord_map::DiscoveredCodes::load(Some(file)));
        }
        Ok(())
    }
}

pub(crate) fn parse_hold(spec: &str) -> Result<(u64, Option<u64>)> {
    let (from, to) = spec
        .split_once(':')
        .ok_or_else(|| anyhow::anyhow!("chord hold {spec:?} is not from:to"))?;
    let from: u64 = from.parse()?;
    let to = if to.is_empty() {
        None
    } else {
        let to: u64 = to.parse()?;
        if to <= from {
            anyhow::bail!("chord hold {spec:?} releases before it holds");
        }
        Some(to)
    };
    Ok((from, to))
}

fn parse_chord_tap(spec: &str) -> Result<(u64, crab_world::chord::ChordDir)> {
    let (frame, dir) = spec
        .split_once(':')
        .ok_or_else(|| anyhow::anyhow!("chord tap {spec:?} is not frame:dir"))?;
    // One UDLR alphabet — the chord map's codec, not a second letter match.
    let dir = match net::render::chord_map::code_from_str(dir).as_deref() {
        Some([d]) => *d,
        _ => anyhow::bail!("chord tap dir {dir:?} is not U|D|L|R"),
    };
    Ok((frame.parse()?, dir))
}
