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
