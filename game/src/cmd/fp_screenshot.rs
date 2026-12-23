use anyhow::Result;
use clap::Parser;
use net::render;
use net_proto::sim::PlayerId;

use crab_world::RenderArgs;

use super::shared::MATCH_SEED;

#[derive(Parser)]
pub(crate) struct Args {
    #[arg(long, default_value = "fp.png")]
    out: std::path::PathBuf,
    #[arg(long, default_value_t = 90)]
    settle: u32,
    #[arg(long, default_value_t = crab_world::screenshot::DEFAULT_WIDTH)]
    width: u32,
    #[arg(long, default_value_t = crab_world::screenshot::DEFAULT_HEIGHT)]
    height: u32,
    #[arg(long, default_value_t = 2)]
    players: u8,
    #[arg(long, default_value_t = 0.0)]
    cam_yaw: f32,
    #[arg(long, default_value_t = 0.0)]
    cam_pitch: f32,
    #[arg(long)]
    cam_fov: Option<f32>,
    /// Raise the camera this many meters above the eye point (vista/altitude shots).
    #[arg(long, default_value_t = 0.0)]
    cam_height: f32,
    #[command(flatten)]
    render: RenderArgs,

    /// Yaw axis held by the scripted pack of other players (−1..1): non-zero makes the
    /// pack orbit instead of walking straight.
    #[arg(long, default_value_t = 0.0)]
    pack_look_yaw: f32,

    /// Boot with the developer debug overlay (rl#326) visible — offscreen has no F3.
    #[arg(long)]
    debug_overlay: bool,

    /// Capture this many frames as `<out-stem>.NNNN.png` instead of one shot —
    /// evidence clips (assemble with ffmpeg).
    #[arg(long)]
    anim_frames: Option<u32>,
    /// Render frames between captured anim frames (60 = 1 s of shader time).
    #[arg(long, default_value_t = 6)]
    anim_every: u32,

    #[command(flatten)]
    pilot: super::shared::PilotActions,

    /// Match seed — picks the run's spawn locale on the tile (rl#305), so evidence
    /// shots can target a specific coordinate regime (e.g. the far-corner f32
    /// precision band, rl#334).
    #[arg(long, default_value_t = MATCH_SEED)]
    seed: u64,
    /// From this frame on, the local player walks a gentle arc — motion evidence
    /// (rl#334: texture stability is only visible while the eye translates).
    #[arg(long, value_name = "FRAME", value_parser = clap::value_parser!(u64).range(1..))]
    walk_at: Option<u64>,
    /// Hold JUMP over these on-foot frame windows, `from:to` pairs comma-separated
    /// (`to` empty = into the shot) — jump-feel evidence (rl#367): a short window
    /// taps, a long window rides the hold-to-float rise.
    #[arg(long, value_delimiter = ',', value_parser = parse_hold)]
    jump_holds: Vec<(u64, Option<u64>)>,
    /// Hold SPRINT over these on-foot frame windows, same `from:to` shape — slide
    /// evidence (rl#368): the skid only enters above sprint pace.
    #[arg(long, value_delimiter = ',', value_parser = parse_hold)]
    sprint_holds: Vec<(u64, Option<u64>)>,
    /// Hold SLIDE over these on-foot frame windows, same `from:to` shape (rl#368).
    #[arg(long, value_delimiter = ',', value_parser = parse_hold)]
    slide_holds: Vec<(u64, Option<u64>)>,

    /// Tap round-RESTART at these frames (comma-separated) — each restart draws the
    /// next rl#305 layout off the seed's stream, so a sighting anchored to
    /// "restart N of seed S" is reachable headlessly (rl#372).
    #[arg(long, value_delimiter = ',')]
    restart_taps: Vec<u64>,

    /// Hold every flight axis at zero while piloting instead of the default full
    /// forward drive — parked-craft captures (rl#377).
    #[arg(long)]
    pilot_park: bool,

    /// Model the frame clock as `1/HZ ± --frame-jitter-ms` per frame instead of the
    /// default one-sim-tick frames — reproduces a real display cadence (e.g. 60)
    /// beating against the 30 Hz sim (rl#371). Deterministic per --seed.
    #[arg(long, value_name = "HZ")]
    frame_hz: Option<f64>,
    /// Uniform ± bound, in ms, on each modeled frame delta (needs --frame-hz).
    #[arg(long, default_value_t = 0.0)]
    frame_jitter_ms: f64,
}

fn parse_hold(spec: &str) -> Result<(u64, Option<u64>)> {
    let (from, to) = spec
        .split_once(':')
        .ok_or_else(|| anyhow::anyhow!("hold {spec:?} is not from:to"))?;
    let from: u64 = from.parse()?;
    let to = if to.is_empty() {
        None
    } else {
        let to: u64 = to.parse()?;
        if to <= from {
            anyhow::bail!("hold {spec:?} must end after it starts");
        }
        Some(to)
    };
    Ok((from, to))
}

pub(crate) fn run(args: Args) -> Result<()> {
    let actions = args.pilot.schedule()?;
    let me = PlayerId(0);
    let players: Vec<PlayerId> = (0..args.players.max(1)).map(PlayerId).collect();
    let client = net_proto::client::ClientSim::new(args.seed, &players, me);
    let cfg = render::ScreenshotConfig::new(args.out, args.settle, args.width, args.height)
        .with_cam_offset(args.cam_yaw, args.cam_pitch)
        .with_cam_height(args.cam_height)
        .with_fov(args.cam_fov)
        .with_anim(args.anim_frames.map(|count| (count, args.anim_every)));
    let pack = net_proto::sim::Input::new(0.0, 1.0, args.pack_look_yaw, 0);
    let mut app = render::build_screenshot_app(client, cfg, args.render.moon(), pack);
    if args.debug_overlay {
        app.insert_resource(crab_world::debug_overlay::DebugOverlay { visible: true });
    }
    if !actions.is_empty()
        || args.walk_at.is_some()
        || !args.jump_holds.is_empty()
        || !args.sprint_holds.is_empty()
        || !args.slide_holds.is_empty()
        || !args.restart_taps.is_empty()
    {
        app.insert_resource(
            render::PilotScript::new(actions, args.walk_at)
                .with_jump_holds(args.jump_holds)
                .with_sprint_holds(args.sprint_holds)
                .with_slide_holds(args.slide_holds)
                .with_park(args.pilot_park)
                .with_restart_taps(args.restart_taps),
        );
    }
    if let Some(hz) = args.frame_hz {
        app.insert_resource(render::FrameDtModel::new(
            hz,
            args.frame_jitter_ms,
            args.seed,
        ));
    }
    app.run();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stance_windows_accept_ranges_and_open_ends() {
        let args = Args::try_parse_from([
            "fp-screenshot",
            "--jump-holds",
            "1:3,7:",
            "--sprint-holds",
            "2:",
            "--slide-holds",
            "4:6",
        ])
        .unwrap();
        assert_eq!(args.jump_holds, [(1, Some(3)), (7, None)]);
        assert_eq!(args.sprint_holds, [(2, None)]);
        assert_eq!(args.slide_holds, [(4, Some(6))]);
        for invalid in ["1", "2:2", "3:2", "4:x"] {
            assert!(Args::try_parse_from(["fp-screenshot", "--jump-holds", invalid]).is_err());
        }
    }
}
