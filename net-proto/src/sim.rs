use std::collections::BTreeMap;

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

use crab_world::{fnv::Fnv, vehicle::VehicleKind};

use crate::snapshot::CoreSnapshot;
use crate::wire::pos_bytes;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlayerId(pub u8);

pub mod buttons {
    pub const ACTION: u8 = 1 << 0;
    pub const RESTART: u8 = 1 << 1;
    pub const SPRINT: u8 = 1 << 2;
    pub const JUMP: u8 = 1 << 3;
    pub const SLIDE: u8 = 1 << 4;
    pub const RATTLE: u8 = 1 << 6;
    pub const DROP_LINE: u8 = 1 << 5;
    pub const PILOT_MASK: u8 = RESTART | DROP_LINE;
    /// The held-state buttons a starved-tick hold preserves ([`super::Input::hold`]):
    /// sprint and slide are stances like the move axes, not taps — dropping them
    /// mid-lag would break a slide the player is still holding.
    pub const HOLD_MASK: u8 = SPRINT | SLIDE;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Input {
    pub move_strafe: i16,
    pub move_forward: i16,
    pub look_yaw: i16,
    pub buttons: u8,
}

impl Input {
    pub const AXIS_SCALE: i16 = 1000;

    pub fn new(strafe: f32, forward: f32, look_yaw: f32, buttons: u8) -> Self {
        let q = |v: f32| (v.clamp(-1.0, 1.0) * Self::AXIS_SCALE as f32).round() as i16;
        Self {
            move_strafe: q(strafe),
            move_forward: q(forward),
            look_yaw: q(look_yaw),
            buttons,
        }
    }

    pub fn from_axes(strafe: f32, forward: f32) -> Self {
        Self::new(strafe, forward, 0.0, 0)
    }

    pub fn pressed(self, bit: u8) -> bool {
        self.buttons & bit != 0
    }

    /// Carry a superseded input's one-shot parts (taps, look deltas) into this later one,
    /// so dropping the earlier input loses no press and no turn.
    pub fn absorb(&mut self, earlier: Input) {
        self.buttons |= earlier.buttons;
        self.look_yaw = self.look_yaw.saturating_add(earlier.look_yaw);
    }

    /// The input the server substitutes for a tick where this player's stream is STARVED
    /// (transit lag): keep the held-state move axes — `look_yaw` is a per-tick
    /// DELTA (re-applying it would keep the avatar turning) and a re-fired button tap would
    /// double an extract/restart; the held-stance buttons ([`buttons::HOLD_MASK`]) persist
    /// like the axes. See [`crate::server`]'s hold semantics.
    pub fn hold(self) -> Self {
        Self {
            move_strafe: self.move_strafe,
            move_forward: self.move_forward,
            look_yaw: 0,
            buttons: self.buttons & buttons::HOLD_MASK,
        }
    }

    /// The input a PILOTING player contributes to a tick — the craft flies on its
    /// `PilotIntent`, so the walk axes are zeroed and the buttons masked to
    /// [`buttons::PILOT_MASK`]. Applied by the client (`LocalControl::sim_input`) and
    /// RE-applied by the server at assembly, which doesn't trust the client to have
    /// (rl#191); one implementation so the two can't drift. A starved hold can't
    /// re-fire the surviving button.
    pub fn pilot_masked(self) -> Self {
        Self {
            buttons: self.buttons & buttons::PILOT_MASK,
            ..Self::default()
        }
    }
}
// The wire codec (`to_bytes`/`from_bytes`/`WIRE_LEN`) is a transport concern and lives in
// `crate::wire`, with the rest of the byte-exact layouts.

pub const TICK_HZ: u64 = 30;

pub const TICK_DT: f64 = 1.0 / TICK_HZ as f64;

/// Fixed-point grid units per world meter: one frame shared by the sim, the physics
/// world and the render. A player is ~0.051 m, so the grid is sized for resolution at
/// that stature: 10 µm.
pub const UNIT: i64 = 100_000;

/// On-foot pace, player heights per second: 166 grid/tick on a 1 mm grid at 30 Hz for
/// a 1.8 m player.
const PLAYER_SPEED_HEIGHTS_PER_S: f32 = 166.0 * 30.0 / (1000.0 * 1.8);

pub const PLAYER_SPEED: i64 =
    (PLAYER_SPEED_HEIGHTS_PER_S * PLAYER_HEIGHT * UNIT as f32 / TICK_HZ as f32 + 0.5) as i64;

/// Sprint pace (rl#355) — 1.8× walk, the common run multiplier. Feel knob.
pub const SPRINT_SPEED: i64 = PLAYER_SPEED * 9 / 5;

/// On-foot gravity, grid units per tick² — folded from the ONE gravity the crafts fall
/// under, so a plane-exit handoff (rl#355) keeps falling at the rate the cockpit
/// taught the eye; a second 9.81 here would let a rapier retune silently change the
/// ballistic arc's slope at the switch.
const GRAVITY_PER_TICK2: i64 = (-crab_world::physics::PHYSICS_GRAVITY.y as f64 * UNIT as f64
    / (TICK_HZ * TICK_HZ) as f64) as i64;

/// The jump as a designer states it (rl#367): a full hold peaks this high, this many
/// ticks after liftoff; the fall is the ONE shared gravity, ~2× the derived rise — the
/// slow-up/fast-down asymmetry needs no third constant. Feel knobs, both.
const JUMP_HEIGHT: i64 = player_heights(5.0);
const JUMP_APEX_TICKS: i64 = 10;

const JUMP_RISE_GRAVITY: i64 = 2 * JUMP_HEIGHT / (JUMP_APEX_TICKS * JUMP_APEX_TICKS);

/// The +g/2 is the semi-implicit-Euler correction: the integrator sums velocities
/// AFTER each gravity step, so without it the discrete arc peaks at h·(1 − 1/t).
const JUMP_SPEED: i64 = 2 * JUMP_HEIGHT / JUMP_APEX_TICKS + JUMP_RISE_GRAVITY / 2;

/// Apex hang. Feel knob.
const JUMP_HANG_SPEED: i64 = JUMP_SPEED / 4;

const COYOTE_TICKS: u8 = 4;

const JUMP_BUFFER_TICKS: u8 = 4;

/// A slide sustains only above this pace — 1.5× walk, between the √2×-walk a diagonal
/// step reaches (the axes are direct-drive, not normalized) and sprint, so neither
/// plain nor diagonal walking can fake a slide but any sprint (or carried landing
/// momentum) can. Below it the skid ends and the axes take over again.
const SLIDE_MIN_SPEED: i64 = PLAYER_SPEED * 3 / 2;

/// Slide friction per tick, as a 63/64 decay: a boosted entry (2.25×, see
/// [`SLIDE_BOOST_NUM`]) reaches the [`SLIDE_MIN_SPEED`] cutoff (1.5×) in ~26 ticks
/// ≈ 0.85 s of skid — and a plane-speed landing rides it out far longer. Feel knob.
const SLIDE_KEEP_NUM: i64 = 63;
const SLIDE_KEEP_DEN: i64 = 64;

/// Slide entry boost, ×5/4: committing to a skid pays out a burst — sprint pace
/// (1.8×) jumps to 2.25× walk, then friction bleeds it back down. Without it a
/// slide was a pure slowdown next to just holding sprint (1.8→1.5 in 0.4 s):
/// strictly dominated and unobservable in play (rl#368). Edge-triggered on
/// [`Player::sliding`] and gated to entry from at-most-sprint pace, so a
/// plane-speed carried landing skids as before and a held slide through a jump
/// can't re-boost every touchdown into unbounded speed.
const SLIDE_BOOST_NUM: i64 = 5;
const SLIDE_BOOST_DEN: i64 = 4;

/// The tallest surface drop a grounded step absorbs, half a player height: a walk or
/// slide whose tick crosses a steeper drop-off goes AIRBORNE from the old height
/// (rl#355) instead of snapping down the face — one vertical regime with the jump, and
/// a plane-speed slide launches off a crest instead of hugging it.
const STEP_DOWN_MAX: i64 = PLAYER_HEIGHT_FP / 2;

/// Player height in world meters; render capsules derive from this one constant.
pub const PLAYER_HEIGHT: f32 = 0.051;

/// `h` player heights on the fixed-point grid, rounded to the nearest unit.
const fn player_heights(h: f32) -> i64 {
    (h * PLAYER_HEIGHT * UNIT as f32 + 0.5) as i64
}

const PLAYER_HEIGHT_FP: i64 = player_heights(1.0);

const GATE_DISTANCE: i64 = 55 * UNIT / 10;
const FAR_BANK_DISTANCE: i64 = (8.5 * UNIT as f64) as i64;

/// Spacing between player spawn slots along the z=0 spawn line.
pub const SPAWN_SLOT_PITCH: i64 = player_heights(2.0 / 1.8);

/// Reach-the-objective radius.
pub const EXTRACT_RADIUS: i64 = player_heights(2.0 / 1.8);

pub const MAX_YAW_TURNS_PER_TICK: i32 = trig::TURN / 24;

/// A fresh entropy seed for a real GCR launch (rl#305): the whole run layout
/// derives deterministically from the match seed, so the game entrypoints draw this
/// per launch (and log it — the seed alone reproduces the run's spawn), while the
/// screenshot tools keep passing their pinned seed for byte-stable A/Bs.
pub fn random_match_seed() -> u64 {
    rand::random()
}

/// Rotate the layout-local vector `(lx, lz)` by `rot` [`trig`] turns — the
/// [`Sim::advance_player`] yaw convention: local +z maps to the facing of
/// `yaw == rot`, so a frame's `rot` doubles as its spawn yaw.
fn rotate(lx: i64, lz: i64, rot: i32) -> (i64, i64) {
    let (sin, cos) = trig::sin_cos(rot);
    (
        (lx * cos + lz * sin) / trig::ONE as i64,
        (lz * cos - lx * sin) / trig::ONE as i64,
    )
}

/// One line per layout draw, on whichever sim drew it — the HOST's line is the
/// authoritative record (a remote client's sim is a placeholder the snapshots
/// supersede, and it never restarts, so `restart` lines are host-only by
/// construction). The seed and restart count reproduce the frame. Wins select the route.
fn log_spawn(seed: u64, frame: &SpawnFrame, extraction: ExtractionPoint, why: &str) {
    let (ox, oz) = frame.origin.to_meters();
    let (ex, ez) = extraction.pos.to_meters();
    let deg = frame.rot as f32 / trig::TURN as f32 * 360.0;
    tracing::info!(
        "rl#305 {why} spawn: seed={seed:#x} origin=({ox:.1}, {oz:.1}) m \
         heading={deg:.0}° extraction=({ex:.1}, {ez:.1}) m route={:?}",
        extraction.route
    );
}

/// The run's spawn placement (rl#305): every layout point is authored in a local
/// frame — spawn line along local x through the origin, gate up local +z — and
/// mapped through one translate+rotate drawn per run from the match seed, so each
/// run opens at a fresh locale and heading on the tile. Mid-round joiners place
/// through the SAME frame ([`Sim::spawn_joining_player`]), so the join line is the
/// run's spawn line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SpawnFrame {
    origin: Pos,
    /// Layout heading in [`trig`] turns — also every spawned player's yaw.
    rot: i32,
}

/// Worst-case layout-local radius: the objective's local z plus the widest spawn line a
/// u8 roster can form.
const LAYOUT_LOCAL_RADIUS: i64 = FAR_BANK_DISTANCE + (u8::MAX as i64 / 2 + 1) * SPAWN_SLOT_PITCH;

impl SpawnFrame {
    /// Where a frame origin may land: the tile's half-span pulled in by
    /// [`LAYOUT_LOCAL_RADIUS`], so every placed point lands on the tile.
    fn origin_bound() -> i64 {
        let half_m = crab_world::terrain::TerrainGrid::gcr().half_span_min();
        let bound = meters_to_grid(half_m) - LAYOUT_LOCAL_RADIUS;
        assert!(
            bound > 0,
            "GCR tile ({half_m} m half-span) cannot fit the spawn layout \
             (local radius {LAYOUT_LOCAL_RADIUS} grid units)"
        );
        bound
    }

    fn draw(rng: &mut ChaCha8Rng, sally: bool) -> Self {
        use rand::Rng;
        let origin = if sally {
            use rand::seq::SliceRandom;
            let sites = crab_world::terrain::TerrainGrid::gcr().sally_starts();
            let site = sites
                .choose(rng)
                .expect("the terrain needs level Sally starts");
            Pos::from_meters(site.x, site.y)
        } else {
            let bound = Self::origin_bound();
            Pos {
                x: rng.gen_range(-bound..=bound),
                z: rng.gen_range(-bound..=bound),
            }
        };
        Self {
            origin,
            rot: rng.gen_range(0..trig::TURN),
        }
    }

    /// Layout-local → world: rotate by `rot`, then translate to the origin.
    fn place(&self, lx: i64, lz: i64) -> Pos {
        let (x, z) = rotate(lx, lz, self.rot);
        Pos {
            x: self.origin.x + x,
            z: self.origin.z + z,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlayerStatus {
    InPlay,
    Extracted,
}

impl PlayerStatus {
    /// The vehicle-boarding ability gate — the ONE formula; the host's intent filter and the
    /// client's toggle both consult it. Extracted is out of the round.
    pub fn may_board(self) -> bool {
        self == PlayerStatus::InPlay
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Pos {
    pub x: i64,
    pub z: i64,
}

impl Pos {
    /// This position in meters, as `(x, z)` — THE fixed-point→meters rule (`coord / UNIT`),
    /// stated once so the render/bridge/probe conversions can't drift. The f32 view is for
    /// presentation and diagnostics only; sim logic never reads it back.
    pub fn to_meters(self) -> (f32, f32) {
        (self.x as f32 / UNIT as f32, self.z as f32 / UNIT as f32)
    }

    /// Inverse of [`Pos::to_meters`]: meters onto the fixed-point grid (truncating,
    /// not rounding).
    pub fn from_meters(x_m: f32, z_m: f32) -> Self {
        Pos {
            x: meters_to_grid(x_m),
            z: meters_to_grid(z_m),
        }
    }

    /// This position relative to `origin`, in meters — THE render-frame conversion
    /// (rl#354). Subtract on the i64 grid FIRST, then convert: the difference is
    /// small near the origin, so the f32 keeps the grid's full 10 µm resolution.
    /// Converting each side to f32 first quantizes at ~0.5–1.3 mm out at the
    /// rl#305 locales — a large fraction of the 0.051 m player's per-tick walking
    /// step, rendered as nearby-ground judder.
    pub fn rel_meters(self, origin: Pos) -> (f32, f32) {
        Pos {
            x: self.x - origin.x,
            z: self.z - origin.z,
        }
        .to_meters()
    }

    /// Absolute meters at f64 — for terrain sampling
    /// ([`crab_world::terrain::TerrainGrid::height_f64`]), where f32's ~1 mm
    /// quantization at the far locales is the rl#354 stair-step.
    pub fn to_meters_f64(self) -> (f64, f64) {
        (self.x as f64 / UNIT as f64, self.z as f64 / UNIT as f64)
    }
}

/// Scalar leg of [`Pos::from_meters`].
pub fn meters_to_grid(m: f32) -> i64 {
    (m * UNIT as f32) as i64
}

/// [`meters_to_grid`] at f64 — for heights that ride the f64 terrain sampler (rl#355).
pub fn meters_to_grid_f64(m: f64) -> i64 {
    (m * UNIT as f64) as i64
}

/// Meters-per-second onto the per-tick velocity grid — THE m/s → sim-velocity rule
/// (rl#355), stated once so the craft-velocity bridge cannot drift from the sim's own
/// speed constants.
pub fn mps_to_grid_per_tick(mps: f64) -> i64 {
    (mps * UNIT as f64 / TICK_HZ as f64) as i64
}

/// Terrain surface height under a sim point, grid units — the airborne walker's ground
/// reference (rl#355), and the ONE sampling route: the craft-altitude bridge
/// (`pilot_shadows`) reads it too, so the altitude handed off is measured against the
/// same surface the sim will land the walker on. Samples the committed GCR bake (the
/// one world every peer ships, already this sim's spawn-bounds source) at f64, the
/// same entry the render path uses.
pub fn ground_at(pos: Pos) -> i64 {
    let (x, z) = pos.to_meters_f64();
    meters_to_grid_f64(crab_world::terrain::TerrainGrid::gcr().height_f64(x, z))
}

/// A walker's carried velocity, grid units per tick (rl#355). `y` is vertical.
/// Airborne it IS the motion (ballistic — the plane-exit handoff sails on it); grounded
/// it is the record of the last step, so a jump or slide inherits walk/sprint pace, and
/// a slide decays it in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Vel {
    pub x: i64,
    pub y: i64,
    pub z: i64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Player {
    pos: Pos,
    yaw: i32,
    status: PlayerStatus,
    /// Feet height above the terrain surface, grid units. 0 = grounded (glued to the
    /// surface, the pre-rl#355 invariant); > 0 = airborne, integrating under gravity.
    alt: i64,
    vel: Vel,
    /// Mid-skid (rl#368). State, not a derivation: the entry boost is
    /// edge-triggered on it (a held slide across a jump's touchdown must not
    /// re-boost — compounding boosts are an unbounded-speed exploit), and the
    /// render layer reads it for the first-person eye dip and avatar lean.
    sliding: bool,
    jump: JumpWindows,
}

/// The two jump-forgiveness windows (rl#367), ticks left in each: `coyote` opens on
/// every grounded tick so a JUMP shortly after the ground falls away still lifts
/// off; `buffer` opens on an airborne JUMP so a press shortly before touchdown fires
/// on the first grounded tick.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct JumpWindows {
    pub coyote: u8,
    pub buffer: u8,
}

impl Player {
    pub(crate) fn from_parts(
        pos: Pos,
        yaw: i32,
        status: PlayerStatus,
        alt: i64,
        vel: Vel,
        sliding: bool,
        jump: JumpWindows,
    ) -> Self {
        Self {
            pos,
            yaw,
            status,
            alt,
            vel,
            sliding,
            jump,
        }
    }

    /// A grounded, motionless walker — every spawn starts here.
    pub(crate) fn standing(pos: Pos, yaw: i32, status: PlayerStatus) -> Self {
        Self::from_parts(
            pos,
            yaw,
            status,
            0,
            Vel::default(),
            false,
            JumpWindows::default(),
        )
    }

    fn move_on_tile(&mut self) {
        let edge =
            meters_to_grid_f64(crab_world::terrain::TerrainGrid::gcr().half_span_min() as f64);
        for (pos, vel) in [
            (&mut self.pos.x, &mut self.vel.x),
            (&mut self.pos.z, &mut self.vel.z),
        ] {
            *pos += *vel;
            if pos.abs() >= edge {
                *pos = (*pos).clamp(-edge, edge);
                *vel = 0;
            }
        }
    }

    fn liftoff(&mut self) {
        self.vel.y = JUMP_SPEED;
        self.alt = self.alt.max(1);
        self.jump = JumpWindows::default();
    }

    pub fn pos(self) -> Pos {
        self.pos
    }
    pub fn yaw(self) -> i32 {
        self.yaw
    }
    pub fn status(self) -> PlayerStatus {
        self.status
    }
    pub fn alt(self) -> i64 {
        self.alt
    }
    pub fn sliding(self) -> bool {
        self.sliding
    }
    pub fn vel(self) -> Vel {
        self.vel
    }
    pub fn jump(self) -> JumpWindows {
        self.jump
    }
}

/// A piloting player's craft pose in sim space, fed to [`Sim::step`] each tick: while a
/// player flies, its ONE position is the craft's, so stepping out resumes on foot right
/// there. Clients see the resulting player pos.
#[derive(Debug, Clone, Copy)]
pub struct PilotPose {
    pub kind: VehicleKind,
    pub pos: Pos,
    pub yaw: i32,
    /// Craft height above the terrain surface, grid units — may be briefly negative
    /// (a craft dipping through the sheet); the sim's adopt clamps. Mirrored into the
    /// walker every piloted tick so that stepping out mid-air resumes on foot AT the
    /// craft's altitude (rl#355).
    pub alt: i64,
    /// Craft velocity, grid units per tick — the momentum-handoff feed (rl#355): the
    /// walker's carried velocity mirrors it while piloting, so the tick the pilot
    /// steps out it sails ballistically with exactly the craft's last velocity.
    pub vel: Vel,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lane {
    Absent = 0,
    Blocked = 1,
    Clear = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Attempt {
    pub tick: u64,
    pub hit: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    FarBank,
    Switchback,
}

impl Route {
    pub(crate) fn forecast(self) -> u64 {
        match self {
            Self::FarBank => TICK_HZ * 3 / 2,
            Self::Switchback => 7 * TICK_HZ / 10,
        }
    }

    fn pickup(self) -> (i64, i64) {
        match self {
            Self::FarBank => (0, FAR_BANK_DISTANCE),
            Self::Switchback => (7 * UNIT / 10, 19 * UNIT / 10),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractionPoint {
    pub route: Route,
    pub(crate) pos: Pos,
    pub gate_yaw: u16,
    pub inbound: bool,
    pub hatchling_saved: bool,
    pub lane: Lane,
    pub rattle: Option<Attempt>,
    pub drop_line: Option<Attempt>,
    pub(crate) line_arrival: Option<u64>,
}

impl ExtractionPoint {
    pub const HALF_WIDTH: i64 = UNIT * 6 / 10;
    pub const HEIGHT: i64 = UNIT * 12 / 10;

    pub fn rattled_at(self) -> Option<u64> {
        self.rattle.filter(|a| a.hit).map(|a| a.tick)
    }

    pub fn drawing_sally(self, tick: u64) -> bool {
        self.rattled_at().is_some_and(|t| tick - t < 8 * TICK_HZ)
    }

    pub const SNAPPER_REACH: i64 = 8 * UNIT / 100;

    pub fn behind_pickup(self, side: i64, forward: i64) -> Pos {
        let (x, z) = rotate(side, forward, self.gate_yaw.into());
        Pos {
            x: self.pos.x.saturating_sub(x),
            z: self.pos.z.saturating_sub(z),
        }
    }

    pub fn snapper(self) -> Option<Pos> {
        (self.route == Route::FarBank).then(|| self.behind_pickup(0, 9 * UNIT / 10))
    }

    pub fn hatchling(self) -> Option<Pos> {
        (self.route == Route::FarBank && !self.hatchling_saved)
            .then(|| self.behind_pickup(24 * UNIT / 100, 9 * UNIT / 10))
    }

    pub fn gate(self) -> Pos {
        let (side, forward) = self.route.pickup();
        self.behind_pickup(side, forward - GATE_DISTANCE)
    }

    // Far Bank takes about 33 seconds on foot. The low pass takes about six.
    pub const LINE_TICKS: u64 = 30 * TICK_HZ;

    pub fn at_post(self, runner: Player) -> bool {
        Self::in_reach(runner, self.pos)
    }

    fn in_reach(runner: Player, target: Pos) -> bool {
        runner.alt == 0
            && within(
                runner.pos.x,
                runner.pos.z,
                target.x,
                target.z,
                EXTRACT_RADIUS,
            )
    }

    pub fn within_line_sprint(self, pos: Pos) -> bool {
        let reach = EXTRACT_RADIUS + SPRINT_SPEED * (Self::LINE_TICKS - 1) as i64;
        within(pos.x, pos.z, self.pos.x, self.pos.z, reach)
    }

    pub fn line_in_flight(self, tick: u64) -> bool {
        self.line_arrival.is_some_and(|arrival| tick < arrival)
    }

    pub fn line_age(self, tick: u64) -> Option<u64> {
        tick.checked_sub(self.line_arrival?)
    }

    pub fn line_open(self, tick: u64) -> bool {
        self.line_age(tick)
            .is_some_and(|age| age < Self::LINE_TICKS)
    }

    fn crossing_ticks(self, plane: &PilotPose) -> Option<u64> {
        if plane.kind != VehicleKind::Plane {
            return None;
        }
        let gate = self.gate();
        let (x, z) = rotate(
            plane.pos.x - gate.x,
            plane.pos.z - gate.z,
            -i32::from(self.gate_yaw),
        );
        let (vx, vz) = rotate(plane.vel.x, plane.vel.z, -i32::from(self.gate_yaw));
        if z >= 0 || vz <= 0 || -z > vz * self.route.forecast() as i64 {
            return None;
        }
        // Compare at the fractional crossing tick (-z / vz), even on a fast pass.
        let y = ground_at(plane.pos) + plane.alt - ground_at(gate);
        let through = (x * vz - z * vx).abs() <= Self::HALF_WIDTH * vz
            && (0..=Self::HEIGHT * vz).contains(&(y * vz - z * plane.vel.y));
        through.then(|| (-z as u64).div_ceil(vz as u64))
    }

    pub fn pos(self) -> Pos {
        self.pos
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Ongoing,
    Extracted,
    PlaneStrike,
}

#[derive(Debug, Clone)]
pub struct Sim {
    tick: u64,
    players: BTreeMap<PlayerId, Player>,
    extraction: ExtractionPoint,
    outcome: Outcome,
    rng: ChaCha8Rng,
    restart_held: bool,
    spawn_frame: SpawnFrame,
    config: RoundConfig,
}

#[derive(Debug, Clone)]
struct RoundConfig {
    sally: bool,
    seed: u64,
    players: Vec<PlayerId>,
}

impl Sim {
    pub fn new(seed: u64, players: &[PlayerId]) -> Self {
        Self::for_game(seed, players, false)
    }

    pub(crate) fn for_game(seed: u64, players: &[PlayerId], sally: bool) -> Self {
        let mut sorted: Vec<PlayerId> = players.to_vec();
        sorted.sort();
        sorted.dedup();
        let config = RoundConfig {
            sally,
            seed,
            players: sorted,
        };
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let (spawn_frame, players, extraction) =
            Self::spawn_state(&config, &mut rng, Route::FarBank);
        log_spawn(seed, &spawn_frame, extraction, "round");
        Self {
            tick: 0,
            players,
            extraction,
            outcome: Outcome::Ongoing,
            rng,
            restart_held: false,
            spawn_frame,
            config,
        }
    }

    fn reset(&mut self) {
        // The rng is deliberately NOT reseeded here: each restart draws the NEXT
        // frame off the seed's stream (rl#305) — reseeding would replay the same
        // frame every restart.
        let route = match (self.outcome, self.extraction.route) {
            (Outcome::Extracted, Route::FarBank) => Route::Switchback,
            (Outcome::Extracted, Route::Switchback) => Route::FarBank,
            (_, route) => route,
        };
        let (frame, players, extraction) = Self::spawn_state(&self.config, &mut self.rng, route);
        log_spawn(self.config.seed, &frame, extraction, "restart");
        self.spawn_frame = frame;
        self.players = players;
        self.extraction = extraction;
        self.outcome = Outcome::Ongoing;
    }

    /// A mid-round joiner takes its roster slot on the run's spawn line (the frame's
    /// local z=0 line, rl#305).
    pub fn spawn_joining_player(&mut self, pid: PlayerId) {
        if self.players.contains_key(&pid) {
            return;
        }
        self.config.players.push(pid);
        self.config.players.sort();
        self.config.players.dedup();
        let idx = self
            .config
            .players
            .iter()
            .position(|p| *p == pid)
            .unwrap_or(0) as i64;
        let n = self.config.players.len() as i64;
        let x = (idx - n / 2) * SPAWN_SLOT_PITCH;
        self.players.insert(
            pid,
            Player::standing(
                self.spawn_frame.place(x, 0),
                self.spawn_frame.rot,
                PlayerStatus::InPlay,
            ),
        );
    }

    pub fn sally_spawn(&self) -> (Pos, f32) {
        (
            self.extraction.gate(),
            trig_client::turns_to_radians(self.spawn_frame.rot),
        )
    }

    pub(crate) fn update_lane(&mut self, clear: bool, strike: bool) {
        if self.outcome != Outcome::Ongoing || self.extraction.lane == Lane::Absent {
            return;
        }
        if strike {
            self.finish(Outcome::PlaneStrike);
        } else {
            self.extraction.lane = if clear { Lane::Clear } else { Lane::Blocked };
        }
    }

    fn finish(&mut self, outcome: Outcome) {
        self.outcome = outcome;
        self.extraction.inbound = false;
        for player in self.players.values_mut() {
            player.vel = Vel::default();
        }
    }

    pub fn has_player(&self, pid: PlayerId) -> bool {
        self.players.contains_key(&pid)
    }

    pub fn despawn_departed_player(&mut self, pid: PlayerId) {
        self.players.remove(&pid);
        self.config.players.retain(|p| *p != pid);
    }

    fn spawn_state(
        cfg: &RoundConfig,
        rng: &mut ChaCha8Rng,
        route: Route,
    ) -> (SpawnFrame, BTreeMap<PlayerId, Player>, ExtractionPoint) {
        let frame = SpawnFrame::draw(rng, cfg.sally);
        let mut map = BTreeMap::new();
        let n = cfg.players.len() as i64;
        for (i, &id) in cfg.players.iter().enumerate() {
            let x = (i as i64 - n / 2) * SPAWN_SLOT_PITCH;
            map.insert(
                id,
                // Facing local +z — the party opens looking at the gate,
                // whatever heading the frame drew.
                Player::standing(frame.place(x, 0), frame.rot, PlayerStatus::InPlay),
            );
        }
        let (side, forward) = route.pickup();
        let extraction = ExtractionPoint {
            route,
            pos: frame.place(side, forward),
            gate_yaw: frame.rot as u16,
            inbound: false,
            lane: if cfg.sally {
                Lane::Blocked
            } else {
                Lane::Absent
            },
            rattle: None,
            drop_line: None,
            line_arrival: None,
            hatchling_saved: false,
        };
        (frame, map, extraction)
    }

    fn participant_ids(&self) -> impl Iterator<Item = PlayerId> + '_ {
        self.players.keys().copied()
    }

    fn require_complete_inputs(&self, inputs: &BTreeMap<PlayerId, Input>) {
        for id in self.participant_ids() {
            assert!(
                inputs.contains_key(&id),
                "tick input incomplete: no input for {id:?} (have {:?}); defaulting \
                 to neutral would desync peers — refusing",
                inputs.keys().collect::<Vec<_>>(),
            );
        }
    }

    pub fn step(
        &mut self,
        inputs: &BTreeMap<PlayerId, Input>,
        pilots: &BTreeMap<PlayerId, PilotPose>,
    ) -> bool {
        self.require_complete_inputs(inputs);
        self.tick += 1;

        let restart_now = inputs.values().any(|i| i.pressed(buttons::RESTART));
        let restart_edge = restart_now && !self.restart_held;
        self.restart_held = restart_now;
        if restart_edge {
            self.reset();
            return true;
        }

        if self.outcome != Outcome::Ongoing {
            return false;
        }

        let snapper = self.extraction.snapper();
        for (id, p) in self.players.iter_mut() {
            if p.status != PlayerStatus::InPlay {
                continue;
            }
            let inp = inputs[id];
            Self::advance_player(p, inp, snapper);
        }

        // A piloting player IS its craft (rl#258): its walker rides the craft's sim-space
        // shadow — one position whichever form the entity wears — so extraction range
        // and stepping out resume from where the craft actually is.
        for (id, pp) in pilots {
            if let Some(p) = self.players.get_mut(id) {
                p.pos = pp.pos;
                p.yaw = pp.yaw;
                // The momentum handoff (rl#355): every piloted tick mirrors the
                // craft's altitude and velocity into the walker, so the tick the
                // pilot steps out (drops from this feed) the airborne integrator
                // above takes over from EXACTLY the craft's last state — no seam.
                p.alt = pp.alt.max(0);
                p.vel = pp.vel;
                p.jump = JumpWindows::default();
                if p.alt == 0 {
                    // Grounded ⇒ no vertical motion — the one invariant every other
                    // grounded site (touchdown, walk, slide) also maintains; a craft
                    // descending INTO the ground must not park a stale vy here.
                    p.vel.y = 0;
                }
            }
        }

        let mut caught = false;
        for (id, p) in self.players.iter_mut() {
            if p.status != PlayerStatus::InPlay {
                continue;
            }
            if let Some(pose) = pilots.get(id) {
                if pose.kind == VehicleKind::Plane && inputs[id].pressed(buttons::DROP_LINE) {
                    let crossing = self.extraction.crossing_ticks(pose);
                    if let Some(delay) = crossing
                        && !self.extraction.line_open(self.tick)
                    {
                        let arrival = self.tick + delay;
                        // A second pilot can beat a pending delivery, never postpone it.
                        self.extraction.line_arrival = Some(
                            self.extraction
                                .line_arrival
                                .filter(|&t| t > self.tick)
                                .map_or(arrival, |t| t.min(arrival)),
                        );
                    }
                    self.extraction.drop_line = Some(Attempt {
                        tick: self.tick,
                        hit: crossing.is_some()
                            || self
                                .extraction
                                .drop_line
                                .is_some_and(|a| a.tick == self.tick && a.hit),
                    });
                }
                continue;
            }
            if inputs[id].pressed(buttons::ACTION)
                && self.extraction.line_open(self.tick)
                && self.extraction.at_post(*p)
            {
                p.status = PlayerStatus::Extracted;
                caught = true;
            } else if inputs[id].pressed(buttons::ACTION)
                && self
                    .extraction
                    .hatchling()
                    .is_some_and(|pos| ExtractionPoint::in_reach(*p, pos))
            {
                self.extraction.hatchling_saved = true;
            } else if inputs[id].pressed(buttons::RATTLE)
                && self.extraction.lane != Lane::Absent
                && self.extraction.rattled_at().is_none()
            {
                self.extraction.rattle = Some(Attempt {
                    tick: self.tick,
                    hit: self.extraction.lane == Lane::Blocked
                        && p.alt == 0
                        && within(
                            p.pos.x,
                            p.pos.z,
                            self.spawn_frame.origin.x,
                            self.spawn_frame.origin.z,
                            UNIT / 2,
                        ),
                });
            }
        }

        if caught {
            self.finish(Outcome::Extracted);
        } else {
            self.extraction.inbound = pilots.iter().any(|(id, pose)| {
                self.has_player(*id) && self.extraction.crossing_ticks(pose).is_some()
            });
        }
        false
    }

    fn advance_player(p: &mut Player, inp: Input, snapper: Option<Pos>) {
        let dyaw =
            (inp.look_yaw as i64 * MAX_YAW_TURNS_PER_TICK as i64 / Input::AXIS_SCALE as i64) as i32;
        p.yaw = trig::wrap_turns(p.yaw + dyaw);

        if p.alt > 0 {
            // Releasing SLIDE mid-air re-arms the entry boost; holding it through a
            // jump keeps the skid armed so touchdown re-entry is boost-free.
            p.sliding &= inp.pressed(buttons::SLIDE);
            let jump = inp.pressed(buttons::JUMP);
            p.jump.buffer = if jump {
                JUMP_BUFFER_TICKS
            } else {
                p.jump.buffer.saturating_sub(1)
            };
            if jump && p.jump.coyote > 0 {
                p.liftoff();
            }
            p.jump.coyote = p.jump.coyote.saturating_sub(1);
            // Airborne (rl#355): ballistic — the carried velocity IS the motion, no
            // air control (the spec: sail with the craft's velocity and fall). The
            // altitude is terrain-relative, so integrate in absolute height and
            // re-express over the terrain under the new spot.
            let ground_before = ground_at(p.pos);
            p.move_on_tile();
            // One carve-out from "no air control" (rl#367): holding JUMP shapes the
            // arc's height and hang — never steering. Released, and every airborne
            // state without JUMP (the whole plane-exit handoff, rl#355), falls under
            // the ONE shared gravity.
            p.vel.y -= if jump && p.vel.y > -JUMP_HANG_SPEED {
                JUMP_RISE_GRAVITY
            } else {
                GRAVITY_PER_TICK2
            };
            let abs_y = ground_before + p.alt + p.vel.y;
            p.alt = abs_y - ground_at(p.pos);
            if p.alt <= 0 {
                // Touchdown: glue back to the surface. The horizontal momentum
                // survives the landing tick so a held slide catches it next tick;
                // otherwise walking overwrites it with the axes.
                p.alt = 0;
                p.vel.y = 0;
            }
            return;
        }

        let ground_before = ground_at(p.pos);
        let speed2 = dist2_i128(p.vel.x, p.vel.z);
        let min = SLIDE_MIN_SPEED as i128;
        if inp.pressed(buttons::SLIDE) && speed2 > min * min {
            // Sliding (rl#355): a committed skid — the move axes are surrendered and
            // the carried momentum decays under friction until it drops to near
            // walking pace. Look stays live (handled above), steering does not.
            let sprint = SPRINT_SPEED as i128;
            if !p.sliding && speed2 <= sprint * sprint {
                // Entry burst (rl#368) — see [`SLIDE_BOOST_NUM`].
                p.vel.x = p.vel.x * SLIDE_BOOST_NUM / SLIDE_BOOST_DEN;
                p.vel.z = p.vel.z * SLIDE_BOOST_NUM / SLIDE_BOOST_DEN;
            }
            p.sliding = true;
            p.vel.x = p.vel.x * SLIDE_KEEP_NUM / SLIDE_KEEP_DEN;
            p.vel.z = p.vel.z * SLIDE_KEEP_NUM / SLIDE_KEEP_DEN;
            p.vel.y = 0;
        } else {
            p.sliding = false;
            // Walking: direct-drive axes, sprint scales the pace. The step is recorded
            // as the carried velocity so a jump (or slide entry) inherits walk/sprint
            // speed.
            let (sin, cos) = trig::sin_cos(p.yaw);
            let strafe = inp.move_strafe as i64;
            let forward = inp.move_forward as i64;
            let vx = sin * forward + cos * strafe;
            let vz = cos * forward - sin * strafe;
            let denom = Input::AXIS_SCALE as i64 * trig::ONE as i64;
            let speed = if inp.pressed(buttons::SPRINT) {
                SPRINT_SPEED
            } else {
                PLAYER_SPEED
            };
            p.vel.x = vx * speed / denom;
            p.vel.z = vz * speed / denom;
            p.vel.y = 0;
        }
        if let Some(c) = snapper {
            let dx = p.pos.x - c.x;
            let dz = p.pos.z - c.z;
            let next = dist2_i128(dx + p.vel.x, dz + p.vel.z);
            // The claws catch inward steps. A runner landing inside can always walk out.
            if next <= (ExtractionPoint::SNAPPER_REACH as i128).pow(2) && next < dist2_i128(dx, dz)
            {
                p.vel = Vel::default();
                p.sliding = false;
            }
        }
        p.move_on_tile();
        // A grounded step absorbs terrain drops up to [`STEP_DOWN_MAX`]; past that the
        // ground fell away — go airborne from the old height instead of snapping down
        // the face, the same regime the jump lands through.
        let drop = ground_before - ground_at(p.pos);
        if drop > STEP_DOWN_MAX {
            p.alt = drop;
        }
        p.jump.coyote = COYOTE_TICKS;
        if inp.pressed(buttons::JUMP) || p.jump.buffer > 0 {
            // Liftoff — from walk, sprint AND slide alike (rl#355; a slide-jump keeps
            // the skid's decayed momentum). Holding jump re-fires on every touchdown
            // (auto-hop) — a feel choice, not an edge-detect omission.
            p.liftoff();
        }
    }

    pub(crate) fn predict_player(&mut self, id: PlayerId, inp: Input) {
        if self.outcome != Outcome::Ongoing {
            return;
        }
        if let Some(p) = self.players.get_mut(&id)
            && p.status == PlayerStatus::InPlay
        {
            Self::advance_player(p, inp, self.extraction.snapper());
        }
    }

    pub fn state_hash(&self) -> u64 {
        let Sim {
            tick,
            players,
            extraction,
            outcome,
            rng,
            restart_held,
            spawn_frame,
            config: _,
        } = self;

        // The hash covers exactly the state a snapshot ships and a peer adopts
        // ([`Self::core_snapshot`]/[`Self::apply_core_snapshot`]) — the SHARED world.
        // Host-private machinery (rng stream, restart latch, spawn frame) is
        // deliberately excluded: an adopt-only client never replicates it,
        // and each peer draws its own seed (rl#305), so hashing it would make two
        // peers' hashes differ on every tick from 0.
        // Divergence there still surfaces here one draw later, through the
        // extraction/players it produces.
        let _ = (rng, restart_held, spawn_frame);
        let mut h = Fnv::new();
        h.write(&tick.to_le_bytes());
        for (id, player) in players.iter() {
            let Player {
                pos,
                yaw,
                status,
                alt,
                vel,
                sliding,
                jump: JumpWindows { coyote, buffer },
            } = player;
            h.write(&[id.0]);
            h.write(&pos_bytes(*pos));
            h.write(&yaw.to_le_bytes());
            h.write(&[status.tag()]);
            h.write(&alt.to_le_bytes());
            let Vel { x, y, z } = vel;
            h.write(&x.to_le_bytes());
            h.write(&y.to_le_bytes());
            h.write(&z.to_le_bytes());
            h.write(&[*sliding as u8, *coyote, *buffer]);
        }
        let ExtractionPoint {
            route,
            pos,
            gate_yaw,
            inbound,
            lane,
            rattle,
            drop_line,
            line_arrival,
            hatchling_saved,
        } = extraction;
        h.write(&line_arrival.unwrap_or_default().to_le_bytes());
        h.write(&[*lane as u8]);
        for attempt in [rattle, drop_line] {
            h.write(&attempt.map_or(0, |a| a.tick).to_le_bytes());
            h.write(&[attempt.is_some_and(|a| a.hit) as u8]);
        }
        h.write(&gate_yaw.to_le_bytes());
        h.write(&[*route as u8, *inbound as u8, *hatchling_saved as u8]);
        h.write(&pos_bytes(*pos));
        h.write(&[outcome.tag()]);
        h.finish()
    }

    pub fn rng(&mut self) -> &mut ChaCha8Rng {
        &mut self.rng
    }

    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn players(&self) -> impl Iterator<Item = (PlayerId, Player)> + '_ {
        self.players.iter().map(|(&id, &p)| (id, p))
    }

    pub fn player(&self, id: PlayerId) -> Option<Player> {
        self.players.get(&id).copied()
    }

    pub fn extraction(&self) -> ExtractionPoint {
        self.extraction
    }

    pub fn outcome(&self) -> Outcome {
        self.outcome
    }

    pub fn core_snapshot(&self) -> CoreSnapshot {
        let Sim {
            tick,
            players,
            extraction,
            outcome,
            rng: _,
            restart_held: _,
            spawn_frame: _,
            config,
        } = self;
        CoreSnapshot {
            tick: *tick,
            players: players.clone(),
            // Per-run state since rl#305 (the host draws the layout from its own
            // seed), so it rides the snapshot like every other host-owned fact — a
            // client's locally-derived extraction is a placeholder until this lands.
            extraction: *extraction,
            outcome: *outcome,
            roster: config.players.clone(),
            // Input watermarks are SERVER coordination metadata, not sim state — the sim holds
            // none. [`crate::server::Server::step_next`] stamps them; the client's `ClientSim`
            // stashes + re-stamps them for its mirror re-emit.
            input_next: std::collections::BTreeMap::new(),
        }
    }

    pub fn apply_core_snapshot(&mut self, snapshot: CoreSnapshot) {
        let CoreSnapshot {
            tick,
            players,
            extraction,
            outcome,
            roster,
            // Coordination metadata, not sim state — the client's `ClientSim` stashes it
            // (prediction-window prune + mirror re-emit) before handing the snapshot here.
            input_next: _,
        } = snapshot;
        self.tick = tick;
        self.players = players;
        self.extraction = extraction;
        self.outcome = outcome;
        self.config.players = roster;
    }
}

fn dist2_i128(dx: i64, dz: i64) -> i128 {
    let dx = dx as i128;
    let dz = dz as i128;
    dx * dx + dz * dz
}

fn within(ax: i64, az: i64, bx: i64, bz: i64, r: i64) -> bool {
    dist2_i128(ax - bx, az - bz) <= (r as i128) * (r as i128)
}

pub use super::cordic::{trig, trig_client};

#[cfg(test)]
mod tests {
    use super::*;

    fn players(n: u8) -> Vec<PlayerId> {
        (0..n).map(PlayerId).collect()
    }

    fn neutral_for(sim: &Sim) -> BTreeMap<PlayerId, Input> {
        sim.participant_ids()
            .map(|id| (id, Input::default()))
            .collect()
    }

    /// Step with nobody piloting.
    fn step_on_foot(sim: &mut Sim, inputs: &BTreeMap<PlayerId, Input>) -> bool {
        sim.step(inputs, &BTreeMap::new())
    }

    fn catch_line(sim: &mut Sim, runner: PlayerId) {
        sim.extraction.line_arrival = Some(sim.tick + 1);
        sim.players.get_mut(&runner).unwrap().pos = sim.extraction.pos;
        let mut inputs = neutral_for(sim);
        inputs.insert(runner, Input::new(0.0, 0.0, 0.0, buttons::ACTION));
        step_on_foot(sim, &inputs);
    }

    /// Step with player 0 riding the fed craft state — the rl#355 handoff driver.
    fn step_piloted(sim: &mut Sim, alt: i64, vel: Vel) {
        let pilot = sim.player(PlayerId(0)).unwrap();
        let pilots = BTreeMap::from([(
            PlayerId(0),
            PilotPose {
                kind: VehicleKind::Plane,
                pos: pilot.pos(),
                yaw: pilot.yaw(),
                alt,
                vel,
            },
        )]);
        sim.step(&neutral_for(sim), &pilots);
    }

    #[test]
    fn sprint_stays_on_the_tile() {
        let mut sim = Sim::new(268, &players(1));
        sim.players.get_mut(&PlayerId(0)).unwrap().pos =
            sim.spawn_frame.place(2 * SPAWN_SLOT_PITCH, 0);
        let inputs = BTreeMap::from([(PlayerId(0), Input::new(0.0, 1.0, 0.0, buttons::SPRINT))]);
        for _ in 0..2571 {
            step_on_foot(&mut sim, &inputs);
        }
        let p = sim.player(PlayerId(0)).unwrap();
        assert_eq!(p.pos.z, 15_345 * UNIT);
        assert_eq!(p.alt, 0);
        assert_eq!(p.vel.z, 0);
        step_on_foot(&mut sim, &inputs);
        let next = sim.player(PlayerId(0)).unwrap();
        assert_eq!(next.pos.z, p.pos.z);
        assert_ne!(next.pos.x, p.pos.x);
        assert_eq!(next.pos.x - p.pos.x, p.vel.x);
    }

    #[test]
    fn craft_exit_lands_inside_each_edge_and_can_walk_back() {
        let mut sim = Sim::new(1, &players(1));
        let id = PlayerId(0);
        for (x, z) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
            let edge =
                meters_to_grid_f64(crab_world::terrain::TerrainGrid::gcr().half_span_min() as f64);
            let start = edge - if x == 0 { 4 } else { 3 } * UNIT;
            let pilot = PilotPose {
                kind: VehicleKind::Plane,
                pos: Pos {
                    x: x * start,
                    z: z * start,
                },
                yaw: 0,
                alt: 10 * UNIT,
                vel: Vel {
                    x: x * 2 * UNIT,
                    y: 0,
                    z: z * 2 * UNIT,
                },
            };
            let idle = neutral_for(&sim);
            sim.step(&idle, &BTreeMap::from([(id, pilot)]));
            for _ in 0..2 {
                step_on_foot(&mut sim, &idle);
            }
            let p = sim.player(id).unwrap();
            assert!(p.alt > 0);
            assert_eq!(
                p.pos,
                Pos {
                    x: x * edge,
                    z: z * edge
                }
            );
            assert_eq!((p.vel.x, p.vel.z), (0, 0));
            for _ in 0..60 {
                step_on_foot(&mut sim, &idle);
            }
            let landed = sim.player(id).unwrap();
            assert_eq!(landed.alt, 0);
            assert_eq!(landed.pos, p.pos);
            let back = Input::from_axes(-x as f32, -z as f32);
            step_on_foot(&mut sim, &BTreeMap::from([(id, back)]));
            let pos = sim.player(id).unwrap().pos;
            assert!(pos.x.abs().max(pos.z.abs()) < edge);
        }
    }

    #[test]
    fn sprint_outpaces_walk_and_slide_rides_the_momentum_out() {
        let mut sim = Sim::new(11, &players(2));
        let start0 = sim.player(PlayerId(0)).unwrap().pos();
        let start1 = sim.player(PlayerId(1)).unwrap().pos();
        for _ in 0..10 {
            let mut inputs = neutral_for(&sim);
            inputs.insert(PlayerId(0), Input::new(0.0, 1.0, 0.0, buttons::SPRINT));
            inputs.insert(PlayerId(1), Input::from_axes(0.0, 1.0));
            step_on_foot(&mut sim, &inputs);
        }
        let d = |a: Pos, b: Pos| dist2_i128(b.x - a.x, b.z - a.z);
        let sprint_d = d(start0, sim.player(PlayerId(0)).unwrap().pos());
        let walk_d = d(start1, sim.player(PlayerId(1)).unwrap().pos());
        assert!(
            sprint_d > walk_d * 3 && sprint_d < walk_d * 4,
            "sprint is 1.8× walk, so 10 ticks cover 3.24× the squared distance \
             (got {sprint_d} vs {walk_d})"
        );

        // Neutral axes + SLIDE: the sprint momentum carries the skid, decaying, and
        // the walker keeps moving with NO axis input.
        let mid = sim.player(PlayerId(0)).unwrap();
        let first_step = {
            let mut inputs = neutral_for(&sim);
            inputs.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::SLIDE));
            step_on_foot(&mut sim, &inputs);
            d(mid.pos(), sim.player(PlayerId(0)).unwrap().pos())
        };
        assert!(first_step > 0, "the slide keeps moving on carried momentum");
        // Held long enough, friction bleeds it below the cutoff and the skid ends:
        // with the axes still neutral the walker stops.
        for _ in 0..120 {
            let mut inputs = neutral_for(&sim);
            inputs.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::SLIDE));
            step_on_foot(&mut sim, &inputs);
        }
        let end = sim.player(PlayerId(0)).unwrap().pos();
        let mut inputs = neutral_for(&sim);
        inputs.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::SLIDE));
        step_on_foot(&mut sim, &inputs);
        assert_eq!(
            end,
            sim.player(PlayerId(0)).unwrap().pos(),
            "below the slide cutoff the skid is over — neutral axes hold still"
        );
    }

    #[test]
    fn slide_jump_lifts_off_with_the_skid_momentum() {
        let mut sim = Sim::new(23, &players(1));
        for _ in 0..5 {
            let mut inputs = neutral_for(&sim);
            inputs.insert(PlayerId(0), Input::new(0.0, 1.0, 0.0, buttons::SPRINT));
            step_on_foot(&mut sim, &inputs);
        }
        // One sliding tick, then jump out of the skid: the liftoff carries the
        // DECAYED slide velocity, not a fresh axis step.
        let mut slide = neutral_for(&sim);
        slide.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::SLIDE));
        step_on_foot(&mut sim, &slide);
        let skid = sim.player(PlayerId(0)).unwrap().vel();
        let mut slide_jump = neutral_for(&sim);
        slide_jump.insert(
            PlayerId(0),
            Input::new(0.0, 0.0, 0.0, buttons::SLIDE | buttons::JUMP),
        );
        step_on_foot(&mut sim, &slide_jump);
        let p = sim.player(PlayerId(0)).unwrap();
        assert!(p.alt() > 0, "slide-jump lifts off");
        assert_eq!(p.vel().y, JUMP_SPEED);
        assert_eq!(
            (p.vel().x, p.vel().z),
            (
                skid.x * SLIDE_KEEP_NUM / SLIDE_KEEP_DEN,
                skid.z * SLIDE_KEEP_NUM / SLIDE_KEEP_DEN
            ),
            "the jump inherits the skid's decayed momentum"
        );
    }

    /// The rl#368 fix: entering a slide from sprint pace bursts PAST sprint (×5/4,
    /// then friction) — without it the skid was a pure slowdown next to holding
    /// sprint, unobservable in play. The burst is entry-edge only.
    #[test]
    fn slide_entry_bursts_past_sprint_then_decays_without_reboost() {
        let mut sim = Sim::new(11, &players(1));
        for _ in 0..10 {
            let mut inputs = neutral_for(&sim);
            inputs.insert(PlayerId(0), Input::new(0.0, 1.0, 0.0, buttons::SPRINT));
            step_on_foot(&mut sim, &inputs);
        }
        let carried = sim.player(PlayerId(0)).unwrap().vel();

        let mut slide = neutral_for(&sim);
        slide.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::SLIDE));
        step_on_foot(&mut sim, &slide);
        let entry = sim.player(PlayerId(0)).unwrap();
        assert!(entry.sliding(), "the skid state is set on entry");
        let boosted =
            |v: i64| v * SLIDE_BOOST_NUM / SLIDE_BOOST_DEN * SLIDE_KEEP_NUM / SLIDE_KEEP_DEN;
        assert_eq!(
            (entry.vel().x, entry.vel().z),
            (boosted(carried.x), boosted(carried.z)),
            "entry tick boosts ×5/4 before the friction step"
        );
        assert!(
            dist2_i128(entry.vel().x, entry.vel().z) > dist2_i128(carried.x, carried.z),
            "the entry burst outruns sprint pace"
        );

        // Second held tick: friction only — the boost must not re-fire mid-skid.
        let skid = entry.vel();
        let mut slide = neutral_for(&sim);
        slide.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::SLIDE));
        step_on_foot(&mut sim, &slide);
        let p = sim.player(PlayerId(0)).unwrap();
        assert_eq!(
            (p.vel().x, p.vel().z),
            (
                skid.x * SLIDE_KEEP_NUM / SLIDE_KEEP_DEN,
                skid.z * SLIDE_KEEP_NUM / SLIDE_KEEP_DEN
            ),
            "mid-skid ticks decay only"
        );
    }

    /// A held slide across a jump keeps the skid armed: touchdown re-entry is
    /// boost-free, or auto-hop + slide would compound ×5/4 per hop into unbounded
    /// speed.
    #[test]
    fn held_slide_through_a_jump_does_not_reboost_on_touchdown() {
        let mut sim = Sim::new(23, &players(1));
        for _ in 0..5 {
            let mut inputs = neutral_for(&sim);
            inputs.insert(PlayerId(0), Input::new(0.0, 1.0, 0.0, buttons::SPRINT));
            step_on_foot(&mut sim, &inputs);
        }
        let slide_held = |sim: &Sim, jump: bool| {
            let mut inputs = neutral_for(sim);
            let btns = buttons::SLIDE | if jump { buttons::JUMP } else { 0 };
            inputs.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, btns));
            inputs
        };
        let inputs = slide_held(&sim, false);
        step_on_foot(&mut sim, &inputs);
        let inputs = slide_held(&sim, true);
        step_on_foot(&mut sim, &inputs);
        assert!(sim.player(PlayerId(0)).unwrap().alt() > 0, "lifted off");
        for _ in 0..300 {
            if sim.player(PlayerId(0)).unwrap().alt() == 0 {
                break;
            }
            let inputs = slide_held(&sim, false);
            step_on_foot(&mut sim, &inputs);
        }
        let landed = sim.player(PlayerId(0)).unwrap();
        assert_eq!(landed.alt(), 0, "came back down");
        assert!(
            landed.sliding(),
            "the held slide stayed armed through the air"
        );
        let carried = landed.vel();
        let inputs = slide_held(&sim, false);
        step_on_foot(&mut sim, &inputs);
        let p = sim.player(PlayerId(0)).unwrap();
        assert_eq!(
            (p.vel().x, p.vel().z),
            (
                carried.x * SLIDE_KEEP_NUM / SLIDE_KEEP_DEN,
                carried.z * SLIDE_KEEP_NUM / SLIDE_KEEP_DEN
            ),
            "touchdown re-entry under a held slide decays only — no second boost"
        );
    }

    #[test]
    fn jump_works_from_sprint_rises_and_lands() {
        let mut sim = Sim::new(13, &players(1));
        let mut jump = neutral_for(&sim);
        jump.insert(
            PlayerId(0),
            Input::new(0.0, 1.0, 0.0, buttons::SPRINT | buttons::JUMP),
        );
        step_on_foot(&mut sim, &jump);
        assert!(
            sim.player(PlayerId(0)).unwrap().alt() > 0,
            "jump lifts off from the sprint state"
        );
        let sprint_step = {
            let p = sim.player(PlayerId(0)).unwrap();
            debug_assert_eq!(p.vel().y, JUMP_SPEED);
            p.vel()
        };
        let before = sim.player(PlayerId(0)).unwrap().pos();
        let mut peak = 0;
        let mut ticks = 0;
        while sim.player(PlayerId(0)).unwrap().alt() > 0 {
            // Airborne: axes are surrendered — feed hard reverse to prove it.
            let mut inputs = neutral_for(&sim);
            inputs.insert(PlayerId(0), Input::from_axes(0.0, -1.0));
            step_on_foot(&mut sim, &inputs);
            peak = peak.max(sim.player(PlayerId(0)).unwrap().alt());
            ticks += 1;
            assert!(ticks < 300, "a jump must come back down");
        }
        let after = sim.player(PlayerId(0)).unwrap().pos();
        // Flat-ground tapped apex is ~2.6 player heights; the half-height floor
        // leaves slack for the terrain slope the sprint carries the arc across (alt
        // is surface-relative).
        assert!(
            peak > PLAYER_HEIGHT_FP / 2,
            "the apex clears half a player height (got {peak})"
        );
        assert_eq!(
            (after.x - before.x, after.z - before.z),
            (sprint_step.x * ticks, sprint_step.z * ticks),
            "airborne motion is the carried sprint step, immune to the axes"
        );
        assert_eq!(sim.player(PlayerId(0)).unwrap().vel().y, 0, "landed clean");
    }

    /// A standing jump's altitude per tick, tick 0 = liftoff, ending on touchdown.
    /// `held(tick)` decides whether JUMP is down on that tick.
    fn arc(held: impl Fn(u64) -> bool) -> Vec<i64> {
        let mut sim = Sim::new(13, &players(1));
        let mut jump = neutral_for(&sim);
        jump.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::JUMP));
        step_on_foot(&mut sim, &jump);
        let mut alts = vec![sim.player(PlayerId(0)).unwrap().alt()];
        while *alts.last().unwrap() > 0 {
            let tick = alts.len() as u64;
            let mut inputs = neutral_for(&sim);
            let b = if held(tick) { buttons::JUMP } else { 0 };
            inputs.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, b));
            step_on_foot(&mut sim, &inputs);
            alts.push(sim.player(PlayerId(0)).unwrap().alt());
            assert!(alts.len() < 300, "a jump must come back down");
        }
        alts
    }

    #[test]
    fn held_jump_peaks_at_the_configured_height_on_the_configured_tick() {
        let alts = arc(|_| true);
        let apex = JUMP_APEX_TICKS as usize;
        assert!(
            (alts[apex] - JUMP_HEIGHT).abs() <= JUMP_RISE_GRAVITY,
            "the designed height on the designed tick, within one gravity step (got {})",
            alts[apex]
        );
        assert_eq!(
            alts.iter().max(),
            Some(&alts[apex]),
            "nothing later climbs above the designed apex"
        );
        let fall = alts.len() - 1 - apex;
        assert!(
            fall < apex,
            "the shared gravity brings her down faster than the rise ({fall} < {apex} ticks)"
        );
        let rise: Vec<i64> = alts.windows(2).map(|w| w[1] - w[0]).collect();
        let hang_ticks = rise[apex..]
            .windows(2)
            .take_while(|w| w[0] - w[1] == JUMP_RISE_GRAVITY)
            .count();
        assert_eq!(
            hang_ticks, 3,
            "the rise gravity carries past the apex until the fall passes JUMP_HANG_SPEED"
        );
        assert_eq!(
            rise[apex + hang_ticks] - rise[apex + hang_ticks + 1],
            GRAVITY_PER_TICK2,
            "once the hang ends every fall tick pulls at the ONE shared gravity"
        );
    }

    #[test]
    fn tapped_jump_peaks_lower_under_the_shared_gravity() {
        let alts = arc(|_| false);
        let peak = *alts.iter().max().unwrap();
        assert!(
            peak > PLAYER_HEIGHT_FP && peak < JUMP_HEIGHT * 3 / 5,
            "a tap clears a body but reaches nowhere near the held apex (got {peak})"
        );
        let steps: Vec<i64> = alts.windows(2).map(|w| w[1] - w[0]).collect();
        for w in steps.windows(2).take(steps.len() - 2) {
            assert_eq!(
                w[0] - w[1],
                GRAVITY_PER_TICK2,
                "released: the shared gravity, every tick"
            );
        }
    }

    #[test]
    fn early_release_shortens_the_jump() {
        let full = *arc(|_| true).iter().max().unwrap();
        let short = *arc(|t| t < 4).iter().max().unwrap();
        let tap = *arc(|_| false).iter().max().unwrap();
        assert!(
            tap < short && short < full,
            "height follows the hold ({tap} < {short} < {full})"
        );
    }

    #[test]
    fn buffered_jump_fires_on_landing() {
        // Measured against the landing each press produces: a press near the apex
        // re-engages the hang and stretches the arc.
        let run = |press_at: u64| -> (u64, bool) {
            let mut sim = Sim::new(13, &players(1));
            let mut jump = neutral_for(&sim);
            jump.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::JUMP));
            step_on_foot(&mut sim, &jump);
            let mut tick = 0;
            loop {
                tick += 1;
                let b = if tick == press_at { buttons::JUMP } else { 0 };
                let mut inputs = neutral_for(&sim);
                inputs.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, b));
                step_on_foot(&mut sim, &inputs);
                if sim.player(PlayerId(0)).unwrap().alt() == 0 {
                    break;
                }
                assert!(tick < 300, "a jump must come back down");
            }
            let n = neutral_for(&sim);
            step_on_foot(&mut sim, &n);
            (tick, sim.player(PlayerId(0)).unwrap().vel().y == JUMP_SPEED)
        };
        let window = JUMP_BUFFER_TICKS as u64;
        let (landing, _) = run(u64::MAX);
        let mut in_window = 0;
        for press_at in 1..=landing {
            let (landed, fired) = run(press_at);
            let buffered = press_at + window > landed;
            assert_eq!(
                fired, buffered,
                "press on {press_at}, touchdown {landed}: fires iff within {window} ticks"
            );
            in_window += buffered as u64;
        }
        assert!(
            in_window > 0 && in_window < landing,
            "the scan straddles the window edge ({in_window} of {landing} presses buffered)"
        );
    }

    #[test]
    fn coyote_time_lifts_off_after_the_ground_falls_away() {
        // A plane-speed skid over a drop scanned off the shipped terrain.
        let carried = meters_to_grid(20.0) / TICK_HZ as i64;
        let skid = carried * SLIDE_KEEP_NUM / SLIDE_KEEP_DEN;
        let step_off = || {
            let mut sim = Sim::new(13, &players(1));
            let mut snap = sim.core_snapshot();
            let p = snap.players[&PlayerId(0)];
            let ledge = (0..20_000)
                .map(|k| Pos {
                    x: p.pos().x + k * skid,
                    z: p.pos().z,
                })
                .find(|&at| {
                    let next = Pos {
                        x: at.x + skid,
                        z: at.z,
                    };
                    ground_at(at) - ground_at(next) > STEP_DOWN_MAX
                })
                .expect("the shipped terrain has a drop-off within reach of the spawn");
            snap.players.insert(
                PlayerId(0),
                Player::from_parts(
                    ledge,
                    p.yaw(),
                    p.status(),
                    0,
                    Vel {
                        x: carried,
                        y: 0,
                        z: 0,
                    },
                    true,
                    JumpWindows::default(),
                ),
            );
            sim.apply_core_snapshot(snap);
            let mut slide = neutral_for(&sim);
            slide.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::SLIDE));
            step_on_foot(&mut sim, &slide);
            let p = sim.player(PlayerId(0)).unwrap();
            assert!(p.alt() > 0, "the skid carries her off the drop");
            assert_eq!(p.vel().y, 0, "stepped off, not jumped");
            sim
        };
        let jump_after = |neutral_ticks: u8| -> Sim {
            let mut sim = step_off();
            for _ in 0..neutral_ticks {
                let n = neutral_for(&sim);
                step_on_foot(&mut sim, &n);
            }
            let mut jump = neutral_for(&sim);
            jump.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::JUMP));
            step_on_foot(&mut sim, &jump);
            sim
        };
        let late = jump_after(COYOTE_TICKS - 1);
        assert_eq!(
            late.player(PlayerId(0)).unwrap().vel().y,
            JUMP_SPEED - JUMP_RISE_GRAVITY,
            "the last coyote tick still lifts off (then integrates)"
        );
        let too_late = jump_after(COYOTE_TICKS);
        assert!(
            too_late.player(PlayerId(0)).unwrap().vel().y < 0,
            "one tick past the window there is no jump"
        );
    }

    #[test]
    fn jumping_off_a_ledge_keeps_the_drop_height() {
        let carried = meters_to_grid(20.0) / TICK_HZ as i64;
        let skid = carried * SLIDE_KEEP_NUM / SLIDE_KEEP_DEN;
        let mut sim = Sim::new(13, &players(1));
        let mut snap = sim.core_snapshot();
        let p = snap.players[&PlayerId(0)];
        let ledge = (0..20_000)
            .map(|k| Pos {
                x: p.pos().x + k * skid,
                z: p.pos().z,
            })
            .find(|&at| {
                let next = Pos {
                    x: at.x + skid,
                    z: at.z,
                };
                ground_at(at) - ground_at(next) > STEP_DOWN_MAX
            })
            .expect("the shipped terrain has a drop-off within reach of the spawn");
        snap.players.insert(
            PlayerId(0),
            Player::from_parts(
                ledge,
                p.yaw(),
                p.status(),
                0,
                Vel {
                    x: carried,
                    y: 0,
                    z: 0,
                },
                true,
                JumpWindows::default(),
            ),
        );
        sim.apply_core_snapshot(snap);
        let mut inputs = neutral_for(&sim);
        inputs.insert(
            PlayerId(0),
            Input::new(0.0, 0.0, 0.0, buttons::SLIDE | buttons::JUMP),
        );
        step_on_foot(&mut sim, &inputs);
        let p = sim.player(PlayerId(0)).unwrap();
        assert_eq!(p.vel().y, JUMP_SPEED, "lifted off");
        assert!(
            p.alt() > STEP_DOWN_MAX,
            "…from the ledge, not from the bottom of the drop (alt {})",
            p.alt()
        );
    }

    #[test]
    fn stepping_out_of_a_craft_never_jumps() {
        // A craft parked on the ground mirrors alt 0 into its pilot for a few ticks
        // (a grounded walker re-arms coyote every tick), then lifts and the pilot
        // steps out holding JUMP: the exit is the craft's momentum, never a liftoff.
        let mut sim = Sim::new(17, &players(1));
        for _ in 0..3 {
            step_piloted(&mut sim, 0, Vel::default());
        }
        let carried = Vel {
            x: 2_000,
            y: 0,
            z: 1_000,
        };
        step_piloted(&mut sim, meters_to_grid(1.0), carried);
        let mut inputs = neutral_for(&sim);
        inputs.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::JUMP));
        step_on_foot(&mut sim, &inputs);
        let p = sim.player(PlayerId(0)).unwrap();
        assert!(p.vel().y < 0, "gravity, not a jump (vy {})", p.vel().y);
        assert_eq!((p.vel().x, p.vel().z), (carried.x, carried.z));
    }
    #[test]
    fn plane_exit_hands_off_the_craft_momentum() {
        let mut sim = Sim::new(17, &players(1));
        let carried = Vel {
            x: 2_000,
            y: 0,
            z: 1_000,
        };
        let alt = meters_to_grid(1.0);
        for _ in 0..3 {
            step_piloted(&mut sim, alt, carried);
        }
        let exit = sim.player(PlayerId(0)).unwrap();
        assert_eq!(
            exit.alt(),
            alt,
            "the piloted walker mirrors the craft altitude"
        );
        assert_eq!(exit.vel(), carried, "…and the craft velocity");

        // The craft is gone (no pilots fed): the walker sails ballistically with the
        // carried velocity — the axes are dead weight — and falls under gravity.
        let mut inputs = neutral_for(&sim);
        inputs.insert(PlayerId(0), Input::from_axes(1.0, 1.0));
        step_on_foot(&mut sim, &inputs);
        let after = sim.player(PlayerId(0)).unwrap();
        assert_eq!(
            (after.pos().x - exit.pos().x, after.pos().z - exit.pos().z),
            (carried.x, carried.z),
            "first free tick advances by exactly the craft's velocity"
        );
        assert_eq!(
            after.vel().y,
            -GRAVITY_PER_TICK2,
            "gravity starts pulling the moment the craft is gone"
        );
        let mut ticks = 0;
        while sim.player(PlayerId(0)).unwrap().alt() > 0 {
            let n = neutral_for(&sim);
            step_on_foot(&mut sim, &n);
            ticks += 1;
            assert!(ticks < 600, "the handoff must eventually land");
        }
        assert!(ticks > 3, "a 1 m drop is a real sail, not an instant snap");
    }

    #[test]
    fn airborne_walker_cannot_extract_midair() {
        let mut sim = Sim::new(19, &players(1));
        let ex = sim.extraction().pos();
        let pilots = BTreeMap::from([(
            PlayerId(0),
            PilotPose {
                kind: VehicleKind::Plane,
                pos: ex,
                yaw: 0,
                alt: 20 * PLAYER_HEIGHT_FP,
                vel: Vel::default(),
            },
        )]);
        sim.step(&neutral_for(&sim), &pilots);
        sim.extraction.line_arrival = Some(sim.tick + 1);
        let mut action = neutral_for(&sim);
        action.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::ACTION));
        assert!(
            sim.player(PlayerId(0)).unwrap().alt() > 2 * PLAYER_HEIGHT_FP,
            "the walker is airborne"
        );
        step_on_foot(&mut sim, &action);
        assert_eq!(
            sim.player(PlayerId(0)).unwrap().status(),
            PlayerStatus::InPlay,
            "sailing over the pad does not extract"
        );
        assert_eq!(sim.outcome(), Outcome::Ongoing);
    }

    #[test]
    fn mixed_walking_and_idle_players_step_deterministically() {
        let run = || {
            let mut sim = Sim::new(7, &players(2));
            let p0_start = sim.player(PlayerId(0)).unwrap().pos();
            let p1_start = sim.player(PlayerId(1)).unwrap().pos();
            for _ in 0..20 {
                let mut inputs = neutral_for(&sim);
                inputs.insert(PlayerId(0), Input::from_axes(0.0, 1.0));
                step_on_foot(&mut sim, &inputs);
            }
            let p0_end = sim.player(PlayerId(0)).unwrap().pos();
            let p1_end = sim.player(PlayerId(1)).unwrap().pos();
            (sim.state_hash(), p0_start, p0_end, p1_start, p1_end)
        };
        let (h1, ..) = run();
        let (h2, p0_start, p0_end, p1_start, p1_end) = run();
        assert_eq!(
            h1, h2,
            "the same mixed walking+idle inputs must reproduce the state hash"
        );
        assert_eq!(p1_start, p1_end, "a neutral-input player stays put");
        assert_ne!(
            p0_start, p0_end,
            "the walking player actually moved (not a no-op step)"
        );
    }

    #[test]
    fn from_axes_clamps_and_quantizes_and_is_neutral_look() {
        let i = Input::from_axes(2.0, -2.0);
        assert_eq!((i.move_strafe, i.move_forward), (1000, -1000));
        assert_eq!((i.look_yaw, i.buttons), (0, 0));
        assert_eq!(Input::from_axes(0.0, 0.0), Input::default());
    }

    #[test]
    fn pilot_mask_keeps_cockpit_taps_and_holds_cannot_refire_them() {
        let taps = buttons::RESTART | buttons::DROP_LINE;
        let walking = Input::new(1.0, -1.0, 0.5, buttons::ACTION | buttons::RATTLE | taps);
        assert_eq!(walking.pilot_masked(), Input::new(0., 0., 0., taps));
        assert_eq!(walking.pilot_masked().hold(), Input::default());
    }

    /// rl#305: the layout must land on the tile for EVERY frame draw — swept across
    /// seeds instead of proven at one origin.
    #[test]
    fn spawn_frame_randomizes_within_the_tile_interior() {
        let clamp = meters_to_grid(crab_world::terrain::TerrainGrid::gcr().half_span_min());
        let on_tile = |p: Pos| p.x.abs() <= clamp && p.z.abs() <= clamp;
        let mut origins = std::collections::BTreeSet::new();
        for seed in 0..64u64 {
            let sim = Sim::new(seed, &players(3));
            origins.insert((sim.spawn_frame.origin.x, sim.spawn_frame.origin.z));
            for (_, p) in sim.players() {
                assert!(
                    on_tile(p.pos()),
                    "seed {seed}: player off-tile at {:?}",
                    p.pos()
                );
            }
            let ex = sim.extraction().pos();
            assert!(on_tile(ex), "seed {seed}: extraction off-tile at {ex:?}");
        }
        assert!(
            origins.len() == 64,
            "64 seeds must draw 64 distinct locales, got {}",
            origins.len()
        );
    }

    #[test]
    fn spawn_is_deterministic_regardless_of_player_order() {
        let a = Sim::new(42, &[PlayerId(2), PlayerId(0), PlayerId(1)]);
        let b = Sim::new(42, &[PlayerId(0), PlayerId(1), PlayerId(2)]);
        assert_eq!(a.state_hash(), b.state_hash());
    }

    /// Zero the player's yaw so an axis-aligned movement assertion holds: spawns face
    /// the run's random layout heading since rl#305, and these tests pin the MOVER's
    /// geometry, not the spawn draw.
    fn face_plus_z(sim: &mut Sim, id: PlayerId) {
        sim.players.get_mut(&id).expect("rostered").yaw = 0;
    }

    #[test]
    fn forward_input_moves_along_facing() {
        let mut sim = Sim::new(0, &players(1));
        face_plus_z(&mut sim, PlayerId(0));
        let p0 = sim.player(PlayerId(0)).unwrap().pos();
        let mut inputs = BTreeMap::new();
        inputs.insert(PlayerId(0), Input::from_axes(0.0, 1.0));
        step_on_foot(&mut sim, &inputs);
        let p1 = sim.player(PlayerId(0)).unwrap().pos();
        assert_eq!(p1.x, p0.x, "no X drift facing +Z");
        let dz = p1.z - p0.z;
        assert!(
            (dz - PLAYER_SPEED).abs() <= 1,
            "forward step ≈ PLAYER_SPEED, got {dz}"
        );
    }

    #[test]
    fn strafe_input_moves_sideways_along_x() {
        let mut sim = Sim::new(0, &players(1));
        face_plus_z(&mut sim, PlayerId(0));
        let p0 = sim.player(PlayerId(0)).unwrap().pos();
        let mut right = BTreeMap::new();
        right.insert(PlayerId(0), Input::new(1.0, 0.0, 0.0, 0));
        step_on_foot(&mut sim, &right);
        let p1 = sim.player(PlayerId(0)).unwrap().pos();
        assert_eq!(p1.z, p0.z, "no Z drift strafing at yaw 0");
        let dx = p1.x - p0.x;
        assert!(
            (dx - PLAYER_SPEED).abs() <= 1,
            "strafe-right step ≈ +PLAYER_SPEED in X, got {dx}"
        );
        let mut sim = Sim::new(0, &players(1));
        face_plus_z(&mut sim, PlayerId(0));
        let mut left = BTreeMap::new();
        left.insert(PlayerId(0), Input::new(-1.0, 0.0, 0.0, 0));
        step_on_foot(&mut sim, &left);
        let dx_left = sim.player(PlayerId(0)).unwrap().pos().x - p0.x;
        assert_eq!(dx_left, -dx, "strafe-left mirrors strafe-right exactly");
    }

    #[test]
    fn predict_player_matches_step_for_the_local_avatar() {
        let inp = Input::new(0.6, -0.3, 0.4, 0);
        let mut stepped = Sim::new(7, &players(1));
        let mut inputs = BTreeMap::new();
        inputs.insert(PlayerId(0), inp);
        step_on_foot(&mut stepped, &inputs);

        let mut predicted = Sim::new(7, &players(1));
        predicted.predict_player(PlayerId(0), inp);

        let sp = stepped.player(PlayerId(0)).unwrap();
        let pp = predicted.player(PlayerId(0)).unwrap();
        assert_eq!(
            (pp.pos(), pp.yaw()),
            (sp.pos(), sp.yaw()),
            "predicted local avatar must equal the stepped avatar"
        );

        let before = predicted.state_hash();
        predicted.predict_player(PlayerId(9), inp);
        assert_eq!(
            predicted.state_hash(),
            before,
            "predicting an absent player must change nothing"
        );
    }

    #[test]
    fn look_then_move_turns_the_heading() {
        let mut sim = Sim::new(0, &players(1));
        face_plus_z(&mut sim, PlayerId(0));
        let ticks = ((trig::TURN / 4) / MAX_YAW_TURNS_PER_TICK) as usize;
        for _ in 0..ticks {
            let mut inp = BTreeMap::new();
            inp.insert(PlayerId(0), Input::new(0.0, 0.0, 1.0, 0));
            step_on_foot(&mut sim, &inp);
        }
        let before = sim.player(PlayerId(0)).unwrap().pos();
        let mut fwd = BTreeMap::new();
        fwd.insert(PlayerId(0), Input::from_axes(0.0, 1.0));
        step_on_foot(&mut sim, &fwd);
        let after = sim.player(PlayerId(0)).unwrap().pos();
        let dx = after.x - before.x;
        let dz = after.z - before.z;
        assert!(
            dx.abs() > dz.abs(),
            "after a ~quarter turn, forward should move mostly in X (dx={dx}, dz={dz})"
        );
    }

    #[test]
    fn fast_line_crosses_between_ticks_at_both_forks_and_the_height_limit() {
        let mut sim = Sim::new(0, &players(2));
        sim.extraction.gate_yaw = 0;
        let gate = sim.extraction.gate();
        let pilot = PlayerId(1);
        let runner = PlayerId(0);
        let width = ExtractionPoint::HALF_WIDTH;
        let height = ExtractionPoint::HEIGHT;
        for (x, y, hit) in [
            (-width - 1, height, false),
            (-width, height, true),
            (width, height, true),
            (width + 1, height, false),
            (0, height + 1, false),
            (0, 0, true),
            (0, -1, false),
        ] {
            let mut host = sim.clone();
            // At 9 m/s the centre crosses after 1.5 ticks.
            let pos = Pos {
                x: gate.x + x - 1500,
                z: gate.z - 45000,
            };
            let pose = PilotPose {
                kind: VehicleKind::Plane,
                pos,
                yaw: 0,
                alt: ground_at(gate) + y + 1500 - ground_at(pos),
                vel: Vel {
                    x: 1000,
                    y: -1000,
                    z: 30000,
                },
            };
            let mut input = neutral_for(&host);
            input.get_mut(&pilot).unwrap().buttons = buttons::DROP_LINE;
            input.get_mut(&runner).unwrap().buttons = buttons::ACTION;
            host.players.get_mut(&runner).unwrap().pos = host.extraction.pos;
            host.step(&input, &BTreeMap::from([(pilot, pose)]));
            assert_eq!(host.extraction.drop_line.unwrap().hit, hit);
            assert_eq!(host.outcome, Outcome::Ongoing);
            let mut departed = pose;
            departed.pos.z += 60000;
            host.step(&input, &BTreeMap::from([(pilot, departed)]));
            assert!(!host.extraction.drop_line.unwrap().hit);
            assert_eq!(host.outcome, Outcome::Ongoing);
            let bytes = host.core_snapshot().to_bytes();
            let mut peer = sim.clone();
            peer.apply_core_snapshot(CoreSnapshot::from_bytes(&bytes).unwrap());
            step_on_foot(&mut peer, &input);
            assert_eq!(peer.outcome == Outcome::Extracted, hit);
        }
    }

    #[test]
    fn winning_changes_the_run_and_release_but_retry_keeps_the_route() {
        let mut sim = Sim::new(7, &players(2));
        let pilot = PlayerId(0);
        let runner = PlayerId(1);
        let restart = |sim: &mut Sim| {
            let mut inputs = neutral_for(sim);
            inputs.get_mut(&pilot).unwrap().buttons = buttons::RESTART;
            assert!(step_on_foot(sim, &inputs));
            step_on_foot(sim, &neutral_for(sim));
        };
        let release = |sim: &mut Sim, ticks: i64| {
            let frame = sim.spawn_frame;
            let pos = frame.place(0, 55 * UNIT / 10 - ticks * UNIT / 10);
            let (x, z) = rotate(0, UNIT / 10, frame.rot);
            let plane = PilotPose {
                kind: VehicleKind::Plane,
                pos,
                yaw: frame.rot,
                alt: ground_at(sim.extraction.gate()) + UNIT / 2 - ground_at(pos),
                vel: Vel { x, y: 0, z },
            };
            let mut input = neutral_for(sim);
            input.get_mut(&pilot).unwrap().buttons = buttons::DROP_LINE;
            sim.step(&input, &BTreeMap::from([(pilot, plane)]));
            sim.extraction.drop_line.unwrap().hit
        };
        assert!(release(&mut sim, 30));
        catch_line(&mut sim, runner);
        restart(&mut sim);
        assert_eq!(sim.extraction.route, Route::Switchback);
        assert_eq!(sim.extraction.snapper(), None);
        assert!(!release(&mut sim, 30));
        assert_eq!(sim.extraction.line_arrival, None);
        restart(&mut sim);
        assert_eq!(
            sim.extraction.pos(),
            sim.spawn_frame.place(7 * UNIT / 10, 19 * UNIT / 10)
        );
        assert!(release(&mut sim, 15));
        let snap = sim.core_snapshot();
        assert_eq!(CoreSnapshot::from_bytes(&snap.to_bytes()).unwrap(), snap);
        let mut inputs = neutral_for(&sim);
        inputs.get_mut(&runner).unwrap().buttons = buttons::ACTION;
        sim.players.get_mut(&runner).unwrap().pos = sim.spawn_frame.place(0, FAR_BANK_DISTANCE);
        for _ in 0..20 {
            step_on_foot(&mut sim, &inputs);
        }
        assert_eq!(sim.outcome, Outcome::Ongoing);
        sim.players.get_mut(&runner).unwrap().pos = sim.extraction.pos;
        step_on_foot(&mut sim, &inputs);
        assert_eq!(sim.outcome, Outcome::Extracted);
        restart(&mut sim);
        assert_eq!(sim.extraction.route, Route::FarBank);
    }

    #[test]
    fn a_second_pass_cannot_delay_or_extend_the_line() {
        let mut sim = Sim::new(7, &players(1));
        sim.extraction.gate_yaw = 0;
        let gate = sim.extraction.gate();
        let id = PlayerId(0);
        let input = BTreeMap::from([(id, Input::new(0., 0., 0., buttons::DROP_LINE))]);
        let release = |sim: &mut Sim, ticks: i64| {
            let pos = Pos {
                x: gate.x,
                z: gate.z - ticks * UNIT / 5,
            };
            let plane = PilotPose {
                kind: VehicleKind::Plane,
                pos,
                yaw: 0,
                alt: ground_at(gate) + UNIT / 2 - ground_at(pos),
                vel: Vel {
                    z: UNIT / 5,
                    ..Vel::default()
                },
            };
            sim.step(&input, &BTreeMap::from([(id, plane)]));
            assert!(sim.extraction.drop_line.unwrap().hit);
        };
        assert!(!sim.extraction.line_in_flight(sim.tick));
        release(&mut sim, 10);
        assert!(sim.extraction.line_in_flight(sim.tick));
        assert_eq!(sim.extraction.line_arrival, Some(11));
        release(&mut sim, 3);
        release(&mut sim, 10);
        assert_eq!(sim.extraction.line_arrival, Some(5));
        assert!(!sim.extraction.line_in_flight(5));
        assert!(sim.extraction.line_open(5));
        assert!(
            !sim.extraction
                .line_in_flight(5 + ExtractionPoint::LINE_TICKS)
        );
        sim.tick = 5 + ExtractionPoint::LINE_TICKS - 2;
        release(&mut sim, 4);
        assert_eq!(
            sim.extraction.line_age(sim.tick),
            Some(ExtractionPoint::LINE_TICKS - 1)
        );
        release(&mut sim, 4);
        assert!(!sim.extraction.line_open(sim.tick));
        assert_eq!(sim.extraction.line_arrival, Some(sim.tick + 4));
    }

    #[test]
    fn a_runner_inside_the_claws_can_step_out_on_host_and_predictor() {
        let id = PlayerId(0);
        let mut sim = Sim::new(1234, &[id]);
        let c = sim.extraction.snapper().unwrap();
        let runner = sim.players.get_mut(&id).unwrap();
        runner.pos = Pos {
            x: c.x,
            z: c.z - ExtractionPoint::SNAPPER_REACH / 2,
        };
        runner.yaw = 0;
        let start = runner.pos;
        for forward in [1., -1.] {
            let input = Input::new(0., forward, 0., buttons::SPRINT);
            let mut predicted = sim.clone();
            predicted.predict_player(id, input);
            step_on_foot(&mut sim, &BTreeMap::from([(id, input)]));
            assert_eq!(predicted.players[&id], sim.players[&id]);
            let travel = if forward > 0. { 0 } else { SPRINT_SPEED };
            assert_eq!(sim.players[&id].pos.z, start.z - travel);
        }
    }

    #[test]
    fn the_hatchling_is_optional_and_counts_for_the_team_until_restart() {
        let runner = PlayerId(1);
        let mut sim = Sim::for_game(1234, &players(2), true);
        let pos = sim.extraction.hatchling().unwrap();
        let mut input = neutral_for(&sim);
        sim.players.get_mut(&runner).unwrap().pos = pos;
        step_on_foot(&mut sim, &input);
        assert_eq!(sim.extraction.hatchling(), Some(pos));
        input.get_mut(&runner).unwrap().buttons = buttons::ACTION;
        sim.players.get_mut(&runner).unwrap().pos.x += EXTRACT_RADIUS + 1;
        step_on_foot(&mut sim, &input);
        assert!(!sim.extraction.hatchling_saved);
        sim.players.get_mut(&runner).unwrap().pos = pos;
        let mut aboard = sim.clone();
        let plane = PilotPose {
            kind: VehicleKind::Plane,
            pos,
            yaw: 0,
            alt: 0,
            vel: Vel::default(),
        };
        aboard.step(&input, &BTreeMap::from([(runner, plane)]));
        assert!(!aboard.extraction.hatchling_saved);
        let mut airborne = sim.clone();
        airborne.players.get_mut(&runner).unwrap().alt = UNIT;
        step_on_foot(&mut airborne, &input);
        assert!(!airborne.extraction.hatchling_saved);
        for take in [false, true] {
            let mut round = sim.clone();
            if take {
                step_on_foot(&mut round, &input);
                assert_eq!(round.extraction.hatchling(), None);
                assert_eq!(round.outcome(), Outcome::Ongoing);
            }
            catch_line(&mut round, PlayerId(0));
            let result = CoreSnapshot::from_bytes(&round.core_snapshot().to_bytes()).unwrap();
            assert_eq!(result.outcome, Outcome::Extracted);
            assert_eq!(result.extraction.hatchling_saved, take);
            round.reset();
            assert_eq!(round.extraction.route, Route::Switchback);
            assert!(!round.extraction.hatchling_saved);
            assert_eq!(round.extraction.hatchling(), None);
        }
    }

    #[test]
    fn sprint_from_the_rattle_needs_a_detour_to_catch_an_early_line() {
        let runner = PlayerId(1);
        let mut sim = Sim::for_game(1234, &players(2), true);
        let mut input = neutral_for(&sim);
        input.get_mut(&runner).unwrap().buttons = buttons::RATTLE;
        step_on_foot(&mut sim, &input);
        assert_eq!(sim.extraction.rattled_at(), Some(sim.tick));
        input.insert(
            runner,
            Input::new(0., 1., 0., buttons::SPRINT | buttons::ACTION),
        );
        assert!(!sim.extraction.within_line_sprint(sim.players[&runner].pos));
        for _ in 0..6 * TICK_HZ {
            step_on_foot(&mut sim, &input);
        }
        assert!(sim.extraction.within_line_sprint(sim.players[&runner].pos));
        sim.extraction.line_arrival = Some(sim.tick);
        for _ in 0..25 * TICK_HZ {
            step_on_foot(&mut sim, &input);
        }
        let stopped = sim.players[&runner];
        let c = sim.extraction.snapper().unwrap();
        let range = dist2_i128(stopped.pos.x - c.x, stopped.pos.z - c.z).isqrt();
        assert!(
            (ExtractionPoint::SNAPPER_REACH..=ExtractionPoint::SNAPPER_REACH + SPRINT_SPEED)
                .contains(&(range as i64))
        );
        assert_eq!(stopped.vel, Vel::default());
        for (side, steps, rescue) in [(-1., 14, false), (1., 14, false), (-1., 28, true)] {
            let mut around = sim.clone();
            let mut steer = input.clone();
            for (strafe, forward, ticks) in [
                (side, 0., steps),
                (0., 1., 28),
                (-side, 1., steps),
                (0., 1., 90),
            ] {
                steer.insert(
                    runner,
                    Input::new(strafe, forward, 0., buttons::SPRINT | buttons::ACTION),
                );
                for _ in 0..ticks {
                    step_on_foot(&mut around, &steer);
                }
            }
            assert_eq!(around.outcome, Outcome::Extracted);
            assert_eq!(around.extraction.hatchling_saved, rescue);
        }
        for _ in 0..5 * TICK_HZ {
            step_on_foot(&mut sim, &input);
        }
        assert_eq!(sim.players[&runner].pos, stopped.pos);
        assert!(!sim.extraction.line_open(sim.tick));
        assert_eq!(sim.outcome, Outcome::Ongoing);
    }

    #[test]
    fn only_a_grounded_catch_in_reach_before_expiry_wins() {
        let mut sim = Sim::new(0, &players(1));
        let id = PlayerId(0);
        let ex = sim.extraction.pos;
        let mut action = neutral_for(&sim);
        action.get_mut(&id).unwrap().buttons = buttons::ACTION;
        sim.players.get_mut(&id).unwrap().pos = ex;
        step_on_foot(&mut sim, &action);
        assert_eq!(sim.outcome, Outcome::Ongoing);
        sim.extraction.line_arrival = Some(sim.tick);
        let over = PilotPose {
            kind: VehicleKind::Plane,
            pos: ex,
            yaw: 0,
            alt: 0,
            vel: Vel::default(),
        };
        sim.step(&action, &BTreeMap::from([(id, over)]));
        assert_eq!(sim.outcome, Outcome::Ongoing);
        sim.players.get_mut(&id).unwrap().pos.x += EXTRACT_RADIUS + 1;
        for _ in 2..ExtractionPoint::LINE_TICKS - 1 {
            step_on_foot(&mut sim, &action);
        }
        assert_eq!(sim.outcome, Outcome::Ongoing);
        sim.players.get_mut(&id).unwrap().pos.x -= 1;
        let mut late = sim.clone();
        step_on_foot(&mut sim, &action);
        assert_eq!(sim.outcome, Outcome::Extracted);
        step_on_foot(&mut late, &neutral_for(&sim));
        step_on_foot(&mut late, &action);
        assert_eq!(late.outcome, Outcome::Ongoing);
        sim.reset();
        assert_eq!(sim.extraction.line_arrival, None);
    }

    #[test]
    fn joiner_takes_its_roster_slot() {
        let mut sim = Sim::new(0, &players(1));
        sim.spawn_joining_player(PlayerId(1));
        assert_eq!(
            sim.player(PlayerId(1)).unwrap().pos(),
            sim.spawn_frame.place(0, 0),
            "a joiner takes its roster slot exactly"
        );
    }

    #[test]
    fn outcome_is_frozen_once_decided() {
        let mut sim = Sim::new(0, &players(1));
        catch_line(&mut sim, PlayerId(0));
        assert_eq!(sim.outcome(), Outcome::Extracted);
        let snapshot = |s: &Sim| (s.players().collect::<Vec<_>>(), s.extraction(), s.outcome());
        let frozen = snapshot(&sim);
        let mut walk = neutral_for(&sim);
        walk.insert(PlayerId(0), Input::from_axes(0.0, 1.0));
        for _ in 0..10 {
            step_on_foot(&mut sim, &walk);
        }
        assert_eq!(
            snapshot(&sim),
            frozen,
            "a decided round must freeze the world"
        );
    }

    #[test]
    fn hash_changes_when_state_changes() {
        let mut sim = Sim::new(0, &players(2));
        let h0 = sim.state_hash();
        let mut inputs = neutral_for(&sim);
        inputs.insert(PlayerId(0), Input::from_axes(1.0, 1.0));
        step_on_foot(&mut sim, &inputs);
        assert_ne!(sim.state_hash(), h0);
    }

    #[test]
    #[should_panic(expected = "tick input incomplete")]
    fn missing_tick_input_panics_not_defaults_to_neutral() {
        let mut sim = Sim::new(0, &players(2));
        let mut partial = BTreeMap::new();
        partial.insert(PlayerId(0), Input::from_axes(0.0, 1.0));
        step_on_foot(&mut sim, &partial);
    }

    #[test]
    fn trig_table_hits_cardinal_points() {
        use trig::{ONE, TURN, cos, sin};
        assert_eq!(sin(0), 0);
        assert_eq!(sin(TURN / 2), 0);
        assert!((sin(TURN / 4) - ONE).abs() <= 1);
        assert!((sin(3 * TURN / 4) + ONE).abs() <= 1);
        assert!((cos(0) - ONE).abs() <= 1);
        assert!(cos(TURN / 4).abs() <= 1);
        assert!((cos(TURN / 2) + ONE).abs() <= 1);
    }

    #[test]
    fn trig_pythagorean_identity_holds() {
        use trig::{ONE, cos, sin};
        for k in 0..64 {
            let a = k * (trig::TURN / 64);
            let s = sin(a) as i64;
            let c = cos(a) as i64;
            let r2 = s * s + c * c;
            let one2 = (ONE as i64) * (ONE as i64);
            let err = (r2 - one2).abs();
            assert!(err <= one2 / 500, "sin²+cos² off at {a}: {r2} vs {one2}");
        }
    }

    #[test]
    fn atan2_recovers_cardinal_and_diagonal_directions() {
        use trig::{TURN, atan2_turns};
        let near = |a: i32, b: i32| trig::wrap_turns(a - b).min(trig::wrap_turns(b - a));
        assert!(near(atan2_turns(0, 1), 0) <= 2, "+Z is yaw 0");
        assert!(near(atan2_turns(1, 0), TURN / 4) <= 2, "+X is quarter turn");
        assert!(near(atan2_turns(0, -1), TURN / 2) <= 2, "−Z is half turn");
        assert!(
            near(atan2_turns(-1, 0), 3 * TURN / 4) <= 2,
            "−X is three-quarter turn"
        );
        assert!(
            near(atan2_turns(1, 1), TURN / 8) <= 2,
            "+X+Z diagonal is eighth turn"
        );
    }

    #[test]
    fn cordic_table_matches_f64_reference_exactly() {
        use trig::{ONE, TURN, cos, sin};
        for a in 0..TURN {
            let want = ((a as f64 / TURN as f64 * std::f64::consts::TAU).sin() * ONE as f64).round()
                as i32;
            assert_eq!(sin(a), want, "sin table off at {a}");
        }
        for a in (0..TURN).step_by(257) {
            let want = ((a as f64 / TURN as f64 * std::f64::consts::TAU).cos() * ONE as f64).round()
                as i32;
            assert_eq!(cos(a), want, "cos off at {a}");
        }
    }

    #[test]
    fn state_hash_is_sensitive_to_every_hashed_field() {
        let base = Sim::new(7, &players(2));
        let h0 = base.state_hash();
        let hash_after = |mutate: &dyn Fn(&mut Sim)| {
            let mut s = base.clone();
            mutate(&mut s);
            s.state_hash()
        };
        let foot = PlayerId(0);

        assert_ne!(hash_after(&|s| s.extraction.route = Route::Switchback), h0);
        assert_ne!(hash_after(&|s| s.extraction.gate_yaw ^= 1), h0);
        assert_ne!(hash_after(&|s| s.extraction.inbound = true), h0);
        assert_ne!(hash_after(&|s| s.extraction.hatchling_saved = true), h0);
        assert_ne!(hash_after(&|s| s.extraction.line_arrival = Some(1)), h0);
        assert_ne!(hash_after(&|s| s.tick += 1), h0, "tick must be hashed");

        assert_ne!(
            hash_after(&|s| s.players.get_mut(&foot).unwrap().pos.x += 1),
            h0,
            "player pos.x must be hashed"
        );
        assert_ne!(
            hash_after(&|s| s.players.get_mut(&foot).unwrap().pos.z += 1),
            h0,
            "player pos.z must be hashed"
        );
        assert_ne!(
            hash_after(&|s| s.players.get_mut(&foot).unwrap().yaw += 1),
            h0,
            "player yaw must be hashed"
        );
        assert_ne!(
            hash_after(&|s| s.players.get_mut(&foot).unwrap().status = PlayerStatus::Extracted),
            h0,
            "player status must be hashed"
        );
        assert_ne!(
            hash_after(&|s| s.players.get_mut(&foot).unwrap().jump.coyote += 1),
            h0,
            "player coyote window must be hashed"
        );
        assert_ne!(
            hash_after(&|s| s.players.get_mut(&foot).unwrap().jump.buffer += 1),
            h0,
            "player jump buffer must be hashed"
        );

        assert_ne!(
            hash_after(&|s| s.extraction.pos.x += 1),
            h0,
            "extraction pos.x must be hashed"
        );
        assert_ne!(
            hash_after(&|s| s.extraction.pos.z += 1),
            h0,
            "extraction pos.z must be hashed"
        );

        assert_ne!(
            hash_after(&|s| s.outcome = Outcome::Extracted),
            h0,
            "outcome must be hashed"
        );
        // The other side of the contract: host-private machinery a peer never adopts
        // must NOT move the hash — it would desync the cross-peer diff (see the
        // comment in [`Sim::state_hash`]).
        assert_eq!(
            hash_after(&|s| s.restart_held = !s.restart_held),
            h0,
            "restart_held is host-private, deliberately unhashed"
        );
        assert_eq!(
            hash_after(&|s| {
                let _: u64 = rand::Rng::r#gen(s.rng());
            }),
            h0,
            "the rng stream is host-private, deliberately unhashed"
        );
        assert_eq!(
            hash_after(&|s| s.spawn_frame.rot ^= 1),
            h0,
            "the spawn frame is host-private, deliberately unhashed"
        );
        assert_eq!(
            hash_after(&|s| s.config.seed ^= 0xdead_beef),
            h0,
            "config is deliberately not hashed (see Sim::config)"
        );
    }

    #[test]
    fn core_snapshot_roundtrip_reproduces_authoritative_state() {
        let mut original = Sim::new(7, &players(3));
        for _ in 0..5 {
            let mut inputs = neutral_for(&original);
            *inputs.get_mut(&PlayerId(0)).unwrap() = Input::from_axes(0.3, 1.0);
            step_on_foot(&mut original, &inputs);
        }

        let restored = CoreSnapshot::from_bytes(&original.core_snapshot().to_bytes())
            .expect("a freshly-built snapshot must round-trip through bytes");

        let mut target = original.clone();
        target.tick = 999;
        target.players.get_mut(&PlayerId(0)).unwrap().pos.x += 12_345;
        target.players.get_mut(&PlayerId(2)).unwrap().yaw += 3;
        target.players.get_mut(&PlayerId(1)).unwrap().status = PlayerStatus::Extracted;
        target.outcome = Outcome::Extracted;
        target.config.players = vec![PlayerId(0)];
        assert_ne!(target.state_hash(), original.state_hash());

        target.apply_core_snapshot(restored);
        assert_eq!(
            target.state_hash(),
            original.state_hash(),
            "applying the round-tripped snapshot reproduces every hashed carried field"
        );
        assert_eq!(
            target.config.players, original.config.players,
            "the snapshot must carry the roster too"
        );
    }

    #[test]
    fn gate_offset_cannot_wrap_at_the_wire_coordinate_limit() {
        let mut snapshot = Sim::new(1, &players(1)).core_snapshot();
        snapshot.extraction.pos.z = i64::MIN;
        snapshot.extraction.gate_yaw = 0;
        let received = CoreSnapshot::from_bytes(&snapshot.to_bytes()).unwrap();
        assert_eq!(received.extraction.gate().z, i64::MIN);
        snapshot.extraction.pos.x = i64::MAX;
        snapshot.extraction.gate_yaw = (3 * trig::TURN / 4) as u16;
        let received = CoreSnapshot::from_bytes(&snapshot.to_bytes()).unwrap();
        assert_eq!(received.extraction.gate().x, i64::MAX);
    }

    #[test]
    fn gate_forecast_includes_the_last_tick_of_each_approach() {
        for (route, limit) in [(Route::FarBank, 45), (Route::Switchback, 21)] {
            let ex = ExtractionPoint {
                route,
                pos: Pos { x: 0, z: 3 * UNIT },
                gate_yaw: 0,
                inbound: false,
                lane: Lane::Absent,
                rattle: None,
                drop_line: None,
                line_arrival: None,
                hatchling_saved: false,
            };
            let at = |ticks: i64| {
                let pos = Pos {
                    x: ex.gate().x,
                    z: ex.gate().z - ticks * (UNIT / 10),
                };
                ex.crossing_ticks(&PilotPose {
                    kind: VehicleKind::Plane,
                    pos,
                    yaw: 0,
                    alt: ground_at(ex.gate()) + UNIT / 2 - ground_at(pos),
                    vel: Vel {
                        x: 0,
                        y: 0,
                        z: UNIT / 10,
                    },
                })
            };
            assert_eq!(at(limit), Some(limit as u64));
            assert_eq!(at(limit + 1), None);
        }
    }

    #[test]
    fn gate_forecast_tracks_course_changes_across_snapshots() {
        let mut host = Sim::new(12, &players(2));
        let mut peer = Sim::new(34, &players(2));
        let ex = host.extraction();
        let gate = ex.gate();
        let place = |x, z| {
            let (dx, dz) = rotate(x, z, ex.gate_yaw.into());
            Pos {
                x: gate.x + dx,
                z: gate.z + dz,
            }
        };
        let velocity = |vx, vz| {
            let (x, z) = rotate(vx, vz, ex.gate_yaw.into());
            Vel { x, y: 0, z }
        };
        let pos = place(0, -4 * UNIT);
        let low = PilotPose {
            kind: VehicleKind::Plane,
            pos,
            yaw: ex.gate_yaw.into(),
            alt: ground_at(gate) + UNIT / 10 - ground_at(pos),
            vel: velocity(0, UNIT / 5),
        };
        host.step(&neutral_for(&host), &BTreeMap::from([(PlayerId(1), low)]));
        assert!(host.extraction().inbound);
        assert_eq!(host.extraction().drop_line, None);
        let mut step = |pose: PilotPose, expected| {
            let pilot = PlayerId(1);
            let mut inputs = neutral_for(&host);
            inputs.get_mut(&pilot).unwrap().buttons = buttons::DROP_LINE;
            host.step(&inputs, &BTreeMap::from([(pilot, pose)]));
            assert_eq!(
                host.extraction().drop_line,
                (pose.kind == VehicleKind::Plane).then_some(Attempt {
                    tick: host.tick(),
                    hit: expected
                })
            );
            let bytes = host.core_snapshot().to_bytes();
            peer.apply_core_snapshot(CoreSnapshot::from_bytes(&bytes).unwrap());
            assert_eq!(peer.extraction(), host.extraction());
            assert_eq!(peer.extraction().gate(), gate);
            assert_eq!(peer.extraction().inbound, expected);
        };
        let mut plane = low;
        plane.kind = VehicleKind::Ship;
        step(plane, false);
        plane = low;
        plane.vel = velocity(0, UNIT / 20);
        step(plane, false);
        step(low, true);
        plane.vel = velocity(UNIT / 10, UNIT / 5);
        step(plane, false);
        plane.pos = place(-2 * UNIT, -4 * UNIT);
        plane.alt = ground_at(gate) + UNIT / 10 - ground_at(plane.pos);
        step(plane, true);
        plane.vel.y = UNIT / 10;
        step(plane, false);
        plane = low;
        plane.alt += 2 * UNIT;
        step(plane, false);
        plane = low;
        plane.vel = velocity(0, -UNIT / 5);
        step(plane, false);
        step(low, true);
        plane = low;
        plane.pos = place(0, UNIT / 10);
        step(plane, false);
        step(low, true);
        step_on_foot(&mut host, &neutral_for(&peer));
        assert!(!host.extraction().inbound);
        let mut inputs = neutral_for(&host);
        inputs.get_mut(&PlayerId(1)).unwrap().buttons = buttons::DROP_LINE;
        host.step(
            &inputs,
            &BTreeMap::from([(PlayerId(0), low), (PlayerId(1), plane)]),
        );
        assert!(host.extraction().inbound);
        assert!(!host.extraction().drop_line.unwrap().hit);
        inputs.get_mut(&PlayerId(0)).unwrap().buttons = buttons::DROP_LINE;
        for (a, b) in [(low, plane), (plane, low)] {
            host.step(
                &inputs,
                &BTreeMap::from([(PlayerId(0), a), (PlayerId(1), b)]),
            );
            assert!(host.extraction().drop_line.unwrap().hit);
        }
        host.reset();
        assert_eq!(host.extraction().drop_line, None);
    }

    #[test]
    fn a_piloting_player_rides_its_craft() {
        let mut sim = Sim::new(0, &players(1));
        let craft = sim.spawn_frame.place(0, FAR_BANK_DISTANCE / 2);
        let pilots = BTreeMap::from([(
            PlayerId(0),
            PilotPose {
                kind: VehicleKind::Plane,
                pos: craft,
                yaw: 7,
                alt: 0,
                vel: Vel::default(),
            },
        )]);
        sim.step(&neutral_for(&sim), &pilots);
        let p0 = sim.player(PlayerId(0)).unwrap();
        assert_eq!(p0.pos(), craft, "the walker rides the fed craft pose");
        assert_eq!(p0.yaw(), 7, "facing follows the craft too");
    }

    #[test]
    fn rattle_is_one_grounded_pull_and_clearance_follows_physics() {
        let id = PlayerId(0);
        let mut host = Sim::for_game(281, &[id], true);
        let mut peer = Sim::new(4, &[id]);
        let pull = BTreeMap::from([(id, Input::new(0., 0., 0., buttons::RATTLE))]);
        step_on_foot(&mut peer, &pull);
        assert_eq!(peer.extraction().rattle, None);
        let pilot = PilotPose {
            kind: VehicleKind::Plane,
            pos: host.spawn_frame.origin,
            yaw: 0,
            alt: 0,
            vel: Vel::default(),
        };
        host.step(&pull, &BTreeMap::from([(id, pilot)]));
        assert_eq!(host.extraction().rattled_at(), None);
        host.players.get_mut(&id).unwrap().alt = UNIT;
        step_on_foot(&mut host, &pull);
        assert_eq!(host.extraction().rattled_at(), None);
        assert_eq!(
            host.extraction().rattle,
            Some(Attempt {
                tick: host.tick(),
                hit: false
            })
        );
        host.players.get_mut(&id).unwrap().alt = 0;
        step_on_foot(&mut host, &pull);
        let fired = host.tick();
        assert!(host.extraction().drawing_sally(fired + 8 * TICK_HZ - 1));
        assert!(!host.extraction().drawing_sally(fired + 8 * TICK_HZ));
        assert_eq!(host.extraction().lane, Lane::Blocked);
        for (clear, expected) in [
            (false, Lane::Blocked),
            (true, Lane::Clear),
            (false, Lane::Blocked),
        ] {
            host.update_lane(clear, false);
            step_on_foot(&mut host, &pull);
            peer.apply_core_snapshot(
                CoreSnapshot::from_bytes(&host.core_snapshot().to_bytes()).unwrap(),
            );
            assert_eq!(peer.extraction().lane, expected);
            assert_eq!(peer.extraction().rattled_at(), Some(fired));
        }
        host.reset();
        assert_eq!(host.extraction().rattled_at(), None);
        assert_eq!(host.extraction().lane, Lane::Blocked);
    }

    #[test]
    fn late_join_gets_the_decision_until_retry_even_after_the_rescuer_leaves() {
        use crate::{
            SyncStamp,
            client::{ClientSim, TickMsg},
            server::Server,
        };
        let me = PlayerId(0);
        let runner = PlayerId(1);
        for result in [Outcome::Extracted, Outcome::PlaneStrike] {
            let mut sim = Sim::for_game(281, &[me, runner], true);
            sim.players.get_mut(&me).unwrap().vel.x = 300;
            if result == Outcome::PlaneStrike {
                sim.extraction.inbound = true;
                sim.update_lane(false, true);
            }
            catch_line(&mut sim, runner);
            assert_eq!(sim.outcome(), result);
            assert_eq!(sim.player(me).unwrap().vel(), Vel::default());
            sim.update_lane(true, true);
            sim.despawn_departed_player(runner);
            let mut host = Server::new(me, &[me], sim);
            let join = host.admit(SyncStamp::for_game(true));
            let mut peer = ClientSim::join_at(0, &join.roster, join.pid, join.effective_tick);
            let restart = join.effective_tick + 2;
            for issue_tick in host.sim().tick()..=restart {
                let buttons = if issue_tick == restart {
                    buttons::RESTART
                } else {
                    0
                };
                host.advance(TickMsg {
                    issue_tick,
                    input: Input::new(0., 0., 0., buttons),
                    pilot: None,
                });
                let bytes = host.step_next(Default::default()).snapshot;
                if issue_tick < join.effective_tick {
                    continue;
                }
                peer.apply_core_snapshot(CoreSnapshot::from_bytes(&bytes).unwrap());
                assert!(peer.sim().has_player(join.pid));
                assert!(!peer.sim().extraction().inbound);
                assert_eq!(
                    peer.sim().outcome(),
                    if issue_tick == restart {
                        Outcome::Ongoing
                    } else {
                        result
                    }
                );
            }
            assert_eq!(peer.sim().extraction().line_arrival, None);
            assert_eq!(peer.sim().extraction().lane, Lane::Blocked);
        }
    }

    #[test]
    fn sally_starts_on_level_ground_after_retry() {
        let mut sim = Sim::for_game(281, &players(1), true);
        let first = sim.sally_spawn();
        for _ in 0..4 {
            let player = sim.player(PlayerId(0)).unwrap();
            assert_eq!(ground_at(player.pos()), ground_at(sim.sally_spawn().0));
            sim.reset();
            assert_ne!(sim.sally_spawn(), first);
        }
    }

    #[test]
    fn restart_resets_the_round_to_spawn() {
        let mut sim = Sim::new(0xBEEF, &players(2));
        // The determinism mirror: same seed, same input history ⇒ the same restart
        // draw — the property that keeps every peer's picture of a restart identical.
        let mut twin = Sim::new(0xBEEF, &players(2));
        let world = |s: &Sim| (s.players().collect::<Vec<_>>(), s.extraction(), s.outcome());
        let opening = world(&sim);
        let mut fwd = BTreeMap::new();
        fwd.insert(PlayerId(0), Input::new(0.3, 1.0, 0.5, 0));
        fwd.insert(PlayerId(1), Input::new(-0.2, 1.0, 0.0, 0));
        for _ in 0..50 {
            step_on_foot(&mut sim, &fwd);
            step_on_foot(&mut twin, &fwd);
        }
        let mut restart = BTreeMap::new();
        restart.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::RESTART));
        restart.insert(PlayerId(1), Input::default());
        let edge = step_on_foot(&mut sim, &restart);
        assert!(edge, "the press reports the restart edge");
        assert_eq!(sim.tick(), 51, "the tick stays monotone across a restart");
        assert_eq!(sim.outcome(), Outcome::Ongoing);
        assert!(
            sim.players()
                .all(|(_, p)| p.status() == PlayerStatus::InPlay),
            "a restart revives everyone at spawn"
        );
        assert_ne!(
            world(&sim),
            opening,
            "the restart draws a FRESH spawn layout off the seed's stream (rl#305), \
             not a replay of the round-1 locale"
        );
        step_on_foot(&mut twin, &restart);
        assert_eq!(
            world(&sim),
            world(&twin),
            "a restarted round is deterministic in (seed, input history)"
        );
    }

    #[test]
    fn restart_works_after_the_round_is_decided() {
        let mut sim = Sim::new(0, &players(1));
        catch_line(&mut sim, PlayerId(0));
        assert_eq!(sim.outcome(), Outcome::Extracted);
        let tick_at_end = sim.tick();
        let mut restart = BTreeMap::new();
        restart.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::RESTART));
        step_on_foot(&mut sim, &restart);
        assert_eq!(sim.outcome(), Outcome::Ongoing, "restart revives the round");
        assert_eq!(sim.tick(), tick_at_end + 1, "the tick keeps counting");
        assert_eq!(
            sim.player(PlayerId(0)).unwrap().status(),
            PlayerStatus::InPlay,
            "the player is back in the round after a post-extraction restart"
        );
    }

    #[test]
    fn restart_is_edge_triggered_not_level() {
        let mut sim = Sim::new(0, &players(1));
        let mut held = BTreeMap::new();
        held.insert(PlayerId(0), Input::new(0.0, 0.0, 0.0, buttons::RESTART));
        assert!(step_on_foot(&mut sim, &held), "first press restarts");
        assert!(
            !step_on_foot(&mut sim, &held),
            "a held key doesn't re-restart"
        );
        assert!(
            !step_on_foot(&mut sim, &held),
            "still held, still no re-restart"
        );
        assert_eq!(sim.tick(), 3, "every tick counted, restart included");
        let neutral = neutral_for(&sim);
        assert!(!step_on_foot(&mut sim, &neutral), "release: no restart");
        assert!(
            step_on_foot(&mut sim, &held),
            "a new press after release restarts again"
        );
    }

    #[test]
    fn restart_keeps_two_peers_in_lockstep() {
        let mut a = Sim::new(0x5151, &players(2));
        let mut b = Sim::new(0x5151, &players(2));
        let mut restarts = 0u32;
        for t in 0..120u64 {
            let mut inputs = BTreeMap::new();
            let restart_bit = if t == 40 { buttons::RESTART } else { 0 };
            inputs.insert(PlayerId(0), Input::new(0.4, 1.0, 0.2, 0));
            inputs.insert(PlayerId(1), Input::new(-0.3, 1.0, -0.1, restart_bit));
            restarts += u32::from(step_on_foot(&mut a, &inputs));
            step_on_foot(&mut b, &inputs);
            assert_eq!(
                a.state_hash(),
                b.state_hash(),
                "peers must stay bit-identical across a restart (tick {t})"
            );
        }
        assert_eq!(restarts, 1, "the mid-run restart fired exactly once");
        assert_eq!(a.tick(), 120, "a restart never rewinds the tick");
    }
}
