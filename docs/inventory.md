# What earns a place in a rescue round?

At `8fdd923` a runner can win without another player doing anything. A pilot can
change craft in flight, but neither craft can save the runner. Keep the movement
and shared world. Spend the next design trial on an intervention that changes
the outcome. Holding the command modifier takes WASD away from steering
until the player releases it.

This is the #447 baseline for the rescue checklist in #451.
**Keep** preserves a capability, **rework** names its next box and **cut** names
the removal box. “Retired” means there is no live implementation to remove.
Recheck these rows against the chosen play loop after #448 and update the
affected rows with each landing. For every removal check the linked issues,
search all targets for remaining readers, writers, bindings and assets, sweep
feature-only tests and docs, run the covering suites and replay the surviving
action. Keep a regression for that action.

## How to read the evidence

Run Cargo inside `nix-shell`. Fetch the nine beds with `bash scripts/fetch-ambience.sh`,
then `cargo build --release -p game`. Set `RL_CHORD_MAP_FILE` to a
different unused file path for each process and enable info logging.
The input times describe the script’s pace. Native audio went to a null output.
Signal tests cover the mix. Audibility during a rescue still needs a listening trial.

* **Solo** — launch `game play`, press Down and Enter, then walk with W.
  Hold right mouse separately for each of WA, WD, SS, AD, D and WWSSAD.
  The first hold lasted 1.64 s with a 220 ms key delay and 380 ms pauses.
  The driver logged plane, ship, foot and a new spawn in that order. Quit exited cleanly.
* **Pair** — run `game play --host --discover-secs 16` and
  `game play --join --discover-secs 16` in separate windows on the same
  machine. The two processes agreed on two participants in 2.4 and 3.3 s.
  Repeat the walk and codes on both. Both logged peers, two cockpit
  engagements and return to foot. Both saves contained UL, UR, DD, LR, R
  and UUDDLR. Automatic formation elects a server. CLI labels alone do not
  identify the authority.
* **Goal** — start another solo round and hold left mouse, Shift and W from
  the initial heading for 43 s. The first run logged no decision before restart.
  A repeat with a 78 s hold logged Extracted 45.19 s after the round armed.
  Retry returned the player to InPlay.
  The windows used different seeds. For a controlled check, call
  `Sim::new(0, &[PlayerId(0), PlayerId(1)])` and step with no pilots,
  neutral input for 0 and `Input::new(0., 1., 0., buttons::SPRINT | buttons::ACTION)`
  for 1. At tick 999 player 1 extracted while 0 remained InPlay. One player
  alone using the same inputs also won at tick 999, both on seed 0 and on the
  first window's seed `0x21c01dcc78b3912c`. The window miss is unexplained.
* **Tests** — `cargo test -- --test-threads=2`. All 400 tests passed with none ignored.
  Short test names or distinctive fragments below identify the checks.
  A test of a binding or stream does not imply a physical pad or listening trial.
* **Tree** — inspect `git ls-files`, `game play --help`, both screenshot
  subcommands' help and `git grep` for the named symbols. For retired paths
  compare `git show --stat 0a912ff 236575e 916e85d` and the named issues.
  These are absence or entry-point checks only. In the tables, render files
  are in `net/src/render`, simulation in `net-proto/src` and world modules in
  `crab-world/src`.

## Runner, pilot and objective

| Feature | Entry and evidence | Decision and reason |
|---|---|---|
| Tiny first-person runner | `sim::PLAYER_HEIGHT` (0.051 m), `scene::spawn_fp_camera`, Solo, scaled near-clip test | Keep the low eye because it gives ground and air different sight lines. |
| Walk and strafe | `Sim::advance_player`, forward and sideways input tests | Keep heading-relative motion for approaching a pickup without losing sight of it. |
| Mouse and stick look | `input::gather_input`, pitch, yaw wrap and pad deadzone tests | Keep immediate camera response for tracking a flyby. |
| Sprint | Shift or stick click, `sprint_outpaces_walk`, Goal | Keep a sustained way to close distance on foot. |
| Jump and landing | Space or South, held and tapped peaks, coyote time and buffered landing tests | Keep variable height and forgiving takeoff for uneven ground. |
| Slide | C or East, `slide_entry_bursts` and `slide_jump` | Keep the single burst because speed has to be earned before another skid. |
| Spawn location and facing | `SpawnFrame`, Solo restart and tile-interior test | Keep seeded placement for repeatable trials across grades. |
| Extraction | Click or right trigger, Goal, `airborne_walker_cannot_extract` | Rework in **First rescue** because any one grounded arrival currently wins without help. |
| End of round | `Sim::settle_outcome`, `log_round_edges`, frozen-outcome test | Rework in **Round result** because the two states Ongoing and Extracted cannot explain a failed save. |
| Retry | `Sim::step`, Solo and `restart_keeps_two_peers` | Keep the shared edge-triggered reset so a held input cannot keep rerolling the start. |
| Board and exit | `driver::apply_vehicle_request`, Pair, boarding and plane-exit momentum tests | Keep velocity transfer so leaving a fast craft has consequences. |
| Change craft in place | `vehicle::manage_vehicles`, Pair and `kind_switch_morphs` | Keep the current switch for role trials since a second lobby would interrupt a rescue. |
| Plane | `flight_control`, lift, throttle, rudder, turn and loop tests | Keep airspeed-dependent control because lining up a pass costs height and time. |
| Ship | #40, `ShipControl`, strafe, spin, sink and match-velocity tests | Keep this distinct precision flight option for comparison without requiring a third rescuer. |
| Craft recovery | `rescue_lost_crafts`, buried, escaped and nonfinite craft tests | Keep parking invalid bodies so a bad landing cannot strand the session. |
| Cockpit | `cockpit_camera`, Pair, host and client cockpit clock tests | Keep first-person flight tied to actual physics poses so the approach is judgeable. |
| Remote craft and exhaust | `vehicle_view`, model swap, silhouette and plume-axis tests | Keep visible thrust and collider-bounded models to signal a pilot's approach. |
| Other runners | `reconcile_avatars`, Pair and Tree (capsule mesh) | Rework in **Ally silhouette** because a plain capsule gives no indication of the help a teammate needs. |
| Pickup marker | `place_extraction_pillar`, Goal and Tree (emissive cylinder) | Rework in **Escape marker** so the destination remains identifiable from both altitudes. |
| Threat and contact | #449, Tree finds Sally in the harness and no actor in `install_craft_physics` | Rework in **Bring Sally into play** because the current run has no pursuing body to interrupt it. |
| Rescue intervention | #38, Goal and Tree (`Action` has Extract and no help verb) | Rework in **Rescue action** so a pilot and a runner can each change the other's fate. |

## Controls, discovery and information

| Feature | Entry and evidence | Decision and reason |
|---|---|---|
| Menu navigation | `gather_menu_inputs`, Solo, click focus and chooser cycle tests | Keep click, keys, stick and d-pad navigation so joining needs no mouse. |
| Device hints and legend | Tab or View, `ControlsOverlayPlugin`, reveal and glyph tests | Keep device-specific help because the same button has different jobs on foot and aboard. |
| Context dispatch | `GcrControls`, `gather_input`, rebind tests | Keep named directions and device inputs with their prompts so changing a cockpit binding cannot change the other craft. |
| Ship lift and roll | `ship_keys_match_pad_axes_and_prompts` checks Shift/C for up/down and Q/E for left/right roll | Keep keyboard and pad on the same axes so either device gives full flight control. |
| Held command entry | #330, `GCR_CHORDS`, Solo, `code_buffers_while_held` | Cut in **Cut chord codes** because typing suppresses WASD and d-pad motion (sticks stay live) and execution waits for release. |
| Discovery tree | #358 and #380, `chord_map::MapTree`, discovered-only and nested-circle tests | Cut in **Remove discovery** because finding an emergency action by guessing paths delays the first save. |
| Saved and shared codes | #398, `DiscoveredCodes`, Pair, reload and remote-only tests | Cut in **Remove code state** because local saves and snapshot payloads exist only to populate that tree. |
| Tap notes and resolution | #359, `instrument::frame_phrase`, pitch and cadence tests | Cut in **Remove melody** because a musical acknowledgement competes with the event it should convey. |
| Free play | #369, `ChordCapture`, `long_codes_are_captured_whole` | Cut in **Remove free play** because unbounded phrases tie up the direction keys with no round action. |
| World muffling | `audio::drive_muffle`, `bus_duck_lands_at_wind_rate` | Cut in **Remove ducking** because typing attenuates every outside cue to 0.22 gain under a 650 Hz filter. |
| Restart, exit and boarding shortcuts | `input::gather_input`, Solo and Pair | Rework in **Direct actions** so all seats can act on the first press. |
| Quit | `quit_game`, Solo and stray-tap guard test | Rework in **Safe exit** because hiding process exit behind six taps makes it hard to leave deliberately. |
| Performance overlay | F3 or LR, `debug_overlay`, Solo and ring cap test | Keep the FPS, simulation time and frame graph for diagnosing missed inputs. |
| Party HUD | #38, Tree finds lobby roster and in-round logs but no Party line | Rework in **Party line** so a runner can tell who is still available after a departure. |
| UI scaling | `app_boot::ui_scale_for`, Solo and scale tests | Keep one physical-height rule for menus and prompts across display sizes. |

## Session and authority

| Feature | Entry and evidence | Decision and reason |
|---|---|---|
| Native launch | `game/src/cmd/play.rs`, Solo and Pair | Keep menu boot and scripted formation for interactive and repeatable starts. |
| Offline solo | `solo_round` → `Coordinator::for_round`, Solo and coordinator test | Keep a client and server with zero remotes so rescues obey the same rules offline. |
| LAN discovery | `net-link/src/native.rs`, Pair | Keep discovery for nearby players without code entry. |
| Direct invitation | `draw_chooser`, `parse_join_dial`, Tree and chooser tests | Keep explicit endpoint codes for players outside discovery range. |
| Host lobby and roster | `draw_lobby`, `lobby_roster`, two-peer lobby and cancel tests | Keep self marking, host Start and cancellation so both seats can verify membership. |
| Formation and fallback | `FormationCore`, Pair, mismatched-roster and lone timeout tests | Keep agreement before play so two partial rosters cannot start different rounds. |
| Protocol and terrain check | `codec::ALPN`, `SyncStamp`, admission mismatch and unsynced-round tests | Keep refusal before play because mismatched terrain breaks contact agreement. |
| Input pacing | `Server::advance`, starvation, backlog and duplicate-input tests | Keep held axes while stripping repeated taps so a late packet cannot retrigger a rescue. |
| Prediction and reconciliation | `ClientSim`, local prediction and restart adoption tests | Keep local response with host correction to hide transit time without giving clients final say. |
| State transport | `codec`, `snapshot`, Pair, fragment, malformed frame and reassembly tests | Keep explicit reliable messages and replaceable state datagrams so stale frames cannot roll play back. |
| Simulation replay | `Sim::state_hash`, input-log replay and snapshot round trip tests | Keep deterministic checks to isolate disagreements without waiting for a live partner. |
| Pilot authority | `PilotIntent`, Pair, axis sanitization and pilot mask tests | Keep server checks so cockpit controls cannot also trigger foot actions. |
| Physics timing | `cadence`, `physics_pump`, host pump and parked auto-pump tests | Keep the server stepping 64 Hz physics against 30 Hz game ticks to avoid double stepping. |
| Pose smoothing | `pose` and `remote_vehicles`, stall, teleport and kind-cycle tests | Keep timestamped samples so a missed update cannot smear a reset across the map. |
| Late join | `admit_joiner`, join budget and live-state transfer tests | Keep admission into the current round to avoid throwing away a partner's progress. |
| Departure | `depart_gone_peers`, departure gap and roster churn tests | Keep effective-tick removal so a departed player cannot reappear from a stale update. |
| Server loss and rejoin | `poll_rejoin`, disconnected prompt and menu camera return tests | Keep explicit rejoin or leave to recover without restarting the application. |
| Rematch and teaching | #448, Tree finds restart and chooser but no rescue tutorial or session ending | Rework in **Complete session** so a new pair can learn, finish and swap roles. |

## Landscape, light and sound

| Feature | Entry and evidence | Decision and reason |
|---|---|---|
| Offline terrain bake | `scripts/terrain-bake`, committed artifact parse and datum test | Keep seeded offline generation so a level ships without a model server. |
| Heightfield and mesh | `TerrainGrid::gcr`, triangle sampler and banded mesh tests | Keep one grid for drawing, walking and contact so a visible landing site has physical meaning. |
| Boundary | `height_f64`, `advance_player`, seed 268 with one forward sprinter and no pilot reached 15345.00474 m on a horizontal axis at tick 2571, grounded past the 15345 m half-span | Rework in **Tile edge** to keep runners on the same finite surface as craft. |
| Small-body contact | `TerrainGrid::flat`, resting carapace test on fine cells, #445 | Rework in **Verify contacts** if probes fail because fine-cell success cannot certify the 30 m bake or 256 m fixtures. |
| Local render origin | `sync_ground_anchor`, anchor and uniform eye-path tests | Keep origin rebasing so distant spawns retain small movements. |
| Ground shading | `ground.wesl` and `ground_detail.wesl`, Solo and no-UV test | Keep biome tint, grain and relief as speed and slope cues. |
| Grass and stones | `ScatterPlugin`, deterministic chunk, surface placement and altitude tests | Keep near-ground detail that fades before it costs a pilot distant visibility. |
| Stars and fog | `NightSkyPlugin`, horizon consistency tests | Keep a continuous horizon to orient a banking pilot. |
| Moon and lighting | `RenderArgs::moon`, CLI help, phase, hue, traversal and freeze tests | Keep one light and disc with pose and timescale controls for matched comparisons. |
| Speed wind | `audio::profile`, loudness and plane brightness tests | Keep the synthetic speed cue because the cockpit hides ground contact. |
| Habitat beds | `ambience::LAYERS`, grass, valley and mountain tests | Keep birds, crickets, rustle and frogs to distinguish terrain by ear. |
| Gait sounds | `footsteps`, `grass_swish`, movement and release tests | Keep foot and brush sounds to signal motion close to the ground. |
| Engines | `plane_engine`, `ship_thruster`, craft gating test | Keep craft-specific loops so a change of vehicle has an audible consequence. |
| Loop mixing | `seal_loop`, seam blend and activation glide tests | Keep smooth transitions so a layer boundary cannot masquerade as an alert. |
| Rescue cues | #450, Tree finds wind, instrument and ambience in the windowed app | Rework in **Sound** because none of those sources identifies an approaching grab, opening or outcome. |

## Tools, assets and delivery

| Feature | Entry and evidence | Decision and reason |
|---|---|---|
| Live screenshot | `live_screenshot`, #405, F12 or both stick clicks, target consistency test | Keep asynchronous PNG output and confirmation for reporting a miss without blocking the next input. |
| Local scene replay | `game fp-screenshot --help`, Tree exposes seed, pack, stance windows, restart, camera, clock jitter and frame sequences | Keep controlled motion and framing for exact comparisons. |
| Network scene replay | `game net-screenshot --help`, Tree requires a joined round and exposes pilot scripting | Keep the remote view to catch divergent craft poses. |
| Scripted command entry | `fp-screenshot` and `net-screenshot`, CLI rejection test | Retired in **Remove code scripts** because synthetic direction taps and save overrides only exercised the command map. |
| Flight scripting | `--pilot-action FRAME:ACTION` in both screenshot tools, `gather_input` | Keep explicit plane, ship and exit requests so a replay can reproduce the same switches as window input. |
| Frame metrics | `frametime`, one-second flush, percentile and backpressure tests | Keep bounded snapshots to compare frame pacing without blocking play. |
| Optional telemetry | `otel::init`, export filter test and CLI help | Keep opt-in logs and metrics for diagnosing a remote session without requiring a collector to play. |
| Native assets | `native_asset_root`, strict-policy and missing-glyph tests, Solo | Keep a relocatable root with explicit development opt-out so release omissions fail loudly. |
| Control artwork | `GcrControls` glyph lookup, 18 PNGs and chip tests | Keep the licensed icons and text fallbacks for device changes. |
| Sound preparation | `scripts/fetch-ambience.sh`, nine WAVs fetched, format rejection test | Keep reproducible CC0 sources and a checked mono decoder. |
| Bundle validation | `game-web/run.sh require_tree`, all glyphs and eight of nine beds passed, then native boot with the same assets aborted on missing `footsteps.wav` | Rework in **Asset contract** because a partial package passes this check and fails at runtime. |
| Asset pack | `pack-assets`, deterministic ordering, duplicate and corrupt pack tests | Keep one checked download for predictable boot on slow connections. |
| Browser loading | `game-web/index.html` → `boot`, Web | Keep progress and in-memory preload so a long fetch is visible before the first frame. |
| Canvas focus and audio unlock | `game-web/verify.mjs`, Web | Keep gesture handling so Tab and right click reach play and the first click can start audio. |
| Browser solo | `game-web/src/lib.rs` → `run_game`, Web | Keep the shared game entry without binding a network session for offline play. |
| Browser multiplayer | `net-link/src/web.rs`, Tree and Web build only | Keep explicit relay dialing because browsers lack LAN discovery. |
| Browser build | `game-web/run.sh build`, Web | Rework in **Shorten browser checks** because compilation took over 90% of the full verification run. |
| Distribution and smoke check | `game-web/run.sh`, `server.mjs`, Web | Keep local distribution and hosted verification to catch bundle and startup regressions. |
| Build and test coverage | `shell.nix`, `test-map.json`, Tests and [iteration baseline](iteration.md) | Rework in **Shorten gameplay rebuilds** because a small flight edit still rebuilds the game dependency chain. |

**Package check** — copy the glyphs and all the beds except `footsteps.wav`
to a scratch asset root. Set `ASSETS_DIR` to its assets directory and run
the `require_tree` function from `game-web/run.sh` in isolation (exit 0).
Launch `game play` with `BEVY_ASSET_ROOT` pointing to that root and the
default strict policy (exit 134). Restore the complete set for play.

**Web** — `bash game-web/run.sh verify` passed in 966 s with a fresh web
target and fetched beds. The web release build took 877 s under concurrent
native test work. Compare with matched load and cache state before attributing
the delay. Chromium reported canvas focus, audio startup with gestures
both before and after boot, a solo round, a changed view under movement input and six
same-origin page requests with no link activity. Software rendering gave only
one frame per sample in the final eight reports. Interactive frame rate and
live cross-play remain unverified.

## Sally and evaluation

**Rig** — run `bash scripts/sally/sally.sh export base.glb` and
`bash scripts/sally/sally.sh rig rig.glb` with licensed input and local outputs
outside the asset tree. Export verification matched triangle winding. The new
61-bone rig finished a four-second drop with 16 substeps, finite state and
zero worst limit excess. Respect [NOTICE](../NOTICE) for all mesh derivatives.
Tests below used fixtures. No training run or slope verdict is implied.

| Feature | Entry and evidence | Decision and reason |
|---|---|---|
| Export and verification | `export.py` and `verify.py`, Rig | Keep geometry comparison so a conversion cannot silently change the body. |
| Skin and colliders | `skeleton.md` → `rig.py` → `Skeleton::from_glb`, Rig and missing-hinge test | Keep anatomy-derived hulls and limits so the visible body can follow physical contact. |
| Art and pose inspection | `render.py`, `compare.py`, `pose.py`, Tree and Rig entry points | Keep local mesh, hull and source comparisons to diagnose misalignment without shipping the mesh. |
| Headless simulation | `headless_world`, parallel scoring and exact replay tests | Keep graphics-free fixture runs for repeatable iteration. |
| Drop and contact solver | `sally-drop`, Rig, #439 and [timings](iteration.md) | Rework in **Speed up Sally** because the measured CPU cost exceeds a real-time budget. |
| Live physics configuration | `WorldPhysicsPlugin` sets one substep and `Skeleton` installs 16, Rig and Pair | Rework in **Shared solver** so testing and live play cannot silently give a hinge different dynamics. |
| Servo command filter | `eval::Env::step`, once-per-tick clamp and driver readout tests | Keep the single post-4ea38fd filter for matched controls across policies. |
| Actor | `policy::Driver`, mirrored view, stride clock and incompatible rig tests | Keep shared appendage control because a task change need not duplicate the rig. |
| Stand and righting | `sally-eval`, last-six-seconds and overturned tests | Keep both tasks to detect a faster actor that cannot recover or remain upright. |
| Left and right walks | `Task::WalkLeft` and `WalkRight`, named-side and turning tests | Keep signed body-relative progress so drift cannot pass for walking. |
| Terrain transfer | `sally::arena`, fine flat fixture versus `TerrainGrid::gcr`, #449 | Rework in **Measure hills** because flat scores cannot establish uphill or cross-slope reach. |
| Baselines and recording | `sally-eval --record`, zero, random and trained branches, exact episode replay test | Keep matched commands and recorded bone poses to isolate controller effects. |
| Direct search | `sally-train`, parent selection and stride refinement tests | Keep a reproducible search if **Train if needed** finds a real crossing failure. |
| Resume | `Trainer::replay`, log continuation and refusal tests | Keep reconstruction from verified scores to avoid losing completed generations. |
| Score tables | `sally.sh run` and `scores.py`, Tree and generation scoring test | Keep side-by-side controls within one pin and servo regime. |
| Policy clips | `sally.sh clips` and `clip.py`, Tree and recording path | Keep same-start motion comparisons to expose how a score was earned. |

## Earlier requirements with no live action

These decisions are already retired or unbuilt. The evidence is the Tree
check against the cited plan or deletion, so no removal remains to schedule.

| Feature | Entry checked | Decision and reason |
|---|---|---|
| Helicopter | #38, `VehicleKind` | Cut (retired) because the plane already carries the aerial rescue trial. |
| Friendly or hostile giant | #38, `spawn_world` | Cut (retired) to make Sally's threat readable before adding another giant. |
| Peer lockstep | #39, `Coordinator` and Pair | Cut (retired) because the authoritative server can advance through a missing remote input. |
| Separate platform handshake | #38, native and web link adapters | Cut (unbuilt) because the endpoint code already provides a common invitation format. |
| Alternate terrain looks | `0a912ff`, CLI help | Cut (retired) because the unused branches multiplied shader and bake combinations. |
| Moon songs | `0a912ff`, six remaining codes | Cut (retired) because CLI posing already covers lighting studies. |
| Instrument effects chain | #410, `instrument` and `audio` | Cut (unbuilt) because the proposed processing serves a retiring instrument. |
| Separate play demo and manual puppetry | `916e85d`, workspace targets | Cut (retired) because a separate scene could hide failures in a real session. |
| Old mesh fitting and fallback body | `916e85d`, Rig | Cut (retired) because current hulls derive from the same bones as the skin. |
| Pursuit, claws and live brain swapping | `236575e` and `916e85d`, Goal | Cut (retired) because the current actor must earn its reach through the new joints. |
| Legacy training and checkpoints | `916e85d`, `Trainer` | Cut (retired) because the old body and observations are incompatible. |
| PPO search | `57b5432`, parent selection test | Cut (retired) because direct search selects on the scored tasks themselves. |
| Standalone rollout and video commands | `916e85d`, current binary targets | Cut (retired) because recorded evaluation poses already support replay. |
