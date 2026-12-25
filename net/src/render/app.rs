use super::driver::{
    LocalVehicle, PendingRound, drive_client_sim, ensure_round_installed, install_round,
    teardown_round,
};
use super::input::{gather_input, sync_cursor};
use super::scene::{
    apply_transforms, place_extraction_pillar, reconcile_avatars, spawn_fp_camera, spawn_world,
    sync_ground_anchor,
};
use super::*;

pub enum Boot {
    Menu { seed: u64 },
    Round(Box<(ClientSim, Option<NetDriver>)>),
}

#[derive(States, Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum AppPhase {
    /// The boot menu: choose Host / Join. egui only.
    #[default]
    Menu,
    Connecting,
    /// The round is live: the FP client runs.
    Playing,
}

pub fn build_windowed_app(
    boot: Boot,
    moon: crab_world::moon::Moon,
    sally: Option<SallyAssets>,
) -> anyhow::Result<App> {
    let mut app = App::new();
    let stamp = net_proto::SyncStamp::for_game(sally.is_some());
    if let Some(assets) = sally {
        super::sally::install(&mut app, assets);
    }
    let window = Window {
        title: "Giant Crab Rescue".into(),
        // gamescope forces fullscreen but a plain desktop leaves a Windowed app
        // windowed; BorderlessFullscreen makes the app own the policy on every target.
        mode: WindowMode::BorderlessFullscreen(MonitorSelection::Primary),
        ..default()
    };
    // The browser's "fullscreen" is the canvas filling its parent — real fullscreen
    // needs a user gesture the boot path doesn't have. The page owns the layout; the
    // game binds to the one canvas the web entry ships (game-web/index.html).
    #[cfg(target_family = "wasm")]
    let window = Window {
        mode: WindowMode::Windowed,
        canvas: Some("#gcr-canvas".into()),
        fit_canvas_to_parent: true,
        ..window
    };
    // Web assets are baked (rl#411 stage 6): point the AssetServer at the pack's
    // in-memory tree instead of bevy's HTTP reader.
    #[cfg(target_family = "wasm")]
    crab_world::assets::register_web_asset_source(&mut app);
    app.add_plugins(crab_world::app_boot::base_plugins(Some(window)));
    app.add_plugins(crab_world::sky::NightSkyPlugin { moon });
    super::audio::install(&mut app);
    super::ambience::install(&mut app);
    app.add_plugins(crab_world::physics::ArenaWorldPlugin);
    install_craft_physics(&mut app);
    app.init_state::<AppPhase>();

    // The controls hint/overlay is app-global chrome (rl#117): the plugin owns its whole
    // lifecycle, and the per-phase sync systems below only retarget its ActiveContext
    // (Menu ↔ vehicles).
    app.add_plugins(crab_world::controls::ControlsOverlayPlugin::<GcrControls>::default());
    // In-game screenshot (rl#405): L3+R3 chord / F12, PNG + OTLP line.
    #[cfg(not(target_family = "wasm"))]
    super::live_screenshot::install(&mut app);
    app.add_systems(
        Update,
        session_controls
            .after(sync_controls_context)
            .after(sync_menu_controls_context),
    );

    app.init_non_send::<PendingRound>()
        .add_systems(
            OnEnter(AppPhase::Playing),
            (
                ensure_round_installed,
                spawn_world,
                super::inbound::spawn,
                spawn_fp_camera,
                super::audio::spawn_wind,
            )
                .chain(),
        )
        .add_systems(
            Update,
            (
                gather_input,
                drive_client_sim,
                // Directly after the sim step, before ANY consumer: the render
                // origin must be current when poses/transforms are written, or a
                // round's first frame renders against the previous locale (rl#354).
                sync_ground_anchor.before(crab_world::ground::apply_ground_anchor),
                super::sally::render,
                reconcile_avatars,
                apply_transforms,
                place_extraction_pillar,
                super::scene::snapper_pose,
                super::scene::track_tags,
                super::audio::drive_wind,
                super::ambience::spawn_ambience,
                super::ambience::update_context,
                super::ambience::drive_layers,
                super::inbound::update,
                super::inbound::update_bank,
            )
                .chain()
                .run_if(in_state(AppPhase::Playing)),
        )
        .add_systems(
            OnExit(AppPhase::Playing),
            (
                teardown_round,
                super::audio::despawn_wind,
                super::ambience::despawn_ambience,
            ),
        )
        .add_systems(Update, sync_cursor)
        .add_systems(
            Update,
            (
                sync_controls_context
                    .after(drive_client_sim)
                    .run_if(in_state(AppPhase::Playing)),
                sync_menu_controls_context.run_if(not(in_state(AppPhase::Playing))),
            )
                .before(update_controls_ui::<GcrControls>),
        );

    match boot {
        Boot::Round(round) => {
            let (client, net) = *round;
            let crate::menu::ReadyMatch { client, net } =
                start_round(crate::menu::ReadyMatch { client, net })
                    .map_err(|msg| anyhow::anyhow!(msg))?
                    .into_ready();
            install_round(app.world_mut(), client, net);
            app.world_mut()
                .resource_mut::<NextState<AppPhase>>()
                .set(AppPhase::Playing);
        }
        Boot::Menu { seed } => {
            app.insert_resource(BootedWithMenu);
            app.add_plugins(menu::MenuPlugin { seed, stamp });
        }
    }

    super::vehicle_view::register(&mut app);

    Ok(app)
}

#[derive(Resource, Clone, Copy)]
pub(super) struct BootedWithMenu;

#[derive(Resource)]
pub(super) struct RoundOver {
    pub(super) message: String,
    pub(super) host: crate::menu::EndpointId,
}

/// A round whose peers passed the shared-world check — the only kind that may enter
/// Playing.
pub(super) struct SyncedRound(crate::menu::ReadyMatch);

impl SyncedRound {
    pub(super) fn into_ready(self) -> crate::menu::ReadyMatch {
        self.0
    }
}

pub(super) fn start_round(ready: crate::menu::ReadyMatch) -> Result<SyncedRound, String> {
    check_synced(ready.net.as_ref().map(NetDriver::synced)).map(|()| {
        // tracing, not println: the one round-entry marker that reaches every
        // platform's log sink (the web verify greps it from the browser console).
        tracing::info!(
            "ROUND_ARMED net={}",
            if ready.net.is_some() { "peers" } else { "solo" }
        );
        SyncedRound(ready)
    })
}

/// `None` is solo: no formation ran, nothing to disagree with.
pub(super) fn check_synced(synced: Option<bool>) -> Result<(), String> {
    if synced != Some(false) {
        return Ok(());
    }
    Err(
        "refusing to start the round — peers disagree on the terrain bake or Sally. \
         Run the identical build with matching --sally settings, then re-form the match."
            .to_string(),
    )
}

/// The crafts' physics, pumped by hand on the host ([`super::physics_pump`]).
pub(super) fn install_craft_physics(app: &mut App) {
    app.add_plugins(crab_world::physics::WorldPhysicsPlugin)
        .add_plugins(crab_world::vehicle::VehiclePlugin);
    super::physics_pump::park_fixed_auto_pump(app);
}

#[derive(Default)]
struct SessionInput {
    key: Option<(KeyCode, std::time::Duration)>,
    clicks: BTreeMap<Entity, (GamepadButton, std::time::Duration)>,
    in_menu: bool,
}

fn session_controls(
    context: Res<ActiveContext<GcrControls>>,
    keys: Res<ButtonInput<KeyCode>>,
    pads: Query<(Entity, &Gamepad)>,
    time: Res<Time<Real>>,
    mut input: Local<SessionInput>,
    mut overlay: ResMut<crab_world::debug_overlay::DebugOverlay>,
    mut exit: MessageWriter<AppExit>,
) {
    use std::time::Duration;
    let ctx = context.get();
    let menu = ctx == GcrContext::Menu;
    if input.in_menu != menu {
        *input = SessionInput {
            in_menu: menu,
            ..default()
        };
    }
    let row = |action| controls::context_binding(&controls::BINDINGS, ctx, action);
    let performance = row(Action::Performance);
    let quit = (!menu).then(|| row(Action::Quit));
    let mut toggle = performance.keys().any(|key| keys.just_pressed(key));
    let now = time.elapsed();
    let held = |start: Duration| now - start >= Duration::from_secs(1);
    let mut leave = false;
    if let Some(key) = quit.and_then(|q| q.keys().find(|&k| keys.just_pressed(k))) {
        input.key = Some((key, now));
    }
    if let Some((key, start)) = input.key {
        if keys.pressed(key) {
            leave = held(start);
        } else {
            input.key = None;
        }
    }

    // Both sticks take a screenshot. Consume the entire click in either order.
    for (id, pad) in &pads {
        let mut buttons = performance
            .buttons()
            .chain(quit.into_iter().flat_map(|q| q.buttons()));
        if let Some(button) = buttons.find(|&b| pad.just_pressed(b)) {
            input.clicks.insert(id, (button, now));
        }
    }
    input.clicks.retain(|&id, &mut (button, start)| {
        let Ok((_, pad)) = pads.get(id) else {
            return false;
        };
        if pad.pressed(GamepadButton::LeftThumb) || pad.just_released(GamepadButton::LeftThumb) {
            return false;
        }
        let long = held(start) && quit.is_some_and(|q| q.buttons().any(|b| b == button));
        if pad.pressed(button) {
            leave |= long;
            return true;
        }
        toggle |= !long && pad.just_released(button) && performance.buttons().any(|b| b == button);
        false
    });
    if toggle {
        overlay.visible = !overlay.visible;
    }
    if leave {
        exit.write(AppExit::Success);
    }
}

pub(super) fn sync_controls_context(
    vehicle: Res<LocalVehicle>,
    mut ctx: ResMut<ActiveContext<GcrControls>>,
) {
    ActiveContext::sync(&mut ctx, vehicle.context());
}

/// The not-Playing twin of [`sync_controls_context`]: menu and lobby (Connecting) share
/// the one Menu context (rl#117).
fn sync_menu_controls_context(mut ctx: ResMut<ActiveContext<GcrControls>>) {
    ActiveContext::sync(&mut ctx, GcrContext::Menu);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crab_world::debug_overlay::DebugOverlay;
    use std::time::Duration;

    #[test]
    fn session_taps_holds_and_screenshots() {
        for pad in [false, true] {
            let mut app = App::new();
            app.init_resource::<Time<Real>>()
                .init_resource::<ActiveContext<GcrControls>>()
                .init_resource::<ButtonInput<KeyCode>>()
                .init_resource::<DebugOverlay>()
                .add_systems(Update, session_controls);
            let id = app.world_mut().spawn(Gamepad::default()).id();
            let second = app.world_mut().spawn(Gamepad::default()).id();
            let mut frame = |ctx, ms, down, other, visible, quit| {
                let world = app.world_mut();
                use bevy::ecs::system::RunSystemOnce;
                world
                    .run_system_once(move |mut context: ResMut<ActiveContext<GcrControls>>| {
                        ActiveContext::sync(&mut context, ctx)
                    })
                    .unwrap();
                world
                    .resource_mut::<Time<Real>>()
                    .advance_by(Duration::from_millis(ms));
                let mut keys = world.resource_mut::<ButtonInput<KeyCode>>();
                keys.clear();
                if !pad {
                    if down {
                        keys.press(KeyCode::Escape);
                    } else {
                        keys.release(KeyCode::Escape);
                    }
                    if other {
                        keys.press(KeyCode::F3);
                    } else {
                        keys.release(KeyCode::F3);
                    }
                } else {
                    let mut extra = world.get_mut::<Gamepad>(second).unwrap();
                    extra.digital_mut().clear();
                    if ms == 999 {
                        extra.digital_mut().press(GamepadButton::RightThumb);
                    }
                    let mut gp = world.get_mut::<Gamepad>(id).unwrap();
                    let buttons = gp.digital_mut();
                    buttons.clear();
                    for (button, active) in [
                        (GamepadButton::RightThumb, down),
                        (GamepadButton::LeftThumb, other),
                    ] {
                        if active {
                            buttons.press(button);
                        } else {
                            buttons.release(button);
                        }
                    }
                }
                app.update();
                assert_eq!(app.world().resource::<DebugOverlay>().visible, visible);
                assert_eq!(app.should_exit().is_some(), quit);
            };
            use GcrContext::*;
            frame(Menu, 0, true, false, false, false);
            frame(Menu, 1200, true, false, false, false);
            frame(OnFoot, 1200, true, false, false, false);
            frame(OnFoot, 10, false, false, false, false);
            if pad {
                for first in [true, false] {
                    frame(OnFoot, 0, first, !first, false, false);
                    frame(OnFoot, 10, true, true, false, false);
                    frame(OnFoot, 1100, true, false, false, false);
                    frame(OnFoot, 10, false, false, false, false);
                }
            }
            if !pad {
                frame(OnFoot, 0, true, false, false, false);
                frame(OnFoot, 100, false, false, false, false);
            }
            for visible in [true, false] {
                frame(Plane, 1200, pad, !pad, visible != pad, false);
                frame(Plane, 150, pad, !pad, visible != pad, false);
                frame(Plane, 10, false, false, visible, false);
            }
            frame(Ship, 0, true, false, false, false);
            frame(Ship, 1100, false, false, false, false);
            frame(Ship, 1500, true, false, false, false);
            // A second controller starts its own hold one millisecond before the first finishes.
            frame(Ship, 999, true, false, false, false);
            frame(Ship, 1, true, false, false, true);
        }
    }
}
