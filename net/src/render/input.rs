use super::driver::{FlightInput, PendingInput};
use super::*;

pub(super) struct PadAxes {
    pub(super) strafe: f32,
    pub(super) forward: f32,
    pub(super) d_yaw: f32,
    pub(super) d_pitch: f32,
}

pub(super) fn pad_stick_axes(left_stick: Vec2, right_stick: Vec2, dt: f32) -> PadAxes {
    let (mut strafe, mut forward) = (0.0, 0.0);
    if left_stick.length() > PAD_STICK_DEADZONE {
        strafe = left_stick.x;
        forward = left_stick.y;
    }
    let (mut d_yaw, mut d_pitch) = (0.0, 0.0);
    if right_stick.length() > PAD_STICK_DEADZONE {
        d_yaw = right_stick.x * PAD_LOOK_SPEED * dt;
        d_pitch = right_stick.y * PAD_LOOK_SPEED * dt;
    }
    PadAxes {
        strafe,
        forward,
        d_yaw,
        d_pitch,
    }
}

#[derive(Resource, Default)]
pub(super) struct CameraPitch(pub(super) f32);

#[derive(Resource, Default)]
pub(super) struct CameraYaw(pub(super) f32);

#[derive(Resource, Clone)]
pub struct PilotScript {
    actions: Vec<(u64, Action)>,
    walk_at: Option<u64>,
    jump_holds: Vec<(u64, Option<u64>)>,
    sprint_holds: Vec<(u64, Option<u64>)>,
    slide_holds: Vec<(u64, Option<u64>)>,
    park: bool,
    frame: u64,
}

impl PilotScript {
    pub fn new(actions: Vec<(u64, Action)>, walk_at: Option<u64>) -> Self {
        Self {
            actions,
            walk_at,
            jump_holds: Vec::new(),
            sprint_holds: Vec::new(),
            slide_holds: Vec::new(),
            park: false,
            frame: 0,
        }
    }

    pub fn with_restart_taps(mut self, taps: Vec<u64>) -> Self {
        self.actions
            .extend(taps.into_iter().map(|at| (at, Action::Restart)));
        self
    }

    pub fn with_jump_holds(mut self, holds: Vec<(u64, Option<u64>)>) -> Self {
        self.jump_holds = holds;
        self
    }

    pub fn with_sprint_holds(mut self, holds: Vec<(u64, Option<u64>)>) -> Self {
        self.sprint_holds = holds;
        self
    }

    pub fn with_slide_holds(mut self, holds: Vec<(u64, Option<u64>)>) -> Self {
        self.slide_holds = holds;
        self
    }

    pub fn with_park(mut self, park: bool) -> Self {
        self.park = park;
        self
    }

    fn advance(&mut self) {
        self.frame += 1;
    }

    fn executed(&self, action: Action) -> bool {
        self.actions.contains(&(self.frame, action))
    }

    fn drive(&self, ctx: GcrContext, pending: &mut PendingInput, flight: &mut FlightInput) {
        if ctx != GcrContext::OnFoot {
            if !self.park {
                flight.wasd = Vec2::Y;
                flight.rt = 0.5;
            }
            return;
        }
        if self.walk_at.is_some_and(|at| self.frame >= at) {
            pending.forward = 1.0;
            pending.yaw_delta = 0.02;
        }
        let frame = self.frame;
        let held = |holds: &[(u64, Option<u64>)]| {
            holds
                .iter()
                .any(|&(from, to)| frame >= from && to.is_none_or(|r| frame < r))
        };
        pending.jump |= held(&self.jump_holds);
        pending.sprint |= held(&self.sprint_holds);
        pending.slide |= held(&self.slide_holds);
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn gather_input(
    keys: Res<ButtonInput<KeyCode>>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    mouse_motion: Res<AccumulatedMouseMotion>,
    gamepads: Query<&Gamepad>,
    time: Res<Time>,
    vehicle: Res<super::driver::LocalVehicle>,
    window: Query<&Window, With<PrimaryWindow>>,
    mut pilot: Option<ResMut<PilotScript>>,
    mut pending: ResMut<PendingInput>,
    mut flight: ResMut<FlightInput>,
    mut pitch: ResMut<CameraPitch>,
    mut yaw: ResMut<CameraYaw>,
) {
    let dt = time.delta_secs();

    use super::driver::VehicleRequest;
    use crab_world::vehicle::VehicleKind;
    if let Some(script) = pilot.as_mut() {
        script.advance();
    }
    let executed = |action| {
        controls::BINDINGS.iter().any(|row| {
            row.action == action
                && row.contexts.contains(&vehicle.context())
                && row.just_pressed(&keys, &mouse_buttons, &gamepads)
        }) || pilot.as_ref().is_some_and(|script| script.executed(action))
    };
    if executed(Action::BoardPlane) {
        pending.vehicle = Some(VehicleRequest::Board(VehicleKind::Plane));
    }
    if executed(Action::BoardShip) {
        pending.vehicle = Some(VehicleRequest::Board(VehicleKind::Ship));
    }
    if executed(Action::ExitVehicle) {
        pending.vehicle = Some(VehicleRequest::Exit);
    }
    if executed(Action::Restart) {
        pending.restart = true;
    }

    let ctx = match pending.vehicle {
        Some(VehicleRequest::Board(VehicleKind::Plane)) => GcrContext::Plane,
        Some(VehicleRequest::Board(VehicleKind::Ship)) => GcrContext::Ship,
        Some(VehicleRequest::Exit) => GcrContext::OnFoot,
        None => vehicle.context(),
    };
    let delta = if window.single().is_ok_and(|w| w.focused) {
        mouse_motion.delta
    } else {
        Vec2::ZERO
    };
    let look = dispatch(
        &controls::BINDINGS,
        ctx,
        &keys,
        &mouse_buttons,
        &gamepads,
        delta,
        dt,
        &mut pending,
        &mut flight,
    );
    if let Some(script) = pilot {
        script.drive(ctx, &mut pending, &mut flight);
    }
    pending.yaw_delta -= look.x;
    pitch.0 = (pitch.0 + look.y).clamp(-PITCH_LIMIT, PITCH_LIMIT);
    yaw.0 = (yaw.0 - look.x).rem_euclid(std::f32::consts::TAU);
}

#[allow(clippy::too_many_arguments)]
fn dispatch(
    rows: &[crab_world::controls::Binding<GcrControls>],
    ctx: GcrContext,
    keys: &ButtonInput<KeyCode>,
    mouse: &ButtonInput<MouseButton>,
    pads: &Query<&Gamepad>,
    delta: Vec2,
    dt: f32,
    pending: &mut PendingInput,
    flight: &mut FlightInput,
) -> Vec2 {
    use Action::*;
    use controls::{MouseInput, context_binding};
    let row = |action| context_binding(rows, ctx, action);
    let held = |action| row(action).pressed(keys, mouse, pads);
    let motion = |action| {
        if row(action).keyboard.mouse.contains(&MouseInput::Motion) {
            delta
        } else {
            Vec2::ZERO
        }
    };
    let axis = |positive, negative| (held(positive) as i32 - held(negative) as i32) as f32;
    *flight = default();
    pending.forward = 0.;
    pending.strafe = 0.;
    if ctx == GcrContext::OnFoot {
        let mut forward = axis(MoveForward, MoveBack);
        let mut strafe = axis(StrafeRight, StrafeLeft);
        let mut look = motion(Look) * Vec2::new(MOUSE_SENS, -MOUSE_SENS);
        for gp in pads.iter() {
            let pad = pad_stick_axes(row(Move).stick(gp), row(Look).stick(gp), dt);
            forward += pad.forward;
            strafe += pad.strafe;
            look += Vec2::new(pad.d_yaw, pad.d_pitch);
        }
        pending.forward = forward.clamp(-1., 1.);
        pending.strafe = (-strafe).clamp(-1., 1.);
        pending.action |= held(Extract);
        pending.rattle |= row(Extract).just_pressed(keys, mouse, pads);
        pending.sprint |= held(Sprint);
        pending.jump |= held(Jump);
        pending.slide |= held(Slide);
        return look;
    }
    let stick = |action| {
        pads.iter()
            .map(|gp| row(action).stick(gp))
            .filter(|v| v.length() > PAD_STICK_DEADZONE)
            .sum()
    };
    let keyboard = |action| {
        let b = row(action);
        b.keys().any(|k| keys.pressed(k)) || b.mouse_buttons().any(|m| mouse.pressed(m))
    };
    let button = |a| {
        keyboard(a)
            || pads
                .iter()
                .any(|gp| row(a).buttons().any(|p| gp.pressed(p)))
    };
    let analog = |action| {
        let b = row(action);
        let mut value = keyboard(action) as i32 as f32;
        for gp in pads.iter() {
            for p in b.buttons() {
                value += gp.get(p).unwrap_or_default();
            }
        }
        value
    };
    match ctx {
        GcrContext::Plane => {
            pending.drop_line |= row(DropLine).just_pressed(keys, mouse, pads);
            flight.left = stick(PlaneAttitude);
            flight.mouse = motion(PlaneAttitude) * FLIGHT_MOUSE_SENS;
            flight.rt = analog(PlaneThrottle);
            flight.lt = analog(PlaneBrake);
            flight.lb = button(PlaneRudderLeft);
            flight.rb = button(PlaneRudderRight);
        }
        GcrContext::Ship => {
            flight.left = stick(ShipThrust);
            flight.right = stick(ShipAim);
            flight.mouse = motion(ShipAim) * FLIGHT_MOUSE_SENS;
            flight.wasd = Vec2::new(axis(ShipRight, ShipLeft), axis(ShipForward, ShipBack));
            flight.rt = analog(ShipLift);
            flight.lt = analog(ShipLower);
            flight.lb = button(ShipRollLeft);
            flight.rb = button(ShipRollRight);
            flight.match_vel = held(MatchVelocity);
        }
        _ => {}
    }
    Vec2::ZERO
}

pub(super) fn sync_cursor(
    phase: Res<State<AppPhase>>,
    motion: Res<AccumulatedMouseMotion>,
    mut window: Query<(&Window, &mut CursorOptions), With<PrimaryWindow>>,
    mut requested: Local<bool>,
) {
    let Ok((window, mut cursor)) = window.single_mut() else {
        return;
    };
    let active = *phase.get() == AppPhase::Playing && window.focused;
    if cursor.visible == active {
        cursor.visible = !active;
    }
    // Focus can arrive before the previous window releases the pointer. Request it
    // on first motion and don't retry every frame if the backend rejects the grab.
    if !active && *requested {
        *requested = false;
        cursor.grab_mode = CursorGrabMode::None;
    } else if active && !*requested && motion.delta != Vec2::ZERO {
        *requested = true;
        cursor.grab_mode = CursorGrabMode::Locked;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{Action::*, BINDINGS, GcrContext::*, Key, MouseInput, PadButton};
    use crate::menu::MenuInput;
    use crate::render::{
        driver::{FlightControl, flight_control},
        menu::gather_menu_inputs,
    };
    use bevy::ecs::system::SystemState;
    use crab_world::controls::{
        Binding,
        Device::{Gamepad as Pad, KeyboardMouse},
        Glyph, legend_for,
    };
    use crab_world::vehicle::VehicleKind;

    #[test]
    fn focus_routes_motion_and_requests_one_grab_per_focus_gain() {
        let mut app = App::new();
        app.insert_resource(State::new(AppPhase::Playing))
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .init_resource::<Time>()
            .init_resource::<super::super::driver::LocalVehicle>()
            .init_resource::<PendingInput>()
            .init_resource::<FlightInput>()
            .init_resource::<CameraPitch>()
            .init_resource::<CameraYaw>()
            .insert_resource(AccumulatedMouseMotion { delta: Vec2::ONE })
            .add_systems(Update, (sync_cursor, gather_input));
        let id = app
            .world_mut()
            .spawn((Window::default(), PrimaryWindow))
            .id();
        let step = |app: &mut App, focused, expected_grab, expected_turns: f32| {
            app.world_mut().get_mut::<Window>(id).unwrap().focused = focused;
            app.update();
            let world = app.world();
            let cursor = world.get::<CursorOptions>(id).unwrap();
            assert_eq!(cursor.visible, !focused);
            assert_eq!(cursor.grab_mode, expected_grab);
            assert_eq!(
                world.resource::<CameraPitch>().0,
                -expected_turns * MOUSE_SENS
            );
            assert_eq!(
                world.resource::<PendingInput>().yaw_delta,
                -expected_turns * MOUSE_SENS
            );
        };
        use CursorGrabMode::{Locked, None};
        step(&mut app, false, None, 0.);
        app.world_mut()
            .resource_mut::<AccumulatedMouseMotion>()
            .delta = Vec2::ZERO;
        step(&mut app, true, None, 0.);
        app.world_mut()
            .resource_mut::<AccumulatedMouseMotion>()
            .delta = Vec2::ONE;
        step(&mut app, true, Locked, 1.);
        step(&mut app, false, None, 1.);
        step(&mut app, true, Locked, 2.);
        // Simulate a backend refusing capture while the other window releases it.
        app.world_mut()
            .get_mut::<CursorOptions>(id)
            .unwrap()
            .grab_mode = None;
        step(&mut app, true, None, 3.);
        step(&mut app, false, None, 3.);
        step(&mut app, true, Locked, 4.);
        app.insert_resource(State::new(AppPhase::Menu));
        app.update();
        let cursor = app.world().get::<CursorOptions>(id).unwrap();
        assert!(cursor.visible);
        assert_eq!(cursor.grab_mode, None);
    }

    type Row = Binding<GcrControls>;
    fn change(rows: &mut [Row], action: Action) -> &mut Row {
        rows.iter_mut().find(|b| b.action == action).unwrap()
    }

    #[test]
    fn rebind_menu_foot_and_overlay_moves_the_prompt_and_the_press() {
        let mut rows = BINDINGS;
        change(&mut rows, MenuUp).pad.buttons = &[PadButton::DpadRight, PadButton::RightStick];
        change(&mut rows, MoveForward).pad.buttons = &[PadButton::DpadRight];
        change(&mut rows, StrafeRight).pad.buttons = &[PadButton::DpadUp];
        change(&mut rows, Slide).keyboard.keys = &[Key::Tab];
        change(&mut rows, Extract).keyboard.mouse = &[MouseInput::Middle];
        change(&mut rows, Performance).keyboard.keys = &[Key::V];
        change(&mut rows, RevealControls).keyboard.keys = &[Key::C];
        let glyphs = |ctx, device, label| {
            legend_for(&rows, ctx, device)
                .into_iter()
                .find(|l| l.label == label)
                .unwrap()
                .glyphs
        };
        assert_eq!(
            glyphs(Menu, Pad, "Up"),
            [
                Glyph::Label("D-right"),
                Glyph::Icon("controls/xbox_stick_r.png")
            ]
        );
        assert_eq!(glyphs(OnFoot, Pad, "Forward"), [Glyph::Label("D-right")]);
        assert_eq!(
            glyphs(Ship, Pad, "Tap for performance"),
            [Glyph::Label("R3")]
        );
        assert_eq!(
            glyphs(OnFoot, KeyboardMouse, "Rattle / extract"),
            [Glyph::Label("MMB")]
        );
        for ctx in [Menu, OnFoot, Plane, Ship] {
            assert_eq!(
                glyphs(ctx, KeyboardMouse, "Tap for performance"),
                [Glyph::Label("V")]
            );
            assert_eq!(glyphs(ctx, KeyboardMouse, "Controls"), [Glyph::Label("C")]);
        }
        for rebound in [false, true] {
            let mut world = World::new();
            let mut gp = Gamepad::default();
            gp.digital_mut().press(if rebound {
                GamepadButton::DPadRight
            } else {
                GamepadButton::DPadUp
            });
            world.spawn(gp);
            let mut state = SystemState::<Query<&Gamepad>>::new(&mut world);
            let pads = state.get(&world).unwrap();
            let mut keys = ButtonInput::default();
            let mut mouse = ButtonInput::default();
            mouse.press(if rebound {
                MouseButton::Middle
            } else {
                MouseButton::Left
            });
            keys.press(if rebound { KeyCode::KeyV } else { KeyCode::F3 });
            keys.press(if rebound { KeyCode::KeyC } else { KeyCode::Tab });
            for ctx in [Menu, OnFoot, Plane, Ship] {
                let row = |a| controls::context_binding(&rows, ctx, a);
                assert_eq!(row(Performance).just_pressed(&keys, &mouse, &pads), rebound);
                assert_eq!(row(RevealControls).pressed(&keys, &mouse, &pads), rebound);
            }
            let nav = gather_menu_inputs(&rows, &mouse, &keys, &pads, false, &mut false);
            assert_eq!(nav.contains(&MenuInput::Up), rebound);
            let mut foot = PendingInput::default();
            dispatch(
                &rows,
                OnFoot,
                &keys,
                &mouse,
                &pads,
                Vec2::ZERO,
                0.,
                &mut foot,
                &mut default(),
            );
            assert_eq!(foot.action, rebound);
            assert_eq!(foot.slide, !rebound);
            assert_eq!(foot.strafe, if rebound { 0. } else { -1. });
            assert_eq!(foot.forward, if rebound { 1. } else { 0. });
        }
    }

    #[test]
    fn rescue_rebinds_and_only_fires_on_the_press() {
        let mut rows = BINDINGS;
        for (ctx, action, label) in [
            (Plane, DropLine, "Drop line"),
            (OnFoot, Extract, "Rattle / extract"),
        ] {
            change(&mut rows, action).pad.buttons = &[PadButton::DpadRight];
            let line = legend_for(&rows, ctx, Pad)
                .into_iter()
                .find(|l| l.label == label)
                .unwrap();
            assert_eq!(line.glyphs, [Glyph::Label("D-right")]);
            for pad in [true, false] {
                let mut world = World::new();
                let mut gp = Gamepad::default();
                let mut mouse = ButtonInput::default();
                if pad {
                    gp.digital_mut().press(GamepadButton::DPadRight);
                } else {
                    mouse.press(MouseButton::Left);
                }
                let id = world.spawn(gp).id();
                let mut state = SystemState::<Query<&Gamepad>>::new(&mut world);
                for first in [true, false] {
                    let mut pending = PendingInput::default();
                    dispatch(
                        &rows,
                        ctx,
                        &default(),
                        &mouse,
                        &state.get(&world).unwrap(),
                        Vec2::ZERO,
                        0.,
                        &mut pending,
                        &mut default(),
                    );
                    assert_eq!(
                        (pending.rattle, pending.drop_line),
                        (first && ctx == OnFoot, first && ctx == Plane)
                    );
                    assert_eq!(pending.action, ctx == OnFoot);
                    world.get_mut::<Gamepad>(id).unwrap().digital_mut().clear();
                    mouse.clear();
                }
            }
        }
    }

    #[test]
    fn rebind_menu_stick_moves_navigation_and_preserves_latch() {
        let mut rows = BINDINGS;
        change(&mut rows, MenuUp).pad.buttons = &[PadButton::RightStick];
        for (axis, expected) in [
            (GamepadAxis::LeftStickY, vec![]),
            (GamepadAxis::RightStickY, vec![MenuInput::Up]),
        ] {
            let mut world = World::new();
            let mut gp = Gamepad::default();
            gp.analog_mut().set(axis, 0.9);
            world.spawn(gp);
            let mut state = SystemState::<Query<&Gamepad>>::new(&mut world);
            let pads = state.get(&world).unwrap();
            let mut latch = false;
            let mut nav =
                || gather_menu_inputs(&rows, &default(), &default(), &pads, false, &mut latch);
            assert_eq!(nav(), expected);
            assert!(nav().is_empty());
        }
    }

    fn sample_flight(
        rows: &[Row],
        ctx: GcrContext,
        keys: &[KeyCode],
        gp: Gamepad,
        delta: Vec2,
    ) -> FlightInput {
        let mut world = World::new();
        world.spawn(gp);
        let mut state = SystemState::<Query<&Gamepad>>::new(&mut world);
        let mut down = ButtonInput::default();
        for &k in keys {
            down.press(k);
        }
        let mut flight = FlightInput::default();
        let mut foot = PendingInput::default();
        dispatch(
            rows,
            ctx,
            &down,
            &default(),
            &state.get(&world).unwrap(),
            delta,
            0.,
            &mut foot,
            &mut flight,
        );
        assert!(!foot.jump && !foot.slide && !foot.sprint && !foot.action);
        assert_eq!((foot.forward, foot.strafe), (0., 0.));
        flight
    }

    #[test]
    fn ship_keys_match_pad_axes_and_prompts() {
        use GamepadButton::*;
        use KeyCode::*;
        let lines = legend_for(&BINDINGS, Ship, KeyboardMouse);
        for (key, button, glyph, label, lift, roll) in [
            (ShiftLeft, RightTrigger2, "Shift", "Thrust up", 1., 0.),
            (KeyC, LeftTrigger2, "C", "Thrust down", -1., 0.),
            (KeyQ, LeftTrigger, "Q", "Roll left", 0., 1.),
            (KeyE, RightTrigger, "E", "Roll right", 0., -1.),
        ] {
            let sample =
                |ctx, keys: &[KeyCode], gp| sample_flight(&BINDINGS, ctx, keys, gp, Vec2::ZERO);
            let keys = sample(Ship, &[key], default());
            let mut pad = Gamepad::default();
            pad.analog_mut().set(button, 1.);
            pad.digital_mut().press(button);
            let actual = flight_control(VehicleKind::Ship, &keys);
            assert_eq!(
                actual,
                flight_control(VehicleKind::Ship, &sample(Ship, &[], pad)),
                "{key:?}"
            );
            assert_eq!(
                actual,
                FlightControl::Ship(crate::render::driver::ShipControl {
                    thrust: Vec3::Y * lift,
                    roll,
                    ..default()
                })
            );
            assert_eq!(
                flight_control(VehicleKind::Plane, &sample(Plane, &[key], default())),
                FlightControl::Plane(default())
            );
            assert_eq!(
                lines.iter().find(|l| l.label == label).unwrap().glyphs,
                [Glyph::Label(glyph)]
            );
        }
    }

    #[test]
    fn rebind_flight_directions_independently_in_both_cockpits() {
        let mut rows = BINDINGS;
        change(&mut rows, PlaneThrottle).keyboard.keys = &[Key::V];
        change(&mut rows, PlaneRudderLeft).keyboard.keys = &[Key::Shift];
        change(&mut rows, ShipLower).keyboard.keys = &[Key::W];
        change(&mut rows, ShipForward).keyboard.keys = &[Key::C];
        change(&mut rows, ShipRight).keyboard.keys = &[Key::Enter];
        change(&mut rows, ShipLift).pad.buttons = &[PadButton::LeftTrigger];
        change(&mut rows, ShipLower).pad.buttons = &[PadButton::RightTrigger];
        change(&mut rows, ShipRollLeft).pad.buttons = &[PadButton::RightBumper];
        change(&mut rows, ShipRollRight).pad.buttons = &[PadButton::LeftBumper];
        change(&mut rows, PlaneAttitude).pad.buttons = &[PadButton::RightStick];
        change(&mut rows, PlaneAttitude).keyboard.mouse = &[];
        for (ctx, device, label, glyph) in [
            (Plane, KeyboardMouse, "Throttle", Glyph::Label("V")),
            (Plane, KeyboardMouse, "Rudder left", Glyph::Label("Shift")),
            (
                Plane,
                Pad,
                "Pitch / roll",
                Glyph::Icon("controls/xbox_stick_r.png"),
            ),
            (Ship, KeyboardMouse, "Thrust forward", Glyph::Label("C")),
            (Ship, KeyboardMouse, "Thrust right", Glyph::Label("Enter")),
            (Ship, Pad, "Thrust up", Glyph::Label("LT")),
            (Ship, Pad, "Roll left", Glyph::Label("RB")),
        ] {
            let lines = legend_for(&rows, ctx, device);
            assert_eq!(
                lines.iter().find(|l| l.label == label).unwrap().glyphs,
                [glyph]
            );
        }
        assert!(
            !legend_for(&rows, Plane, KeyboardMouse)
                .iter()
                .any(|l| l.label == "Pitch / roll")
        );
        let sample = |ctx, keys: &[KeyCode], gp, delta| sample_flight(&rows, ctx, keys, gp, delta);
        let mut pad = Gamepad::default();
        pad.analog_mut().set(GamepadButton::LeftTrigger2, 0.625);
        pad.digital_mut().press(GamepadButton::RightTrigger);
        let fi = sample(Ship, &[KeyCode::KeyC], pad, Vec2::ZERO);
        let FlightControl::Ship(ship) = flight_control(VehicleKind::Ship, &fi) else {
            unreachable!()
        };
        assert_eq!(ship.thrust, Vec3::new(0., 0.625, 1.));
        assert_eq!(ship.roll, 1.);
        let mut pad = Gamepad::default();
        pad.analog_mut().set(GamepadButton::RightTrigger2, 0.375);
        pad.digital_mut().press(GamepadButton::LeftTrigger);
        let fi = sample(Ship, &[KeyCode::NumpadEnter], pad, Vec2::ZERO);
        let FlightControl::Ship(ship) = flight_control(VehicleKind::Ship, &fi) else {
            unreachable!()
        };
        assert_eq!(ship.thrust, Vec3::new(-1., -0.375, 0.));
        assert_eq!(ship.roll, -1.);
        let mut pad = Gamepad::default();
        pad.analog_mut().set(GamepadAxis::RightStickY, 0.5);
        let fi = sample(Plane, &[KeyCode::KeyV, KeyCode::ShiftRight], pad, Vec2::ONE);
        let FlightControl::Plane(plane) = flight_control(VehicleKind::Plane, &fi) else {
            unreachable!()
        };
        assert_eq!(plane.throttle_trim, 1.);
        assert_eq!(plane.yaw, 1.);
        assert_eq!(plane.pitch, -0.25);
        assert_eq!(plane.roll, 0.);
        let fi = sample(
            Ship,
            &[KeyCode::KeyW, KeyCode::KeyD, KeyCode::KeyV],
            default(),
            Vec2::ONE,
        );
        assert_eq!(fi.wasd, Vec2::ZERO);
        assert_ne!(fi.mouse, Vec2::ZERO);
        let fi = sample(
            Plane,
            &[KeyCode::KeyW, KeyCode::KeyA, KeyCode::KeyC],
            default(),
            Vec2::ZERO,
        );
        assert_eq!(fi.rt, 0.);
        assert!(!fi.lb);
    }
}
