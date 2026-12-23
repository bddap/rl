use crab_world::chord::{ChordDir, ChordEntry, ChordRegistry};
use crab_world::controls::{Binding, ControlScheme, Glyph, KbBinding, PadBinding};

pub struct GcrControls;

/// GCR's chord table (rl#330) — the ONE list of code → command assignments, where
/// codes are tuned in play. These commands have no direct bindings — one trigger
/// route per action, enforced by `assert_scheme_well_formed`. A bare modifier tap
/// (the empty code) is deliberately unassigned: X is de-overloaded — vehicle
/// switching is a code per vehicle, not a tap verb (the ↑-family = the sky craft,
/// ↓↓ = back to the ground). Quit's code is ≥2 taps
/// longer than every other — one stray tap after any registered code can never end
/// the round (the chord replacement for the old timed hold-to-quit guard; a couch kid
/// mashing d-pad stays in the round).
pub const GCR_CHORDS: ChordRegistry<Action> = ChordRegistry::new(&[
    ChordEntry {
        code: &[ChordDir::Up, ChordDir::Left],
        action: Action::BoardPlane,
        label: "Enter plane",
    },
    ChordEntry {
        code: &[ChordDir::Up, ChordDir::Right],
        action: Action::BoardShip,
        label: "Enter ship",
    },
    ChordEntry {
        code: &[ChordDir::Down, ChordDir::Down],
        action: Action::ExitVehicle,
        label: "Exit to foot",
    },
    ChordEntry {
        code: &[ChordDir::Right],
        action: Action::Restart,
        label: "Restart round",
    },
    ChordEntry {
        code: &[ChordDir::Left, ChordDir::Right],
        action: Action::ToggleDebugOverlay,
        label: "Perf overlay",
    },
    ChordEntry {
        code: crab_world::chord::QUIT_CODE,
        action: Action::Quit,
        label: "Quit round",
    },
]);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GcrContext {
    #[default]
    OnFoot,
    Plane,
    Ship,
    /// The boot menu + lobby (`AppPhase::Menu`/`Connecting`) — nav is egui-drawn but the
    /// KEYS/BUTTONS come from this table, same as every in-round context (rl#117).
    Menu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Action {
    MoveForward,
    MoveBack,
    StrafeLeft,
    StrafeRight,
    Move,
    Look,
    Sprint,
    Jump,
    Slide,
    Extract,
    PlaneAttitude,
    PlaneThrottle,
    PlaneBrake,
    PlaneRudderLeft,
    PlaneRudderRight,
    ShipThrust,
    ShipForward,
    ShipLeft,
    ShipBack,
    ShipRight,
    ShipAim,
    ShipLift,
    ShipLower,
    ShipRollLeft,
    ShipRollRight,
    MatchVelocity,
    MenuUp,
    MenuDown,
    MenuConfirm,
    MenuBack,
    Command,
    Performance,
    RevealControls,
    BoardPlane,
    BoardShip,
    ExitVehicle,
    Restart,
    Quit,
    ToggleDebugOverlay,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Key {
    W,
    A,
    S,
    D,
    C,
    Q,
    E,
    V,
    Tab,
    Space,
    Shift,
    Escape,
    ArrowUp,
    ArrowDown,
    Enter,
    F3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MouseInput {
    Motion,
    Right,
    Middle,
    Left,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PadButton {
    South,
    East,
    North,
    RightTrigger,
    LeftTrigger,
    LeftBumper,
    RightBumper,
    Back,
    LeftStick,
    RightStick,
    LeftStickClick,
    West,
    DpadUp,
    DpadDown,
    DpadLeft,
    DpadRight,
}

impl ControlScheme for GcrControls {
    type Action = Action;
    type Key = Key;
    type Pad = PadButton;
    type Mouse = MouseInput;
    type Context = GcrContext;

    fn bindings() -> &'static [Binding<Self>] {
        &BINDINGS
    }

    fn chords() -> ChordRegistry<Action> {
        GCR_CHORDS
    }

    fn chord_modifier() -> Action {
        Action::Command
    }
    fn direction(dir: ChordDir) -> Action {
        match dir {
            ChordDir::Up => Action::MoveForward,
            ChordDir::Down => Action::MoveBack,
            ChordDir::Left => Action::StrafeLeft,
            ChordDir::Right => Action::StrafeRight,
        }
    }

    fn command_available(action: Action, ctx: GcrContext) -> bool {
        use GcrContext::*;
        match ctx {
            Menu => false,
            OnFoot => action != Action::ExitVehicle,
            Plane => action != Action::BoardPlane,
            Ship => action != Action::BoardShip,
        }
    }

    fn contexts() -> &'static [GcrContext] {
        &[
            GcrContext::OnFoot,
            GcrContext::Plane,
            GcrContext::Ship,
            GcrContext::Menu,
        ]
    }

    fn context_label(ctx: GcrContext) -> &'static str {
        match ctx {
            GcrContext::OnFoot => "On foot",
            GcrContext::Plane => "Piloting plane",
            GcrContext::Ship => "Piloting ship",
            GcrContext::Menu => "Menu",
        }
    }

    fn reveal_action() -> Action {
        Action::RevealControls
    }

    fn key_glyph(key: Key) -> Glyph {
        Glyph::Icon(match key {
            Key::W => "controls/keyboard_w.png",
            Key::A => "controls/keyboard_a.png",
            Key::S => "controls/keyboard_s.png",
            Key::D => "controls/keyboard_d.png",
            Key::C => return Glyph::Label("C"),
            Key::Q => return Glyph::Label("Q"),
            Key::E => return Glyph::Label("E"),
            Key::V => "controls/keyboard_v.png",
            Key::Tab => "controls/keyboard_tab.png",
            Key::Space => "controls/keyboard_space.png",
            Key::Shift => return Glyph::Label("Shift"),
            Key::Escape => "controls/keyboard_escape.png",
            // No key art for these — text chips, like the art-less triggers/bumpers.
            Key::ArrowUp => return Glyph::Label("Up"),
            Key::ArrowDown => return Glyph::Label("Down"),
            Key::F3 => return Glyph::Label("F3"),
            Key::Enter => return Glyph::Label("Enter"),
        })
    }

    fn pad_glyph(pad: PadButton) -> Glyph {
        match pad {
            PadButton::South => Glyph::Icon("controls/xbox_button_a.png"),
            PadButton::East => Glyph::Icon("controls/xbox_button_b.png"),
            PadButton::North => Glyph::Icon("controls/xbox_button_y.png"),
            PadButton::RightTrigger => Glyph::Icon("controls/xbox_rt.png"),
            PadButton::LeftTrigger => Glyph::Label("LT"),
            PadButton::LeftBumper => Glyph::Label("LB"),
            PadButton::RightBumper => Glyph::Label("RB"),
            PadButton::Back => Glyph::Icon("controls/xbox_button_view.png"),
            PadButton::LeftStickClick => Glyph::Label("L3"),
            PadButton::LeftStick => Glyph::Icon("controls/xbox_stick_l.png"),
            PadButton::RightStick => Glyph::Icon("controls/xbox_stick_r.png"),
            PadButton::DpadUp => Glyph::Label("D-up"),
            PadButton::DpadDown => Glyph::Label("D-down"),
            PadButton::DpadLeft => Glyph::Label("D-left"),
            PadButton::DpadRight => Glyph::Label("D-right"),
            PadButton::West => Glyph::Label("X"),
        }
    }

    fn mouse_glyph(mouse: MouseInput) -> Glyph {
        Glyph::Icon(match mouse {
            MouseInput::Right => return Glyph::Label("RMB"),
            MouseInput::Middle => return Glyph::Label("MMB"),
            MouseInput::Motion => "controls/mouse_move.png",
            MouseInput::Left => "controls/mouse_left.png",
        })
    }
}

#[cfg(feature = "render")]
pub(crate) fn context_binding(
    rows: &[Binding<GcrControls>],
    ctx: GcrContext,
    action: Action,
) -> &Binding<GcrControls> {
    rows.iter()
        .find(|b| b.action == action && b.contexts.contains(&ctx))
        .unwrap_or_else(|| panic!("missing {action:?} in {ctx:?}"))
}

pub const BINDINGS: [Binding<GcrControls>; 33] = [
    Binding {
        contexts: &[GcrContext::OnFoot],
        action: Action::MoveForward,
        label: "Forward",
        keyboard: KbBinding::new(&[Key::W], &[]),
        pad: PadBinding::new(&[PadButton::DpadUp]),
    },
    Binding {
        contexts: &[GcrContext::OnFoot],
        action: Action::MoveBack,
        label: "Back",
        keyboard: KbBinding::new(&[Key::S], &[]),
        pad: PadBinding::new(&[PadButton::DpadDown]),
    },
    Binding {
        contexts: &[GcrContext::OnFoot],
        action: Action::StrafeLeft,
        label: "Strafe left",
        keyboard: KbBinding::new(&[Key::A], &[]),
        pad: PadBinding::new(&[PadButton::DpadLeft]),
    },
    Binding {
        contexts: &[GcrContext::OnFoot],
        action: Action::StrafeRight,
        label: "Strafe right",
        keyboard: KbBinding::new(&[Key::D], &[]),
        pad: PadBinding::new(&[PadButton::DpadRight]),
    },
    Binding {
        contexts: &[GcrContext::OnFoot],
        action: Action::Move,
        label: "Move",
        keyboard: KbBinding::new(&[], &[]),
        pad: PadBinding::new(&[PadButton::LeftStick]),
    },
    Binding {
        contexts: &[GcrContext::OnFoot],
        action: Action::Look,
        label: "Look",
        keyboard: KbBinding::new(&[], &[MouseInput::Motion]),
        pad: PadBinding::new(&[PadButton::RightStick]),
    },
    Binding {
        contexts: &[GcrContext::OnFoot],
        action: Action::Sprint,
        label: "Sprint",
        keyboard: KbBinding::hold(&[Key::Shift], &[]),
        pad: PadBinding::hold(&[PadButton::LeftStickClick]),
    },
    Binding {
        contexts: &[GcrContext::OnFoot],
        action: Action::Jump,
        label: "Jump",
        keyboard: KbBinding::new(&[Key::Space], &[]),
        pad: PadBinding::new(&[PadButton::South]),
    },
    Binding {
        contexts: &[GcrContext::OnFoot],
        action: Action::Slide,
        label: "Slide while sprinting",
        keyboard: KbBinding::hold(&[Key::C], &[]),
        pad: PadBinding::hold(&[PadButton::East]),
    },
    Binding {
        contexts: &[GcrContext::OnFoot],
        action: Action::Extract,
        label: "Extract",
        keyboard: KbBinding::new(&[], &[MouseInput::Left]),
        pad: PadBinding::new(&[PadButton::RightTrigger]),
    },
    Binding {
        contexts: &[GcrContext::Plane],
        action: Action::PlaneAttitude,
        label: "Pitch / roll",
        keyboard: KbBinding::new(&[], &[MouseInput::Motion]),
        pad: PadBinding::new(&[PadButton::LeftStick]),
    },
    Binding {
        contexts: &[GcrContext::Plane],
        action: Action::PlaneThrottle,
        label: "Throttle",
        keyboard: KbBinding::new(&[Key::W], &[]),
        pad: PadBinding::new(&[PadButton::RightTrigger]),
    },
    Binding {
        contexts: &[GcrContext::Plane],
        action: Action::PlaneBrake,
        label: "Brake",
        keyboard: KbBinding::new(&[Key::S], &[]),
        pad: PadBinding::new(&[PadButton::LeftTrigger]),
    },
    Binding {
        contexts: &[GcrContext::Plane],
        action: Action::PlaneRudderLeft,
        label: "Rudder left",
        keyboard: KbBinding::new(&[Key::A], &[]),
        pad: PadBinding::new(&[PadButton::LeftBumper]),
    },
    Binding {
        contexts: &[GcrContext::Plane],
        action: Action::PlaneRudderRight,
        label: "Rudder right",
        keyboard: KbBinding::new(&[Key::D], &[]),
        pad: PadBinding::new(&[PadButton::RightBumper]),
    },
    Binding {
        contexts: &[GcrContext::Ship],
        action: Action::ShipThrust,
        label: "Thrust / strafe",
        keyboard: KbBinding::new(&[], &[]),
        pad: PadBinding::new(&[PadButton::LeftStick]),
    },
    Binding {
        contexts: &[GcrContext::Ship],
        action: Action::ShipForward,
        label: "Thrust forward",
        keyboard: KbBinding::new(&[Key::W], &[]),
        pad: PadBinding::new(&[]),
    },
    Binding {
        contexts: &[GcrContext::Ship],
        action: Action::ShipLeft,
        label: "Thrust left",
        keyboard: KbBinding::new(&[Key::A], &[]),
        pad: PadBinding::new(&[]),
    },
    Binding {
        contexts: &[GcrContext::Ship],
        action: Action::ShipBack,
        label: "Thrust back",
        keyboard: KbBinding::new(&[Key::S], &[]),
        pad: PadBinding::new(&[]),
    },
    Binding {
        contexts: &[GcrContext::Ship],
        action: Action::ShipRight,
        label: "Thrust right",
        keyboard: KbBinding::new(&[Key::D], &[]),
        pad: PadBinding::new(&[]),
    },
    Binding {
        contexts: &[GcrContext::Ship],
        action: Action::ShipAim,
        label: "Aim: pitch / yaw",
        keyboard: KbBinding::new(&[], &[MouseInput::Motion]),
        pad: PadBinding::new(&[PadButton::RightStick]),
    },
    Binding {
        contexts: &[GcrContext::Ship],
        action: Action::ShipLift,
        label: "Thrust up",
        keyboard: KbBinding::new(&[Key::Shift], &[]),
        pad: PadBinding::new(&[PadButton::RightTrigger]),
    },
    Binding {
        contexts: &[GcrContext::Ship],
        action: Action::ShipLower,
        label: "Thrust down",
        keyboard: KbBinding::new(&[Key::C], &[]),
        pad: PadBinding::new(&[PadButton::LeftTrigger]),
    },
    Binding {
        contexts: &[GcrContext::Ship],
        action: Action::ShipRollLeft,
        label: "Roll left",
        keyboard: KbBinding::new(&[Key::Q], &[]),
        pad: PadBinding::new(&[PadButton::LeftBumper]),
    },
    Binding {
        contexts: &[GcrContext::Ship],
        action: Action::ShipRollRight,
        label: "Roll right",
        keyboard: KbBinding::new(&[Key::E], &[]),
        pad: PadBinding::new(&[PadButton::RightBumper]),
    },
    Binding {
        contexts: &[GcrContext::Ship],
        action: Action::MatchVelocity,
        label: "Match velocity",
        keyboard: KbBinding::new(&[Key::Space], &[]),
        pad: PadBinding::new(&[PadButton::South]),
    },
    Binding {
        contexts: &[GcrContext::Menu],
        action: Action::MenuUp,
        label: "Up",
        keyboard: KbBinding::new(&[Key::ArrowUp, Key::W], &[]),
        pad: PadBinding::new(&[PadButton::DpadUp, PadButton::LeftStick]),
    },
    Binding {
        contexts: &[GcrContext::Menu],
        action: Action::MenuDown,
        label: "Down",
        keyboard: KbBinding::new(&[Key::ArrowDown, Key::S], &[]),
        pad: PadBinding::new(&[PadButton::DpadDown, PadButton::LeftStick]),
    },
    Binding {
        contexts: &[GcrContext::Menu],
        action: Action::MenuConfirm,
        label: "Select",
        keyboard: KbBinding::new(&[Key::Enter, Key::Space], &[]),
        pad: PadBinding::new(&[PadButton::South]),
    },
    Binding {
        contexts: &[GcrContext::Menu],
        action: Action::MenuBack,
        label: "Back",
        keyboard: KbBinding::new(&[Key::Escape], &[]),
        pad: PadBinding::new(&[PadButton::East]),
    },
    Binding {
        contexts: &[GcrContext::OnFoot, GcrContext::Plane, GcrContext::Ship],
        action: Action::Command,
        label: "and tap in order, then release",
        keyboard: KbBinding::hold(&[], &[MouseInput::Right]),
        pad: PadBinding::hold(&[PadButton::West]),
    },
    Binding {
        contexts: &[
            GcrContext::Menu,
            GcrContext::OnFoot,
            GcrContext::Plane,
            GcrContext::Ship,
        ],
        action: Action::Performance,
        label: "Performance",
        keyboard: KbBinding::new(&[Key::F3], &[]),
        pad: PadBinding::new(&[]),
    },
    Binding {
        contexts: &[
            GcrContext::Menu,
            GcrContext::OnFoot,
            GcrContext::Plane,
            GcrContext::Ship,
        ],
        action: Action::RevealControls,
        label: "Controls",
        keyboard: KbBinding::hold(&[Key::Tab], &[]),
        pad: PadBinding::hold(&[PadButton::Back]),
    },
];

#[cfg(feature = "render")]
mod bevy_glue {
    use super::*;
    use bevy::prelude::{GamepadButton, KeyCode, MouseButton};
    use crab_world::controls::ControlInput;

    impl Key {
        fn key_codes(self) -> &'static [KeyCode] {
            match self {
                Key::W => &[KeyCode::KeyW],
                Key::A => &[KeyCode::KeyA],
                Key::S => &[KeyCode::KeyS],
                Key::D => &[KeyCode::KeyD],
                Key::C => &[KeyCode::KeyC],
                Key::Q => &[KeyCode::KeyQ],
                Key::E => &[KeyCode::KeyE],
                Key::V => &[KeyCode::KeyV],
                Key::Tab => &[KeyCode::Tab],
                // One control to the player, either physical shift.
                Key::Shift => &[KeyCode::ShiftLeft, KeyCode::ShiftRight],
                Key::Space => &[KeyCode::Space],
                Key::Escape => &[KeyCode::Escape],
                Key::ArrowUp => &[KeyCode::ArrowUp],
                Key::ArrowDown => &[KeyCode::ArrowDown],
                // One control to the player, two physical keys — full-size keyboards
                // confirm with either.
                Key::F3 => &[KeyCode::F3],
                Key::Enter => &[KeyCode::Enter, KeyCode::NumpadEnter],
            }
        }
    }

    impl MouseInput {
        pub fn mouse_button(self) -> Option<MouseButton> {
            match self {
                MouseInput::Right => Some(MouseButton::Right),
                MouseInput::Middle => Some(MouseButton::Middle),
                MouseInput::Left => Some(MouseButton::Left),
                MouseInput::Motion => None,
            }
        }
    }

    impl PadButton {
        fn gamepad_button(self) -> Option<GamepadButton> {
            match self {
                PadButton::South => Some(GamepadButton::South),
                PadButton::East => Some(GamepadButton::East),
                PadButton::North => Some(GamepadButton::North),
                PadButton::RightTrigger => Some(GamepadButton::RightTrigger2),
                PadButton::LeftTrigger => Some(GamepadButton::LeftTrigger2),
                PadButton::LeftBumper => Some(GamepadButton::LeftTrigger),
                PadButton::RightBumper => Some(GamepadButton::RightTrigger),
                PadButton::Back => Some(GamepadButton::Select),
                PadButton::LeftStickClick => Some(GamepadButton::LeftThumb),
                PadButton::DpadUp => Some(GamepadButton::DPadUp),
                PadButton::DpadDown => Some(GamepadButton::DPadDown),
                PadButton::DpadLeft => Some(GamepadButton::DPadLeft),
                PadButton::DpadRight => Some(GamepadButton::DPadRight),
                PadButton::West => Some(GamepadButton::West),
                PadButton::LeftStick | PadButton::RightStick => None,
            }
        }
    }

    impl ControlInput for GcrControls {
        fn stick(button: PadButton, pad: &bevy::prelude::Gamepad) -> Option<bevy::prelude::Vec2> {
            match button {
                PadButton::LeftStick => Some(pad.left_stick()),
                PadButton::RightStick => Some(pad.right_stick()),
                _ => None,
            }
        }
        fn mouse_button(mouse: MouseInput) -> Option<MouseButton> {
            mouse.mouse_button()
        }
        fn key_codes(key: Key) -> &'static [KeyCode] {
            key.key_codes()
        }
        fn gamepad_button(pad: PadButton) -> Option<GamepadButton> {
            pad.gamepad_button()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crab_world::controls::{
        Device, Glyph, assert_scheme_well_formed, binding, legend, reveal_glyph,
    };

    const ALL_ACTIONS: [Action; 39] = [
        Action::MoveForward,
        Action::MoveBack,
        Action::StrafeLeft,
        Action::StrafeRight,
        Action::Move,
        Action::Look,
        Action::Sprint,
        Action::Jump,
        Action::Slide,
        Action::Extract,
        Action::PlaneAttitude,
        Action::PlaneThrottle,
        Action::PlaneBrake,
        Action::PlaneRudderLeft,
        Action::PlaneRudderRight,
        Action::ShipThrust,
        Action::ShipForward,
        Action::ShipLeft,
        Action::ShipBack,
        Action::ShipRight,
        Action::ShipAim,
        Action::ShipLift,
        Action::ShipLower,
        Action::ShipRollLeft,
        Action::ShipRollRight,
        Action::MatchVelocity,
        Action::MenuUp,
        Action::MenuDown,
        Action::MenuConfirm,
        Action::MenuBack,
        Action::Command,
        Action::Performance,
        Action::RevealControls,
        Action::BoardPlane,
        Action::BoardShip,
        Action::ExitVehicle,
        Action::Restart,
        Action::Quit,
        Action::ToggleDebugOverlay,
    ];
    const ALL_CONTEXTS: [GcrContext; 4] = [
        GcrContext::OnFoot,
        GcrContext::Plane,
        GcrContext::Ship,
        GcrContext::Menu,
    ];

    #[test]
    fn chord_table_carries_every_migrated_command() {
        GCR_CHORDS.assert_well_formed();
        // The bare tap is unassigned (X de-overloaded): vehicles are codes, one each.
        assert_eq!(GCR_CHORDS.lookup(&[]), None);
        assert_eq!(
            GCR_CHORDS.lookup(&[ChordDir::Up, ChordDir::Left]),
            Some(Action::BoardPlane)
        );
        assert_eq!(
            GCR_CHORDS.lookup(&[ChordDir::Up, ChordDir::Right]),
            Some(Action::BoardShip)
        );
        assert_eq!(
            GCR_CHORDS.lookup(&[ChordDir::Down, ChordDir::Down]),
            Some(Action::ExitVehicle)
        );
        // The 1-tap ^ and v are deliberately unassigned (family roots, not verbs).
        assert_eq!(GCR_CHORDS.lookup(&[ChordDir::Up]), None);
        assert_eq!(GCR_CHORDS.lookup(&[ChordDir::Down]), None);
        assert_eq!(GCR_CHORDS.lookup(&[ChordDir::Left]), None);
        assert_eq!(GCR_CHORDS.lookup(&[ChordDir::Right]), Some(Action::Restart));
        assert_eq!(
            GCR_CHORDS.lookup(&[ChordDir::Left, ChordDir::Right]),
            Some(Action::ToggleDebugOverlay)
        );
        assert_eq!(
            GCR_CHORDS.lookup(&[
                ChordDir::Up,
                ChordDir::Up,
                ChordDir::Down,
                ChordDir::Down,
                ChordDir::Left,
                ChordDir::Right
            ]),
            Some(Action::Quit)
        );
    }

    /// Quit replaced the timed hold-to-quit guard, so it must stay the hardest command
    /// to fat-finger: a stray extra tap after ANY registered code must never quit —
    /// i.e. Quit's code is at least two taps longer than every other code. (Length,
    /// not just prefix-freedom: one accidental repeat is the realistic slip.)
    #[test]
    fn quit_code_survives_a_stray_tap_after_any_other_code() {
        let quit_len = GCR_CHORDS
            .entries()
            .iter()
            .find(|e| e.action == Action::Quit)
            .unwrap()
            .code
            .len();
        assert!(
            GCR_CHORDS
                .entries()
                .iter()
                .all(|e| e.action == Action::Quit || e.code.len() + 2 <= quit_len),
            "Quit's code must be ≥2 taps longer than every other code"
        );
    }

    #[test]
    fn scheme_is_well_formed() {
        fn action_classified(a: Action) -> bool {
            match a {
                Action::MoveForward
                | Action::MoveBack
                | Action::StrafeLeft
                | Action::StrafeRight
                | Action::Move
                | Action::Look
                | Action::Sprint
                | Action::Jump
                | Action::Slide
                | Action::Extract
                | Action::PlaneAttitude
                | Action::PlaneThrottle
                | Action::PlaneBrake
                | Action::PlaneRudderLeft
                | Action::PlaneRudderRight
                | Action::ShipThrust
                | Action::ShipForward
                | Action::ShipLeft
                | Action::ShipBack
                | Action::ShipRight
                | Action::ShipAim
                | Action::ShipLift
                | Action::ShipLower
                | Action::ShipRollLeft
                | Action::ShipRollRight
                | Action::MatchVelocity
                | Action::MenuUp
                | Action::MenuDown
                | Action::MenuConfirm
                | Action::MenuBack
                | Action::Command
                | Action::Performance
                | Action::RevealControls
                | Action::BoardPlane
                | Action::BoardShip
                | Action::ExitVehicle
                | Action::Restart
                | Action::Quit
                | Action::ToggleDebugOverlay => true,
            }
        }
        fn ctx_classified(c: GcrContext) -> bool {
            match c {
                GcrContext::OnFoot | GcrContext::Plane | GcrContext::Ship | GcrContext::Menu => {
                    true
                }
            }
        }
        assert!(ALL_ACTIONS.iter().copied().all(action_classified));
        assert!(ALL_CONTEXTS.iter().copied().all(ctx_classified));
        assert_eq!(GcrControls::contexts(), &ALL_CONTEXTS);
        assert_scheme_well_formed::<GcrControls>(&ALL_ACTIONS, &ALL_CONTEXTS);
    }

    #[test]
    fn legend_lists_each_available_binding_and_command_in_order() {
        use GcrContext::*;
        for ctx in ALL_CONTEXTS {
            for device in [Device::KeyboardMouse, Device::Gamepad] {
                let lines = legend::<GcrControls>(ctx, device);
                let mut lines = lines.iter();
                for row in BINDINGS.iter().filter(|row| row.action != Action::Command) {
                    let glyphs = row.glyphs(device);
                    if row.contexts.contains(&ctx) && !glyphs.is_empty() {
                        let line = lines.next().unwrap();
                        assert_eq!(line.label, row.label);
                        assert_eq!(line.hold, row.is_hold(device));
                        assert!(!line.command);
                        assert_eq!(line.glyphs, glyphs);
                    }
                }
                if ctx != Menu {
                    let header = lines.next().unwrap();
                    assert!(header.command && header.hold);
                    assert_eq!(
                        header.glyphs,
                        binding::<GcrControls>(Action::Command)
                            .unwrap()
                            .glyphs(device)
                    );
                    assert!(!header.glyphs.is_empty());
                }
                for entry in GCR_CHORDS.entries() {
                    let available = match entry.action {
                        Action::BoardPlane => matches!(ctx, OnFoot | Ship),
                        Action::BoardShip => matches!(ctx, OnFoot | Plane),
                        Action::ExitVehicle => matches!(ctx, Plane | Ship),
                        _ => ctx != Menu,
                    };
                    if available {
                        let line = lines.next().unwrap();
                        assert_eq!(line.label, entry.label);
                        assert!(line.command && !line.hold);
                        let expected: Vec<_> = entry
                            .code
                            .iter()
                            .map(|&dir| {
                                binding::<GcrControls>(GcrControls::direction(dir))
                                    .unwrap()
                                    .glyphs(device)[0]
                            })
                            .collect();
                        assert_eq!(line.glyphs, expected);
                    }
                }
                assert_eq!(lines.next(), None);
            }
        }
    }

    #[test]
    fn plane_context_relabels_and_differs_from_foot() {
        let foot = legend::<GcrControls>(GcrContext::OnFoot, Device::Gamepad);
        let plane = legend::<GcrControls>(GcrContext::Plane, Device::Gamepad);
        let labels = |ls: &[crab_world::controls::LegendLine]| {
            ls.iter().map(|l| l.label).collect::<Vec<_>>()
        };
        assert_ne!(
            labels(&foot),
            labels(&plane),
            "the legend must change per context"
        );
        assert!(plane.iter().any(|l| l.label == "Throttle"));
        assert!(plane.iter().any(|l| l.label == "Pitch / roll"));
        assert!(plane.iter().any(|l| l.label == "Rudder left"));
        assert!(!plane.iter().any(|l| l.label == "Strafe left"));
        assert!(
            !plane.iter().any(|l| l.label == "Extract"),
            "no Extract while piloting"
        );
        assert_eq!(
            GcrControls::context_label(GcrContext::Plane),
            "Piloting plane"
        );
    }

    #[test]
    fn ship_context_relabels_and_differs_from_foot_and_plane() {
        let foot = legend::<GcrControls>(GcrContext::OnFoot, Device::Gamepad);
        let plane = legend::<GcrControls>(GcrContext::Plane, Device::Gamepad);
        let ship = legend::<GcrControls>(GcrContext::Ship, Device::Gamepad);
        let labels = |ls: &[crab_world::controls::LegendLine]| {
            ls.iter().map(|l| l.label).collect::<Vec<_>>()
        };
        assert_ne!(
            labels(&ship),
            labels(&foot),
            "ship legend differs from foot"
        );
        assert_ne!(
            labels(&ship),
            labels(&plane),
            "ship legend differs from plane"
        );
        assert!(ship.iter().any(|l| l.label == "Thrust / strafe"));
        assert!(ship.iter().any(|l| l.label == "Aim: pitch / yaw"));
        assert!(ship.iter().any(|l| l.label == "Roll left"));
        assert!(ship.iter().any(|l| l.label == "Match velocity"));
        assert!(!ship.iter().any(|l| l.label == "Throttle"));
        assert!(
            !ship.iter().any(|l| l.label == "Extract"),
            "no Extract while piloting"
        );
        assert_eq!(
            GcrControls::context_label(GcrContext::Ship),
            "Piloting ship"
        );
    }

    /// The menu polls and the menu legend both come from the one table (rl#117): the
    /// bindings here are the ones `gather_menu_inputs` resolves at runtime.
    #[test]
    fn menu_context_rides_the_one_binding_table() {
        let keys = |a| binding::<GcrControls>(a).unwrap().keyboard.keys;
        let pad = |a| binding::<GcrControls>(a).unwrap().pad.buttons;
        assert_eq!(keys(Action::MenuUp), &[Key::ArrowUp, Key::W]);
        assert_eq!(keys(Action::MenuDown), &[Key::ArrowDown, Key::S]);
        assert_eq!(keys(Action::MenuConfirm), &[Key::Enter, Key::Space]);
        assert_eq!(keys(Action::MenuBack), &[Key::Escape]);
        assert_eq!(pad(Action::MenuConfirm), &[PadButton::South]);
        assert_eq!(pad(Action::MenuBack), &[PadButton::East]);
        assert!(pad(Action::MenuUp).contains(&PadButton::DpadUp));
        assert!(pad(Action::MenuDown).contains(&PadButton::DpadDown));

        let menu = legend::<GcrControls>(GcrContext::Menu, Device::Gamepad);
        for label in ["Up", "Down", "Select", "Back", "Controls"] {
            assert!(menu.iter().any(|l| l.label == label), "menu misses {label}");
        }
        assert!(
            !menu.iter().any(|l| l.label == "Extract"),
            "no round verbs in the menu"
        );
        assert_eq!(GcrControls::context_label(GcrContext::Menu), "Menu");
    }

    /// One legend token, several physical keys: the numpad's Enter confirms too, and it
    /// does so without printing a second chip in the legend (rl#117).
    #[cfg(feature = "render")]
    #[test]
    fn confirm_accepts_both_enter_keys_but_shows_one_chip() {
        use bevy::prelude::KeyCode;
        let codes: Vec<KeyCode> = binding::<GcrControls>(Action::MenuConfirm)
            .unwrap()
            .keys()
            .collect();
        assert!(codes.contains(&KeyCode::Enter));
        assert!(codes.contains(&KeyCode::NumpadEnter));
        assert!(codes.contains(&KeyCode::Space));
        assert_eq!(
            binding::<GcrControls>(Action::MenuConfirm)
                .unwrap()
                .glyphs(Device::KeyboardMouse),
            vec![
                Glyph::Label("Enter"),
                Glyph::Icon("controls/keyboard_space.png")
            ]
        );
    }

    #[test]
    fn glyphs_are_controls_icons_or_trigger_chips() {
        for device in [Device::KeyboardMouse, Device::Gamepad] {
            for b in &BINDINGS {
                for glyph in b.glyphs(device) {
                    match glyph {
                        Glyph::Icon(path) => assert!(
                            path.starts_with("controls/") && path.ends_with(".png"),
                            "glyph path {path:?} for {:?}/{device:?} is malformed",
                            b.action
                        ),
                        Glyph::Label(l) => assert!(!l.is_empty()),
                    }
                }
            }
        }
    }

    #[test]
    fn reveal_glyph_follows_the_bindings() {
        assert_eq!(
            reveal_glyph::<GcrControls>(Device::KeyboardMouse),
            Some(Glyph::Icon("controls/keyboard_tab.png"))
        );
        assert_eq!(
            reveal_glyph::<GcrControls>(Device::Gamepad),
            Some(Glyph::Icon("controls/xbox_button_view.png"))
        );
        for ctx in ALL_CONTEXTS {
            for device in [Device::KeyboardMouse, Device::Gamepad] {
                let reveal = legend::<GcrControls>(ctx, device)
                    .into_iter()
                    .find(|l| l.label == "Controls")
                    .unwrap();
                assert!(
                    reveal.hold,
                    "RevealControls must read as a hold in {ctx:?}/{device:?}"
                );
            }
        }
    }

    /// rl#355: Jump owns Space/South; Extract keeps its click/trigger alternates so a
    /// jump over the extraction disc can't scoop the win.
    #[test]
    fn jump_owns_space_south_and_extract_keeps_its_alternates() {
        assert_eq!(
            binding::<GcrControls>(Action::Jump)
                .unwrap()
                .glyphs(Device::KeyboardMouse),
            vec![Glyph::Icon("controls/keyboard_space.png")]
        );
        assert_eq!(
            binding::<GcrControls>(Action::Jump)
                .unwrap()
                .glyphs(Device::Gamepad),
            vec![Glyph::Icon("controls/xbox_button_a.png")]
        );
        assert_eq!(
            binding::<GcrControls>(Action::Extract)
                .unwrap()
                .glyphs(Device::KeyboardMouse),
            vec![Glyph::Icon("controls/mouse_left.png")]
        );
        assert_eq!(
            binding::<GcrControls>(Action::Extract)
                .unwrap()
                .glyphs(Device::Gamepad),
            vec![Glyph::Icon("controls/xbox_rt.png")]
        );
    }
}
