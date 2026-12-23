use std::fmt::Debug;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Device {
    #[default]
    KeyboardMouse,
    Gamepad,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Glyph {
    Icon(&'static str),
    Label(&'static str),
}

pub trait ControlScheme: 'static + Send + Sync {
    type Action: Copy + PartialEq + Debug + Send + Sync + 'static;
    type Key: Copy + PartialEq;
    type Pad: Copy + PartialEq;
    type Mouse: Copy + PartialEq;
    type Context: Copy + PartialEq + Eq + Debug + Default + Send + Sync + 'static;

    fn bindings() -> &'static [Binding<Self>];

    /// The surface's chord-code registry (rl#330) — the one table of code → command
    /// assignments, owned by the scheme so every install site and the well-formedness
    /// checks read the same data. A chorded action must NOT also appear in
    /// [`bindings`](ControlScheme::bindings): two live triggers for one command drift
    /// (enforced by [`assert_scheme_well_formed`]). A surface without chords declares
    /// an empty registry — explicitly, so the absence is a decision, not a default.
    fn chords() -> crate::chord::ChordRegistry<Self::Action>;

    fn chord_modifier() -> Self::Action;
    fn direction(dir: crate::chord::ChordDir) -> Self::Action;
    fn command_available(action: Self::Action, ctx: Self::Context) -> bool;

    fn contexts() -> &'static [Self::Context];

    fn context_label(ctx: Self::Context) -> &'static str;

    fn reveal_action() -> Self::Action;

    fn key_glyph(key: Self::Key) -> Glyph;
    fn pad_glyph(pad: Self::Pad) -> Glyph;
    fn mouse_glyph(mouse: Self::Mouse) -> Glyph;
}

pub struct KbBinding<S: ControlScheme + ?Sized> {
    pub keys: &'static [S::Key],
    pub mouse: &'static [S::Mouse],
    pub hold: bool,
}

pub struct PadBinding<S: ControlScheme + ?Sized> {
    pub buttons: &'static [S::Pad],
    pub hold: bool,
}

impl<S: ControlScheme + ?Sized> KbBinding<S> {
    pub const fn new(keys: &'static [S::Key], mouse: &'static [S::Mouse]) -> Self {
        Self {
            keys,
            mouse,
            hold: false,
        }
    }
    pub const fn hold(keys: &'static [S::Key], mouse: &'static [S::Mouse]) -> Self {
        Self {
            keys,
            mouse,
            hold: true,
        }
    }
}

impl<S: ControlScheme + ?Sized> PadBinding<S> {
    pub const fn new(buttons: &'static [S::Pad]) -> Self {
        Self {
            buttons,
            hold: false,
        }
    }
    pub const fn hold(buttons: &'static [S::Pad]) -> Self {
        Self {
            buttons,
            hold: true,
        }
    }
}

pub struct Binding<S: ControlScheme + ?Sized> {
    pub contexts: &'static [S::Context],
    pub label: &'static str,
    pub action: S::Action,
    pub keyboard: KbBinding<S>,
    pub pad: PadBinding<S>,
}

impl<S: ControlScheme + ?Sized> Binding<S> {
    pub fn is_hold(&self, device: Device) -> bool {
        match device {
            Device::KeyboardMouse => self.keyboard.hold,
            Device::Gamepad => self.pad.hold,
        }
    }

    pub fn glyphs(&self, device: Device) -> Vec<Glyph> {
        match device {
            Device::KeyboardMouse => self
                .keyboard
                .keys
                .iter()
                .map(|&k| S::key_glyph(k))
                .chain(self.keyboard.mouse.iter().map(|&m| S::mouse_glyph(m)))
                .collect(),
            Device::Gamepad => self.pad.buttons.iter().map(|&p| S::pad_glyph(p)).collect(),
        }
    }
}

pub fn binding<S: ControlScheme + ?Sized>(action: S::Action) -> Option<&'static Binding<S>> {
    S::bindings().iter().find(|b| b.action == action)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LegendLine {
    pub label: &'static str,
    pub hold: bool,
    pub glyphs: Vec<Glyph>,
    pub command: bool,
}

pub fn legend<S: ControlScheme + ?Sized>(ctx: S::Context, device: Device) -> Vec<LegendLine> {
    legend_for(S::bindings(), ctx, device)
}

pub fn legend_for<S: ControlScheme + ?Sized>(
    bindings: &[Binding<S>],
    ctx: S::Context,
    device: Device,
) -> Vec<LegendLine> {
    let mut lines: Vec<_> = bindings
        .iter()
        .filter(|b| b.contexts.contains(&ctx))
        .filter_map(|b| {
            let glyphs = b.glyphs(device);
            if glyphs.is_empty() {
                return None;
            }
            Some(LegendLine {
                label: b.label,
                hold: b.is_hold(device),
                command: b.action == S::chord_modifier(),
                glyphs,
            })
        })
        .collect();
    let Some(modifier) = lines.iter().position(|line| line.command) else {
        return lines;
    };
    let header = lines.remove(modifier);
    lines.push(header);
    for entry in S::chords().entries() {
        if !S::command_available(entry.action, ctx) {
            continue;
        }
        let glyphs = entry
            .code
            .iter()
            .flat_map(|&dir| {
                let action = S::direction(dir);
                bindings
                    .iter()
                    .find(|b| b.action == action)
                    .unwrap()
                    .glyphs(device)
            })
            .collect();
        lines.push(LegendLine {
            label: entry.label,
            command: true,
            hold: false,
            glyphs,
        });
    }
    lines
}

pub fn reveal_glyph<S: ControlScheme + ?Sized>(device: Device) -> Option<Glyph> {
    binding::<S>(S::reveal_action()).and_then(|b| b.glyphs(device).first().copied())
}

pub fn assert_scheme_well_formed<S: ControlScheme + ?Sized>(
    all_actions: &[S::Action],
    all_contexts: &[S::Context],
) {
    S::chords().assert_well_formed();
    for &a in all_actions {
        let n_bind = S::bindings().iter().filter(|b| b.action == a).count();
        let n_chord = S::chords()
            .entries()
            .iter()
            .filter(|e| e.action == a)
            .count();
        // Exactly ONE trigger route per action (rl#330): a direct binding OR a chord
        // code, never both and never two of either — a second live trigger for the
        // same command is the drift the migration deletes.
        assert_eq!(
            n_bind + n_chord,
            1,
            "{a:?} has {n_bind} bindings and {n_chord} chord codes; want exactly one \
             trigger route total"
        );
        if n_bind == 1 {
            let b = binding::<S>(a).unwrap();
            assert!(
                !b.contexts.is_empty() && b.contexts.iter().all(|ctx| all_contexts.contains(ctx)),
                "{a:?} needs valid contexts"
            );
            assert!(
                !b.glyphs(Device::KeyboardMouse).is_empty()
                    || !b.glyphs(Device::Gamepad).is_empty(),
                "{a:?} is bound on no device (would be invisible/unusable)"
            );
        }
    }
    assert_eq!(
        S::bindings().len() + S::chords().entries().len(),
        all_actions.len(),
        "the binding table or chord registry has rows for actions not in the exhaustive \
         list (a stale/dup row)"
    );
    assert!(
        !all_contexts.is_empty(),
        "a scheme needs at least one context"
    );
    assert!(
        all_contexts.contains(&S::Context::default()),
        "Context::default() {:?} is not in contexts()",
        S::Context::default()
    );
    for &ctx in all_contexts {
        assert!(
            S::bindings()
                .iter()
                .any(|b| b.contexts.contains(&ctx) && b.action == S::reveal_action()),
            "context {ctx:?} omits the reveal control — the overlay couldn't be opened there"
        );
    }
    for device in [Device::KeyboardMouse, Device::Gamepad] {
        assert!(
            reveal_glyph::<S>(device).is_some(),
            "reveal action has no glyph on {device:?}"
        );
    }
}

pub fn icon_asset_paths<S: ControlScheme + ?Sized>() -> Vec<&'static str> {
    let mut paths = Vec::new();
    let mut push = |glyph: Glyph| {
        if let Glyph::Icon(p) = glyph
            && !paths.contains(&p)
        {
            paths.push(p);
        }
    };
    for b in S::bindings() {
        for device in [Device::KeyboardMouse, Device::Gamepad] {
            for glyph in b.glyphs(device) {
                push(glyph);
            }
        }
    }
    paths
}

#[cfg(feature = "render")]
mod overlay {
    use super::*;
    use bevy::prelude::*;

    pub trait ControlInput: ControlScheme {
        fn key_codes(key: Self::Key) -> &'static [KeyCode];
        fn gamepad_button(pad: Self::Pad) -> Option<GamepadButton>;
        fn mouse_button(mouse: Self::Mouse) -> Option<MouseButton>;
        fn stick(button: Self::Pad, pad: &Gamepad) -> Option<Vec2>;
    }

    impl<S: ControlInput> Binding<S> {
        pub fn stick(&self, pad: &Gamepad) -> Vec2 {
            self.pad
                .buttons
                .iter()
                .filter_map(|&b| S::stick(b, pad))
                .sum()
        }
        pub fn keys(&self) -> impl Iterator<Item = KeyCode> {
            self.keyboard
                .keys
                .iter()
                .flat_map(|&k| S::key_codes(k).iter().copied())
        }
        pub fn buttons(&self) -> impl Iterator<Item = GamepadButton> {
            self.pad
                .buttons
                .iter()
                .copied()
                .filter_map(S::gamepad_button)
        }
        pub fn mouse_buttons(&self) -> impl Iterator<Item = MouseButton> {
            self.keyboard
                .mouse
                .iter()
                .copied()
                .filter_map(S::mouse_button)
        }
        pub fn just_pressed(
            &self,
            keys: &ButtonInput<KeyCode>,
            mouse: &ButtonInput<MouseButton>,
            pads: &Query<&Gamepad>,
        ) -> bool {
            self.keys().any(|k| keys.just_pressed(k))
                || self.mouse_buttons().any(|m| mouse.just_pressed(m))
                || pads
                    .iter()
                    .any(|p| self.buttons().any(|b| p.just_pressed(b)))
        }
        pub fn pressed(
            &self,
            keys: &ButtonInput<KeyCode>,
            mouse: &ButtonInput<MouseButton>,
            pads: &Query<&Gamepad>,
        ) -> bool {
            self.keys().any(|k| keys.pressed(k))
                || self.mouse_buttons().any(|m| mouse.pressed(m))
                || pads.iter().any(|p| self.buttons().any(|b| p.pressed(b)))
        }
    }

    /// The device whose glyphs the legend is drawing.
    #[derive(Resource, Clone, Copy, Default)]
    pub struct ActiveDevice {
        device: Device,
    }

    impl ActiveDevice {
        pub fn get(&self) -> Device {
            self.device
        }

        /// Takes the `ResMut` rather than `&mut self` so the comparison runs BEFORE any
        /// `DerefMut` — else the resource would be flagged changed every frame and a
        /// `resource_changed` filter would never filter.
        pub fn sync(res: &mut ResMut<'_, Self>, device: Device) {
            if res.device != device {
                res.device = device;
            }
        }
    }

    /// The context whose legend the overlay is showing.
    #[derive(Resource)]
    pub struct ActiveContext<S: ControlScheme> {
        ctx: S::Context,
    }

    impl<S: ControlScheme> Default for ActiveContext<S> {
        fn default() -> Self {
            Self {
                ctx: S::Context::default(),
            }
        }
    }

    impl<S: ControlScheme> ActiveContext<S> {
        pub fn get(&self) -> S::Context {
            self.ctx
        }

        /// Retarget the legend from live state (the vehicle you're in, the menu you're on).
        /// Takes the `ResMut` rather than `&mut self` so the comparison runs BEFORE any
        /// `DerefMut` — else the resource would be flagged changed every frame and a
        /// `resource_changed` filter would never filter.
        pub fn sync(res: &mut ResMut<'_, Self>, ctx: S::Context) {
            if res.ctx != ctx {
                res.ctx = ctx;
            }
        }
    }

    /// Whether the overlay is showing THIS frame — written by [`update_controls_ui`], the
    /// one place that decides it. Readers (e.g. a menu yielding the screen to the overlay)
    /// take this instead of re-deriving reveal from the inputs, so they can't drift from
    /// the real visibility.
    #[derive(Resource, Clone, Copy, Default)]
    pub struct ControlsRevealed(pub bool);

    #[derive(Component)]
    pub struct ContextHeading;

    #[derive(Component)]
    pub struct ControlsOverlayRoot;

    #[derive(Component)]
    pub struct LegendColumn<S: ControlScheme> {
        ctx: S::Context,
        device: Device,
    }

    #[derive(Component)]
    pub struct HintGlyphFor(Device);

    const GLYPH_PX: f32 = 24.0;

    pub const PAD_STICK_DEADZONE: f32 = 0.15;

    fn spawn_glyph(parent: &mut ChildSpawnerCommands, asset_server: &AssetServer, glyph: Glyph) {
        match glyph {
            Glyph::Icon(path) => {
                parent.spawn((
                    ImageNode::new(asset_server.load(path)),
                    Node {
                        width: Val::Px(GLYPH_PX),
                        height: Val::Px(GLYPH_PX),
                        ..default()
                    },
                ));
            }
            Glyph::Label(text) => {
                parent
                    .spawn((
                        Node {
                            min_width: Val::Px(GLYPH_PX),
                            height: Val::Px(GLYPH_PX),
                            padding: UiRect::horizontal(Val::Px(6.0)),
                            align_items: AlignItems::Center,
                            justify_content: JustifyContent::Center,
                            ..default()
                        },
                        BackgroundColor(Color::srgb(0.28, 0.28, 0.30)),
                    ))
                    .with_children(|chip| {
                        chip.spawn((
                            Text::new(text),
                            TextFont {
                                font_size: FontSize::Px(16.0),
                                ..default()
                            },
                            TextColor(Color::srgb(0.95, 0.95, 0.95)),
                        ));
                    });
            }
        }
    }

    fn spawn_legend_column<S: ControlScheme>(
        parent: &mut ChildSpawnerCommands,
        asset_server: &AssetServer,
        ctx: S::Context,
        device: Device,
        visible: bool,
    ) {
        parent
            .spawn((
                Node {
                    display: if visible {
                        Display::Flex
                    } else {
                        Display::None
                    },
                    column_gap: Val::Px(24.0),
                    ..default()
                },
                LegendColumn::<S> { ctx, device },
            ))
            .with_children(|panel| {
                let lines = legend::<S>(ctx, device);
                for group in lines.chunk_by(|a, b| a.command == b.command) {
                    panel
                        .spawn(Node {
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(6.0),
                            ..default()
                        })
                        .with_children(|col| {
                            for line in group {
                                col.spawn(Node {
                                    flex_direction: FlexDirection::Row,
                                    align_items: AlignItems::Center,
                                    column_gap: Val::Px(8.0),
                                    ..default()
                                })
                                .with_children(|row| {
                                    for &glyph in &line.glyphs {
                                        spawn_glyph(row, asset_server, glyph);
                                    }
                                    let label = if line.hold {
                                        format!("Hold {}", line.label)
                                    } else {
                                        line.label.to_string()
                                    };
                                    row.spawn((
                                        Text::new(label),
                                        TextFont {
                                            font_size: FontSize::Px(17.0),
                                            ..default()
                                        },
                                        TextColor(if line.command && line.hold {
                                            Color::srgb(1.0, 0.95, 0.6)
                                        } else {
                                            Color::srgb(0.95, 0.95, 0.95)
                                        }),
                                    ));
                                });
                            }
                        });
                }
            });
    }

    pub fn spawn_controls_ui<S: ControlScheme>(
        mut commands: Commands,
        asset_server: Res<AssetServer>,
    ) {
        crate::assets::require_glyphs(super::icon_asset_paths::<S>());

        let default_device = Device::default();
        let default_ctx = S::Context::default();
        let default_label = S::context_label(default_ctx);

        commands
            .spawn(Node {
                position_type: PositionType::Absolute,
                bottom: Val::Px(14.0),
                left: Val::Px(14.0),
                flex_direction: FlexDirection::Row,
                align_items: AlignItems::Center,
                column_gap: Val::Px(8.0),
                ..default()
            })
            .with_children(|hint| {
                for device in [Device::KeyboardMouse, Device::Gamepad] {
                    let Some(glyph) = reveal_glyph::<S>(device) else {
                        continue;
                    };
                    hint.spawn((
                        Node {
                            display: if device == default_device {
                                Display::Flex
                            } else {
                                Display::None
                            },
                            align_items: AlignItems::Center,
                            ..default()
                        },
                        HintGlyphFor(device),
                    ))
                    .with_children(|slot| spawn_glyph(slot, &asset_server, glyph));
                }
            });

        commands
            .spawn((
                Node {
                    position_type: PositionType::Absolute,
                    top: Val::Px(0.0),
                    left: Val::Px(0.0),
                    width: Val::Percent(100.0),
                    height: Val::Percent(100.0),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::Center,
                    display: Display::None,
                    ..default()
                },
                ControlsOverlayRoot,
            ))
            .with_children(|root| {
                root.spawn((
                    Node {
                        flex_direction: FlexDirection::Column,
                        max_width: Val::Percent(92.0),
                        max_height: Val::Percent(92.0),
                        padding: UiRect::all(Val::Px(24.0)),
                        row_gap: Val::Px(8.0),
                        ..default()
                    },
                    BackgroundColor(Color::srgba(0.0, 0.0, 0.0, 0.82)),
                ))
                .with_children(|overlay| {
                    overlay.spawn((
                        Text::new(default_label),
                        TextFont {
                            font_size: FontSize::Px(26.0),
                            ..default()
                        },
                        TextColor(Color::srgb(1.0, 0.95, 0.6)),
                        ContextHeading,
                    ));
                    overlay.spawn((
                        Text::new("Controls"),
                        TextFont {
                            font_size: FontSize::Px(16.0),
                            ..default()
                        },
                        TextColor(Color::srgb(0.7, 0.7, 0.7)),
                    ));
                    for &ctx in S::contexts() {
                        for device in [Device::KeyboardMouse, Device::Gamepad] {
                            spawn_legend_column::<S>(
                                overlay,
                                &asset_server,
                                ctx,
                                device,
                                ctx == default_ctx && device == default_device,
                            );
                        }
                    }
                });
            });
    }

    pub fn track_active_device(
        keys: Res<ButtonInput<KeyCode>>,
        mouse_buttons: Res<ButtonInput<MouseButton>>,
        mouse_motion: Res<bevy::input::mouse::AccumulatedMouseMotion>,
        gamepads: Query<&Gamepad>,
        mut device: ResMut<ActiveDevice>,
    ) {
        let kb_active = keys.get_just_pressed().next().is_some()
            || mouse_buttons.get_just_pressed().next().is_some()
            || mouse_motion.delta != Vec2::ZERO;
        let pad_active = gamepads.iter().any(|gp| {
            gp.get_just_pressed().next().is_some()
                || gp.left_stick().length() > PAD_STICK_DEADZONE
                || gp.right_stick().length() > PAD_STICK_DEADZONE
        });
        if kb_active {
            ActiveDevice::sync(&mut device, Device::KeyboardMouse);
        }
        if pad_active {
            ActiveDevice::sync(&mut device, Device::Gamepad);
        }
    }

    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    pub fn update_controls_ui<S: ControlInput>(
        mouse: Res<ButtonInput<MouseButton>>,
        keys: Res<ButtonInput<KeyCode>>,
        gamepads: Query<&Gamepad>,
        device: Res<ActiveDevice>,
        context: Res<ActiveContext<S>>,
        mut revealed_out: ResMut<ControlsRevealed>,
        mut overlay: Query<
            &mut Node,
            (
                With<ControlsOverlayRoot>,
                Without<LegendColumn<S>>,
                Without<HintGlyphFor>,
            ),
        >,
        mut columns: Query<
            (&LegendColumn<S>, &mut Node),
            (Without<ControlsOverlayRoot>, Without<HintGlyphFor>),
        >,
        mut hints: Query<
            (&HintGlyphFor, &mut Node),
            (Without<ControlsOverlayRoot>, Without<LegendColumn<S>>),
        >,
        mut headings: Query<&mut Text, With<ContextHeading>>,
    ) {
        let revealed = binding::<S>(S::reveal_action())
            .unwrap()
            .pressed(&keys, &mouse, &gamepads);
        revealed_out.0 = revealed;

        if let Ok(mut node) = overlay.single_mut() {
            node.display = if revealed {
                Display::Flex
            } else {
                Display::None
            };
        }

        for (col, mut node) in &mut columns {
            node.display = if col.ctx == context.get() && col.device == device.get() {
                Display::Flex
            } else {
                Display::None
            };
        }
        for (hint, mut node) in &mut hints {
            node.display = if hint.0 == device.get() {
                Display::Flex
            } else {
                Display::None
            };
        }

        let label = S::context_label(context.get());
        for mut text in &mut headings {
            if text.0 != label {
                text.0 = label.to_string();
            }
        }
    }

    pub struct ControlsOverlayPlugin<S>(std::marker::PhantomData<fn() -> S>);

    impl<S> Default for ControlsOverlayPlugin<S> {
        fn default() -> Self {
            Self(std::marker::PhantomData)
        }
    }

    impl<S: ControlInput> Plugin for ControlsOverlayPlugin<S> {
        fn build(&self, app: &mut App) {
            app.init_resource::<ActiveDevice>()
                .init_resource::<ActiveContext<S>>()
                .init_resource::<ControlsRevealed>()
                .add_systems(Startup, spawn_controls_ui::<S>)
                .add_systems(
                    Update,
                    (track_active_device, update_controls_ui::<S>).chain(),
                );
        }
    }
}

#[cfg(feature = "render")]
pub use overlay::PAD_STICK_DEADZONE;
#[cfg(feature = "render")]
pub use overlay::{
    ActiveContext, ActiveDevice, ControlInput, ControlsOverlayPlugin, ControlsOverlayRoot,
    ControlsRevealed, spawn_controls_ui, track_active_device, update_controls_ui,
};
