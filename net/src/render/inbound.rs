use super::{driver::GameState, *};
use bevy::audio::PlaybackSettings;
use crab_world::controls::{Device, spawn_glyph};
use net_proto::sim::{ExtractionPoint, Lane, TICK_HZ, UNIT, ground_at};

#[derive(Component)]
pub(super) struct Gate;

#[derive(Component)]
pub(super) struct Retry;

#[derive(Component)]
pub(super) struct Warning(Option<Handle<AudioSource>>);

#[derive(Component)]
pub(super) struct Knocks;

#[derive(Component)]
pub(super) struct Ripple;

#[derive(Component)]
pub(super) struct Rattle;

#[derive(Component)]
pub(super) struct Bank {
    sound: Option<Handle<AudioSource>>,
    heard: Option<u64>,
}

const AMBER: Color = Color::srgb(1., 0.77, 0.18);

pub(super) fn spawn(
    mut commands: Commands,
    assets: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut sounds: Option<ResMut<Assets<AudioSource>>>,
) {
    let half = ExtractionPoint::HALF_WIDTH as f32 / UNIT as f32;
    let height = ExtractionPoint::HEIGHT as f32 / UNIT as f32;
    let amber = materials.add(StandardMaterial {
        base_color: AMBER,
        emissive: LinearRgba::new(2., 0.9, 0.05, 1.),
        ..default()
    });
    let housing = materials.add(StandardMaterial {
        base_color: Color::srgb(0.23, 0.32, 0.42),
        metallic: 0.55,
        perceptual_roughness: 0.28,
        ..default()
    });
    let post = meshes.add(Cylinder::new(0.02, height + 0.2));
    let collar = meshes.add(Cylinder::new(0.022, 0.017));
    let tip = meshes.add(Cuboid::new(0.05, 0.26, 0.05));
    commands
        .spawn((
            Gate,
            DespawnOnExit(AppPhase::Playing),
            Transform::default(),
            Visibility::default(),
        ))
        .with_children(|root| {
            root.spawn((
                Ripple,
                Mesh3d(meshes.add(Torus::new(0.06, 0.09))),
                MeshMaterial3d(amber.clone()),
                Transform::from_xyz(super::sally::BANK, 0.36, 0.)
                    .with_rotation(Quat::from_rotation_x(std::f32::consts::FRAC_PI_2)),
                Visibility::Hidden,
            ));
            for side in [-1., 1.] {
                let x = side * (half + 0.02);
                root.spawn((
                    bevy::light::NotShadowCaster,
                    Mesh3d(post.clone()),
                    MeshMaterial3d(housing.clone()),
                    Transform::from_xyz(x, height * 0.5 - 0.1, 0.),
                ));
                for y in [0.025, 0.085, height * 0.5, height - 0.06, height] {
                    root.spawn((
                        bevy::light::NotShadowCaster,
                        Mesh3d(collar.clone()),
                        MeshMaterial3d(amber.clone()),
                        Transform::from_xyz(x, y, 0.),
                    ));
                }
                for direction in [-1., 1.] {
                    root.spawn((
                        bevy::light::NotShadowCaster,
                        Mesh3d(tip.clone()),
                        MeshMaterial3d(amber.clone()),
                        Transform::from_xyz(x + direction * 0.075, height + 0.1, 0.)
                            .with_rotation(Quat::from_rotation_z(-direction * 0.64)),
                    ));
                }
            }
        });

    let retry = controls::context_binding(&controls::BINDINGS, GcrContext::OnFoot, Action::Restart);
    commands
        .spawn((
            DespawnOnExit(AppPhase::Playing),
            Node {
                position_type: PositionType::Absolute,
                top: percent(13),
                justify_self: JustifySelf::Center,
                flex_direction: FlexDirection::Column,
                align_items: AlignItems::Center,
                ..default()
            },
        ))
        .with_children(|panel| {
            let background = BackgroundColor(Color::srgb(0.035, 0.065, 0.105));
            panel.spawn((
                Bank {
                    sound: sounds.as_mut().map(|a| {
                        a.add(AudioSource {
                            bytes: include_bytes!("rattle.ogg").as_slice().into(),
                        })
                    }),
                    heard: None,
                },
                Text::default(),
                TextFont {
                    font_size: FontSize::Px(22.),
                    ..default()
                },
                TextColor(AMBER),
                background,
            ));
            panel
                .spawn((
                    Retry,
                    Visibility::Hidden,
                    Node {
                        align_items: AlignItems::Center,
                        column_gap: px(10),
                        padding: UiRect::axes(px(14), px(7)),
                        ..default()
                    },
                    background,
                ))
                .with_children(|row| {
                    row.spawn((
                        Text::new("Retry"),
                        TextFont {
                            font_size: FontSize::Px(21.),
                            ..default()
                        },
                    ));
                    for device in [Device::KeyboardMouse, Device::Gamepad] {
                        if device == Device::Gamepad {
                            row.spawn(Text::new("or"));
                        }
                        for glyph in retry.glyphs(device) {
                            spawn_glyph(row, &assets, glyph);
                        }
                    }
                });
        });
    let sound = sounds.map(|mut sounds| {
        sounds.add(AudioSource {
            bytes: include_bytes!("inbound.ogg").as_slice().into(),
        })
    });
    commands
        .spawn((
            DespawnOnExit(AppPhase::Playing),
            Warning(sound),
            Visibility::Hidden,
            Node {
                position_type: PositionType::Absolute,
                bottom: percent(18),
                width: percent(100),
                justify_content: JustifyContent::Center,
                ..default()
            },
        ))
        .with_children(|row| {
            row.spawn((
                Node {
                    padding: UiRect::axes(px(14), px(7)),
                    align_items: AlignItems::Center,
                    column_gap: px(14),
                    ..default()
                },
                BackgroundColor(Color::srgb(0.035, 0.065, 0.105)),
            ))
            .with_children(|banner| {
                chevron(banner, 1.);
                banner.spawn((
                    Text::new("PLANE INBOUND"),
                    TextFont {
                        font_size: FontSize::Px(34.),
                        ..default()
                    },
                    TextColor(AMBER),
                ));
                chevron(banner, -1.);
            });
        });
}

fn chevron(parent: &mut ChildSpawnerCommands, direction: f32) {
    parent
        .spawn(Node {
            width: px(20),
            height: px(32),
            ..default()
        })
        .with_children(|arrow| {
            for side in [-1., 1.] {
                arrow.spawn((
                    Node {
                        position_type: PositionType::Absolute,
                        top: px(13. + side * 6.),
                        width: px(20),
                        height: px(6),
                        ..default()
                    },
                    UiTransform::from_rotation(Rot2::radians(-side * direction * 0.75)),
                    BackgroundColor(AMBER),
                ));
            }
        });
}

pub(super) fn update_bank(
    state: NonSend<GameState>,
    playing: Query<Entity, With<Rattle>>,
    mut ripple: Single<(&mut Visibility, &mut Transform), With<Ripple>>,
    mut retry: Single<&mut Visibility, (With<Retry>, Without<Ripple>)>,
    mut bank: Single<(&mut Bank, &mut Text, &mut TextColor)>,
    mut commands: Commands,
) {
    let extraction = state.client.sim().extraction();
    let age = extraction
        .rattled_at()
        .map(|t| state.client.sim().tick() - t);
    let (visible, transform) = &mut *ripple;
    let (bank, text, color) = &mut *bank;
    let pulse = age.filter(|&age| age < net_proto::sim::TICK_HZ);
    if bank.heard != extraction.rattled_at() {
        for entity in &playing {
            commands.entity(entity).despawn();
        }
        bank.heard = extraction.rattled_at();
        if pulse.is_some()
            && let Some(sound) = &bank.sound
        {
            commands.spawn((
                DespawnOnExit(AppPhase::Playing),
                Rattle,
                AudioPlayer(sound.clone()),
                PlaybackSettings::DESPAWN,
            ));
        }
    }
    **visible = if let Some(age) = pulse {
        transform.scale = Vec3::splat(1. + (age % 10) as f32 / 10.);
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    let sim = state.client.sim();
    if let Some((result, tint)) = match sim.outcome() {
        Outcome::Ongoing => None,
        Outcome::Extracted => Some(("  RESCUED  /  LINE CAUGHT  ", Color::srgb(0.35, 1., 0.7))),
        Outcome::PlaneStrike => Some(("  FAILED  /  PLANE HIT SALLY  ", Color::srgb(1., 0.5, 0.3))),
    } {
        **retry = Visibility::Visible;
        if text.0 != result {
            text.0 = result.to_owned();
            color.0 = tint;
        }
        return;
    }
    **retry = Visibility::Hidden;
    let (label, mut tint) = match extraction.lane {
        Lane::Absent => ("", AMBER),
        Lane::Blocked if extraction.rattled_at().is_none() => ("  SALLY BLOCKS THE LANE  ", AMBER),
        Lane::Blocked => ("  BANK RATTLED  /  LANE BLOCKED  ", AMBER),
        Lane::Clear => ("  CENTRE LANE CLEAR  ", Color::srgb(0.35, 1., 0.7)),
    };
    let tick = sim.tick();
    let mut message = label.to_owned();
    let mut append = |line: &str| {
        if !message.is_empty() {
            message.push('\n');
        }
        message.push_str(line);
    };
    let recent = |a: &net_proto::sim::Attempt| tick - a.tick < 3 * TICK_HZ;
    if let Some(a) = extraction.rattle.filter(recent) {
        append(if a.hit { "RATTLE HIT" } else { "! RATTLE MISS" });
    }
    if let Some(a) = extraction.drop_line.filter(recent) {
        if !a.hit {
            append("! LINE MISS !");
            tint = Color::srgb(1., 0.5, 0.3);
        } else if !extraction.line_open(a.tick) {
            append("LINE HIT");
        } else if extraction.line_open(tick) {
            append("LINE IN USE");
        }
    }
    if let Some(age) = extraction.line_age(tick) {
        if extraction.line_open(tick) {
            let seconds = (ExtractionPoint::LINE_TICKS - age).div_ceil(TICK_HZ);
            let action =
                controls::context_binding(&controls::BINDINGS, GcrContext::OnFoot, Action::Extract);
            append(&format!(
                "GREEN POST   {seconds}s\nOn foot, hold {}",
                action.label
            ));
        } else if age < ExtractionPoint::LINE_TICKS + 3 * TICK_HZ {
            append("LINE EXPIRED");
        }
    }
    if text.0 != message {
        text.0 = message;
        color.0 = tint;
    }
}

pub(super) fn update(
    state: NonSend<GameState>,
    origin: Res<RenderOrigin>,
    mut gate: Single<&mut Transform, With<Gate>>,
    mut warning: Single<(&Warning, &mut Visibility)>,
    playing: Query<Entity, With<Knocks>>,
    mut commands: Commands,
) {
    let extraction = state.client.sim().extraction();
    let center = extraction.gate();
    gate.translation = world(center, ground_at(center) as f32 / UNIT as f32, *origin);
    gate.rotation =
        Quat::from_rotation_y(trig_client::turns_to_radians(extraction.gate_yaw.into()));

    let (cue, visibility) = &mut *warning;
    if extraction.inbound == (**visibility == Visibility::Visible) {
        return;
    }
    if extraction.inbound {
        **visibility = Visibility::Visible;
        if let Some(knocks) = &cue.0 {
            commands.spawn((
                Knocks,
                DespawnOnExit(AppPhase::Playing),
                AudioPlayer(knocks.clone()),
                PlaybackSettings::DESPAWN,
            ));
        }
    } else {
        **visibility = Visibility::Hidden;
        for entity in &playing {
            commands.entity(entity).despawn();
        }
    }
}

#[cfg(test)]
fn inbound_plane(sim: &net_proto::sim::Sim, me: PlayerId) -> net_proto::sim::PilotPose {
    use crab_world::vehicle::VehicleKind;
    use net_proto::sim::{PilotPose, Vel};
    let pos = sim.player(me).unwrap().pos();
    let gate = sim.extraction().gate();
    PilotPose {
        kind: VehicleKind::Plane,
        pos,
        yaw: sim.player(me).unwrap().yaw(),
        alt: ground_at(gate) + UNIT / 10 - ground_at(pos),
        vel: Vel {
            x: (gate.x - pos.x) / 30,
            y: 0,
            z: (gate.z - pos.z) / 30,
        },
    }
}

#[cfg(test)]
fn hud_app(me: PlayerId) -> App {
    let mut app = App::new();
    driver::install_round(app.world_mut(), ClientSim::new(7, &[me], me), None);
    app.add_plugins((MinimalPlugins, AssetPlugin::default()))
        .init_asset::<Image>()
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<AudioSource>>()
        .add_systems(Startup, spawn);
    app
}

#[test]
fn the_result_replaces_pass_prompts_until_retry() {
    let mut app = hud_app(PlayerId(0));
    app.add_systems(Update, update_bank);
    for (outcome, expected) in [
        (Outcome::Extracted, "RESCUED  /  LINE CAUGHT"),
        (Outcome::Ongoing, "SALLY BLOCKS THE LANE"),
        (Outcome::PlaneStrike, "FAILED  /  PLANE HIT SALLY"),
        (Outcome::Ongoing, "SALLY BLOCKS THE LANE"),
    ] {
        let mut state = app.world_mut().non_send_mut::<GameState>();
        let mut snap = state.client.core_snapshot();
        snap.tick += 1;
        snap.extraction.lane = Lane::Blocked;
        snap.outcome = outcome;
        let decided = outcome != Outcome::Ongoing;
        snap.extraction.drop_line = decided.then_some(net_proto::sim::Attempt {
            tick: snap.tick,
            hit: true,
        });
        state.client.apply_core_snapshot(snap);
        app.update();
        let world = app.world_mut();
        let text = world
            .query_filtered::<&Text, With<Bank>>()
            .single(world)
            .unwrap();
        assert_eq!(text.trim(), expected);
        let retry = world
            .query_filtered::<&Visibility, With<Retry>>()
            .single(world)
            .unwrap();
        assert_eq!(*retry == Visibility::Visible, decided);
    }
}

#[test]
fn the_last_second_cannot_promise_a_second_delivery() {
    let me = PlayerId(0);
    let mut sim = net_proto::sim::Sim::new(7, &[me]);
    let mut app = hud_app(me);
    app.add_systems(Update, update_bank);
    let plane = inbound_plane(&sim, me);
    let release = BTreeMap::from([(me, Input::new(0., 0., 0., buttons::DROP_LINE))]);
    let pilots = BTreeMap::from([(me, plane)]);
    sim.step(&release, &pilots);
    let idle = BTreeMap::from([(me, Input::default())]);
    let mut check = |sim: &net_proto::sim::Sim, expected: &str| {
        app.world_mut()
            .non_send_mut::<GameState>()
            .client
            .apply_core_snapshot(sim.core_snapshot());
        app.update();
        let world = app.world_mut();
        let label = world
            .query_filtered::<&Text, With<Bank>>()
            .single(world)
            .unwrap();
        assert_eq!(label.0, expected);
    };
    check(&sim, "LINE HIT");
    while !sim.extraction().line_open(sim.tick()) {
        sim.step(&idle, &pilots);
        assert!(sim.tick() <= 46);
    }
    check(
        &sim,
        "LINE HIT\nGREEN POST   30s\nOn foot, hold Rattle / extract",
    );
    for _ in 0..ExtractionPoint::LINE_TICKS - 2 {
        sim.step(&idle, &pilots);
    }
    sim.step(&release, &pilots);
    check(
        &sim,
        "LINE IN USE\nGREEN POST   1s\nOn foot, hold Rattle / extract",
    );
    sim.step(&idle, &pilots);
    check(&sim, "LINE EXPIRED");
}

#[test]
fn solo_warning_sounds_once_cancels_and_rearms() {
    use net_proto::sim::{Sim, Vel};
    let me = PlayerId(0);
    let mut sim = Sim::new(7, &[me]);
    let mut app = hud_app(me);
    app.add_systems(Update, update);
    let plane = inbound_plane(&sim, me);
    let mut previous = None;
    for inbound in [false, true, true, false, true] {
        let mut pose = plane;
        if !inbound {
            pose.vel = Vel::default();
        }
        sim.step(
            &BTreeMap::from([(me, Input::default())]),
            &BTreeMap::from([(me, pose)]),
        );
        app.world_mut()
            .non_send_mut::<GameState>()
            .client
            .apply_core_snapshot(sim.core_snapshot());
        app.update();
        let world = app.world_mut();
        let visible = world
            .query_filtered::<&Visibility, With<Warning>>()
            .single(world)
            .unwrap();
        assert_eq!(*visible == Visibility::Visible, inbound);
        let knocks = world
            .query_filtered::<Entity, With<AudioPlayer>>()
            .iter(world)
            .collect::<Vec<_>>();
        assert_eq!(knocks.len(), usize::from(inbound));
        if let Some(last) = previous
            && inbound
        {
            assert_eq!(knocks[0], last);
        }
        previous = knocks.first().copied();
    }
}

#[test]
fn a_retry_silences_the_rattle_and_rearms_it() {
    let me = PlayerId(0);
    let mut app = hud_app(me);
    app.add_systems(Update, update_bank);
    let mut first = None;
    for (tick, pull) in [(1, Some(1)), (2, Some(1)), (3, None), (4, Some(4))] {
        let mut state = app.world_mut().non_send_mut::<GameState>();
        let mut snap = state.client.core_snapshot();
        snap.tick = tick;
        snap.extraction.lane = Lane::Blocked;
        snap.extraction.rattle = pull.map(|tick| net_proto::sim::Attempt { tick, hit: true });
        snap.extraction.drop_line = pull.map(|tick| net_proto::sim::Attempt { tick, hit: false });
        state.client.apply_core_snapshot(snap);
        app.update();
        let world = app.world_mut();
        let label = world
            .query_filtered::<&Text, With<Bank>>()
            .single(world)
            .unwrap();
        assert_eq!(label.contains("RATTLE HIT"), pull.is_some());
        assert_eq!(label.contains("LINE MISS"), pull.is_some());
        let mut sounds = world.query_filtered::<Entity, With<AudioPlayer>>();
        let players = sounds.iter(world).collect::<Vec<_>>();
        assert_eq!(players.len(), usize::from(pull.is_some()));
        match tick {
            1 => first = Some(players[0]),
            2 => assert_eq!(first, Some(players[0])),
            4 => assert_ne!(first, Some(players[0])),
            _ => {}
        }
    }
}
