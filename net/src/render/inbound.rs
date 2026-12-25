use super::{driver::GameState, *};
use bevy::audio::PlaybackSettings;
use crab_world::controls::{Device, spawn_glyph};
use net_proto::sim::{ExtractionPoint, Lane, Route, TICK_HZ, UNIT, ground_at};

#[derive(Component)]
pub(super) struct Gate(Handle<StandardMaterial>);

#[derive(Component)]
pub(super) struct Retry;

#[derive(Component)]
pub(super) struct Warning(Option<Handle<AudioSource>>);

#[derive(Component)]
pub(super) struct Knocks;

#[derive(Component)]
pub(super) struct Ripple;

#[derive(Component, Debug, PartialEq, Eq, Clone, Copy)]
pub(super) enum Signal {
    Rattle(u64),
    Miss(u64),
    Open(u64),
    Caught,
    Strike,
}

impl Signal {
    fn line(extraction: ExtractionPoint, tick: u64, outcome: Outcome) -> Option<Self> {
        match outcome {
            Outcome::Extracted => return Some(Self::Caught),
            Outcome::PlaneStrike => return Some(Self::Strike),
            Outcome::Ongoing => {}
        }
        if let Some(age) = extraction.line_age(tick)
            && age < TICK_HZ
        {
            return Some(Self::Open(tick - age));
        }
        if let Some(attempt) = extraction.drop_line
            && !attempt.hit
            && tick - attempt.tick < TICK_HZ
        {
            return Some(Self::Miss(attempt.tick));
        }
        None
    }
}

struct Sounds {
    rattle: Handle<AudioSource>,
    miss: Handle<AudioSource>,
    open: Handle<AudioSource>,
    caught: Handle<AudioSource>,
    strike: Handle<AudioSource>,
}

#[derive(Component)]
pub(super) struct Bank {
    sounds: Option<Sounds>,
    heard: [Option<Signal>; 2],
}

const AMBER: Color = Color::srgb(1., 0.77, 0.18);

pub(super) fn spawn(
    mut commands: Commands,
    assets: Res<AssetServer>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    sounds: Option<ResMut<Assets<AudioSource>>>,
) {
    let (sound, signals) = if let Some(mut assets) = sounds {
        let mut load = |bytes: &'static [u8]| {
            assets.add(AudioSource {
                bytes: bytes.into(),
            })
        };
        (
            Some(load(include_bytes!("inbound.ogg"))),
            Some(Sounds {
                rattle: load(include_bytes!("rattle.ogg")),
                miss: load(include_bytes!("miss.ogg")),
                open: load(include_bytes!("line.ogg")),
                caught: load(include_bytes!("caught.ogg")),
                strike: load(include_bytes!("strike.ogg")),
            }),
        )
    } else {
        (None, None)
    };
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
            Gate(amber.clone()),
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
                    sounds: signals,
                    heard: [None; 2],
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
                        Text::new("Restart"),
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
    vehicle: Res<driver::LocalVehicle>,
    playing: Query<(Entity, &Signal)>,
    mut ripple: Single<(&mut Visibility, &mut Transform), With<Ripple>>,
    mut retry: Single<&mut Visibility, (With<Retry>, Without<Ripple>)>,
    mut bank: Single<(&mut Bank, &mut Text, &mut TextColor)>,
    mut commands: Commands,
) {
    let sim = state.client.sim();
    let extraction = sim.extraction();
    let tick = sim.tick();
    let (visible, transform) = &mut *ripple;
    let (bank, text, color) = &mut *bank;
    let pulse = extraction
        .rattled_at()
        .map(|t| tick - t)
        .filter(|&age| age < TICK_HZ);
    let signals = [
        pulse.map(|age| Signal::Rattle(tick - age)),
        Signal::line(extraction, tick, sim.outcome()),
    ];
    if bank.heard != signals {
        for (entity, signal) in &playing {
            if !signals.contains(&Some(*signal)) {
                commands.entity(entity).despawn();
            }
        }
        for signal in signals.into_iter().flatten() {
            if bank.heard.contains(&Some(signal)) {
                continue;
            }
            let Some(sounds) = &bank.sounds else {
                break;
            };
            let sound = match signal {
                Signal::Rattle(_) => &sounds.rattle,
                Signal::Miss(_) => &sounds.miss,
                Signal::Open(_) => &sounds.open,
                Signal::Caught => &sounds.caught,
                Signal::Strike => &sounds.strike,
            };
            commands.spawn((
                DespawnOnExit(AppPhase::Playing),
                signal,
                AudioPlayer(sound.clone()),
                PlaybackSettings::DESPAWN,
            ));
        }
        bank.heard = signals;
    }
    **visible = if let Some(age) = pulse {
        transform.scale = Vec3::splat(1. + (age % 10) as f32 / 10.);
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    if let Some((result, tint)) = match sim.outcome() {
        Outcome::Ongoing => None,
        Outcome::Extracted => Some((
            match extraction.route {
                Route::FarBank if extraction.hatchling_saved => {
                    "DOUBLE RESCUE  /  HATCHLING SAFE\nNext up: Switchback"
                }
                Route::FarBank => "RESCUED  /  LINE CAUGHT\nNext up: Switchback",
                Route::Switchback => "RESCUED  /  LINE CAUGHT\nNext up: Far Bank",
            },
            Color::srgb(0.35, 1., 0.7),
        )),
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
    let needs_line = !extraction.line_in_flight(tick) && !extraction.line_open(tick);
    let (label, mut tint) = match extraction.lane {
        Lane::Absent => ("", AMBER),
        Lane::Blocked if needs_line && extraction.rattled_at().is_none() => (
            "  SALLY BLOCKS THE LANE\nRunner, rattle at launch point",
            AMBER,
        ),
        Lane::Blocked if !needs_line && vehicle.kind().is_none() => ("", AMBER),
        Lane::Blocked if !needs_line => ("  PILOT: AVOID SALLY  ", AMBER),
        Lane::Blocked => ("  FLIGHT PATH BLOCKED  ", AMBER),
        Lane::Clear => ("  CENTRE LANE CLEAR  ", Color::srgb(0.35, 1., 0.7)),
    };
    let recent = |a: &net_proto::sim::Attempt| tick - a.tick < 3 * TICK_HZ;
    let action =
        controls::context_binding(&controls::BINDINGS, GcrContext::OnFoot, Action::Extract);
    let seconds = extraction
        .line_age(tick)
        .filter(|&age| age < ExtractionPoint::LINE_TICKS)
        .map(|age| (ExtractionPoint::LINE_TICKS - age).div_ceil(TICK_HZ));
    let message = if extraction.route == Route::Switchback {
        let role = vehicle.context();
        let flying = role != GcrContext::OnFoot;
        let solo = sim.players().count() == 1;
        if let Some(left) = seconds {
            if role == GcrContext::Ship {
                format!("Line open  {left}s  /  Catch on foot")
            } else if flying && solo {
                format!("Line open  {left}s  /  Exit and turn back")
            } else if flying {
                format!("Line open  {left}s")
            } else {
                format!("Green ring  {left}s  /  Hold {}", action.label)
            }
        } else if extraction.line_in_flight(tick) {
            if role == GcrContext::Ship {
                "Line away".to_owned()
            } else if flying {
                "Line away  /  Brake".to_owned()
            } else {
                format!("Hold {}", action.label)
            }
        } else if extraction.drop_line.filter(recent).is_some_and(|a| !a.hit) {
            tint = Color::srgb(1., 0.5, 0.3);
            if role == GcrContext::Plane {
                "Miss  /  Drop low on the knocks".to_owned()
            } else {
                "Line missed".to_owned()
            }
        } else if extraction.lane == Lane::Blocked && extraction.rattled_at().is_none() {
            "Switchback  /  Rattle at launch".to_owned()
        } else if solo && !flying && extraction.lane != Lane::Blocked {
            controls::context_binding(&controls::BINDINGS, role, Action::BoardPlane)
                .label
                .to_owned()
        } else if !flying
            && !solo
            && sim
                .player(state.client.me())
                .is_some_and(|p| extraction.at_post(p))
        {
            format!("In reach  /  Hold {}", action.label)
        } else if !flying && extraction.lane != Lane::Blocked {
            "Switchback  /  Cut to green".to_owned()
        } else {
            label.to_owned()
        }
    } else {
        let mut message = label.to_owned();
        let mut append = |line: &str| {
            if !message.is_empty() {
                message.push('\n');
            }
            message.push_str(line);
        };
        if extraction.hatchling_saved {
            append("HATCHLING ABOARD");
        } else if vehicle.kind().is_none()
            && let Some(runner) = sim.player(state.client.me())
            && let Some(pos) = extraction.hatchling()
        {
            let (x, z) = runner.pos().rel_meters(pos);
            let distance = x.hypot(z);
            if distance < 1.5 {
                append(&format!(
                    "Optional: gold hatchling  {:.0}cm",
                    distance * 100.
                ));
                if seconds.is_none() {
                    append(&format!("Hold {}", action.label));
                }
            }
        }
        if let Some(a) = extraction.rattle.filter(recent) {
            append(if a.hit { "RATTLE HIT" } else { "! RATTLE MISS" });
        }
        if let Some(a) = extraction.drop_line.filter(recent) {
            if !a.hit {
                append(if needs_line {
                    "LINE MISS / Aim low through forks\nDrop on PLANE INBOUND"
                } else {
                    "LINE MISS"
                });
                tint = Color::srgb(1., 0.5, 0.3);
            } else if !extraction.line_open(a.tick) {
                append("LINE HIT");
            } else if extraction.line_open(tick) {
                append("LINE IN USE");
            }
        }
        if let Some(left) = seconds {
            append(&format!(
                "GREEN POST   {left}s\nOn foot, hold {}",
                action.label
            ));
        } else if extraction
            .line_age(tick)
            .is_some_and(|age| age < ExtractionPoint::LINE_TICKS + 3 * TICK_HZ)
        {
            append("LINE EXPIRED");
        }
        message
    };
    if text.0 != message {
        text.0 = message;
        color.0 = tint;
    }
}

pub(super) fn update(
    state: NonSend<GameState>,
    origin: Res<RenderOrigin>,
    gate: Single<(&Gate, &mut Transform)>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut warning: Single<(&Warning, &mut Visibility)>,
    playing: Query<Entity, With<Knocks>>,
    mut commands: Commands,
) {
    let extraction = state.client.sim().extraction();
    let center = extraction.gate();
    let (Gate(material), mut gate) = gate.into_inner();
    let glow = if extraction.inbound {
        LinearRgba::new(0.1, 3., 2., 1.)
    } else if extraction.lane == Lane::Blocked {
        LinearRgba::new(3., 0.04, 0., 1.)
    } else {
        LinearRgba::new(2., 0.9, 0.05, 1.)
    };
    if materials.get(material).is_some_and(|m| m.emissive != glow) {
        materials.get_mut(material).unwrap().emissive = glow;
    }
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
pub(super) fn inbound_plane(sim: &net_proto::sim::Sim, me: PlayerId) -> net_proto::sim::PilotPose {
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

#[cfg(test)]
fn playback(world: &mut World, bytes: &[u8]) -> Option<Entity> {
    let mut players = world.query::<(Entity, &AudioPlayer)>();
    let assets = world.resource::<Assets<AudioSource>>();
    players.iter(world).find_map(|(entity, player)| {
        (assets.get(&player.0).unwrap().bytes.as_ref() == bytes).then_some(entity)
    })
}

#[test]
fn switchback_sends_a_lone_runner_to_the_plane_before_the_ring() {
    let me = PlayerId(0);
    let mut app = hud_app(me);
    app.add_systems(Update, update_bank);
    let mut sim = net_proto::sim::Sim::new(7, &[me]);
    for expected in ["Enter plane", "Switchback  /  Cut to green"] {
        let mut snap = sim.core_snapshot();
        snap.extraction.route = Route::Switchback;
        snap.extraction.lane = Lane::Clear;
        app.world_mut()
            .non_send_mut::<GameState>()
            .client
            .apply_core_snapshot(snap);
        app.update();
        let world = app.world_mut();
        let text = world
            .query_filtered::<&Text, With<Bank>>()
            .single(world)
            .unwrap();
        assert_eq!(text.as_str(), expected);
        sim.spawn_joining_player(PlayerId(1));
    }
}

#[test]
fn the_result_replaces_pass_prompts_until_retry() {
    let mut app = hud_app(PlayerId(0));
    app.add_systems(Update, update_bank);
    for (saved, outcome, expected) in [
        (
            true,
            Outcome::Extracted,
            "DOUBLE RESCUE  /  HATCHLING SAFE\nNext up: Switchback",
        ),
        (
            false,
            Outcome::Ongoing,
            "SALLY BLOCKS THE LANE\nRunner, rattle at launch point",
        ),
        (
            false,
            Outcome::Extracted,
            "RESCUED  /  LINE CAUGHT\nNext up: Switchback",
        ),
        (
            false,
            Outcome::Ongoing,
            "SALLY BLOCKS THE LANE\nRunner, rattle at launch point",
        ),
        (true, Outcome::PlaneStrike, "FAILED  /  PLANE HIT SALLY"),
        (
            false,
            Outcome::Ongoing,
            "SALLY BLOCKS THE LANE\nRunner, rattle at launch point",
        ),
    ] {
        let mut state = app.world_mut().non_send_mut::<GameState>();
        let mut snap = state.client.core_snapshot();
        snap.tick += 1;
        snap.extraction.lane = Lane::Blocked;
        snap.extraction.hatchling_saved = saved;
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
        let expected = match outcome {
            Outcome::Ongoing => None,
            Outcome::Extracted => Some(include_bytes!("caught.ogg").as_slice()),
            Outcome::PlaneStrike => Some(include_bytes!("strike.ogg").as_slice()),
        };
        if let Some(bytes) = expected {
            let id = playback(world, bytes).unwrap();
            world.despawn(id);
            app.update();
        }
        let world = app.world_mut();
        assert_eq!(world.query::<&AudioPlayer>().iter(world).count(), 0);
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
        playback(world, include_bytes!("line.ogg"))
    };
    assert_eq!(check(&sim, "LINE HIT"), None);
    while !sim.extraction().line_open(sim.tick()) {
        sim.step(&idle, &pilots);
        assert!(sim.tick() <= 46);
    }
    sim.step(&idle, &pilots);
    let open = "LINE HIT\nGREEN POST   30s\nOn foot, hold Rattle / extract";
    let sound = check(&sim, open).unwrap();
    sim.step(&idle, &pilots);
    assert_eq!(check(&sim, open), Some(sound));
    let mut wide = plane;
    wide.pos.x += 20 * UNIT;
    wide.vel = default();
    sim.step(&release, &BTreeMap::from([(me, wide)]));
    assert_eq!(
        check(
            &sim,
            "LINE MISS\nGREEN POST   30s\nOn foot, hold Rattle / extract"
        ),
        Some(sound)
    );
    for _ in 0..ExtractionPoint::LINE_TICKS - 5 {
        sim.step(&idle, &pilots);
    }
    sim.step(&release, &pilots);
    let busy = "LINE IN USE\nGREEN POST   1s\nOn foot, hold Rattle / extract";
    assert_eq!(check(&sim, busy), None);
    sim.step(&idle, &pilots);
    assert_eq!(check(&sim, "LINE EXPIRED"), None);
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
    let mut previous = None;
    for (tick, pull, miss) in [
        (1, Some(1), Some(1)),
        (2, Some(1), Some(1)),
        (3, Some(1), Some(3)),
        (4, None, None),
        (5, Some(5), None),
        (6, None, Some(6)),
    ] {
        let mut state = app.world_mut().non_send_mut::<GameState>();
        let mut snap = state.client.core_snapshot();
        snap.tick = tick;
        snap.extraction.lane = Lane::Blocked;
        snap.extraction.rattle = pull.map(|tick| net_proto::sim::Attempt { tick, hit: true });
        snap.extraction.drop_line = miss.map(|tick| net_proto::sim::Attempt { tick, hit: false });
        state.client.apply_core_snapshot(snap);
        app.update();
        let world = app.world_mut();
        let label = world
            .query_filtered::<&Text, With<Bank>>()
            .single(world)
            .unwrap();
        assert_eq!(label.contains("RATTLE HIT"), pull.is_some());
        assert_eq!(
            label.contains("LINE MISS / Aim low through forks\nDrop on PLANE INBOUND"),
            miss.is_some()
        );
        assert_eq!(label.contains("FLIGHT PATH BLOCKED"), pull.is_some());
        let rattle = playback(world, include_bytes!("rattle.ogg"));
        let buzz = playback(world, include_bytes!("miss.ogg"));
        assert_eq!(rattle.is_some(), pull.is_some());
        assert_eq!(buzz.is_some(), miss.is_some());
        match tick {
            1 => first = rattle,
            2 | 3 => {
                assert_eq!(first, rattle);
                assert_eq!(previous == buzz, tick == 2);
            }
            5 => assert_ne!(first, rattle),
            _ => {}
        }
        previous = buzz;
    }
}
