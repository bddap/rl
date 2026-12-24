use super::{driver::GameState, *};
use bevy::audio::PlaybackSettings;
use net_proto::sim::{ExtractionPoint, UNIT, ground_at};

#[derive(Component)]
pub(super) struct Gate;

#[derive(Component)]
pub(super) struct Warning(Option<Handle<AudioSource>>);

#[derive(Component)]
pub(super) struct Knocks;

const AMBER: Color = Color::srgb(1., 0.77, 0.18);

pub(super) fn spawn(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    sounds: Option<ResMut<Assets<AudioSource>>>,
) {
    let half = ExtractionPoint::HALF_WIDTH as f32 / UNIT as f32;
    let height = ExtractionPoint::HEIGHT as f32 / UNIT as f32;
    let metal = materials.add(StandardMaterial {
        base_color: AMBER,
        emissive: LinearRgba::new(2., 0.9, 0.05, 1.),
        ..default()
    });
    let post = meshes.add(Cuboid::new(0.04, height + 0.2, 0.04));
    let tip = meshes.add(Cuboid::new(0.05, 0.26, 0.05));
    commands
        .spawn((
            Gate,
            DespawnOnExit(AppPhase::Playing),
            Transform::default(),
            Visibility::default(),
        ))
        .with_children(|root| {
            for side in [-1., 1.] {
                let x = side * (half + 0.02);
                root.spawn((
                    Mesh3d(post.clone()),
                    MeshMaterial3d(metal.clone()),
                    Transform::from_xyz(x, height * 0.5 - 0.1, 0.),
                ));
                for direction in [-1., 1.] {
                    root.spawn((
                        Mesh3d(tip.clone()),
                        MeshMaterial3d(metal.clone()),
                        Transform::from_xyz(x + direction * 0.075, height + 0.1, 0.)
                            .with_rotation(Quat::from_rotation_z(-direction * 0.64)),
                    ));
                }
            }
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

#[test]
fn solo_warning_sounds_once_cancels_and_rearms() {
    use crab_world::vehicle::VehicleKind;
    use net_proto::sim::{PilotPose, Sim, Vel};

    let me = PlayerId(0);
    let mut sim = Sim::new(7, &[me]);
    let mut app = App::new();
    driver::install_round(app.world_mut(), ClientSim::new(7, &[me], me), None);
    app.init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<AudioSource>>()
        .add_systems(Startup, spawn)
        .add_systems(Update, update);
    let pos = sim.player(me).unwrap().pos();
    let gate = sim.extraction().gate();
    let plane = PilotPose {
        kind: VehicleKind::Plane,
        pos,
        yaw: sim.player(me).unwrap().yaw(),
        alt: ground_at(gate) + UNIT / 10 - ground_at(pos),
        vel: Vel {
            x: (gate.x - pos.x) / 30,
            y: 0,
            z: (gate.z - pos.z) / 30,
        },
    };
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
