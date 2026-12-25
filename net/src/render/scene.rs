use super::driver::{GameState, LocalVehicle, RenderClock};
use super::input::{CameraPitch, CameraYaw};
use super::pose::Pose;
use super::*;
use net_proto::sim::{EXTRACT_RADIUS, ExtractionPoint, Route, TICK_HZ, UNIT};

#[derive(Component)]
pub(super) struct Party;

#[derive(Component)]
pub(super) struct PlayerAvatar(pub(super) PlayerId);

#[derive(Component)]
pub(super) struct FpCamera;

#[derive(Component)]
pub(super) struct ExtractionPillar;

#[derive(Component)]
pub(super) struct Mast;

#[derive(Component)]
pub(super) struct ReturnLine;

type CableFilter = (With<ReturnLine>, Without<ExtractionPillar>, Without<Mast>);

#[derive(Component)]
pub(super) struct Coaming;

/// Anchor the render frame on the round's locale (rl#334/rl#354): world-frame f32
/// coordinates quantize at ~0.5–2 mm out at the rl#305 corners — boiling speckle
/// in the detail octaves, and per-frame judder of everything near a walking eye —
/// so every rendered Transform is world − this anchor ([`super::RenderOrigin`];
/// [`crab_world::ground::GroundAnchor`] is its f32 shadow, consumed by the
/// terrain/scatter side). The extraction point is the anchor rather than the
/// spawn-frame origin because it is the one locale mark every peer holds
/// host-authoritatively (it ships in the snapshot; `spawn_frame` is each sim's
/// private draw, so a wire-joiner's disagrees with the host's by up to the whole
/// tile) — and it sits within meters of the spawn line. Constant per round, so
/// nothing pops mid-round; a wire-joiner may render a frame or two on its
/// placeholder extraction before the first snapshot lands — one re-anchor,
/// self-correcting at snapshot cadence. The `!=` guards are change-tick hygiene.
pub(super) fn sync_ground_anchor(
    state: NonSend<GameState>,
    mut origin: ResMut<super::RenderOrigin>,
    mut anchor: ResMut<crab_world::ground::GroundAnchor>,
) {
    let extraction = state.client.sim().extraction().pos();
    if origin.0 != extraction {
        origin.0 = extraction;
    }
    let (x, z) = extraction.to_meters();
    let locale = Vec2::new(x, z);
    if anchor.0 != locale {
        anchor.0 = locale;
    }
}

/// The rendered spot `above` meters over the ground under a sim point (one frame since
/// rl#298 stage 5: the world IS the sim in meters, rebased into the render frame,
/// rl#354). Every sim entity stands ON this surface — xz subtracts the origin on the
/// i64 grid (full fixed-point resolution), y samples the terrain at f64 so the eye
/// height cannot stair-step with f32's ~1 mm far-locale quantization; on the flat
/// grids the ground is exactly the old y = 0.
fn place_over(
    pos: Pos,
    above: f32,
    terrain: &crab_world::terrain::Terrain,
    origin: super::RenderOrigin,
) -> Vec3 {
    let (x, z) = pos.rel_meters(origin.0);
    let (ax, az) = pos.to_meters_f64();
    Vec3::new(x, terrain.height_f64(ax, az) as f32 + above, z)
}

/// Extraction beacon height, meters.
const PILLAR_HEIGHT: f32 = 0.73;

fn pickup_mesh(pos: Pos, terrain: &crab_world::terrain::TerrainGrid) -> Mesh {
    let radius = EXTRACT_RADIUS as f32 / UNIT as f32;
    let mut ring = Annulus::new(radius * 0.86, radius)
        .mesh()
        .resolution(128)
        .build();
    let (x, z) = pos.to_meters_f64();
    let floor = terrain.height_f64(x, z);
    let Some(bevy::mesh::VertexAttributeValues::Float32x3(points)) =
        ring.attribute_mut(Mesh::ATTRIBUTE_POSITION)
    else {
        unreachable!()
    };
    for point in points {
        let [dx, dz, _] = *point;
        let y = terrain.height_f64(x + dx as f64, z - dz as f64);
        *point = [dx, (y - floor) as f32 + 0.001, -dz];
    }
    ring.compute_smooth_normals();
    ring
}

pub(super) fn place_extraction_pillar(
    state: NonSend<GameState>,
    terrain: Res<crab_world::terrain::Terrain>,
    origin: Res<super::RenderOrigin>,
    mut meshes: ResMut<Assets<Mesh>>,
    pillar: Single<(&mut Mesh3d, &mut Transform), With<ExtractionPillar>>,
    mut mast: Single<&mut Visibility, With<Mast>>,
    line: Single<(&mut Visibility, &mut Transform), CableFilter>,
) {
    let sim = state.client.sim();
    let ex = sim.extraction();
    let near = sim.player(state.client.me()).is_some_and(|p| {
        let (x, z) = p.pos().rel_meters(ex.pos());
        x.hypot(z) < 0.16
    });
    **mast = if near {
        Visibility::Hidden
    } else {
        Visibility::Inherited
    };
    let (mut visible, mut cable) = line.into_inner();
    *visible = if ex.route == Route::Switchback
        && (ex.line_open(sim.tick()) || sim.outcome() == Outcome::Extracted)
    {
        Visibility::Visible
    } else {
        Visibility::Hidden
    };
    if origin.is_changed() {
        let (mut mesh, mut transform) = pillar.into_inner();
        mesh.0 = meshes.add(pickup_mesh(origin.0, &terrain));
        transform.translation = place_over(origin.0, 0., &terrain, *origin);
        let start = place_over(ex.gate(), 0.36, &terrain, *origin);
        let end = transform.translation + Vec3::Y * 0.09;
        *cable = Transform::from_translation(start.midpoint(end))
            .looking_at(end, Vec3::Y)
            .with_scale(Vec3::new(0.009, 0.009, start.distance(end)));
    }
}

const SNAPPER_RADIUS: f32 = ExtractionPoint::SNAPPER_REACH as f32 / UNIT as f32;

#[derive(Component)]
pub(super) enum Crab {
    Snapper,
    Hatchling,
}

#[derive(Component)]
pub(super) struct Pincer(f32);

pub(super) fn snapper_pose(
    state: NonSend<GameState>,
    terrain: Res<crab_world::terrain::Terrain>,
    origin: Res<super::RenderOrigin>,
    mut bodies: Query<(&Crab, &mut Transform, &mut Visibility)>,
    mut claws: Query<(&Pincer, &mut Transform), Without<Crab>>,
) {
    let sim = state.client.sim();
    let ex = sim.extraction();
    for (crab, mut pose, mut visible) in &mut bodies {
        let target = match crab {
            Crab::Snapper => ex.snapper(),
            Crab::Hatchling if ex.hatchling_saved && sim.outcome() == Outcome::Extracted => {
                Some(ex.behind_pickup(0, -2 * EXTRACT_RADIUS))
            }
            Crab::Hatchling => ex.hatchling(),
        };
        let Some(pos) = target else {
            *visible = Visibility::Hidden;
            continue;
        };
        *visible = Visibility::Inherited;
        pose.translation = place_over(pos, 0., &terrain, *origin);
        pose.rotation = Quat::from_rotation_y(trig_client::turns_to_radians(ex.gate_yaw.into()));
    }
    let Some(pos) = ex.snapper() else { return };
    let alert = sim.players().any(|(_, p)| {
        let (x, z) = p.pos().rel_meters(pos);
        p.alt() == 0 && x.hypot(z) < 6. * SNAPPER_RADIUS
    });
    let phase = (sim.tick() % TICK_HZ) as f32 * std::f32::consts::TAU / TICK_HZ as f32;
    let lift = if alert {
        0.55 + 0.5 * phase.sin()
    } else {
        0.1 * phase.sin()
    };
    for (side, mut claw) in &mut claws {
        claw.rotation = Quat::from_rotation_y(side.0 * lift) * Quat::from_rotation_z(side.0 * lift);
    }
}

fn spawn_snapper(
    commands: &mut Commands,
    meshes: &mut Assets<Mesh>,
    materials: &mut Assets<StandardMaterial>,
) {
    let ball = meshes.add(Sphere::new(1.).mesh().uv(16, 10));
    let coral = materials.add(StandardMaterial {
        base_color: Color::srgb(1., 0.14, 0.035),
        emissive: LinearRgba::new(0.65, 0.035, 0., 1.),
        ..default()
    });
    let honey = materials.add(StandardMaterial {
        base_color: Color::srgb(1., 0.8, 0.05),
        emissive: LinearRgba::new(2., 1., 0.015, 1.),
        ..default()
    });
    let gold = materials.add(Color::srgb(1., 0.8, 0.16));
    let ink = materials.add(Color::srgb(0.035, 0.012, 0.08));
    let oval = |material: &Handle<StandardMaterial>, pos, size| {
        (
            Mesh3d(ball.clone()),
            MeshMaterial3d(material.clone()),
            Transform::from_translation(pos).with_scale(size),
        )
    };
    for (crab, shell, radius) in [
        (Crab::Snapper, coral, SNAPPER_RADIUS),
        (Crab::Hatchling, honey, 0.032),
    ] {
        let guard = matches!(crab, Crab::Snapper);
        commands
            .spawn((
                DespawnOnExit(AppPhase::Playing),
                crab,
                Transform::from_scale(Vec3::splat(radius)),
                Visibility::Hidden,
            ))
            .with_children(|body| {
                body.spawn(oval(&shell, Vec3::Y * 0.28, Vec3::new(0.61, 0.34, 0.49)));
                for s in [-1., 1.] {
                    for z in [-0.23, 0.08, 0.39] {
                        let mut leg = oval(
                            &ink,
                            Vec3::new(s * 0.59, 0.12, z),
                            Vec3::new(0.37, 0.06, 0.08),
                        );
                        leg.2.rotate_z(-s * 0.5);
                        body.spawn(leg);
                    }
                    let eye = Vec3::new(s * 0.23, 0.59, -0.24);
                    body.spawn(oval(&gold, eye, Vec3::splat(0.16)));
                    body.spawn(oval(&ink, eye - Vec3::Z * 0.105, Vec3::splat(0.095)));
                    let mut arm = body.spawn((
                        Transform::from_xyz(s * 0.32, 0.31, -0.39),
                        Visibility::Inherited,
                    ));
                    if guard {
                        arm.insert(Pincer(s));
                    }
                    arm.with_children(|claw| {
                        claw.spawn(oval(&shell, Vec3::X * s * 0.33, Vec3::new(0.32, 0.2, 0.2)));
                        for y in [-1., 1.] {
                            let mut tip = oval(
                                &gold,
                                Vec3::new(s * 0.31, y * 0.14, -0.19),
                                Vec3::new(0.1, 0.08, 0.2),
                            );
                            tip.2.rotate_x(y * 0.23);
                            claw.spawn(tip);
                        }
                    });
                }
            });
    }
}

pub(super) fn spawn_world(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    spawn_snapper(&mut commands, &mut meshes, &mut materials);
    let casing = materials.add(StandardMaterial {
        base_color: Color::srgb(0.045, 0.11, 0.17),
        metallic: 0.42,
        perceptual_roughness: 0.32,
        ..default()
    });
    let beacon = materials.add(StandardMaterial {
        base_color: Color::srgb(0.1, 0.95, 0.3),
        emissive: LinearRgba::new(0.0, 2.2, 0.4, 1.0),
        ..default()
    });
    commands.spawn((
        DespawnOnExit(AppPhase::Playing),
        ReturnLine,
        Mesh3d(meshes.add(Cuboid::default())),
        MeshMaterial3d(beacon.clone()),
        Visibility::Hidden,
        bevy::light::NotShadowCaster,
    ));
    let mut mast = Mesh::from(Cylinder::new(0.5 / 1.8 * PLAYER_HEIGHT, PILLAR_HEIGHT))
        .translated_by(Vec3::Y * (PILLAR_HEIGHT * 0.5));
    mast.merge(
        &Mesh::from(Cone::new(EXTRACT_RADIUS as f32 / UNIT as f32 * 0.85, 0.08))
            .translated_by(Vec3::Y * PILLAR_HEIGHT),
    )
    .unwrap();
    commands
        .spawn((
            DespawnOnExit(AppPhase::Playing),
            ExtractionPillar,
            Mesh3d::default(),
            MeshMaterial3d(beacon.clone()),
        ))
        .with_children(|ring| {
            ring.spawn((
                Mast,
                Visibility::Inherited,
                Mesh3d(meshes.add(mast)),
                MeshMaterial3d(beacon.clone()),
            ))
            .with_children(|post| {
                for (radius, y) in [(0.18, 0.48), (0.14, 0.55), (0.1, 0.62)] {
                    post.spawn((
                        Mesh3d(meshes.add(Torus::new(radius - 0.009, radius + 0.009))),
                        MeshMaterial3d(beacon.clone()),
                        bevy::light::NotShadowCaster,
                        Transform::from_xyz(0., y, 0.),
                    ));
                }
                for (radius, height, y) in [
                    (0.038, 0.055, 0.0275),
                    (0.028, 0.018, 0.075),
                    (0.018, 0.28, 0.24),
                    (0.028, 0.018, 0.405),
                    (0.038, 0.018, 0.44),
                ] {
                    post.spawn((
                        Mesh3d(meshes.add(Cylinder::new(radius, height))),
                        MeshMaterial3d(casing.clone()),
                        Transform::from_xyz(0., y, 0.),
                    ));
                }
            });
        });
    commands.spawn((
        DespawnOnExit(AppPhase::Playing),
        Coaming,
        Mesh3d(meshes.add(coaming_mesh())),
        MeshMaterial3d(materials.add(StandardMaterial {
            unlit: true,
            ..default()
        })),
        bevy::light::NotShadowCaster,
        Visibility::Hidden,
    ));
    spawn_tag(&mut commands, WorldTag::Pickup);
    spawn_tag(&mut commands, WorldTag::Sally);

    commands.spawn((
        DespawnOnExit(AppPhase::Playing),
        Party,
        Node {
            position_type: PositionType::Absolute,
            top: px(6),
            right: px(10),
            max_width: percent(90),
            padding: UiRect::axes(px(10), px(3)),
            ..default()
        },
        BackgroundColor(Color::srgb(0.035, 0.065, 0.105)),
        Text::default(),
        TextFont {
            font_size: FontSize::Px(22.),
            ..default()
        },
    ));

    commands.insert_resource(AvatarAssets {
        mesh: meshes.add(runner_mesh()),
        suit: materials.add(StandardMaterial {
            perceptual_roughness: 0.38,
            ..default()
        }),
    });
}

fn coaming_mesh() -> Mesh {
    use std::f32::consts::FRAC_PI_4;
    let strip = |x, y, width, height, angle, color: [f32; 4], depth: f32| {
        let mut mesh = Mesh::from(Cuboid::new(width, height, 0.015)).transformed_by(
            Transform::from_xyz(x, y, depth - 1.).with_rotation(Quat::from_rotation_z(angle)),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![color; mesh.count_vertices()]);
        mesh
    };
    let metal = [0.012, 0.027, 0.054, 1.];
    let rim = [0.08, 0.17, 0.24, 1.];
    let light = [0.11, 0.81, 1., 1.];
    let amber = [1., 0.55, 0.08, 1.];
    let mut frame = strip(0., -0.438, 0.92, 0.14, 0., metal, 0.);
    let mut detail = |x, y, width, height, angle, color, depth| {
        frame
            .merge(&strip(x, y, width, height, angle, color, depth))
            .unwrap();
    };
    detail(0., -0.368, 0.94, 0.009, 0., rim, 0.007);
    detail(0., -0.374, 0.29, 0.067, 0., rim, 0.009);
    detail(0., -0.374, 0.275, 0.055, 0., metal, 0.01);
    detail(0., -0.37, 0.019, 0.019, FRAC_PI_4, amber, 0.011);
    for side in [-1., 1.] {
        let angle = side * 0.32;
        let rail = -0.305;
        detail(side * 0.163, -0.37, 0.054, 0.067, -side * 0.6, rim, 0.008);
        detail(side * 0.082, -0.37, 0.095, 0.004, 0., light, 0.011);
        detail(
            side * 0.026,
            -0.379,
            0.028,
            0.004,
            side * FRAC_PI_4,
            light,
            0.011,
        );
        detail(side * 0.21, -0.384, 0.04, 0.003, 0., light, 0.009);
        detail(side * 0.66, -0.38, 0.53, 0.15, angle, metal, 0.003);
        detail(side * 0.64, rail, 0.46, 0.012, angle, rim, 0.004);
        detail(side * 0.64, rail - 0.013, 0.40, 0.003, angle, light, 0.005);
        detail(side * 0.43, -0.4, 0.038, 0.084, -angle, rim, 0.008);
        for i in 0..5 {
            let x = i as f32 * 0.034;
            detail(
                side * (0.5 + x),
                -0.376 + x * 0.33,
                0.022,
                0.012,
                angle,
                amber,
                0.006,
            );
            detail(
                side * (0.252 + x * 0.6),
                -0.392,
                0.009,
                0.014,
                -angle,
                rim,
                0.003,
            );
        }
    }
    frame.transformed_by(Transform::from_scale(Vec3::splat(0.012)))
}

#[test]
fn cockpit_rim_leaves_the_flight_path_clear() {
    let mesh = coaming_mesh();
    let tan = (fp_perspective().fov * 0.5).tan();
    let mut visible = false;
    for &[x, y, z] in mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap()
    {
        assert!(-z > FP_NEAR);
        let half = -z * tan;
        assert!(y < -half * 0.53);
        visible |= y > -half && x.abs() < half * 1.6;
    }
    assert!(visible);
}

fn runner_mesh() -> Mesh {
    let ball = Sphere::new(1.).mesh().uv(12, 8);
    let part = |x, y, z, width, height, depth, rgba: [f32; 4]| {
        let mut mesh = ball.clone().transformed_by(
            Transform::from_xyz(x, y, z).with_scale(Vec3::new(width, height, depth) * 0.5),
        );
        mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, vec![rgba; mesh.count_vertices()]);
        mesh
    };
    let cyan = [0.01, 0.82, 1., 1.];
    let navy = [0.015, 0.06, 0.14, 1.];
    let helmet = [1.; 4];
    let mut body = part(0., 0.04, 0., 0.32, 0.46, 0.24, cyan);
    body.merge(&part(0., 0.35, 0., 0.32, 0.30, 0.32, helmet))
        .unwrap();
    body.merge(&part(0., 0.35, 0.09, 0.29, 0.16, 0.19, navy))
        .unwrap();
    body.merge(&part(0., 0.07, -0.11, 0.25, 0.29, 0.14, navy))
        .unwrap();
    body.merge(&part(0., 0.08, -0.155, 0.18, 0.16, 0.07, cyan))
        .unwrap();
    for side in [-1., 1.] {
        body.merge(&part(side * 0.16, 0.35, 0., 0.06, 0.14, 0.14, cyan))
            .unwrap();
        body.merge(&part(side * 0.09, -0.44, 0.06, 0.15, 0.12, 0.21, navy))
            .unwrap();
        body.merge(&part(side * 0.09, -0.29, 0., 0.135, 0.42, 0.16, cyan))
            .unwrap();
        body.merge(&part(side * 0.20, 0.05, 0., 0.11, 0.33, 0.14, helmet))
            .unwrap();
    }
    body.transformed_by(Transform::from_scale(Vec3::splat(PLAYER_HEIGHT)))
}

#[derive(Resource)]
pub(super) struct AvatarAssets {
    mesh: Handle<Mesh>,
    suit: Handle<StandardMaterial>,
}

#[derive(Component)]
pub(super) enum WorldTag {
    Sally,
    Runner(Entity),
    Pickup,
}

fn spawn_tag(commands: &mut Commands, tag: WorldTag) {
    commands.spawn((
        DespawnOnExit(AppPhase::Playing),
        tag,
        Node {
            position_type: PositionType::Absolute,
            padding: UiRect::axes(px(8), px(3)),
            ..default()
        },
        UiTransform::from_translation(Val2::percent(-50., -100.)),
        BackgroundColor(Color::srgb(0.025, 0.055, 0.105)),
        Text::default(),
        TextLayout::no_wrap().with_justify(Justify::Center),
        TextFont {
            font_size: FontSize::Px(22.),
            ..default()
        },
        Visibility::Hidden,
    ));
}

pub(super) fn reconcile_avatars(
    mut commands: Commands,
    origin: Res<super::RenderOrigin>,
    assets: Res<AvatarAssets>,
    state: NonSend<GameState>,
    avatars: Query<(Entity, &PlayerAvatar)>,
    mut party: Single<&mut Text, With<Party>>,
) {
    let sim = state.client.sim();
    let mut changed = party.is_empty();
    let have: std::collections::HashSet<PlayerId> = avatars
        .iter()
        .filter_map(|(entity, avatar)| {
            if sim.player(avatar.0).is_some() {
                Some(avatar.0)
            } else {
                changed = true;
                commands.entity(entity).despawn();
                None
            }
        })
        .collect();
    let local = state.client.me();
    for (id, p) in sim.players() {
        if id == local || have.contains(&id) {
            continue;
        }
        changed = true;
        let avatar = commands
            .spawn((
                DespawnOnExit(AppPhase::Playing),
                Mesh3d(assets.mesh.clone()),
                MeshMaterial3d(assets.suit.clone()),
                Transform::from_translation(world(p.pos(), 0.0, *origin)),
                PlayerAvatar(id),
                Visibility::Visible,
            ))
            .id();
        spawn_tag(&mut commands, WorldTag::Runner(avatar));
    }
    if changed {
        use std::fmt::Write;
        let mut line = String::from("PARTY");
        for (id, _) in sim.players() {
            if id != local {
                write!(line, "   P{}", u16::from(id.0) + 1).unwrap();
            }
        }
        write!(line, "   |   YOU P{}", u16::from(local.0) + 1).unwrap();
        party.0 = line;
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn track_tags(
    mut commands: Commands,
    state: NonSend<GameState>,
    camera: Single<(&Camera, &Transform), With<FpCamera>>,
    scale: Res<UiScale>,
    pillar: Single<&Transform, With<ExtractionPillar>>,
    vehicle: Res<LocalVehicle>,
    sally: Query<&Transform, With<super::sally::SallyRoot>>,
    avatars: Query<(&PlayerAvatar, &Transform, &Visibility), Without<WorldTag>>,
    mut tags: Query<(
        Entity,
        &WorldTag,
        &mut Node,
        &mut Text,
        &mut TextColor,
        &mut Visibility,
    )>,
) {
    let (camera, view) = *camera;
    let sim = state.client.sim();
    let ex = sim.extraction();
    let post_range = |player: net_proto::sim::Player| {
        let (dx, dz) = player.pos().rel_meters(ex.pos());
        let metres = dx.hypot(dz);
        if ex.at_post(player) {
            "IN REACH".to_owned()
        } else if metres < 1. {
            format!("{:.1}cm", metres * 100.)
        } else {
            format!("{metres:.1}m")
        }
    };
    let line = if ex.line_open(sim.tick()) {
        Some((Color::srgb(0.38, 1., 0.76), "LINE OPEN"))
    } else if ex.line_in_flight(sim.tick()) {
        Some((Color::WHITE, "LINE ON WAY"))
    } else {
        None
    };
    let mut occupied = Vec::new();
    for (tag_entity, tag, mut node, mut text, mut tint, mut visible) in &mut tags {
        *visible = Visibility::Hidden;
        let progress;
        let (target, color, title, status) = match tag {
            WorldTag::Sally if ex.route == Route::Switchback => continue,
            WorldTag::Sally => {
                let Ok(root) = sally.single() else { continue };
                (
                    root.translation,
                    Color::srgb(1., 0.39, 0.32),
                    format!("SALLY  {:.1}m", root.translation.distance(view.translation)),
                    "",
                )
            }
            WorldTag::Runner(entity) => {
                let Ok((id, body, visibility)) = avatars.get(*entity) else {
                    commands.entity(tag_entity).despawn();
                    continue;
                };
                if *visibility == Visibility::Hidden || ex.route == Route::Switchback {
                    continue;
                }
                let runner = sim.player(id.0).unwrap();
                let (color, status) = if let Some((color, state)) = line {
                    progress = format!("{state} / POST  {}", post_range(runner));
                    (color, progress.as_str())
                } else if ex.at_post(runner) {
                    (Color::srgb(1., 0.55, 0.35), "AT POST! NEEDS LINE")
                } else if ex.within_line_sprint(runner.pos()) {
                    (Color::srgb(1., 0.69, 0.28), "NEEDS LINE")
                } else {
                    (Color::WHITE, "FAR FROM POST")
                };
                let head = body.transform_point(Vec3::Y * (PLAYER_HEIGHT * 0.5));

                (
                    head,
                    color,
                    format!(
                        "P{} RUNNER  {:.1}m",
                        u16::from(id.0.0) + 1,
                        head.distance(view.translation)
                    ),
                    status,
                )
            }
            WorldTag::Pickup => {
                let runner = sim.player(state.client.me());
                if ex.route == Route::Switchback
                    && (vehicle.kind().is_some() || runner.is_some_and(|p| ex.at_post(p)))
                {
                    continue;
                }
                let distance = if vehicle.kind().is_none()
                    && let Some(player) = runner
                {
                    post_range(player)
                } else {
                    format!("{:.1}m", pillar.translation.distance(view.translation))
                };
                (
                    pillar.translation,
                    Color::srgb(0.38, 1., 0.56),
                    format!("GREEN POST  {distance}"),
                    line.map_or("NEEDS LINE", |(_, status)| status),
                )
            }
        };
        if sim.outcome() != Outcome::Ongoing {
            continue;
        }
        let Some(viewport) = camera.logical_viewport_size() else {
            continue;
        };
        let point = camera
            .world_to_viewport(&GlobalTransform::from(*view), target)
            .ok();
        let relative = view.rotation.inverse() * (target - view.translation);
        let bounds = viewport / scale.0;
        let (mut anchor, direction) = tag_position(bounds, point.map(|p| p / scale.0), relative);
        if matches!(tag, WorldTag::Pickup) && direction.is_empty() {
            anchor.y = bounds.y - 64.;
        }
        let anchor = separate_tags(anchor, bounds.y, &occupied);
        occupied.push(anchor);
        node.left = px(anchor.x);
        node.top = px(anchor.y);
        let mut label = format!("{title}{direction}");
        if !status.is_empty() {
            label.push('\n');
            label.push_str(status);
        }
        if text.0 != label {
            text.0 = label;
            tint.0 = color;
        }
        *visible = Visibility::Visible;
    }
}

fn separate_tags(anchor: Vec2, height: f32, occupied: &[Vec2]) -> Vec2 {
    for i in 0..=(height / 68.) as usize {
        for sign in [1., -1.] {
            let p = anchor + Vec2::Y * (sign * 68. * i as f32);
            if p.y >= 100.
                && p.y <= height - 64.
                && occupied
                    .iter()
                    .all(|other| (p.x - other.x).abs() >= 340. || (p.y - other.y).abs() >= 66.)
            {
                return p;
            }
        }
    }
    anchor
}

fn tag_position(viewport: Vec2, point: Option<Vec2>, relative: Vec3) -> (Vec2, &'static str) {
    let margin = Vec2::new(174., 106.).min(viewport * 0.5);
    let max = viewport - margin;
    let Some(p) = point else {
        let x = if relative.x < 0. { margin.x } else { max.x };
        let side = if relative.z >= 0. {
            if relative.x < 0. {
                "  < BACK"
            } else {
                "  BACK >"
            }
        } else if relative.x < 0. {
            "  <"
        } else {
            "  >"
        };
        return (Vec2::new(x, viewport.y * 0.5), side);
    };
    let direction = if p.x < margin.x {
        "  <"
    } else if p.x > max.x {
        "  >"
    } else if p.y < margin.y {
        "  UP"
    } else if p.y > max.y {
        "  DOWN"
    } else {
        ""
    };
    ((p - Vec2::Y * 9.).clamp(margin, max), direction)
}

#[test]
fn runner_tag_tracks_the_head_then_points_back_after_a_pass() {
    let viewport = Vec2::new(1280., 720.);
    let head = Vec2::new(420., 280.);
    let (anchor, cue) = tag_position(viewport, Some(head), Vec3::NEG_Z);
    assert_eq!(anchor.x, head.x);
    assert!(anchor.y < head.y && cue.is_empty());
    let near_top = separate_tags(Vec2::new(500., 120.), 720., &[Vec2::new(500., 150.)]);
    assert!(near_top.y >= 216.);
    for side in [-1., 1.] {
        let (edge, cue) = tag_position(viewport, None, Vec3::new(side, 0., 1.));
        assert_eq!(cue.trim(), if side < 0. { "< BACK" } else { "BACK >" });
        let second = separate_tags(edge, viewport.y, &[edge]);
        assert!((edge.y - second.y).abs() >= 66.);
        assert!((edge.x - viewport.x / 2.) * side > 0.);
        let outside = Vec2::new(viewport.x * (0.5 + side), head.y);
        let (clamped, cue) = tag_position(viewport, Some(outside), Vec3::NEG_Z);
        assert_eq!(clamped.x, edge.x);
        assert_eq!(cue.trim(), if side < 0. { "<" } else { ">" });
    }
}

fn runner_pose(feet: Vec3, yaw: f32, slide: Option<net_proto::sim::Vel>) -> Transform {
    let (lift, tilt, yaw) = if let Some(v) = slide.filter(|v| v.x != 0 || v.z != 0) {
        (
            0.27,
            -std::f32::consts::FRAC_PI_3,
            heading(Vec3::new(v.x as f32, 0., v.z as f32)),
        )
    } else {
        (0.5, 0., yaw)
    };
    Transform::from_translation(feet + Vec3::Y * (PLAYER_HEIGHT * lift))
        .with_rotation(Quat::from_rotation_y(yaw) * Quat::from_rotation_x(tilt))
}

#[test]
fn suit_stands_at_sim_height_and_slides_feet_first() {
    let mesh = runner_mesh();
    let vertices = mesh
        .attribute(Mesh::ATTRIBUTE_POSITION)
        .unwrap()
        .as_float3()
        .unwrap();
    let feet = Vec3::new(3., 0.45, -2.);
    for sliding in [false, true] {
        let pose = runner_pose(
            feet,
            1.2,
            sliding.then_some(net_proto::sim::Vel {
                x: -42,
                ..default()
            }),
        );
        let points = vertices
            .iter()
            .map(|v| pose.transform_point(Vec3::from(*v)) - feet);
        let sole = points.clone().min_by(|a, b| a.y.total_cmp(&b.y)).unwrap();
        let crown = points.max_by(|a, b| a.y.total_cmp(&b.y)).unwrap();
        assert!(sole.y.abs() < 0.0001, "{sole:?}");
        if sliding {
            assert!((sole - crown).dot(Vec3::NEG_X) > PLAYER_HEIGHT * 0.6);
        } else {
            assert!((crown.y - PLAYER_HEIGHT).abs() < 1e-6);
        }
    }
}

type AvatarXf<'w, 's> = Query<
    'w,
    's,
    (
        &'static PlayerAvatar,
        &'static mut Transform,
        &'static mut Visibility,
    ),
    Without<FpCamera>,
>;
type CamXf<'w, 's> = Query<'w, 's, &'static mut Transform, With<FpCamera>>;

type CoamingXf<'w, 's> = Query<
    'w,
    's,
    (&'static mut Transform, &'static mut Visibility),
    (With<Coaming>, Without<FpCamera>, Without<PlayerAvatar>),
>;

#[allow(clippy::too_many_arguments)]
pub(super) fn apply_transforms(
    state: NonSend<GameState>,
    clock: Res<RenderClock>,
    pitch: Res<CameraPitch>,
    mut yaw: ResMut<CameraYaw>,
    vehicle: Res<LocalVehicle>,
    terrain: Res<crab_world::terrain::Terrain>,
    origin: Res<super::RenderOrigin>,
    remote_crafts: Res<super::remote_vehicles::RemoteVehicle>,
    mut avatars: AvatarXf,
    mut cam_q: CamXf,
    mut coaming: CoamingXf,
    time: Res<Time>,
    // Smoothed eye height (0 = uninitialized): the stand↔slide crouch eases at
    // [`SLIDE_EYE_RATE`] instead of cutting, so the dip reads as a body motion.
    mut eye_h: Local<f32>,
) {
    let sim = state.client.sim();
    let alpha = clock.frac;
    let local = state.client.me();
    // Sim entities stand ON the world surface (rl#281): every lift below is height
    // above the local ground, sampled at the entity's own interpolated spot.
    let place = |pos: Pos, above: f32| place_over(pos, above, &terrain, *origin);

    for (avatar, mut tf, mut vis) in avatars.iter_mut() {
        let Some(now) = sim.player(avatar.0) else {
            unreachable!(
                "avatar for departed player {:?} survived reconcile_avatars",
                avatar.0
            );
        };
        let prev = state.prev.players.get(&avatar.0).copied().unwrap_or(now);
        let pos = lerp_pos(prev.pos(), now.pos(), alpha);
        let yaw = lerp_yaw(prev.yaw(), now.yaw(), alpha);
        let alt = lerp_alt(prev.alt(), now.alt(), alpha);
        *tf = runner_pose(place(pos, alt), yaw, now.sliding().then(|| now.vel()));
        let in_craft = remote_crafts.contains(crab_world::vehicle::PilotId(avatar.0.0));
        let hidden = now.status() == PlayerStatus::Extracted || in_craft;
        *vis = if hidden {
            Visibility::Hidden
        } else {
            Visibility::Visible
        };
    }

    if let Ok(mut cam) = cam_q.single_mut() {
        let cockpit = vehicle.cockpit_sample(clock.tick, alpha);
        if let Some(pose) = cockpit {
            *cam = cockpit_camera(pose, *origin);
        } else if let Some(now) = sim.player(local) {
            let prev = state.prev.players.get(&local).copied().unwrap_or(now);
            let pos = lerp_pos(prev.pos(), now.pos(), alpha);
            let cam_yaw = if now.status() == PlayerStatus::InPlay {
                let sim_yaw = lerp_yaw(prev.yaw(), now.yaw(), alpha);
                yaw.0 = sim_yaw;
                sim_yaw
            } else {
                yaw.0
            };
            // The airborne walker's eye rides its altitude (rl#355) — the plane-exit
            // handoff sails, so the camera sails with it and settles on touchdown.
            let alt = lerp_alt(prev.alt(), now.alt(), alpha);
            // Mid-slide the eye crouches to [`SLIDE_EYE_HEIGHT`] (rl#368), eased so
            // the drop reads as a body motion, not a camera cut.
            let target = if now.sliding() {
                SLIDE_EYE_HEIGHT
            } else {
                EYE_HEIGHT
            };
            if *eye_h == 0.0 {
                *eye_h = target;
            }
            *eye_h += (target - *eye_h) * (1.0 - (-time.delta_secs() * SLIDE_EYE_RATE).exp());
            let eye = place(pos, *eye_h + alt);
            let look_dir = look_direction(cam_yaw, pitch.0);
            *cam = Transform::from_translation(eye).looking_at(eye + look_dir, Vec3::Y);
        }
        clamp_camera_above_terrain(&mut cam, &terrain, *origin);
        for (mut pose, mut visibility) in &mut coaming {
            *pose = *cam;
            *visibility = if cockpit.is_some() {
                Visibility::Visible
            } else {
                Visibility::Hidden
            };
        }
    }
}

/// The eye may never come closer to the surface — sampled at its own xz, exact on
/// both the mesh's and the collider's triangles — than this. Sized from
/// [`fp_perspective`]'s near plane: the near frustum's corners reach ~1.3×near from
/// the eye, so 4×near keeps them out of the sheet even nose-down on a steep slope.
/// Well under the on-foot [`EYE_HEIGHT`], so walking never feels it.
pub(super) const CAM_TERRAIN_CLEARANCE: f32 = 4.0 * FP_NEAR;

/// Floor the camera above the terrain sheet (rl#306). The on-foot eye already rides
/// the surface, but the cockpit flies the craft's raw physics pose: a landed or
/// ground-skimming craft's body center sits within soft-contact penetration of the
/// sheet — cm-scale, comparable to the whole craft at this world's stature — putting
/// the eye and its near frustum under the ground. Translation only; the pilot still
/// looks where the craft points.
pub(super) fn clamp_camera_above_terrain(
    cam: &mut Transform,
    terrain: &crab_world::terrain::TerrainGrid,
    origin: super::RenderOrigin,
) {
    // The camera lives in the render frame; the terrain sampler speaks absolute
    // world meters, so add the origin back — at f64, or the sum re-quantizes at
    // the very ~1 mm the frame exists to avoid (rl#354).
    let (ox, oz) = origin.0.to_meters_f64();
    let floor = terrain.height_f64(cam.translation.x as f64 + ox, cam.translation.z as f64 + oz)
        as f32
        + CAM_TERRAIN_CLEARANCE;
    cam.translation.y = cam.translation.y.max(floor);
}

/// The cockpit eye: the craft's physics pose carried into the render frame. The
/// pose only exists in absolute f32 world meters (rapier), so this subtraction is
/// as precise as physics itself — exact near the origin (Sterbenz).
fn cockpit_camera(pose: Pose, origin: super::RenderOrigin) -> Transform {
    let eye = pose.pos - origin.offset_m();
    let rot = pose.orient;
    Transform::from_translation(eye).looking_at(eye + rot * Vec3::Z, rot * Vec3::Y)
}

/// Interpolated feet-over-surface height in meters (rl#355) — the walker's sim
/// altitude, ready to add to a `place` lift.
pub(super) fn lerp_alt(a: i64, b: i64, alpha: f32) -> f32 {
    (a as f32 + (b - a) as f32 * alpha) / net_proto::sim::UNIT as f32
}

/// Lerp the per-tick DELTA in f32 and add it back on the i64 grid. The absolute
/// coordinate must never pass through f32: at the far locales it is ~1e9 grid
/// units, where f32 quantizes at 64 units (0.64 mm) — a third of a 60 Hz walking
/// step, seen as alternating long/short frame steps (the rl#371 residual jitter).
/// The delta is a few hundred units, exact in f32.
pub(super) fn lerp_pos(a: Pos, b: Pos, alpha: f32) -> Pos {
    Pos {
        x: a.x + ((b.x - a.x) as f32 * alpha).round() as i64,
        z: a.z + ((b.z - a.z) as f32 * alpha).round() as i64,
    }
}

pub(super) fn lerp_yaw(a: i32, b: i32, alpha: f32) -> f32 {
    let ar = trig_client::turns_to_radians(a);
    let br = trig_client::turns_to_radians(b);
    let tau = std::f32::consts::TAU;
    let mut diff = br - ar;
    if diff > tau / 2.0 {
        diff -= tau;
    } else if diff < -tau / 2.0 {
        diff += tau;
    }
    ar + diff * alpha
}

pub(super) fn look_direction(yaw_radians: f32, pitch_radians: f32) -> Vec3 {
    let rot = Quat::from_rotation_y(yaw_radians) * Quat::from_rotation_x(-pitch_radians);
    (rot * Vec3::Z).normalize()
}

/// The yaw [`look_direction`] takes, recovered from a direction.
pub(super) fn heading(dir: Vec3) -> f32 {
    dir.x.atan2(dir.z)
}

/// The FP cameras' perspective: Bevy's stock 0.1 m near plane assumes a 1.8 m human;
/// at the world's ~0.051 m player (rl#256) it would sit nearly two player heights out
/// and clip near geometry (a cockpit), so it scales
/// with stature: the stock plane's fraction of the stock human, ≈ 2.8 mm. The ONE
/// perspective source for the windowed and screenshot FP cameras, so their clips
/// can't drift.
pub(super) fn fp_perspective() -> PerspectiveProjection {
    PerspectiveProjection {
        near: FP_NEAR,
        ..default()
    }
}

/// The FP cameras' near-plane distance — the stock 0.1 m plane's fraction of the
/// stock 1.8 m human, scaled to this world's stature (see [`fp_perspective`]).
const FP_NEAR: f32 = 0.1 / 1.8 * PLAYER_HEIGHT;

pub(super) fn spawn_fp_camera(mut commands: Commands) {
    commands.spawn((
        DespawnOnExit(AppPhase::Playing),
        Camera3d::default(),
        Projection::Perspective(fp_perspective()),
        Camera {
            clear_color: ClearColorConfig::Custom(crab_world::sky::NIGHT_CLEAR),
            ..default()
        },
        Transform::default(),
        FpCamera,
    ));
}

#[cfg(test)]
fn tag_view(local: PlayerId) -> App {
    use bevy::camera::CameraProjection;

    let mut app = App::new();
    super::driver::install_round(app.world_mut(), ClientSim::new(7, &[local], local), None);
    app.init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .add_systems(Startup, spawn_world)
        .init_resource::<UiScale>()
        .add_systems(Update, (reconcile_avatars, track_tags).chain());
    let mut camera = Camera::default();
    camera.computed.clip_from_view = PerspectiveProjection {
        fov: std::f32::consts::FRAC_PI_2,
        aspect_ratio: 1280. / 720.,
        ..fp_perspective()
    }
    .get_clip_from_view();
    camera.computed.target_info = Some(bevy::camera::RenderTargetInfo {
        physical_size: UVec2::new(1280, 720),
        ..default()
    });
    app.world_mut()
        .spawn((FpCamera, camera, Transform::default()));

    app
}

#[test]
fn sally_label_follows_the_root_and_clears_between_poses() {
    use super::sally;
    use net_proto::vehicles::{BonePose, SALLY_BONES, SallyPose};

    let mut app = tag_view(PlayerId(0));
    sally::tests::install_fixture(app.world_mut());
    app.add_systems(Update, sally::render.before(track_tags));
    for (step, sample) in [
        (1, Some(([-3., 0., -4.], "SALLY  5.0m", 370.))),
        (2, Some(([3., 0., -4.], "SALLY  5.0m", 910.))),
        (3, None),
        (4, Some(([-6., 0., 8.], "SALLY  10.0m  < BACK", 174.))),
    ] {
        let pose = sample.map(|(pos, _, _)| {
            let mut poses = Box::new(
                [BonePose {
                    pos: [0.; 3],
                    rot: Quat::IDENTITY.to_array(),
                }; SALLY_BONES],
            );
            poses[0].pos = pos;
            SallyPose {
                spawn_tick: if step < 3 { 0 } else { 3 },
                bones: poses,
            }
        });
        app.world_mut().resource_mut::<RenderClock>().tick = step + 2;
        sally::publish(app.world_mut(), step, pose.as_ref());
        app.update();
        let world = app.world_mut();
        let (_, label, visible, node) = world
            .query::<(&WorldTag, &Text, &Visibility, &Node)>()
            .iter(world)
            .find(|(tag, ..)| matches!(tag, WorldTag::Sally))
            .unwrap();
        if let Some((_, expected, x)) = sample {
            assert_eq!(*visible, Visibility::Visible);
            assert_eq!(label.as_str(), expected);
            assert!(matches!(node.left, Val::Px(left) if (left - x).abs() < 0.1));
        } else {
            assert_eq!(*visible, Visibility::Hidden);
        }
    }
}

#[test]
fn pilot_sees_runner_progress_after_delivery() {
    let pilot = PlayerId(0);
    let runner = PlayerId(1);
    let mut sim = net_proto::sim::Sim::new(7, &[pilot, runner]);
    let mut app = tag_view(pilot);
    app.insert_resource(LocalVehicle::Flying {
        kind: crab_world::vehicle::VehicleKind::Plane,
        poses: default(),
    });
    let plane = super::inbound::inbound_plane(&sim, pilot);
    let mut inputs = BTreeMap::from([
        (pilot, Input::new(0., 0., 0., buttons::DROP_LINE)),
        (runner, Input::default()),
    ]);
    sim.step(&inputs, &BTreeMap::from([(pilot, plane)]));
    let mut check = |sim: &net_proto::sim::Sim, expected: &str| {
        app.world_mut()
            .non_send_mut::<GameState>()
            .client
            .apply_core_snapshot(sim.core_snapshot());
        app.update();
        let world = app.world_mut();
        let (_, label, visibility) = world
            .query::<(&WorldTag, &Text, &Visibility)>()
            .iter(world)
            .find(|(tag, ..)| matches!(tag, WorldTag::Runner(_)))
            .unwrap();
        assert_eq!(*visibility, Visibility::Visible);
        assert!(label.ends_with(expected), "{}", label.0);
    };
    check(&sim, "LINE ON WAY / POST  8.5m");
    inputs.insert(pilot, Input::default());
    let at_post = net_proto::sim::PilotPose {
        pos: sim.extraction().pos(),
        alt: 0,
        vel: default(),
        ..plane
    };
    sim.step(&inputs, &BTreeMap::from([(runner, at_post)]));
    while sim.extraction().line_in_flight(sim.tick()) {
        sim.step(&inputs, &BTreeMap::new());
    }
    check(&sim, "LINE OPEN / POST  IN REACH");
    let mut near = at_post;
    near.pos.x += UNIT / 2;
    sim.step(&inputs, &BTreeMap::from([(runner, near)]));
    sim.step(&inputs, &BTreeMap::new());
    check(&sim, "LINE OPEN / POST  50.0cm");
}

#[test]
fn party_follows_snapshots_through_departure_rejoin_and_retry() {
    use net_proto::sim::Sim;

    let me = PlayerId(0);
    let guest = PlayerId(1);
    let other = PlayerId(255);
    let party_view = |local| {
        let mut app = tag_view(local);
        move |sim: &Sim, expected: &str| {
            app.world_mut()
                .non_send_mut::<GameState>()
                .client
                .apply_core_snapshot(sim.core_snapshot());
            app.update();
            let world = app.world_mut();
            let line = world
                .query_filtered::<&Text, With<Party>>()
                .single(world)
                .unwrap();
            assert_eq!(line.as_str(), expected);
            let mut tags = world.query::<(&WorldTag, &Text, &Visibility)>();
            let mut runners = Vec::new();
            let mut pickups = Vec::new();
            for (tag, label, visibility) in tags.iter(world) {
                if matches!(tag, WorldTag::Sally) {
                    assert_eq!(*visibility, Visibility::Hidden);
                    continue;
                }
                let WorldTag::Runner(entity) = tag else {
                    assert_eq!(*visibility, Visibility::Visible);
                    pickups.push(label.as_str());
                    continue;
                };
                let id = world.get::<PlayerAvatar>(*entity).unwrap().0;
                assert_eq!(*visibility, Visibility::Visible);
                assert!(label.starts_with(&format!("P{} RUNNER", u16::from(id.0) + 1)));
                assert!(label.contains("FAR FROM POST"));
                runners.push(id);
            }
            assert_eq!(pickups.len(), 1);
            assert!(pickups[0].starts_with("GREEN POST"));
            assert_eq!(
                pickups[0].contains("IN REACH"),
                sim.extraction().at_post(sim.player(local).unwrap())
            );
            runners.sort();
            assert_eq!(
                runners,
                sim.players()
                    .map(|(id, _)| id)
                    .filter(|&id| id != local)
                    .collect::<Vec<_>>()
            );
        }
    };
    let mut check = party_view(me);
    let mut sim = Sim::new(7, &[me]);
    check(&sim, "PARTY   |   YOU P1");
    let mut pose = net_proto::sim::PilotPose {
        kind: crab_world::vehicle::VehicleKind::Plane,
        pos: sim.extraction().pos(),
        yaw: 0,
        alt: 0,
        vel: default(),
    };
    pose.pos.x += EXTRACT_RADIUS;
    for (offset, alt) in [(0, 0), (1, 0), (0, 1)] {
        let mut probe = sim.clone();
        let mut craft = pose;
        craft.pos.x += offset;
        craft.alt = alt;
        probe.step(
            &BTreeMap::from([(me, Input::default())]),
            &BTreeMap::from([(me, craft)]),
        );
        check(&probe, "PARTY   |   YOU P1");
    }
    sim.spawn_joining_player(guest);
    check(&sim, "PARTY   P2   |   YOU P1");
    sim.despawn_departed_player(guest);
    check(&sim, "PARTY   |   YOU P1");
    sim.spawn_joining_player(guest);
    check(&sim, "PARTY   P2   |   YOU P1");
    sim.despawn_departed_player(guest);
    sim.spawn_joining_player(other);
    check(&sim, "PARTY   P256   |   YOU P1");
    let inputs = BTreeMap::from([
        (me, Input::new(0., 0., 0., buttons::RESTART)),
        (other, Input::default()),
    ]);
    assert!(sim.step(&inputs, &BTreeMap::new()));
    check(&sim, "PARTY   P256   |   YOU P1");

    sim.spawn_joining_player(guest);
    party_view(guest)(&sim, "PARTY   P1   P256   |   YOU P2");
}

#[test]
fn pickup_rim_follows_the_ground_at_horizontal_catch_radius() {
    let terrain = crab_world::terrain::TerrainGrid::gcr();
    let mut app = App::new();
    app.add_plugins(crab_world::physics::PhysicsWorldPlugin {
        grid: terrain.clone(),
    })
    .init_resource::<Assets<Mesh>>()
    .init_resource::<Assets<StandardMaterial>>()
    .add_systems(Startup, spawn_world)
    .add_systems(Update, place_extraction_pillar);
    let me = PlayerId(0);
    super::driver::install_round(app.world_mut(), ClientSim::new(7, &[me], me), None);
    for (x, z) in [
        (-2760., -1860.),
        (1275., -1350.),
        (-75., -1050.),
        (-1515., -240.),
    ] {
        app.insert_resource(RenderOrigin(Pos::from_meters(x, z)));
        app.update();
        let world = app.world_mut();
        let (handle, transform) = world
            .query_filtered::<(&Mesh3d, &Transform), With<ExtractionPillar>>()
            .single(world)
            .unwrap();
        let mesh = world.resource::<Assets<Mesh>>().get(&handle.0).unwrap();
        let points = mesh
            .attribute(Mesh::ATTRIBUTE_POSITION)
            .unwrap()
            .as_float3()
            .unwrap();
        let (x, z) = (x as f64, z as f64);
        let floor = terrain.height_f64(x, z);
        assert_eq!(transform.translation, Vec3::Y * floor as f32);

        let mut rim = 0;
        for &[dx, y, dz] in points {
            let r = dx.hypot(dz) * UNIT as f32;
            assert!(r <= EXTRACT_RADIUS as f32 + 0.01);
            if r >= EXTRACT_RADIUS as f32 - 0.01 {
                let ground = terrain.height_f64(x + dx as f64, z + dz as f64);
                assert!((floor + y as f64 - ground - 0.001).abs() < 1e-6);
                rim += 1;
            }
        }
        assert!(rim >= 128);
        let mast = world
            .query_filtered::<&Mesh3d, With<Mast>>()
            .single(world)
            .unwrap();
        let mesh = world.resource::<Assets<Mesh>>().get(&mast.0).unwrap();
        assert!(
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
                .unwrap()
                .as_float3()
                .unwrap()
                .iter()
                .any(|p| p[1] >= PILLAR_HEIGHT)
        );
    }
}
