use super::driver::{GameState, LocalVehicle, RenderClock};
use super::input::{CameraPitch, CameraYaw};
use super::pose::Pose;
use super::*;

#[derive(Component)]
pub(super) struct Party;

#[derive(Component)]
pub(super) struct PlayerAvatar(pub(super) PlayerId);

#[derive(Component)]
pub(super) struct FpCamera;

/// The extraction beacon, placed on the ground each frame by
/// [`place_extraction_pillar`].
#[derive(Component)]
pub(super) struct ExtractionPillar;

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

/// Stand the extraction pillar on the ground under its sim point — per frame, like the
/// avatars.
pub(super) fn place_extraction_pillar(
    state: NonSend<GameState>,
    terrain: Res<crab_world::terrain::Terrain>,
    origin: Res<super::RenderOrigin>,
    mut pillars: Query<&mut Transform, With<ExtractionPillar>>,
) {
    let ex = state.client.sim().extraction().pos();
    for mut t in &mut pillars {
        t.translation = place_over(ex, PILLAR_HEIGHT * 0.5, &terrain, *origin);
    }
}

pub(super) fn spawn_world(
    mut commands: Commands,
    origin: Res<super::RenderOrigin>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    state: NonSend<GameState>,
) {
    // Ground and lighting are the world's own dressing (ArenaWorldPlugin, rl#281):
    // the same grid the physics runs on, rendered where it stands (one
    // frame). Nothing world-shaped is spawned here.

    let ex = state.client.sim().extraction().pos();
    commands.spawn((
        DespawnOnExit(AppPhase::Playing),
        ExtractionPillar,
        Mesh3d(meshes.add(Cylinder::new(0.5 / 1.8 * PLAYER_HEIGHT, PILLAR_HEIGHT))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: Color::srgb(0.1, 0.95, 0.3),
            emissive: LinearRgba::new(0.0, 2.2, 0.4, 1.0),
            ..default()
        })),
        Transform::from_translation(world(ex, PILLAR_HEIGHT * 0.5, *origin)),
    ));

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
            unlit: true,
            ..default()
        }),
    });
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
    let cyan = [0.01, 0.75, 1., 1.];
    let navy = [0.015, 0.06, 0.14, 1.];
    let helmet = [1.; 4];
    let mut body = part(0., 0.04, 0., 0.32, 0.46, 0.24, cyan);
    body.merge(&part(0., 0.35, 0., 0.32, 0.30, 0.32, helmet))
        .unwrap();
    body.merge(&part(0., 0.35, 0.09, 0.29, 0.16, 0.19, navy))
        .unwrap();
    for side in [-1., 1.] {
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
pub(super) struct RunnerTag(Entity);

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
        commands.spawn((
            DespawnOnExit(AppPhase::Playing),
            RunnerTag(avatar),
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

pub(super) fn track_runners(
    mut commands: Commands,
    state: NonSend<GameState>,
    camera: Single<(&Camera, &Transform), With<FpCamera>>,
    scale: Res<UiScale>,
    avatars: Query<(&PlayerAvatar, &Transform, &Visibility), Without<RunnerTag>>,
    mut tags: Query<(
        Entity,
        &RunnerTag,
        &mut Node,
        &mut Text,
        &mut TextColor,
        &mut Visibility,
    )>,
) {
    let (camera, view) = *camera;
    let sim = state.client.sim();
    let ex = sim.extraction();
    let mut occupied = Vec::new();
    for (entity, tag, mut node, mut text, mut tint, mut visible) in &mut tags {
        let Ok((id, body, visibility)) = avatars.get(tag.0) else {
            commands.entity(entity).despawn();
            continue;
        };
        *visible = Visibility::Hidden;
        if *visibility == Visibility::Hidden || sim.outcome() != Outcome::Ongoing {
            continue;
        }
        let Some(viewport) = camera.logical_viewport_size() else {
            continue;
        };
        let runner = sim.player(id.0).unwrap();
        let (color, status) = if ex.line_open(sim.tick()) {
            (Color::srgb(0.38, 1., 0.76), "LINE OPEN")
        } else if ex.line_in_flight(sim.tick()) {
            (Color::WHITE, "LINE ON WAY")
        } else if ex.at_post(runner) {
            (Color::srgb(1., 0.55, 0.35), "AT POST! NEEDS LINE")
        } else if ex.within_line_sprint(runner.pos()) {
            (Color::srgb(1., 0.69, 0.28), "NEEDS LINE")
        } else {
            (Color::WHITE, "FAR FROM POST")
        };
        let head = body.transform_point(Vec3::Y * (PLAYER_HEIGHT * 0.5));
        let point = camera
            .world_to_viewport(&GlobalTransform::from(*view), head)
            .ok();
        let relative = view.rotation.inverse() * (head - view.translation);
        let (anchor, direction) =
            tag_position(viewport / scale.0, point.map(|p| p / scale.0), relative);
        let anchor = separate_tags(anchor, viewport.y / scale.0, &occupied);
        occupied.push(anchor);
        node.left = px(anchor.x);
        node.top = px(anchor.y);
        let distance = relative.length();
        let label = format!(
            "P{} RUNNER  {distance:.1}m{direction}\n{status}",
            u16::from(id.0.0) + 1
        );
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
        if let Some(pose) = vehicle.cockpit_sample(clock.tick, alpha) {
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

#[test]
fn party_follows_snapshots_through_departure_rejoin_and_retry() {
    use net_proto::sim::Sim;

    let me = PlayerId(0);
    let guest = PlayerId(1);
    let other = PlayerId(255);
    let party_view = |local| {
        let mut app = App::new();
        super::driver::install_round(app.world_mut(), ClientSim::new(7, &[local], local), None);
        app.init_resource::<Assets<Mesh>>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_systems(Startup, spawn_world)
            .init_resource::<UiScale>()
            .add_systems(Update, (reconcile_avatars, track_runners).chain());
        let mut camera = Camera::default();
        camera.computed.target_info = Some(bevy::camera::RenderTargetInfo {
            physical_size: UVec2::new(1280, 720),
            ..default()
        });
        app.world_mut()
            .spawn((FpCamera, camera, Transform::default()));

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
            let mut tags = world.query::<(&RunnerTag, &Text, &Visibility)>();
            let mut runners = Vec::new();
            for (tag, label, visibility) in tags.iter(world) {
                let id = world.get::<PlayerAvatar>(tag.0).unwrap().0;
                assert_eq!(*visibility, Visibility::Visible);
                assert!(label.starts_with(&format!("P{} RUNNER", u16::from(id.0) + 1)));
                assert!(label.contains("FAR FROM POST"));
                runners.push(id);
            }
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
