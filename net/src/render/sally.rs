use bevy::{
    asset::io::{
        AssetSourceBuilder,
        memory::{Dir, MemoryAssetReader},
    },
    mesh::skinning::SkinnedMesh,
    prelude::*,
};
use bevy_rapier3d::prelude::{RapierMultibodyJointHandle, ReadRapierContext, Sleeping, Velocity};
use crab_world::vehicle::{VEHICLE_HALF, Vehicle, VehicleKind};
use crab_world::{
    eval::{Policy, Servos, Task, model_left},
    policy::Driver,
    sally::Skeleton,
    terrain::Terrain,
};
use net_proto::sim::{SPAWN_SLOT_PITCH, UNIT};
use net_proto::vehicles::{BonePose, SALLY_BONES, SallyPose};

use super::{
    RenderOrigin,
    driver::{GameState, RenderClock},
    pose::*,
};

pub(super) const BANK: f32 = 0.4;

pub struct SallyAssets {
    pub skeleton: Skeleton,
    pub driver: Driver,
    pub glb: Vec<u8>,
}

#[derive(Resource)]
struct Sally {
    skeleton: Skeleton,
    driver: Driver,
    body: Option<Body>,
    view: Option<View>,
}

struct Body {
    spawn_tick: u64,
    bones: Vec<Entity>,
    servos: Option<Servos>,
    left: Vec3,
    gate: Vec3,
    tick: usize,
}

#[derive(Component)]
pub(super) struct SallyRoot;

struct View {
    spawn_tick: u64,
    skin: Entity,
    joints: Vec<Entity>,
    poses: Box<[PoseWindow; SALLY_BONES]>,
}

pub(super) fn install(app: &mut App, assets: SallyAssets) {
    app.add_systems(FixedLast, crossing)
        .add_systems(Update, light_shell);
    let root = Dir::default();
    root.insert_asset(std::path::Path::new("sally.glb"), assets.glb);
    app.register_asset_source(
        "private",
        AssetSourceBuilder::new(move || Box::new(MemoryAssetReader { root: root.clone() })),
    );
    app.insert_resource(Sally {
        skeleton: assets.skeleton,
        driver: assets.driver,
        body: None,
        view: None,
    });
}

pub(super) fn clear(world: &mut World) {
    let Some(mut sally) = world.get_resource_mut::<Sally>() else {
        return;
    };
    let body = sally.body.take();
    // Keep the loaded skin across retries so texture decoding cannot hide the first contact.
    let skin = sally.view.as_mut().map(|view| {
        view.poses.fill(PoseWindow::default());
        (view.skin, view.joints[0])
    });
    if let Some(body) = body {
        for e in body.bones.into_iter().rev() {
            world.despawn(e);
        }
    }
    if let Some((skin, root)) = skin {
        world.entity_mut(root).remove::<SallyRoot>();
        *world.get_mut::<Visibility>(skin).unwrap() = Visibility::Hidden;
    }
}

fn spawn(world: &mut World, skeleton: &Skeleton) -> Body {
    let (pos, yaw) = world
        .non_send::<GameState>()
        .coord
        .server()
        .expect("only the host pumps physics")
        .sim()
        .sally_spawn();
    let (x, z) = pos.to_meters();
    let terrain = world.resource::<Terrain>();
    let left = Quat::from_rotation_y(yaw) * Vec3::X;
    let axis = model_left(skeleton).expect("validated rig");
    let rotation = Quat::from_rotation_y(yaw + axis.z.atan2(axis.x));
    let mut at = Transform::from_xyz(x, 0., z).with_rotation(rotation);
    let mut lift = f32::NEG_INFINITY;
    for (bone, pose) in skeleton.bones.iter().zip(skeleton.rest_poses(at)) {
        for vertex in &bone.hull {
            let p = pose.transform_point(*vertex);
            lift = lift.max(terrain.height(p.x, p.z) - p.y);
        }
    }
    at.translation.y = lift + 0.01;
    let mut commands = world.commands();
    let bones = skeleton.spawn(&mut commands, at);
    for &bone in &bones {
        commands.entity(bone).insert((
            Velocity::zero(),
            Sleeping {
                time_until_sleep: 0.05,
                ..default()
            },
        ));
    }
    world.flush();
    Body {
        spawn_tick: world.non_send::<GameState>().client.sim().tick(),
        bones,
        servos: None,
        left,
        gate: at.translation,
        tick: 0,
    }
}

pub(super) fn drive(world: &mut World) {
    world.try_resource_scope(|world, mut sally: Mut<Sally>| {
        let Sally {
            skeleton,
            driver,
            body,
            ..
        } = &mut *sally;
        let body = body.get_or_insert_with(|| spawn(world, skeleton));
        // Rapier creates the joints one update after their bodies.
        if body.servos.is_none()
            && body
                .bones
                .iter()
                .skip(1)
                .any(|&e| world.get::<RapierMultibodyJointHandle>(e).is_none())
        {
            return;
        }
        let servos = body.servos.get_or_insert_with(|| {
            Servos::attach(world, skeleton, &body.bones).expect("validated joints")
        });
        let sim = world.non_send::<GameState>().coord.server().unwrap().sim();
        // Correcting small shifts of weight with walking strides can roll the shell.
        if sim.extraction().rattled_at().is_none() {
            return;
        }
        let away = sim.extraction().drawing_sally(sim.tick());
        let root = world.get::<Transform>(body.bones[0]).unwrap();
        let offset = (root.translation - body.gate).dot(body.left);
        let target = if away { BANK } else { 0. };
        let task = if offset < target - 0.01 {
            Task::WalkLeft
        } else if offset > target + 0.01 {
            Task::WalkRight
        } else {
            Task::Stand
        };
        if body.tick == 0 {
            for &bone in &body.bones {
                world.entity_mut(bone).insert(Sleeping::disabled());
            }
        }
        let obs = servos.observe(world, skeleton, task, body.tick, body.left);
        let mut action = vec![0.; obs.hinges.len()];
        driver.act(&obs, &mut action);
        servos.drive(world, skeleton, &action);
        body.tick += 1;
    });
}

fn beyond_lane(hull: &[Vec3], pose: &Transform, gate: Vec3, left: Vec3) -> bool {
    let edge = VEHICLE_HALF.x + SPAWN_SLOT_PITCH as f32 / UNIT as f32;
    hull.iter()
        .all(|&p| (pose.transform_point(p) - gate).dot(left) > edge)
}

fn crossing(
    mut state: NonSendMut<GameState>,
    sally: Res<Sally>,
    transforms: Query<&Transform>,
    vehicles: Query<(Entity, &Vehicle)>,
    rapier: ReadRapierContext,
) {
    let Some(body) = &sally.body else { return };
    let server = state.coord.server_mut().unwrap();
    let physics = rapier.single().unwrap();
    let strike = vehicles.iter().any(|(e, v)| {
        v.kind == VehicleKind::Plane
            && physics.contact_pairs_with(e).any(|pair| {
                pair.has_any_active_contact()
                    && [pair.collider1(), pair.collider2()]
                        .into_iter()
                        .flatten()
                        .any(|c| body.bones.contains(&c))
            })
    });
    let clear = body
        .bones
        .iter()
        .zip(&sally.skeleton.bones)
        .all(|(&entity, bone)| {
            let pose = transforms.get(entity).unwrap();
            beyond_lane(&bone.hull, pose, body.gate, body.left)
        });
    server.update_lane(clear, strike);
}

pub(super) fn capture(world: &World) -> Option<SallyPose> {
    let body = world.get_resource::<Sally>()?.body.as_ref()?;
    Some(SallyPose {
        spawn_tick: body.spawn_tick,
        bones: Box::new(std::array::from_fn(|i| {
            let t = world.get::<Transform>(body.bones[i]).expect("live bone");
            BonePose {
                pos: t.translation.to_array(),
                rot: t.rotation.to_array(),
            }
        })),
    })
}

fn light_shell(
    sally: Res<Sally>,
    skins: Query<&MeshMaterial3d<StandardMaterial>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    let Some(view) = &sally.view else { return };
    let Ok(handle) = skins.get(view.skin) else {
        return;
    };
    if let Some(mut shell) = materials.get_mut(&handle.0)
        && shell.emissive == LinearRgba::BLACK
    {
        shell.emissive_texture = shell.base_color_texture.clone();
        shell.emissive = LinearRgba::new(2.6, 0.95, 0.55, 1.);
    }
}

fn skin(world: &mut World) -> View {
    let joints: Vec<_> = (0..SALLY_BONES)
        .map(|_| world.spawn(Transform::default()).id())
        .collect();
    let server = world.resource::<AssetServer>();
    let mesh = Mesh3d(server.load("private://sally.glb#Mesh0/Primitive0"));
    let material =
        MeshMaterial3d::<StandardMaterial>(server.load("private://sally.glb#Material0/std"));
    let binding = SkinnedMesh {
        inverse_bindposes: server.load("private://sally.glb#Skin0/InverseBindMatrices"),
        joints: joints.clone(),
    };
    let skin = world
        .spawn((
            mesh,
            material,
            binding,
            bevy::camera::visibility::NoFrustumCulling,
        ))
        .id();
    View {
        spawn_tick: 0,
        skin,
        joints,
        poses: Box::new([PoseWindow::default(); SALLY_BONES]),
    }
}

pub(super) fn publish(world: &mut World, step: u64, pose: Option<&SallyPose>) {
    let Some(sample) = pose else {
        clear(world);
        return;
    };
    world.try_resource_scope(|world, mut sally: Mut<Sally>| {
        let view = sally.view.get_or_insert_with(|| skin(world));
        if view.poses[0].is_empty() {
            world.entity_mut(view.joints[0]).insert(SallyRoot);
            *world.get_mut::<Visibility>(view.skin).unwrap() = Visibility::Visible;
        }
        view.adopt(step, sample);
    });
}

impl View {
    fn adopt(&mut self, step: u64, pose: &SallyPose) {
        // An unreliable frame can skip the empty reset tick.
        if self.spawn_tick != pose.spawn_tick {
            self.poses.fill(PoseWindow::default());
            self.spawn_tick = pose.spawn_tick;
        }
        for (window, bone) in self.poses.iter_mut().zip(pose.bones.iter()) {
            window.push(
                step,
                Pose {
                    pos: bone.pos.into(),
                    orient: Quat::from_array(bone.rot),
                },
            );
        }
    }
}

pub(super) fn render(world: &mut World) {
    let clock = *world.resource::<RenderClock>();
    let offset = world.resource::<RenderOrigin>().offset_m();
    world.try_resource_scope(|world, sally: Mut<Sally>| {
        let Some(view) = &sally.view else { return };
        for (&e, window) in view.joints.iter().zip(view.poses.iter()) {
            if let Some(pose) = window.sample(clock.tick, clock.frac) {
                *world.get_mut::<Transform>(e).unwrap() =
                    Transform::from_translation(pose.pos - offset).with_rotation(pose.orient);
            }
        }
    });
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn the_last_vertex_of_a_rotated_claw_must_leave_the_flight_path() {
        let gate = Vec3::new(20., 3., 10.);
        let claw = [Vec3::ZERO, Vec3::X * 0.05];
        let pose = |z| {
            Transform::from_translation(gate + Vec3::Z * z)
                .with_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2))
        };
        assert!(!beyond_lane(&claw, &pose(0.21), gate, Vec3::Z));
        assert!(beyond_lane(&claw, &pose(0.22), gate, Vec3::Z));
    }

    pub(in crate::render) fn holding_rest(world: &mut World) -> bool {
        use bevy_rapier3d::prelude::{JointAxis, RapierContextJoints};
        let mut contexts = world.query::<&RapierContextJoints>();
        let joints = &contexts.single(world).unwrap().multibody_joints;
        let body = world.resource::<Sally>().body.as_ref().unwrap();
        body.bones[1..].iter().all(|&bone| {
            let handle = world.get::<RapierMultibodyJointHandle>(bone).unwrap();
            let (rig, index) = joints.get(handle.0).unwrap();
            let motor = rig
                .link(index)
                .unwrap()
                .joint
                .data
                .motor(JointAxis::AngX)
                .unwrap();
            assert!(motor.stiffness > 0.);
            motor.target_pos == 0.
        })
    }

    pub(in crate::render) fn check_crossing(world: &mut World) {
        use bevy::ecs::system::RunSystemOnce;
        use net_proto::sim::Lane;
        let body = world.resource::<Sally>().body.as_ref().unwrap();
        let (bones, gate, left) = (body.bones.clone(), body.gate, body.left);
        for &bone in &bones {
            world.get_mut::<Transform>(bone).unwrap().translation = gate + left * BANK;
        }
        for (distance, lane) in [
            (0., Lane::Blocked),
            (BANK, Lane::Clear),
            (0., Lane::Blocked),
        ] {
            world
                .get_mut::<Transform>(*bones.last().unwrap())
                .unwrap()
                .translation = gate + left * distance;
            world.run_system_once(crossing).unwrap();
            let sim = world.non_send::<GameState>().coord.server().unwrap().sim();
            assert_eq!(sim.core_snapshot().extraction.lane, lane);
        }
    }

    pub(in crate::render) fn install_fixture(world: &mut World) -> Entity {
        use crab_world::{
            policy::{Actor, Anatomy},
            sally::{Bone, Hinge},
        };
        let hull = vec![Vec3::X, Vec3::Y, Vec3::Z, -Vec3::ONE]
            .into_iter()
            .map(|p| p * 0.005)
            .collect::<Vec<_>>();
        let mut bones = vec![Bone {
            name: "root".into(),
            parent: None,
            rest: Transform::IDENTITY,
            hull: hull.clone(),
            density: 1000.,
            hinge: None,
        }];
        for i in 0..SALLY_BONES / 2 {
            for (side, x) in [("L", 0.02), ("R", -0.02)] {
                bones.push(Bone {
                    name: format!("leg{i}.tip.{side}"),
                    parent: Some(0),
                    rest: Transform::from_xyz(x, 0., i as f32 * 0.001),
                    hull: hull.clone(),
                    density: 1000.,
                    hinge: Some(Hinge {
                        axis: Vec3::Z,
                        limits: [-0.5, 0.5],
                    }),
                });
            }
        }
        let skeleton = Skeleton { bones };
        let mut actor = Actor::new(&Anatomy::new(&skeleton).unwrap());
        actor.weights.fill(0.1);
        let driver = Driver::new(&skeleton, actor).unwrap();
        let view = View {
            skin: world.spawn(Visibility::Hidden).id(),
            joints: (0..SALLY_BONES)
                .map(|_| world.spawn(Transform::default()).id())
                .collect(),
            spawn_tick: 0,
            poses: Box::new([PoseWindow::default(); SALLY_BONES]),
        };
        let skin = view.skin;
        world.insert_resource(Sally {
            skeleton,
            driver,
            body: None,
            view: Some(view),
        });
        skin
    }

    #[test]
    fn only_the_loaded_shell_glows_with_its_own_pattern() {
        let mut app = App::new();
        app.init_resource::<Assets<StandardMaterial>>()
            .add_systems(Update, light_shell);
        let skin = install_fixture(app.world_mut());
        let mut materials = app.world_mut().resource_mut::<Assets<StandardMaterial>>();
        let other = materials.add(StandardMaterial::default());
        let shell = materials.add(StandardMaterial {
            base_color_texture: Some(Handle::default()),
            ..default()
        });
        app.world_mut()
            .entity_mut(skin)
            .insert(MeshMaterial3d(shell.clone()));
        app.update();
        let materials = app.world().resource::<Assets<StandardMaterial>>();
        assert_eq!(materials.get(&other).unwrap().emissive, LinearRgba::BLACK);
        let skin = materials.get(&shell).unwrap();
        assert!(skin.emissive.red > 1.);
        assert_eq!(skin.emissive_texture, skin.base_color_texture);
    }

    #[test]
    fn a_missing_retry_frame_cannot_blend_old_and_new_bones() {
        let mut view = View {
            skin: Entity::PLACEHOLDER,
            joints: vec![],
            spawn_tick: 0,
            poses: Box::new([PoseWindow::default(); SALLY_BONES]),
        };
        let mut pose = SallyPose {
            spawn_tick: 0,
            bones: Box::new(
                [BonePose {
                    pos: [0.; 3],
                    rot: [0., 0., 0., 1.],
                }; SALLY_BONES],
            ),
        };
        view.adopt(2, &pose);
        pose.spawn_tick = 2;
        for bone in pose.bones.iter_mut() {
            bone.pos[0] = 1.;
        }
        view.adopt(6, &pose);
        for window in view.poses.iter() {
            assert_eq!(window.sample(3, 0.).unwrap().pos, Vec3::X);
        }
    }
}
