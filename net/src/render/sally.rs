use bevy::{
    asset::io::{
        AssetSourceBuilder,
        memory::{Dir, MemoryAssetReader},
    },
    mesh::skinning::SkinnedMesh,
    prelude::*,
};
use bevy_rapier3d::prelude::RapierMultibodyJointHandle;
use crab_world::{
    eval::{Policy, Servos, Task, model_left},
    policy::Driver,
    sally::Skeleton,
    terrain::Terrain,
};
use net_proto::vehicles::{BonePose, SALLY_BONES, SallyPose};

use super::{
    RenderOrigin,
    driver::{GameState, RenderClock},
    pose::*,
};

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
    tick: usize,
}

struct View {
    spawn_tick: u64,
    skin: Entity,
    joints: Vec<Entity>,
    poses: Box<[PoseWindow; SALLY_BONES]>,
}

pub(super) fn install(app: &mut App, assets: SallyAssets) {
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
        view.skin
    });
    if let Some(body) = body {
        for e in body.bones.into_iter().rev() {
            world.despawn(e);
        }
    }
    if let Some(skin) = skin {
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
    let rotation = Quat::from_rotation_y(yaw);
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
    Servos::wake(&mut commands, &bones);
    world.flush();
    Body {
        spawn_tick: world.non_send::<GameState>().client.sim().tick(),
        bones,
        servos: None,
        left: rotation * model_left(skeleton).expect("validated rig"),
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
        let mut obs = servos.observe(world, skeleton, Task::WalkLeft, body.tick, body.left);
        let p = obs.bones.first().expect("carapace").pose.translation;
        let ground = world.resource::<Terrain>().height(p.x, p.z);
        for b in &mut obs.bones {
            b.pose.translation.y -= ground;
        }
        let mut action = vec![0.; obs.hinges.len()];
        driver.act(&obs, &mut action);
        servos.drive(world, skeleton, &action);
        body.tick += 1;
    });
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
        let actor = Actor::new(&Anatomy::new(&skeleton).unwrap());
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
