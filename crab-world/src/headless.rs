use std::sync::Arc;
use std::time::Duration;

use bevy::ecs::schedule::SingleThreadedExecutor;
use bevy::prelude::*;

use crate::physics::{PHYSICS_DT, PhysicsWorldPlugin, WorldPhysicsPlugin};
use crate::terrain::TerrainGrid;

/// A windowless world on `grid`, stepped one [`PHYSICS_DT`] per `update()`.
pub fn headless_world(grid: Arc<TerrainGrid>) -> App {
    let mut app = App::new();
    app.add_plugins((
        MinimalPlugins,
        TransformPlugin,
        // Removing asset or scene registration changes the simulated trajectories.
        AssetPlugin::default(),
        bevy::scene::ScenePlugin,
    ));
    // Rapier's async collider system reads mesh assets even in a world without meshes.
    #[cfg(feature = "render")]
    app.init_resource::<Assets<Mesh>>();
    app.insert_resource(bevy::time::TimeUpdateStrategy::ManualDuration(
        Duration::from_secs_f32(PHYSICS_DT),
    ));
    app.insert_resource(Time::<Fixed>::from_duration(Duration::from_secs_f32(
        PHYSICS_DT,
    )));
    app.add_plugins(WorldPhysicsPlugin)
        .add_plugins(PhysicsWorldPlugin { grid });
    // Episodes already run in parallel. Dispatching each small system costs more than it saves.
    for (_, schedule) in app.world_mut().resource_mut::<Schedules>().iter_mut() {
        schedule.set_executor(SingleThreadedExecutor::new());
    }
    app
}
