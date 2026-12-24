pub(crate) mod contacts;
pub mod world;

#[cfg(feature = "render")]
pub use world::ArenaWorldPlugin;
pub use world::PhysicsWorldPlugin;

use bevy::prelude::*;
use bevy_rapier3d::math::Vect;
use bevy_rapier3d::plugin::{NoUserData, PhysicsSet, RapierPhysicsPlugin};
use bevy_rapier3d::prelude::TimestepMode;

pub const PHYSICS_HZ: u64 = 64;

pub const PHYSICS_DT: f32 = 1.0 / PHYSICS_HZ as f32;

pub const PHYSICS_GRAVITY: Vect = Vect::new(0.0, -9.81, 0.0);

/// One explicit tick of drag multiplies velocity by `1 − c / (mass · Hz)`.
/// This is the largest coefficient that keeps the direction from reversing.
pub const fn brake_coeff_max(mass: f32) -> f32 {
    mass * PHYSICS_HZ as f32
}

pub struct WorldPhysicsPlugin;

impl bevy::app::Plugin for WorldPhysicsPlugin {
    fn build(&self, app: &mut bevy::app::App) {
        app.insert_resource(TimestepMode::Fixed {
            dt: PHYSICS_DT,
            substeps: crate::sally::SUBSTEPS,
        })
        .add_plugins(RapierPhysicsPlugin::<NoUserData>::default().in_fixed_schedule())
        .add_systems(PostStartup, crate::sally::configure_solver)
        .add_systems(
            FixedUpdate,
            crate::sally::damp_hinges
                .after(PhysicsSet::SyncBackend)
                .before(PhysicsSet::StepSimulation),
        );
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn rapier_default_gravity_is_physics_gravity() {
        assert_eq!(
            bevy_rapier3d::prelude::RapierConfiguration::new(1.0).gravity,
            super::PHYSICS_GRAVITY
        );
    }
}
