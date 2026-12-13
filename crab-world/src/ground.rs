//! The ground's look (bddap/rl#304): a procedural detail layer over the terrain
//! mesh's macro biome tint. All detail is computed in the fragment shader from the
//! ground plane in anchor-relative meters ([`GroundAnchor`], rl#334) — no repeated
//! texture anywhere in the ground path, so there is no tile period to spot at any
//! play scale, and the mesh stays the collider's exact geometry (render matches
//! physics; beauty is shading only).

use bevy::pbr::{ExtendedMaterial, MaterialExtension, MaterialPlugin};
use bevy::prelude::*;
use bevy::render::render_resource::AsBindGroup;
use bevy::shader::ShaderRef;

/// The one ground material: stock PBR (lighting, shadows, fog, vertex biome tint)
/// with the procedural detail fragment on top.
pub type GroundMaterial = ExtendedMaterial<StandardMaterial, GroundDetail>;

/// The terrain mesh carries no UV channel (rl#354 — the ground plane is
/// `world_position.xz`, anchor-relative via the mesh transform), so the shader
/// reading `in.uv` would fail pipeline creation at RUNTIME. Guarded here at
/// build time instead.
#[cfg(test)]
#[test]
fn ground_shader_reads_no_uv() {
    assert!(
        !include_str!("ground.wesl").contains("in.uv"),
        "ground.wesl reads in.uv, which the terrain mesh no longer carries"
    );
}

/// Strength knobs for the shader's layers, one uniform so a taste iteration is a
/// constant tweak, not a shader rewrite.
#[derive(Asset, AsBindGroup, Reflect, Debug, Clone)]
pub struct GroundDetail {
    /// x: meso mottling (tens of m), y: fine on-foot detail, z: detail-normal
    /// strength. w is unused: WebGL2 rejects a uniform binding that is not a
    /// multiple of 16 bytes.
    #[uniform(100)]
    pub strengths: Vec4,
}

impl Default for GroundDetail {
    fn default() -> Self {
        Self {
            strengths: Vec4::new(0.35, 0.45, 0.6, 0.0),
        }
    }
}

impl MaterialExtension for GroundDetail {
    fn fragment_shader() -> ShaderRef {
        ShaderRef::Path(
            bevy::asset::AssetPath::from_path_buf(bevy::asset::embedded_path!("ground.wesl"))
                .with_source("embedded"),
        )
    }
}

/// The render frame's origin on the ground plane, in world METERS xz (rl#334,
/// rl#354): everything rendered is translated by −this, so world-space f32 stays
/// small — hence precise — everywhere play happens. Raw world coordinates at the
/// tile's rl#305 locales are quantized at ~0.5–2 mm, the fine detail octaves' own
/// scale AND a large fraction of the 0.051 m player's per-frame walking step — the
/// former boils the ground detail (rl#334), the latter judders the whole nearby
/// ground while the eye translates (rl#354). The game sets this to the round's
/// extraction point (see `sync_ground_anchor` in net for why not the spawn frame;
/// constant per round, so nothing pops mid-round — a new round is a teleport
/// anyway); anything that never leaves the origin's neighbourhood can leave the
/// zero default (tests).
#[derive(Resource, Default, Debug, Clone, Copy, PartialEq)]
pub struct GroundAnchor(pub Vec2);

/// The terrain's rendered surface — the one mesh [`apply_ground_anchor`] translates
/// into the render frame. Render-only: the ground COLLIDER lives on its own entity,
/// so this transform never moves physics.
#[derive(Component)]
pub struct GroundMesh;

/// Keep every [`GroundMesh`] translated to `−anchor` (its vertices stay absolute;
/// the GPU's `vertex + (−anchor)` is exact where it matters — the sum is small near
/// play, far vertices only carry mm-scale error nobody can see at their distance).
/// Value-compared: a `Transform` change tick re-uploads on every touch, and this
/// may only cost anything on round-locale changes.
pub fn apply_ground_anchor(
    anchor: Res<GroundAnchor>,
    mut ground: Query<&mut Transform, With<GroundMesh>>,
) {
    let target = Vec3::new(-anchor.0.x, 0.0, -anchor.0.y);
    for mut transform in &mut ground {
        if transform.translation != target {
            transform.translation = target;
        }
    }
}

/// Registers [`GroundMaterial`] and its shaders. Added by `ArenaWorldPlugin`, so
/// every rendered surface gets it through the one arena path.
pub struct GroundMaterialPlugin;

impl Plugin for GroundMaterialPlugin {
    fn build(&self, app: &mut App) {
        // Embedded, so a misnamed file is a BUILD error.
        bevy::shader::load_shader_library!(app, "noise.wesl");
        bevy::shader::load_shader_library!(app, "ground_detail.wesl");
        bevy::shader::load_shader_library!(app, "ground.wesl");
        app.add_plugins(MaterialPlugin::<GroundMaterial>::default())
            .init_resource::<GroundAnchor>()
            .add_systems(Update, apply_ground_anchor);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The render-frame rebase end to end (rl#354): an anchor write must translate
    /// the ground mesh entity to −anchor, and a second run at the same anchor must
    /// not touch its transform again.
    #[test]
    fn anchor_moves_the_render_frame_once_per_change() {
        let mut app = App::new();
        app.init_resource::<GroundAnchor>()
            .add_systems(Update, apply_ground_anchor);
        let ground = app
            .world_mut()
            .spawn((GroundMesh, Transform::IDENTITY))
            .id();

        let anchor = Vec2::new(10_000.0, -8_000.0);
        app.world_mut().resource_mut::<GroundAnchor>().0 = anchor;
        app.update();
        assert_eq!(
            app.world().get::<Transform>(ground).unwrap().translation,
            Vec3::new(-10_000.0, 0.0, 8_000.0)
        );

        let changed = |app: &App| {
            app.world()
                .entity(ground)
                .get_change_ticks::<Transform>()
                .unwrap()
                .changed
        };
        let before = changed(&app);
        app.update();
        assert_eq!(
            changed(&app),
            before,
            "steady-state frame re-wrote the ground transform"
        );
    }
}
