use bevy_rapier3d::rapier::geometry::{ContactData, ContactManifold, ContactManifoldData};
use bevy_rapier3d::rapier::parry::{
    math::{Pose, Vector},
    query::{details::NormalConstraints, *},
    shape::{HeightField, PackedFeatureId, Shape},
};

pub(crate) struct TerrainContacts;

macro_rules! delegate {
    ($name:ident($($arg:ident: $ty:ty),*) -> $out:ty) => {
        fn $name(&self, $($arg:$ty),*) -> Result<$out, Unsupported> {
            DefaultQueryDispatcher.$name($($arg),*)
        }
    };
}

impl QueryDispatcher for TerrainContacts {
    delegate!(intersection_test(p: &Pose, a: &dyn Shape, b: &dyn Shape) -> ShapeIntersection);
    delegate!(distance(p: &Pose, a: &dyn Shape, b: &dyn Shape) -> ShapeDistance);
    delegate!(contact(p: &Pose, a: &dyn Shape, b: &dyn Shape, d: f32) -> Option<Contact>);
    delegate!(closest_points(p: &Pose, a: &dyn Shape, b: &dyn Shape, d: f32) -> ClosestPoints);
    delegate!(cast_shapes(p: &Pose, v: Vector, a: &dyn Shape, b: &dyn Shape, o: ShapeCastOptions) -> Option<ShapeCastHit>);
    delegate!(cast_shapes_nonlinear(
        p: &NonlinearRigidMotion, a: &dyn Shape, q: &NonlinearRigidMotion, b: &dyn Shape,
        start: f32, end: f32, stop: bool) -> Option<ShapeCastHit>);
}

// A plane is exact only if the entire predicted footprint lies on it. At a crease
// or tile boundary Rapier must still clip contacts to individual triangles.
fn plane(
    field: &HeightField,
    at: &Pose,
    hull: &dyn Shape,
    prediction: f32,
) -> Option<(Vector, Vector)> {
    let bounds = hull.compute_aabb(at);
    let (i, j) = field.cell_at_point(bounds.mins - Vector::splat(prediction))?;
    let (end_i, end_j) = field.cell_at_point(bounds.maxs + Vector::splat(prediction))?;
    let dimensions = field.scale();
    let h = |r, c| field.heights()[(r, c)] * dimensions.y;
    let y = h(i, j);
    let dx = h(i, j + 1) - y;
    let dz = h(i + 1, j) - y;
    for r in i..=end_i + 1 {
        for c in j..=end_j + 1 {
            if h(r, c) != y + dx * (c - j) as f32 + dz * (r - i) as f32 {
                return None;
            }
        }
    }
    let w = field.cell_width();
    let d = field.cell_height();
    let origin = Vector::new(
        (j as f32 - field.ncols() as f32 * 0.5) * w,
        y,
        (i as f32 - field.nrows() as f32 * 0.5) * d,
    );
    Some((origin, Vector::new(-dx / w, 1., -dz / d).normalize()))
}

impl PersistentQueryDispatcher<ContactManifoldData, ContactData> for TerrainContacts {
    delegate!(contact_manifold_convex_convex(
        p: &Pose, a: &dyn Shape, b: &dyn Shape,
        n: Option<&dyn NormalConstraints>, m: Option<&dyn NormalConstraints>,
        d: f32, out: &mut ContactManifold) -> ());

    fn contact_manifolds(
        &self,
        p: &Pose,
        a: &dyn Shape,
        b: &dyn Shape,
        prediction: f32,
        out: &mut Vec<ContactManifold>,
        workspace: &mut Option<ContactManifoldsWorkspace>,
    ) -> Result<(), Unsupported> {
        let flipped = b.as_heightfield().is_some();
        let (ground, body, at) = if flipped {
            (b, a, p.inverse())
        } else {
            (a, b, *p)
        };
        if let (Some(field), Some(hull)) = (ground.as_heightfield(), body.as_convex_polyhedron())
            && let Some((origin, normal)) = plane(field, &at, hull, prediction)
        {
            if workspace.take().is_some() {
                out.clear();
            }
            out.resize_with(1, ContactManifold::new);
            let m = &mut out[0];
            let old = std::mem::take(&mut m.points);
            let inward = at.rotation.inverse() * -normal;
            (m.local_n1, m.local_n2) = if flipped {
                (inward, normal)
            } else {
                (normal, inward)
            };
            // Adding millimetre offsets to kilometre coordinates before subtracting loses depth.
            let offset = at.translation - origin;
            for (id, &v) in hull.points().iter().enumerate() {
                let rotated = at.rotation * v;
                let dist = (offset + rotated).dot(normal);
                // A 20 mm prediction includes the far side of a 6 mm foot. Those
                // vertices can displace actual supports in the four-point solve.
                if dist <= prediction.min(0.0015) {
                    m.points.push(TrackedContact::flipped(
                        at.translation + (rotated - normal * dist),
                        v,
                        PackedFeatureId::face(0),
                        PackedFeatureId::vertex(id as u32),
                        dist,
                        flipped,
                    ));
                }
            }
            m.match_contacts(&old);
            return Ok(());
        }
        DefaultQueryDispatcher.contact_manifolds(p, a, b, prediction, out, workspace)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::terrain::TerrainGrid;
    use bevy_rapier3d::prelude::Collider;

    #[test]
    fn hull_first_contacts_track_the_support_vertices_on_a_slope() {
        let grid = TerrainGrid::gcr();
        let ground = grid.collider();
        let normal = Vector::new(-6., 30., -6.).normalize();
        let centre = grid.place(bevy::prelude::Vec2::new(90., -900.), 0.);
        let hull = Collider::convex_hull(&[
            Vector::ZERO,
            Vector::new(0.01, 0.01, 0.),
            Vector::new(-0.01, 0.01, 0.),
            Vector::new(0., 0.01, 0.01),
        ])
        .unwrap();
        let mut contacts = vec![];
        let mut workspace = None;
        for depth in [0.0005, -0.001, -0.003] {
            let rotation = bevy::prelude::Quat::from_xyzw(0., 1., 0., 0.);
            let at = Pose::from_parts(centre - normal * depth, rotation);
            TerrainContacts
                .contact_manifolds(
                    &at.inverse(),
                    &*hull.raw,
                    &*ground.raw,
                    0.02,
                    &mut contacts,
                    &mut workspace,
                )
                .unwrap();
            let m = &contacts[0];
            assert!(m.local_n2.dot(normal) > 0.999);
            assert!((rotation * m.local_n1).dot(-normal) > 0.999);
            if depth < -0.002 {
                assert!(m.points.is_empty());
            } else {
                assert_eq!(m.points.len(), 1);
                let point = &m.points[0];
                assert_eq!(point.local_p1, Vector::ZERO);
                assert!(point.local_p2.distance(centre) < 1e-4);
                assert!((point.dist + depth).abs() < 1e-4);
            }
        }
    }
}
