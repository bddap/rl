use bevy_rapier3d::rapier::geometry::{ContactData, ContactManifold, ContactManifoldData};
use bevy_rapier3d::rapier::parry::{
    math::{Pose, Vector},
    query::{details::NormalConstraints, *},
    shape::{HeightField, PackedFeatureId, Shape},
};

pub(crate) struct TerrainContacts;

struct PlaneWorkspace;

impl WorkspaceData for PlaneWorkspace {
    fn as_typed_workspace_data(&self) -> TypedWorkspaceData<'_> {
        TypedWorkspaceData::Custom
    }

    fn clone_dyn(&self) -> Box<dyn WorkspaceData> {
        Box::new(Self)
    }
}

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

// Above a valley means above every supporting plane. A ridge needs
// triangle clipping because extending either face would add solid ground.
fn planes(
    field: &HeightField,
    at: &Pose,
    hull: &dyn Shape,
    prediction: f32,
) -> Option<Vec<(Vector, Vector)>> {
    let bounds = hull.compute_aabb(at);
    let min = bounds.mins - Vector::splat(prediction);
    let max = bounds.maxs + Vector::splat(prediction);
    let (i, j) = field.cell_at_point(min)?;
    let (end_i, end_j) = field.cell_at_point(max)?;
    let w = field.cell_width();
    let d = field.cell_height();
    let x = |c: usize| (c as f32 - field.ncols() as f32 * 0.5) * w;
    let z = |r: usize| (r as f32 - field.nrows() as f32 * 0.5) * d;
    let dimensions = field.scale();
    // Test support in cell units so the long edges don't lose precision.
    let vertex = |r: usize, c: usize| {
        Vector::new(
            (c - j) as f32,
            field.heights()[(r, c)] * dimensions.y,
            (r - i) as f32,
        )
    };
    let mut faces = Vec::new();
    for r in i..=end_i {
        for c in j..=end_j {
            let diagonal = |p: Vector| (p.x - x(c)) / w + (p.z - z(r)) / d;
            let south = vertex(r + 1, c);
            let east = vertex(r, c + 1);
            if diagonal(min) <= 1. {
                faces.push([vertex(r, c), south, east]);
            }
            if diagonal(max) >= 1. {
                faces.push([vertex(r + 1, c + 1), east, south]);
            }
        }
    }
    let mut planes = Vec::new();
    for &[a, b, c] in &faces {
        let n = (b - a).cross(c - a);
        if faces.iter().flatten().any(|&v| (v - a).dot(n) < 0.) {
            return None;
        }
        let origin = Vector::new(x(j), a.dot(n), z(i));
        let normal = Vector::new(n.x / w, 1., n.z / d).normalize();
        if !planes.contains(&(origin, normal)) {
            planes.push((origin, normal));
        }
    }
    Some(planes)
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
            && let Some(planes) = planes(field, &at, hull, prediction)
        {
            let from_triangles = workspace
                .take()
                .is_some_and(|w| !w.0.is::<PlaneWorkspace>());
            if from_triangles {
                out.clear();
            }
            // Rapier uses workspace presence to rebuild graph slots, including
            // on the step that discards the last extra manifold.
            if from_triangles || out.len() > 1 || planes.len() > 1 {
                *workspace = Some(PlaneWorkspace.into());
            }
            out.resize_with(planes.len(), ContactManifold::new);
            for (m, (origin, normal)) in out.iter_mut().zip(planes) {
                let previous = if flipped { m.local_n2 } else { m.local_n1 };
                if previous != normal {
                    // The solver still owns the graph slot in m.data.
                    m.points.clear();
                }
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
            }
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
    fn bank_supports_both_ends_of_a_hull_across_the_change_of_grade() {
        let grid = TerrainGrid::gcr();
        let ground = grid.collider();
        let centre = bevy::prelude::Vec2::new(1275., -1350.);
        let hull = Collider::convex_hull(&[
            Vector::new(-0.012, -0.0016, 0.),
            Vector::new(0.012, 0.002, 0.),
            Vector::new(0., 0.01, -0.005),
            Vector::new(0., 0.01, 0.005),
        ])
        .unwrap();
        let mut contacts: Vec<ContactManifold> = vec![];
        let mut workspace = None;
        for (offset, rises) in [
            (-0.0625, &[4.][..]),
            (0., &[4., 5.][..]),
            (0., &[4., 5.][..]),
            (0.0625, &[5.][..]),
            (0., &[4., 5.][..]),
            (-0.0625, &[4.][..]),
            (-0.0625, &[4.][..]),
        ] {
            let composite = contacts.len() > 1 || rises.len() > 1;
            let previous = contacts.first().map(|m| m.local_n1);
            let at = grid.place(centre + bevy::prelude::Vec2::X * offset, -0.0005);
            TerrainContacts
                .contact_manifolds(
                    &Pose::from_translation(at),
                    &*ground.raw,
                    &*hull.raw,
                    0.002,
                    &mut contacts,
                    &mut workspace,
                )
                .unwrap();
            assert_eq!(contacts.len(), rises.len());
            assert_eq!(workspace.is_some(), composite);
            if let Some(normal) = previous {
                assert_eq!(contacts[0].data.normal, normal);
                let expected = if normal == contacts[0].local_n1 {
                    1.
                } else {
                    0.
                };
                for point in &contacts[0].points {
                    assert_eq!(point.data.impulse, expected);
                }
            }
            contacts[0].data.normal = contacts[0].local_n1;
            for point in &mut contacts[0].points {
                point.data.impulse = 1.;
            }
            for &rise in rises {
                let expected = Vector::new(-rise, 30., 0.).normalize();
                let face = contacts
                    .iter()
                    .find(|m| m.local_n1.abs_diff_eq(expected, 1e-6))
                    .unwrap();
                let deepest = face
                    .points
                    .iter()
                    .map(|p| p.dist)
                    .fold(f32::INFINITY, f32::min);
                assert!((deepest + 0.0005 * expected.y).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn ridge_and_tile_edge_still_need_triangle_clipping() {
        let ridge = Collider::heightfield(
            vec![0., 0., 1., 1., 0., 0.],
            2,
            3,
            Vector::new(60., 1., 30.),
        );
        let field = ridge.raw.as_heightfield().unwrap();
        let hull = Collider::cuboid(0.01, 0.01, 0.01);
        for x in [0., 30.] {
            let at = Pose::from_translation(Vector::new(x, 1., 0.));
            assert!(planes(field, &at, &*hull.raw, 0.002).is_none());
        }
    }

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
            assert_eq!(contacts.len(), 1);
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
