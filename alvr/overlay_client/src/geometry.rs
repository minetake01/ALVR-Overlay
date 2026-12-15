use alvr_common::{
    Pose,
    glam::{Mat3, Quat, UVec2, Vec2, Vec3},
};
use crate::{
    model::{OverlayAnchor, OverlayShape},
    prefs::OrientationMode,
};

#[derive(Clone, Copy, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
}

impl Ray {
    /// Builds a forward ray from an OpenXR aim pose (forward is `-Z`).
    pub fn from_openxr_pose(pose: Pose) -> Self {
        Self {
            origin: pose.position,
            dir: (pose.orientation * Vec3::NEG_Z).normalize_or_zero(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HitResult {
    pub distance: f32,
    /// Normalized screen UV: `(0, 0)` is top-left, `(1, 1)` is bottom-right.
    pub uv: Vec2,
    pub world_point: Vec3,
}

/// Valid range for ray hits, shared by the quad/plane and cylinder pickers.
const HIT_T_MIN: f32 = 0.02;
const HIT_T_MAX: f32 = 15.0;

/// Expresses a world-space ray in the local frame of `pose`.
fn ray_in_local_frame(ray: Ray, pose: Pose) -> (Vec3, Vec3) {
    let inv_rot = pose.orientation.inverse();
    (
        inv_rot * (ray.origin - pose.position),
        inv_rot * ray.dir,
    )
}

/// Builds the world-space hit result for a local-space hit.
fn hit_from_local(ray: Ray, t: f32, uv: Vec2) -> HitResult {
    HitResult {
        distance: t,
        uv,
        world_point: ray.origin + ray.dir * t,
    }
}

/// Computes `(width_meters, height_meters)` preserving source aspect ratio.
pub fn panel_size_meters(width_meters: f32, source_resolution: UVec2) -> Vec2 {
    let aspect = if source_resolution.x > 0 && source_resolution.y > 0 {
        source_resolution.y as f32 / source_resolution.x as f32
    } else {
        9.0 / 16.0
    };
    Vec2::new(width_meters.max(0.1), (width_meters * aspect).max(0.06))
}

/// Resolves a panel's screen-center pose in `STAGE` space (screen faces `+Z` in local space).
pub fn resolve_panel_world_pose(
    anchor: OverlayAnchor,
    local_pose: Pose,
    head_pose: Pose,
    left_wrist: Option<Pose>,
    right_wrist: Option<Pose>,
) -> Option<Pose> {
    let parent = match anchor {
        OverlayAnchor::World => return Some(local_pose),
        OverlayAnchor::Head => head_pose,
        OverlayAnchor::LeftWrist => left_wrist?,
        OverlayAnchor::RightWrist => right_wrist?,
    };

    Some(Pose {
        orientation: (parent.orientation * local_pose.orientation).normalize(),
        position: parent.position + parent.orientation * local_pose.position,
    })
}

/// Computes the OpenXR `XrCompositionLayerCylinderKHR` center pose from a screen-center pose.
///
/// OpenXR places the cylindrical arc centered around `-Z` at distance `radius` from the layer pose.
/// Shifting the layer pose forward along `+Z` by `radius` keeps the screen center stationary when
/// switching between `Quad` and `Cylinder`.
pub fn cylinder_layer_pose(screen_center_pose: Pose, radius: f32) -> Pose {
    Pose {
        orientation: screen_center_pose.orientation,
        position: screen_center_pose.position
            + screen_center_pose.orientation * Vec3::new(0.0, 0.0, radius),
    }
}

/// Minimum horizontal arc angle (radians) for a curved panel; below this it snaps to flat `Quad`.
pub const CYLINDER_MIN_ANGLE_RAD: f32 = 0.08;
/// Comfortable default horizontal arc angle (~32°).
pub const CYLINDER_DEFAULT_ANGLE_RAD: f32 = 0.56;
/// Maximum horizontal arc angle (~70°) to prevent excessive wrap-around distortion.
pub const CYLINDER_MAX_ANGLE_RAD: f32 = 1.22;

/// Computes the cylinder radius (meters) for a panel of `width_meters` and `central_angle` (rad),
/// keeping visual curvature consistent regardless of panel width.
pub fn cylinder_radius(width_meters: f32, central_angle: f32) -> f32 {
    let angle = central_angle.clamp(CYLINDER_MIN_ANGLE_RAD, CYLINDER_MAX_ANGLE_RAD);
    (width_meters.max(0.1) / angle).max(0.25)
}

/// Computes the maximum forward (`+Z`) protrusion (sagitta) of a cylindrical panel within
/// `[-surface_width_meters / 2, +surface_width_meters / 2]` horizontally around the panel center.
pub fn cylinder_sagitta(
    panel_width_meters: f32,
    central_angle: f32,
    surface_width_meters: f32,
) -> f32 {
    let angle = central_angle.clamp(CYLINDER_MIN_ANGLE_RAD, CYLINDER_MAX_ANGLE_RAD);
    let radius = cylinder_radius(panel_width_meters, angle);
    let half_angle = angle * 0.5;
    let max_x = radius * half_angle.sin();
    let x = (surface_width_meters.max(0.0) * 0.5).min(max_x);
    radius - (radius * radius - x * x).max(0.0).sqrt()
}

/// Shared quad intersection used by both the bounded quad picker and the unbounded plane picker.
///
/// `clamp_to_surface`: when `true` the hit is always returned (even outside the quad) with the
/// world point clamped onto the surface and the (unclamped) UV exposed, which is what slider drags
/// need to keep tracking the pointer. When `false`, out-of-bounds hits are rejected and the UV is
/// clamped to the quad.
fn intersect_ray_quad_impl(
    ray: Ray,
    panel_pose: Pose,
    size_meters: Vec2,
    clamp_to_surface: bool,
) -> Option<HitResult> {
    let (local_origin, local_dir) = ray_in_local_frame(ray, panel_pose);

    if local_dir.z.abs() < 1e-5 {
        return None;
    }

    let t = -local_origin.z / local_dir.z;
    if t <= HIT_T_MIN || t > HIT_T_MAX {
        return None;
    }

    let hit_local = local_origin + local_dir * t;
    let half_w = size_meters.x * 0.5;
    let half_h = size_meters.y * 0.5;
    let inside = hit_local.x.abs() <= half_w && hit_local.y.abs() <= half_h;
    if !clamp_to_surface && !inside {
        return None;
    }

    let u = (hit_local.x / size_meters.x) + 0.5;
    let v = 0.5 - (hit_local.y / size_meters.y);

    let (uv, world_point) = if clamp_to_surface {
        let clamped_local = Vec3::new(
            hit_local.x.clamp(-half_w, half_w),
            hit_local.y.clamp(-half_h, half_h),
            0.0,
        );
        (
            Vec2::new(u, v),
            panel_pose.position + panel_pose.orientation * clamped_local,
        )
    } else {
        (
            Vec2::new(u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)),
            ray.origin + ray.dir * t,
        )
    };

    Some(HitResult {
        distance: t,
        uv,
        world_point,
    })
}

/// Intersects `ray` with the unbounded plane of a quad centered at `panel_pose` (local XY plane).
/// Returns `(distance, unclamped_uv, clamped_world_point)` where `clamped_world_point` stays within
/// the quad bounds for clean laser visuals during slider drags.
pub fn intersect_ray_quad_plane(
    ray: Ray,
    panel_pose: Pose,
    size_meters: Vec2,
) -> Option<HitResult> {
    intersect_ray_quad_impl(ray, panel_pose, size_meters, true)
}

/// Intersects `ray` with a flat quad centered at `panel_pose` (local XY plane, facing `+Z`).
pub fn intersect_ray_quad(ray: Ray, panel_pose: Pose, size_meters: Vec2) -> Option<HitResult> {
    intersect_ray_quad_impl(ray, panel_pose, size_meters, false)
}

/// Intersects `ray` with the interior of an OpenXR cylindrical overlay matching `cylinder_layer_pose`.
pub fn intersect_ray_cylinder(
    ray: Ray,
    screen_center_pose: Pose,
    size_meters: Vec2,
    central_angle: f32,
) -> Option<HitResult> {
    let angle = central_angle.clamp(CYLINDER_MIN_ANGLE_RAD, CYLINDER_MAX_ANGLE_RAD);
    let radius = cylinder_radius(size_meters.x, angle);
    let cyl_pose = cylinder_layer_pose(screen_center_pose, radius);
    let (o, d) = ray_in_local_frame(ray, cyl_pose);

    // Solve (o.x + t*d.x)^2 + (o.z + t*d.z)^2 = r^2
    let a = d.x * d.x + d.z * d.z;
    if a < 1e-7 {
        return None;
    }
    let b = 2.0 * (o.x * d.x + o.z * d.z);
    let c = o.x * o.x + o.z * o.z - radius * radius;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }

    let sqrt_disc = disc.sqrt();
    let t_candidates = [(-b - sqrt_disc) / (2.0 * a), (-b + sqrt_disc) / (2.0 * a)];

    let half_angle = angle * 0.5;
    let half_h = size_meters.y * 0.5;

    let mut best: Option<HitResult> = None;
    for t in t_candidates {
        if t <= HIT_T_MIN || t > HIT_T_MAX {
            continue;
        }
        let hit_local = o + d * t;
        if hit_local.y.abs() > half_h {
            continue;
        }
        // Angle measured from -Z toward +X: theta = atan2(x, -z)
        let theta = hit_local.x.atan2(-hit_local.z);
        if theta.abs() > half_angle {
            continue;
        }

        let u = (theta / (2.0 * half_angle)) + 0.5;
        let v = 0.5 - (hit_local.y / size_meters.y);
        let candidate = hit_from_local(
            ray,
            t,
            Vec2::new(u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)),
        );
        if best.is_none_or(|b| candidate.distance < b.distance) {
            best = Some(candidate);
        }
    }

    best
}

pub fn intersect_ray_panel(
    ray: Ray,
    screen_center_pose: Pose,
    size_meters: Vec2,
    shape: OverlayShape,
    supports_cylinder: bool,
) -> Option<HitResult> {
    match shape {
        OverlayShape::Cylinder { central_angle } if supports_cylinder => {
            intersect_ray_cylinder(ray, screen_center_pose, size_meters, central_angle)
        }
        _ => intersect_ray_quad(ray, screen_center_pose, size_meters),
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Returns `0.0` for horizon-leveled orientation and `1.0` for full head-aligned orientation.
fn head_alignment_factor(head_pose: Pose, mode: OrientationMode) -> f32 {
    match mode {
        OrientationMode::Horizon => 0.0,
        OrientationMode::HeadAligned => 1.0,
        OrientationMode::Auto => {
            let head_up = (head_pose.orientation * Vec3::Y).normalize_or_zero();
            // `head_up.y` equals `cos(pitch) * cos(roll)`:
            //   >= 0.92 (~23 deg tilt) -> 0.0 (horizon-leveled)
            //   <= 0.80 (~37 deg tilt) -> 1.0 (full head-aligned, e.g. lying down or reclined)
            1.0 - smoothstep(0.80, 0.92, head_up.y)
        }
    }
}

/// Constructs a right-handed orientation whose `+Z` axis aligns with `z_axis` and whose `+Y` axis
/// aligns as closely as possible with `ref_up`.
pub(crate) fn orientation_from_z_and_up(z_axis: Vec3, ref_up: Vec3, fallback_up: Vec3) -> Quat {
    let z = z_axis.normalize_or_zero();
    if z.length_squared() < 1e-6 {
        return Quat::IDENTITY;
    }
    let mut x = ref_up.cross(z);
    if x.length_squared() < 1e-6 {
        x = fallback_up.cross(z);
        if x.length_squared() < 1e-6 {
            x = Vec3::X.cross(z);
            if x.length_squared() < 1e-6 {
                x = Vec3::Z.cross(z);
            }
        }
    }
    let x = x.normalize();
    let y = z.cross(x).normalize();
    Quat::from_mat3(&Mat3::from_cols(x, y, z)).normalize()
}

/// Computes a comfortable initial world pose in front of the user's head according to `mode`.
pub fn spawn_pose_in_front_of_head(
    head_pose: Pose,
    distance_meters: f32,
    mode: OrientationMode,
) -> Pose {
    let head_ori = head_pose.orientation.normalize();
    let head_forward = (head_ori * Vec3::NEG_Z).normalize_or_zero();
    let head_up = (head_ori * Vec3::Y).normalize_or_zero();
    let align = head_alignment_factor(head_pose, mode);

    if align >= 1.0 {
        return Pose {
            orientation: head_ori,
            position: head_pose.position + head_forward * distance_meters - head_up * 0.05,
        };
    }

    let mut flat_forward = Vec3::new(head_forward.x, 0.0, head_forward.z);
    if flat_forward.length_squared() < 1e-4 {
        flat_forward = Vec3::new(-head_up.x, 0.0, -head_up.z);
    }
    if flat_forward.length_squared() < 1e-4 {
        flat_forward = Vec3::NEG_Z;
    } else {
        flat_forward = flat_forward.normalize();
    }
    let horizon_ori = orientation_from_z_and_up(-flat_forward, Vec3::Y, head_up);

    if align <= 0.0 {
        return Pose {
            orientation: horizon_ori,
            position: head_pose.position
                + flat_forward * distance_meters
                + Vec3::new(0.0, -0.05, 0.0),
        };
    }

    let dir = flat_forward.lerp(head_forward, align).normalize_or_zero();
    let up = Vec3::Y.lerp(head_up, align).normalize_or_zero();
    Pose {
        orientation: horizon_ori.slerp(head_ori, align).normalize(),
        position: head_pose.position + dir * distance_meters - up * 0.05,
    }
}

/// Computes an orientation facing `head_pose` from `panel_pos` without arbitrary pitch limits,
/// using either world up or head up according to `mode`.
pub fn face_viewer(panel_pos: Vec3, head_pose: Pose, mode: OrientationMode) -> Quat {
    let to_viewer = head_pose.position - panel_pos;
    if to_viewer.length_squared() < 1e-6 {
        return head_pose.orientation.normalize();
    }
    let z_axis = to_viewer.normalize();
    let head_ori = head_pose.orientation.normalize();
    let head_up = (head_ori * Vec3::Y).normalize_or_zero();
    let head_forward = (head_ori * Vec3::NEG_Z).normalize_or_zero();

    let align = head_alignment_factor(head_pose, mode);
    let up_blend = match mode {
        OrientationMode::Horizon => smoothstep(0.92, 0.99, z_axis.y.abs()),
        OrientationMode::Auto => align.max(smoothstep(0.75, 0.92, z_axis.y.abs())),
        OrientationMode::HeadAligned => 1.0,
    };

    let ref_up = if up_blend <= 0.0 {
        Vec3::Y
    } else if up_blend >= 1.0 {
        head_up
    } else {
        let blended = Vec3::Y.lerp(head_up, up_blend);
        if blended.length_squared() < 1e-5 {
            head_up
        } else {
            blended.normalize()
        }
    };

    orientation_from_z_and_up(z_axis, ref_up, head_forward)
}

/// Computes pose + length for a thin billboarded `XrCompositionLayerQuad` laser beam stretching
/// from `origin` to `target` with its front face (+Z) rotated toward `viewer_pos`.
pub fn laser_beam_quad_pose(origin: Vec3, target: Vec3, viewer_pos: Vec3) -> Option<(Pose, f32)> {
    let delta = target - origin;
    let length = delta.length();
    if length < 0.02 {
        return None;
    }
    let midpoint = (origin + target) * 0.5;
    // Quad height (+Y) aligns along the beam axis; +Z faces the viewer around the beam axis.
    let y_axis = delta / length;
    let to_viewer = (viewer_pos - midpoint).normalize_or_zero();
    let mut x_axis = y_axis.cross(to_viewer);
    if x_axis.length_squared() < 1e-5 {
        x_axis = y_axis.cross(Vec3::X);
        if x_axis.length_squared() < 1e-5 {
            x_axis = y_axis.cross(Vec3::Z);
        }
    }
    let x_axis = x_axis.normalize();
    let z_axis = x_axis.cross(y_axis).normalize();
    let rot = Quat::from_mat3(&alvr_common::glam::Mat3::from_cols(x_axis, y_axis, z_axis));
    Some((
        Pose {
            orientation: rot.normalize(),
            position: midpoint,
        },
        length,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ray_hits_quad_center_and_corners() {
        let panel = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.5, -1.5),
        };
        let size = Vec2::new(1.6, 0.9);

        // Straight ahead from origin at y=1.5 hits exact center (0.5, 0.5)
        let center_ray = Ray {
            origin: Vec3::new(0.0, 1.5, 0.0),
            dir: Vec3::NEG_Z,
        };
        let hit = intersect_ray_quad(center_ray, panel, size).unwrap();
        assert!((hit.distance - 1.5).abs() < 1e-4);
        assert!((hit.uv.x - 0.5).abs() < 1e-4);
        assert!((hit.uv.y - 0.5).abs() < 1e-4);

        // Top-left corner: x = -0.8, y = 1.5 + 0.45 = 1.95 -> uv = (0, 0)
        let tl_ray = Ray {
            origin: Vec3::new(0.0, 1.5, 0.0),
            dir: (Vec3::new(-0.79, 0.44, -1.5)).normalize(),
        };
        let tl_hit = intersect_ray_quad(tl_ray, panel, size).unwrap();
        assert!(tl_hit.uv.x < 0.02);
        assert!(tl_hit.uv.y < 0.02);

        // Miss outside bounds
        let miss_ray = Ray {
            origin: Vec3::new(0.0, 1.5, 0.0),
            dir: Vec3::new(2.0, 0.0, -1.5).normalize(),
        };
        assert!(intersect_ray_quad(miss_ray, panel, size).is_none());
    }

    #[test]
    fn ray_hits_cylinder_interior_preserving_center_and_uv() {
        let panel = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.5, -1.5),
        };
        let size = Vec2::new(1.6, 0.9);
        let central_angle = 1.6 / 1.5; // radius = 1.5 m

        // Center ray hits exact screen center at z = -1.5
        let center_ray = Ray {
            origin: Vec3::new(0.0, 1.5, 0.0),
            dir: Vec3::NEG_Z,
        };
        let hit = intersect_ray_cylinder(center_ray, panel, size, central_angle).unwrap();
        assert!((hit.distance - 1.5).abs() < 1e-3);
        assert!((hit.uv.x - 0.5).abs() < 1e-3);
        assert!((hit.uv.y - 0.5).abs() < 1e-3);

        // Right-side ray hits u > 0.5
        let right_ray = Ray {
            origin: Vec3::new(0.0, 1.5, 0.0),
            dir: Vec3::new(0.4, 0.0, -1.0).normalize(),
        };
        let right_hit = intersect_ray_cylinder(right_ray, panel, size, central_angle).unwrap();
        assert!(right_hit.uv.x > 0.7 && right_hit.uv.x < 1.0);
        assert!((right_hit.uv.y - 0.5).abs() < 1e-3);
    }

    #[test]
    fn quad_plane_and_bounded_quad_agree_inside_and_differ_only_outside() {
        let panel = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.5, -1.5),
        };
        let size = Vec2::new(1.6, 0.9);

        let inside_ray = Ray {
            origin: Vec3::new(0.1, 1.6, 0.0),
            dir: Vec3::new(0.05, 0.02, -1.5).normalize(),
        };
        let bounded = intersect_ray_quad(inside_ray, panel, size).unwrap();
        let plane = intersect_ray_quad_plane(inside_ray, panel, size).unwrap();
        assert!((bounded.distance - plane.distance).abs() < 1e-5);
        assert!((bounded.uv - plane.uv).length() < 1e-5);
        assert!((bounded.world_point - plane.world_point).length() < 1e-5);

        // Outside the quad: the bounded picker rejects it, the plane picker clamps the world
        // point onto the surface while preserving the unclamped UV for slider drags.
        let outside_ray = Ray {
            origin: Vec3::new(0.0, 1.5, 0.0),
            dir: Vec3::new(2.0, 0.0, -1.5).normalize(),
        };
        assert!(intersect_ray_quad(outside_ray, panel, size).is_none());
        let plane_out = intersect_ray_quad_plane(outside_ray, panel, size).unwrap();
        assert!(plane_out.uv.x > 1.0, "UV stays unclamped for drag tracking");
        assert!((plane_out.world_point.x - 0.8).abs() < 1e-4, "world point clamps to edge");
    }

    #[test]
    fn orientation_auto_stays_level_upright_and_follows_head_when_lying_down() {
        let head_pos = Vec3::new(0.0, 1.6, 0.0);

        // 1. Slight 12 deg roll while upright -> Auto stays horizon-leveled
        let upright_tilted = Pose {
            orientation: Quat::from_rotation_z(12f32.to_radians()),
            position: head_pos,
        };
        let spawned_upright =
            spawn_pose_in_front_of_head(upright_tilted, 1.35, OrientationMode::Auto);
        let up_upright = spawned_upright.orientation * Vec3::Y;
        assert!(
            (up_upright - Vec3::Y).length() < 1e-4,
            "Auto should remain horizon-leveled for small upright head tilt, got {up_upright:?}"
        );

        // HeadAligned follows even the small 12 deg roll
        let spawned_head =
            spawn_pose_in_front_of_head(upright_tilted, 1.35, OrientationMode::HeadAligned);
        let expected_up = upright_tilted.orientation * Vec3::Y;
        assert!((spawned_head.orientation * Vec3::Y - expected_up).length() < 1e-4);

        // 2. Lying on right side (90 deg roll) -> Auto rolls panel to match eyes, Horizon stays vertical
        let lying_side = Pose {
            orientation: Quat::from_rotation_z(-90f32.to_radians()),
            position: Vec3::new(0.0, 0.5, 0.0),
        };
        let side_auto = spawn_pose_in_front_of_head(lying_side, 1.35, OrientationMode::Auto);
        let side_head_up = lying_side.orientation * Vec3::Y;
        assert!((side_auto.orientation * Vec3::Y - side_head_up).length() < 1e-4);
        assert!((side_auto.orientation * Vec3::Z - Vec3::Z).length() < 1e-4);

        let side_horizon = spawn_pose_in_front_of_head(lying_side, 1.35, OrientationMode::Horizon);
        assert!((side_horizon.orientation * Vec3::Y - Vec3::Y).length() < 1e-4);

        // 3. Lying on back looking straight up at ceiling (+90 deg pitch) -> spawns overhead facing down
        let lying_back = Pose {
            orientation: Quat::from_rotation_x(90f32.to_radians()),
            position: Vec3::new(0.0, 0.5, 0.0),
        };
        let ceiling_auto = spawn_pose_in_front_of_head(lying_back, 1.35, OrientationMode::Auto);
        assert!(
            ceiling_auto.position.y > lying_back.position.y + 1.2,
            "expected ceiling panel above head, got {:?}",
            ceiling_auto.position
        );
        let panel_front = ceiling_auto.orientation * Vec3::Z;
        assert!(
            panel_front.dot(Vec3::NEG_Y) > 0.99,
            "ceiling panel +Z should face straight down at user, got {panel_front:?}"
        );

        // face_viewer also faces straight down without a pitch clamp
        let faced = face_viewer(
            lying_back.position + Vec3::new(0.0, 1.35, 0.0),
            lying_back,
            OrientationMode::Auto,
        );
        assert!((faced * Vec3::Z).dot(Vec3::NEG_Y) > 0.99);
        assert!((faced * Vec3::Y).dot(lying_back.orientation * Vec3::Y) > 0.99);
    }
}
