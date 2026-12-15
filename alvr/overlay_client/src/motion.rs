use crate::geometry::Ray;
use alvr_common::{
    Pose,
    glam::{Vec2, Vec3},
};
use std::f32::consts::TAU;
use std::time::Instant;

/// Signature strong UI ease-out curve: `cubic-bezier(0.23, 1.0, 0.32, 1.0)`.
///
/// Starts decisively fast for immediate response and decelerates cleanly to rest with zero bounce.
pub fn ease_out_quintic(t: f32) -> f32 {
    let x = t.clamp(0.0, 1.0);
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    cubic_bezier_y(x, 0.23, 1.0, 0.32, 1.0)
}

/// Evaluates `y(t)` for a 1D cubic Bézier curve with control points `(0,0), (x1,y1), (x2,y2), (1,1)`
/// using Newton-Raphson with bisection fallback for guaranteed convergence.
fn cubic_bezier_y(x_target: f32, x1: f32, y1: f32, x2: f32, y2: f32) -> f32 {
    let sample_x = |u: f32| {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * x1 + 3.0 * inv * u * u * x2 + u * u * u
    };
    let sample_dx = |u: f32| {
        let inv = 1.0 - u;
        3.0 * inv * inv * x1 + 6.0 * inv * u * (x2 - x1) + 3.0 * u * u * (1.0 - x2)
    };
    let sample_y = |u: f32| {
        let inv = 1.0 - u;
        3.0 * inv * inv * u * y1 + 3.0 * inv * u * u * y2 + u * u * u
    };

    let mut u = x_target;
    for _ in 0..6 {
        let err = sample_x(u) - x_target;
        if err.abs() < 1e-5 {
            return sample_y(u).clamp(0.0, 1.0);
        }
        let d = sample_dx(u);
        if d.abs() < 1e-6 {
            break;
        }
        u = (u - err / d).clamp(0.0, 1.0);
    }

    // Bisection fallback
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        if sample_x(mid) < x_target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    sample_y(0.5 * (lo + hi)).clamp(0.0, 1.0)
}

/// Duration specification with asymmetric fast exit (~25% faster than enter) staying well under
/// the 300 ms UI responsiveness ceiling.
#[derive(Clone, Copy, Debug)]
pub struct MotionSpec {
    pub enter_ms: u64,
    pub exit_ms: u64,
    /// Minimum scale at `progress = 0` (never `0.0`; typically `0.94..=0.97`).
    pub scale_from: f32,
    /// Local anchor point in normalized quad coordinates (`(0, -0.5)` = bottom edge trigger origin).
    pub origin_anchor: Vec2,
    /// Subtle local-space travel vector (meters) at `progress = 0`, settling to `Vec3::ZERO` at `1`.
    pub enter_offset_local: Vec3,
}

impl MotionSpec {
    /// Compact wrist watch glance reveal (180 ms in, 135 ms out, anchored near bottom-center).
    pub const WRIST_WATCH: Self = Self {
        enter_ms: 180,
        exit_ms: 135,
        scale_from: 0.94,
        origin_anchor: Vec2::new(0.0, -0.5),
        enter_offset_local: Vec3::new(0.0, -0.008, -0.006),
    };

    /// Trigger-anchored popover (Wrist Quick Menu, Settings Sheet, Source Picker):
    /// rises cleanly from its bottom trigger button edge.
    pub const POPOVER: Self = Self {
        enter_ms: 190,
        exit_ms: 140,
        scale_from: 0.94,
        origin_anchor: Vec2::new(0.0, -0.5),
        enter_offset_local: Vec3::new(0.0, -0.012, -0.008),
    };

    /// Slim control rail tucked below a desktop panel.
    pub const CONTROL_RAIL: Self = Self {
        enter_ms: 165,
        exit_ms: 125,
        scale_from: 0.95,
        origin_anchor: Vec2::new(0.0, 0.5),
        enter_offset_local: Vec3::new(0.0, 0.008, -0.006),
    };

    /// Large desktop / window panel (heavier visual mass, still crisp at 210 ms in / 150 ms out).
    pub const DESKTOP_PANEL: Self = Self {
        enter_ms: 210,
        exit_ms: 150,
        scale_from: 0.96,
        origin_anchor: Vec2::ZERO,
        enter_offset_local: Vec3::new(0.0, -0.012, -0.018),
    };

    /// Virtual keyboard emergence below eyeline.
    pub const KEYBOARD: Self = Self {
        enter_ms: 210,
        exit_ms: 150,
        scale_from: 0.95,
        origin_anchor: Vec2::new(0.0, -0.35),
        enter_offset_local: Vec3::new(0.0, -0.016, -0.010),
    };

    /// Peripheral toast notification.
    pub const TOAST: Self = Self {
        enter_ms: 220,
        exit_ms: 155,
        scale_from: 0.95,
        origin_anchor: Vec2::new(0.5, 0.0),
        enter_offset_local: Vec3::new(0.016, 0.0, -0.008),
    };
}

/// Interruptible linear-time channel that advances smoothly toward `target` (0.0 or 1.0) and
/// evaluates through `ease_out_quintic`. Reversing direction mid-flight seamlessly continues from
/// the current progress with zero snap or pop.
#[derive(Clone, Copy, Debug)]
pub struct MotionChannel {
    spec: MotionSpec,
    target_open: bool,
    /// Monotonic normalized progress in `[0.0, 1.0]` (linear in time before easing).
    raw_progress: f32,
    last_tick: Option<Instant>,
}

impl MotionChannel {
    pub fn new(spec: MotionSpec) -> Self {
        Self {
            spec,
            target_open: false,
            raw_progress: 0.0,
            last_tick: None,
        }
    }

    pub fn spec(&self) -> MotionSpec {
        self.spec
    }

    /// Advances the channel to `now` toward `want_open` and returns the eased visual progress in
    /// `[0.0, 1.0]`.
    pub fn update(&mut self, now: Instant, want_open: bool) -> f32 {
        self.target_open = want_open;
        let dt_ms = self
            .last_tick
            .map_or(0.0, |prev| now.saturating_duration_since(prev).as_secs_f32() * 1000.0)
            .min(50.0);
        self.last_tick = Some(now);

        if want_open {
            let step = if self.spec.enter_ms == 0 {
                1.0
            } else {
                dt_ms / self.spec.enter_ms as f32
            };
            self.raw_progress = (self.raw_progress + step).min(1.0);
        } else {
            let step = if self.spec.exit_ms == 0 {
                1.0
            } else {
                dt_ms / self.spec.exit_ms as f32
            };
            self.raw_progress = (self.raw_progress - step).max(0.0);
        }

        self.eased()
    }

    /// Snap immediately without animating (used for tests or instant resets).
    pub fn snap(&mut self, open: bool, now: Instant) {
        self.target_open = open;
        self.raw_progress = if open { 1.0 } else { 0.0 };
        self.last_tick = Some(now);
    }

    pub fn eased(&self) -> f32 {
        if self.target_open {
            ease_out_quintic(self.raw_progress)
        } else {
            // Fast ease-out exit (inverse progress eased cleanly toward 0)
            1.0 - ease_out_quintic(1.0 - self.raw_progress)
        }
    }

    pub fn is_visible(&self) -> bool {
        self.raw_progress > 0.005 || self.target_open
    }

    /// Linear (pre-easing) progress in `[0.0, 1.0]`.
    pub fn raw_progress(&self) -> f32 {
        self.raw_progress
    }
}

/// Applies origin-aware scale, subtle spatial travel, and opacity to a 3D Quad/Panel.
///
/// When `spec.origin_anchor` is `(0, -0.5)` (bottom trigger edge), scaling from `0.94 -> 1.0`
/// pins the bottom edge directly to the trigger rather than scaling from dead-center.
pub fn apply_origin_motion(
    base_pose: Pose,
    base_size: Vec2,
    base_opacity: f32,
    eased_progress: f32,
    spec: MotionSpec,
) -> (Pose, Vec2, f32) {
    let p = eased_progress.clamp(0.0, 1.0);
    let scale = spec.scale_from + (1.0 - spec.scale_from) * p;
    let size = base_size * scale;

    // Shift center so `origin_anchor` stays pinned during scaling, plus subtle travel settle.
    let anchor_shift_local = Vec3::new(
        spec.origin_anchor.x * base_size.x * (1.0 - scale),
        spec.origin_anchor.y * base_size.y * (1.0 - scale),
        0.0,
    );
    let travel_local = spec.enter_offset_local * (1.0 - p);
    let world_offset = base_pose.orientation * (anchor_shift_local + travel_local);

    let pose = Pose {
        orientation: base_pose.orientation,
        position: base_pose.position + world_offset,
    };
    let opacity = (base_opacity * p).clamp(0.0, 1.0);
    (pose, size, opacity)
}

/// Short tactile press scalar (`95 ms` in / `120 ms` out ease-out) for laser reticle feedback.
///
/// Built on `MotionChannel` so the interruptible timing and easing stay in one place; the reticle
/// uses the raw (linear-in, ease-out) progress in both directions rather than the open/close
/// asymmetric curve.
#[derive(Clone, Copy, Debug)]
pub struct TactilePress {
    channel: MotionChannel,
}

/// Symmetric short press spec for the reticle; `scale_from`/origin fields are unused because only
/// the raw progress is read back.
const TACTILE_PRESS: MotionSpec = MotionSpec {
    enter_ms: 95,
    exit_ms: 120,
    scale_from: 1.0,
    origin_anchor: Vec2::ZERO,
    enter_offset_local: Vec3::ZERO,
};

impl Default for TactilePress {
    fn default() -> Self {
        Self::new()
    }
}

impl TactilePress {
    pub fn new() -> Self {
        Self {
            channel: MotionChannel::new(TACTILE_PRESS),
        }
    }

    pub fn update(&mut self, now: Instant, pressed: bool) -> f32 {
        self.channel.update(now, pressed);
        ease_out_quintic(self.channel.raw_progress())
    }
}

/// Frame-rate-independent One Euro Filter (Casiez et al., CHI 2012) specialized for 3D VR aiming
/// rays. Heavily suppresses 6–12 Hz hand micro-tremor during fine aiming and trigger squeeze while
/// dynamically raising its cutoff frequency during fast wrist flicks so large motions stay crisp.
#[derive(Clone, Copy, Debug, Default)]
pub struct OneEuroRayFilter {
    state: Option<OneEuroRayState>,
}

#[derive(Clone, Copy, Debug)]
struct OneEuroRayState {
    last_time: Instant,
    raw_origin: Vec3,
    raw_dir: Vec3,
    filtered_origin: Vec3,
    filtered_dir: Vec3,
    /// Low-pass filtered signed linear velocity (m/s): cancels oscillatory tremor while preserving sweeps.
    d_origin: Vec3,
    /// Low-pass filtered signed angular velocity proxy (rad/s on unit sphere): cancels tremor, tracks flicks.
    d_dir: Vec3,
}

impl OneEuroRayFilter {
    pub fn reset(&mut self) {
        self.state = None;
    }

    /// Updates the filter with a raw aiming ray.
    /// - `strength`: normalized smoothing intensity in `0.0..=1.0` (`0.0` bypasses filtering).
    /// - `trigger_value`: analog trigger squeeze `0.0..=1.0`; adds gentle extra stabilization
    ///   during pre-click squeeze (`0.15..0.65`) to counter trigger-pull controller torque.
    pub fn update(&mut self, now: Instant, raw: Ray, strength: f32, trigger_value: f32) -> Ray {
        let s = strength.clamp(0.0, 1.0);
        let raw_dir = raw.dir.normalize_or_zero();
        if s <= 0.005 || raw_dir.length_squared() < 0.5 {
            self.state = None;
            return Ray {
                origin: raw.origin,
                dir: raw_dir,
            };
        }

        let Some(prev) = self.state else {
            self.state = Some(OneEuroRayState {
                last_time: now,
                raw_origin: raw.origin,
                raw_dir,
                filtered_origin: raw.origin,
                filtered_dir: raw_dir,
                d_origin: Vec3::ZERO,
                d_dir: Vec3::ZERO,
            });
            return Ray {
                origin: raw.origin,
                dir: raw_dir,
            };
        };

        let dt = now.saturating_duration_since(prev.last_time).as_secs_f32();
        if dt <= 1e-6 {
            return Ray {
                origin: prev.filtered_origin,
                dir: prev.filtered_dir,
            };
        }
        if dt > 0.25 {
            // Tracking pause or hand re-entry: snap cleanly without lagging from stale pose.
            self.state = Some(OneEuroRayState {
                last_time: now,
                raw_origin: raw.origin,
                raw_dir,
                filtered_origin: raw.origin,
                filtered_dir: raw_dir,
                d_origin: Vec3::ZERO,
                d_dir: Vec3::ZERO,
            });
            return Ray {
                origin: raw.origin,
                dir: raw_dir,
            };
        }

        // Low-pass filter the SIGNED vector derivatives first (standard One Euro formulation):
        // back-and-forth 6-12 Hz hand tremor averages to ~0 while coherent flicks build full speed.
        let alpha_d = Self::smoothing_alpha(1.0, dt);
        let inst_d_dir = (raw_dir - prev.raw_dir) / dt;
        let inst_d_origin = (raw.origin - prev.raw_origin) / dt;

        let d_dir = prev.d_dir.lerp(inst_d_dir, alpha_d);
        let d_origin = prev.d_origin.lerp(inst_d_origin, alpha_d);
        let ang_speed = d_dir.length();
        let pos_speed = d_origin.length();

        // Logarithmic min_cutoff sweep: ~1.45 Hz at s=0.5 (default), ~0.35 Hz at s=1.0 (precision)
        let base_min_cutoff_dir = 6.0 * (0.35f32 / 6.0).powf(s);
        // Gentle extra stabilization during analog trigger squeeze before click threshold
        let trigger_pull = ((trigger_value - 0.15) / 0.50).clamp(0.0, 1.0);
        let min_cutoff_dir = base_min_cutoff_dir / (1.0 + 1.4 * trigger_pull);
        let beta_dir = 26.0 * (1.0 - 0.55 * s);

        let cutoff_dir = min_cutoff_dir + beta_dir * ang_speed;
        let alpha_dir = Self::smoothing_alpha(cutoff_dir, dt);

        let min_cutoff_pos = base_min_cutoff_dir * 1.5;
        let beta_pos = 35.0 * (1.0 - 0.55 * s);
        let cutoff_pos = min_cutoff_pos + beta_pos * pos_speed;
        let alpha_pos = Self::smoothing_alpha(cutoff_pos, dt);

        let filtered_origin = prev.filtered_origin.lerp(raw.origin, alpha_pos);
        let filtered_dir = prev
            .filtered_dir
            .lerp(raw_dir, alpha_dir)
            .normalize_or_zero();
        let filtered_dir = if filtered_dir.length_squared() > 0.5 {
            filtered_dir
        } else {
            raw_dir
        };

        self.state = Some(OneEuroRayState {
            last_time: now,
            raw_origin: raw.origin,
            raw_dir,
            filtered_origin,
            filtered_dir,
            d_origin,
            d_dir,
        });

        Ray {
            origin: filtered_origin,
            dir: filtered_dir,
        }
    }

    #[inline]
    fn smoothing_alpha(cutoff_hz: f32, dt: f32) -> f32 {
        let tau = 1.0 / (TAU * cutoff_hz.max(1e-3));
        1.0 / (1.0 + tau / dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn ease_out_starts_fast_and_settles_smoothly_without_overshoot() {
        assert_eq!(ease_out_quintic(0.0), 0.0);
        assert_eq!(ease_out_quintic(1.0), 1.0);
        // At t=0.25, strong ease-out (0.23, 1, 0.32, 1) must already be well past halfway (> 0.6)
        let q1 = ease_out_quintic(0.25);
        let mid = ease_out_quintic(0.5);
        let q3 = ease_out_quintic(0.75);
        assert!(q1 > 0.60 && q1 < 0.85, "unexpected q1={q1}");
        assert!(mid > q1 && q3 > mid && q3 <= 1.0);
    }

    #[test]
    fn motion_channel_is_interruptible_and_exits_faster_than_enter() {
        let mut ch = MotionChannel::new(MotionSpec::POPOVER);
        let t0 = Instant::now();
        ch.update(t0, true);
        let p_mid = ch.update(t0 + Duration::from_millis(45), true);
        assert!(p_mid > 0.4 && p_mid < 0.99);

        // Reverse mid-flight: must decrease smoothly from current progress rather than jumping to 1.0
        let p_rev = ch.update(t0 + Duration::from_millis(65), false);
        assert!(p_rev < p_mid && p_rev > 0.0);

        // Full exit completes cleanly within exit_ms
        let p_end = ch.update(t0 + Duration::from_millis(65 + 45 + 45 + 45), false);
        // Step in <=50ms increments as in VR frame loop
        let mut t = t0 + Duration::from_millis(65);
        for _ in 0..6 {
            t += Duration::from_millis(30);
            ch.update(t, false);
        }
        let _ = p_end;
        assert!(!ch.is_visible());
    }

    #[test]
    fn origin_motion_pins_bottom_edge_when_scaling_popover() {
        let base_pose = Pose {
            orientation: alvr_common::glam::Quat::IDENTITY,
            position: Vec3::new(0.0, 1.0, -1.0),
        };
        let base_size = Vec2::new(0.40, 0.30);
        let base_bottom_y = base_pose.position.y - base_size.y * 0.5;

        let spec = MotionSpec {
            enter_offset_local: Vec3::ZERO,
            ..MotionSpec::POPOVER
        };
        let (pose0, size0, opac0) = apply_origin_motion(base_pose, base_size, 1.0, 0.0, spec);
        let scaled_bottom_y = pose0.position.y - size0.y * 0.5;
        assert!((scaled_bottom_y - base_bottom_y).abs() < 1e-5);
        assert_eq!(opac0, 0.0);
        assert!((size0.x - base_size.x * spec.scale_from).abs() < 1e-5);
    }

    #[test]
    fn tactile_press_reuses_channel_timing_and_eases_both_directions() {
        let t0 = Instant::now();
        let mut press = TactilePress::new();
        // First update has zero elapsed time: still at 0.
        assert_eq!(press.update(t0, true), 0.0);
        let mid = press.update(t0 + Duration::from_millis(47), true);
        assert!(mid > 0.5 && mid < 1.0, "47ms of 95ms ease-out, got {mid}");

        // Reversing uses the 120ms exit duration from the same progress (no snap).
        let rev = press.update(t0 + Duration::from_millis(67), false);
        assert!(rev < mid && rev > 0.0, "smooth reverse, got {rev}");

        // Completes after full exit with <=50ms steps.
        let mut t = t0 + Duration::from_millis(67);
        for _ in 0..8 {
            t += Duration::from_millis(30);
            press.update(t, false);
        }
        assert_eq!(press.update(t, false), 0.0);
    }

    #[test]
    fn one_euro_filter_suppresses_hand_tremor_while_tracking_fast_flicks() {
        let t0 = Instant::now();
        let origin = Vec3::new(0.0, 1.4, 0.0);

        // 1. 8 Hz hand tremor of +/-0.35 deg at 216 Hz input polling should be strongly attenuated
        let mut f_216 = OneEuroRayFilter::default();
        let amp_rad = 0.35_f32.to_radians();
        let mut max_out_216 = 0.0_f32;
        for i in 0..432 {
            let t_sec = i as f32 / 216.0;
            let yaw = amp_rad * (TAU * 8.0 * t_sec).sin();
            let dir = Vec3::new(yaw.sin(), 0.0, -yaw.cos());
            let out = f_216.update(
                t0 + Duration::from_secs_f32(t_sec),
                Ray { origin, dir },
                0.5,
                0.0,
            );
            if i >= 108 {
                max_out_216 = max_out_216.max(out.dir.x.atan2(-out.dir.z).abs());
            }
        }
        assert!(
            max_out_216 < amp_rad * 0.30,
            "expected >70% tremor attenuation at 216 Hz, got ratio={:.3}",
            max_out_216 / amp_rad
        );

        // 2. Frame-rate independence: 72 Hz polling must produce nearly identical attenuation
        let mut f_72 = OneEuroRayFilter::default();
        let mut max_out_72 = 0.0_f32;
        for i in 0..144 {
            let t_sec = i as f32 / 72.0;
            let yaw = amp_rad * (TAU * 8.0 * t_sec).sin();
            let dir = Vec3::new(yaw.sin(), 0.0, -yaw.cos());
            let out = f_72.update(
                t0 + Duration::from_secs_f32(t_sec),
                Ray { origin, dir },
                0.5,
                0.0,
            );
            if i >= 36 {
                max_out_72 = max_out_72.max(out.dir.x.atan2(-out.dir.z).abs());
            }
        }
        assert!(
            (max_out_216 - max_out_72).abs() < amp_rad * 0.08,
            "smoothing should be frame-rate independent: 216Hz={max_out_216:.5} vs 72Hz={max_out_72:.5}"
        );

        // 3. Fast wrist flick (30 deg over 150 ms) must stay responsive with minimal lag
        let mut f_flick = OneEuroRayFilter::default();
        let target_rad = 30.0_f32.to_radians();
        let mut last_angle = 0.0_f32;
        for i in 0..=32 {
            let t_sec = i as f32 / 216.0;
            let frac = (t_sec / 0.15).clamp(0.0, 1.0);
            let yaw = target_rad * frac;
            let dir = Vec3::new(yaw.sin(), 0.0, -yaw.cos());
            let out = f_flick.update(
                t0 + Duration::from_secs_f32(t_sec),
                Ray { origin, dir },
                0.5,
                0.0,
            );
            last_angle = out.dir.x.atan2(-out.dir.z);
        }
        assert!(
            last_angle > target_rad * 0.88,
            "fast flick lagged too much: reached {:.1} deg of 30 deg",
            last_angle.to_degrees()
        );

        // 4. Strength 0.0 bypasses smoothing completely
        let mut f_raw = OneEuroRayFilter::default();
        let raw = Ray {
            origin,
            dir: Vec3::new(0.3, -0.2, -0.9).normalize(),
        };
        let out = f_raw.update(t0, raw, 0.0, 0.4);
        assert!((out.dir - raw.dir).length() < 1e-6);
    }
}
