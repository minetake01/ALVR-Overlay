//! Laser and gestures of a bare (controller-free) hand, with the same gestures as VRChat:
//! - Use: pinch thumb and index finger.
//! - Grab: clench the fist.
//! - Use while grabbing: keep middle, ring and little finger clenched and pinch thumb and index.

use crate::input_mask::HandSide;
use alvr_common::{
    Pose,
    glam::{Quat, Vec3},
};
use std::time::{Duration, Instant};

/// OpenXR hand joints (`XrHandJointEXT` order) in stage space.
pub type HandSkeleton = [Pose; 26];

const PALM: usize = 0;
const THUMB_TIP: usize = 5;
const INDEX_PROXIMAL: usize = 7;
/// `(metacarpal, proximal, tip)` joints.
const INDEX: (usize, usize, usize) = (6, 7, 10);
const GRIP_FINGERS: [(usize, usize, usize); 3] = [(11, 12, 15), (16, 17, 20), (21, 22, 25)];

const PINCH_PRESS_M: f32 = 0.022;
const PINCH_RELEASE_M: f32 = 0.032;
/// Thumb-index distance at which the pointer starts being stabilized for the coming pinch.
const PINCH_APPROACH_M: f32 = 0.050;

// Finger openness, see `finger_openness`: ~0.5 in a fist, ~0.9 half closed, above 1.2 relaxed.
const GRAB_PRESS: f32 = 0.70;
const GRAB_RELEASE: f32 = 0.95;
/// No single finger may stay open when a grab starts.
const GRAB_PRESS_MAX_FINGER: f32 = 0.85;
/// In a fist the index tip can touch the thumb too; only an index finger outside the palm pinches.
const PINCH_MIN_INDEX: f32 = 0.80;
const PINCH_KEEP_INDEX: f32 = 0.60;
/// Below this the other fingers may be on their way into a fist, during which the index finger can
/// brush the thumb. Such a pinch has to last a moment, so that grabbing does not click first.
const CLOSING_GRIP: f32 = 1.10;
const CLOSING_PINCH_DELAY: Duration = Duration::from_millis(80);

/// Cosine between the palm normal and the direction to the head. A palm turned to the face is a
/// system or wrist gesture, not pointing.
const PALM_FACING_ENTER: f32 = 0.70;
const PALM_FACING_EXIT: f32 = 0.55;

/// Right shoulder relative to the eyes, in the yaw frame of the torso.
const SHOULDER_OFFSET: Vec3 = Vec3::new(0.17, -0.22, 0.08);
/// Head yaw the torso does not follow, so that looking around does not move the laser.
const TORSO_YAW_SLACK_RAD: f32 = 0.26;

/// Estimates the torso yaw from the head, to locate the shoulders.
#[derive(Clone, Copy, Debug, Default)]
pub struct TorsoYaw(Option<f32>);

impl TorsoYaw {
    pub fn update(&mut self, head: Pose) {
        let forward = head.orientation * Vec3::NEG_Z;
        // Yaw is undefined while looking straight up or down.
        if forward.y.abs() > 0.9 && self.0.is_some() {
            return;
        }
        let head_yaw = f32::atan2(-forward.x, -forward.z);
        let torso = self.0.unwrap_or(head_yaw);
        let delta = (head_yaw - torso + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU)
            - std::f32::consts::PI;
        self.0 = Some(torso + delta - delta.clamp(-TORSO_YAW_SLACK_RAD, TORSO_YAW_SLACK_RAD));
    }

    fn shoulder(&self, head: Pose, side: HandSide) -> Vec3 {
        let mut offset = SHOULDER_OFFSET;
        if side == HandSide::Left {
            offset.x = -offset.x;
        }
        head.position + Quat::from_rotation_y(self.0.unwrap_or(0.0)) * offset
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BareHandInput {
    pub aim_pose: Option<Pose>,
    /// `0.0` = fingers apart, `1.0` = pinched.
    pub pinch_strength: f32,
    pub pinching: bool,
    pub grabbing: bool,
}

/// Gesture state of one hand. Reset it whenever the hand is not tracked.
#[derive(Clone, Copy, Debug, Default)]
pub struct BareHandTracker {
    pinching: bool,
    pinch_since: Option<Instant>,
    grabbing: bool,
    palm_facing_head: bool,
}

impl BareHandTracker {
    pub fn update(
        &mut self,
        now: Instant,
        side: HandSide,
        joints: &HandSkeleton,
        head: Pose,
        torso: &TorsoYaw,
    ) -> BareHandInput {
        let palm = joints[PALM];
        // The palm joint's +Y points out of the back of the hand.
        let facing = (palm.orientation * Vec3::NEG_Y)
            .dot((head.position - palm.position).normalize_or_zero());
        self.palm_facing_head = facing
            > if self.palm_facing_head {
                PALM_FACING_EXIT
            } else {
                PALM_FACING_ENTER
            };

        let pinch_distance = joints[THUMB_TIP]
            .position
            .distance(joints[INDEX.2].position);
        let index = finger_openness(joints, INDEX);
        let fingers = GRIP_FINGERS.map(|finger| finger_openness(joints, finger));
        let grip = fingers.iter().sum::<f32>() / fingers.len() as f32;

        if self.pinching {
            self.pinching = pinch_distance < PINCH_RELEASE_M && index > PINCH_KEEP_INDEX;
        } else if pinch_distance <= PINCH_PRESS_M
            && index > PINCH_MIN_INDEX
            && (self.grabbing || !self.palm_facing_head)
        {
            let since = *self.pinch_since.get_or_insert(now);
            self.pinching = self.grabbing
                || grip > CLOSING_GRIP
                || now.saturating_duration_since(since) >= CLOSING_PINCH_DELAY;
        } else {
            self.pinch_since = None;
        }
        if self.pinching {
            self.pinch_since = None;
        }

        if self.grabbing {
            self.grabbing = grip < GRAB_RELEASE;
        } else {
            // Fingers that close during a pinch belong to the pinch.
            self.grabbing = !self.pinching
                && !self.palm_facing_head
                && grip < GRAB_PRESS
                && fingers.iter().all(|f| *f < GRAB_PRESS_MAX_FINGER);
        }

        // From the shoulder through the index knuckle. Neither depends on how the fingers are bent,
        // so the laser stays put while pinching or clenching.
        let origin = joints[INDEX_PROXIMAL].position;
        let dir = (origin - torso.shoulder(head, side)).normalize_or_zero();
        let points = self.pinching || self.grabbing || !self.palm_facing_head;
        let aim_pose = (points && dir != Vec3::ZERO).then(|| Pose {
            orientation: Quat::from_rotation_arc(Vec3::NEG_Z, dir).normalize(),
            position: origin,
        });

        BareHandInput {
            aim_pose,
            pinch_strength: ((PINCH_APPROACH_M - pinch_distance)
                / (PINCH_APPROACH_M - PINCH_PRESS_M))
                .clamp(0.0, 1.0),
            pinching: self.pinching,
            grabbing: self.grabbing,
        }
    }
}

/// Distance of the fingertip from the middle of its metacarpal, relative to the metacarpal length
/// so that it does not depend on the hand size.
fn finger_openness(
    joints: &HandSkeleton,
    (metacarpal, proximal, tip): (usize, usize, usize),
) -> f32 {
    let base = joints[metacarpal].position;
    let knuckle = joints[proximal].position;
    let length = base.distance(knuckle);
    if length < 1e-3 {
        return f32::MAX;
    }
    joints[tip].position.distance((base + knuckle) * 0.5) / length
}

#[cfg(test)]
pub(crate) mod test_hand {
    use super::*;

    /// Flexion of the three joints of a finger, in degrees.
    pub type Bend = [f32; 3];
    pub const STRAIGHT: Bend = [5.0, 5.0, 5.0];
    pub const RELAXED: Bend = [30.0, 35.0, 20.0];
    pub const HALF_CLOSED: Bend = [60.0, 80.0, 40.0];
    pub const PINCH: Bend = [50.0, 60.0, 30.0];
    pub const FIST: Bend = [80.0, 100.0, 50.0];

    /// A hand with its index knuckle at `knuckle`, fingers along local `-Z`, palm along local `-Y`.
    /// `thumb_gap` is the distance between the tips of thumb and index finger.
    pub fn skeleton(
        knuckle: Vec3,
        orientation: Quat,
        index: Bend,
        others: Bend,
        thumb_gap: f32,
    ) -> HandSkeleton {
        let mut local = [Vec3::ZERO; 26];
        local[PALM] = Vec3::new(0.02, 0.0, 0.035);
        local[1] = Vec3::new(0.02, 0.0, 0.095);
        for (finger, bend) in [(0, index), (1, others), (2, others), (3, others)] {
            let first = 6 + finger * 5;
            let x = finger as f32 * 0.02;
            local[first] = Vec3::new(x, 0.0, 0.065);
            let mut position = Vec3::new(x, 0.0, 0.0);
            local[first + 1] = position;
            let mut angle = 0.0_f32;
            for (joint, (degrees, length)) in
                bend.into_iter().zip([0.045, 0.027, 0.018]).enumerate()
            {
                angle += degrees.to_radians();
                position += Vec3::new(0.0, -angle.sin(), -angle.cos()) * length;
                local[first + 2 + joint] = position;
            }
        }
        local[THUMB_TIP] = local[INDEX.2] + Vec3::new(-thumb_gap, 0.0, 0.0);
        local.map(|position| Pose {
            orientation,
            position: knuckle + orientation * position,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{test_hand::*, *};

    const KNUCKLE: Vec3 = Vec3::new(0.2, 1.4, -0.4);

    struct Rig {
        hand: BareHandTracker,
        torso: TorsoYaw,
        head: Pose,
        now: Instant,
    }

    impl Rig {
        fn new() -> Self {
            Self {
                hand: BareHandTracker::default(),
                torso: TorsoYaw::default(),
                head: Pose {
                    orientation: Quat::IDENTITY,
                    position: Vec3::new(0.0, 1.6, 0.0),
                },
                now: Instant::now(),
            }
        }

        fn step(&mut self, joints: HandSkeleton) -> BareHandInput {
            self.now += Duration::from_millis(10);
            self.torso.update(self.head);
            self.hand
                .update(self.now, HandSide::Right, &joints, self.head, &self.torso)
        }

        fn pose(&mut self, index: Bend, others: Bend, gap: f32) -> BareHandInput {
            self.step(skeleton(KNUCKLE, Quat::IDENTITY, index, others, gap))
        }
    }

    fn forward(input: BareHandInput) -> Vec3 {
        input.aim_pose.unwrap().orientation * Vec3::NEG_Z
    }

    #[test]
    fn laser_does_not_move_while_pinching_or_clenching() {
        let mut rig = Rig::new();
        let open = rig.pose(STRAIGHT, RELAXED, 0.08);
        for (index, others, gap) in [(PINCH, RELAXED, 0.01), (FIST, FIST, 0.03)] {
            let bent = rig.pose(index, others, gap);
            assert!(forward(bent).distance(forward(open)) < 1e-5);
            assert_eq!(
                bent.aim_pose.unwrap().position,
                open.aim_pose.unwrap().position
            );
        }
    }

    #[test]
    fn pinch_uses_and_has_hysteresis() {
        let mut rig = Rig::new();
        assert!(!rig.pose(PINCH, RELAXED, 0.025).pinching);
        let pinched = rig.pose(PINCH, RELAXED, 0.020);
        assert!(pinched.pinching && !pinched.grabbing);
        assert!(rig.pose(PINCH, RELAXED, 0.030).pinching);
        assert!(!rig.pose(PINCH, RELAXED, 0.034).pinching);
    }

    #[test]
    fn fist_grabs_without_using_and_pinch_uses_while_grabbing() {
        let mut rig = Rig::new();
        rig.pose(RELAXED, RELAXED, 0.06);
        // The thumb brushes the index finger while the hand closes.
        let closing = rig.pose(HALF_CLOSED, HALF_CLOSED, 0.015);
        assert!(!closing.pinching && !closing.grabbing);
        let fist = rig.pose(FIST, FIST, 0.015);
        assert!(fist.grabbing && !fist.pinching);

        let using = rig.pose(PINCH, FIST, 0.015);
        assert!(using.grabbing && using.pinching);
        let fist = rig.pose(FIST, FIST, 0.015);
        assert!(fist.grabbing && !fist.pinching);

        assert!(!rig.pose(RELAXED, RELAXED, 0.06).grabbing);
    }

    #[test]
    fn pinch_with_half_closed_fingers_still_uses_and_never_turns_into_a_grab() {
        let mut rig = Rig::new();
        let held: Vec<_> = (0..10)
            .map(|_| rig.pose(PINCH, HALF_CLOSED, 0.01).pinching)
            .collect();
        assert!(!held[0] && held[9]);
        let tightened = rig.pose(PINCH, FIST, 0.01);
        assert!(tightened.pinching && !tightened.grabbing);
    }

    #[test]
    fn a_palm_turned_to_the_face_neither_points_nor_uses() {
        let mut rig = Rig::new();
        let to_head = (rig.head.position - KNUCKLE).normalize();
        let orientation = Quat::from_rotation_arc(Vec3::NEG_Y, to_head);
        let input = rig.step(skeleton(KNUCKLE, orientation, PINCH, RELAXED, 0.01));
        assert!(input.aim_pose.is_none() && !input.pinching && !input.grabbing);
    }

    #[test]
    fn small_head_turns_do_not_move_the_laser() {
        let mut rig = Rig::new();
        let before = forward(rig.pose(RELAXED, RELAXED, 0.06));
        rig.head.orientation = Quat::from_rotation_y(0.2);
        let after = forward(rig.pose(RELAXED, RELAXED, 0.06));
        assert!(after.distance(before) < 1e-5);

        // The torso follows a real turn, across the +-180 degree seam too.
        for i in 0..=40 {
            rig.head.orientation = Quat::from_rotation_y(i as f32 * 0.1);
            rig.torso.update(rig.head);
        }
        let yaw = rig.torso.0.unwrap();
        assert!((yaw - (4.0 - TORSO_YAW_SLACK_RAD)).abs() < 1e-3, "got {yaw}");
    }
}
