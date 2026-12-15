use alvr_common::Pose;
use alvr_overlay_protocol::{CaptureSourceId, OverlayId};
use serde::{Deserialize, Serialize};

/// Reference frame to which an overlay panel is attached.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlayAnchor {
    World,
    Head,
    LeftWrist,
    RightWrist,
}

/// Surface geometry of an overlay composition layer.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub enum OverlayShape {
    Quad,
    /// Curved cylindrical screen parameterized by its horizontal arc angle in radians.
    /// Runtimes without `XR_KHR_composition_layer_cylinder` render this panel as a flat Quad
    /// using the same width/height.
    Cylinder { central_angle: f32 },
}

/// Per-panel spatial and visual configuration persisted on the client.
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct OverlayPanelConfig {
    pub id: OverlayId,
    pub source_id: CaptureSourceId,
    /// Last known source title so a temporarily unavailable source can still be identified.
    #[serde(default)]
    pub source_title: String,
    pub anchor: OverlayAnchor,
    pub local_pose: Pose,
    pub width_meters: f32,
    pub shape: OverlayShape,
    pub opacity: f32,
    pub interactive: bool,
}
