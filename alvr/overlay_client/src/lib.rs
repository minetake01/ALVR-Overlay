pub mod feedback;
pub mod geometry;
pub mod hand_gesture;
pub mod input_mask;
pub mod laser;
pub mod model;
pub mod motion;
pub mod prefs;
pub mod state;
pub mod storage;
pub mod ui_canvas;
pub mod ui_widgets;
pub mod virtual_keys;

pub use feedback::{HapticPulse, UiFeedbackCue, UiFeedbackEvent, UiSoundEvent, UiSoundKind, UiSoundMixer};
pub use geometry::{
    CYLINDER_DEFAULT_ANGLE_RAD, CYLINDER_MAX_ANGLE_RAD, CYLINDER_MIN_ANGLE_RAD, HitResult, Ray,
    cylinder_layer_pose, cylinder_radius, face_viewer, intersect_ray_panel, laser_beam_quad_pose,
    panel_size_meters, resolve_panel_world_pose, spawn_pose_in_front_of_head,
};
pub use hand_gesture::HandSkeleton;
pub use input_mask::{HandSide, InputMaskState};
pub use model::{OverlayAnchor, OverlayPanelConfig, OverlayShape};
pub use prefs::{
    DEFAULT_WRIST_OFFSET, DesktopInputMode, DominantHand, GlanceSensitivity, GlobalOverlayPrefs,
    KeyboardLayout, KeyboardMode, NotifPosition, OrientationMode, PanelUiExtras, RightClickMode,
    TelemetryRefreshRate,
};
pub use state::{
    DirtyRectPatch, HandOverlayInput, LaserVisual, LayerClass, LayerContent, LayerSortKey,
    OrderedOverlayLayer, OverlayManager, PanelLayerContent, RenderLayer, RenderOverlayPanel,
    RenderUiSurface, SurfaceUpload, UiButtonInfo, UiLayerContent, UiSurfaceKind,
    sort_overlay_layers,
};
