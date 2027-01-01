use crate::{
    feedback::{UiFeedbackCue, UiFeedbackEvent},
    geometry::{
        CYLINDER_DEFAULT_ANGLE_RAD, CYLINDER_MAX_ANGLE_RAD, CYLINDER_MIN_ANGLE_RAD, HitResult, Ray,
        cylinder_sagitta, face_viewer, intersect_ray_panel, intersect_ray_quad,
        intersect_ray_quad_plane, panel_size_meters, resolve_panel_world_pose,
        spawn_pose_in_front_of_head,
    },
    hand_gesture::{BareHandTracker, HandSkeleton, TorsoYaw},
    input_mask::{HandSide, InputMaskState},
    model::{OverlayAnchor, OverlayPanelConfig, OverlayShape},
    motion::{MotionChannel, MotionSpec, OneEuroRayFilter, TactilePress, apply_origin_motion},
    prefs::{
        DEFAULT_WRIST_OFFSET, DesktopInputMode, DominantHand, GlobalOverlayPrefs, KeyboardMode,
        NotifPosition, PanelUiExtras, RightClickMode,
    },
    storage::{self, LayoutStore},
    ui_canvas::UiCanvas,
    ui_widgets::{
        DEFAULT_PANEL_MAX_WIDTH_M, DEFAULT_PANEL_MIN_WIDTH_M, GLOBAL_SETTINGS_TEX_H,
        GLOBAL_SETTINGS_TEX_W, GlobalSettingsAction, GlobalSliderKind, KeyAction, KeySurfaceParams,
        KeyboardAction, LayoutSlotFeedback, METRICS_TEX_H, METRICS_TEX_W, MetricsAction,
        NOTIF_TEX_H, NOTIF_TEX_W, PANEL_MAX_WIDTH_M,
        PANEL_MIN_WIDTH_M, PICKER_TEX_H, PICKER_TEX_W, PanelSliderKind, PickerAction,
        SETTINGS_TEX_H, SETTINGS_TEX_W, SettingsAction, SettingsTab, TOOLBAR_TEX_H, TOOLBAR_TEX_W,
        ToolbarAction, UiButton, VoiceStatus, WRIST_MENU_TEX_H, WRIST_MENU_TEX_W, WRIST_TEX_H,
        WRIST_TEX_W, WristMenuAction, WristWatchAction, build_global_settings_buttons,
        build_key_buttons, build_metrics_buttons, build_picker_buttons, build_settings_buttons,
        build_toolbar_buttons, build_wrist_menu_buttons, build_wrist_watch_buttons,
        button_pixel_bbox, draw_key_button, hit_test_buttons, key_surface_tex_size,
        render_global_settings, render_key_surface, render_metrics_panel, render_notifications,
        render_panel_settings, render_source_picker, render_toolbar, render_wrist_menu,
        render_wrist_watch, slider_fraction_from_rect,
    },
    virtual_keys::{KeySlot, KeySurface, Modifier, VirtualKeyboard},
};
use serde::Serialize;
use alvr_common::{
    Pose,
    glam::{Quat, UVec2, Vec2, Vec3},
};
use alvr_overlay_protocol::{
    AtlasLayout, AtlasRect, CaptureSourceInfo, CaptureSourceKind,
    HostNotification, HostSystemStatus, MouseButton, OverlayClientPacket, OverlayId,
    OverlayKeyEvent, OverlayPointerEvent, OverlayServerPacket, OverlayTouchEvent,
    ScaleStepDirection, SharedHostConfig, SourceScaleState,
};
use alvr_packets::{ButtonEntry, StreamMetricsSnapshot};
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    time::{Duration, Instant},
};

const MAX_PANELS: usize = 4;
/// Repeat interval of a resting finger. Must stay well below the time after which Windows cancels
/// a silent contact.
const TOUCH_REPEAT_INTERVAL: Duration = Duration::from_millis(30);
const METRICS_HISTORY_LEN: usize = 40;
const NOTIFICATION_LIFETIME: Duration = Duration::from_secs(6);
const SAVE_FEEDBACK_DURATION: Duration = Duration::from_secs(2);
const WRIST_GAZE_DWELL: Duration = Duration::from_millis(90);
const WRIST_GAZE_EXIT_GRACE: Duration = Duration::from_millis(180);
const WRIST_INTERACT_GRACE: Duration = Duration::from_millis(320);
const WRIST_GAZE_MIN_DIST_M: f32 = 0.14;
const WRIST_GAZE_MAX_DIST_M: f32 = 0.68;
const DOUBLE_TAP_WINDOW: Duration = Duration::from_millis(360);
/// How far (radians) a bare hand may drift during a press before it becomes a drag. Opening and
/// closing a pinch moves the whole hand more than a trigger moves a controller.
const BARE_HAND_CLICK_DEADZONE_RAD: f32 = 0.02;
const HOVER_FEEDBACK_COOLDOWN: Duration = Duration::from_millis(30);
const SLIDER_DETENT_STEPS: f32 = 20.0;
const VK_LWIN: u16 = 0x5B;

// Optical Slate physical proportions (compact wrist watch, slim control rail, crisp popovers)
const TOOLBAR_SIZE_M: Vec2 = Vec2::new(0.33, 0.048);
const SETTINGS_SIZE_M: Vec2 = Vec2::new(0.42, 0.242);
const WRIST_SIZE_M: Vec2 = Vec2::new(0.112, 0.041);
const WRIST_MENU_SIZE_M: Vec2 = Vec2::new(0.172, 0.066);
const PICKER_SIZE_M: Vec2 = Vec2::new(0.42, 0.31);
const KEYBOARD_COMPACT_SIZE_M: Vec2 = Vec2::new(0.64, 0.255);
const KEYBOARD_FULL_SIZE_M: Vec2 = Vec2::new(0.875, 0.255);
const NUMPAD_SIZE_M: Vec2 = Vec2::new(0.195, 0.247);
const METRICS_SIZE_M: Vec2 = Vec2::new(0.40, 0.28);
const GLOBAL_SETTINGS_SIZE_M: Vec2 = Vec2::new(0.42, 0.278);
const NOTIF_SIZE_M: Vec2 = Vec2::new(0.33, 0.072);

/// Reference viewing distance below which UI surfaces keep their nominal physical size.
/// Beyond this distance, UI surfaces scale proportionally so their apparent angular size never
/// shrinks below a comfortable, readable floor.
const UI_MIN_ANGULAR_REF_DIST_M: f32 = 1.35;
const UI_MAX_DISTANCE_SCALE: f32 = 6.0;

fn ui_distance_scale(surface_pos: Vec3, head_pos: Vec3) -> f32 {
    let dist = surface_pos.distance(head_pos);
    (dist / UI_MIN_ANGULAR_REF_DIST_M).clamp(1.0, UI_MAX_DISTANCE_SCALE)
}

/// Input snapshot for one hand (controller or hand tracking) provided by OpenXR.
#[derive(Clone, Copy, Debug, Default)]
pub struct HandOverlayInput {
    pub aim_pose: Option<Pose>,
    pub wrist_pose: Option<Pose>,
    /// Analog trigger pull (`0.0..=1.0`) for pre-click pointer stabilization.
    pub primary_trigger: f32,
    pub primary_click: bool,
    pub secondary_click: bool,
    /// Capacitive touch on primary face button (Right A touch / Left X touch) for right-click mod.
    pub right_click_touch_mod: bool,
    /// Physical click on primary face button (Right A click / Left X click) for right-click mod.
    pub right_click_press_mod: bool,
    pub grab_held: bool,
    pub stick: Vec2,
    /// Two-button chord toggle (Left Squeeze + Left Thumbstick Click).
    pub toggle_button: bool,
    /// Single-button quick tap (Left X); double-tapping within 360 ms toggles overlay visibility.
    pub quick_toggle_tap: bool,
    /// Joints of a hand that holds no controller. The laser, `primary_*` and `grab_held` are then
    /// taken from its gestures.
    pub bare_hand: Option<HandSkeleton>,
}

/// Resolved desktop/window overlay panel ready for OpenXR composition layer submission.
#[derive(Clone, Debug)]
pub struct RenderOverlayPanel {
    pub id: OverlayId,
    pub screen_center_pose: Pose,
    pub size_meters: Vec2,
    pub shape: OverlayShape,
    pub opacity: f32,
    pub brightness: f32,
    pub atlas_rect: AtlasRect,
    pub hovered: bool,
    /// Distance from head used for back-to-front OpenXR painter's-algorithm submission.
    pub sort_depth: f32,
}

/// Layer class tie-break for back-to-front sorting: at an identical depth desktop panels are
/// submitted before client UI surfaces (preserving the historical ordering).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum LayerClass {
    Panel,
    Ui,
}

/// Explicit back-to-front sort key for a resolved render layer. Farthest depth first, then panel
/// before UI, then stable ordinal order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerSortKey {
    pub sort_depth: f32,
    pub class: LayerClass,
    pub ordinal: usize,
}

impl LayerSortKey {
    pub const fn panel(sort_depth: f32, ordinal: usize) -> Self {
        Self {
            sort_depth,
            class: LayerClass::Panel,
            ordinal,
        }
    }

    pub const fn ui(sort_depth: f32, ordinal: usize) -> Self {
        Self {
            sort_depth,
            class: LayerClass::Ui,
            ordinal,
        }
    }

    /// Strict back-to-front comparator (farthest first, closest last).
    pub fn cmp_back_to_front(&self, other: &Self) -> std::cmp::Ordering {
        other
            .sort_depth
            .total_cmp(&self.sort_depth)
            .then_with(|| self.class.cmp(&other.class))
            .then_with(|| self.ordinal.cmp(&other.ordinal))
    }
}

/// Content payload of a desktop panel render layer.
#[derive(Clone, Debug)]
pub struct PanelLayerContent {
    pub id: OverlayId,
    pub shape: OverlayShape,
    pub brightness: f32,
    pub atlas_rect: AtlasRect,
    pub hovered: bool,
}

/// Content payload of a client-rendered UI surface layer.
#[derive(Clone, Debug)]
pub struct UiLayerContent {
    pub kind: UiSurfaceKind,
    pub texture_size: UVec2,
    pub upload: Option<SurfaceUpload>,
}

/// Common layer representation shared by desktop panels and client UI surfaces: geometry net of
/// content, an explicit sort key, and an enum describing what the layer draws.
#[derive(Clone, Debug)]
pub enum LayerContent {
    Panel(PanelLayerContent),
    Ui(UiLayerContent),
}

#[derive(Clone, Debug)]
pub struct RenderLayer {
    pub pose: Pose,
    pub size_meters: Vec2,
    pub opacity: f32,
    pub sort_key: LayerSortKey,
    pub content: LayerContent,
}

impl RenderOverlayPanel {
    pub fn layer_sort_key(&self, ordinal: usize) -> LayerSortKey {
        LayerSortKey::panel(self.sort_depth, ordinal)
    }

    pub fn layer_content(&self) -> LayerContent {
        LayerContent::Panel(PanelLayerContent {
            id: self.id,
            shape: self.shape,
            brightness: self.brightness,
            atlas_rect: self.atlas_rect,
            hovered: self.hovered,
        })
    }
}

impl RenderUiSurface {
    pub fn layer_sort_key(&self, ordinal: usize) -> LayerSortKey {
        LayerSortKey::ui(self.sort_depth, ordinal)
    }

    pub fn layer_content(&self) -> LayerContent {
        LayerContent::Ui(UiLayerContent {
            kind: self.kind,
            texture_size: self.texture_size,
            upload: self.upload.clone(),
        })
    }
}

impl From<RenderLayer> for RenderOverlayPanel {
    fn from(layer: RenderLayer) -> Self {
        let RenderLayer {
            pose,
            size_meters,
            opacity,
            sort_key,
            content,
        } = layer;
        match content {
            LayerContent::Panel(panel) => Self {
                id: panel.id,
                screen_center_pose: pose,
                size_meters,
                shape: panel.shape,
                opacity,
                brightness: panel.brightness,
                atlas_rect: panel.atlas_rect,
                hovered: panel.hovered,
                sort_depth: sort_key.sort_depth,
            },
            LayerContent::Ui(_) => unreachable!("UI content cannot become a desktop panel"),
        }
    }
}

impl From<RenderLayer> for RenderUiSurface {
    fn from(layer: RenderLayer) -> Self {
        let RenderLayer {
            pose,
            size_meters,
            opacity,
            sort_key,
            content,
        } = layer;
        match content {
            LayerContent::Ui(ui) => Self {
                kind: ui.kind,
                pose,
                size_meters,
                opacity,
                texture_size: ui.texture_size,
                upload: ui.upload,
                sort_depth: sort_key.sort_depth,
            },
            LayerContent::Panel(_) => unreachable!("panel content cannot become a UI surface"),
        }
    }
}

fn keyboard_modifier(action: &KeyboardAction) -> Option<Modifier> {
    match action {
        KeyboardAction::ToggleShift => Some(Modifier::Shift),
        KeyboardAction::ToggleCtrl => Some(Modifier::Ctrl),
        KeyboardAction::ToggleAlt => Some(Modifier::Alt),
        KeyboardAction::ToggleWin => Some(Modifier::Win),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
pub enum UiSurfaceKind {
    Toolbar,
    PanelSettings,
    WristWatch,
    WristMenu,
    SourcePicker,
    Keyboard,
    Numpad,
    Metrics,
    GlobalSettings,
    Notification,
}

impl UiSurfaceKind {
    /// Every UI surface, in interaction (raycast priority) order.
    pub const ALL: [UiSurfaceKind; 10] = [
        UiSurfaceKind::WristWatch,
        UiSurfaceKind::WristMenu,
        UiSurfaceKind::Toolbar,
        UiSurfaceKind::PanelSettings,
        UiSurfaceKind::SourcePicker,
        UiSurfaceKind::Keyboard,
        UiSurfaceKind::Numpad,
        UiSurfaceKind::Metrics,
        UiSurfaceKind::GlobalSettings,
        UiSurfaceKind::Notification,
    ];

    /// Historical render iteration order (wrist surfaces render after panel popovers so the wrist
    /// menu can anchor its sort depth to the already-rendered watch; final submission order is
    /// decided by the explicit layer sort keys).
    pub const RENDER_ORDER: [UiSurfaceKind; 10] = [
        UiSurfaceKind::Toolbar,
        UiSurfaceKind::PanelSettings,
        UiSurfaceKind::WristWatch,
        UiSurfaceKind::WristMenu,
        UiSurfaceKind::SourcePicker,
        UiSurfaceKind::Keyboard,
        UiSurfaceKind::Numpad,
        UiSurfaceKind::Metrics,
        UiSurfaceKind::GlobalSettings,
        UiSurfaceKind::Notification,
    ];

    /// Motion channel spec used when a surface's channel is first created.
    pub fn motion_spec(self) -> MotionSpec {
        match self {
            UiSurfaceKind::Toolbar => MotionSpec::CONTROL_RAIL,
            UiSurfaceKind::PanelSettings
            | UiSurfaceKind::WristMenu
            | UiSurfaceKind::SourcePicker
            | UiSurfaceKind::Metrics
            | UiSurfaceKind::GlobalSettings => MotionSpec::POPOVER,
            UiSurfaceKind::WristWatch => MotionSpec::WRIST_WATCH,
            UiSurfaceKind::Keyboard | UiSurfaceKind::Numpad => MotionSpec::KEYBOARD,
            UiSurfaceKind::Notification => MotionSpec::TOAST,
        }
    }
}

/// Tightly-packed RGBA8 sub-rectangle patch for incremental GPU texture updates.
#[derive(Clone, Debug)]
pub struct DirtyRectPatch {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Texture upload payload for a client UI surface.
#[derive(Clone, Debug)]
pub enum SurfaceUpload {
    Full(Vec<u8>),
    Patches(Vec<DirtyRectPatch>),
}

/// Resolved client-rendered overlay UI surface ready for OpenXR Quad submission.
pub struct RenderUiSurface {
    pub kind: UiSurfaceKind,
    pub pose: Pose,
    pub size_meters: Vec2,
    pub opacity: f32,
    pub texture_size: UVec2,
    /// Present only when the surface visuals changed and need full or incremental GPU upload.
    pub upload: Option<SurfaceUpload>,
    /// Distance from head used for back-to-front OpenXR painter's-algorithm submission.
    pub sort_depth: f32,
}

/// Unified index into `RenderOverlayPanel` or `RenderUiSurface` for back-to-front submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderedOverlayLayer {
    Panel(usize),
    Ui(usize),
}

/// Sorts desktop panels and UI surfaces together strictly back-to-front (farthest first, closest
/// last) so OpenXR painter's-algorithm composition renders overlapping layers in true 3D order.
pub fn sort_overlay_layers(
    panels: &[RenderOverlayPanel],
    ui_surfaces: &[RenderUiSurface],
) -> Vec<OrderedOverlayLayer> {
    let mut items: Vec<(LayerSortKey, OrderedOverlayLayer)> =
        Vec::with_capacity(panels.len() + ui_surfaces.len());
    for (i, p) in panels.iter().enumerate() {
        items.push((p.layer_sort_key(i), OrderedOverlayLayer::Panel(i)));
    }
    for (i, s) in ui_surfaces.iter().enumerate() {
        items.push((s.layer_sort_key(i), OrderedOverlayLayer::Ui(i)));
    }
    items.sort_by(|a, b| a.0.cmp_back_to_front(&b.0));
    items.into_iter().map(|(_, layer)| layer).collect()
}

/// Canonicalizes a two-hand hover pair (deduplicated, sorted) so hand order never triggers
/// redundant redraws and both hands can highlight distinct buttons simultaneously.
fn canonical_hover_pair(h: [Option<usize>; 2]) -> [Option<usize>; 2] {
    match h {
        [Some(a), Some(b)] if a == b => [Some(a), None],
        [Some(a), Some(b)] if a > b => [Some(b), Some(a)],
        [None, Some(b)] => [Some(b), None],
        other => other,
    }
}

/// Stable signature for a canonical two-hand hover pair, used by per-surface dirty tracking.
fn hovered_sig(h: [Option<usize>; 2]) -> u64 {
    (h[0].map_or(999, |i| i as u64) << 16) | h[1].map_or(999, |i| i as u64)
}

/// Cached unhovered base buffer + active display buffer for O(1) incremental hover updates
/// supporting simultaneous dual-hand highlights.
#[derive(Default)]
struct SurfacePixelCache {
    tex_size: UVec2,
    base_sig: u64,
    last_hovered: [Option<usize>; 2],
    base_pixels: Vec<u8>,
    working_pixels: Vec<u8>,
}

impl SurfacePixelCache {
    fn update<A: Clone>(
        &mut self,
        tex_size: UVec2,
        base_sig: u64,
        hovered: [Option<usize>; 2],
        buttons: &[UiButton<A>],
        render_base: impl FnOnce() -> Vec<u8>,
        draw_button: impl Fn(&mut UiCanvas, &UiButton<A>, bool),
    ) -> Option<SurfaceUpload> {
        let curr = canonical_hover_pair(hovered);
        let needs_full =
            self.tex_size != tex_size || self.base_sig != base_sig || self.base_pixels.is_empty();
        if needs_full {
            let base = render_base();
            let mut canvas = UiCanvas::from_pixels(tex_size.x, tex_size.y, base.clone());
            for idx in curr.into_iter().flatten() {
                if let Some(btn) = buttons.get(idx) {
                    for rect in btn.sub_rects_uv() {
                        let (x, y, w, h) = button_pixel_bbox(rect, tex_size.x, tex_size.y, 3);
                        canvas.fill_rect_replace(x, y, w, h, crate::ui_canvas::Rgba::PANEL_BG);
                    }
                    draw_button(&mut canvas, btn, true);
                }
            }
            let full = canvas.pixels.clone();
            self.tex_size = tex_size;
            self.base_sig = base_sig;
            self.last_hovered = curr;
            self.base_pixels = base;
            self.working_pixels = canvas.pixels;
            return Some(SurfaceUpload::Full(full));
        }

        if self.last_hovered == curr {
            return None;
        }

        let prev = self.last_hovered;
        self.last_hovered = curr;

        let working = std::mem::take(&mut self.working_pixels);
        let mut canvas = UiCanvas::from_pixels(tex_size.x, tex_size.y, working);
        let mut patches = Vec::with_capacity(6);

        // Unhover any buttons no longer hovered by either hand
        for old_idx in prev.into_iter().flatten() {
            if !curr.contains(&Some(old_idx))
                && let Some(btn) = buttons.get(old_idx)
            {
                for rect in btn.sub_rects_uv() {
                    let (x, y, w, h) = button_pixel_bbox(rect, tex_size.x, tex_size.y, 3);
                    canvas.copy_rect_from(&self.base_pixels, x, y, w, h);
                    if w > 0 && h > 0 {
                        patches.push(DirtyRectPatch {
                            x,
                            y,
                            width: w,
                            height: h,
                            rgba: canvas.extract_rect(x, y, w, h),
                        });
                    }
                }
            }
        }

        // Hover any newly hovered buttons
        for new_idx in curr.into_iter().flatten() {
            if !prev.contains(&Some(new_idx))
                && let Some(btn) = buttons.get(new_idx)
            {
                let rects = btn.sub_rects_uv();
                for &rect in &rects {
                    let (x, y, w, h) = button_pixel_bbox(rect, tex_size.x, tex_size.y, 3);
                    canvas.fill_rect_replace(x, y, w, h, crate::ui_canvas::Rgba::PANEL_BG);
                }
                draw_button(&mut canvas, btn, true);
                for rect in rects {
                    let (x, y, w, h) = button_pixel_bbox(rect, tex_size.x, tex_size.y, 3);
                    if w > 0 && h > 0 {
                        patches.push(DirtyRectPatch {
                            x,
                            y,
                            width: w,
                            height: h,
                            rgba: canvas.extract_rect(x, y, w, h),
                        });
                    }
                }
            }
        }

        self.working_pixels = canvas.pixels;
        (!patches.is_empty()).then_some(SurfaceUpload::Patches(patches))
    }
}

/// Button metadata exposed for automated UI testing.
#[derive(Clone, Debug, Serialize)]
pub struct UiButtonInfo {
    pub label: String,
    pub icon: Option<String>,
    /// Normalized `(u0, v0, u1, v1)`; `(0, 0)` is the top-left of the surface.
    pub rect_uv: [f32; 4],
    pub is_slider: bool,
}

/// Finger a hand currently holds on a desktop panel.
#[derive(Clone, Copy)]
struct TouchContact {
    panel: OverlayId,
    uv: Vec2,
    sent_at: Instant,
}

/// Laser ray visual state for rendering 3D laser beam + tactile press reticle.
#[derive(Clone, Copy, Debug)]
pub struct LaserVisual {
    pub origin: Vec3,
    pub target: Vec3,
    /// Eased `0.0..=1.0` tactile press animation scalar (`110 ms` ease-out).
    pub press_t: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum GrabTarget {
    Panel(OverlayId),
    WristWatch,
    Keyboard,
    Numpad,
    Metrics,
    GlobalSettings,
}

struct GrabState {
    target: GrabTarget,
    hand: HandSide,
    distance: f32,
    offset_in_world: Vec3,
    /// Single-handed Grip + Trigger scale anchor (`hand_pos`, `base_width`).
    trigger_scale_anchor: Option<(Vec3, f32)>,
    /// Two-handed Both-Grips scale anchor (`inter_hand_dist`, `base_width`).
    two_hand_base_dist: Option<f32>,
    two_hand_base_width: f32,
}

#[derive(Clone, Copy, Debug)]
enum RayTarget {
    Panel(OverlayId, Pose, HitResult),
    Ui(UiSurfaceKind, HitResult),
}

#[derive(Clone, Copy, Debug)]
enum ActiveSliderTarget {
    Panel(OverlayId, PanelSliderKind),
    WristVolume,
    Global(GlobalSliderKind),
}

#[derive(Clone, Copy, Debug)]
struct ActiveUiSlider {
    surface: UiSurfaceKind,
    button_idx: usize,
    rect_uv: [f32; 4],
    target: ActiveSliderTarget,
}

#[derive(Clone, Copy, Debug)]
struct ToolbarPlacement {
    panel_id: OverlayId,
    pose: Pose,
    size: Vec2,
    scale: f32,
    sagitta: f32,
}

/// How a surface's back-to-front sort depth is derived. Most surfaces sort by their own animated
/// pose distance; attached popovers stay just in front of their owning panel, and the wrist menu
/// sits just in front of the wrist watch it opens from.
#[derive(Clone, Copy, Debug)]
enum SurfaceSortAnchor {
    OwnPose,
    Panel { id: OverlayId, bias: f32 },
    AfterSurface { kind: UiSurfaceKind, bias: f32 },
}

/// One entry in the per-frame resolved surface table: visibility policy, base placement/size,
/// owner and sort anchor for a single UI surface. Hit testing, rendering and the test/harness
/// `ui_buttons` API all consume the same data instead of recomputing visibility and placement
/// independently for every surface.
#[derive(Clone, Copy, Debug)]
struct SurfacePlacement {
    kind: UiSurfaceKind,
    /// Base pose before motion. `None` when the surface has never had a live placement (so the
    /// renderer skips it, matching the old "no cached pose" guard).
    pose: Option<Pose>,
    size_meters: Vec2,
    /// Owning panel for panel-attached surfaces (Toolbar / PanelSettings / SourcePicker).
    owner: Option<OverlayId>,
    /// Logical visibility policy (pinned / gaze / auto-hide / View Only already folded in).
    want_open: bool,
    /// Whether the laser should hit-test this surface this frame.
    hit_test: bool,
    /// Refresh the exit-animation pose cache from the live pose.
    live_pose: bool,
    /// Refresh the exit-animation size cache from the live size.
    live_size: bool,
    sort_anchor: SurfaceSortAnchor,
}

impl SurfacePlacement {
    fn sort_depth(
        &self,
        head_pose: Pose,
        animated_pose: Pose,
        panel_depth: impl Fn(OverlayId) -> Option<f32>,
        rendered_depth: impl Fn(UiSurfaceKind) -> Option<f32>,
    ) -> f32 {
        match self.sort_anchor {
            SurfaceSortAnchor::OwnPose => animated_pose.position.distance(head_pose.position),
            SurfaceSortAnchor::Panel { id, bias } => panel_depth(id)
                .map_or_else(|| animated_pose.position.distance(head_pose.position), |d| d - bias),
            SurfaceSortAnchor::AfterSurface { kind, bias } => rendered_depth(kind).map_or_else(
                || animated_pose.position.distance(head_pose.position),
                |d| d - bias,
            ),
        }
    }
}

/// Typed button list for one UI surface. `OverlayManager::surface_buttons` is the single
/// generation path used by interaction, rendering and the test/harness `ui_buttons` API, so a
/// surface's buttons can no longer drift between those three call sites.
enum SurfaceButtons {
    Toolbar(Vec<UiButton<ToolbarAction>>),
    PanelSettings(Vec<UiButton<SettingsAction>>),
    WristWatch(Vec<UiButton<WristWatchAction>>),
    WristMenu(Vec<UiButton<WristMenuAction>>),
    SourcePicker(Vec<UiButton<PickerAction>>),
    Key(Vec<UiButton<KeyAction>>),
    Metrics(Vec<UiButton<MetricsAction>>),
    GlobalSettings(Vec<UiButton<GlobalSettingsAction>>),
    Notification,
}

/// Everything that belongs to one key surface (keyboard or numpad): open/closed state, pose,
/// move-lock, cached button layout and the O(1) incremental hover pixel cache. Keyboard and numpad
/// use the same runtime so surface-specific behavior can no longer drift between them.
struct KeySurfaceRuntime {
    open: bool,
    hidden_by_toggle: bool,
    pose: Pose,
    move_locked: bool,
    button_sig: u64,
    buttons: Vec<UiButton<KeyAction>>,
    pixel_cache: SurfacePixelCache,
}

impl KeySurfaceRuntime {
    fn new() -> Self {
        Self {
            open: false,
            hidden_by_toggle: false,
            pose: Pose::IDENTITY,
            move_locked: false,
            button_sig: 0,
            buttons: Vec::new(),
            pixel_cache: SurfacePixelCache::default(),
        }
    }
}

/// Client-side overlay manager implementing the "Optical Slate" design system and interruptible
/// `< 220 ms` ease-out spatial animations.
pub struct OverlayManager {
    session_start: Instant,
    visible: bool,
    streaming_active: bool,
    supports_cylinder: bool,
    device_max_atlas_resolution: UVec2,
    device_max_fps: u32,
    max_atlas_resolution: UVec2,
    prefs: GlobalOverlayPrefs,
    host_config: SharedHostConfig,
    layout_store: LayoutStore,
    storage_dir: Option<PathBuf>,
    next_overlay_id: u32,
    panels: Vec<OverlayPanelConfig>,
    panel_extras: HashMap<OverlayId, PanelUiExtras>,
    panel_motion: HashMap<OverlayId, MotionChannel>,
    focused_panel: Option<OverlayId>,
    atlas_layout: Option<AtlasLayout>,
    available_sources: Vec<CaptureSourceInfo>,
    system_status: HostSystemStatus,
    hmd_battery_percent: Option<u8>,
    voice_status: VoiceStatus,
    notifications: VecDeque<(HostNotification, Instant)>,

    // Live ALVR telemetry & rolling sparkline history
    latest_metrics: StreamMetricsSnapshot,
    latency_history: VecDeque<f32>,
    fps_history: VecDeque<f32>,
    metrics_open: bool,
    metrics_pinned: bool,
    metrics_pose: Pose,

    // Global settings panel
    global_settings_open: bool,
    global_settings_hidden_by_toggle: bool,
    global_settings_tab: SettingsTab,
    global_settings_pose: Pose,
    low_battery_alerted: bool,
    next_local_notif_id: u64,
    ray_filters: [OneEuroRayFilter; 2],
    /// `(overlay_id, anchor_uv, drag_unlocked)` click-lock deadzone while primary mouse is held.
    click_anchor: [Option<(OverlayId, Vec2, bool)>; 2],
    last_sent_panel_uv: [Option<(OverlayId, Vec2)>; 2],

    // Client overlay UI states
    wrist_gaze_enter_since: Option<Instant>,
    wrist_visible_until: Option<Instant>,
    wrist_menu_open: bool,
    settings_panel: Option<OverlayId>,
    /// Panel height (meters) captured when `PanelSettings` opens so resizing the panel via the
    /// Size slider does not shift the toolbar/settings popover out from under the user's laser.
    settings_anchor_height_m: Option<(OverlayId, f32)>,
    picker_panel: Option<OverlayId>,
    picker_page: usize,
    /// Keyboard and numpad share one runtime; see `KeySurface::ALL`.
    key_surfaces: [KeySurfaceRuntime; 2],
    /// Pitching applied to both key surfaces while grabbing.
    keyboard_tilt_rad: f32,
    /// Physical-keyboard-like key/modifier state mirrored onto the host (VR keyboard + numpad).
    vkeys: VirtualKeyboard,
    last_sent_volume: f32,
    /// Set when the user changes the live telemetry rate; the frontend forwards it to the host
    /// through the generic control channel.
    pending_metrics_interval_ms: Option<u32>,

    // Interruptible GPU-composited motion channels & cached exit poses/sizes
    ui_motion: HashMap<UiSurfaceKind, MotionChannel>,
    last_ui_poses: HashMap<UiSurfaceKind, Pose>,
    last_ui_sizes: HashMap<UiSurfaceKind, Vec2>,
    reticle_press: [TactilePress; 2],

    // Dirty tracking for zero-cost idle UI Quad textures
    hovered_ui: [Option<(UiSurfaceKind, Option<usize>)>; 2],
    /// Last rasterization signature per surface (one keyed cache instead of per-surface fields).
    surface_sigs: HashMap<UiSurfaceKind, u64>,
    last_notif_ids: Vec<u64>,

    // Interaction state
    input_mask: InputMaskState,
    prev_primary: [bool; 2],
    prev_secondary: [bool; 2],
    active_mouse_btn: [Option<MouseButton>; 2],
    /// Each hand is one finger, so both hands together can pinch.
    touch_contacts: [Option<TouchContact>; 2],
    prev_toggle_btn: bool,
    prev_quick_tap: bool,
    last_quick_tap_time: Option<Instant>,
    bare_hands: [BareHandTracker; 2],
    torso_yaw: TorsoYaw,
    prev_grab_held: [bool; 2],
    grab: Option<GrabState>,
    active_ui_slider: [Option<ActiveUiSlider>; 2],
    active_lasers: [Option<LaserVisual>; 2],
    hovered_panel: [Option<(OverlayId, HitResult)>; 2],
    /// Hand that currently drives each interactive panel's desktop cursor. The first hand whose
    /// laser reaches a panel owns its cursor; the other hand only takes it over by pressing a
    /// mouse button, and that press is consumed by the handover.
    panel_cursor_owner: HashMap<OverlayId, usize>,
    pending_packets: Vec<OverlayClientPacket>,
    pending_feedback: Vec<UiFeedbackEvent>,
    last_hover_feedback: [Option<Instant>; 2],
    last_slider_detent: [Option<i32>; 2],
    last_error: Option<String>,
    layout_feedback: Option<(Instant, LayoutSlotFeedback)>,
    global_slider_dirty: bool,
    /// Suppresses duplicate scale requests while a host scale/resize change is in flight.
    scale_request_pending: bool,
}

impl OverlayManager {
    /// `max_atlas_resolution` and `max_fps` are the device's hard capabilities. The host settings
    /// can only reduce them; they are never allowed to raise them past the device limit.
    pub fn new(
        supports_cylinder: bool,
        max_atlas_resolution: UVec2,
        max_fps: u32,
        storage_dir: Option<PathBuf>,
    ) -> Self {
        let mut load_error = None;
        let layout_store = match storage_dir
            .as_deref()
            .map(storage::load_layout_store)
        {
            Some(Ok(store)) => store,
            Some(Err(e)) => {
                load_error = Some(e);
                LayoutStore::default()
            }
            None => LayoutStore::default(),
        };
        let (saved_panels, saved_extras) = layout_store
            .get_slot(layout_store.active_slot)
            .unwrap_or_default();
        let saved_prefs = match storage_dir
            .as_deref()
            .map(storage::load_prefs)
        {
            Some(Ok(Some(prefs))) => prefs,
            Some(Ok(None)) | None => {
                GlobalOverlayPrefs::new(SharedHostConfig::default().max_fps, supports_cylinder)
            }
            Some(Err(e)) => {
                if load_error.is_none() {
                    load_error = Some(e);
                }
                GlobalOverlayPrefs::new(SharedHostConfig::default().max_fps, supports_cylinder)
            }
        };
        let host_config = SharedHostConfig::default();
        let effective_max_atlas_resolution = UVec2::new(
            host_config
                .max_atlas_resolution
                .x
                .min(max_atlas_resolution.x),
            host_config
                .max_atlas_resolution
                .y
                .min(max_atlas_resolution.y),
        );
        let next_overlay_id = saved_panels
            .iter()
            .map(|p| p.id.0)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let focused_panel = saved_panels.first().map(|p| p.id);

        let ui_motion = UiSurfaceKind::ALL
            .iter()
            .map(|&kind| (kind, MotionChannel::new(kind.motion_spec())))
            .collect();

        let initial_metrics_ms = saved_prefs.telemetry_refresh_rate.interval_ms();
        let mut manager = Self {
            session_start: Instant::now(),
            visible: false,
            streaming_active: false,
            supports_cylinder,
            device_max_atlas_resolution: max_atlas_resolution,
            device_max_fps: max_fps.max(1),
            max_atlas_resolution: effective_max_atlas_resolution,
            prefs: saved_prefs,
            host_config,
            layout_store,
            storage_dir,
            next_overlay_id,
            panels: saved_panels,
            panel_extras: saved_extras,
            panel_motion: HashMap::new(),
            focused_panel,
            atlas_layout: None,
            available_sources: Vec::new(),
            system_status: HostSystemStatus::default(),
            hmd_battery_percent: None,
            voice_status: VoiceStatus::Disabled,
            notifications: VecDeque::new(),
            latest_metrics: StreamMetricsSnapshot::default(),
            latency_history: VecDeque::with_capacity(METRICS_HISTORY_LEN),
            fps_history: VecDeque::with_capacity(METRICS_HISTORY_LEN),
            metrics_open: false,
            metrics_pinned: false,
            metrics_pose: Pose::IDENTITY,
            global_settings_open: false,
            global_settings_hidden_by_toggle: false,
            global_settings_tab: SettingsTab::General,
            global_settings_pose: Pose::IDENTITY,
            low_battery_alerted: false,
            next_local_notif_id: 900_000,
            ray_filters: [OneEuroRayFilter::default(); 2],
            click_anchor: [None; 2],
            last_sent_panel_uv: [None; 2],
            wrist_gaze_enter_since: None,
            wrist_visible_until: None,
            wrist_menu_open: false,
            settings_panel: None,
            settings_anchor_height_m: None,
            picker_panel: None,
            picker_page: 0,
            key_surfaces: std::array::from_fn(|_| KeySurfaceRuntime::new()),
            keyboard_tilt_rad: 0.0,
            vkeys: VirtualKeyboard::new(),
            last_sent_volume: -1.0,
            ui_motion,
            last_ui_poses: HashMap::new(),
            last_ui_sizes: HashMap::new(),
            reticle_press: [TactilePress::new(); 2],
            hovered_ui: [None; 2],
            surface_sigs: HashMap::new(),
            last_notif_ids: Vec::new(),
            input_mask: InputMaskState::new(),
            prev_primary: [false; 2],
            prev_secondary: [false; 2],
            active_mouse_btn: [None; 2],
            touch_contacts: [None; 2],
            prev_toggle_btn: false,
            prev_quick_tap: false,
            last_quick_tap_time: None,
            bare_hands: [BareHandTracker::default(); 2],
            torso_yaw: TorsoYaw::default(),
            prev_grab_held: [false; 2],
            grab: None,
            active_ui_slider: [None; 2],
            active_lasers: [None; 2],
            hovered_panel: [None; 2],
            panel_cursor_owner: HashMap::new(),
            pending_packets: vec![
                OverlayClientPacket::RequestSources,
            ],
            pending_metrics_interval_ms: Some(initial_metrics_ms),
            pending_feedback: Vec::new(),
            last_hover_feedback: [None; 2],
            last_slider_detent: [None; 2],
            last_error: load_error,
            layout_feedback: None,
            global_slider_dirty: false,
            scale_request_pending: false,
        };
        if let Some(error) = manager.last_error.clone() {
            manager.push_local_notification("ALVR Overlay", "Overlay Error", &error);
        }
        manager
    }

    /// Returns the display-scale adjustment state reported by the host for `panel`'s source.
    fn scale_state_for(&self, panel: &OverlayPanelConfig) -> Option<SourceScaleState> {
        self.available_sources
            .iter()
            .find(|s| s.id == panel.source_id)?
            .scale_state
    }

    pub fn is_visible(&self) -> bool {
        self.visible
    }

    /// Records an error and shows it as a local toast so failures are visible inside VR.
    fn report_error(&mut self, message: impl Into<String>) {
        let message = message.into();
        if self.last_error.as_deref() == Some(message.as_str()) {
            return;
        }
        self.last_error = Some(message.clone());
        self.push_local_notification("ALVR Overlay", "Overlay Error", &message);
    }

    pub fn atlas_layout_version(&self) -> Option<u64> {
        self.atlas_layout.as_ref().map(|layout| layout.layout_version)
    }

    /// Drains queued haptic and sound feedback events emitted since the last call.
    pub fn take_feedback(&mut self) -> Vec<UiFeedbackEvent> {
        std::mem::take(&mut self.pending_feedback)
    }

    fn emit_feedback(&mut self, cue: UiFeedbackCue, hand: Option<HandSide>) {
        if let Some(ev) = cue.resolve(hand, self.prefs.ui_haptics, self.prefs.ui_sounds) {
            self.pending_feedback.push(ev);
        }
    }

    pub fn set_hmd_battery(&mut self, percent: u8) {
        let clamped = percent.min(100);
        self.hmd_battery_percent = Some(clamped);
        let warn_pct = self.prefs.low_battery_warn_pct;
        if warn_pct > 0 && clamped <= warn_pct {
            if !self.low_battery_alerted {
                self.low_battery_alerted = true;
                self.push_local_notification(
                    "ALVR Battery",
                    "HMD Battery Low",
                    &format!("Headset battery is at {clamped}%"),
                );
                self.emit_feedback(UiFeedbackCue::Notification, None);
            }
        } else if clamped > warn_pct.saturating_add(5) {
            self.low_battery_alerted = false;
        }
    }

    fn push_local_notification(&mut self, app_name: &str, title: &str, body: &str) {
        self.next_local_notif_id += 1;
        self.notifications.push_back((
            HostNotification {
                id: self.next_local_notif_id,
                app_name: app_name.to_owned(),
                title: title.to_owned(),
                body: body.to_owned(),
            },
            Instant::now(),
        ));
    }

    fn watch_size_m(&self) -> Vec2 {
        WRIST_SIZE_M * self.prefs.wrist_scale.clamp(0.8, 1.3)
    }

    fn wrist_menu_size_m(&self) -> Vec2 {
        WRIST_MENU_SIZE_M * self.prefs.wrist_scale.clamp(0.8, 1.3)
    }

    fn key_surface(&self, surface: KeySurface) -> &KeySurfaceRuntime {
        &self.key_surfaces[surface.index()]
    }

    fn key_surface_mut(&mut self, surface: KeySurface) -> &mut KeySurfaceRuntime {
        &mut self.key_surfaces[surface.index()]
    }

    fn key_surface_size_m(&self, surface: KeySurface) -> Vec2 {
        let base = match surface {
            KeySurface::Keyboard => match self.prefs.keyboard_mode {
                KeyboardMode::Compact => KEYBOARD_COMPACT_SIZE_M,
                KeyboardMode::FullSize => KEYBOARD_FULL_SIZE_M,
            },
            KeySurface::Numpad => NUMPAD_SIZE_M,
        };
        base * self.prefs.keyboard_scale.clamp(0.75, 1.3)
    }

    fn voice_status_hash(&self) -> u64 {
        match &self.voice_status {
            VoiceStatus::Disabled => 1,
            VoiceStatus::NeedsModel => 2,
            VoiceStatus::Downloading { model, progress } => hash_values(&[
                3,
                *model as u64,
                ((*progress * 100.0).round() as i64) as u64,
            ]),
            VoiceStatus::Idle { model } => hash_values(&[4, *model as u64]),
            VoiceStatus::Listening => 5,
            VoiceStatus::Transcribing => 6,
            VoiceStatus::Error(msg) => hash_values(&[7, hash_str(msg)]),
        }
    }

    fn key_surface_base_sig(&self, surface: KeySurface) -> u64 {
        match surface {
            KeySurface::Keyboard => hash_values(&[
                self.prefs.keyboard_mode as u64,
                self.prefs.keyboard_layout as u64,
                self.vkeys.indicator_hash(),
                self.key_surface(KeySurface::Keyboard).move_locked as u64,
                self.key_surface(KeySurface::Numpad).open as u64,
                self.voice_status_hash(),
            ]),
            KeySurface::Numpad => hash_values(&[
                0x4E50,
                self.key_surface(KeySurface::Numpad).move_locked as u64,
            ]),
        }
    }

    /// Snapshot of the buttons for `surface` using the same generation path as the renderer,
    /// without mutating the cache (used by the read-only test/harness API).
    fn key_surface_buttons_snapshot(&self, surface: KeySurface) -> Vec<UiButton<KeyAction>> {
        build_key_buttons(surface, &self.key_surface_params(surface))
    }

    fn key_surface_params(&self, surface: KeySurface) -> KeySurfaceParams<'_> {
        match surface {
            KeySurface::Keyboard => KeySurfaceParams {
                mode: self.prefs.keyboard_mode,
                layout: self.prefs.keyboard_layout,
                mods: self.modifier_indicators(),
                move_locked: self.key_surface(KeySurface::Keyboard).move_locked,
                numpad_open: self.key_surface(KeySurface::Numpad).open,
                voice_status: &self.voice_status,
            },
            KeySurface::Numpad => KeySurfaceParams::numpad(
                self.key_surface(KeySurface::Numpad).move_locked,
                &self.voice_status,
            ),
        }
    }

    fn ensure_key_surface_buttons(&mut self, surface: KeySurface) -> u64 {
        let sig = self.key_surface_base_sig(surface);
        let buttons_dirty = {
            let rt = self.key_surface(surface);
            sig != rt.button_sig || rt.buttons.is_empty()
        };
        if buttons_dirty {
            let buttons = self.key_surface_buttons_snapshot(surface);
            let rt = self.key_surface_mut(surface);
            rt.button_sig = sig;
            rt.buttons = buttons;
        }
        sig
    }

    fn persist_prefs(&mut self) {
        if let Some(dir) = &self.storage_dir {
            if let Err(e) = storage::save_prefs(dir, &self.prefs) {
                self.report_error(e);
            }
        }
    }

    fn sync_shared_host_config(&mut self) {
        self.host_config.max_fps = self.prefs.max_fps;
        self.host_config.notifications_enabled = self.prefs.notifications_enabled;
        self.pending_packets
            .push(OverlayClientPacket::UpdateSharedHostConfig {
                max_fps: self.prefs.max_fps,
                notifications_enabled: self.prefs.notifications_enabled,
            });
    }

    /// Effective frame-rate cap: the host setting intersected with the device limit.
    fn effective_max_fps(&self) -> u32 {
        self.prefs.max_fps.min(self.device_max_fps).max(1)
    }

    fn layout_feedback_state(&self, now: Instant) -> Option<LayoutSlotFeedback> {
        let (ts, fb) = self.layout_feedback?;
        (now.saturating_duration_since(ts) < SAVE_FEEDBACK_DURATION).then_some(fb)
    }

    fn save_layout_slot(&mut self, slot: usize, now: Instant) {
        self.layout_store
            .set_slot(slot, &self.panels, &self.panel_extras);
        let result = if let Some(dir) = &self.storage_dir {
            storage::save_layout_store(dir, &self.layout_store)
        } else {
            Ok(())
        };
        match result {
            Ok(()) => {
                self.layout_feedback = Some((now, LayoutSlotFeedback::Saved(slot)));
                self.push_local_notification(
                    "ALVR Overlay",
                    &format!("Layout Slot {} Saved", slot + 1),
                    &format!("Saved {} panel(s)", self.panels.len()),
                );
            }
            Err(err) => {
                self.layout_feedback = Some((now, LayoutSlotFeedback::Error(slot)));
                self.last_error = Some(err.clone());
                self.push_local_notification("ALVR Overlay", "Layout Save Failed", &err);
            }
        }
    }

    fn load_layout_slot(&mut self, slot: usize, now: Instant) {
        let Some((panels, extras)) = self.layout_store.get_slot(slot) else {
            self.push_local_notification(
                "ALVR Overlay",
                &format!("Slot {} is Empty", slot + 1),
                "Save a layout to this slot first",
            );
            return;
        };
        self.layout_store.active_slot = slot;
        if let Some(dir) = &self.storage_dir {
            let _ = storage::save_layout_store(dir, &self.layout_store);
        }
        let count = panels.len();
        self.next_overlay_id = panels
            .iter()
            .map(|p| p.id.0)
            .max()
            .unwrap_or(0)
            .saturating_add(1)
            .max(self.next_overlay_id);
        self.focused_panel = panels.first().map(|p| p.id);
        self.panels = panels;
        self.panel_extras = extras;
        self.panel_motion.clear();
        self.panel_cursor_owner.clear();
        self.close_panel_popovers();
        self.visible = true;
        self.sync_active_tiles();
        self.update_streaming_state();
        self.layout_feedback = Some((now, LayoutSlotFeedback::Loaded(slot)));
        self.push_local_notification(
            "ALVR Overlay",
            &format!("Layout Slot {} Loaded", slot + 1),
            &format!("Restored {count} panel(s)"),
        );
    }

    fn clear_layout_slot(&mut self, slot: usize, now: Instant) {
        self.layout_store.clear_slot(slot);
        if let Some(dir) = &self.storage_dir {
            let _ = storage::save_layout_store(dir, &self.layout_store);
        }
        self.layout_feedback = Some((now, LayoutSlotFeedback::Cleared(slot)));
        self.push_local_notification(
            "ALVR Overlay",
            &format!("Layout Slot {} Cleared", slot + 1),
            "Preset removed",
        );
    }

    fn notif_size_m(&self) -> Vec2 {
        NOTIF_SIZE_M * self.prefs.notification_scale.clamp(0.75, 1.3)
    }

    fn watch_host_wrist(&self, left_wrist: Option<Pose>, right_wrist: Option<Pose>) -> Option<Pose> {
        match self.prefs.dominant_hand {
            DominantHand::Right => left_wrist,
            DominantHand::Left => right_wrist,
        }
    }

    pub fn active_lasers(&self) -> [Option<LaserVisual>; 2] {
        self.active_lasers
    }

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    fn extras_for(&self, id: OverlayId) -> PanelUiExtras {
        self.panel_extras
            .get(&id)
            .copied()
            .unwrap_or_else(PanelUiExtras::new)
    }

    fn panel_want_shown(&self, panel: &OverlayPanelConfig) -> bool {
        self.visible || self.extras_for(panel.id).pinned
    }

    fn any_panel_wanted(&self) -> bool {
        self.panels.iter().any(|p| self.panel_want_shown(p))
    }

    fn default_panel_shape(&self) -> OverlayShape {
        if self.prefs.default_curved && self.supports_cylinder {
            OverlayShape::Cylinder {
                central_angle: CYLINDER_DEFAULT_ANGLE_RAD,
            }
        } else {
            OverlayShape::Quad
        }
    }

    fn update_streaming_state(&mut self) {
        let should_stream = self.any_panel_wanted();
        if should_stream != self.streaming_active {
            self.streaming_active = should_stream;
            if should_stream {
                self.sync_active_tiles();
            }
            self.pending_packets
                .push(OverlayClientPacket::SetStreamingActive(should_stream));
        }
    }

    fn tick_ui_motion(&mut self, kind: UiSurfaceKind, now: Instant, want_open: bool) -> (f32, bool, MotionSpec) {
        let reduced = self.prefs.reduced_motion;
        let ch = self
            .ui_motion
            .entry(kind)
            .or_insert_with(|| MotionChannel::new(kind.motion_spec()));
        if reduced {
            ch.snap(want_open, now);
            (ch.eased(), want_open, ch.spec())
        } else {
            let p = ch.update(now, want_open);
            (p, ch.is_visible(), ch.spec())
        }
    }

    fn source_labels_for(&self, panel: &OverlayPanelConfig) -> (String, String) {
        if let Some(info) = self
            .available_sources
            .iter()
            .find(|s| s.id == panel.source_id)
        {
            let tag = match info.kind {
                CaptureSourceKind::Window => "Window".into(),
                CaptureSourceKind::Monitor if info.is_primary => "Primary".into(),
                CaptureSourceKind::Monitor => format!("{}p", info.resolution.y),
            };
            return (info.title.clone(), tag);
        }
        let title = if panel.source_title.is_empty() {
            format!("Source {:X}", panel.source_id.0)
        } else {
            panel.source_title.clone()
        };
        (title, "Unavailable".into())
    }

    pub fn handle_server_packet(&mut self, packet: OverlayServerPacket, head_pose: Pose) {
        match packet {
            OverlayServerPacket::AvailableSources(sources) => {
                for panel in &mut self.panels {
                    if let Some(info) = sources.iter().find(|s| s.id == panel.source_id) {
                        panel.source_title = info.title.clone();
                    }
                }
                // The host answers scale/resize requests with fresh sources.
                self.scale_request_pending = false;
                self.available_sources = sources;
                if self.visible && self.panels.is_empty() {
                    self.add_primary_panel(head_pose);
                } else if self.any_panel_wanted() {
                    self.update_streaming_state();
                }
            }
            OverlayServerPacket::AtlasLayout(layout) => {
                self.atlas_layout = Some(layout);
            }
            OverlayServerPacket::SystemStatus(status) => {
                self.system_status = status;
            }
            OverlayServerPacket::HostConfig(cfg) => {
                let previous_effective_fps = self.effective_max_fps();
                let effective_resolution = UVec2::new(
                    cfg.max_atlas_resolution
                        .x
                        .min(self.device_max_atlas_resolution.x),
                    cfg.max_atlas_resolution
                        .y
                        .min(self.device_max_atlas_resolution.y),
                );
                let res_changed = effective_resolution.x >= 160
                    && effective_resolution.y >= 160
                    && self.max_atlas_resolution != effective_resolution;
                if res_changed {
                    self.max_atlas_resolution = effective_resolution;
                }
                self.host_config = cfg.clone();
                self.prefs.max_fps = cfg.max_fps;
                self.prefs.notifications_enabled = cfg.notifications_enabled;
                let fps_changed = previous_effective_fps != self.effective_max_fps();
                self.persist_prefs();
                if (fps_changed || res_changed) && self.streaming_active {
                    self.sync_active_tiles();
                }
            }
            OverlayServerPacket::VoiceStatus(status) => {
                self.voice_status = status;
            }
            OverlayServerPacket::Notification(notif) => {
                if self.prefs.notifications_enabled {
                    self.notifications.push_back((notif, Instant::now()));
                    self.emit_feedback(UiFeedbackCue::Notification, None);
                }
            }
            OverlayServerPacket::Error(msg) => {
                self.scale_request_pending = false;
                self.report_error(msg);
            }
            OverlayServerPacket::DecoderConfig(_) => {}
        }
    }

    pub fn handle_stream_metrics(&mut self, snapshot: StreamMetricsSnapshot) {
        self.latest_metrics = snapshot;
        self.latency_history.push_back(snapshot.total_latency_ms);
        while self.latency_history.len() > METRICS_HISTORY_LEN {
            self.latency_history.pop_front();
        }
        self.fps_history.push_back(snapshot.client_fps);
        while self.fps_history.len() > METRICS_HISTORY_LEN {
            self.fps_history.pop_front();
        }
    }

    /// Returns the requested live-telemetry interval when it has changed since the last call.
    pub fn take_metrics_interval_request(&mut self) -> Option<u32> {
        self.pending_metrics_interval_ms.take()
    }

    fn add_primary_panel(&mut self, head_pose: Pose) -> bool {
        if self.panels.len() >= MAX_PANELS {
            return false;
        }
        let Some(primary) = self
            .available_sources
            .iter()
            .find(|s| s.is_primary)
            .or_else(|| self.available_sources.first())
            .cloned()
        else {
            self.pending_packets
                .push(OverlayClientPacket::RequestSources);
            return false;
        };

        let id = OverlayId(self.next_overlay_id);
        self.next_overlay_id += 1;
        let mut pose = spawn_pose_in_front_of_head(head_pose, 1.35, self.prefs.orientation_mode);
        if !self.panels.is_empty() {
            let offset = (self.panels.len() as f32) * 0.16;
            pose.position += pose.orientation * Vec3::new(offset, 0.0, 0.0);
            pose.orientation = face_viewer(pose.position, head_pose, self.prefs.orientation_mode);
        }
        self.panels.push(OverlayPanelConfig {
            id,
            source_id: primary.id,
            source_title: primary.title.clone(),
            anchor: OverlayAnchor::World,
            local_pose: pose,
            width_meters: self.prefs.default_width_m,
            shape: self.default_panel_shape(),
            opacity: 1.0,
            interactive: true,
        });
        self.focused_panel = Some(id);
        self.visible = true;
        self.sync_active_tiles();
        self.update_streaming_state();
        true
    }

    pub fn toggle_visibility(&mut self, head_pose: Pose) {
        self.visible = !self.visible;
        self.emit_feedback(
            if self.visible {
                UiFeedbackCue::OverlayShow
            } else {
                UiFeedbackCue::OverlayHide
            },
            Some(HandSide::Left),
        );
        if self.visible {
            if std::mem::take(&mut self.global_settings_hidden_by_toggle) {
                self.global_settings_open = true;
            }
            for surface in KeySurface::ALL {
                let rt = self.key_surface_mut(surface);
                if std::mem::take(&mut rt.hidden_by_toggle) {
                    rt.open = true;
                }
            }
            if self.panels.is_empty() {
                self.add_primary_panel(head_pose);
            } else {
                if self.prefs.auto_recenter_on_show {
                    self.recenter_world_panels(head_pose);
                }
                self.sync_active_tiles();
                self.update_streaming_state();
            }
            return;
        } else {
            self.grab = None;
            self.active_ui_slider = [None; 2];
            self.release_held_keys();
            self.close_panel_popovers();
            if self.prefs.keyboard_auto_hide {
                for surface in KeySurface::ALL {
                    let rt = self.key_surface_mut(surface);
                    if rt.open {
                        rt.open = false;
                        rt.hidden_by_toggle = true;
                    }
                }
            }
            if self.global_settings_open {
                self.global_settings_open = false;
                self.global_settings_hidden_by_toggle = true;
            }
            self.hovered_panel = [None; 2];
            self.active_lasers = [None; 2];
            self.panel_cursor_owner.clear();
        }
        self.update_streaming_state();
    }

    fn recenter_world_panels(&mut self, head_pose: Pose) {
        let world_indices: Vec<usize> = self
            .panels
            .iter()
            .enumerate()
            .filter(|(_, p)| p.anchor == OverlayAnchor::World && !self.extras_for(p.id).move_locked)
            .map(|(i, _)| i)
            .collect();
        let count = world_indices.len();
        let base = spawn_pose_in_front_of_head(head_pose, 1.35, self.prefs.orientation_mode);
        let fan_axis = (base.orientation * Vec3::Y).normalize_or_zero();
        for (slot, panel_idx) in world_indices.into_iter().enumerate() {
            let offset_angle = if count <= 1 {
                0.0
            } else {
                (slot as f32 - (count as f32 - 1.0) * 0.5) * 0.52
            };
            let rot = Quat::from_axis_angle(fan_axis, -offset_angle);
            let dir = rot * (base.position - head_pose.position);
            let pos = head_pose.position + dir;
            self.panels[panel_idx].local_pose = Pose {
                orientation: face_viewer(pos, head_pose, self.prefs.orientation_mode),
                position: pos,
            };
        }
    }

    pub fn sync_active_tiles(&mut self) {
        let tiles: Vec<_> = self
            .panels
            .iter()
            .filter(|p| self.panel_want_shown(p))
            .map(|p| (p.id, p.source_id.clone()))
            .collect();
        self.pending_packets
            .push(OverlayClientPacket::SetActiveTiles {
                tiles,
                max_atlas_resolution: self.max_atlas_resolution,
                max_fps: self.effective_max_fps(),
            });
    }

    fn wrist_watch_pose(
        &self,
        head_pose: Pose,
        left_wrist: Option<Pose>,
        right_wrist: Option<Pose>,
    ) -> Option<Pose> {
        let wrist = self.watch_host_wrist(left_wrist, right_wrist)?;
        let [ox, oy, oz] = self.prefs.wrist_offset;
        let x_side = match self.prefs.dominant_hand {
            DominantHand::Right => ox,
            DominantHand::Left => -ox,
        };
        let pos = wrist.position + wrist.orientation * Vec3::new(x_side, oy, oz);
        Some(Pose {
            orientation: face_viewer(pos, head_pose, self.prefs.orientation_mode),
            position: pos,
        })
    }

    fn wrist_menu_pose(&self, watch_pose: Pose) -> Pose {
        let w_sz = self.watch_size_m();
        let m_sz = self.wrist_menu_size_m();
        let offset = watch_pose.orientation
            * Vec3::new(0.0, w_sz.y * 0.5 + m_sz.y * 0.5 + 0.012, 0.008);
        Pose {
            orientation: watch_pose.orientation,
            position: watch_pose.position + offset,
        }
    }

    fn panel_height_for(&self, id: OverlayId) -> Option<f32> {
        let panel = self.panels.iter().find(|p| p.id == id)?;
        let src_res = self.source_resolution_for(id);
        Some(panel_size_meters(panel.width_meters, src_res).y)
    }

    fn panel_sagitta_for(&self, panel: &OverlayPanelConfig, surface_width_m: f32) -> f32 {
        match panel.shape {
            OverlayShape::Cylinder { central_angle } if self.supports_cylinder => {
                cylinder_sagitta(panel.width_meters, central_angle, surface_width_m)
            }
            _ => 0.0,
        }
    }

    fn has_panel_popover_open(&self) -> bool {
        self.settings_panel.is_some() || self.picker_panel.is_some()
    }

    fn close_panel_popovers(&mut self) {
        self.settings_panel = None;
        self.settings_anchor_height_m = None;
        self.picker_panel = None;
    }

    fn toolbar_placement_for_panel(
        &self,
        panel: &OverlayPanelConfig,
        head_pose: Pose,
        left_wrist: Option<Pose>,
        right_wrist: Option<Pose>,
        panel_height_m: f32,
    ) -> Option<ToolbarPlacement> {
        let world_pose = resolve_panel_world_pose(
            panel.anchor,
            panel.local_pose,
            head_pose,
            left_wrist,
            right_wrist,
        )?;
        let bottom_edge =
            world_pose.position + world_pose.orientation * Vec3::new(0.0, -panel_height_m * 0.5, 0.0);
        let scale = ui_distance_scale(bottom_edge, head_pose.position);
        let tb_size = TOOLBAR_SIZE_M * scale;
        let sagitta = self.panel_sagitta_for(panel, tb_size.x);
        let offset = world_pose.orientation
            * Vec3::new(
                0.0,
                -(panel_height_m * 0.5 + tb_size.y * 0.5 + 0.012 * scale),
                0.028 * scale + sagitta,
            );
        Some(ToolbarPlacement {
            panel_id: panel.id,
            pose: Pose {
                orientation: world_pose.orientation,
                position: world_pose.position + offset,
            },
            size: tb_size,
            scale,
            sagitta,
        })
    }

    fn toolbar_pose_for_focused(
        &self,
        head_pose: Pose,
        left_wrist: Option<Pose>,
        right_wrist: Option<Pose>,
    ) -> Option<ToolbarPlacement> {
        if !self.visible {
            return None;
        }
        let panel_id = self
            .focused_panel
            .or_else(|| self.panels.first().map(|p| p.id))?;
        let panel = self.panels.iter().find(|p| p.id == panel_id)?;
        let src_res = self.source_resolution_for(panel.id);
        let size = panel_size_meters(panel.width_meters, src_res);
        self.toolbar_placement_for_panel(panel, head_pose, left_wrist, right_wrist, size.y)
    }

    fn popover_pose_above_rail(
        &self,
        panel: &OverlayPanelConfig,
        rail: ToolbarPlacement,
        base_popover_size: Vec2,
    ) -> (Pose, Vec2) {
        let pop_size = base_popover_size * rail.scale;
        let pop_sagitta = self.panel_sagitta_for(panel, pop_size.x);
        let extra_z = (pop_sagitta - rail.sagitta).max(0.0);
        let offset = rail.pose.orientation
            * Vec3::new(
                0.0,
                rail.size.y * 0.5 + pop_size.y * 0.5 + 0.014 * rail.scale,
                0.018 * rail.scale + extra_z,
            );
        (
            Pose {
                orientation: rail.pose.orientation,
                position: rail.pose.position + offset,
            },
            pop_size,
        )
    }

    fn settings_popover_pose(
        &self,
        head_pose: Pose,
        left_wrist: Option<Pose>,
        right_wrist: Option<Pose>,
    ) -> Option<(OverlayId, Pose, Vec2)> {
        let target_id = self.settings_panel?;
        let rail = self.toolbar_pose_for_focused(head_pose, left_wrist, right_wrist)?;
        if rail.panel_id != target_id {
            return None;
        }
        let panel = self.panels.iter().find(|p| p.id == target_id)?;
        let anchor_rail = match self.settings_anchor_height_m {
            Some((anchored_id, anchored_h)) if anchored_id == target_id => self
                .toolbar_placement_for_panel(panel, head_pose, left_wrist, right_wrist, anchored_h)
                .unwrap_or(rail),
            _ => rail,
        };
        let (pose, size) = self.popover_pose_above_rail(panel, anchor_rail, SETTINGS_SIZE_M);
        Some((target_id, pose, size))
    }

    fn picker_popover_pose(
        &self,
        head_pose: Pose,
        left_wrist: Option<Pose>,
        right_wrist: Option<Pose>,
    ) -> Option<(OverlayId, Pose, Vec2)> {
        let target_id = self.picker_panel?;
        let rail = self.toolbar_pose_for_focused(head_pose, left_wrist, right_wrist)?;
        if rail.panel_id != target_id {
            return None;
        }
        let panel = self.panels.iter().find(|p| p.id == target_id)?;
        let (pose, size) = self.popover_pose_above_rail(panel, rail, PICKER_SIZE_M);
        Some((target_id, pose, size))
    }

    fn notification_pose(&self, head_pose: Pose) -> Pose {
        let local = match self.prefs.notification_pos {
            NotifPosition::TopRight => Vec3::new(0.24, 0.16, -0.95),
            NotifPosition::TopCenter => Vec3::new(0.0, 0.21, -0.95),
            NotifPosition::BottomCenter => Vec3::new(0.0, -0.19, -0.95),
        };
        Pose {
            orientation: head_pose.orientation,
            position: head_pose.position + head_pose.orientation * local,
        }
    }

    fn wrist_watch_wanted(&self, now: Instant) -> bool {
        self.wrist_visible_until.is_some_and(|until| now <= until)
    }

    /// Resolves every UI surface's visibility policy, base placement/size and sort anchor once.
    ///
    /// This is the single source of truth consumed by the interaction raycast, the renderer, and
    /// the read-only `ui_buttons` test/harness API. The order matches the historical raycast
    /// priority (wrist surfaces first, then panel-attached popovers, key surfaces and panels).
    fn resolve_surfaces(
        &self,
        now: Instant,
        head_pose: Pose,
        left_wrist: Option<Pose>,
        right_wrist: Option<Pose>,
    ) -> Vec<SurfacePlacement> {
        let toolbar_info = self.toolbar_pose_for_focused(head_pose, left_wrist, right_wrist);
        let settings_info = self.settings_popover_pose(head_pose, left_wrist, right_wrist);
        let picker_info = self.picker_popover_pose(head_pose, left_wrist, right_wrist);
        let watch_pose_live = self.wrist_watch_pose(head_pose, left_wrist, right_wrist);
        let want_watch = self.wrist_watch_wanted(now) && watch_pose_live.is_some();
        let wmenu_pose = watch_pose_live.map(|wp| self.wrist_menu_pose(wp));
        let want_wmenu = want_watch && self.wrist_menu_open;
        let kb_open = self.key_surface(KeySurface::Keyboard).open;
        let np_open = self.key_surface(KeySurface::Numpad).open;
        let kb_pose_now = self.key_surface(KeySurface::Keyboard).pose;
        let np_pose_now = self.key_surface(KeySurface::Numpad).pose;
        let kb_size = self.key_surface_size_m(KeySurface::Keyboard)
            * ui_distance_scale(kb_pose_now.position, head_pose.position);
        let np_size = self.key_surface_size_m(KeySurface::Numpad)
            * ui_distance_scale(np_pose_now.position, head_pose.position);
        let metrics_shown = self.metrics_open && (self.visible || self.metrics_pinned);
        let gs_open = self.global_settings_open;
        let metrics_size = METRICS_SIZE_M
            * ui_distance_scale(self.metrics_pose.position, head_pose.position);
        let gs_size = GLOBAL_SETTINGS_SIZE_M
            * ui_distance_scale(self.global_settings_pose.position, head_pose.position);
        let has_notifications = !self.notifications.is_empty();
        let watch_size = self.watch_size_m();
        let wmenu_size = self.wrist_menu_size_m();

        let cached_pose = |kind: UiSurfaceKind| self.last_ui_poses.get(&kind).copied();
        let cached_size = |kind: UiSurfaceKind| self.last_ui_sizes.get(&kind).copied();

        let mut out = Vec::with_capacity(10);
        out.push(SurfacePlacement {
            kind: UiSurfaceKind::WristWatch,
            pose: watch_pose_live.or_else(|| cached_pose(UiSurfaceKind::WristWatch)),
            size_meters: watch_size,
            owner: None,
            want_open: want_watch,
            hit_test: want_watch,
            live_pose: watch_pose_live.is_some(),
            live_size: false,
            sort_anchor: SurfaceSortAnchor::OwnPose,
        });
        out.push(SurfacePlacement {
            kind: UiSurfaceKind::WristMenu,
            pose: wmenu_pose.or_else(|| cached_pose(UiSurfaceKind::WristMenu)),
            size_meters: wmenu_size,
            owner: None,
            want_open: want_wmenu,
            hit_test: want_wmenu,
            live_pose: watch_pose_live.is_some(),
            live_size: false,
            sort_anchor: SurfaceSortAnchor::AfterSurface {
                kind: UiSurfaceKind::WristWatch,
                bias: 0.01,
            },
        });
        out.push(SurfacePlacement {
            kind: UiSurfaceKind::Toolbar,
            pose: toolbar_info
                .map(|tb| tb.pose)
                .or_else(|| cached_pose(UiSurfaceKind::Toolbar)),
            size_meters: toolbar_info
                .map(|tb| tb.size)
                .or_else(|| cached_size(UiSurfaceKind::Toolbar))
                .unwrap_or(TOOLBAR_SIZE_M),
            owner: toolbar_info.map(|tb| tb.panel_id),
            want_open: toolbar_info.is_some(),
            hit_test: toolbar_info.is_some(),
            live_pose: toolbar_info.is_some(),
            live_size: toolbar_info.is_some(),
            sort_anchor: match toolbar_info {
                Some(tb) => SurfaceSortAnchor::Panel {
                    id: tb.panel_id,
                    bias: 0.01,
                },
                None => SurfaceSortAnchor::OwnPose,
            },
        });
        out.push(SurfacePlacement {
            kind: UiSurfaceKind::PanelSettings,
            pose: settings_info
                .map(|(_, p, _)| p)
                .or_else(|| cached_pose(UiSurfaceKind::PanelSettings)),
            size_meters: settings_info
                .map(|(_, _, sz)| sz)
                .or_else(|| cached_size(UiSurfaceKind::PanelSettings))
                .unwrap_or(SETTINGS_SIZE_M),
            owner: settings_info.map(|(id, _, _)| id),
            want_open: settings_info.is_some(),
            hit_test: settings_info.is_some(),
            live_pose: settings_info.is_some(),
            live_size: settings_info.is_some(),
            sort_anchor: match settings_info {
                Some((id, _, _)) => SurfaceSortAnchor::Panel { id, bias: 0.02 },
                None => SurfaceSortAnchor::OwnPose,
            },
        });
        out.push(SurfacePlacement {
            kind: UiSurfaceKind::SourcePicker,
            pose: picker_info
                .map(|(_, p, _)| p)
                .or_else(|| cached_pose(UiSurfaceKind::SourcePicker)),
            size_meters: picker_info
                .map(|(_, _, sz)| sz)
                .or_else(|| cached_size(UiSurfaceKind::SourcePicker))
                .unwrap_or(PICKER_SIZE_M),
            owner: picker_info.map(|(id, _, _)| id),
            want_open: picker_info.is_some(),
            hit_test: picker_info.is_some(),
            live_pose: picker_info.is_some(),
            live_size: picker_info.is_some(),
            sort_anchor: match picker_info {
                Some((id, _, _)) => SurfaceSortAnchor::Panel { id, bias: 0.02 },
                None => SurfaceSortAnchor::OwnPose,
            },
        });
        out.push(SurfacePlacement {
            kind: UiSurfaceKind::Keyboard,
            pose: if kb_open {
                Some(kb_pose_now)
            } else {
                cached_pose(UiSurfaceKind::Keyboard)
            },
            size_meters: kb_size,
            owner: None,
            want_open: kb_open,
            hit_test: kb_open,
            live_pose: kb_open,
            live_size: false,
            sort_anchor: SurfaceSortAnchor::OwnPose,
        });
        out.push(SurfacePlacement {
            kind: UiSurfaceKind::Numpad,
            pose: if np_open {
                Some(np_pose_now)
            } else {
                cached_pose(UiSurfaceKind::Numpad)
            },
            size_meters: np_size,
            owner: None,
            want_open: np_open,
            hit_test: np_open,
            live_pose: np_open,
            live_size: false,
            sort_anchor: SurfaceSortAnchor::OwnPose,
        });
        out.push(SurfacePlacement {
            kind: UiSurfaceKind::Metrics,
            pose: if metrics_shown {
                Some(self.metrics_pose)
            } else {
                cached_pose(UiSurfaceKind::Metrics)
            },
            size_meters: metrics_size,
            owner: None,
            want_open: metrics_shown,
            hit_test: metrics_shown,
            live_pose: metrics_shown,
            live_size: false,
            sort_anchor: SurfaceSortAnchor::OwnPose,
        });
        out.push(SurfacePlacement {
            kind: UiSurfaceKind::GlobalSettings,
            pose: if gs_open {
                Some(self.global_settings_pose)
            } else {
                cached_pose(UiSurfaceKind::GlobalSettings)
            },
            size_meters: gs_size,
            owner: None,
            want_open: gs_open,
            hit_test: gs_open,
            live_pose: gs_open,
            live_size: false,
            sort_anchor: SurfaceSortAnchor::OwnPose,
        });
        out.push(SurfacePlacement {
            kind: UiSurfaceKind::Notification,
            pose: if has_notifications {
                Some(self.notification_pose(head_pose))
            } else {
                cached_pose(UiSurfaceKind::Notification)
            },
            size_meters: self.notif_size_m(),
            owner: None,
            want_open: has_notifications,
            hit_test: false,
            live_pose: has_notifications,
            live_size: false,
            sort_anchor: SurfaceSortAnchor::OwnPose,
        });
        out
    }

    /// Resolves which hand drives `panel`'s desktop cursor this frame. The hand that already owns
    /// it keeps it as long as its laser stays on the panel, so the cursor follows whichever hand
    /// reached the panel first instead of the hand that moved last. A panel whose owner left is
    /// claimed by the hand currently on it.
    fn claim_panel_cursor(&mut self, panel: OverlayId, hand_idx: usize) -> usize {
        match self.panel_cursor_owner.get(&panel).copied() {
            Some(owner) if self.hovered_panel[owner].is_some_and(|(id, _)| id == panel) => owner,
            _ => {
                self.panel_cursor_owner.insert(panel, hand_idx);
                hand_idx
            }
        }
    }

    /// Click-lock deadzone in source pixels; `0.0` disables it.
    fn click_deadzone_px(
        &self,
        overlay_id: OverlayId,
        distance: f32,
        smooth_strength: f32,
        bare_hand: bool,
    ) -> f32 {
        let controller = if smooth_strength > 0.01 {
            4.0 + 8.0 * smooth_strength
        } else {
            0.0
        };
        if !bare_hand {
            return controller;
        }
        let width_m = self
            .panels
            .iter()
            .find(|p| p.id == overlay_id)
            .map_or(1.35, |p| p.width_meters.max(0.1));
        let px_per_m = self.source_resolution_for(overlay_id).x as f32 / width_m;
        controller.max(BARE_HAND_CLICK_DEADZONE_RAD * distance * px_per_m)
    }

    /// Click-lock micro-drag deadzone: prevents trigger-pull tremor from turning presses on small
    /// desktop controls into accidental micro-drags.
    fn stabilized_press_uv(
        &mut self,
        hand_idx: usize,
        overlay_id: OverlayId,
        uv: Vec2,
        deadzone_px: f32,
    ) -> Vec2 {
        let src_res = self.source_resolution_for(overlay_id);
        let Some((anc_id, anc_uv, drag_unlocked)) = &mut self.click_anchor[hand_idx] else {
            return uv;
        };
        if *anc_id != overlay_id || deadzone_px <= 0.0 {
            return uv;
        }
        if !*drag_unlocked {
            let delta_px =
                ((uv - *anc_uv) * Vec2::new(src_res.x as f32, src_res.y as f32)).length();
            *drag_unlocked = delta_px >= deadzone_px;
        }
        if *drag_unlocked { uv } else { *anc_uv }
    }

    /// Releases the mouse button a hand still holds when its laser leaves the panel.
    fn release_mouse_button(&mut self, hand_idx: usize) {
        if let Some(button) = self.active_mouse_btn[hand_idx].take()
            && let Some((overlay_id, hit)) = self.hovered_panel[hand_idx]
        {
            self.pending_packets.push(OverlayClientPacket::Pointer(
                OverlayPointerEvent::Button {
                    overlay_id,
                    uv: hit.uv,
                    button,
                    pressed: false,
                },
            ));
        }
    }

    /// Replaces the laser, trigger and grip of hands without a controller by their gestures.
    fn apply_bare_hand_gestures(
        &mut self,
        now: Instant,
        head_pose: Pose,
        hands: &mut [HandOverlayInput; 2],
    ) {
        self.torso_yaw.update(head_pose);
        for (hand_idx, side) in [HandSide::Left, HandSide::Right].into_iter().enumerate() {
            let hand = &mut hands[hand_idx];
            let Some(joints) = &hand.bare_hand else {
                self.bare_hands[hand_idx] = BareHandTracker::default();
                continue;
            };
            let input =
                self.bare_hands[hand_idx].update(now, side, joints, head_pose, &self.torso_yaw);
            hand.aim_pose = input.aim_pose;
            hand.primary_trigger = input.pinch_strength;
            hand.primary_click = input.pinching;
            hand.grab_held = input.grabbing;
        }
    }

    /// While a toolbar popover (PanelSettings / SourcePicker) is open, a press outside of it only
    /// dismisses it. Returns whether the press was consumed that way.
    fn dismiss_popovers_by_press(&mut self, side: HandSide) -> bool {
        if !self.has_panel_popover_open() {
            return false;
        }
        self.close_panel_popovers();
        self.emit_feedback(UiFeedbackCue::ToggleOff, Some(side));
        true
    }

    /// Direct secondary button (Left Y / Right B) right-clicks and the thumbstick scrolls.
    fn send_secondary_and_scroll(
        &mut self,
        hand_idx: usize,
        side: HandSide,
        overlay_id: OverlayId,
        uv: Vec2,
        hand: &HandOverlayInput,
    ) {
        if hand.secondary_click != self.prev_secondary[hand_idx] {
            self.pending_packets.push(OverlayClientPacket::Pointer(
                OverlayPointerEvent::Button {
                    overlay_id,
                    uv,
                    button: MouseButton::Right,
                    pressed: hand.secondary_click,
                },
            ));
            if hand.secondary_click {
                self.emit_feedback(UiFeedbackCue::PanelClick, Some(side));
            }
        }
        if hand.stick.length_squared() > 0.04 {
            let spd = self.prefs.scroll_speed;
            self.pending_packets.push(OverlayClientPacket::Pointer(
                OverlayPointerEvent::Scroll {
                    overlay_id,
                    uv,
                    delta_x: hand.stick.x * spd,
                    delta_y: hand.stick.y * spd,
                },
            ));
        }
    }

    /// Moves a hand's finger to `target`, putting it down or lifting it as needed.
    fn sync_touch_contact(
        &mut self,
        now: Instant,
        hand_idx: usize,
        target: Option<(OverlayId, Vec2)>,
    ) {
        let contact = hand_idx as u32;
        let previous = self.touch_contacts[hand_idx];
        let event = match (previous, target) {
            (None, None) => return,
            (Some(_), None) => OverlayTouchEvent::Up { contact },
            (None, Some((overlay_id, uv))) => OverlayTouchEvent::Down {
                overlay_id,
                contact,
                uv,
            },
            (Some(prev), Some((overlay_id, uv))) => {
                if (uv - prev.uv).length_squared() < 1e-8
                    && now.saturating_duration_since(prev.sent_at) < TOUCH_REPEAT_INTERVAL
                {
                    return;
                }
                OverlayTouchEvent::Move {
                    overlay_id,
                    contact,
                    uv,
                }
            }
        };
        self.touch_contacts[hand_idx] = target.map(|(panel, uv)| TouchContact {
            panel,
            uv,
            sent_at: now,
        });
        self.pending_packets.push(OverlayClientPacket::Touch(event));
    }

    /// Updates interaction state at `stream_input_loop` cadence and returns:
    /// `(filtered_buttons_for_steamvr, outgoing_overlay_packets)`.
    pub fn update_interaction(
        &mut self,
        now: Instant,
        head_pose: Pose,
        mut hands: [HandOverlayInput; 2],
        raw_buttons: Vec<ButtonEntry>,
        classify_hand: impl Fn(u64) -> Option<HandSide>,
    ) -> (Vec<ButtonEntry>, Vec<OverlayClientPacket>) {
        self.apply_bare_hand_gestures(now, head_pose, &mut hands);
        let smooth_strength = (self.prefs.pointer_smoothing / 0.80).clamp(0.0, 1.0);
        // `(raw, smoothed)` laser per hand.
        let rays: [Option<(Ray, Ray)>; 2] = std::array::from_fn(|i| {
            let Some(aim_pose) = hands[i].aim_pose else {
                self.ray_filters[i].reset();
                return None;
            };
            let raw = Ray::from_openxr_pose(aim_pose);
            let smoothed =
                self.ray_filters[i].update(now, raw, smooth_strength, hands[i].primary_trigger);
            Some((raw, smoothed))
        });
        // A bare hand is often clenched while it does something else. It grabs only what it points
        // at when it closes, not what its laser touches later.
        let can_start_grab: [bool; 2] = std::array::from_fn(|i| {
            hands[i].grab_held && (hands[i].bare_hand.is_none() || !self.prev_grab_held[i])
        });
        self.prev_grab_held = hands.map(|hand| hand.grab_held);

        // 1a. Chord toggle (Left Squeeze + Left Stick Click)
        let toggle_btn = hands[0].toggle_button;
        if toggle_btn && !self.prev_toggle_btn {
            self.toggle_visibility(head_pose);
        }
        self.prev_toggle_btn = toggle_btn;

        // 1b. Quick ergonomic Double-Tap Left X toggle (within 360 ms)
        let quick_tap = hands[0].quick_toggle_tap;
        if quick_tap && !self.prev_quick_tap {
            if let Some(prev) = self.last_quick_tap_time
                && now.saturating_duration_since(prev) <= DOUBLE_TAP_WINDOW
            {
                self.last_quick_tap_time = None;
                self.toggle_visibility(head_pose);
            } else {
                self.last_quick_tap_time = Some(now);
            }
        }
        self.prev_quick_tap = quick_tap;

        // 2. Gaze-only Wrist Watch reveal (strict cone + dwell + angular hysteresis)
        let left_wrist = hands[0].wrist_pose;
        let right_wrist = hands[1].wrist_pose;
        let watch_pose_candidate = self.wrist_watch_pose(head_pose, left_wrist, right_wrist);
        let currently_visible = self.wrist_watch_wanted(now);

        if let Some(wp) = watch_pose_candidate {
            if currently_visible {
                let maintain_dot = self.prefs.glance_sensitivity.maintain_dot_threshold();
                let looking_at_watch = is_gazing_at_point(head_pose, wp.position, maintain_dot);
                let looking_at_menu = self.wrist_menu_open
                    && is_gazing_at_point(
                        head_pose,
                        self.wrist_menu_pose(wp).position,
                        maintain_dot,
                    );
                if looking_at_watch || looking_at_menu {
                    let until = now + WRIST_GAZE_EXIT_GRACE;
                    self.wrist_visible_until =
                        Some(self.wrist_visible_until.map_or(until, |prev| prev.max(until)));
                }
            } else {
                let enter_dot = self.prefs.glance_sensitivity.enter_dot_threshold();
                if is_gazing_at_point(head_pose, wp.position, enter_dot) {
                    let since = *self.wrist_gaze_enter_since.get_or_insert(now);
                    if now.saturating_duration_since(since) >= WRIST_GAZE_DWELL {
                        self.wrist_visible_until = Some(now + WRIST_GAZE_EXIT_GRACE);
                        self.wrist_gaze_enter_since = None;
                    }
                } else {
                    self.wrist_gaze_enter_since = None;
                }
            }
        } else {
            self.wrist_gaze_enter_since = None;
            self.wrist_visible_until = None;
        }
        if !self.wrist_watch_wanted(now) {
            self.wrist_menu_open = false;
        }

        // 3. Process active grab (move + Grip+Trigger forward/back scale + Both-Grips scale + stick depth/curve)
        if let Some(grab) = &mut self.grab {
            let hand_idx = grab.hand as usize;
            let other_idx = 1 - hand_idx;
            let hand = hands[hand_idx];
            let other_hand = hands[other_idx];

            if hand.grab_held
                && let Some(aim_pose) = hand.aim_pose
                && let Some((raw_ray, smoothed_ray)) = rays[hand_idx]
            {
                // Hand tracking is too noisy to attach a panel to it directly.
                let ray = if hand.bare_hand.is_some() {
                    smoothed_ray
                } else {
                    raw_ray
                };
                if hand.stick.y.abs() > 0.25 {
                    let (min_d, max_d, step) = if matches!(grab.target, GrabTarget::WristWatch) {
                        (0.10, 1.2, 0.02)
                    } else {
                        (0.45, 8.0, 0.02 * grab.distance.max(1.0))
                    };
                    grab.distance = (grab.distance + hand.stick.y * step).clamp(min_d, max_d);
                }

                match grab.target {
                    GrabTarget::WristWatch => {
                        let host_wrist = match self.prefs.dominant_hand {
                            DominantHand::Right => left_wrist,
                            DominantHand::Left => right_wrist,
                        };
                        if let Some(wrist) = host_wrist {
                            let new_pos =
                                ray.origin + ray.dir * grab.distance + grab.offset_in_world;
                            let local = wrist.orientation.inverse() * (new_pos - wrist.position);
                            let lx = local.x.clamp(-0.18, 0.18);
                            let ly = local.y.clamp(-0.10, 0.22);
                            let lz = local.z.clamp(-0.10, 0.20);
                            let stored_x = match self.prefs.dominant_hand {
                                DominantHand::Right => lx,
                                DominantHand::Left => -lx,
                            };
                            self.prefs.wrist_offset = [stored_x, ly, lz];
                            let until = now + WRIST_INTERACT_GRACE;
                            self.wrist_visible_until = Some(
                                self.wrist_visible_until
                                    .map_or(until, |prev| prev.max(until)),
                            );
                        }
                    }
                    GrabTarget::Panel(overlay_id) => {
                        if let Some(panel) = self.panels.iter_mut().find(|p| p.id == overlay_id) {
                            // Mode A: Single-Handed Grip + Trigger forward/back scale!
                            if hand.primary_click {
                                let (anchor_pos, base_w) =
                                    *grab.trigger_scale_anchor.get_or_insert((
                                        aim_pose.position,
                                        panel.width_meters,
                                    ));
                                let forward = (panel.local_pose.position - head_pose.position)
                                    .normalize_or_zero();
                                let delta_fwd = (aim_pose.position - anchor_pos).dot(forward);
                                // Moving hand forward enlarges, pulling hand back shrinks smoothly.
                                let scale = (1.0 + delta_fwd * 3.0).clamp(0.30, 4.0);
                                panel.width_meters =
                                    (base_w * scale).clamp(PANEL_MIN_WIDTH_M, PANEL_MAX_WIDTH_M);
                            } else {
                                if grab.trigger_scale_anchor.take().is_some() {
                                    // Re-anchor smoothly when exiting Trigger scale so panel never jumps
                                    let hit_pt = ray.origin + ray.dir * grab.distance;
                                    grab.offset_in_world = panel.local_pose.position - hit_pt;
                                }
                                let new_pos =
                                    ray.origin + ray.dir * grab.distance + grab.offset_in_world;
                                let ori = face_viewer(
                                    new_pos,
                                    head_pose,
                                    self.prefs.orientation_mode,
                                );
                                if panel.anchor == OverlayAnchor::World {
                                    panel.local_pose = Pose {
                                        orientation: ori,
                                        position: new_pos,
                                    };
                                }
                            }

                            // Mode B: Two-Handed Both-Grips spread/pinch resize
                            if other_hand.grab_held
                                && let Some(other_aim) = other_hand.aim_pose
                            {
                                let dist = aim_pose.position.distance(other_aim.position).max(0.08);
                                if let Some(base_dist) = grab.two_hand_base_dist {
                                    let scale = (dist / base_dist).clamp(0.35, 4.0);
                                    panel.width_meters = (grab.two_hand_base_width * scale)
                                        .clamp(PANEL_MIN_WIDTH_M, PANEL_MAX_WIDTH_M);
                                } else {
                                    grab.two_hand_base_dist = Some(dist);
                                    grab.two_hand_base_width = panel.width_meters;
                                }
                            } else {
                                grab.two_hand_base_dist = None;
                            }

                            // Stick X adjusts cylinder curvature while grabbing
                            if hand.stick.x.abs() > 0.25 && self.supports_cylinder {
                                let cur_angle = match panel.shape {
                                    OverlayShape::Cylinder { central_angle } => central_angle,
                                    OverlayShape::Quad => 0.0,
                                };
                                let next = (cur_angle + hand.stick.x * 0.025)
                                    .clamp(0.0, CYLINDER_MAX_ANGLE_RAD);
                                panel.shape = if next < CYLINDER_MIN_ANGLE_RAD {
                                    OverlayShape::Quad
                                } else {
                                    OverlayShape::Cylinder {
                                        central_angle: next,
                                    }
                                };
                            }
                        }
                    }
                    GrabTarget::Keyboard | GrabTarget::Numpad => {
                        let surface = if matches!(grab.target, GrabTarget::Keyboard) {
                            KeySurface::Keyboard
                        } else {
                            KeySurface::Numpad
                        };
                        let target_pose = &mut self.key_surfaces[surface.index()].pose;

                        // Mode A: Single-Handed Grip + Trigger forward/back scale
                        if hand.primary_click {
                            let (anchor_pos, base_scale) = *grab
                                .trigger_scale_anchor
                                .get_or_insert((aim_pose.position, self.prefs.keyboard_scale));
                            let forward =
                                (target_pose.position - head_pose.position).normalize_or_zero();
                            let delta_fwd = (aim_pose.position - anchor_pos).dot(forward);
                            let scale = (1.0 + delta_fwd * 3.0).clamp(0.30, 3.2);
                            self.prefs.keyboard_scale = (base_scale * scale).clamp(0.75, 1.3);
                        } else {
                            if grab.trigger_scale_anchor.take().is_some() {
                                let hit_pt = ray.origin + ray.dir * grab.distance;
                                grab.offset_in_world = target_pose.position - hit_pt;
                            }
                            let new_pos =
                                ray.origin + ray.dir * grab.distance + grab.offset_in_world;
                            let base_ori =
                                face_viewer(new_pos, head_pose, self.prefs.orientation_mode);
                            *target_pose = Pose {
                                orientation: (base_ori
                                    * Quat::from_rotation_x(self.keyboard_tilt_rad))
                                .normalize(),
                                position: new_pos,
                            };
                        }

                        // Mode B: Two-Handed Both-Grips spread/pinch resize
                        if other_hand.grab_held
                            && let Some(other_aim) = other_hand.aim_pose
                        {
                            let dist = aim_pose.position.distance(other_aim.position).max(0.08);
                            if let Some(base_dist) = grab.two_hand_base_dist {
                                let scale = (dist / base_dist).clamp(0.35, 3.0);
                                self.prefs.keyboard_scale =
                                    (grab.two_hand_base_width * scale).clamp(0.75, 1.3);
                            } else {
                                grab.two_hand_base_dist = Some(dist);
                                grab.two_hand_base_width = self.prefs.keyboard_scale;
                            }
                        } else {
                            grab.two_hand_base_dist = None;
                        }

                        // Stick X adjusts tilt pitch while grabbing (-45° desk-like .. +15° forward)
                        if hand.stick.x.abs() > 0.25 {
                            self.keyboard_tilt_rad =
                                (self.keyboard_tilt_rad - hand.stick.x * 0.025).clamp(-0.785, 0.26);
                            let base_ori = face_viewer(
                                target_pose.position,
                                head_pose,
                                self.prefs.orientation_mode,
                            );
                            target_pose.orientation = (base_ori
                                * Quat::from_rotation_x(self.keyboard_tilt_rad))
                            .normalize();
                        }
                    }
                    GrabTarget::Metrics => {
                        let new_pos = ray.origin + ray.dir * grab.distance + grab.offset_in_world;
                        self.metrics_pose = Pose {
                            orientation: face_viewer(new_pos, head_pose, self.prefs.orientation_mode),
                            position: new_pos,
                        };
                    }
                    GrabTarget::GlobalSettings => {
                        let new_pos = ray.origin + ray.dir * grab.distance + grab.offset_in_world;
                        self.global_settings_pose = Pose {
                            orientation: face_viewer(new_pos, head_pose, self.prefs.orientation_mode),
                            position: new_pos,
                        };
                    }
                }
            } else {
                let grab_hand = grab.hand;
                let should_persist_prefs = matches!(
                    grab.target,
                    GrabTarget::WristWatch | GrabTarget::Keyboard | GrabTarget::Numpad
                );
                self.grab = None;
                self.emit_feedback(UiFeedbackCue::GrabEnd, Some(grab_hand));
                if should_persist_prefs {
                    self.persist_prefs();
                }
            }
        }

        // 4. Raycast each hand against interactive UI surfaces and desktop panels
        let mut captured = [false; 2];
        // Finger position per hand; a hand that sets none this frame lifts its finger.
        let mut touch_targets: [Option<(OverlayId, Vec2)>; 2] = [None; 2];
        let placements = self.resolve_surfaces(now, head_pose, left_wrist, right_wrist);

        for (hand_idx, hand) in hands.iter().enumerate() {
            let side = if hand_idx == 0 {
                HandSide::Left
            } else {
                HandSide::Right
            };

            let primary_now = hand.primary_click;
            // Physical-like keys: released when the trigger is up or the ray left the key, and
            // modifier presses released with the trigger (runs before hover so nothing sticks).
            self.vkeys
                .begin_frame(&mut self.pending_packets, now, hand_idx, primary_now);
            let primary_just_pressed = primary_now && !self.prev_primary[hand_idx];
            let secondary_now = hand.secondary_click;
            let press_t = if self.prefs.reduced_motion {
                if primary_now { 1.0 } else { 0.0 }
            } else {
                self.reticle_press[hand_idx].update(now, primary_now)
            };

            let Some((raw_ray, ray)) = rays[hand_idx] else {
                self.release_mouse_button(hand_idx);
                self.click_anchor[hand_idx] = None;
                self.last_sent_panel_uv[hand_idx] = None;
                self.active_ui_slider[hand_idx] = None;
                self.last_slider_detent[hand_idx] = None;
                self.hovered_panel[hand_idx] = None;
                self.hovered_ui[hand_idx] = None;
                self.active_lasers[hand_idx] = None;
                self.prev_primary[hand_idx] = primary_now;
                self.prev_secondary[hand_idx] = secondary_now;
                continue;
            };

            // Continue dragging a captured UI slider along its surface plane even if the ray drifts
            // vertically off the track or slightly past the left/right edges.
            if !primary_now || self.grab.as_ref().is_some_and(|g| g.hand == side) {
                self.active_ui_slider[hand_idx] = None;
                self.last_slider_detent[hand_idx] = None;
            }
            if primary_now && let Some(active) = self.active_ui_slider[hand_idx] {
                let surface_geom = placements
                    .iter()
                    .find(|p| p.kind == active.surface && p.want_open)
                    .and_then(|p| p.pose.map(|pose| (pose, p.size_meters)));
                if let Some((surf_pose, surf_size)) = surface_geom
                    && let Some(hit) = intersect_ray_quad_plane(ray, surf_pose, surf_size)
                {
                    captured[hand_idx] = true;
                    self.click_anchor[hand_idx] = None;
                    self.last_sent_panel_uv[hand_idx] = None;
                    self.hovered_panel[hand_idx] = None;
                    self.hovered_ui[hand_idx] = Some((active.surface, Some(active.button_idx)));
                    self.active_lasers[hand_idx] = Some(LaserVisual {
                        origin: raw_ray.origin,
                        target: hit.world_point,
                        press_t,
                    });
                    if active.surface == UiSurfaceKind::WristMenu {
                        let until = now + WRIST_INTERACT_GRACE;
                        self.wrist_visible_until =
                            Some(self.wrist_visible_until.map_or(until, |prev| prev.max(until)));
                    }
                    let frac = slider_fraction_from_rect(active.rect_uv, hit.uv);
                    self.apply_active_slider(hand_idx, side, active.target, frac, false);
                    self.prev_primary[hand_idx] = primary_now;
                    self.prev_secondary[hand_idx] = secondary_now;
                    continue;
                } else {
                    self.active_ui_slider[hand_idx] = None;
                    self.last_slider_detent[hand_idx] = None;
                }
            }

            let mut best: Option<RayTarget> = None;
            fn consider(best: &mut Option<RayTarget>, candidate: RayTarget) {
                let d = match candidate {
                    RayTarget::Panel(_, _, h) | RayTarget::Ui(_, h) => h.distance,
                };
                let prev_d = best.map_or(f32::MAX, |b| match b {
                    RayTarget::Panel(_, _, h) | RayTarget::Ui(_, h) => h.distance,
                });
                if d < prev_d {
                    *best = Some(candidate);
                }
            }

            // Interactive UI surfaces come from the shared resolved surface table, in the same
            // priority order as before (wrist surfaces, panel-attached popovers, keys, panels).
            for placement in placements.iter().filter(|p| p.hit_test) {
                let Some(pose) = placement.pose else {
                    continue;
                };
                if let Some(hit) = intersect_ray_quad(ray, pose, placement.size_meters) {
                    consider(&mut best, RayTarget::Ui(placement.kind, hit));
                }
            }

            let best_attached_ui_owner = match best {
                Some(RayTarget::Ui(kind, _)) => placements
                    .iter()
                    .find(|p| p.kind == kind)
                    .and_then(|p| p.owner),
                _ => None,
            };

            // Desktop / window panels. View-only panels (`!interactive`) stay pass-through when
            // the overlay is hidden (pinned in-game), but remain raycastable while the overlay is
            // visible so the user can still refocus them, move the toolbar back, grab/reposition
            // them, or disable View Only without forwarding desktop pointer input.
            for panel in self
                .panels
                .iter()
                .filter(|p| self.panel_want_shown(p) && (p.interactive || self.visible))
            {
                // Attached UI surfaces (Toolbar / PanelSettings / SourcePicker) always draw on top
                // of their owning panel; never let a curved panel steal raycast hits from them.
                if best_attached_ui_owner == Some(panel.id) {
                    continue;
                }
                let Some(world_pose) = resolve_panel_world_pose(
                    panel.anchor,
                    panel.local_pose,
                    head_pose,
                    left_wrist,
                    right_wrist,
                ) else {
                    continue;
                };
                let src_res = self.source_resolution_for(panel.id);
                let size = panel_size_meters(panel.width_meters, src_res);
                if let Some(hit) = intersect_ray_panel(
                    ray,
                    world_pose,
                    size,
                    panel.shape,
                    self.supports_cylinder,
                ) {
                    consider(&mut best, RayTarget::Panel(panel.id, world_pose, hit));
                }
            }

            match best {
                Some(RayTarget::Ui(kind, hit)) => {
                    captured[hand_idx] = true;
                    self.click_anchor[hand_idx] = None;
                    self.last_sent_panel_uv[hand_idx] = None;
                    self.hovered_panel[hand_idx] = None;
                    self.active_lasers[hand_idx] = Some(LaserVisual {
                        origin: raw_ray.origin,
                        target: hit.world_point,
                        press_t,
                    });

                    if matches!(kind, UiSurfaceKind::WristWatch | UiSurfaceKind::WristMenu) {
                        let until = now + WRIST_INTERACT_GRACE;
                        self.wrist_visible_until =
                            Some(self.wrist_visible_until.map_or(until, |prev| prev.max(until)));
                    }

                    // Grabbable floating UI panels
                    if can_start_grab[hand_idx] && self.grab.is_none() {
                        let new_grab = placements
                            .iter()
                            .find(|p| p.kind == kind)
                            .and_then(|p| {
                                let pose = p.pose?;
                                let base_w = p.size_meters.x;
                                match kind {
                                    UiSurfaceKind::WristWatch if !self.prefs.wrist_pos_locked => {
                                        Some((GrabTarget::WristWatch, pose, base_w))
                                    }
                                    UiSurfaceKind::Keyboard
                                        if !self
                                            .key_surface(KeySurface::Keyboard)
                                            .move_locked =>
                                    {
                                        Some((GrabTarget::Keyboard, pose, base_w))
                                    }
                                    UiSurfaceKind::Numpad
                                        if !self.key_surface(KeySurface::Numpad).move_locked =>
                                    {
                                        Some((GrabTarget::Numpad, pose, base_w))
                                    }
                                    UiSurfaceKind::Metrics => {
                                        Some((GrabTarget::Metrics, pose, base_w))
                                    }
                                    UiSurfaceKind::GlobalSettings => {
                                        Some((GrabTarget::GlobalSettings, pose, base_w))
                                    }
                                    _ => None,
                                }
                            });
                        if let Some((target, pose, base_w)) = new_grab {
                            self.grab = Some(GrabState {
                                target,
                                hand: side,
                                distance: hit.distance,
                                offset_in_world: pose.position - hit.world_point,
                                trigger_scale_anchor: None,
                                two_hand_base_dist: None,
                                two_hand_base_width: base_w,
                            });
                            self.emit_feedback(UiFeedbackCue::GrabStart, Some(side));
                        }
                    }

                    if self.grab.as_ref().is_none_or(|g| g.hand != side) {
                        let prev_hovered = self.hovered_ui[hand_idx];
                        let btn_idx = self.handle_ui_interaction(
                            now,
                            hand_idx,
                            side,
                            kind,
                            hit.uv,
                            primary_just_pressed,
                            primary_now,
                            head_pose,
                        );
                        let new_hovered = Some((kind, btn_idx));
                        self.hovered_ui[hand_idx] = new_hovered;
                        if btn_idx.is_some()
                            && new_hovered != prev_hovered
                            && !primary_just_pressed
                            && self.last_hover_feedback[hand_idx].is_none_or(|t| {
                                now.saturating_duration_since(t) >= HOVER_FEEDBACK_COOLDOWN
                            })
                        {
                            self.last_hover_feedback[hand_idx] = Some(now);
                            self.emit_feedback(UiFeedbackCue::Hover, Some(side));
                        }
                    } else {
                        self.hovered_ui[hand_idx] = Some((kind, None));
                    }
                }
                Some(RayTarget::Panel(overlay_id, world_pose, hit)) => {
                    let interactive = self
                        .panels
                        .iter()
                        .find(|p| p.id == overlay_id)
                        .is_some_and(|p| p.interactive);
                    let deadzone_px = self.click_deadzone_px(
                        overlay_id,
                        hit.distance,
                        smooth_strength,
                        hand.bare_hand.is_some(),
                    );
                    if !interactive {
                        self.release_mouse_button(hand_idx);
                        self.click_anchor[hand_idx] = None;
                        self.last_sent_panel_uv[hand_idx] = None;
                    }
                    captured[hand_idx] = true;
                    self.focused_panel = Some(overlay_id);
                    self.hovered_ui[hand_idx] = None;
                    self.hovered_panel[hand_idx] = Some((overlay_id, hit));
                    self.active_lasers[hand_idx] = if interactive {
                        Some(LaserVisual {
                            origin: raw_ray.origin,
                            target: hit.world_point,
                            press_t,
                        })
                    } else {
                        None
                    };
                    // A press ends on the device it started on, even if the mode changes meanwhile.
                    let uses_touch = self.touch_contacts[hand_idx].is_some()
                        || (self.prefs.desktop_input_mode == DesktopInputMode::Touch
                            && self.active_mouse_btn[hand_idx].is_none());
                    // Only one hand drives a panel's desktop cursor; see `claim_panel_cursor`.
                    let cursor_owner = if interactive && !uses_touch {
                        Some(self.claim_panel_cursor(overlay_id, hand_idx))
                    } else {
                        None
                    };

                    let move_locked = self.extras_for(overlay_id).move_locked;
                    if can_start_grab[hand_idx] && self.grab.is_none() && !move_locked {
                        self.settings_anchor_height_m = None;
                        let base_w = self
                            .panels
                            .iter()
                            .find(|p| p.id == overlay_id)
                            .map_or(1.35, |p| p.width_meters);
                        self.grab = Some(GrabState {
                            target: GrabTarget::Panel(overlay_id),
                            hand: side,
                            distance: hit.distance,
                            offset_in_world: world_pose.position - hit.world_point,
                            trigger_scale_anchor: None,
                            two_hand_base_dist: None,
                            two_hand_base_width: base_w,
                        });
                        self.emit_feedback(UiFeedbackCue::GrabStart, Some(side));
                    } else if self.grab.as_ref().is_none_or(|g| g.hand != side) {
                        if !interactive {
                            if primary_just_pressed {
                                self.dismiss_popovers_by_press(side);
                            }
                        } else if uses_touch {
                            self.last_sent_panel_uv[hand_idx] = None;
                            if primary_just_pressed {
                                if !self.dismiss_popovers_by_press(side) {
                                    self.click_anchor[hand_idx] = Some((overlay_id, hit.uv, false));
                                    touch_targets[hand_idx] = Some((overlay_id, hit.uv));
                                    self.emit_feedback(UiFeedbackCue::PanelClick, Some(side));
                                }
                            } else if primary_now
                                && self.touch_contacts[hand_idx]
                                    .is_some_and(|c| c.panel == overlay_id)
                            {
                                let uv = self.stabilized_press_uv(
                                    hand_idx,
                                    overlay_id,
                                    hit.uv,
                                    deadzone_px,
                                );
                                touch_targets[hand_idx] = Some((overlay_id, uv));
                            }
                            self.send_secondary_and_scroll(
                                hand_idx, side, overlay_id, hit.uv, hand,
                            );
                        } else if cursor_owner != Some(hand_idx) {
                            // The other hand's laser drives this panel's cursor. Pressing a mouse
                            // button here is the gesture that hands the cursor over, and that
                            // press is consumed so it never lands on the desktop as a click.
                            self.click_anchor[hand_idx] = None;
                            self.last_sent_panel_uv[hand_idx] = None;
                            let press = primary_just_pressed
                                || (secondary_now && !self.prev_secondary[hand_idx]);
                            if press && self.active_mouse_btn[1 - hand_idx].is_none() {
                                self.panel_cursor_owner.insert(overlay_id, hand_idx);
                            }
                        } else {
                            let effective_uv = if primary_now && !primary_just_pressed {
                                self.stabilized_press_uv(
                                    hand_idx,
                                    overlay_id,
                                    hit.uv,
                                    deadzone_px,
                                )
                            } else {
                                hit.uv
                            };

                            let should_send_move = match self.last_sent_panel_uv[hand_idx] {
                                Some((prev_id, prev_uv))
                                    if prev_id == overlay_id
                                        && (effective_uv - prev_uv).length_squared() < 1e-8 =>
                                {
                                    false
                                }
                                _ => true,
                            };
                            if should_send_move {
                                self.last_sent_panel_uv[hand_idx] =
                                    Some((overlay_id, effective_uv));
                                self.pending_packets.push(OverlayClientPacket::Pointer(
                                    OverlayPointerEvent::Move {
                                        overlay_id,
                                        uv: effective_uv,
                                    },
                                ));
                            }

                            // Trigger click with Right-Click Modifier (Touch A/X + Trigger or Click A/X + Trigger).
                            if primary_just_pressed {
                                if !self.dismiss_popovers_by_press(side) {
                                    let use_right = match self.prefs.right_click_mode {
                                        RightClickMode::TouchModTrigger => {
                                            hand.right_click_touch_mod
                                        }
                                        RightClickMode::ClickModTrigger => {
                                            hand.right_click_press_mod
                                        }
                                        RightClickMode::DirectSecondary => false,
                                    };
                                    let btn = if use_right {
                                        MouseButton::Right
                                    } else {
                                        MouseButton::Left
                                    };
                                    self.active_mouse_btn[hand_idx] = Some(btn);
                                    self.click_anchor[hand_idx] = Some((overlay_id, hit.uv, false));
                                    self.pending_packets.push(OverlayClientPacket::Pointer(
                                        OverlayPointerEvent::Button {
                                            overlay_id,
                                            uv: hit.uv,
                                            button: btn,
                                            pressed: true,
                                        },
                                    ));
                                    self.emit_feedback(UiFeedbackCue::PanelClick, Some(side));
                                }
                            } else if !primary_now && self.prev_primary[hand_idx] {
                                if let Some(btn) = self.active_mouse_btn[hand_idx].take() {
                                    let release_uv = match self.click_anchor[hand_idx].take() {
                                        Some((anc_id, anc_uv, false))
                                            if anc_id == overlay_id && deadzone_px > 0.0 =>
                                        {
                                            anc_uv
                                        }
                                        _ => hit.uv,
                                    };
                                    self.pending_packets.push(OverlayClientPacket::Pointer(
                                        OverlayPointerEvent::Button {
                                            overlay_id,
                                            uv: release_uv,
                                            button: btn,
                                            pressed: false,
                                        },
                                    ));
                                } else {
                                    self.click_anchor[hand_idx] = None;
                                }
                            }

                            self.send_secondary_and_scroll(
                                hand_idx, side, overlay_id, hit.uv, hand,
                            );
                        }
                    }
                }
                None => {
                    if primary_just_pressed
                        && self.grab.as_ref().is_none_or(|g| g.hand != side)
                    {
                        self.dismiss_popovers_by_press(side);
                    }
                    self.release_mouse_button(hand_idx);
                    self.click_anchor[hand_idx] = None;
                    self.last_sent_panel_uv[hand_idx] = None;
                    self.hovered_panel[hand_idx] = None;
                    self.hovered_ui[hand_idx] = None;
                    self.active_lasers[hand_idx] = None;
                }
            }

            if self.grab.as_ref().is_some_and(|g| g.hand == side) {
                captured[hand_idx] = true;
            }

            self.prev_primary[hand_idx] = primary_now;
            self.prev_secondary[hand_idx] = secondary_now;
        }

        for (hand_idx, target) in touch_targets.into_iter().enumerate() {
            self.sync_touch_contact(now, hand_idx, target);
        }

        // A hand keeps a panel's cursor only while its laser stays on that panel; once it leaves,
        // the hand still pointing at the panel claims the cursor on the next frame.
        let hovered_panels = &self.hovered_panel;
        self.panel_cursor_owner.retain(|id, owner| {
            hovered_panels[*owner].is_some_and(|(hovered, _)| hovered == *id)
        });

        // Release PanelSettings height anchor once no hand is hovering or dragging on it so the
        // popover catches up to the toolbar's current position.
        if self.settings_anchor_height_m.is_some() {
            let interacting_with_settings = self
                .hovered_ui
                .iter()
                .any(|h| matches!(h, Some((UiSurfaceKind::PanelSettings, _))))
                || self
                    .active_ui_slider
                    .iter()
                    .any(|s| matches!(s, Some(a) if a.surface == UiSurfaceKind::PanelSettings));
            if !interacting_with_settings {
                self.settings_anchor_height_m = None;
            }
        }

        if self.global_slider_dirty && !self.prev_primary[0] && !self.prev_primary[1] {
            self.global_slider_dirty = false;
            self.persist_prefs();
        }

        // Desktop clicks and taps consume one-shot modifiers (Shift+click, Ctrl+click) like Sticky Keys;
        // modifier releases are appended after the mouse-up so the click sees them held.
        let pointer_buttons: Vec<bool> = self
            .pending_packets
            .iter()
            .filter_map(|p| match p {
                OverlayClientPacket::Pointer(OverlayPointerEvent::Button { pressed, .. }) => {
                    Some(*pressed)
                }
                OverlayClientPacket::Touch(OverlayTouchEvent::Down { .. }) => Some(true),
                OverlayClientPacket::Touch(OverlayTouchEvent::Up { .. }) => Some(false),
                _ => None,
            })
            .collect();
        for pressed in pointer_buttons {
            self.vkeys.pointer_button(&mut self.pending_packets, pressed);
        }

        let (filtered, capture_changed) =
            self.input_mask
                .filter_buttons(raw_buttons, captured[0], captured[1], classify_hand);
        if let Some((left, right)) = capture_changed {
            self.pending_packets
                .push(OverlayClientPacket::SetHandOverlayCapture { left, right });
        }

        (filtered, std::mem::take(&mut self.pending_packets))
    }

    fn apply_active_slider(
        &mut self,
        hand_idx: usize,
        side: HandSide,
        target: ActiveSliderTarget,
        frac: f32,
        clicked: bool,
    ) {
        let f = frac.clamp(0.0, 1.0);
        let detent = (f * SLIDER_DETENT_STEPS).round() as i32;
        if clicked || self.last_slider_detent[hand_idx] != Some(detent) {
            self.last_slider_detent[hand_idx] = Some(detent);
            self.emit_feedback(UiFeedbackCue::SliderTick { value: f }, Some(side));
        }
        match target {
            ActiveSliderTarget::Panel(id, slider_kind) => {
                self.apply_panel_slider(id, slider_kind, f);
            }
            ActiveSliderTarget::WristVolume => {
                self.system_status.audio.master_volume = f;
                self.system_status.audio.muted = false;
                if (f - self.last_sent_volume).abs() >= 0.02 || clicked {
                    self.last_sent_volume = f;
                    self.pending_packets.push(OverlayClientPacket::SetMasterVolume {
                        volume: f,
                        muted: false,
                    });
                }
            }
            ActiveSliderTarget::Global(kind) => {
                match kind {
                    GlobalSliderKind::PointerSmoothing => {
                        self.prefs.pointer_smoothing = f * 0.80;
                    }
                    GlobalSliderKind::ScrollSpeed => {
                        self.prefs.scroll_speed = 0.10 + f * 0.50;
                    }
                    GlobalSliderKind::WristScale => {
                        self.prefs.wrist_scale = 0.80 + f * 0.50;
                    }
                    GlobalSliderKind::DefaultWidth => {
                        self.prefs.default_width_m = DEFAULT_PANEL_MIN_WIDTH_M
                            + f * (DEFAULT_PANEL_MAX_WIDTH_M - DEFAULT_PANEL_MIN_WIDTH_M);
                    }
                    GlobalSliderKind::KeyboardScale => {
                        self.prefs.keyboard_scale = 0.75 + f * 0.55;
                    }
                    GlobalSliderKind::NotificationScale => {
                        self.prefs.notification_scale = 0.75 + f * 0.55;
                    }
                }
                self.global_slider_dirty = true;
            }
        }
    }

    /// Shared slider press/drag handling: starts capture on the click frame and applies the new
    /// fraction while the trigger is held. Used by the inspector, wrist quick menu and global
    /// settings sliders.
    #[allow(clippy::too_many_arguments)]
    fn begin_slider_drag(
        &mut self,
        hand_idx: usize,
        side: HandSide,
        surface: UiSurfaceKind,
        button_idx: usize,
        rect_uv: [f32; 4],
        target: ActiveSliderTarget,
        uv: Vec2,
        clicked: bool,
        held: bool,
    ) {
        if !held {
            return;
        }
        if clicked {
            self.active_ui_slider[hand_idx] = Some(ActiveUiSlider {
                surface,
                button_idx,
                rect_uv,
                target,
            });
        }
        let frac = slider_fraction_from_rect(rect_uv, uv);
        self.apply_active_slider(hand_idx, side, target, frac, clicked);
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_ui_interaction(
        &mut self,
        now: Instant,
        hand_idx: usize,
        side: HandSide,
        kind: UiSurfaceKind,
        uv: Vec2,
        clicked: bool,
        held: bool,
        head_pose: Pose,
    ) -> Option<usize> {
        match kind {
            UiSurfaceKind::Toolbar => {
                let SurfaceButtons::Toolbar(buttons) = self.surface_buttons(kind, now) else {
                    return None;
                };
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                if clicked {
                    let cue = self.execute_toolbar_action(action, head_pose);
                    self.emit_feedback(cue, Some(side));
                }
                Some(idx)
            }
            UiSurfaceKind::PanelSettings => {
                let SurfaceButtons::PanelSettings(buttons) = self.surface_buttons(kind, now) else {
                    return None;
                };
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                match action {
                    SettingsAction::DragSlider(id, slider_kind) => {
                        self.begin_slider_drag(
                            hand_idx,
                            side,
                            UiSurfaceKind::PanelSettings,
                            idx,
                            buttons[idx].rect_uv,
                            ActiveSliderTarget::Panel(id, slider_kind),
                            uv,
                            clicked,
                            held,
                        );
                    }
                    other => {
                        if clicked {
                            let cue = self.execute_settings_action(other, head_pose);
                            self.emit_feedback(cue, Some(side));
                        }
                    }
                }
                Some(idx)
            }
            UiSurfaceKind::WristWatch => {
                let SurfaceButtons::WristWatch(buttons) = self.surface_buttons(kind, now) else {
                    return None;
                };
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                if clicked {
                    let cue = match action {
                        WristWatchAction::AddPanel => Some(if self.add_primary_panel(head_pose) {
                            UiFeedbackCue::Confirm
                        } else {
                            UiFeedbackCue::Click
                        }),
                        WristWatchAction::ShowOverlay => {
                            if !self.visible {
                                self.toggle_visibility(head_pose);
                            }
                            None
                        }
                        WristWatchAction::ToggleKeyboard => {
                            self.toggle_keyboard(head_pose);
                            Some(if self.key_surface(KeySurface::Keyboard).open {
                                UiFeedbackCue::ToggleOn
                            } else {
                                UiFeedbackCue::ToggleOff
                            })
                        }
                        WristWatchAction::ToggleQuickMenu => {
                            self.wrist_menu_open = !self.wrist_menu_open;
                            Some(if self.wrist_menu_open {
                                UiFeedbackCue::ToggleOn
                            } else {
                                UiFeedbackCue::ToggleOff
                            })
                        }
                    };
                    if let Some(cue) = cue {
                        self.emit_feedback(cue, Some(side));
                    }
                }
                Some(idx)
            }
            UiSurfaceKind::WristMenu => {
                let SurfaceButtons::WristMenu(buttons) = self.surface_buttons(kind, now) else {
                    return None;
                };
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                match action {
                    WristMenuAction::DragVolume => {
                        self.begin_slider_drag(
                            hand_idx,
                            side,
                            UiSurfaceKind::WristMenu,
                            idx,
                            buttons[idx].rect_uv,
                            ActiveSliderTarget::WristVolume,
                            uv,
                            clicked,
                            held,
                        );
                    }
                    other => {
                        if clicked {
                            let cue = self.execute_wrist_menu_action(now, other, head_pose);
                            self.emit_feedback(cue, Some(side));
                        }
                    }
                }
                Some(idx)
            }
            UiSurfaceKind::SourcePicker => {
                let SurfaceButtons::SourcePicker(buttons) = self.surface_buttons(kind, now) else {
                    return None;
                };
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                if clicked {
                    let cue = self.execute_picker_action(action, head_pose);
                    self.emit_feedback(cue, Some(side));
                }
                Some(idx)
            }
            UiSurfaceKind::Keyboard => self.handle_key_surface_interaction(
                KeySurface::Keyboard,
                now,
                hand_idx,
                side,
                uv,
                clicked,
                held,
                head_pose,
            ),
            UiSurfaceKind::Numpad => self.handle_key_surface_interaction(
                KeySurface::Numpad,
                now,
                hand_idx,
                side,
                uv,
                clicked,
                held,
                head_pose,
            ),
            UiSurfaceKind::Metrics => {
                let SurfaceButtons::Metrics(buttons) = self.surface_buttons(kind, now) else {
                    return None;
                };
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                if clicked {
                    let cue = match action {
                        MetricsAction::CycleRefreshRate => {
                            self.prefs.telemetry_refresh_rate =
                                self.prefs.telemetry_refresh_rate.next();
                            self.persist_prefs();
                            self.pending_metrics_interval_ms = Some(
                                self.prefs.telemetry_refresh_rate.interval_ms(),
                            );
                            UiFeedbackCue::Click
                        }
                        MetricsAction::TogglePin => {
                            self.metrics_pinned = !self.metrics_pinned;
                            if self.metrics_pinned {
                                UiFeedbackCue::ToggleOn
                            } else {
                                UiFeedbackCue::ToggleOff
                            }
                        }
                        MetricsAction::Close => {
                            self.metrics_open = false;
                            UiFeedbackCue::Close
                        }
                    };
                    self.emit_feedback(cue, Some(side));
                }
                Some(idx)
            }
            UiSurfaceKind::GlobalSettings => {
                let SurfaceButtons::GlobalSettings(buttons) = self.surface_buttons(kind, now) else {
                    return None;
                };
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                match action {
                    GlobalSettingsAction::DragSlider(kind) => {
                        self.begin_slider_drag(
                            hand_idx,
                            side,
                            UiSurfaceKind::GlobalSettings,
                            idx,
                            buttons[idx].rect_uv,
                            ActiveSliderTarget::Global(kind),
                            uv,
                            clicked,
                            held,
                        );
                    }
                    other => {
                        if clicked {
                            let cue = self.execute_global_settings_action(now, other, head_pose);
                            self.emit_feedback(cue, Some(side));
                        }
                    }
                }
                Some(idx)
            }
            UiSurfaceKind::Notification => None,
        }
    }

    /// Single button-generation path for every UI surface. Interaction, rendering and the
    /// test/harness `ui_buttons` API all go through this method.
    fn surface_buttons(&self, kind: UiSurfaceKind, now: Instant) -> SurfaceButtons {
        match kind {
            UiSurfaceKind::Toolbar => {
                let Some(panel) = self
                    .focused_panel
                    .or_else(|| self.panels.first().map(|p| p.id))
                    .and_then(|id| self.panels.iter().find(|p| p.id == id))
                else {
                    return SurfaceButtons::Toolbar(Vec::new());
                };
                let (title, tag) = self.source_labels_for(panel);
                let extras = self.extras_for(panel.id);
                SurfaceButtons::Toolbar(build_toolbar_buttons(
                    panel,
                    &title,
                    &tag,
                    extras.pinned,
                    self.settings_panel == Some(panel.id),
                ))
            }
            UiSurfaceKind::PanelSettings => {
                let buttons = self
                    .settings_panel
                    .and_then(|id| self.panels.iter().find(|p| p.id == id))
                    .map(|panel| {
                        let scale_state = self.scale_state_for(panel);
                        build_settings_buttons(panel, self.extras_for(panel.id), scale_state)
                    })
                    .unwrap_or_default();
                SurfaceButtons::PanelSettings(buttons)
            }
            UiSurfaceKind::WristWatch => {
                SurfaceButtons::WristWatch(build_wrist_watch_buttons(
                    self.visible,
                    self.panels.len() < MAX_PANELS,
                    self.key_surface(KeySurface::Keyboard).open,
                    self.wrist_menu_open,
                ))
            }
            UiSurfaceKind::WristMenu => {
                let prefs_active =
                    self.global_settings_open && self.global_settings_tab != SettingsTab::Layouts;
                let layouts_active =
                    self.global_settings_open && self.global_settings_tab == SettingsTab::Layouts;
                SurfaceButtons::WristMenu(build_wrist_menu_buttons(
                    self.system_status.audio.muted,
                    self.system_status.audio.master_volume,
                    self.metrics_open,
                    prefs_active,
                    layouts_active,
                ))
            }
            UiSurfaceKind::SourcePicker => SurfaceButtons::SourcePicker(build_picker_buttons(
                &self.available_sources,
                self.picker_page,
            )),
            UiSurfaceKind::Keyboard => {
                SurfaceButtons::Key(self.key_surface_buttons_snapshot(KeySurface::Keyboard))
            }
            UiSurfaceKind::Numpad => {
                SurfaceButtons::Key(self.key_surface_buttons_snapshot(KeySurface::Numpad))
            }
            UiSurfaceKind::Metrics => SurfaceButtons::Metrics(build_metrics_buttons(
                self.metrics_pinned,
                self.prefs.telemetry_refresh_rate,
            )),
            UiSurfaceKind::GlobalSettings => {
                let slot_counts = self.layout_store.slot_panel_counts();
                SurfaceButtons::GlobalSettings(build_global_settings_buttons(
                    self.global_settings_tab,
                    &self.prefs,
                    &slot_counts,
                    self.layout_feedback_state(now),
                ))
            }
            UiSurfaceKind::Notification => SurfaceButtons::Notification,
        }
    }

    /// Shared pointer interaction for both key surfaces: hit-test the cached buttons, mirror the
    /// key press/release to the host, and dispatch surface actions.
    #[allow(clippy::too_many_arguments)]
    fn handle_key_surface_interaction(
        &mut self,
        surface: KeySurface,
        now: Instant,
        hand_idx: usize,
        side: HandSide,
        uv: Vec2,
        clicked: bool,
        held: bool,
        head_pose: Pose,
    ) -> Option<usize> {
        self.ensure_key_surface_buttons(surface);
        let (idx, action) = {
            let buttons = &self.key_surface(surface).buttons;
            hit_test_buttons(buttons, uv)?
        };
        let slot = KeySlot {
            surface,
            button: idx,
        };
        if clicked {
            let cue = match action {
                // Physical-like: down now, up when the trigger is released / ray leaves.
                KeyAction::VirtualKey(vk) => {
                    self.vkeys
                        .press_key(&mut self.pending_packets, now, hand_idx, slot, vk);
                    UiFeedbackCue::KeyPress
                }
                other => match keyboard_modifier(&other) {
                    Some(m) => {
                        let was_down = self.vkeys.is_down(m);
                        self.vkeys
                            .press_modifier(&mut self.pending_packets, now, hand_idx, m);
                        // Lock / cancel is decided on release; down-press feels like a key.
                        if was_down {
                            UiFeedbackCue::Click
                        } else {
                            UiFeedbackCue::ToggleOn
                        }
                    }
                    None => self.execute_key_action(surface, other, head_pose),
                },
            };
            self.emit_feedback(cue, Some(side));
        } else if held {
            self.vkeys
                .continue_key(&mut self.pending_packets, now, hand_idx, slot);
        }
        Some(idx)
    }

    /// Labels and normalized rects of the buttons currently shown on a UI surface, for automated
    /// testing (an agent can aim the laser at a button by name instead of guessing coordinates).
    pub fn ui_buttons(&self, kind: UiSurfaceKind) -> Vec<UiButtonInfo> {
        fn collect<A: Clone>(buttons: &[UiButton<A>]) -> Vec<UiButtonInfo> {
            buttons
                .iter()
                .map(|b| UiButtonInfo {
                    label: b.label.clone(),
                    icon: b.icon.map(|i| format!("{i:?}")),
                    rect_uv: b.rect_uv,
                    is_slider: b.slider_value.is_some(),
                })
                .collect()
        }

        match self.surface_buttons(kind, Instant::now()) {
            SurfaceButtons::Toolbar(buttons) => collect(&buttons),
            SurfaceButtons::PanelSettings(buttons) => collect(&buttons),
            SurfaceButtons::WristWatch(buttons) => collect(&buttons),
            SurfaceButtons::WristMenu(buttons) => collect(&buttons),
            SurfaceButtons::SourcePicker(buttons) => collect(&buttons),
            SurfaceButtons::Key(buttons) => collect(&buttons),
            SurfaceButtons::Metrics(buttons) => collect(&buttons),
            SurfaceButtons::GlobalSettings(buttons) => collect(&buttons),
            SurfaceButtons::Notification => vec![],
        }
    }

    fn execute_toolbar_action(&mut self, action: ToolbarAction, _head_pose: Pose) -> UiFeedbackCue {
        match action {
            ToolbarAction::OpenSourcePicker(id) => {
                if self.picker_panel == Some(id) {
                    self.picker_panel = None;
                    UiFeedbackCue::ToggleOff
                } else {
                    self.settings_panel = None;
                    self.settings_anchor_height_m = None;
                    self.picker_panel = Some(id);
                    self.picker_page = 0;
                    self.pending_packets
                        .push(OverlayClientPacket::RequestSources);
                    UiFeedbackCue::ToggleOn
                }
            }
            ToolbarAction::ToggleSettings(id) => {
                if self.settings_panel == Some(id) {
                    self.settings_panel = None;
                    self.settings_anchor_height_m = None;
                    UiFeedbackCue::ToggleOff
                } else {
                    self.picker_panel = None;
                    self.settings_panel = Some(id);
                    self.settings_anchor_height_m = None;
                    UiFeedbackCue::ToggleOn
                }
            }
            ToolbarAction::ClosePanel(id) => {
                self.panels.retain(|p| p.id != id);
                self.panel_extras.remove(&id);
                self.panel_motion.remove(&id);
                self.panel_cursor_owner.remove(&id);
                if self.settings_panel == Some(id) {
                    self.settings_panel = None;
                    self.settings_anchor_height_m = None;
                }
                if self.picker_panel == Some(id) {
                    self.picker_panel = None;
                }
                if self.focused_panel == Some(id) {
                    self.focused_panel = self.panels.first().map(|p| p.id);
                }
                if self.panels.is_empty() {
                    self.visible = false;
                } else {
                    self.sync_active_tiles();
                }
                self.update_streaming_state();
                UiFeedbackCue::Close
            }
        }
    }

    fn execute_settings_action(&mut self, action: SettingsAction, head_pose: Pose) -> UiFeedbackCue {
        match action {
            SettingsAction::TogglePin(id) => {
                let entry = self
                    .panel_extras
                    .entry(id)
                    .or_insert_with(PanelUiExtras::new);
                entry.pinned = !entry.pinned;
                if entry.pinned {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            SettingsAction::ToggleMoveLock(id) => {
                let entry = self
                    .panel_extras
                    .entry(id)
                    .or_insert_with(PanelUiExtras::new);
                entry.move_locked = !entry.move_locked;
                if entry.move_locked {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            SettingsAction::ToggleCurve(id) => {
                let mut curved = false;
                if let Some(panel) = self.panels.iter_mut().find(|p| p.id == id) {
                    panel.shape = match panel.shape {
                        OverlayShape::Cylinder { .. } => OverlayShape::Quad,
                        OverlayShape::Quad if self.supports_cylinder => {
                            curved = true;
                            OverlayShape::Cylinder {
                                central_angle: CYLINDER_DEFAULT_ANGLE_RAD,
                            }
                        }
                        OverlayShape::Quad => OverlayShape::Quad,
                    };
                }
                if curved {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            SettingsAction::ToggleBlockInput(id) => {
                let mut blocked = false;
                if let Some(panel) = self.panels.iter_mut().find(|p| p.id == id) {
                    panel.interactive = !panel.interactive;
                    blocked = !panel.interactive;
                }
                if blocked {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            SettingsAction::SetAnchor(id, anchor) => {
                if let Some(panel) = self.panels.iter_mut().find(|p| p.id == id)
                    && panel.anchor != anchor
                {
                    panel.anchor = anchor;
                    panel.local_pose = match anchor {
                        OverlayAnchor::World => spawn_pose_in_front_of_head(
                            head_pose,
                            1.35,
                            self.prefs.orientation_mode,
                        ),
                        OverlayAnchor::Head => Pose {
                            orientation: Quat::IDENTITY,
                            position: Vec3::new(0.0, -0.05, -1.1),
                        },
                        OverlayAnchor::LeftWrist | OverlayAnchor::RightWrist => Pose {
                            orientation: Quat::from_rotation_x(-0.6),
                            position: Vec3::new(0.0, 0.16, -0.08),
                        },
                    };
                }
                UiFeedbackCue::Click
            }
            SettingsAction::DragSlider(_, _) => UiFeedbackCue::Click,
            SettingsAction::AdjustScale(id, direction) => {
                if self.scale_request_pending {
                    return UiFeedbackCue::Click;
                }
                if let Some(panel) = self.panels.iter().find(|p| p.id == id)
                    && let Some(st) = self.scale_state_for(panel)
                {
                    let allowed = match direction {
                        ScaleStepDirection::Decrease => st.can_decrease,
                        ScaleStepDirection::Increase => st.can_increase,
                    };
                    if allowed {
                        self.scale_request_pending = true;
                        self.pending_packets
                            .push(OverlayClientPacket::AdjustSourceScale {
                                source_id: panel.source_id.clone(),
                                direction,
                                max_resolution: self.max_atlas_resolution,
                            });
                        return UiFeedbackCue::ToggleOn;
                    }
                }
                UiFeedbackCue::Click
            }
            SettingsAction::RestoreScale(id) => {
                if self.scale_request_pending {
                    return UiFeedbackCue::Click;
                }
                if let Some(panel) = self.panels.iter().find(|p| p.id == id)
                    && let Some(st) = self.scale_state_for(panel)
                    && st.is_modified
                {
                    self.scale_request_pending = true;
                    self.pending_packets
                        .push(OverlayClientPacket::RestoreSourceScale {
                            source_id: panel.source_id.clone(),
                        });
                    return UiFeedbackCue::ToggleOff;
                }
                UiFeedbackCue::Click
            }
        }
    }

    fn apply_panel_slider(&mut self, id: OverlayId, kind: PanelSliderKind, frac: f32) {
        let f = frac.clamp(0.0, 1.0);
        match kind {
            PanelSliderKind::Size => {
                if self.settings_panel == Some(id)
                    && self.settings_anchor_height_m.is_none_or(|(aid, _)| aid != id)
                {
                    self.settings_anchor_height_m = self.panel_height_for(id).map(|h| (id, h));
                }
                if let Some(panel) = self.panels.iter_mut().find(|p| p.id == id) {
                    panel.width_meters =
                        PANEL_MIN_WIDTH_M + f * (PANEL_MAX_WIDTH_M - PANEL_MIN_WIDTH_M);
                }
            }
            PanelSliderKind::Opacity => {
                if let Some(panel) = self.panels.iter_mut().find(|p| p.id == id) {
                    panel.opacity = 0.25 + f * 0.75;
                }
            }
            PanelSliderKind::Brightness => {
                let entry = self
                    .panel_extras
                    .entry(id)
                    .or_insert_with(PanelUiExtras::new);
                entry.brightness = 0.4 + f * 0.6;
            }
            PanelSliderKind::Curvature => {
                if let Some(panel) = self.panels.iter_mut().find(|p| p.id == id) {
                    if !self.supports_cylinder || f < 0.04 {
                        panel.shape = OverlayShape::Quad;
                    } else {
                        let central_angle = (f * CYLINDER_MAX_ANGLE_RAD)
                            .clamp(CYLINDER_MIN_ANGLE_RAD, CYLINDER_MAX_ANGLE_RAD);
                        panel.shape = OverlayShape::Cylinder { central_angle };
                    }
                }
            }
        }
    }

    fn execute_wrist_menu_action(
        &mut self,
        _now: Instant,
        action: WristMenuAction,
        head_pose: Pose,
    ) -> UiFeedbackCue {
        match action {
            WristMenuAction::RecenterWorldPanels => {
                if !self.visible {
                    self.toggle_visibility(head_pose);
                }
                self.recenter_world_panels(head_pose);
                UiFeedbackCue::Confirm
            }
            WristMenuAction::ToggleMetrics => {
                self.metrics_open = !self.metrics_open;
                if self.metrics_open {
                    let mut p =
                        spawn_pose_in_front_of_head(head_pose, 0.92, self.prefs.orientation_mode);
                    p.position += p.orientation * Vec3::new(-0.22, 0.08, 0.0);
                    p.orientation = face_viewer(p.position, head_pose, self.prefs.orientation_mode);
                    self.metrics_pose = p;
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            WristMenuAction::ToggleGlobalSettings => {
                let opened = if self.global_settings_open
                    && self.global_settings_tab != SettingsTab::Layouts
                {
                    self.global_settings_open = false;
                    false
                } else {
                    if self.global_settings_tab == SettingsTab::Layouts {
                        self.global_settings_tab = SettingsTab::General;
                    }
                    if !self.global_settings_open {
                        self.open_global_settings_panel(head_pose);
                    }
                    true
                };
                self.global_settings_hidden_by_toggle = false;
                if opened {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            WristMenuAction::ToggleLayouts => {
                let opened = if self.global_settings_open
                    && self.global_settings_tab == SettingsTab::Layouts
                {
                    self.global_settings_open = false;
                    false
                } else {
                    self.global_settings_tab = SettingsTab::Layouts;
                    if !self.global_settings_open {
                        self.open_global_settings_panel(head_pose);
                    }
                    true
                };
                self.global_settings_hidden_by_toggle = false;
                if opened {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            WristMenuAction::CloseAllPanels => {
                self.panels.clear();
                self.panel_extras.clear();
                self.panel_motion.clear();
                self.focused_panel = None;
                self.close_panel_popovers();
                self.visible = false;
                self.update_streaming_state();
                UiFeedbackCue::Close
            }
            WristMenuAction::ToggleMute => {
                let muted = !self.system_status.audio.muted;
                self.system_status.audio.muted = muted;
                self.pending_packets
                    .push(OverlayClientPacket::SetMasterVolume {
                        volume: self.system_status.audio.master_volume,
                        muted,
                    });
                if muted {
                    UiFeedbackCue::ToggleOff
                } else {
                    UiFeedbackCue::ToggleOn
                }
            }
            WristMenuAction::DragVolume => UiFeedbackCue::Click,
        }
    }

    fn open_global_settings_panel(&mut self, head_pose: Pose) {
        self.global_settings_open = true;
        let mut p = spawn_pose_in_front_of_head(head_pose, 0.92, self.prefs.orientation_mode);
        p.position += p.orientation * Vec3::new(0.22, 0.04, 0.0);
        p.orientation = face_viewer(p.position, head_pose, self.prefs.orientation_mode);
        self.global_settings_pose = p;
    }

    fn execute_global_settings_action(
        &mut self,
        now: Instant,
        action: GlobalSettingsAction,
        head_pose: Pose,
    ) -> UiFeedbackCue {
        let mut prefs_changed = false;
        let mut host_shared_changed = false;
        let mut cue = UiFeedbackCue::Click;
        match action {
            GlobalSettingsAction::SelectTab(tab) => self.global_settings_tab = tab,
            GlobalSettingsAction::SetDominantHand(h) => {
                self.prefs.dominant_hand = h;
                prefs_changed = true;
            }
            GlobalSettingsAction::SetDesktopInputMode(m) => {
                self.prefs.desktop_input_mode = m;
                prefs_changed = true;
            }
            GlobalSettingsAction::SetRightClickMode(m) => {
                self.prefs.right_click_mode = m;
                prefs_changed = true;
            }
            GlobalSettingsAction::SetReducedMotion(r) => {
                self.prefs.reduced_motion = r;
                prefs_changed = true;
            }
            GlobalSettingsAction::SetUiHaptics(enabled) => {
                self.prefs.ui_haptics = enabled;
                prefs_changed = true;
                cue = if enabled {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                };
            }
            GlobalSettingsAction::SetUiSounds(enabled) => {
                self.prefs.ui_sounds = enabled;
                prefs_changed = true;
                cue = if enabled {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                };
            }
            GlobalSettingsAction::SetGlanceSensitivity(s) => {
                self.prefs.glance_sensitivity = s;
                prefs_changed = true;
            }
            GlobalSettingsAction::SetOrientationMode(m) => {
                self.prefs.orientation_mode = m;
                prefs_changed = true;
            }
            GlobalSettingsAction::SetDefaultCurved(c) => {
                self.prefs.default_curved = c;
                prefs_changed = true;
            }
            GlobalSettingsAction::SetMaxFps(fps) => {
                self.prefs.max_fps = fps;
                prefs_changed = true;
                host_shared_changed = true;
                if self.streaming_active {
                    self.sync_active_tiles();
                }
            }
            GlobalSettingsAction::ToggleWristPosLocked => {
                self.prefs.wrist_pos_locked = !self.prefs.wrist_pos_locked;
                prefs_changed = true;
                cue = if self.prefs.wrist_pos_locked {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                };
            }
            GlobalSettingsAction::ResetWristOffset => {
                self.prefs.wrist_offset = DEFAULT_WRIST_OFFSET;
                prefs_changed = true;
            }
            GlobalSettingsAction::SetWristShowDate(enabled) => {
                self.prefs.wrist_show_date = enabled;
                prefs_changed = true;
                cue = if enabled {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                };
            }
            GlobalSettingsAction::SetWristShowSeconds(enabled) => {
                self.prefs.wrist_show_seconds = enabled;
                prefs_changed = true;
                cue = if enabled {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                };
            }
            GlobalSettingsAction::SetKeyboardMode(mode) => {
                self.prefs.keyboard_mode = mode;
                if mode == KeyboardMode::FullSize {
                    self.close_key_surface(KeySurface::Numpad);
                }
                prefs_changed = true;
            }
            GlobalSettingsAction::SetKeyboardLayout(layout) => {
                self.prefs.keyboard_layout = layout;
                prefs_changed = true;
            }
            GlobalSettingsAction::SetKeyboardAutoHide(v) => {
                self.prefs.keyboard_auto_hide = v;
                prefs_changed = true;
            }
            GlobalSettingsAction::SetAutoRecenterOnShow(enabled) => {
                self.prefs.auto_recenter_on_show = enabled;
                prefs_changed = true;
                cue = if enabled {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                };
            }
            GlobalSettingsAction::ToggleKeyboardNow => {
                self.toggle_keyboard(head_pose);
                cue = if self.key_surface(KeySurface::Keyboard).open {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                };
            }
            GlobalSettingsAction::ToggleNumpadNow => {
                self.toggle_numpad(head_pose);
                cue = if self.key_surface(KeySurface::Numpad).open {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                };
            }
            GlobalSettingsAction::SetNotificationsEnabled(e) => {
                self.prefs.notifications_enabled = e;
                prefs_changed = true;
                host_shared_changed = true;
            }
            GlobalSettingsAction::SetNotificationPos(p) => {
                self.prefs.notification_pos = p;
                prefs_changed = true;
            }
            GlobalSettingsAction::SetLowBatteryWarn(pct) => {
                self.prefs.low_battery_warn_pct = pct;
                self.low_battery_alerted = false;
                prefs_changed = true;
            }
            GlobalSettingsAction::SendTestNotification => {
                self.push_local_notification(
                    "ALVR Overlay",
                    "Test Notification",
                    "Toast placement and motion preview",
                );
                cue = UiFeedbackCue::Notification;
            }
            GlobalSettingsAction::SaveLayoutSlot(slot) => {
                self.save_layout_slot(slot, now);
                cue = UiFeedbackCue::Confirm;
            }
            GlobalSettingsAction::LoadLayoutSlot(slot) => {
                self.load_layout_slot(slot, now);
                cue = UiFeedbackCue::Confirm;
            }
            GlobalSettingsAction::ClearLayoutSlot(slot) => {
                self.clear_layout_slot(slot, now);
                cue = UiFeedbackCue::Close;
            }
            GlobalSettingsAction::Close => {
                self.global_settings_open = false;
                cue = UiFeedbackCue::Close;
            }
            GlobalSettingsAction::DragSlider(_) => {}
        }
        if prefs_changed {
            self.persist_prefs();
        }
        if host_shared_changed {
            self.sync_shared_host_config();
        }
        cue
    }

    fn execute_picker_action(&mut self, action: PickerAction, _head_pose: Pose) -> UiFeedbackCue {
        match action {
            PickerAction::Refresh => {
                self.pending_packets
                    .push(OverlayClientPacket::RequestSources);
                UiFeedbackCue::Click
            }
            PickerAction::PrevPage => {
                self.picker_page = self.picker_page.saturating_sub(1);
                UiFeedbackCue::Click
            }
            PickerAction::NextPage => {
                self.picker_page = self.picker_page.saturating_add(1);
                UiFeedbackCue::Click
            }
            PickerAction::Close => {
                self.picker_panel = None;
                UiFeedbackCue::Close
            }
            PickerAction::SelectSource(source_id) => {
                let source_title = self
                    .available_sources
                    .iter()
                    .find(|s| s.id == source_id)
                    .map(|s| s.title.clone())
                    .unwrap_or_default();
                if let Some(panel_id) = self.picker_panel.take()
                    && let Some(p) = self.panels.iter_mut().find(|p| p.id == panel_id)
                {
                    p.source_id = source_id;
                    p.source_title = source_title;
                    self.sync_active_tiles();
                }
                UiFeedbackCue::Confirm
            }
        }
    }

    fn push_vk(&mut self, vk: u16, pressed: bool) {
        self.pending_packets
            .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey { vk, pressed }));
    }

    fn modifier_indicators(&self) -> crate::ui_widgets::ModifierIndicators {
        crate::ui_widgets::ModifierIndicators {
            shift: self.vkeys.indicator(Modifier::Shift),
            ctrl: self.vkeys.indicator(Modifier::Ctrl),
            alt: self.vkeys.indicator(Modifier::Alt),
            win: self.vkeys.indicator(Modifier::Win),
        }
    }

    /// Releases every key/modifier still down on the host (keyboard closed, overlay hidden).
    fn release_held_keys(&mut self) {
        self.vkeys.release_all(&mut self.pending_packets);
    }

    /// Closes one key surface and releases the keys that were held on it. Modifiers are released
    /// only once no key surface remains open.
    fn close_key_surface(&mut self, surface: KeySurface) {
        self.key_surface_mut(surface).open = false;
        self.vkeys
            .release_surface(&mut self.pending_packets, surface);
        if !KeySurface::ALL
            .iter()
            .any(|&s| self.key_surface(s).open)
        {
            self.release_held_keys();
        }
    }

    /// Fixed shortcut chord. Keys the user already holds stay down (like pressing a physical
    /// shortcut while a modifier is held); one-shot modifiers are not consumed.
    fn send_shortcut(&mut self, chord: &[u16]) {
        let mods: Vec<u16> = chord
            .iter()
            .copied()
            .filter(|&vk| {
                !Modifier::ALL
                    .iter()
                    .any(|&m| m.vk() == vk && self.vkeys.is_down(m))
            })
            .collect();
        for &vk in &mods {
            self.push_vk(vk, true);
        }
        for &vk in mods.iter().rev() {
            self.push_vk(vk, false);
        }
    }

    /// Non-pointer surface action (tests, harness). Keys are instant press+release; modifiers
    /// toggle their latch. Pointer interaction goes through `handle_ui_interaction` instead.
    fn execute_key_action(
        &mut self,
        surface: KeySurface,
        action: KeyAction,
        head_pose: Pose,
    ) -> UiFeedbackCue {
        if let Some(m) = keyboard_modifier(&action) {
            self.vkeys
                .tap_modifier(&mut self.pending_packets, Instant::now(), m);
            return if self.vkeys.is_down(m) {
                UiFeedbackCue::ToggleOn
            } else {
                UiFeedbackCue::ToggleOff
            };
        }
        match action {
            KeyAction::VirtualKey(vk) => {
                self.vkeys.tap_key(&mut self.pending_packets, vk);
                UiFeedbackCue::KeyPress
            }
            KeyAction::ShortcutScreenshot => {
                self.send_shortcut(&[VK_LWIN, 0x10, b'S' as u16]);
                UiFeedbackCue::KeyPress
            }
            KeyAction::ShortcutCopy => {
                self.send_shortcut(&[0x11, b'C' as u16]);
                UiFeedbackCue::KeyPress
            }
            KeyAction::ShortcutPaste => {
                self.send_shortcut(&[0x11, b'V' as u16]);
                UiFeedbackCue::KeyPress
            }
            KeyAction::ToggleNumpad => {
                self.toggle_key_surface(KeySurface::Numpad, head_pose);
                if self.key_surface(KeySurface::Numpad).open {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            KeyAction::ToggleVoice => {
                self.pending_packets.push(OverlayClientPacket::VoiceToggle);
                UiFeedbackCue::Click
            }
            KeyAction::ToggleMoveLock => {
                let rt = &mut self.key_surfaces[surface.index()];
                rt.move_locked = !rt.move_locked;
                if rt.move_locked {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            KeyAction::Close => {
                self.close_key_surface(surface);
                UiFeedbackCue::Close
            }
            KeyAction::ToggleShift
            | KeyAction::ToggleCtrl
            | KeyAction::ToggleAlt
            | KeyAction::ToggleWin => unreachable!("handled as modifiers above"),
        }
    }

    #[cfg(test)]
    fn execute_keyboard_action(&mut self, action: KeyboardAction, head_pose: Pose) -> UiFeedbackCue {
        self.execute_key_action(KeySurface::Keyboard, action, head_pose)
    }

    fn toggle_key_surface(&mut self, surface: KeySurface, head_pose: Pose) {
        if self.key_surface(surface).open {
            self.close_key_surface(surface);
            return;
        }
        let pose = match surface {
            KeySurface::Keyboard => {
                let mut base =
                    spawn_pose_in_front_of_head(head_pose, 0.80, self.prefs.orientation_mode);
                base.position += base.orientation * Vec3::new(0.0, -0.22, 0.0);
                base.orientation =
                    (face_viewer(base.position, head_pose, self.prefs.orientation_mode)
                        * Quat::from_rotation_x(self.keyboard_tilt_rad))
                    .normalize();
                base
            }
            KeySurface::Numpad => {
                let keyboard = self.key_surface(KeySurface::Keyboard);
                let kb_open = keyboard.open;
                let kb_pose = keyboard.pose;
                if kb_open {
                    let kb_sz = self.key_surface_size_m(KeySurface::Keyboard);
                    let np_sz = self.key_surface_size_m(KeySurface::Numpad);
                    let right_offset = kb_pose.orientation
                        * Vec3::new(kb_sz.x * 0.5 + np_sz.x * 0.5 + 0.022, 0.0, 0.0);
                    Pose {
                        orientation: kb_pose.orientation,
                        position: kb_pose.position + right_offset,
                    }
                } else {
                    let mut base =
                        spawn_pose_in_front_of_head(head_pose, 0.78, self.prefs.orientation_mode);
                    base.position += base.orientation * Vec3::new(0.28, -0.22, 0.0);
                    base.orientation = (face_viewer(
                        base.position,
                        head_pose,
                        self.prefs.orientation_mode,
                    ) * Quat::from_rotation_x(self.keyboard_tilt_rad))
                    .normalize();
                    base
                }
            }
        };
        let rt = self.key_surface_mut(surface);
        rt.pose = pose;
        rt.open = true;
        rt.hidden_by_toggle = false;
    }

    fn toggle_numpad(&mut self, head_pose: Pose) {
        self.toggle_key_surface(KeySurface::Numpad, head_pose);
    }

    fn toggle_keyboard(&mut self, head_pose: Pose) {
        self.toggle_key_surface(KeySurface::Keyboard, head_pose);
    }

    pub fn render_panels(
        &mut self,
        head_pose: Pose,
        left_wrist: Option<Pose>,
        right_wrist: Option<Pose>,
    ) -> Vec<RenderOverlayPanel> {
        let Some(layout) = self.atlas_layout.clone() else {
            return Vec::new();
        };

        let now = Instant::now();
        let reduced = self.prefs.reduced_motion;
        let mut out = Vec::with_capacity(self.panels.len());

        for panel in &self.panels {
            let want_shown = self.panel_want_shown(panel);
            let ch = self
                .panel_motion
                .entry(panel.id)
                .or_insert_with(|| MotionChannel::new(MotionSpec::DESKTOP_PANEL));
            let progress = if reduced {
                ch.snap(want_shown, now);
                ch.eased()
            } else {
                ch.update(now, want_shown)
            };
            if !ch.is_visible() || progress <= 0.005 {
                continue;
            }
            let spec = ch.spec();

            let Some(tile) = layout.tiles.iter().find(|t| t.overlay_id == panel.id) else {
                continue;
            };
            let Some(base_pose) = resolve_panel_world_pose(
                panel.anchor,
                panel.local_pose,
                head_pose,
                left_wrist,
                right_wrist,
            ) else {
                continue;
            };
            let base_size = panel_size_meters(panel.width_meters, tile.source_resolution);
            let (pose, size, opacity) = apply_origin_motion(
                base_pose,
                base_size,
                panel.opacity.clamp(0.25, 1.0),
                progress,
                spec,
            );
            let hovered = self
                .hovered_panel
                .iter()
                .any(|h| h.is_some_and(|(id, _)| id == panel.id));
            let extras = self.extras_for(panel.id);

            let layer = RenderLayer {
                pose,
                size_meters: size,
                opacity,
                sort_key: LayerSortKey::panel(
                    pose.position.distance(head_pose.position),
                    out.len(),
                ),
                content: LayerContent::Panel(PanelLayerContent {
                    id: panel.id,
                    shape: panel.shape,
                    brightness: extras.brightness.clamp(0.4, 1.0),
                    atlas_rect: tile.atlas_rect,
                    hovered,
                }),
            };
            out.push(RenderOverlayPanel::from(layer));
        }
        out
    }

    /// Generates the texture upload (if the surface's visual signature changed) for one resolved
    /// surface. Pose/size/opacity/sort-depth/motion are handled by `render_ui_surfaces`; this
    /// method only owns each surface's payload-specific rasterization and dirty signature.
    #[allow(clippy::too_many_arguments)]
    fn render_surface_upload(
        &mut self,
        kind: UiSurfaceKind,
        now: Instant,
        hovered: [Option<usize>; 2],
        placements: &[SurfacePlacement],
        layout_feedback_sig: u64,
    ) -> (UVec2, Option<SurfaceUpload>) {
        let owner = placements
            .iter()
            .find(|p| p.kind == kind)
            .and_then(|p| p.owner);
        match kind {
            UiSurfaceKind::Toolbar => {
                let updated = if let Some(panel_id) = owner
                    && let Some(panel) = self.panels.iter().find(|p| p.id == panel_id)
                {
                    let (title, tag) = self.source_labels_for(panel);
                    let extras = self.extras_for(panel_id);
                    let settings_open = self.settings_panel == Some(panel_id);
                    let sig = hash_values(&[
                        panel.id.0 as u64,
                        hash_str(&title),
                        hash_str(&tag),
                        extras.pinned as u64,
                        settings_open as u64,
                        hovered_sig(hovered),
                    ]);
                    if sig != self.surface_sigs.get(&kind).copied().unwrap_or(0) {
                        let buttons = match self.surface_buttons(kind, now) {
                            SurfaceButtons::Toolbar(buttons) => buttons,
                            _ => unreachable!("surface_buttons returned the wrong kind"),
                        };
                        self.surface_sigs.insert(kind, sig);
                        Some(render_toolbar(&buttons, hovered))
                    } else {
                        None
                    }
                } else {
                    None
                };
                (
                    UVec2::new(TOOLBAR_TEX_W, TOOLBAR_TEX_H),
                    updated.map(SurfaceUpload::Full),
                )
            }
            UiSurfaceKind::PanelSettings => {
                let updated = if let Some(panel_id) = owner
                    && let Some(panel) = self.panels.iter().find(|p| p.id == panel_id)
                {
                    let extras = self.extras_for(panel_id);
                    let curve_bucket = match panel.shape {
                        OverlayShape::Quad => 0u64,
                        OverlayShape::Cylinder { central_angle } => {
                            (central_angle * 100.0) as u64
                        }
                    };
                    let scale_state = self.scale_state_for(panel);
                    let scale_sig = scale_state.map_or(0u64, |s| {
                        ((s.scale_percent as u64) << 4)
                            | ((s.can_decrease as u64) << 2)
                            | ((s.can_increase as u64) << 1)
                            | (s.is_modified as u64)
                    });
                    let sig = hash_values(&[
                        panel.id.0 as u64,
                        extras.pinned as u64,
                        extras.move_locked as u64,
                        (extras.brightness * 100.0) as u64,
                        panel.anchor as u64,
                        panel.interactive as u64,
                        (panel.width_meters * 100.0) as u64,
                        (panel.opacity * 100.0) as u64,
                        curve_bucket,
                        scale_sig,
                        hovered_sig(hovered),
                    ]);
                    if sig != self.surface_sigs.get(&kind).copied().unwrap_or(0) {
                        let buttons = match self.surface_buttons(kind, now) {
                            SurfaceButtons::PanelSettings(buttons) => buttons,
                            _ => unreachable!("surface_buttons returned the wrong kind"),
                        };
                        self.surface_sigs.insert(kind, sig);
                        Some(render_panel_settings(&buttons, hovered))
                    } else {
                        None
                    }
                } else {
                    None
                };
                (
                    UVec2::new(SETTINGS_TEX_W, SETTINGS_TEX_H),
                    updated.map(SurfaceUpload::Full),
                )
            }
            UiSurfaceKind::WristWatch => {
                let session_mins = now.saturating_duration_since(self.session_start).as_secs() / 60;
                let can_add = self.panels.len() < MAX_PANELS;
                let time_sig = if self.prefs.wrist_show_seconds {
                    hash_str(&self.system_status.local_time_hhmmss)
                } else {
                    hash_str(&self.system_status.local_time_hhmm)
                };
                let date_sig = if self.prefs.wrist_show_date {
                    hash_str(&self.system_status.local_date)
                } else {
                    0
                };
                let sig = hash_values(&[
                    self.visible as u64,
                    can_add as u64,
                    self.key_surface(KeySurface::Keyboard).open as u64,
                    self.wrist_menu_open as u64,
                    self.hmd_battery_percent.unwrap_or(255) as u64,
                    session_mins,
                    self.prefs.wrist_show_date as u64,
                    self.prefs.wrist_show_seconds as u64,
                    time_sig,
                    date_sig,
                    hovered_sig(hovered),
                ]);
                let updated = if sig != self.surface_sigs.get(&kind).copied().unwrap_or(0) {
                    let buttons = match self.surface_buttons(kind, now) {
                        SurfaceButtons::WristWatch(buttons) => buttons,
                        _ => unreachable!("surface_buttons returned the wrong kind"),
                    };
                    self.surface_sigs.insert(kind, sig);
                    Some(render_wrist_watch(
                        &self.system_status,
                        self.hmd_battery_percent,
                        session_mins * 60,
                        self.prefs.wrist_show_date,
                        self.prefs.wrist_show_seconds,
                        &buttons,
                        hovered,
                    ))
                } else {
                    None
                };
                (
                    UVec2::new(WRIST_TEX_W, WRIST_TEX_H),
                    updated.map(SurfaceUpload::Full),
                )
            }
            UiSurfaceKind::WristMenu => {
                let prefs_active =
                    self.global_settings_open && self.global_settings_tab != SettingsTab::Layouts;
                let layouts_active =
                    self.global_settings_open && self.global_settings_tab == SettingsTab::Layouts;
                let sig = hash_values(&[
                    self.system_status.audio.muted as u64,
                    (self.system_status.audio.master_volume * 100.0) as u64,
                    self.metrics_open as u64,
                    prefs_active as u64,
                    layouts_active as u64,
                    hovered_sig(hovered),
                ]);
                let updated = if sig != self.surface_sigs.get(&kind).copied().unwrap_or(0) {
                    let buttons = match self.surface_buttons(kind, now) {
                        SurfaceButtons::WristMenu(buttons) => buttons,
                        _ => unreachable!("surface_buttons returned the wrong kind"),
                    };
                    self.surface_sigs.insert(kind, sig);
                    Some(render_wrist_menu(&buttons, hovered))
                } else {
                    None
                };
                (
                    UVec2::new(WRIST_MENU_TEX_W, WRIST_MENU_TEX_H),
                    updated.map(SurfaceUpload::Full),
                )
            }
            UiSurfaceKind::SourcePicker => {
                let updated = if placements
                    .iter()
                    .any(|p| p.kind == kind && p.want_open)
                {
                    let title = "Select Monitor / Window";
                    let sig = hash_values(&[
                        self.picker_page as u64,
                        self.available_sources.len() as u64,
                        hash_str(title),
                        hovered_sig(hovered),
                    ]);
                    if sig != self.surface_sigs.get(&kind).copied().unwrap_or(0) {
                        let buttons = match self.surface_buttons(kind, now) {
                            SurfaceButtons::SourcePicker(buttons) => buttons,
                            _ => unreachable!("surface_buttons returned the wrong kind"),
                        };
                        self.surface_sigs.insert(kind, sig);
                        Some(render_source_picker(title, &buttons, hovered))
                    } else {
                        None
                    }
                } else {
                    None
                };
                (
                    UVec2::new(PICKER_TEX_W, PICKER_TEX_H),
                    updated.map(SurfaceUpload::Full),
                )
            }
            UiSurfaceKind::Keyboard | UiSurfaceKind::Numpad => {
                let surface = if kind == UiSurfaceKind::Keyboard {
                    KeySurface::Keyboard
                } else {
                    KeySurface::Numpad
                };
                let mode = self.prefs.keyboard_mode;
                let tex_size = key_surface_tex_size(surface, mode);
                let base_sig = self.ensure_key_surface_buttons(surface);
                let upload = {
                    let rt = &mut self.key_surfaces[surface.index()];
                    let buttons = &rt.buttons;
                    let cache = &mut rt.pixel_cache;
                    cache.update(
                        tex_size,
                        base_sig,
                        hovered,
                        buttons,
                        || render_key_surface(surface, mode, buttons, [None; 2]),
                        |canvas, btn, hovered| draw_key_button(canvas, surface, btn, hovered),
                    )
                };
                (tex_size, upload)
            }
            UiSurfaceKind::Metrics => {
                let atlas_res = self
                    .atlas_layout
                    .as_ref()
                    .map_or(UVec2::ZERO, |l| l.atlas_resolution);
                let sig = hash_values(&[
                    self.metrics_pinned as u64,
                    self.prefs.telemetry_refresh_rate as u64,
                    (self.latest_metrics.total_latency_ms * 10.0) as u64,
                    (self.latest_metrics.client_fps * 10.0) as u64,
                    (self.latest_metrics.video_bitrate_mbps * 10.0) as u64,
                    self.latest_metrics.video_packets_per_sec as u64,
                    self.latency_history.len() as u64,
                    self.hmd_battery_percent.unwrap_or(255) as u64,
                    self.panels.len() as u64,
                    hovered_sig(hovered),
                ]);
                let updated = if sig != self.surface_sigs.get(&kind).copied().unwrap_or(0) {
                    let buttons = match self.surface_buttons(kind, now) {
                        SurfaceButtons::Metrics(buttons) => buttons,
                        _ => unreachable!("surface_buttons returned the wrong kind"),
                    };
                    let lat_vec: Vec<f32> = self.latency_history.iter().copied().collect();
                    let fps_vec: Vec<f32> = self.fps_history.iter().copied().collect();
                    self.surface_sigs.insert(kind, sig);
                    Some(render_metrics_panel(
                        &self.latest_metrics,
                        &lat_vec,
                        &fps_vec,
                        self.hmd_battery_percent,
                        self.system_status.pc_battery_percent,
                        atlas_res,
                        self.panels.len(),
                        &buttons,
                        hovered,
                    ))
                } else {
                    None
                };
                (
                    UVec2::new(METRICS_TEX_W, METRICS_TEX_H),
                    updated.map(SurfaceUpload::Full),
                )
            }
            UiSurfaceKind::GlobalSettings => {
                let slot_counts = self.layout_store.slot_panel_counts();
                let sig = hash_values(&[
                    self.global_settings_tab as u64,
                    self.prefs.dominant_hand as u64,
                    self.prefs.desktop_input_mode as u64,
                    self.prefs.right_click_mode as u64,
                    self.prefs.reduced_motion as u64,
                    self.prefs.ui_haptics as u64,
                    self.prefs.ui_sounds as u64,
                    (self.prefs.pointer_smoothing * 100.0) as u64,
                    (self.prefs.scroll_speed * 100.0) as u64,
                    self.prefs.glance_sensitivity as u64,
                    (self.prefs.wrist_scale * 100.0) as u64,
                    self.prefs.wrist_pos_locked as u64,
                    self.prefs.wrist_show_date as u64,
                    self.prefs.wrist_show_seconds as u64,
                    self.prefs.orientation_mode as u64,
                    self.prefs.default_curved as u64,
                    (self.prefs.default_width_m * 100.0) as u64,
                    self.prefs.max_fps as u64,
                    self.prefs.keyboard_mode as u64,
                    self.prefs.keyboard_layout as u64,
                    (self.prefs.keyboard_scale * 100.0) as u64,
                    self.prefs.keyboard_auto_hide as u64,
                    self.prefs.auto_recenter_on_show as u64,
                    self.prefs.notifications_enabled as u64,
                    (self.prefs.notification_scale * 100.0) as u64,
                    self.prefs.notification_pos as u64,
                    self.prefs.low_battery_warn_pct as u64,
                    self.layout_store.active_slot as u64,
                    slot_counts[0] as u64,
                    slot_counts[1] as u64,
                    slot_counts[2] as u64,
                    slot_counts[3] as u64,
                    layout_feedback_sig,
                    hovered_sig(hovered),
                ]);
                let updated = if sig != self.surface_sigs.get(&kind).copied().unwrap_or(0) {
                    let buttons = match self.surface_buttons(kind, now) {
                        SurfaceButtons::GlobalSettings(buttons) => buttons,
                        _ => unreachable!("surface_buttons returned the wrong kind"),
                    };
                    self.surface_sigs.insert(kind, sig);
                    Some(render_global_settings(
                        self.global_settings_tab,
                        &slot_counts,
                        self.layout_store.active_slot,
                        &buttons,
                        hovered,
                    ))
                } else {
                    None
                };
                (
                    UVec2::new(GLOBAL_SETTINGS_TEX_W, GLOBAL_SETTINGS_TEX_H),
                    updated.map(SurfaceUpload::Full),
                )
            }
            UiSurfaceKind::Notification => {
                let active_notifications: Vec<HostNotification> = self
                    .notifications
                    .iter()
                    .map(|(notif, _)| notif.clone())
                    .collect();
                let texture_size = UVec2::new(
                    NOTIF_TEX_W,
                    NOTIF_TEX_H * active_notifications.len() as u32,
                );
                let updated = if !active_notifications.is_empty() {
                    let ids: Vec<u64> = active_notifications
                        .iter()
                        .map(|notif| notif.id)
                        .collect();
                    if self.last_notif_ids != ids {
                        self.last_notif_ids = ids;
                        Some(render_notifications(&active_notifications))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let upload = updated.map(|(pixels, _)| SurfaceUpload::Full(pixels));
                (texture_size, upload)
            }
        }
    }

    /// Produces active + exiting animated overlay UI Quad surfaces, rasterizing RGBA ONLY when
    /// dirty. Visibility policies, placements, motion and sort depths come from the single
    /// per-frame resolved surface table.
    pub fn render_ui_surfaces(
        &mut self,
        head_pose: Pose,
        left_wrist: Option<Pose>,
        right_wrist: Option<Pose>,
    ) -> Vec<RenderUiSurface> {
        let now = Instant::now();

        // Expire toasts before resolving the surface table so the queue length used for the
        // texture/stack size matches what is rendered this frame.
        while let Some((_, ts)) = self.notifications.front() {
            if now.saturating_duration_since(*ts) >= NOTIFICATION_LIFETIME {
                self.notifications.pop_front();
            } else {
                break;
            }
        }

        let layout_feedback_sig: u64 = match self.layout_feedback_state(now) {
            None => 0,
            Some(LayoutSlotFeedback::Saved(s)) => 10 + s as u64,
            Some(LayoutSlotFeedback::Loaded(s)) => 20 + s as u64,
            Some(LayoutSlotFeedback::Cleared(s)) => 30 + s as u64,
            Some(LayoutSlotFeedback::Error(s)) => 40 + s as u64,
        };
        let mut surfaces: Vec<RenderUiSurface> = Vec::new();
        let mut rendered_depths: HashMap<UiSurfaceKind, f32> = HashMap::new();

        let panel_depth = |panels: &[OverlayPanelConfig], id: OverlayId| -> Option<f32> {
            let panel = panels.iter().find(|p| p.id == id)?;
            let wp = resolve_panel_world_pose(
                panel.anchor,
                panel.local_pose,
                head_pose,
                left_wrist,
                right_wrist,
            )?;
            Some(wp.position.distance(head_pose.position))
        };

        let hovered_snapshot = self.hovered_ui;
        let hover_for = |kind: UiSurfaceKind| -> [Option<usize>; 2] {
            let mut out = [None; 2];
            for (i, slot) in hovered_snapshot.iter().enumerate() {
                if let Some((k, idx)) = slot
                    && *k == kind
                {
                    out[i] = *idx;
                }
            }
            canonical_hover_pair(out)
        };

        let placements = self.resolve_surfaces(now, head_pose, left_wrist, right_wrist);

        // Render in the historical layer order. The final submission order is still decided by
        // `sort_overlay_layers` from the explicit sort depths computed below.
        for kind in UiSurfaceKind::RENDER_ORDER {
            let Some(placement) = placements.iter().find(|p| p.kind == kind) else {
                continue;
            };
            let Some(base_pose) = placement.pose else {
                continue;
            };
            // Toasts disappear immediately when the queue empties (no exit animation), matching
            // the previous behavior where the render was gated on `has_notifications`.
            if kind == UiSurfaceKind::Notification && !placement.want_open {
                continue;
            }
            if placement.live_pose {
                self.last_ui_poses.insert(kind, base_pose);
            }
            if placement.live_size {
                self.last_ui_sizes.insert(kind, placement.size_meters);
            }
            let (progress, visible, spec) = self.tick_ui_motion(kind, now, placement.want_open);
            if !(visible && progress > 0.005) {
                continue;
            }
            let hovered = hover_for(kind);

            let (texture_size, upload) = self.render_surface_upload(
                kind,
                now,
                hovered,
                &placements,
                layout_feedback_sig,
            );

            let mut base_pose = base_pose;
            let mut base_size = placement.size_meters;
            if kind == UiSurfaceKind::Notification {
                let count = self.notifications.len() as f32;
                let unit_size = self.notif_size_m();
                base_size = Vec2::new(unit_size.x, unit_size.y * count);
                let shift = (count - 1.0) * unit_size.y * 0.5
                    * match self.prefs.notification_pos {
                        NotifPosition::BottomCenter => 1.0,
                        NotifPosition::TopRight | NotifPosition::TopCenter => -1.0,
                    };
                base_pose.position += base_pose.orientation * Vec3::new(0.0, shift, 0.0);
            }
            let (pose, size_meters, opacity) =
                apply_origin_motion(base_pose, base_size, 1.0, progress, spec);
            let sort_depth = placement.sort_depth(
                head_pose,
                pose,
                |id| panel_depth(&self.panels, id),
                |k| rendered_depths.get(&k).copied(),
            );
            rendered_depths.insert(kind, sort_depth);
            let layer = RenderLayer {
                pose,
                size_meters,
                opacity,
                sort_key: LayerSortKey::ui(sort_depth, surfaces.len()),
                content: LayerContent::Ui(UiLayerContent {
                    kind,
                    texture_size,
                    upload,
                }),
            };
            surfaces.push(RenderUiSurface::from(layer));
        }

        surfaces
    }

    fn source_resolution_for(&self, id: OverlayId) -> UVec2 {
        if let Some(layout) = &self.atlas_layout
            && let Some(tile) = layout.tiles.iter().find(|t| t.overlay_id == id)
        {
            return tile.source_resolution;
        }
        UVec2::new(1920, 1080)
    }
}

fn is_gazing_at_point(head_pose: Pose, target_pos: Vec3, min_dot: f32) -> bool {
    let delta = target_pos - head_pose.position;
    let dist = delta.length();
    if !(WRIST_GAZE_MIN_DIST_M..=WRIST_GAZE_MAX_DIST_M).contains(&dist) {
        return false;
    }
    let to_target = delta / dist;
    let head_forward = (head_pose.orientation * Vec3::NEG_Z).normalize_or_zero();
    head_forward.dot(to_target) >= min_dot
}

fn hash_values(vals: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &v in vals {
        h ^= v;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn hash_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::virtual_keys::{KEY_REPEAT_DELAY, KEY_REPEAT_INTERVAL};
    use crate::prefs::KeyboardLayout;
    use crate::ui_widgets::{
        build_keyboard_buttons, draw_keyboard_button, keyboard_tex_size, render_keyboard,
    };
    use alvr_overlay_protocol::{AtlasTileLayout, CaptureSourceId};

    #[test]
    fn panel_settings_scale_controls_work_for_monitors_and_windows() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(3840, 2160), 60, None);
        let mon_id = CaptureSourceId(0);
        let win_id = CaptureSourceId(0x1234);
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![
                CaptureSourceInfo {
                    id: mon_id.clone(),
                    kind: CaptureSourceKind::Monitor,
                    title: "Display 1".into(),
                    resolution: UVec2::new(1920, 1080),
                    is_primary: true,
                    scale_state: Some(SourceScaleState {
                        scale_percent: 100,
                        can_decrease: true,
                        can_increase: true,
                        is_modified: false,
                    }),
                },
                CaptureSourceInfo {
                    id: win_id.clone(),
                    kind: CaptureSourceKind::Window,
                    title: "Editor".into(),
                    resolution: UVec2::new(1280, 720),
                    is_primary: false,
                    scale_state: Some(SourceScaleState {
                        scale_percent: 80,
                        can_decrease: true,
                        can_increase: true,
                        is_modified: true,
                    }),
                },
            ]),
            head,
        );
        assert!(mgr.add_primary_panel(head));
        let panel_id = mgr.panels[0].id;

        // Decreasing monitor scale sends AdjustSourceScale(Decrease).
        mgr.pending_packets.clear();
        mgr.execute_settings_action(
            SettingsAction::AdjustScale(panel_id, ScaleStepDirection::Decrease),
            head,
        );
        assert!(mgr.pending_packets.contains(&OverlayClientPacket::AdjustSourceScale {
            source_id: mon_id.clone(),
            direction: ScaleStepDirection::Decrease,
            max_resolution: UVec2::new(3840, 2160),
        }));

        // Duplicate clicks while pending are ignored until AvailableSources arrives.
        mgr.pending_packets.clear();
        mgr.execute_settings_action(
            SettingsAction::AdjustScale(panel_id, ScaleStepDirection::Decrease),
            head,
        );
        assert!(mgr.pending_packets.is_empty());

        // Switching to the modified window source allows restoring it directly.
        mgr.scale_request_pending = false;
        mgr.panels[0].source_id = win_id.clone();
        mgr.execute_settings_action(SettingsAction::RestoreScale(panel_id), head);
        assert!(mgr.pending_packets.contains(&OverlayClientPacket::RestoreSourceScale {
            source_id: win_id,
        }));
    }

    #[test]
    fn toggle_right_click_mod_and_grip_trigger_scale_work() {
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let src = CaptureSourceId(0);
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: src.clone(),
                kind: CaptureSourceKind::Monitor,
                title: "Display 1".into(),
                resolution: UVec2::new(1920, 1080),
                is_primary: true,
                scale_state: None,
            }]),
            head,
        );
        mgr.handle_server_packet(
            OverlayServerPacket::AtlasLayout(AtlasLayout {
                layout_version: 1,
                atlas_resolution: UVec2::new(1920, 1088),
                tiles: vec![AtlasTileLayout {
                    overlay_id: OverlayId(1),
                    source_id: src,
                    atlas_rect: AtlasRect {
                        x: 0,
                        y: 0,
                        width: 1920,
                        height: 1080,
                    },
                    source_resolution: UVec2::new(1920, 1080),
                }],
            }),
            head,
        );

        // 1. Double-tap Left X toggles visibility cleanly
        let t0 = Instant::now();
        let tap_on = [
            HandOverlayInput {
                quick_toggle_tap: true,
                ..Default::default()
            },
            HandOverlayInput::default(),
        ];
        mgr.update_interaction(t0, head, tap_on, vec![], |_| None);
        mgr.update_interaction(
            t0 + Duration::from_millis(80),
            head,
            [HandOverlayInput::default(); 2],
            vec![],
            |_| None,
        );
        let (_, toggle_pkts) = mgr.update_interaction(
            t0 + Duration::from_millis(180),
            head,
            tap_on,
            vec![],
            |_| None,
        );
        assert!(mgr.is_visible());
        assert!(toggle_pkts
            .iter()
            .any(|p| matches!(p, OverlayClientPacket::SetStreamingActive(true))));

        // 2. Touch A + Pull Trigger sends Right Click and masks SteamVR
        let right_aim = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.55, 0.0),
        };
        let (filtered, pkts) = mgr.update_interaction(
            t0 + Duration::from_millis(240),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(right_aim),
                    primary_click: true,
                    right_click_touch_mod: true,
                    ..Default::default()
                },
            ],
            vec![ButtonEntry {
                path_id: 99,
                value: alvr_packets::ButtonValue::Binary(true),
            }],
            |id| (id == 99).then_some(HandSide::Right),
        );
        assert!(filtered.is_empty());
        assert!(pkts.iter().any(|p| matches!(
            p,
            OverlayClientPacket::Pointer(OverlayPointerEvent::Button {
                button: MouseButton::Right,
                pressed: true,
                ..
            })
        )));

        // Releasing Trigger even after releasing A touch still releases Right button cleanly!
        let (_, rel_pkts) = mgr.update_interaction(
            t0 + Duration::from_millis(280),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(right_aim),
                    primary_click: false,
                    right_click_touch_mod: false,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        assert!(rel_pkts.iter().any(|p| matches!(
            p,
            OverlayClientPacket::Pointer(OverlayPointerEvent::Button {
                button: MouseButton::Right,
                pressed: false,
                ..
            })
        )));

        // 3. Grip + Trigger forward enlarges panel width
        let initial_w = mgr.panels[0].width_meters;
        mgr.update_interaction(
            t0 + Duration::from_millis(320),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(right_aim),
                    grab_held: true,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        mgr.update_interaction(
            t0 + Duration::from_millis(350),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(right_aim),
                    grab_held: true,
                    primary_click: true,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        let forward_aim = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.55, -0.15),
        };
        mgr.update_interaction(
            t0 + Duration::from_millis(380),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(forward_aim),
                    grab_held: true,
                    primary_click: true,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        assert!(mgr.panels[0].width_meters > initial_w + 0.3);
    }

    #[test]
    fn wrist_watch_only_appears_when_deliberately_looked_at() {
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        let head_forward = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.65, 0.0),
        };
        // Natural resting left hand in front of torso (~28° below eye level, 0.42 m away)
        let resting_wrist = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(-0.08, 1.38, -0.35),
        };
        let hands = [
            HandOverlayInput {
                wrist_pose: Some(resting_wrist),
                ..Default::default()
            },
            HandOverlayInput::default(),
        ];

        let t0 = Instant::now();
        // 1. Looking straight ahead never shows the watch, even over prolonged time
        for step in 0..10 {
            let t = t0 + Duration::from_millis(step * 40);
            mgr.update_interaction(t, head_forward, hands, vec![], |_| None);
            assert!(
                !mgr.wrist_watch_wanted(t),
                "watch must stay hidden when looking straight ahead"
            );
        }

        // 2. Turn head directly toward the watch position
        let watch_pos = mgr
            .wrist_watch_pose(head_forward, Some(resting_wrist), None)
            .unwrap()
            .position;
        let to_watch = (watch_pos - head_forward.position).normalize();
        let head_looking_at_watch = Pose {
            orientation: Quat::from_rotation_arc(Vec3::NEG_Z, to_watch),
            position: head_forward.position,
        };

        // Brief 40 ms pass (< 90 ms dwell) must not flash the watch
        let t_pass = t0 + Duration::from_millis(500);
        mgr.update_interaction(t_pass, head_looking_at_watch, hands, vec![], |_| None);
        assert!(!mgr.wrist_watch_wanted(t_pass));
        mgr.update_interaction(
            t_pass + Duration::from_millis(40),
            head_looking_at_watch,
            hands,
            vec![],
            |_| None,
        );
        assert!(!mgr.wrist_watch_wanted(t_pass + Duration::from_millis(40)));

        // Sustained gaze (>= 90 ms dwell) reveals the watch
        let t_reveal = t_pass + Duration::from_millis(100);
        mgr.update_interaction(t_reveal, head_looking_at_watch, hands, vec![], |_| None);
        assert!(mgr.wrist_watch_wanted(t_reveal));

        // 3. Slight off-center gaze (~22°, inside 26° Normal maintain hysteresis) stays visible
        // continuously even past the 180 ms exit grace.
        let head_slight_offset = Pose {
            orientation: head_looking_at_watch.orientation * Quat::from_rotation_x(22f32.to_radians()),
            position: head_forward.position,
        };
        let mut t_hold = t_reveal;
        for _ in 0..7 {
            t_hold += Duration::from_millis(40);
            mgr.update_interaction(t_hold, head_slight_offset, hands, vec![], |_| None);
            assert!(
                mgr.wrist_watch_wanted(t_hold),
                "watch must stay open inside maintain hysteresis cone"
            );
        }

        // 4. Looking back straight ahead hides the watch promptly after the short exit grace
        let t_away = t_hold + Duration::from_millis(220);
        mgr.update_interaction(t_away, head_forward, hands, vec![], |_| None);
        assert!(
            !mgr.wrist_watch_wanted(t_away),
            "watch must hide promptly once user looks away"
        );
    }

    #[test]
    fn keyboard_hover_uses_incremental_dirty_rect_patches_matching_full_render() {
        let mode = KeyboardMode::Compact;
        let tex = keyboard_tex_size(mode);
        let btns = build_keyboard_buttons(
            mode,
            KeyboardLayout::Ansi,
            crate::ui_widgets::ModifierIndicators::default(),
            false,
            false,
            &VoiceStatus::Disabled,
        );
        let mut cache = SurfacePixelCache::default();

        // 1. Initial render emits Full
        let first = cache.update(
            tex,
            42,
            [Some(10), None],
            &btns,
            || render_keyboard(mode, &btns, [None; 2]),
            draw_keyboard_button,
        );
        assert!(matches!(first, Some(SurfaceUpload::Full(_))));

        // 2. Identical hover (regardless of hand slot order) emits None (zero CPU/GPU work)
        let same = cache.update(
            tex,
            42,
            [None, Some(10)],
            &btns,
            || render_keyboard(mode, &btns, [None; 2]),
            draw_keyboard_button,
        );
        assert!(same.is_none());

        // 3. Adding a second hand hovering key 25 while first stays on key 10 patches ONLY key 25!
        let dual = cache.update(
            tex,
            42,
            [Some(10), Some(25)],
            &btns,
            || render_keyboard(mode, &btns, [None; 2]),
            draw_keyboard_button,
        );
        let Some(SurfaceUpload::Patches(dual_patches)) = dual else {
            panic!("expected incremental Patch when second hand hovers a key");
        };
        assert_eq!(dual_patches.len(), 1);
        let dual_reference = render_keyboard(mode, &btns, [Some(10), Some(25)]);
        assert_eq!(cache.working_pixels, dual_reference);

        // 4. Moving first hand off key 10 while second stays on key 25 patches ONLY key 10!
        let moved = cache.update(
            tex,
            42,
            [None, Some(25)],
            &btns,
            || render_keyboard(mode, &btns, [None; 2]),
            draw_keyboard_button,
        );
        let Some(SurfaceUpload::Patches(patches)) = moved else {
            panic!("expected incremental Patches on hover change");
        };
        assert_eq!(patches.len(), 1);
        let patch_bytes: usize = patches.iter().map(|p| p.rgba.len()).sum();
        let full_bytes = (tex.x * tex.y * 4) as usize;
        assert!(
            patch_bytes * 20 < full_bytes,
            "patch upload ({patch_bytes} B) should be <5% of full ({full_bytes} B)"
        );

        // 5. Cached working pixels must match a fresh full render with hover=[None, Some(25)]
        let reference = render_keyboard(mode, &btns, [None, Some(25)]);
        assert_eq!(cache.working_pixels, reference);

        // 6. JIS single L-shaped Enter key hover & unhover must preserve neighboring `]` key pixels!
        let jis_btns = build_keyboard_buttons(
            KeyboardMode::Compact,
            KeyboardLayout::Jis,
            crate::ui_widgets::ModifierIndicators::default(),
            false,
            false,
            &VoiceStatus::Disabled,
        );
        let enter_indices: Vec<usize> = jis_btns
            .iter()
            .enumerate()
            .filter(|(_, b)| b.action == KeyboardAction::VirtualKey(0x0D))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(enter_indices.len(), 1, "JIS keyboard must have exactly ONE L-shaped Enter key");
        let enter_idx = enter_indices[0];
        let mut jis_cache = SurfacePixelCache::default();
        jis_cache.update(
            tex,
            99,
            [None; 2],
            &jis_btns,
            || render_keyboard(KeyboardMode::Compact, &jis_btns, [None; 2]),
            draw_keyboard_button,
        );
        jis_cache.update(
            tex,
            99,
            [None, Some(enter_idx)],
            &jis_btns,
            || render_keyboard(KeyboardMode::Compact, &jis_btns, [None; 2]),
            draw_keyboard_button,
        );
        let jis_ref = render_keyboard(KeyboardMode::Compact, &jis_btns, [None, Some(enter_idx)]);
        assert_eq!(jis_cache.working_pixels, jis_ref);
    }

    #[test]
    fn keyboard_grab_matches_panel_controls_move_scale_and_stick_tilt() {
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        mgr.toggle_keyboard(head);
        assert!(mgr.key_surface(KeySurface::Keyboard).open);

        let initial_scale = mgr.prefs.keyboard_scale;
        let to_kb = (mgr.key_surface(KeySurface::Keyboard).pose.position - head.position).normalize();
        let aim_start = Pose {
            orientation: Quat::from_rotation_arc(Vec3::NEG_Z, to_kb),
            position: head.position,
        };

        let t0 = Instant::now();
        // 1. Grab keyboard with right hand
        mgr.update_interaction(
            t0,
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(aim_start),
                    grab_held: true,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );

        // 2. Grip + Trigger forward enlarges keyboard_scale without firing any key press
        let (_, pkts1) = mgr.update_interaction(
            t0 + Duration::from_millis(30),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(aim_start),
                    grab_held: true,
                    primary_click: true,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        assert!(
            !pkts1
                .iter()
                .any(|p| matches!(p, OverlayClientPacket::Key(_))),
            "Grip+Trigger scaling must not trigger keyboard keys"
        );
        let forward_aim = Pose {
            orientation: aim_start.orientation,
            position: aim_start.position + to_kb * 0.12,
        };
        mgr.update_interaction(
            t0 + Duration::from_millis(60),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(forward_aim),
                    grab_held: true,
                    primary_click: true,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        assert!(mgr.prefs.keyboard_scale > initial_scale + 0.1);

        // 3. Stick X adjusts keyboard tilt pitch smoothly
        mgr.update_interaction(
            t0 + Duration::from_millis(90),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(aim_start),
                    grab_held: true,
                    stick: Vec2::new(1.0, 0.0),
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        assert!(mgr.keyboard_tilt_rad < -0.01);
    }

    #[test]
    fn large_panel_resize_distance_scaled_ui_wrist_add_and_position_persistence() {
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.prefs.reduced_motion = true;
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let primary_src = CaptureSourceId(0);
        let secondary_src = CaptureSourceId(1);
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![
                CaptureSourceInfo {
                    id: primary_src.clone(),
                    kind: CaptureSourceKind::Monitor,
                    title: "Display 1".into(),
                    resolution: UVec2::new(1920, 1080),
                    is_primary: true,
                    scale_state: None,
                },
                CaptureSourceInfo {
                    id: secondary_src.clone(),
                    kind: CaptureSourceKind::Monitor,
                    title: "Display 2".into(),
                    resolution: UVec2::new(1920, 1080),
                    is_primary: false,
                    scale_state: None,
                },
            ]),
            head,
        );

        // 1. While hidden, WristWatch first button is ShowOverlay (Eye icon); clicking it reveals
        // the overlay and spawns a primary-source panel when none exist, then switches to Add (Plus).
        let watch_btns = mgr.ui_buttons(UiSurfaceKind::WristWatch);
        assert_eq!(watch_btns[0].icon.as_deref(), Some("Eye"));
        let add_uv = Vec2::new(
            (watch_btns[0].rect_uv[0] + watch_btns[0].rect_uv[2]) * 0.5,
            (watch_btns[0].rect_uv[1] + watch_btns[0].rect_uv[3]) * 0.5,
        );
        mgr.handle_ui_interaction(
            Instant::now(),
            1,
            HandSide::Right,
            UiSurfaceKind::WristWatch,
            add_uv,
            true,
            true,
            head,
        );
        assert!(mgr.is_visible());
        assert_eq!(mgr.panels.len(), 1);
        assert_eq!(mgr.panels[0].source_id, primary_src);
        assert_eq!(
            mgr.ui_buttons(UiSurfaceKind::WristWatch)[0].icon.as_deref(),
            Some("Plus")
        );

        // User can then switch that panel's source via its toolbar source picker
        let panel_id = mgr.panels[0].id;
        mgr.execute_toolbar_action(ToolbarAction::OpenSourcePicker(panel_id), head);
        assert_eq!(mgr.picker_panel, Some(panel_id));
        mgr.execute_picker_action(PickerAction::SelectSource(secondary_src.clone()), head);
        assert_eq!(mgr.panels[0].source_id, secondary_src);

        // 2. Panel can be resized much larger than the old 3.0 m limit
        mgr.apply_panel_slider(panel_id, PanelSliderKind::Size, 1.0);
        assert!((mgr.panels[0].width_meters - PANEL_MAX_WIDTH_M).abs() < 1e-4);
        assert!(mgr.panels[0].width_meters >= 6.0);

        // 3. Pushing panel far away keeps toolbar & popover apparent angular size above floor
        let far_pos = Vec3::new(1.2, 2.1, -5.0);
        mgr.panels[0].local_pose = Pose {
            orientation: face_viewer(far_pos, head, mgr.prefs.orientation_mode),
            position: far_pos,
        };
        mgr.settings_panel = Some(panel_id);
        let surfaces = mgr.render_ui_surfaces(head, None, None);
        let tb = surfaces
            .iter()
            .find(|s| s.kind == UiSurfaceKind::Toolbar)
            .expect("toolbar visible");
        let ps = surfaces
            .iter()
            .find(|s| s.kind == UiSurfaceKind::PanelSettings)
            .expect("settings visible");
        let tb_dist = tb.pose.position.distance(head.position);
        assert!(tb.size_meters.x > TOOLBAR_SIZE_M.x * 2.5);
        assert!(
            tb.size_meters.y / tb_dist >= (TOOLBAR_SIZE_M.y / UI_MIN_ANGULAR_REF_DIST_M) * 0.90,
            "toolbar angular height should stay near reference floor"
        );
        assert!(ps.size_meters.x > SETTINGS_SIZE_M.x * 2.5);

        // 4. Curvature at 100% stays bounded to a natural arc angle and scales radius with width
        mgr.apply_panel_slider(panel_id, PanelSliderKind::Curvature, 1.0);
        match mgr.panels[0].shape {
            OverlayShape::Cylinder { central_angle } => {
                assert!((central_angle - CYLINDER_MAX_ANGLE_RAD).abs() < 1e-4);
                let radius = crate::geometry::cylinder_radius(mgr.panels[0].width_meters, central_angle);
                assert!(
                    radius > 6.0,
                    "8m wide panel at 100% curvature should have cinema-scale radius, got {radius}"
                );
            }
            OverlayShape::Quad => panic!("expected curved cylinder at 100% curvature"),
        }

        // 5. Hide and re-show preserves panel position AND open floating tools (Stats, Prefs, Keyboard)
        let now = Instant::now();
        mgr.execute_wrist_menu_action(now, WristMenuAction::ToggleMetrics, head);
        mgr.execute_wrist_menu_action(now, WristMenuAction::ToggleGlobalSettings, head);
        mgr.toggle_keyboard(head);
        assert!(
            mgr.metrics_open
                && mgr.global_settings_open
                && mgr.key_surface(KeySurface::Keyboard).open
        );

        let saved_pose = mgr.panels[0].local_pose;
        mgr.toggle_visibility(head);
        assert!(!mgr.is_visible());
        let hidden_surfaces = mgr.render_ui_surfaces(head, None, None);
        assert!(
            !hidden_surfaces
                .iter()
                .any(|s| matches!(
                    s.kind,
                    UiSurfaceKind::Metrics | UiSurfaceKind::GlobalSettings | UiSurfaceKind::Keyboard
                )),
            "unpinned Stats, Prefs, and auto-hide Keyboard must hide when overlay is hidden"
        );

        let turned_head = Pose {
            orientation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            position: Vec3::new(0.5, 1.6, 0.5),
        };
        mgr.toggle_visibility(turned_head);
        assert!(mgr.is_visible());
        assert!(
            (mgr.panels[0].local_pose.position - saved_pose.position).length() < 1e-5,
            "panel position must be preserved across hide/show"
        );
        let restored_surfaces = mgr.render_ui_surfaces(turned_head, None, None);
        assert!(restored_surfaces.iter().any(|s| s.kind == UiSurfaceKind::Metrics));
        assert!(restored_surfaces.iter().any(|s| s.kind == UiSurfaceKind::GlobalSettings));
        assert!(restored_surfaces.iter().any(|s| s.kind == UiSurfaceKind::Keyboard));

        // Explicit Recenter still moves the panel in front of the user
        mgr.execute_wrist_menu_action(now, WristMenuAction::RecenterWorldPanels, turned_head);
        assert!(
            (mgr.panels[0].local_pose.position - saved_pose.position).length() > 0.5,
            "explicit recenter should relocate world panel"
        );
    }

    #[test]
    fn auto_recenter_on_show_is_opt_in() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let turned_head = Pose {
            orientation: Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            position: Vec3::new(0.5, 1.6, 0.5),
        };

        for enabled in [false, true] {
            let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
            mgr.handle_server_packet(
                OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                    id: CaptureSourceId(0),
                    kind: CaptureSourceKind::Monitor,
                    title: "Display 1".into(),
                    resolution: UVec2::new(1920, 1080),
                    is_primary: true,
                    scale_state: None,
                }]),
                head,
            );
            assert!(!mgr.prefs.auto_recenter_on_show);
            mgr.prefs.auto_recenter_on_show = enabled;
            mgr.toggle_visibility(head);
            assert_eq!(mgr.panels.len(), 1);
            let saved = mgr.panels[0].local_pose.position;
            mgr.toggle_visibility(head);
            assert!(!mgr.is_visible());
            mgr.toggle_visibility(turned_head);
            assert!(mgr.is_visible());
            let moved = (mgr.panels[0].local_pose.position - saved).length() > 0.5;
            assert_eq!(moved, enabled);
        }
    }

    #[test]
    fn settings_auto_save_isolated_from_host_config_and_layout_slots_roundtrip() {
        let dir = std::env::temp_dir().join(format!(
            "alvr_overlay_slots_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);

        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, Some(dir.clone()));
        mgr.prefs.reduced_motion = true;
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let src = CaptureSourceId(0);
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: src.clone(),
                kind: CaptureSourceKind::Monitor,
                title: "Display 1".into(),
                resolution: UVec2::new(1920, 1080),
                is_primary: true,
                scale_state: None,
            }]),
            head,
        );

        let now = Instant::now();
        mgr.pending_packets.clear();

        // 1. Quest-only setting auto-saves immediately without pressing Save and does NOT spam UpdateSharedHostConfig
        mgr.execute_global_settings_action(
            now,
            GlobalSettingsAction::SetKeyboardLayout(KeyboardLayout::Jis),
            head,
        );
        mgr.execute_global_settings_action(
            now,
            GlobalSettingsAction::SetDominantHand(DominantHand::Left),
            head,
        );
        assert!(
            !mgr.pending_packets
                .iter()
                .any(|p| matches!(p, OverlayClientPacket::UpdateSharedHostConfig { .. })),
            "Quest-only prefs must not emit UpdateSharedHostConfig"
        );

        // Shared host setting DOES sync to host
        mgr.execute_global_settings_action(now, GlobalSettingsAction::SetMaxFps(30), head);
        assert!(
            mgr.pending_packets
                .iter()
                .any(|p| matches!(p, OverlayClientPacket::UpdateSharedHostConfig { max_fps: 30, .. })),
            "Shared max_fps change must emit UpdateSharedHostConfig"
        );

        // Receiving PC HostConfig updates shared fields without clobbering Quest-only settings
        let mut pc_cfg = SharedHostConfig::default();
        pc_cfg.max_fps = 60;
        pc_cfg.notifications_enabled = false;
        mgr.handle_server_packet(OverlayServerPacket::HostConfig(pc_cfg), head);
        assert_eq!(mgr.prefs.max_fps, 60);
        assert!(!mgr.prefs.notifications_enabled);
        assert_eq!(mgr.prefs.keyboard_layout, KeyboardLayout::Jis);
        assert_eq!(mgr.prefs.dominant_hand, DominantHand::Left);

        // 2. Multi-slot layout presets: save 1-panel layout to Slot 0, 2-panel layout to Slot 1
        mgr.add_primary_panel(head);
        let id1 = mgr.panels[0].id;
        mgr.panels[0].width_meters = 2.2;
        mgr.panel_extras.insert(
            id1,
            PanelUiExtras {
                pinned: true,
                move_locked: true,
                brightness: 0.72,
            },
        );
        mgr.execute_global_settings_action(now, GlobalSettingsAction::SaveLayoutSlot(0), head);
        assert_eq!(mgr.layout_store.slot_panel_counts(), [1, 0, 0, 0]);

        mgr.add_primary_panel(head);
        mgr.panels[0].width_meters = 1.5;
        mgr.execute_global_settings_action(now, GlobalSettingsAction::SaveLayoutSlot(1), head);
        assert_eq!(mgr.layout_store.slot_panel_counts(), [1, 2, 0, 0]);

        // Load Slot 0 restores 1-panel layout with its saved width & extras
        mgr.execute_global_settings_action(now, GlobalSettingsAction::LoadLayoutSlot(0), head);
        assert_eq!(mgr.panels.len(), 1);
        assert!((mgr.panels[0].width_meters - 2.2).abs() < 1e-4);
        let extras = mgr.extras_for(id1);
        assert!(extras.pinned && extras.move_locked && (extras.brightness - 0.72).abs() < 1e-4);

        // Load Slot 1 switches back to the 2-panel layout
        mgr.execute_global_settings_action(now, GlobalSettingsAction::LoadLayoutSlot(1), head);
        assert_eq!(mgr.panels.len(), 2);
        assert!((mgr.panels[0].width_meters - 1.5).abs() < 1e-4);

        // Fresh manager restores active slot (Slot 1) and auto-saved Quest prefs
        let restored = OverlayManager::new(true, UVec2::new(2560, 1440), 60, Some(dir.clone()));
        assert_eq!(restored.layout_store.active_slot, 1);
        assert_eq!(restored.panels.len(), 2);
        assert_eq!(restored.prefs.keyboard_layout, KeyboardLayout::Jis);
        assert_eq!(restored.prefs.dominant_hand, DominantHand::Left);

        // Clearing Slot 0 empties only Slot 0
        mgr.execute_global_settings_action(now, GlobalSettingsAction::ClearLayoutSlot(0), head);
        assert_eq!(mgr.layout_store.slot_panel_counts(), [0, 2, 0, 0]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn overlay_layers_sort_strictly_back_to_front_by_depth() {
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.prefs.reduced_motion = true;
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let left_wrist = Some(Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(-0.04, 1.48, -0.34),
        });
        let src = CaptureSourceId(0);
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: src.clone(),
                kind: CaptureSourceKind::Monitor,
                title: "Display 1".into(),
                resolution: UVec2::new(1920, 1080),
                is_primary: true,
                scale_state: None,
            }]),
            head,
        );
        mgr.add_primary_panel(head);
        let panel_id = mgr.panels[0].id;
        mgr.handle_server_packet(
            OverlayServerPacket::AtlasLayout(AtlasLayout {
                layout_version: 1,
                atlas_resolution: UVec2::new(1920, 1080),
                tiles: vec![alvr_overlay_protocol::AtlasTileLayout {
                    overlay_id: panel_id,
                    source_id: src,
                    source_resolution: UVec2::new(1920, 1080),
                    atlas_rect: AtlasRect {
                        x: 0,
                        y: 0,
                        width: 1920,
                        height: 1080,
                    },
                }],
            }),
            head,
        );
        mgr.settings_panel = Some(panel_id);
        mgr.toggle_keyboard(head);
        mgr.wrist_visible_until = Some(Instant::now() + Duration::from_secs(5));
        mgr.wrist_menu_open = true;

        let panels = mgr.render_panels(head, left_wrist, None);
        let surfaces = mgr.render_ui_surfaces(head, left_wrist, None);
        let ordered = sort_overlay_layers(&panels, &surfaces);

        let pos_of_panel = ordered
            .iter()
            .position(|l| *l == OrderedOverlayLayer::Panel(0))
            .expect("panel present");
        let pos_of = |kind: UiSurfaceKind| {
            let idx = surfaces.iter().position(|s| s.kind == kind).expect("surface present");
            ordered
                .iter()
                .position(|l| *l == OrderedOverlayLayer::Ui(idx))
                .expect("ordered surface")
        };

        // Back-to-front submission order: Panel -> Toolbar -> PanelSettings -> Keyboard -> WristWatch -> WristMenu
        assert!(pos_of_panel < pos_of(UiSurfaceKind::Toolbar));
        assert!(pos_of(UiSurfaceKind::Toolbar) < pos_of(UiSurfaceKind::PanelSettings));
        assert!(pos_of(UiSurfaceKind::PanelSettings) < pos_of(UiSurfaceKind::Keyboard));
        assert!(pos_of(UiSurfaceKind::Keyboard) < pos_of(UiSurfaceKind::WristWatch));
        assert!(pos_of(UiSurfaceKind::WristWatch) < pos_of(UiSurfaceKind::WristMenu));

        // Pulling the desktop panel closer than the keyboard puts Panel in front of Keyboard
        mgr.panels[0].local_pose.position = Vec3::new(0.0, 1.55, -0.55);
        let panels_near = mgr.render_panels(head, left_wrist, None);
        let surfaces_near = mgr.render_ui_surfaces(head, left_wrist, None);
        let ordered_near = sort_overlay_layers(&panels_near, &surfaces_near);
        let panel_pos_near = ordered_near
            .iter()
            .position(|l| *l == OrderedOverlayLayer::Panel(0))
            .unwrap();
        let kb_idx_near = surfaces_near
            .iter()
            .position(|s| s.kind == UiSurfaceKind::Keyboard)
            .unwrap();
        let kb_pos_near = ordered_near
            .iter()
            .position(|l| *l == OrderedOverlayLayer::Ui(kb_idx_near))
            .unwrap();
        let watch_idx_near = surfaces_near
            .iter()
            .position(|s| s.kind == UiSurfaceKind::WristWatch)
            .unwrap();
        let watch_pos_near = ordered_near
            .iter()
            .position(|l| *l == OrderedOverlayLayer::Ui(watch_idx_near))
            .unwrap();
        assert!(
            kb_pos_near < panel_pos_near && panel_pos_near < watch_pos_near,
            "closer panel must draw in front of farther keyboard, while wrist watch stays in front of both"
        );
    }

    #[test]
    fn size_slider_keeps_menu_anchored_curved_panel_does_not_steal_hits_and_click_outside_dismisses() {
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.prefs.reduced_motion = true;
        mgr.prefs.pointer_smoothing = 0.0;
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let src = CaptureSourceId(0);
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: src.clone(),
                kind: CaptureSourceKind::Monitor,
                title: "Display 1".into(),
                resolution: UVec2::new(1920, 1080),
                is_primary: true,
                scale_state: None,
            }]),
            head,
        );
        mgr.add_primary_panel(head);
        let panel_id = mgr.panels[0].id;
        mgr.handle_server_packet(
            OverlayServerPacket::AtlasLayout(AtlasLayout {
                layout_version: 1,
                atlas_resolution: UVec2::new(1920, 1080),
                tiles: vec![AtlasTileLayout {
                    overlay_id: panel_id,
                    source_id: src,
                    source_resolution: UVec2::new(1920, 1080),
                    atlas_rect: AtlasRect {
                        x: 0,
                        y: 0,
                        width: 1920,
                        height: 1080,
                    },
                }],
            }),
            head,
        );

        let aim_at = |target: Vec3| Pose {
            orientation: Quat::from_rotation_arc(Vec3::NEG_Z, (target - head.position).normalize()),
            position: head.position,
        };
        let uv_world_point = |pose: Pose, size: Vec2, uv: Vec2| {
            let local = Vec3::new((uv.x - 0.5) * size.x, (0.5 - uv.y) * size.y, 0.0);
            pose.position + pose.orientation * local
        };

        // 1. Open PanelSettings via Toolbar action and record initial toolbar & popover poses
        mgr.execute_toolbar_action(ToolbarAction::ToggleSettings(panel_id), head);
        assert_eq!(mgr.settings_panel, Some(panel_id));
        let tb_before = mgr.toolbar_pose_for_focused(head, None, None).unwrap();
        let (_, ps_pose_before, ps_size_before) = mgr.settings_popover_pose(head, None, None).unwrap();

        let size_btn = mgr
            .ui_buttons(UiSurfaceKind::PanelSettings)
            .into_iter()
            .find(|b| b.label == "Size")
            .expect("Size slider button");
        let start_uv = Vec2::new(
            (size_btn.rect_uv[0] + size_btn.rect_uv[2]) * 0.5,
            (size_btn.rect_uv[1] + size_btn.rect_uv[3]) * 0.5,
        );
        let t0 = Instant::now();
        // Press on Size slider
        mgr.update_interaction(
            t0,
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(aim_at(uv_world_point(ps_pose_before, ps_size_before, start_uv))),
                    primary_click: true,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        // Drag far right AND drift vertically off the slider track; menu stays anchored and drag continues
        let drag_uv = Vec2::new(0.98, 0.05);
        mgr.update_interaction(
            t0 + Duration::from_millis(30),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(aim_at(uv_world_point(ps_pose_before, ps_size_before, drag_uv))),
                    primary_click: true,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        let tb_during = mgr.toolbar_pose_for_focused(head, None, None).unwrap();
        let (_, ps_pose_during, _) = mgr.settings_popover_pose(head, None, None).unwrap();
        assert!(
            mgr.panels[0].width_meters > 6.5,
            "Size slider drag should resize panel even with vertical ray drift, got {}",
            mgr.panels[0].width_meters
        );
        assert!(
            tb_during.pose.position.y < tb_before.pose.position.y - 0.5,
            "Toolbar should follow the resized panel immediately"
        );
        assert!(
            (ps_pose_during.position.y - ps_pose_before.position.y).abs() < 1e-4,
            "PanelSettings Y must stay anchored while resizing"
        );
        // Release trigger while keeping cursor on PanelSettings -> PanelSettings stays anchored
        mgr.update_interaction(
            t0 + Duration::from_millis(60),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(aim_at(uv_world_point(ps_pose_before, ps_size_before, start_uv))),
                    primary_click: false,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        let (_, ps_pose_still_hovered, _) = mgr.settings_popover_pose(head, None, None).unwrap();
        assert!(
            (ps_pose_still_hovered.position.y - ps_pose_before.position.y).abs() < 1e-4,
            "PanelSettings must stay anchored while cursor remains over it"
        );
        // Move cursor off PanelSettings -> PanelSettings catches up above the moved Toolbar
        let away_aim = Pose {
            orientation: Quat::from_rotation_y(std::f32::consts::PI),
            position: head.position,
        };
        mgr.update_interaction(
            t0 + Duration::from_millis(75),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(away_aim),
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        let (_, ps_pose_after_leave, _) = mgr.settings_popover_pose(head, None, None).unwrap();
        assert!(
            ps_pose_after_leave.position.y < ps_pose_before.position.y - 0.5,
            "PanelSettings should follow Toolbar once cursor leaves PanelSettings"
        );

        // 2. Narrow panel with maximum curvature: PanelSettings outer edge stays in front of cylinder
        // and raycasts to its outer edge are never stolen by the curved panel.
        mgr.panels[0].width_meters = PANEL_MIN_WIDTH_M;
        mgr.panels[0].shape = OverlayShape::Cylinder {
            central_angle: CYLINDER_MAX_ANGLE_RAD,
        };
        let (_, ps_pose_curved, ps_size_curved) = mgr.settings_popover_pose(head, None, None).unwrap();
        let edge_pt = uv_world_point(ps_pose_curved, ps_size_curved, Vec2::new(0.95, 0.5));
        mgr.update_interaction(
            t0 + Duration::from_millis(90),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(aim_at(edge_pt)),
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        assert!(
            matches!(mgr.hovered_ui[1], Some((UiSurfaceKind::PanelSettings, _))),
            "Curved panel must not steal cursor from PanelSettings edge, hovered_ui={:?}, hovered_panel={:?}",
            mgr.hovered_ui[1],
            mgr.hovered_panel[1]
        );

        // 3. Clicking the desktop panel dismisses PanelSettings without sending a PC mouse click,
        // and releases the height anchor so the toolbar snaps to the new panel size.
        mgr.panels[0].width_meters = 3.0;
        let panel_top = mgr.panels[0].local_pose.position
            + mgr.panels[0].local_pose.orientation * Vec3::new(0.0, 0.55, 0.0);
        let (_, pkts_dismiss) = mgr.update_interaction(
            t0 + Duration::from_millis(120),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(aim_at(panel_top)),
                    primary_click: true,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        assert_eq!(mgr.settings_panel, None, "Trigger on panel should dismiss PanelSettings");
        assert!(
            !pkts_dismiss
                .iter()
                .any(|p| matches!(p, OverlayClientPacket::Pointer(OverlayPointerEvent::Button { .. }))),
            "Dismissing popover on panel must not leak a mouse press to the desktop"
        );
        let (_, pkts_release) = mgr.update_interaction(
            t0 + Duration::from_millis(150),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(aim_at(panel_top)),
                    primary_click: false,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        assert!(
            !pkts_release
                .iter()
                .any(|p| matches!(p, OverlayClientPacket::Pointer(OverlayPointerEvent::Button { .. }))),
            "Releasing after popover dismiss must not leak a mouse release to the desktop"
        );
        let tb_after_close = mgr.toolbar_pose_for_focused(head, None, None).unwrap();
        assert!(
            tb_after_close.pose.position.y < tb_before.pose.position.y - 0.3,
            "Toolbar should re-anchor to the resized panel's bottom edge once PanelSettings closes"
        );

        // SourcePicker also dismisses when clicking outside in empty space
        mgr.execute_toolbar_action(ToolbarAction::OpenSourcePicker(panel_id), head);
        assert_eq!(mgr.picker_panel, Some(panel_id));
        mgr.update_interaction(
            t0 + Duration::from_millis(180),
            head,
            [
                HandOverlayInput::default(),
                HandOverlayInput {
                    aim_pose: Some(away_aim),
                    primary_click: true,
                    ..Default::default()
                },
            ],
            vec![],
            |_| None,
        );
        assert_eq!(mgr.picker_panel, None, "Trigger in empty space should dismiss SourcePicker");
    }

    #[test]
    fn ui_feedback_emits_for_hover_click_slider_detents_grab_and_respects_prefs() {
        use crate::feedback::UiSoundKind;

        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.prefs.reduced_motion = true;
        mgr.prefs.pointer_smoothing = 0.0;
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let src = CaptureSourceId(0);
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: src,
                kind: CaptureSourceKind::Monitor,
                title: "Display 1".into(),
                resolution: UVec2::new(1920, 1080),
                is_primary: true,
                scale_state: None,
            }]),
            head,
        );

        let aim_at = |target: Vec3| Pose {
            position: head.position,
            orientation: Quat::from_rotation_arc(
                -Vec3::Z,
                (target - head.position).normalize(),
            ),
        };

        // 1. Toggle overlay ON -> OverlayShow haptic only
        mgr.toggle_visibility(head);
        let fb = mgr.take_feedback();
        assert_eq!(fb.len(), 1);
        assert_eq!(fb[0].haptic.unwrap().hand, HandSide::Left);
        assert!(fb[0].sound.is_none());

        // 2. Hovering a toolbar button emits Hover haptic once, not every frame while staying on it
        let tb = mgr.toolbar_pose_for_focused(head, None, None).unwrap();
        let tb_btns = mgr.ui_buttons(UiSurfaceKind::Toolbar);
        let gear_btn = tb_btns
            .iter()
            .find(|b| b.icon.as_deref() == Some("Gear"))
            .unwrap();
        let gear_uv = Vec2::new(
            (gear_btn.rect_uv[0] + gear_btn.rect_uv[2]) * 0.5,
            (gear_btn.rect_uv[1] + gear_btn.rect_uv[3]) * 0.5,
        );
        let gear_world = tb.pose.position
            + tb.pose.orientation
                * Vec3::new((gear_uv.x - 0.5) * tb.size.x, (0.5 - gear_uv.y) * tb.size.y, 0.0);

        let t0 = Instant::now();
        let hover_hand = HandOverlayInput {
            aim_pose: Some(aim_at(gear_world)),
            ..Default::default()
        };
        mgr.update_interaction(t0, head, [HandOverlayInput::default(), hover_hand], vec![], |_| None);
        let fb_hover = mgr.take_feedback();
        assert_eq!(fb_hover.len(), 1);
        assert_eq!(fb_hover[0].haptic.unwrap().hand, HandSide::Right);
        assert!(fb_hover[0].sound.is_none());

        // Staying on the same button does not re-emit hover
        mgr.update_interaction(
            t0 + Duration::from_millis(50),
            head,
            [HandOverlayInput::default(), hover_hand],
            vec![],
            |_| None,
        );
        assert!(mgr.take_feedback().is_empty());

        // 3. Clicking Gear opens PanelSettings with haptic only
        let click_hand = HandOverlayInput {
            aim_pose: Some(aim_at(gear_world)),
            primary_click: true,
            ..Default::default()
        };
        mgr.update_interaction(
            t0 + Duration::from_millis(60),
            head,
            [HandOverlayInput::default(), click_hand],
            vec![],
            |_| None,
        );
        let fb_click = mgr.take_feedback();
        assert_eq!(fb_click.len(), 1);
        assert_eq!(fb_click[0].haptic.unwrap().hand, HandSide::Right);
        assert!(fb_click[0].sound.is_none());

        // 4. Slider emits haptic only when crossing a detent step
        let target = ActiveSliderTarget::Global(GlobalSliderKind::ScrollSpeed);
        mgr.apply_active_slider(1, HandSide::Right, target, 0.20, true);
        assert_eq!(mgr.take_feedback().len(), 1);
        mgr.apply_active_slider(1, HandSide::Right, target, 0.21, false);
        assert!(mgr.take_feedback().is_empty(), "tiny move within same detent should stay silent");
        mgr.apply_active_slider(1, HandSide::Right, target, 0.30, false);
        let fb_tick = mgr.take_feedback();
        assert_eq!(fb_tick.len(), 1);
        assert_eq!(fb_tick[0].haptic.unwrap().hand, HandSide::Right);
        assert!(fb_tick[0].sound.is_none());

        // 5. Keyboard KeyPress emits both haptic and KeyPress sound
        let cue = mgr.execute_keyboard_action(KeyboardAction::VirtualKey(0x41), head);
        mgr.emit_feedback(cue, Some(HandSide::Right));
        let fb_key = mgr.take_feedback();
        assert_eq!(fb_key.len(), 1);
        assert_eq!(fb_key[0].haptic.unwrap().hand, HandSide::Right);
        assert_eq!(fb_key[0].sound.unwrap().kind, UiSoundKind::KeyPress);

        // 6. Notification emits neither haptics nor sound
        mgr.handle_server_packet(
            OverlayServerPacket::Notification(HostNotification {
                id: 42,
                app_name: "Test".into(),
                title: "Ping".into(),
                body: "Hello".into(),
            }),
            head,
        );
        assert!(mgr.take_feedback().is_empty());

        // 7. Disabling haptics/sounds suppresses respective outputs
        mgr.prefs.ui_haptics = false;
        mgr.prefs.ui_sounds = false;
        mgr.toggle_visibility(head);
        let cue = mgr.execute_keyboard_action(KeyboardAction::VirtualKey(0x41), head);
        mgr.emit_feedback(cue, Some(HandSide::Right));
        assert!(mgr.take_feedback().is_empty());
    }

    fn key_events(mgr: &OverlayManager) -> Vec<(u16, bool)> {
        mgr.pending_packets
            .iter()
            .filter_map(|p| match p {
                OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey { vk, pressed }) => {
                    Some((*vk, *pressed))
                }
                _ => None,
            })
            .collect()
    }

    fn kb_button_uv(mgr: &mut OverlayManager, action: KeyboardAction) -> Vec2 {
        mgr.ensure_key_surface_buttons(KeySurface::Keyboard);
        let btn = mgr
            .key_surface(KeySurface::Keyboard)
            .buttons
            .iter()
            .find(|b| b.action == action)
            .unwrap_or_else(|| panic!("{action:?} key"));
        Vec2::new(
            (btn.rect_uv[0] + btn.rect_uv[2]) * 0.5,
            (btn.rect_uv[1] + btn.rect_uv[3]) * 0.5,
        )
    }

    /// One pointer frame on the keyboard for `hand`: begin-of-frame release logic + hit test.
    fn kb_frame(
        mgr: &mut OverlayManager,
        t: Instant,
        hand: usize,
        uv: Option<Vec2>,
        clicked: bool,
        held: bool,
    ) {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        mgr.vkeys
            .begin_frame(&mut mgr.pending_packets, t, hand, held);
        if let Some(uv) = uv {
            let side = if hand == 0 { HandSide::Left } else { HandSide::Right };
            mgr.handle_ui_interaction(t, hand, side, UiSurfaceKind::Keyboard, uv, clicked, held, head);
        }
    }

    #[test]
    fn double_tap_shift_locks_until_tapped_again() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        use crate::virtual_keys::Latch;

        // Single tap: one-shot shift (really down on host), cleared by the next key.
        mgr.execute_keyboard_action(KeyboardAction::ToggleShift, head);
        assert!(mgr.vkeys.is_down(Modifier::Shift));
        mgr.execute_keyboard_action(KeyboardAction::VirtualKey(0x41), head);
        assert!(!mgr.vkeys.is_down(Modifier::Shift));

        // Double tap: locked, survives key presses.
        mgr.execute_keyboard_action(KeyboardAction::ToggleShift, head);
        mgr.execute_keyboard_action(KeyboardAction::ToggleShift, head);
        assert_eq!(mgr.vkeys.latch(Modifier::Shift), Latch::Locked);
        mgr.execute_keyboard_action(KeyboardAction::VirtualKey(0x41), head);
        assert!(mgr.vkeys.is_down(Modifier::Shift));

        // Tap while locked: released.
        mgr.execute_keyboard_action(KeyboardAction::ToggleShift, head);
        assert!(!mgr.vkeys.is_down(Modifier::Shift));
    }

    #[test]
    fn keyboard_key_is_held_while_trigger_is_held_and_repeats_key_down() {
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        let a = kb_button_uv(&mut mgr, KeyboardAction::VirtualKey(0x41));
        let t0 = Instant::now();
        kb_frame(&mut mgr, t0, 1, Some(a), true, true);
        assert_eq!(key_events(&mgr), vec![(0x41, true)], "key-down only on press");
        mgr.pending_packets.clear();
        kb_frame(&mut mgr, t0 + KEY_REPEAT_DELAY / 2, 1, Some(a), false, true);
        assert!(key_events(&mgr).is_empty(), "held, no release, no repeat yet");
        kb_frame(&mut mgr, t0 + KEY_REPEAT_DELAY, 1, Some(a), false, true);
        kb_frame(&mut mgr, t0 + KEY_REPEAT_DELAY + KEY_REPEAT_INTERVAL, 1, Some(a), false, true);
        assert_eq!(key_events(&mgr), vec![(0x41, true), (0x41, true)], "typematic key-down");
        mgr.pending_packets.clear();
        kb_frame(&mut mgr, t0 + KEY_REPEAT_DELAY * 3, 1, Some(a), false, false);
        assert_eq!(key_events(&mgr), vec![(0x41, false)], "released with the trigger");
    }

    #[test]
    fn shift_tap_holds_shift_on_host_for_hover_and_click_then_releases() {
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        let shift = kb_button_uv(&mut mgr, KeyboardAction::ToggleShift);
        let t0 = Instant::now();
        kb_frame(&mut mgr, t0, 1, Some(shift), true, true);
        assert_eq!(key_events(&mgr), vec![(0x10, true)], "Shift goes down immediately");
        kb_frame(&mut mgr, t0 + Duration::from_millis(60), 1, None, false, false);
        assert!(mgr.vkeys.is_down(Modifier::Shift), "tap latches Shift (Discord Shift-hover)");
        mgr.pending_packets.clear();

        // Desktop Shift+click: Shift is released only after the mouse-up.
        mgr.pending_packets.push(OverlayClientPacket::Pointer(OverlayPointerEvent::Button {
            overlay_id: OverlayId(1),
            uv: Vec2::splat(0.5),
            button: MouseButton::Left,
            pressed: true,
        }));
        mgr.vkeys.pointer_button(&mut mgr.pending_packets, true);
        assert!(mgr.vkeys.is_down(Modifier::Shift));
        mgr.vkeys.pointer_button(&mut mgr.pending_packets, false);
        assert_eq!(key_events(&mgr), vec![(0x10, false)]);
    }

    #[test]
    fn alt_held_with_one_hand_while_other_hand_presses_tab_repeatedly() {
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        let alt = kb_button_uv(&mut mgr, KeyboardAction::ToggleAlt);
        let tab = kb_button_uv(&mut mgr, KeyboardAction::VirtualKey(0x09));
        let t0 = Instant::now();
        let ms = Duration::from_millis;
        kb_frame(&mut mgr, t0, 0, Some(alt), true, true);
        for i in 0..2u64 {
            let t = t0 + ms(100 + i * 200);
            kb_frame(&mut mgr, t, 0, Some(alt), false, true);
            kb_frame(&mut mgr, t, 1, Some(tab), true, true);
            kb_frame(&mut mgr, t + ms(80), 0, Some(alt), false, true);
            kb_frame(&mut mgr, t + ms(80), 1, None, false, false);
        }
        kb_frame(&mut mgr, t0 + ms(600), 0, None, false, false);
        assert_eq!(
            key_events(&mgr),
            vec![(0x12, true), (0x09, true), (0x09, false), (0x09, true), (0x09, false), (0x12, false)]
        );
        assert!(!mgr.vkeys.is_down(Modifier::Alt));
    }

    #[test]
    fn win_tap_chords_next_key_and_screenshot_shortcut() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.execute_keyboard_action(KeyboardAction::ToggleWin, head);
        mgr.execute_keyboard_action(KeyboardAction::ToggleShift, head);
        mgr.execute_keyboard_action(KeyboardAction::VirtualKey(b'S' as u16), head);
        let chord = vec![
            (0x10, true),
            (0x53, true),
            (0x53, false),
            (0x10, false),
            (VK_LWIN, false),
        ];
        let mut expected = vec![(VK_LWIN, true)];
        expected.extend(chord);
        assert_eq!(key_events(&mgr), expected);

        mgr.pending_packets.clear();
        mgr.execute_keyboard_action(KeyboardAction::ShortcutScreenshot, head);
        assert_eq!(key_events(&mgr), expected, "one-tap button sends the same chord");
    }

    #[test]
    fn closing_keyboard_or_hiding_overlay_releases_held_keys() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        let win = kb_button_uv(&mut mgr, KeyboardAction::ToggleWin);
        let t0 = Instant::now();
        kb_frame(&mut mgr, t0, 1, Some(win), true, true);
        kb_frame(&mut mgr, t0 + Duration::from_millis(600), 1, Some(win), false, true);
        mgr.pending_packets.clear();
        mgr.execute_keyboard_action(KeyboardAction::Close, head);
        // Lone Win released by the system (not the user): masked so Start does not open.
        assert_eq!(
            key_events(&mgr),
            vec![
                (crate::virtual_keys::VK_MENU_MASK, true),
                (crate::virtual_keys::VK_MENU_MASK, false),
                (VK_LWIN, false)
            ]
        );
        assert!(!mgr.vkeys.is_down(Modifier::Win));
    }

    #[test]
    fn wrist_watch_primary_button_unhides_when_overlay_hidden_and_adds_when_visible() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: CaptureSourceId(0),
                kind: CaptureSourceKind::Monitor,
                title: "Display 1".into(),
                resolution: UVec2::new(1920, 1080),
                is_primary: true,
                scale_state: None,
            }]),
            head,
        );

        // Open overlay (spawns 1 panel), then hide it.
        mgr.toggle_visibility(head);
        assert!(mgr.is_visible());
        assert_eq!(mgr.panels.len(), 1);
        mgr.toggle_visibility(head);
        assert!(!mgr.is_visible());

        // While hidden, wrist primary button should show Eye icon and unhide without adding a panel.
        let hidden_btns = mgr.ui_buttons(UiSurfaceKind::WristWatch);
        assert_eq!(hidden_btns[0].icon.as_deref(), Some("Eye"));
        let btn_uv = Vec2::new(
            (hidden_btns[0].rect_uv[0] + hidden_btns[0].rect_uv[2]) * 0.5,
            (hidden_btns[0].rect_uv[1] + hidden_btns[0].rect_uv[3]) * 0.5,
        );
        mgr.handle_ui_interaction(
            Instant::now(),
            1,
            HandSide::Right,
            UiSurfaceKind::WristWatch,
            btn_uv,
            true,
            true,
            head,
        );
        assert!(mgr.is_visible());
        assert_eq!(mgr.panels.len(), 1, "unhiding must not spawn an extra panel");

        // Now visible, wrist primary button switches to Plus and adds a second panel.
        let visible_btns = mgr.ui_buttons(UiSurfaceKind::WristWatch);
        assert_eq!(visible_btns[0].icon.as_deref(), Some("Plus"));
        mgr.handle_ui_interaction(
            Instant::now(),
            1,
            HandSide::Right,
            UiSurfaceKind::WristWatch,
            btn_uv,
            true,
            true,
            head,
        );
        assert_eq!(mgr.panels.len(), 2);
    }

    #[test]
    fn wrist_clock_date_seconds_and_telemetry_refresh_rate_controls() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let now = Instant::now();
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        assert!(!mgr.prefs.wrist_show_date);
        assert!(!mgr.prefs.wrist_show_seconds);
        assert_eq!(
            mgr.prefs.telemetry_refresh_rate,
            crate::prefs::TelemetryRefreshRate::Hz2
        );
        // Initial telemetry interval is handed to the frontend separately from overlay packets.
        assert_eq!(mgr.take_metrics_interval_request(), Some(500));

        // Toggle wrist date & seconds via GlobalSettings actions
        mgr.execute_global_settings_action(now, GlobalSettingsAction::SetWristShowDate(true), head);
        mgr.execute_global_settings_action(
            now,
            GlobalSettingsAction::SetWristShowSeconds(true),
            head,
        );
        assert!(mgr.prefs.wrist_show_date);
        assert!(mgr.prefs.wrist_show_seconds);

        // Cycle telemetry refresh rate on Metrics panel header (2 Hz -> 4 Hz -> 10 Hz -> 0.5 Hz)
        let metrics_btns = mgr.ui_buttons(UiSurfaceKind::Metrics);
        assert_eq!(metrics_btns[0].label, "2 Hz");
        let rate_uv = Vec2::new(
            (metrics_btns[0].rect_uv[0] + metrics_btns[0].rect_uv[2]) * 0.5,
            (metrics_btns[0].rect_uv[1] + metrics_btns[0].rect_uv[3]) * 0.5,
        );
        mgr.handle_ui_interaction(
            now,
            1,
            HandSide::Right,
            UiSurfaceKind::Metrics,
            rate_uv,
            true,
            true,
            head,
        );
        assert_eq!(
            mgr.prefs.telemetry_refresh_rate,
            crate::prefs::TelemetryRefreshRate::Hz4
        );
        assert_eq!(mgr.take_metrics_interval_request(), Some(250));
        assert_eq!(mgr.ui_buttons(UiSurfaceKind::Metrics)[0].label, "4 Hz");
    }

    #[test]
    fn view_only_panel_stays_refocusable_when_overlay_visible_and_passthrough_when_hidden() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: CaptureSourceId(0),
                kind: CaptureSourceKind::Monitor,
                title: "Display 1".into(),
                resolution: UVec2::new(1920, 1080),
                is_primary: true,
                scale_state: None,
            }]),
            head,
        );

        // Spawn two side-by-side panels so rays to each never overlap.
        mgr.toggle_visibility(head);
        assert!(mgr.add_primary_panel(head));
        assert_eq!(mgr.panels.len(), 2);
        let panel_a = mgr.panels[0].id;
        let panel_b = mgr.panels[1].id;
        mgr.panels[0].local_pose = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(-1.0, 1.6, -1.5),
        };
        mgr.panels[1].local_pose = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(1.0, 1.6, -1.5),
        };

        let aim_at = |target: Vec3| -> Pose {
            let origin = Vec3::new(0.0, 1.5, -0.2);
            let dir = (target - origin).normalize();
            Pose {
                orientation: Quat::from_rotation_arc(Vec3::NEG_Z, dir),
                position: origin,
            }
        };
        let hand_aiming_at = |target: Vec3, primary: bool, grab: bool, stick: Vec2| HandOverlayInput {
            aim_pose: Some(aim_at(target)),
            primary_click: primary,
            primary_trigger: if primary { 1.0 } else { 0.0 },
            grab_held: grab,
            stick,
            ..Default::default()
        };

        // 1. Set Panel A to View Only + Pinned, then move toolbar focus to Panel B.
        mgr.execute_settings_action(SettingsAction::ToggleBlockInput(panel_a), head);
        mgr.execute_settings_action(SettingsAction::TogglePin(panel_a), head);
        assert!(!mgr.panels[0].interactive);

        let t0 = Instant::now();
        mgr.update_interaction(
            t0,
            head,
            [
                HandOverlayInput::default(),
                hand_aiming_at(mgr.panels[1].local_pose.position, false, false, Vec2::ZERO),
            ],
            vec![],
            |_| None,
        );
        assert_eq!(
            mgr.toolbar_pose_for_focused(head, None, None).map(|tb| tb.panel_id),
            Some(panel_b),
            "toolbar should move to Panel B when aiming at Panel B"
        );

        // 2. Aim back at View Only Panel A while overlay is visible:
        //    toolbar returns to Panel A, but clicks & scroll must NOT emit desktop pointer packets.
        let (_, pkts_view_only) = mgr.update_interaction(
            t0 + Duration::from_millis(16),
            head,
            [
                HandOverlayInput::default(),
                hand_aiming_at(
                    mgr.panels[0].local_pose.position,
                    true,
                    false,
                    Vec2::new(0.0, 0.8),
                ),
            ],
            vec![],
            |_| None,
        );
        assert_eq!(
            mgr.toolbar_pose_for_focused(head, None, None).map(|tb| tb.panel_id),
            Some(panel_a),
            "aiming at a View Only panel while overlay is visible must move the toolbar back to it"
        );
        assert!(
            mgr.active_lasers[1].is_none(),
            "View Only panel must not display a laser line"
        );
        assert!(
            !pkts_view_only
                .iter()
                .any(|p| matches!(p, OverlayClientPacket::Pointer(_))),
            "View Only panel must not forward desktop pointer events, got: {pkts_view_only:?}"
        );

        // 3. Clicking View Only Panel A while its settings popover is open dismisses the popover.
        mgr.execute_toolbar_action(ToolbarAction::ToggleSettings(panel_a), head);
        assert_eq!(mgr.settings_panel, Some(panel_a));
        // Release trigger first, then press again.
        mgr.update_interaction(
            t0 + Duration::from_millis(32),
            head,
            [
                HandOverlayInput::default(),
                hand_aiming_at(mgr.panels[0].local_pose.position, false, false, Vec2::ZERO),
            ],
            vec![],
            |_| None,
        );
        mgr.update_interaction(
            t0 + Duration::from_millis(48),
            head,
            [
                HandOverlayInput::default(),
                hand_aiming_at(mgr.panels[0].local_pose.position, true, false, Vec2::ZERO),
            ],
            vec![],
            |_| None,
        );
        assert_eq!(
            mgr.settings_panel, None,
            "clicking a View Only panel should still dismiss open panel popovers"
        );

        // 4. Grabbing a View Only panel while overlay is visible still works when not move-locked.
        mgr.update_interaction(
            t0 + Duration::from_millis(64),
            head,
            [
                HandOverlayInput::default(),
                hand_aiming_at(mgr.panels[0].local_pose.position, false, true, Vec2::ZERO),
            ],
            vec![],
            |_| None,
        );
        assert!(
            matches!(mgr.grab.as_ref().map(|g| g.target), Some(GrabTarget::Panel(id)) if id == panel_a),
            "View Only panel should remain grabbable while overlay is visible"
        );

        // 5. Hide overlay: pinned View Only Panel A must become completely pass-through.
        mgr.toggle_visibility(head);
        assert!(!mgr.is_visible());
        let (_, pkts_hidden) = mgr.update_interaction(
            t0 + Duration::from_millis(80),
            head,
            [
                HandOverlayInput::default(),
                hand_aiming_at(mgr.panels[0].local_pose.position, true, true, Vec2::ZERO),
            ],
            vec![],
            |_| None,
        );
        assert!(mgr.active_lasers[1].is_none());
        assert!(mgr.hovered_panel[1].is_none());
        assert!(mgr.grab.is_none());
        assert!(
            !pkts_hidden
                .iter()
                .any(|p| matches!(p, OverlayClientPacket::Pointer(_)))
        );
    }

    /// In touch mode the trigger is a finger: aiming sends nothing, a resting finger keeps
    /// reporting, both hands touch independently, and every way of ending a press lifts it.
    #[test]
    fn touch_mode_turns_trigger_presses_into_finger_contacts() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.prefs.pointer_smoothing = 0.0;
        mgr.prefs.desktop_input_mode = DesktopInputMode::Touch;
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: CaptureSourceId(0),
                kind: CaptureSourceKind::Monitor,
                title: "Display 1".into(),
                resolution: UVec2::new(1920, 1080),
                is_primary: true,
                scale_state: None,
            }]),
            head,
        );
        mgr.toggle_visibility(head);
        let center = mgr.panels[0].local_pose.position;
        let hand = |x: f32, primary: bool| HandOverlayInput {
            aim_pose: Some(Pose {
                position: head.position,
                orientation: Quat::from_rotation_arc(
                    Vec3::NEG_Z,
                    (center + Vec3::X * x - head.position).normalize(),
                ),
            }),
            primary_click: primary,
            ..Default::default()
        };
        let idle = HandOverlayInput::default();
        let t0 = Instant::now();
        let step = |mgr: &mut OverlayManager, ms: u64, hands: [HandOverlayInput; 2]| {
            let (_, packets) = mgr.update_interaction(
                t0 + Duration::from_millis(ms),
                head,
                hands,
                vec![],
                |_| None,
            );
            packets
                .into_iter()
                .filter_map(|p| match p {
                    OverlayClientPacket::Touch(OverlayTouchEvent::Down { contact, .. }) => {
                        Some(("down", contact))
                    }
                    OverlayClientPacket::Touch(OverlayTouchEvent::Move { contact, .. }) => {
                        Some(("move", contact))
                    }
                    OverlayClientPacket::Touch(OverlayTouchEvent::Up { contact }) => {
                        Some(("up", contact))
                    }
                    OverlayClientPacket::Pointer(e) => panic!("mouse event in touch mode: {e:?}"),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };

        assert!(step(&mut mgr, 0, [idle, hand(0.1, false)]).is_empty(), "aiming only");
        assert_eq!(step(&mut mgr, 10, [idle, hand(0.1, true)]), [("down", 1)]);
        assert!(step(&mut mgr, 20, [idle, hand(0.1, true)]).is_empty());
        assert_eq!(
            step(&mut mgr, 50, [idle, hand(0.1, true)]),
            [("move", 1)],
            "a resting finger is repeated so that Windows recognizes press-and-hold"
        );
        assert_eq!(
            step(&mut mgr, 60, [hand(-0.1, true), hand(0.2, true)]),
            [("down", 0), ("move", 1)]
        );

        // Switching the mode mid-press must not strand the finger or turn it into a mouse drag.
        mgr.prefs.desktop_input_mode = DesktopInputMode::Mouse;
        assert_eq!(
            step(&mut mgr, 70, [hand(-0.2, true), hand(0.2, false)]),
            [("move", 0), ("up", 1)]
        );
        mgr.prefs.desktop_input_mode = DesktopInputMode::Touch;

        assert_eq!(step(&mut mgr, 80, [idle, idle]), [("up", 0)], "tracking lost");

        assert_eq!(step(&mut mgr, 90, [idle, hand(0.1, true)]), [("down", 1)]);
        mgr.toggle_visibility(head);
        assert_eq!(
            step(&mut mgr, 100, [idle, hand(0.1, true)]),
            [("up", 1)],
            "overlay hidden"
        );
    }

    #[test]
    fn bare_hand_clicks_where_it_points_and_grabs_with_the_fist() {
        use crate::hand_gesture::test_hand::*;

        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: CaptureSourceId(0),
                kind: CaptureSourceKind::Monitor,
                title: "Display 1".into(),
                resolution: UVec2::new(1920, 1080),
                is_primary: true,
                scale_state: None,
            }]),
            head,
        );
        mgr.toggle_visibility(head);

        // Put the knuckle on the line from the right shoulder to the panel.
        let shoulder = head.position + Vec3::new(0.17, -0.22, 0.08);
        let center = mgr.panels[0].local_pose.position;
        let knuckle = shoulder + (center - shoulder).normalize() * 0.45;
        let hand = |offset: Vec3, index: Bend, others: Bend, gap: f32| HandOverlayInput {
            bare_hand: Some(skeleton(
                knuckle + offset,
                Quat::IDENTITY,
                index,
                others,
                gap,
            )),
            ..Default::default()
        };
        let mut now = Instant::now();
        let mut step = |mgr: &mut OverlayManager, right: HandOverlayInput| {
            now += Duration::from_millis(14);
            let hands = [HandOverlayInput::default(), right];
            let (_, packets) = mgr.update_interaction(now, head, hands, vec![], |_| None);
            packets
                .into_iter()
                .filter_map(|p| match p {
                    OverlayClientPacket::Pointer(OverlayPointerEvent::Button {
                        uv,
                        pressed,
                        ..
                    }) => Some((pressed, uv)),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let at = Vec3::ZERO;

        // Click: pressed and released at the spot that was aimed at, although the hand drifts 3 mm.
        assert!(step(&mut mgr, hand(at, STRAIGHT, RELAXED, 0.08)).is_empty());
        let aimed = mgr.hovered_panel[1].unwrap().1.uv;
        let drift = Vec3::new(0.002, -0.002, 0.0);
        let mut clicks = step(&mut mgr, hand(at, PINCH, RELAXED, 0.01));
        for _ in 0..10 {
            clicks.extend(step(&mut mgr, hand(drift, PINCH, RELAXED, 0.01)));
        }
        clicks.extend(step(&mut mgr, hand(drift, STRAIGHT, RELAXED, 0.08)));
        assert_eq!(clicks.iter().map(|c| c.0).collect::<Vec<_>>(), [true, false]);
        assert!(clicks.iter().all(|c| c.1.distance(aimed) < 1e-4), "{clicks:?}");

        // Losing the hand during a drag must not leave the mouse button down.
        assert_eq!(step(&mut mgr, hand(at, PINCH, RELAXED, 0.01)).len(), 1);
        let lost = step(&mut mgr, HandOverlayInput::default());
        assert!(matches!(lost[..], [(false, _)]), "{lost:?}");

        // A fist that arrives closed does not take the panel along.
        let beside = Vec3::new(0.6, 0.0, 0.0);
        step(&mut mgr, hand(beside, FIST, FIST, 0.03));
        assert!(mgr.hovered_panel[1].is_none());
        for _ in 0..30 {
            step(&mut mgr, hand(at, FIST, FIST, 0.03));
        }
        assert!(mgr.hovered_panel[1].is_some() && mgr.grab.is_none());

        // Closing it on the panel grabs and moves the panel without clicking.
        step(&mut mgr, hand(at, RELAXED, RELAXED, 0.06));
        assert!(step(&mut mgr, hand(at, FIST, FIST, 0.015)).is_empty());
        assert!(mgr.grab.is_some());
        let before = mgr.panels[0].local_pose.position;
        for _ in 0..60 {
            assert!(step(&mut mgr, hand(Vec3::X * 0.1, FIST, FIST, 0.015)).is_empty());
        }
        assert!(mgr.panels[0].local_pose.position.x > before.x + 0.1);

        // Use while grabbing resizes, like grip + trigger on a controller.
        let width = mgr.panels[0].width_meters;
        step(&mut mgr, hand(Vec3::X * 0.1, PINCH, FIST, 0.01));
        step(&mut mgr, hand(Vec3::new(0.1, 0.0, -0.1), PINCH, FIST, 0.01));
        assert!(mgr.panels[0].width_meters > width + 0.1);

        step(&mut mgr, hand(Vec3::X * 0.1, RELAXED, RELAXED, 0.06));
        assert!(mgr.grab.is_none());
    }

    /// Both lasers on one panel must not fight over its desktop cursor: the hand that reached the
    /// panel first keeps it, and the other hand takes it over only by clicking, with that click
    /// consumed by the handover instead of reaching the desktop.
    #[test]
    fn second_hand_takes_the_panel_cursor_only_by_consuming_its_click() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.prefs.reduced_motion = true;
        mgr.prefs.pointer_smoothing = 0.0;
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: CaptureSourceId(0),
                kind: CaptureSourceKind::Monitor,
                title: "Display 1".into(),
                resolution: UVec2::new(1920, 1080),
                is_primary: true,
                scale_state: None,
            }]),
            head,
        );
        mgr.toggle_visibility(head);
        assert_eq!(mgr.panels.len(), 1);
        let panel_id = mgr.panels[0].id;
        let panel_pose = mgr.panels[0].local_pose;
        let panel_size = panel_size_meters(mgr.panels[0].width_meters, UVec2::new(1920, 1080));
        let world_at = |uv: Vec2| {
            panel_pose.position
                + panel_pose.orientation
                    * Vec3::new(
                        (uv.x - 0.5) * panel_size.x,
                        (0.5 - uv.y) * panel_size.y,
                        0.0,
                    )
        };
        let left_origin = Vec3::new(-0.20, 1.5, -0.2);
        let right_origin = Vec3::new(0.20, 1.5, -0.2);
        let aim = |origin: Vec3, uv: Vec2| {
            let dir = (world_at(uv) - origin).normalize();
            Pose {
                position: origin,
                orientation: Quat::from_rotation_arc(Vec3::NEG_Z, dir),
            }
        };
        let hand = |origin: Vec3, uv: Vec2, primary: bool| HandOverlayInput {
            aim_pose: Some(aim(origin, uv)),
            primary_click: primary,
            primary_trigger: if primary { 1.0 } else { 0.0 },
            ..Default::default()
        };
        let away = HandOverlayInput {
            aim_pose: Some(Pose {
                position: left_origin,
                orientation: Quat::from_rotation_y(std::f32::consts::PI),
            }),
            ..Default::default()
        };

        let moves = |events: &[OverlayPointerEvent]| {
            events
                .iter()
                .filter_map(|e| match e {
                    OverlayPointerEvent::Move { uv, .. } => Some(*uv),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        let buttons = |events: &[OverlayPointerEvent], pressed: bool| {
            events
                .iter()
                .filter(|e| match e {
                    OverlayPointerEvent::Button { pressed: p, .. } => *p == pressed,
                    _ => false,
                })
                .count()
        };
        let assert_uv = |got: Vec2, want: Vec2| {
            assert!(
                (got.x - want.x).abs() < 0.02 && (got.y - want.y).abs() < 0.02,
                "cursor at {got:?}, expected {want:?}"
            );
        };

        let t0 = Instant::now();
        let step = |mgr: &mut OverlayManager, n: u64, hands: [HandOverlayInput; 2]| {
            let (_, packets) = mgr.update_interaction(
                t0 + Duration::from_millis(16 * n),
                head,
                hands,
                vec![],
                |_| None,
            );
            packets
                .into_iter()
                .filter_map(|p| match p {
                    OverlayClientPacket::Pointer(event) => Some(event),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };

        let l1 = Vec2::new(0.30, 0.50);
        let l2 = Vec2::new(0.35, 0.50);
        let l3 = Vec2::new(0.40, 0.50);
        let l4 = Vec2::new(0.45, 0.50);
        let l5 = Vec2::new(0.50, 0.50);
        let r1 = Vec2::new(0.70, 0.50);
        let r2 = Vec2::new(0.72, 0.50);
        let r3 = Vec2::new(0.75, 0.50);
        let r4 = Vec2::new(0.78, 0.50);

        // 1. The left laser reaches the panel first and drives the cursor.
        let events = step(
            &mut mgr,
            1,
            [hand(left_origin, l1, false), HandOverlayInput::default()],
        );
        assert_eq!(moves(&events).len(), 1);
        assert_uv(moves(&events)[0], l1);

        // 2. The right laser joins the same panel; pointing must not steal the cursor.
        let events = step(
            &mut mgr,
            2,
            [hand(left_origin, l1, false), hand(right_origin, r1, false)],
        );
        assert!(
            events.is_empty(),
            "the second laser entering must not move the cursor: {events:?}"
        );

        // 3. The first hand keeps following while the second hand's aim is ignored.
        let events = step(
            &mut mgr,
            3,
            [hand(left_origin, l2, false), hand(right_origin, r1, false)],
        );
        assert_eq!(moves(&events).len(), 1);
        assert_uv(moves(&events)[0], l2);

        // 4. Clicking with the second hand hands the cursor over and is consumed.
        let events = step(
            &mut mgr,
            4,
            [hand(left_origin, l2, false), hand(right_origin, r2, true)],
        );
        assert!(
            events.is_empty(),
            "the handover click must not reach the desktop: {events:?}"
        );
        assert_eq!(mgr.panel_cursor_owner.get(&panel_id), Some(&1));

        // 5. From now on the cursor follows the second hand, even while the first hand moves.
        let events = step(
            &mut mgr,
            5,
            [hand(left_origin, l3, false), hand(right_origin, r2, true)],
        );
        assert_eq!(moves(&events).len(), 1);
        assert_uv(moves(&events)[0], r2);

        // 6. The consumed press also releases without a desktop click.
        let events = step(
            &mut mgr,
            6,
            [hand(left_origin, l3, false), hand(right_origin, r2, false)],
        );
        assert!(
            events.is_empty(),
            "the consumed press must not release a desktop button: {events:?}"
        );

        // 7. The first hand takes the cursor back the same way.
        let events = step(
            &mut mgr,
            7,
            [hand(left_origin, l3, true), hand(right_origin, r2, false)],
        );
        assert!(
            events.is_empty(),
            "the handover click must not reach the desktop: {events:?}"
        );
        let events = step(
            &mut mgr,
            8,
            [hand(left_origin, l4, true), hand(right_origin, r3, false)],
        );
        assert_eq!(moves(&events).len(), 1);
        assert_uv(moves(&events)[0], l4);
        let events = step(
            &mut mgr,
            9,
            [hand(left_origin, l4, false), hand(right_origin, r3, false)],
        );
        assert!(events.is_empty(), "{events:?}");

        // 8. While the owning hand holds a button (dragging), the other hand cannot steal it.
        let events = step(
            &mut mgr,
            10,
            [hand(left_origin, l4, true), hand(right_origin, r3, false)],
        );
        assert_eq!(buttons(&events, true), 1, "owning hand must click: {events:?}");
        let events = step(
            &mut mgr,
            11,
            [hand(left_origin, l4, true), hand(right_origin, r3, true)],
        );
        assert!(
            events.is_empty(),
            "the other hand must neither click nor steal mid-drag: {events:?}"
        );
        assert_eq!(mgr.panel_cursor_owner.get(&panel_id), Some(&0));
        let events = step(
            &mut mgr,
            12,
            [hand(left_origin, l5, true), hand(right_origin, r4, true)],
        );
        assert_eq!(moves(&events).len(), 1);
        assert_uv(moves(&events)[0], l5);
        let events = step(
            &mut mgr,
            13,
            [hand(left_origin, l5, false), hand(right_origin, r4, false)],
        );
        assert_eq!(
            buttons(&events, false),
            1,
            "the owning hand's release must reach the desktop: {events:?}"
        );

        // 9. When the owning hand leaves the panel, the hand still pointing at it takes over.
        let events = step(&mut mgr, 14, [away, hand(right_origin, r4, false)]);
        let events2 = step(
            &mut mgr,
            15,
            [HandOverlayInput::default(), hand(right_origin, r4, false)],
        );
        let takeover_moves = moves(&events)
            .into_iter()
            .chain(moves(&events2))
            .collect::<Vec<_>>();
        assert_eq!(takeover_moves.len(), 1);
        assert_uv(takeover_moves[0], r4);
    }

    #[test]
    fn closing_one_key_surface_releases_only_its_keys_until_the_last_surface_closes() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.toggle_keyboard(head);
        mgr.toggle_numpad(head);
        assert!(mgr.key_surface(KeySurface::Keyboard).open);
        assert!(mgr.key_surface(KeySurface::Numpad).open);

        let t0 = Instant::now();
        mgr.pending_packets.clear();
        mgr.vkeys
            .press_modifier(&mut mgr.pending_packets, t0, 0, Modifier::Alt);
        mgr.vkeys.press_key(
            &mut mgr.pending_packets,
            t0,
            0,
            KeySlot {
                surface: KeySurface::Keyboard,
                button: 1,
            },
            0x41,
        );
        mgr.vkeys.press_key(
            &mut mgr.pending_packets,
            t0,
            1,
            KeySlot {
                surface: KeySurface::Numpad,
                button: 1,
            },
            0x60,
        );
        mgr.pending_packets.clear();

        // Closing the numpad releases only the numpad key; the keyboard key and held modifier stay.
        mgr.close_key_surface(KeySurface::Numpad);
        assert!(!mgr.key_surface(KeySurface::Numpad).open);
        assert!(mgr.key_surface(KeySurface::Keyboard).open);
        assert_eq!(key_events(&mgr), vec![(0x60, false)]);
        assert!(mgr.vkeys.is_down(Modifier::Alt));

        // Closing the last key surface releases its key and then the remaining modifier.
        mgr.pending_packets.clear();
        mgr.close_key_surface(KeySurface::Keyboard);
        assert_eq!(key_events(&mgr), vec![(0x41, false), (0x12, false)]);
        assert!(!mgr.vkeys.is_down(Modifier::Alt));
    }

    #[test]
    fn explicit_layer_sort_key_preserves_panel_before_ui_and_popover_above_owner() {
        use std::cmp::Ordering;

        let far_panel = LayerSortKey::panel(2.0, 5);
        let near_panel = LayerSortKey::panel(1.0, 0);
        let same_depth_ui = LayerSortKey::ui(2.0, 0);
        assert_eq!(
            far_panel.cmp_back_to_front(&same_depth_ui),
            Ordering::Less,
            "farther layers sort first and panels sort before UI at equal depth"
        );
        assert_eq!(
            near_panel.cmp_back_to_front(&far_panel),
            Ordering::Greater,
            "nearer layers sort last (drawn in front)"
        );

        // An attached popover's explicit sort anchor keeps it just in front of its owning panel.
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let popover = SurfacePlacement {
            kind: UiSurfaceKind::PanelSettings,
            pose: None,
            size_meters: Vec2::new(1.0, 1.0),
            owner: Some(OverlayId(1)),
            want_open: true,
            hit_test: true,
            live_pose: true,
            live_size: true,
            sort_anchor: SurfaceSortAnchor::Panel {
                id: OverlayId(1),
                bias: 0.02,
            },
        };
        let animated_pose = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, -1.0),
        };
        let depth = popover.sort_depth(
            head,
            animated_pose,
            |id| (id == OverlayId(1)).then_some(2.0),
            |_| None,
        );
        assert!((depth - 1.98).abs() < 1e-6, "got {depth}");
    }

    #[test]
    fn device_caps_are_hard_upper_bounds_for_shared_host_config() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(1920, 1080), 30, None);
        assert_eq!(mgr.max_atlas_resolution, UVec2::new(1920, 1080));
        assert_eq!(mgr.effective_max_fps(), 30);

        mgr.handle_server_packet(
            OverlayServerPacket::HostConfig(SharedHostConfig {
                max_fps: 60,
                max_atlas_resolution: UVec2::new(2560, 1440),
                notifications_enabled: true,
            }),
            head,
        );
        // The headset pref mirrors the shared host value, but the wire request is capped.
        assert_eq!(mgr.prefs.max_fps, 60);
        assert_eq!(mgr.effective_max_fps(), 30);
        assert_eq!(mgr.max_atlas_resolution, UVec2::new(1920, 1080));

        mgr.pending_packets.clear();
        mgr.sync_active_tiles();
        assert!(mgr.pending_packets.iter().any(|packet| matches!(
            packet,
            OverlayClientPacket::SetActiveTiles {
                max_atlas_resolution,
                max_fps: 30,
                ..
            } if *max_atlas_resolution == UVec2::new(1920, 1080)
        )));
    }

    #[test]
    fn panel_keeps_cached_title_when_its_source_is_unavailable() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        let source = CaptureSourceInfo {
            id: CaptureSourceId(7),
            kind: CaptureSourceKind::Monitor,
            title: "Display 1".into(),
            resolution: UVec2::new(1920, 1080),
            is_primary: true,
            scale_state: None,
        };
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![source]),
            head,
        );
        assert!(mgr.add_primary_panel(head));
        assert_eq!(
            mgr.source_labels_for(&mgr.panels[0]),
            ("Display 1".into(), "Primary".into())
        );

        mgr.handle_server_packet(OverlayServerPacket::AvailableSources(vec![]), head);
        assert_eq!(mgr.panels.len(), 1, "the panel must remain after source loss");
        assert_eq!(
            mgr.source_labels_for(&mgr.panels[0]),
            ("Display 1".into(), "Unavailable".into())
        );
    }
}
