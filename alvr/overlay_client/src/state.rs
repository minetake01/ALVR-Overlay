use crate::{
    feedback::{UiFeedbackCue, UiFeedbackEvent},
    geometry::{
        CYLINDER_DEFAULT_ANGLE_RAD, CYLINDER_MAX_ANGLE_RAD, CYLINDER_MIN_ANGLE_RAD, HitResult, Ray,
        cylinder_sagitta, face_viewer, intersect_ray_panel, intersect_ray_quad,
        intersect_ray_quad_plane, panel_size_meters, resolve_panel_world_pose,
        spawn_pose_in_front_of_head,
    },
    input_mask::{HandSide, InputMaskState},
    motion::{MotionChannel, MotionSpec, OneEuroRayFilter, TactilePress, apply_origin_motion},
    storage::{self, LayoutStore},
    ui_canvas::UiCanvas,
    ui_widgets::{
        DEFAULT_PANEL_MAX_WIDTH_M, DEFAULT_PANEL_MIN_WIDTH_M, DominantHand, GLOBAL_SETTINGS_TEX_H,
        GLOBAL_SETTINGS_TEX_W, GlobalOverlayPrefs, GlobalSettingsAction, GlobalSliderKind,
        KeyboardAction, KeyboardMode, LayoutSlotFeedback, METRICS_TEX_H, METRICS_TEX_W,
        MetricsAction, NOTIF_TEX_H, NOTIF_TEX_W, NUMPAD_TEX_H, NUMPAD_TEX_W, NotifPosition,
        NumpadAction, OverlayHostConfig, PANEL_MAX_WIDTH_M, PANEL_MIN_WIDTH_M, PICKER_TEX_H,
        PICKER_TEX_W, PanelSliderKind, PanelUiExtras, PickerAction, RightClickMode, SETTINGS_TEX_H,
        SETTINGS_TEX_W, SettingsAction, SettingsTab, TOOLBAR_TEX_H, TOOLBAR_TEX_W, ToolbarAction,
        UiButton, VoiceStatus, WRIST_MENU_TEX_H, WRIST_MENU_TEX_W, WRIST_TEX_H, WRIST_TEX_W,
        WristMenuAction, WristWatchAction, build_global_settings_buttons, build_keyboard_buttons,
        build_metrics_buttons, build_numpad_buttons, build_picker_buttons, build_settings_buttons,
        build_toolbar_buttons, build_wrist_menu_buttons, build_wrist_watch_buttons,
        button_pixel_bbox, draw_keyboard_button, draw_numpad_button, hit_test_buttons,
        keyboard_tex_size, render_global_settings, render_keyboard, render_metrics_panel,
        render_notification, render_numpad, render_panel_settings, render_source_picker,
        render_toolbar, render_wrist_menu, render_wrist_watch, slider_fraction_from_rect,
    },
};
use serde::Serialize;
use alvr_common::{
    Pose,
    glam::{Quat, UVec2, Vec2, Vec3},
};
use alvr_overlay_protocol::{
    AtlasLayout, AtlasRect, CaptureSourceId, CaptureSourceInfo, DEFAULT_WRIST_OFFSET,
    HostNotification, HostSystemStatus, MouseButton, OverlayAnchor, OverlayClientPacket, OverlayId,
    OverlayKeyEvent, OverlayPanelConfig, OverlayPointerEvent, OverlayServerPacket, OverlayShape,
    ScaleStepDirection, SourceScaleState, StreamMetricsSnapshot,
};
use alvr_packets::ButtonEntry;
use std::{
    collections::{HashMap, VecDeque},
    path::PathBuf,
    time::{Duration, Instant},
};

const MAX_PANELS: usize = 4;
const MAX_NOTIFICATIONS: usize = 4;
const METRICS_HISTORY_LEN: usize = 40;
const NOTIFICATION_LIFETIME: Duration = Duration::from_secs(6);
const SAVE_FEEDBACK_DURATION: Duration = Duration::from_secs(2);
const WRIST_GAZE_DWELL: Duration = Duration::from_millis(90);
const WRIST_GAZE_EXIT_GRACE: Duration = Duration::from_millis(180);
const WRIST_INTERACT_GRACE: Duration = Duration::from_millis(320);
const WRIST_GAZE_MIN_DIST_M: f32 = 0.14;
const WRIST_GAZE_MAX_DIST_M: f32 = 0.68;
const DOUBLE_TAP_WINDOW: Duration = Duration::from_millis(360);
const PINCH_PRESS_THRESHOLD_M: f32 = 0.022;
const PINCH_RELEASE_THRESHOLD_M: f32 = 0.032;
const HOVER_FEEDBACK_COOLDOWN: Duration = Duration::from_millis(30);
const SLIDER_DETENT_STEPS: f32 = 20.0;
/// Press-and-hold on a virtual key: delay before auto-repeat starts, then repeat interval.
const KEY_REPEAT_DELAY: Duration = Duration::from_millis(450);
const KEY_REPEAT_INTERVAL: Duration = Duration::from_millis(40);
/// Holding the Win key this long sends a real held-down VK_LWIN until the pointer is released.
const WIN_HOLD_THRESHOLD: Duration = Duration::from_millis(450);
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
    pub hand_pinch_distance_m: Option<f32>,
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
    let mut items: Vec<(f32, u8, usize, OrderedOverlayLayer)> =
        Vec::with_capacity(panels.len() + ui_surfaces.len());
    for (i, p) in panels.iter().enumerate() {
        items.push((p.sort_depth, 0, i, OrderedOverlayLayer::Panel(i)));
    }
    for (i, s) in ui_surfaces.iter().enumerate() {
        items.push((s.sort_depth, 1, i, OrderedOverlayLayer::Ui(i)));
    }
    items.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    items.into_iter().map(|(_, _, _, layer)| layer).collect()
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

/// Auto-repeat state for a virtual key button that is being held down by a pointer.
#[derive(Clone, Copy, Debug)]
struct KeyRepeatState {
    surface: UiSurfaceKind,
    button_idx: usize,
    vk: u16,
    next_at: Instant,
}

/// Press-and-hold tracking for the Win key button.
#[derive(Clone, Copy, Debug)]
struct WinHoldState {
    hand_idx: usize,
    pressed_at: Instant,
    /// `true` once VK_LWIN key-down has been sent to the host (hold threshold reached).
    down_sent: bool,
}

#[derive(Clone, Copy, Debug)]
struct ToolbarPlacement {
    panel_id: OverlayId,
    pose: Pose,
    size: Vec2,
    scale: f32,
    sagitta: f32,
}

/// Client-side overlay manager implementing the "Optical Slate" design system and interruptible
/// `< 220 ms` ease-out spatial animations.
pub struct OverlayManager {
    session_start: Instant,
    visible: bool,
    streaming_active: bool,
    supports_cylinder: bool,
    max_atlas_resolution: UVec2,
    prefs: GlobalOverlayPrefs,
    host_config: OverlayHostConfig,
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
    keyboard_open: bool,
    keyboard_hidden_by_toggle: bool,
    keyboard_pose: Pose,
    keyboard_move_locked: bool,
    keyboard_tilt_rad: f32,
    numpad_open: bool,
    numpad_hidden_by_toggle: bool,
    numpad_pose: Pose,
    numpad_move_locked: bool,
    kb_shift: bool,
    /// Shift stays held across key presses (engaged by double-tapping Shift).
    kb_shift_locked: bool,
    last_shift_tap_time: Option<Instant>,
    kb_ctrl: bool,
    kb_alt: bool,
    /// One-shot Windows modifier armed by tapping the Win key.
    kb_win: bool,
    last_win_tap_time: Option<Instant>,
    /// Hand currently holding the Win key down (press-and-hold sends a real held VK_LWIN).
    win_hold: Option<WinHoldState>,
    last_sent_volume: f32,

    // Cached button layouts + O(1) incremental hover pixel caches (zero alloc on 216Hz raycast)
    cached_kb_sig: u64,
    cached_kb_buttons: Vec<UiButton<KeyboardAction>>,
    kb_pixel_cache: SurfacePixelCache,
    cached_np_sig: u64,
    cached_np_buttons: Vec<UiButton<NumpadAction>>,
    np_pixel_cache: SurfacePixelCache,

    // Interruptible GPU-composited motion channels & cached exit poses/sizes
    ui_motion: HashMap<UiSurfaceKind, MotionChannel>,
    last_ui_poses: HashMap<UiSurfaceKind, Pose>,
    last_ui_sizes: HashMap<UiSurfaceKind, Vec2>,
    reticle_press: [TactilePress; 2],

    // Dirty tracking for zero-cost idle UI Quad textures
    hovered_ui: [Option<(UiSurfaceKind, Option<usize>)>; 2],
    last_toolbar_sig: u64,
    last_settings_sig: u64,
    last_wrist_sig: u64,
    last_wrist_menu_sig: u64,
    last_picker_sig: u64,
    last_metrics_sig: u64,
    last_global_settings_sig: u64,
    last_notif_id: Option<u64>,

    // Interaction state
    input_mask: InputMaskState,
    prev_primary: [bool; 2],
    prev_secondary: [bool; 2],
    active_mouse_btn: [Option<MouseButton>; 2],
    prev_toggle_btn: bool,
    prev_quick_tap: bool,
    last_quick_tap_time: Option<Instant>,
    hand_pinching: [bool; 2],
    grab: Option<GrabState>,
    active_ui_slider: [Option<ActiveUiSlider>; 2],
    /// Key currently held per hand (auto-repeat); re-armed every frame while still hovered+held.
    key_repeat: [Option<KeyRepeatState>; 2],
    /// `key_repeat` carried over from the previous frame, consumed by `handle_ui_interaction`.
    key_repeat_carry: [Option<KeyRepeatState>; 2],
    active_lasers: [Option<LaserVisual>; 2],
    hovered_panel: [Option<(OverlayId, HitResult)>; 2],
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
    pub fn new(
        supports_cylinder: bool,
        max_atlas_resolution: UVec2,
        max_fps: u32,
        storage_dir: Option<PathBuf>,
    ) -> Self {
        let layout_store = storage_dir
            .as_deref()
            .map(storage::load_layout_store)
            .unwrap_or_default();
        let (saved_panels, saved_extras) = layout_store
            .get_slot(layout_store.active_slot)
            .unwrap_or_default();
        let saved_prefs = storage_dir
            .as_deref()
            .and_then(storage::load_prefs)
            .unwrap_or_else(|| GlobalOverlayPrefs::new(max_fps, supports_cylinder));
        let host_config = OverlayHostConfig::new(saved_prefs.max_fps);
        let next_overlay_id = saved_panels
            .iter()
            .map(|p| p.id.0)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let focused_panel = saved_panels.first().map(|p| p.id);

        let mut ui_motion = HashMap::new();
        ui_motion.insert(UiSurfaceKind::Toolbar, MotionChannel::new(MotionSpec::CONTROL_RAIL));
        ui_motion.insert(UiSurfaceKind::PanelSettings, MotionChannel::new(MotionSpec::POPOVER));
        ui_motion.insert(UiSurfaceKind::WristWatch, MotionChannel::new(MotionSpec::WRIST_WATCH));
        ui_motion.insert(UiSurfaceKind::WristMenu, MotionChannel::new(MotionSpec::POPOVER));
        ui_motion.insert(UiSurfaceKind::SourcePicker, MotionChannel::new(MotionSpec::POPOVER));
        ui_motion.insert(UiSurfaceKind::Keyboard, MotionChannel::new(MotionSpec::KEYBOARD));
        ui_motion.insert(UiSurfaceKind::Numpad, MotionChannel::new(MotionSpec::KEYBOARD));
        ui_motion.insert(UiSurfaceKind::Metrics, MotionChannel::new(MotionSpec::POPOVER));
        ui_motion.insert(UiSurfaceKind::GlobalSettings, MotionChannel::new(MotionSpec::POPOVER));
        ui_motion.insert(UiSurfaceKind::Notification, MotionChannel::new(MotionSpec::TOAST));

        let initial_metrics_ms = saved_prefs.telemetry_refresh_rate.interval_ms();
        Self {
            session_start: Instant::now(),
            visible: false,
            streaming_active: false,
            supports_cylinder,
            max_atlas_resolution,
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
            keyboard_open: false,
            keyboard_hidden_by_toggle: false,
            keyboard_pose: Pose::IDENTITY,
            keyboard_move_locked: false,
            keyboard_tilt_rad: 0.0,
            numpad_open: false,
            numpad_hidden_by_toggle: false,
            numpad_pose: Pose::IDENTITY,
            numpad_move_locked: false,
            kb_shift: false,
            kb_shift_locked: false,
            last_shift_tap_time: None,
            kb_ctrl: false,
            kb_alt: false,
            kb_win: false,
            last_win_tap_time: None,
            win_hold: None,
            last_sent_volume: -1.0,
            cached_kb_sig: 0,
            cached_kb_buttons: Vec::new(),
            kb_pixel_cache: SurfacePixelCache::default(),
            cached_np_sig: 0,
            cached_np_buttons: Vec::new(),
            np_pixel_cache: SurfacePixelCache::default(),
            ui_motion,
            last_ui_poses: HashMap::new(),
            last_ui_sizes: HashMap::new(),
            reticle_press: [TactilePress::new(); 2],
            hovered_ui: [None; 2],
            last_toolbar_sig: 0,
            last_settings_sig: 0,
            last_wrist_sig: 0,
            last_wrist_menu_sig: 0,
            last_picker_sig: 0,
            last_metrics_sig: 0,
            last_global_settings_sig: 0,
            last_notif_id: None,
            input_mask: InputMaskState::new(),
            prev_primary: [false; 2],
            prev_secondary: [false; 2],
            active_mouse_btn: [None; 2],
            prev_toggle_btn: false,
            prev_quick_tap: false,
            last_quick_tap_time: None,
            hand_pinching: [false; 2],
            grab: None,
            active_ui_slider: [None; 2],
            key_repeat: [None; 2],
            key_repeat_carry: [None; 2],
            active_lasers: [None; 2],
            hovered_panel: [None; 2],
            pending_packets: vec![
                OverlayClientPacket::RequestSources,
                OverlayClientPacket::SetMetricsIntervalMs(initial_metrics_ms),
            ],
            pending_feedback: Vec::new(),
            last_hover_feedback: [None; 2],
            last_slider_detent: [None; 2],
            last_error: None,
            layout_feedback: None,
            global_slider_dirty: false,
            scale_request_pending: false,
        }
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
        while self.notifications.len() > MAX_NOTIFICATIONS {
            self.notifications.pop_front();
        }
    }

    fn watch_size_m(&self) -> Vec2 {
        WRIST_SIZE_M * self.prefs.wrist_scale.clamp(0.8, 1.3)
    }

    fn wrist_menu_size_m(&self) -> Vec2 {
        WRIST_MENU_SIZE_M * self.prefs.wrist_scale.clamp(0.8, 1.3)
    }

    fn keyboard_size_m(&self) -> Vec2 {
        let base = match self.prefs.keyboard_mode {
            KeyboardMode::Compact => KEYBOARD_COMPACT_SIZE_M,
            KeyboardMode::FullSize => KEYBOARD_FULL_SIZE_M,
        };
        base * self.prefs.keyboard_scale.clamp(0.75, 1.3)
    }

    fn numpad_size_m(&self) -> Vec2 {
        NUMPAD_SIZE_M * self.prefs.keyboard_scale.clamp(0.75, 1.3)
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

    fn keyboard_base_sig(&self) -> u64 {
        hash_values(&[
            self.prefs.keyboard_mode as u64,
            self.prefs.keyboard_layout as u64,
            self.kb_shift as u64,
            self.kb_shift_locked as u64,
            self.kb_ctrl as u64,
            self.kb_alt as u64,
            self.win_indicator() as u64,
            self.keyboard_move_locked as u64,
            self.numpad_open as u64,
            self.voice_status_hash(),
        ])
    }

    fn ensure_keyboard_buttons(&mut self) -> u64 {
        let sig = self.keyboard_base_sig();
        if sig != self.cached_kb_sig || self.cached_kb_buttons.is_empty() {
            self.cached_kb_sig = sig;
            self.cached_kb_buttons = build_keyboard_buttons(
                self.prefs.keyboard_mode,
                self.prefs.keyboard_layout,
                self.kb_shift,
                self.kb_shift_locked,
                self.kb_ctrl,
                self.kb_alt,
                self.win_indicator(),
                self.keyboard_move_locked,
                self.numpad_open,
                &self.voice_status,
            );
        }
        sig
    }

    fn numpad_base_sig(&self) -> u64 {
        hash_values(&[0x4E50, self.numpad_move_locked as u64])
    }

    fn ensure_numpad_buttons(&mut self) -> u64 {
        let sig = self.numpad_base_sig();
        if sig != self.cached_np_sig || self.cached_np_buttons.is_empty() {
            self.cached_np_sig = sig;
            self.cached_np_buttons = build_numpad_buttons(self.numpad_move_locked);
        }
        sig
    }

    fn persist_prefs(&self) {
        if let Some(dir) = &self.storage_dir {
            let _ = storage::save_prefs(dir, &self.prefs);
        }
    }

    fn sync_shared_host_config(&mut self) {
        self.host_config.max_fps = self.prefs.max_fps;
        self.host_config.notifications_enabled = self.prefs.notifications_enabled;
        self.pending_packets
            .push(OverlayClientPacket::UpdateHostConfig(
                self.host_config.clone(),
            ));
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
            .or_insert_with(|| MotionChannel::new(MotionSpec::POPOVER));
        if reduced {
            ch.snap(want_open, now);
            (ch.eased(), want_open, ch.spec())
        } else {
            let p = ch.update(now, want_open);
            (p, ch.is_visible(), ch.spec())
        }
    }

    fn source_labels_for(&self, source_id: &CaptureSourceId) -> (String, String) {
        if let Some(info) = self.available_sources.iter().find(|s| &s.id == source_id) {
            let tag = match info.id {
                CaptureSourceId::Window { .. } => "Window".into(),
                CaptureSourceId::Monitor { .. } if info.is_primary => "Primary".into(),
                CaptureSourceId::Monitor { .. } => format!("{}p", info.resolution.y),
            };
            return (info.title.clone(), tag);
        }
        match source_id {
            CaptureSourceId::Monitor { index, .. } => (format!("Display {}", index + 1), "Monitor".into()),
            CaptureSourceId::Window { hwnd } => (format!("Window 0x{hwnd:X}"), "Window".into()),
        }
    }

    pub fn handle_server_packet(&mut self, packet: OverlayServerPacket, head_pose: Pose) {
        match packet {
            OverlayServerPacket::AvailableSources(sources) => {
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
                let fps_changed = self.prefs.max_fps != cfg.max_fps;
                let res_changed = cfg.max_atlas_resolution.x >= 160
                    && cfg.max_atlas_resolution.y >= 160
                    && self.max_atlas_resolution != cfg.max_atlas_resolution;
                if res_changed {
                    self.max_atlas_resolution = cfg.max_atlas_resolution;
                }
                self.host_config = cfg.clone();
                self.prefs.max_fps = cfg.max_fps;
                self.prefs.notifications_enabled = cfg.notifications_enabled;
                self.persist_prefs();
                if (fps_changed || res_changed) && self.streaming_active {
                    self.sync_active_tiles();
                }
            }
            OverlayServerPacket::VoiceStatus(status) => {
                self.voice_status = status;
            }
            OverlayServerPacket::StreamMetrics(snap) => {
                self.latest_metrics = snap;
                self.latency_history.push_back(snap.total_latency_ms);
                while self.latency_history.len() > METRICS_HISTORY_LEN {
                    self.latency_history.pop_front();
                }
                self.fps_history.push_back(snap.client_fps);
                while self.fps_history.len() > METRICS_HISTORY_LEN {
                    self.fps_history.pop_front();
                }
            }
            OverlayServerPacket::Notification(notif) => {
                if self.prefs.notifications_enabled {
                    self.notifications.push_back((notif, Instant::now()));
                    while self.notifications.len() > MAX_NOTIFICATIONS {
                        self.notifications.pop_front();
                    }
                    self.emit_feedback(UiFeedbackCue::Notification, None);
                }
            }
            OverlayServerPacket::Error(msg) => {
                self.scale_request_pending = false;
                self.last_error = Some(msg);
            }
            OverlayServerPacket::DecoderConfig(_) => {}
        }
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
            if std::mem::take(&mut self.keyboard_hidden_by_toggle) {
                self.keyboard_open = true;
            }
            if std::mem::take(&mut self.numpad_hidden_by_toggle) {
                self.numpad_open = true;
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
                if self.keyboard_open {
                    self.keyboard_open = false;
                    self.keyboard_hidden_by_toggle = true;
                }
                if self.numpad_open {
                    self.numpad_open = false;
                    self.numpad_hidden_by_toggle = true;
                }
            }
            if self.global_settings_open {
                self.global_settings_open = false;
                self.global_settings_hidden_by_toggle = true;
            }
            self.hovered_panel = [None; 2];
            self.active_lasers = [None; 2];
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
                max_fps: self.prefs.max_fps,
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

    /// Updates interaction state at `stream_input_loop` cadence and returns:
    /// `(filtered_buttons_for_steamvr, outgoing_overlay_packets)`.
    pub fn update_interaction(
        &mut self,
        now: Instant,
        head_pose: Pose,
        hands: [HandOverlayInput; 2],
        raw_buttons: Vec<ButtonEntry>,
        classify_hand: impl Fn(u64) -> Option<HandSide>,
    ) -> (Vec<ButtonEntry>, Vec<OverlayClientPacket>) {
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
            {
                let ray = Ray::from_openxr_pose(aim_pose);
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
                        let target_pose = if matches!(grab.target, GrabTarget::Keyboard) {
                            &mut self.keyboard_pose
                        } else {
                            &mut self.numpad_pose
                        };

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
        let watch_size = self.watch_size_m();
        let wmenu_size = self.wrist_menu_size_m();
        let kb_size = self.keyboard_size_m()
            * ui_distance_scale(self.keyboard_pose.position, head_pose.position);
        let np_size = self.numpad_size_m()
            * ui_distance_scale(self.numpad_pose.position, head_pose.position);
        let metrics_size = METRICS_SIZE_M
            * ui_distance_scale(self.metrics_pose.position, head_pose.position);
        let gs_size = GLOBAL_SETTINGS_SIZE_M
            * ui_distance_scale(self.global_settings_pose.position, head_pose.position);
        let wrist_pose = self
            .wrist_watch_wanted(now)
            .then(|| self.wrist_watch_pose(head_pose, left_wrist, right_wrist))
            .flatten();
        let wrist_menu_pose = wrist_pose
            .filter(|_| self.wrist_menu_open)
            .map(|wp| self.wrist_menu_pose(wp));
        let toolbar_info = self.toolbar_pose_for_focused(head_pose, left_wrist, right_wrist);
        let settings_info = self.settings_popover_pose(head_pose, left_wrist, right_wrist);
        let picker_info = self.picker_popover_pose(head_pose, left_wrist, right_wrist);
        let metrics_shown = self.metrics_open && (self.visible || self.metrics_pinned);

        for (hand_idx, hand) in hands.iter().enumerate() {
            let side = if hand_idx == 0 {
                HandSide::Left
            } else {
                HandSide::Right
            };

            // Hand-tracking pinch hysteresis
            if let Some(pinch_d) = hand.hand_pinch_distance_m {
                if !self.hand_pinching[hand_idx] && pinch_d <= PINCH_PRESS_THRESHOLD_M {
                    self.hand_pinching[hand_idx] = true;
                } else if self.hand_pinching[hand_idx] && pinch_d >= PINCH_RELEASE_THRESHOLD_M {
                    self.hand_pinching[hand_idx] = false;
                }
            } else {
                self.hand_pinching[hand_idx] = false;
            }

            let primary_now = hand.primary_click || self.hand_pinching[hand_idx];
            // Key auto-repeat only survives while the pointer stays held; the UI handler re-arms
            // it each frame as long as the same key button is still under the ray.
            self.key_repeat_carry[hand_idx] = self.key_repeat[hand_idx].take().filter(|_| primary_now);
            // Win key press-and-hold runs independently of hover so a held Win is always released.
            self.update_win_hold(now, hand_idx, primary_now);
            let primary_just_pressed = primary_now && !self.prev_primary[hand_idx];
            let secondary_now = hand.secondary_click;
            let press_t = if self.prefs.reduced_motion {
                if primary_now { 1.0 } else { 0.0 }
            } else {
                self.reticle_press[hand_idx].update(now, primary_now)
            };

            let Some(aim_pose) = hand.aim_pose else {
                self.ray_filters[hand_idx].reset();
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
            let raw_ray = Ray::from_openxr_pose(aim_pose);
            let smooth_strength = (self.prefs.pointer_smoothing / 0.80).clamp(0.0, 1.0);
            let ray = self.ray_filters[hand_idx].update(
                now,
                raw_ray,
                smooth_strength,
                hand.primary_trigger,
            );

            // Continue dragging a captured UI slider along its surface plane even if the ray drifts
            // vertically off the track or slightly past the left/right edges.
            if !primary_now || self.grab.as_ref().is_some_and(|g| g.hand == side) {
                self.active_ui_slider[hand_idx] = None;
                self.last_slider_detent[hand_idx] = None;
            }
            if primary_now && let Some(active) = self.active_ui_slider[hand_idx] {
                let surface_geom = match active.surface {
                    UiSurfaceKind::PanelSettings => settings_info.map(|(_, p, sz)| (p, sz)),
                    UiSurfaceKind::WristMenu => wrist_menu_pose.map(|p| (p, wmenu_size)),
                    UiSurfaceKind::GlobalSettings if self.global_settings_open => {
                        Some((self.global_settings_pose, gs_size))
                    }
                    _ => None,
                };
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

            // Interactive UI surfaces
            if let Some(wp) = wrist_pose
                && let Some(hit) = intersect_ray_quad(ray, wp, watch_size)
            {
                consider(&mut best, RayTarget::Ui(UiSurfaceKind::WristWatch, hit));
            }
            if let Some(wmp) = wrist_menu_pose
                && let Some(hit) = intersect_ray_quad(ray, wmp, wmenu_size)
            {
                consider(&mut best, RayTarget::Ui(UiSurfaceKind::WristMenu, hit));
            }
            if let Some(tb) = toolbar_info
                && let Some(hit) = intersect_ray_quad(ray, tb.pose, tb.size)
            {
                consider(&mut best, RayTarget::Ui(UiSurfaceKind::Toolbar, hit));
            }
            if let Some((_, sp, set_size)) = settings_info
                && let Some(hit) = intersect_ray_quad(ray, sp, set_size)
            {
                consider(&mut best, RayTarget::Ui(UiSurfaceKind::PanelSettings, hit));
            }
            if let Some((_, pp, pick_size)) = picker_info
                && let Some(hit) = intersect_ray_quad(ray, pp, pick_size)
            {
                consider(&mut best, RayTarget::Ui(UiSurfaceKind::SourcePicker, hit));
            }
            if self.keyboard_open
                && let Some(hit) = intersect_ray_quad(ray, self.keyboard_pose, kb_size)
            {
                consider(&mut best, RayTarget::Ui(UiSurfaceKind::Keyboard, hit));
            }
            if self.numpad_open
                && let Some(hit) = intersect_ray_quad(ray, self.numpad_pose, np_size)
            {
                consider(&mut best, RayTarget::Ui(UiSurfaceKind::Numpad, hit));
            }
            if metrics_shown
                && let Some(hit) = intersect_ray_quad(ray, self.metrics_pose, metrics_size)
            {
                consider(&mut best, RayTarget::Ui(UiSurfaceKind::Metrics, hit));
            }
            if self.global_settings_open
                && let Some(hit) =
                    intersect_ray_quad(ray, self.global_settings_pose, gs_size)
            {
                consider(&mut best, RayTarget::Ui(UiSurfaceKind::GlobalSettings, hit));
            }

            let best_attached_ui_owner = match best {
                Some(RayTarget::Ui(UiSurfaceKind::Toolbar, _)) => toolbar_info.map(|tb| tb.panel_id),
                Some(RayTarget::Ui(UiSurfaceKind::PanelSettings, _)) => {
                    settings_info.map(|(id, _, _)| id)
                }
                Some(RayTarget::Ui(UiSurfaceKind::SourcePicker, _)) => {
                    picker_info.map(|(id, _, _)| id)
                }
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
                    if hand.grab_held && self.grab.is_none() {
                        let new_grab = match kind {
                            UiSurfaceKind::WristWatch if !self.prefs.wrist_pos_locked => {
                                wrist_pose.map(|wp| (GrabTarget::WristWatch, wp, watch_size.x))
                            }
                            UiSurfaceKind::Keyboard if !self.keyboard_move_locked => {
                                Some((GrabTarget::Keyboard, self.keyboard_pose, kb_size.x))
                            }
                            UiSurfaceKind::Numpad if !self.numpad_move_locked => {
                                Some((GrabTarget::Numpad, self.numpad_pose, np_size.x))
                            }
                            UiSurfaceKind::Metrics => {
                                Some((GrabTarget::Metrics, self.metrics_pose, metrics_size.x))
                            }
                            UiSurfaceKind::GlobalSettings => Some((
                                GrabTarget::GlobalSettings,
                                self.global_settings_pose,
                                gs_size.x,
                            )),
                            _ => None,
                        };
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
                    if !interactive {
                        if let Some(btn) = self.active_mouse_btn[hand_idx].take()
                            && let Some((prev_id, prev_hit)) = self.hovered_panel[hand_idx]
                        {
                            self.pending_packets.push(OverlayClientPacket::Pointer(
                                OverlayPointerEvent::Button {
                                    overlay_id: prev_id,
                                    uv: prev_hit.uv,
                                    button: btn,
                                    pressed: false,
                                },
                            ));
                        }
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

                    let move_locked = self.extras_for(overlay_id).move_locked;
                    if hand.grab_held && self.grab.is_none() && !move_locked {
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
                            if primary_just_pressed && self.has_panel_popover_open() {
                                self.close_panel_popovers();
                                self.emit_feedback(UiFeedbackCue::ToggleOff, Some(side));
                            }
                        } else {
                            // Click-lock micro-drag deadzone: prevents trigger-pull tremor from
                            // turning clicks on small desktop controls into accidental micro-drags.
                            let src_res = self.source_resolution_for(overlay_id);
                            let effective_uv = if primary_now && !primary_just_pressed {
                                if let Some((anc_id, anc_uv, drag_unlocked)) =
                                    &mut self.click_anchor[hand_idx]
                                    && *anc_id == overlay_id
                                {
                                    if !*drag_unlocked && smooth_strength > 0.01 {
                                        let delta_px = ((hit.uv - *anc_uv)
                                            * Vec2::new(src_res.x as f32, src_res.y as f32))
                                        .length();
                                        let deadzone_px = 4.0 + 8.0 * smooth_strength;
                                        if delta_px >= deadzone_px {
                                            *drag_unlocked = true;
                                        }
                                    }
                                    if *drag_unlocked || smooth_strength <= 0.01 {
                                        hit.uv
                                    } else {
                                        *anc_uv
                                    }
                                } else {
                                    hit.uv
                                }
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
                            // If a toolbar popover (PanelSettings / SourcePicker) is open, clicking the
                            // panel dismisses the popover and consumes the click so it does not fire an
                            // unintended desktop click behind it.
                            if primary_just_pressed {
                                if self.has_panel_popover_open() {
                                    self.close_panel_popovers();
                                    self.emit_feedback(UiFeedbackCue::ToggleOff, Some(side));
                                } else {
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
                                            if anc_id == overlay_id && smooth_strength > 0.01 =>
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

                            // Direct Secondary button (Left Y / Right B) also fires Right Click
                            if secondary_now != self.prev_secondary[hand_idx] {
                                self.pending_packets.push(OverlayClientPacket::Pointer(
                                    OverlayPointerEvent::Button {
                                        overlay_id,
                                        uv: hit.uv,
                                        button: MouseButton::Right,
                                        pressed: secondary_now,
                                    },
                                ));
                                if secondary_now {
                                    self.emit_feedback(UiFeedbackCue::PanelClick, Some(side));
                                }
                            }

                            if hand.stick.length_squared() > 0.04 {
                                let spd = self.prefs.scroll_speed;
                                self.pending_packets.push(OverlayClientPacket::Pointer(
                                    OverlayPointerEvent::Scroll {
                                        overlay_id,
                                        uv: hit.uv,
                                        delta_x: hand.stick.x * spd,
                                        delta_y: hand.stick.y * spd,
                                    },
                                ));
                            }
                        }
                    }
                }
                None => {
                    if primary_just_pressed
                        && self.grab.as_ref().is_none_or(|g| g.hand != side)
                        && self.has_panel_popover_open()
                    {
                        self.close_panel_popovers();
                        self.emit_feedback(UiFeedbackCue::ToggleOff, Some(side));
                    }
                    if let Some(btn) = self.active_mouse_btn[hand_idx].take()
                        && let Some((prev_id, prev_hit)) = self.hovered_panel[hand_idx]
                    {
                        self.pending_packets.push(OverlayClientPacket::Pointer(
                            OverlayPointerEvent::Button {
                                overlay_id: prev_id,
                                uv: prev_hit.uv,
                                button: btn,
                                pressed: false,
                            },
                        ));
                    }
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
                let panel_id = self
                    .focused_panel
                    .or_else(|| self.panels.first().map(|p| p.id))?;
                let panel = self.panels.iter().find(|p| p.id == panel_id)?.clone();
                let (title, tag) = self.source_labels_for(&panel.source_id);
                let extras = self.extras_for(panel_id);
                let buttons = build_toolbar_buttons(
                    &panel,
                    &title,
                    &tag,
                    extras.pinned,
                    self.settings_panel == Some(panel_id),
                );
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                if clicked {
                    let cue = self.execute_toolbar_action(action, head_pose);
                    self.emit_feedback(cue, Some(side));
                }
                Some(idx)
            }
            UiSurfaceKind::PanelSettings => {
                let panel_id = self.settings_panel?;
                let panel = self.panels.iter().find(|p| p.id == panel_id)?.clone();
                let extras = self.extras_for(panel_id);
                let scale_state = self.scale_state_for(&panel);
                let buttons = build_settings_buttons(&panel, extras, scale_state);
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                match action {
                    SettingsAction::DragSlider(id, slider_kind) => {
                        if held {
                            let target = ActiveSliderTarget::Panel(id, slider_kind);
                            if clicked {
                                self.active_ui_slider[hand_idx] = Some(ActiveUiSlider {
                                    surface: UiSurfaceKind::PanelSettings,
                                    button_idx: idx,
                                    rect_uv: buttons[idx].rect_uv,
                                    target,
                                });
                            }
                            let frac = buttons[idx].slider_fraction_from_uv(uv);
                            self.apply_active_slider(hand_idx, side, target, frac, clicked);
                        }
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
                let buttons = build_wrist_watch_buttons(
                    self.visible,
                    self.panels.len() < MAX_PANELS,
                    self.keyboard_open,
                    self.wrist_menu_open,
                );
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
                            Some(if self.keyboard_open {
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
                let prefs_active =
                    self.global_settings_open && self.global_settings_tab != SettingsTab::Layouts;
                let layouts_active =
                    self.global_settings_open && self.global_settings_tab == SettingsTab::Layouts;
                let buttons = build_wrist_menu_buttons(
                    self.system_status.audio.muted,
                    self.system_status.audio.master_volume,
                    self.metrics_open,
                    prefs_active,
                    layouts_active,
                );
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                match action {
                    WristMenuAction::DragVolume => {
                        if held {
                            if clicked {
                                self.active_ui_slider[hand_idx] = Some(ActiveUiSlider {
                                    surface: UiSurfaceKind::WristMenu,
                                    button_idx: idx,
                                    rect_uv: buttons[idx].rect_uv,
                                    target: ActiveSliderTarget::WristVolume,
                                });
                            }
                            let frac = buttons[idx].slider_fraction_from_uv(uv);
                            self.apply_active_slider(
                                hand_idx,
                                side,
                                ActiveSliderTarget::WristVolume,
                                frac,
                                clicked,
                            );
                        }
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
                let buttons = build_picker_buttons(&self.available_sources, self.picker_page);
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                if clicked {
                    let cue = self.execute_picker_action(action, head_pose);
                    self.emit_feedback(cue, Some(side));
                }
                Some(idx)
            }
            UiSurfaceKind::Keyboard => {
                self.ensure_keyboard_buttons();
                let (idx, action) = hit_test_buttons(&self.cached_kb_buttons, uv)?;
                let repeat_vk = match action {
                    KeyboardAction::VirtualKey(vk) => Some(vk),
                    _ => None,
                };
                self.update_key_repeat(
                    now,
                    hand_idx,
                    UiSurfaceKind::Keyboard,
                    idx,
                    repeat_vk,
                    clicked,
                    held,
                );
                if clicked {
                    let cue = if action == KeyboardAction::ToggleWin {
                        // Tap vs. hold is decided on release / after the hold threshold.
                        self.begin_win_press(now, hand_idx)
                    } else {
                        self.execute_keyboard_action(action, head_pose)
                    };
                    self.emit_feedback(cue, Some(side));
                }
                Some(idx)
            }
            UiSurfaceKind::Numpad => {
                self.ensure_numpad_buttons();
                let (idx, action) = hit_test_buttons(&self.cached_np_buttons, uv)?;
                let repeat_vk = match action {
                    NumpadAction::VirtualKey(vk) => Some(vk),
                    _ => None,
                };
                self.update_key_repeat(
                    now,
                    hand_idx,
                    UiSurfaceKind::Numpad,
                    idx,
                    repeat_vk,
                    clicked,
                    held,
                );
                if clicked {
                    let cue = self.execute_numpad_action(action);
                    self.emit_feedback(cue, Some(side));
                }
                Some(idx)
            }
            UiSurfaceKind::Metrics => {
                let buttons =
                    build_metrics_buttons(self.metrics_pinned, self.prefs.telemetry_refresh_rate);
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                if clicked {
                    let cue = match action {
                        MetricsAction::CycleRefreshRate => {
                            self.prefs.telemetry_refresh_rate =
                                self.prefs.telemetry_refresh_rate.next();
                            self.persist_prefs();
                            self.pending_packets
                                .push(OverlayClientPacket::SetMetricsIntervalMs(
                                    self.prefs.telemetry_refresh_rate.interval_ms(),
                                ));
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
                let slot_counts = self.layout_store.slot_panel_counts();
                let buttons = build_global_settings_buttons(
                    self.global_settings_tab,
                    &self.prefs,
                    &slot_counts,
                    self.layout_feedback_state(now),
                );
                let (idx, action) = hit_test_buttons(&buttons, uv)?;
                match action {
                    GlobalSettingsAction::DragSlider(kind) => {
                        if held {
                            let target = ActiveSliderTarget::Global(kind);
                            if clicked {
                                self.active_ui_slider[hand_idx] = Some(ActiveUiSlider {
                                    surface: UiSurfaceKind::GlobalSettings,
                                    button_idx: idx,
                                    rect_uv: buttons[idx].rect_uv,
                                    target,
                                });
                            }
                            let frac = buttons[idx].slider_fraction_from_uv(uv);
                            self.apply_active_slider(hand_idx, side, target, frac, clicked);
                        }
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

        match kind {
            UiSurfaceKind::Toolbar => {
                let Some(panel) = self
                    .focused_panel
                    .or_else(|| self.panels.first().map(|p| p.id))
                    .and_then(|id| self.panels.iter().find(|p| p.id == id))
                else {
                    return vec![];
                };
                let (title, tag) = self.source_labels_for(&panel.source_id);
                collect(&build_toolbar_buttons(
                    panel,
                    &title,
                    &tag,
                    self.extras_for(panel.id).pinned,
                    self.settings_panel == Some(panel.id),
                ))
            }
            UiSurfaceKind::PanelSettings => self
                .settings_panel
                .and_then(|id| self.panels.iter().find(|p| p.id == id))
                .map(|panel| {
                    let scale_state = self.scale_state_for(panel);
                    collect(&build_settings_buttons(
                        panel,
                        self.extras_for(panel.id),
                        scale_state,
                    ))
                })
                .unwrap_or_default(),
            UiSurfaceKind::WristWatch => collect(&build_wrist_watch_buttons(
                self.visible,
                self.panels.len() < MAX_PANELS,
                self.keyboard_open,
                self.wrist_menu_open,
            )),
            UiSurfaceKind::WristMenu => collect(&build_wrist_menu_buttons(
                self.system_status.audio.muted,
                self.system_status.audio.master_volume,
                self.metrics_open,
                self.global_settings_open && self.global_settings_tab != SettingsTab::Layouts,
                self.global_settings_open && self.global_settings_tab == SettingsTab::Layouts,
            )),
            UiSurfaceKind::SourcePicker => {
                collect(&build_picker_buttons(&self.available_sources, self.picker_page))
            }
            UiSurfaceKind::Keyboard => collect(&build_keyboard_buttons(
                self.prefs.keyboard_mode,
                self.prefs.keyboard_layout,
                self.kb_shift,
                self.kb_shift_locked,
                self.kb_ctrl,
                self.kb_alt,
                self.win_indicator(),
                self.keyboard_move_locked,
                self.numpad_open,
                &self.voice_status,
            )),
            UiSurfaceKind::Numpad => collect(&build_numpad_buttons(self.numpad_move_locked)),
            UiSurfaceKind::Metrics => collect(&build_metrics_buttons(
                self.metrics_pinned,
                self.prefs.telemetry_refresh_rate,
            )),
            UiSurfaceKind::GlobalSettings => {
                let slot_counts = self.layout_store.slot_panel_counts();
                collect(&build_global_settings_buttons(
                    self.global_settings_tab,
                    &self.prefs,
                    &slot_counts,
                    self.layout_feedback_state(Instant::now()),
                ))
            }
            UiSurfaceKind::Notification => vec![],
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
                    self.numpad_open = false;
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
                cue = if self.keyboard_open {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                };
            }
            GlobalSettingsAction::ToggleNumpadNow => {
                self.toggle_numpad(head_pose);
                cue = if self.numpad_open {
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
                if let Some(panel_id) = self.picker_panel.take()
                    && let Some(p) = self.panels.iter_mut().find(|p| p.id == panel_id)
                {
                    p.source_id = source_id;
                    self.sync_active_tiles();
                }
                UiFeedbackCue::Confirm
            }
        }
    }

    /// Press-and-hold auto-repeat for virtual keys: after `KEY_REPEAT_DELAY` of continuous hold on
    /// the same key button, re-send press/release every `KEY_REPEAT_INTERVAL` (like a hardware
    /// keyboard). The initial press itself is handled by the regular click path.
    #[allow(clippy::too_many_arguments)]
    fn update_key_repeat(
        &mut self,
        now: Instant,
        hand_idx: usize,
        surface: UiSurfaceKind,
        button_idx: usize,
        vk: Option<u16>,
        clicked: bool,
        held: bool,
    ) {
        let Some(vk) = vk else {
            return;
        };
        if clicked {
            self.key_repeat[hand_idx] = Some(KeyRepeatState {
                surface,
                button_idx,
                vk,
                next_at: now + KEY_REPEAT_DELAY,
            });
            return;
        }
        if !held {
            return;
        }
        let Some(mut state) = self.key_repeat_carry[hand_idx].take() else {
            return;
        };
        if state.surface != surface || state.button_idx != button_idx || state.vk != vk {
            return;
        }
        if now >= state.next_at {
            for pressed in [true, false] {
                self.pending_packets
                    .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                        vk,
                        pressed,
                    }));
            }
            state.next_at = now + KEY_REPEAT_INTERVAL;
        }
        self.key_repeat[hand_idx] = Some(state);
    }

    fn push_vk(&mut self, vk: u16, pressed: bool) {
        self.pending_packets
            .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey { vk, pressed }));
    }

    /// Win key highlighted: armed one-shot, or physically held down.
    fn win_indicator(&self) -> bool {
        self.kb_win || self.win_hold.is_some_and(|h| h.down_sent)
    }

    /// Win key button pressed (trigger down). Double tap fires a bare Win press (Start menu);
    /// otherwise the tap/hold decision is deferred to `update_win_hold`.
    fn begin_win_press(&mut self, now: Instant, hand_idx: usize) -> UiFeedbackCue {
        if self.win_hold.is_some() {
            return UiFeedbackCue::Click;
        }
        if self.kb_win
            && self
                .last_win_tap_time
                .is_some_and(|prev| now.saturating_duration_since(prev) <= DOUBLE_TAP_WINDOW)
        {
            self.kb_win = false;
            self.last_win_tap_time = None;
            self.push_vk(VK_LWIN, true);
            self.push_vk(VK_LWIN, false);
            return UiFeedbackCue::KeyPress;
        }
        self.win_hold = Some(WinHoldState {
            hand_idx,
            pressed_at: now,
            down_sent: false,
        });
        UiFeedbackCue::Click
    }

    /// Per-frame Win hold tracking: after `WIN_HOLD_THRESHOLD` a real VK_LWIN key-down is sent and
    /// released when the trigger is let go. A short press toggles the one-shot Win modifier.
    fn update_win_hold(&mut self, now: Instant, hand_idx: usize, primary_now: bool) {
        let Some(mut hold) = self.win_hold else {
            return;
        };
        if hold.hand_idx != hand_idx {
            return;
        }
        if primary_now {
            if !hold.down_sent && now.saturating_duration_since(hold.pressed_at) >= WIN_HOLD_THRESHOLD {
                hold.down_sent = true;
                self.kb_win = false;
                self.push_vk(VK_LWIN, true);
            }
            self.win_hold = Some(hold);
            return;
        }
        self.win_hold = None;
        if hold.down_sent {
            self.push_vk(VK_LWIN, false);
        } else {
            self.kb_win = !self.kb_win;
            self.last_win_tap_time = self.kb_win.then_some(now);
        }
    }

    /// Releases any held/armed modifiers on the host (keyboard closed, overlay hidden, disconnect).
    fn release_held_keys(&mut self) {
        if self.win_hold.take().is_some_and(|h| h.down_sent) {
            self.push_vk(VK_LWIN, false);
        }
        self.kb_win = false;
        self.last_win_tap_time = None;
    }

    fn execute_keyboard_action(&mut self, action: KeyboardAction, head_pose: Pose) -> UiFeedbackCue {
        match action {
            KeyboardAction::VirtualKey(vk) => {
                // While Win is physically held, keys are sent bare (Win is already down on host).
                let win_oneshot = self.kb_win && !self.win_hold.is_some_and(|h| h.down_sent);
                if win_oneshot {
                    self.push_vk(VK_LWIN, true);
                }
                if self.kb_ctrl {
                    self.pending_packets
                        .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                            vk: 0x11,
                            pressed: true,
                        }));
                }
                if self.kb_alt {
                    self.pending_packets
                        .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                            vk: 0x12,
                            pressed: true,
                        }));
                }
                if self.kb_shift {
                    self.pending_packets
                        .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                            vk: 0x10,
                            pressed: true,
                        }));
                }

                self.pending_packets
                    .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                        vk,
                        pressed: true,
                    }));
                self.pending_packets
                    .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                        vk,
                        pressed: false,
                    }));

                if self.kb_shift {
                    self.pending_packets
                        .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                            vk: 0x10,
                            pressed: false,
                        }));
                    if !self.kb_shift_locked {
                        self.kb_shift = false;
                    }
                }
                if self.kb_alt {
                    self.pending_packets
                        .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                            vk: 0x12,
                            pressed: false,
                        }));
                    self.kb_alt = false;
                }
                if self.kb_ctrl {
                    self.pending_packets
                        .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                            vk: 0x11,
                            pressed: false,
                        }));
                    self.kb_ctrl = false;
                }
                if win_oneshot {
                    self.push_vk(VK_LWIN, false);
                    self.kb_win = false;
                    self.last_win_tap_time = None;
                }
                UiFeedbackCue::KeyPress
            }
            KeyboardAction::ShortcutScreenshot => {
                for (vk, pressed) in [
                    (VK_LWIN, true),
                    (0x10, true),
                    (b'S' as u16, true),
                    (b'S' as u16, false),
                    (0x10, false),
                    (VK_LWIN, false),
                ] {
                    self.push_vk(vk, pressed);
                }
                UiFeedbackCue::KeyPress
            }
            KeyboardAction::ToggleWin => {
                // Direct (non-pointer) activation: plain one-shot toggle.
                self.kb_win = !self.kb_win;
                self.last_win_tap_time = None;
                if self.kb_win {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            KeyboardAction::ShortcutCopy => {
                for (vk, pressed) in [
                    (0x11, true),
                    (b'C' as u16, true),
                    (b'C' as u16, false),
                    (0x11, false),
                ] {
                    self.pending_packets
                        .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                            vk,
                            pressed,
                        }));
                }
                UiFeedbackCue::KeyPress
            }
            KeyboardAction::ShortcutPaste => {
                for (vk, pressed) in [
                    (0x11, true),
                    (b'V' as u16, true),
                    (b'V' as u16, false),
                    (0x11, false),
                ] {
                    self.pending_packets
                        .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                            vk,
                            pressed,
                        }));
                }
                UiFeedbackCue::KeyPress
            }
            KeyboardAction::ToggleShift => {
                let now = Instant::now();
                if self.kb_shift_locked {
                    // Tapping Shift while locked releases the lock.
                    self.kb_shift_locked = false;
                    self.kb_shift = false;
                    self.last_shift_tap_time = None;
                } else if self.kb_shift
                    && self
                        .last_shift_tap_time
                        .is_some_and(|prev| now.saturating_duration_since(prev) <= DOUBLE_TAP_WINDOW)
                {
                    // Double tap: lock Shift on.
                    self.kb_shift_locked = true;
                    self.last_shift_tap_time = None;
                } else {
                    self.kb_shift = !self.kb_shift;
                    self.last_shift_tap_time = self.kb_shift.then_some(now);
                }
                if self.kb_shift {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            KeyboardAction::ToggleCtrl => {
                self.kb_ctrl = !self.kb_ctrl;
                if self.kb_ctrl {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            KeyboardAction::ToggleAlt => {
                self.kb_alt = !self.kb_alt;
                if self.kb_alt {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            KeyboardAction::ToggleNumpad => {
                self.toggle_numpad(head_pose);
                if self.numpad_open {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            KeyboardAction::ToggleVoice => {
                self.pending_packets.push(OverlayClientPacket::VoiceToggle);
                UiFeedbackCue::Click
            }
            KeyboardAction::ToggleMoveLock => {
                self.keyboard_move_locked = !self.keyboard_move_locked;
                if self.keyboard_move_locked {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            KeyboardAction::Close => {
                self.release_held_keys();
                self.keyboard_open = false;
                UiFeedbackCue::Close
            }
        }
    }

    fn execute_numpad_action(&mut self, action: NumpadAction) -> UiFeedbackCue {
        match action {
            NumpadAction::VirtualKey(vk) => {
                self.pending_packets
                    .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                        vk,
                        pressed: true,
                    }));
                self.pending_packets
                    .push(OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                        vk,
                        pressed: false,
                    }));
                UiFeedbackCue::KeyPress
            }
            NumpadAction::ToggleMoveLock => {
                self.numpad_move_locked = !self.numpad_move_locked;
                if self.numpad_move_locked {
                    UiFeedbackCue::ToggleOn
                } else {
                    UiFeedbackCue::ToggleOff
                }
            }
            NumpadAction::Close => {
                self.numpad_open = false;
                UiFeedbackCue::Close
            }
        }
    }

    fn toggle_numpad(&mut self, head_pose: Pose) {
        self.numpad_open = !self.numpad_open;
        self.numpad_hidden_by_toggle = false;
        if self.numpad_open {
            if self.keyboard_open {
                let kb_sz = self.keyboard_size_m();
                let np_sz = self.numpad_size_m();
                let right_offset = self.keyboard_pose.orientation
                    * Vec3::new(kb_sz.x * 0.5 + np_sz.x * 0.5 + 0.022, 0.0, 0.0);
                self.numpad_pose = Pose {
                    orientation: self.keyboard_pose.orientation,
                    position: self.keyboard_pose.position + right_offset,
                };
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
                self.numpad_pose = base;
            }
        }
    }

    fn toggle_keyboard(&mut self, head_pose: Pose) {
        self.keyboard_open = !self.keyboard_open;
        self.keyboard_hidden_by_toggle = false;
        if !self.keyboard_open {
            self.release_held_keys();
        }
        if self.keyboard_open {
            let mut base =
                spawn_pose_in_front_of_head(head_pose, 0.80, self.prefs.orientation_mode);
            base.position += base.orientation * Vec3::new(0.0, -0.22, 0.0);
            base.orientation =
                (face_viewer(base.position, head_pose, self.prefs.orientation_mode)
                    * Quat::from_rotation_x(self.keyboard_tilt_rad))
                .normalize();
            self.keyboard_pose = base;
        }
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

            out.push(RenderOverlayPanel {
                id: panel.id,
                screen_center_pose: pose,
                size_meters: size,
                shape: panel.shape,
                opacity,
                brightness: extras.brightness.clamp(0.4, 1.0),
                atlas_rect: tile.atlas_rect,
                hovered,
                sort_depth: pose.position.distance(head_pose.position),
            });
        }
        out
    }

    /// Produces active + exiting animated overlay UI Quad surfaces, rasterizing RGBA ONLY when dirty.
    pub fn render_ui_surfaces(
        &mut self,
        head_pose: Pose,
        left_wrist: Option<Pose>,
        right_wrist: Option<Pose>,
    ) -> Vec<RenderUiSurface> {
        let now = Instant::now();
        let layout_feedback = self.layout_feedback_state(now);
        let layout_feedback_sig: u64 = match layout_feedback {
            None => 0,
            Some(LayoutSlotFeedback::Saved(s)) => 10 + s as u64,
            Some(LayoutSlotFeedback::Loaded(s)) => 20 + s as u64,
            Some(LayoutSlotFeedback::Cleared(s)) => 30 + s as u64,
            Some(LayoutSlotFeedback::Error(s)) => 40 + s as u64,
        };
        let mut surfaces = Vec::new();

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
        let hover_sig = |h: [Option<usize>; 2]| -> u64 {
            (h[0].map_or(999, |i| i as u64) << 16) | h[1].map_or(999, |i| i as u64)
        };

        // 1. Panel Control Rail
        let rail_info = self.toolbar_pose_for_focused(head_pose, left_wrist, right_wrist);
        if let Some(tb) = rail_info {
            self.last_ui_poses.insert(UiSurfaceKind::Toolbar, tb.pose);
            self.last_ui_sizes.insert(UiSurfaceKind::Toolbar, tb.size);
        }
        let (p_rail, vis_rail, spec_rail) =
            self.tick_ui_motion(UiSurfaceKind::Toolbar, now, rail_info.is_some());
        if vis_rail
            && p_rail > 0.005
            && let Some(&base_pose) = self.last_ui_poses.get(&UiSurfaceKind::Toolbar)
        {
            let base_size = self
                .last_ui_sizes
                .get(&UiSurfaceKind::Toolbar)
                .copied()
                .unwrap_or(TOOLBAR_SIZE_M);
            let updated_rgba = if let Some(tb) = rail_info
                && let Some(panel) = self.panels.iter().find(|p| p.id == tb.panel_id)
            {
                let panel_id = tb.panel_id;
                let (title, tag) = self.source_labels_for(&panel.source_id);
                let extras = self.extras_for(panel_id);
                let settings_open = self.settings_panel == Some(panel_id);
                let hovered = hover_for(UiSurfaceKind::Toolbar);
                let sig = hash_values(&[
                    panel.id.0 as u64,
                    hash_str(&title),
                    hash_str(&tag),
                    extras.pinned as u64,
                    settings_open as u64,
                    hover_sig(hovered),
                ]);
                if sig != self.last_toolbar_sig {
                    self.last_toolbar_sig = sig;
                    let buttons = build_toolbar_buttons(
                        panel,
                        &title,
                        &tag,
                        extras.pinned,
                        settings_open,
                    );
                    Some(render_toolbar(&buttons, hovered))
                } else {
                    None
                }
            } else {
                None
            };
            let (pose, size, opacity) =
                apply_origin_motion(base_pose, base_size, 1.0, p_rail, spec_rail);
            let sort_depth = rail_info
                .and_then(|tb| panel_depth(&self.panels, tb.panel_id))
                .map_or_else(|| pose.position.distance(head_pose.position), |d| d - 0.01);
            surfaces.push(RenderUiSurface {
                kind: UiSurfaceKind::Toolbar,
                pose,
                size_meters: size,
                opacity,
                texture_size: UVec2::new(TOOLBAR_TEX_W, TOOLBAR_TEX_H),
                upload: updated_rgba.map(SurfaceUpload::Full),
                sort_depth,
            });
        }

        // 2. Two-Column Panel Inspector Popover
        let settings_info = self.settings_popover_pose(head_pose, left_wrist, right_wrist);
        if let Some((_, p, sz)) = settings_info {
            self.last_ui_poses.insert(UiSurfaceKind::PanelSettings, p);
            self.last_ui_sizes.insert(UiSurfaceKind::PanelSettings, sz);
        }
        let (p_set, vis_set, spec_set) =
            self.tick_ui_motion(UiSurfaceKind::PanelSettings, now, settings_info.is_some());
        if vis_set
            && p_set > 0.005
            && let Some(&base_pose) = self.last_ui_poses.get(&UiSurfaceKind::PanelSettings)
        {
            let base_size = self
                .last_ui_sizes
                .get(&UiSurfaceKind::PanelSettings)
                .copied()
                .unwrap_or(SETTINGS_SIZE_M);
            let updated_rgba = if let Some((panel_id, _, _)) = settings_info
                && let Some(panel) = self.panels.iter().find(|p| p.id == panel_id)
            {
                let extras = self.extras_for(panel_id);
                let hovered = hover_for(UiSurfaceKind::PanelSettings);
                let curve_bucket = match panel.shape {
                    OverlayShape::Quad => 0u64,
                    OverlayShape::Cylinder { central_angle } => (central_angle * 100.0) as u64,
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
                    hover_sig(hovered),
                ]);
                if sig != self.last_settings_sig {
                    self.last_settings_sig = sig;
                    let buttons = build_settings_buttons(panel, extras, scale_state);
                    Some(render_panel_settings(&buttons, hovered))
                } else {
                    None
                }
            } else {
                None
            };
            let (pose, size, opacity) =
                apply_origin_motion(base_pose, base_size, 1.0, p_set, spec_set);
            let sort_depth = settings_info
                .and_then(|(id, _, _)| panel_depth(&self.panels, id))
                .map_or_else(|| pose.position.distance(head_pose.position), |d| d - 0.02);
            surfaces.push(RenderUiSurface {
                kind: UiSurfaceKind::PanelSettings,
                pose,
                size_meters: size,
                opacity,
                texture_size: UVec2::new(SETTINGS_TEX_W, SETTINGS_TEX_H),
                upload: updated_rgba.map(SurfaceUpload::Full),
                sort_depth,
            });
        }

        // 3. Ultra-Compact Single-Pill Wrist Watch
        let watch_size = self.watch_size_m();
        let wmenu_size = self.wrist_menu_size_m();
        let kb_size = self.keyboard_size_m()
            * ui_distance_scale(self.keyboard_pose.position, head_pose.position);
        let np_size = self.numpad_size_m()
            * ui_distance_scale(self.numpad_pose.position, head_pose.position);
        let metrics_size = METRICS_SIZE_M
            * ui_distance_scale(self.metrics_pose.position, head_pose.position);
        let gs_size = GLOBAL_SETTINGS_SIZE_M
            * ui_distance_scale(self.global_settings_pose.position, head_pose.position);
        let notif_size = self.notif_size_m();
        let watch_pose_live = self.wrist_watch_pose(head_pose, left_wrist, right_wrist);
        if let Some(p) = watch_pose_live {
            self.last_ui_poses.insert(UiSurfaceKind::WristWatch, p);
        }
        let want_watch = self.wrist_watch_wanted(now) && watch_pose_live.is_some();
        let (p_watch, vis_watch, spec_watch) =
            self.tick_ui_motion(UiSurfaceKind::WristWatch, now, want_watch);
        let mut watch_sort_depth: Option<f32> = None;
        if vis_watch
            && p_watch > 0.005
            && let Some(&base_pose) = self.last_ui_poses.get(&UiSurfaceKind::WristWatch)
        {
            let hovered = hover_for(UiSurfaceKind::WristWatch);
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
                self.keyboard_open as u64,
                self.wrist_menu_open as u64,
                self.hmd_battery_percent.unwrap_or(255) as u64,
                session_mins,
                self.prefs.wrist_show_date as u64,
                self.prefs.wrist_show_seconds as u64,
                time_sig,
                date_sig,
                hover_sig(hovered),
            ]);
            let updated_rgba = if sig != self.last_wrist_sig {
                self.last_wrist_sig = sig;
                let buttons = build_wrist_watch_buttons(
                    self.visible,
                    can_add,
                    self.keyboard_open,
                    self.wrist_menu_open,
                );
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
            let (pose, size, opacity) =
                apply_origin_motion(base_pose, watch_size, 1.0, p_watch, spec_watch);
            let sort_depth = pose.position.distance(head_pose.position);
            watch_sort_depth = Some(sort_depth);
            surfaces.push(RenderUiSurface {
                kind: UiSurfaceKind::WristWatch,
                pose,
                size_meters: size,
                opacity,
                texture_size: UVec2::new(WRIST_TEX_W, WRIST_TEX_H),
                upload: updated_rgba.map(SurfaceUpload::Full),
                sort_depth,
            });
        }

        // 4. Origin-Aware Wrist Quick Menu Popover
        if let Some(wp) = watch_pose_live {
            self.last_ui_poses
                .insert(UiSurfaceKind::WristMenu, self.wrist_menu_pose(wp));
        }
        let want_wmenu = want_watch && self.wrist_menu_open;
        let (p_wmenu, vis_wmenu, spec_wmenu) =
            self.tick_ui_motion(UiSurfaceKind::WristMenu, now, want_wmenu);
        if vis_wmenu
            && p_wmenu > 0.005
            && let Some(&base_pose) = self.last_ui_poses.get(&UiSurfaceKind::WristMenu)
        {
            let hovered = hover_for(UiSurfaceKind::WristMenu);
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
                hover_sig(hovered),
            ]);
            let updated_rgba = if sig != self.last_wrist_menu_sig {
                self.last_wrist_menu_sig = sig;
                let buttons = build_wrist_menu_buttons(
                    self.system_status.audio.muted,
                    self.system_status.audio.master_volume,
                    self.metrics_open,
                    prefs_active,
                    layouts_active,
                );
                Some(render_wrist_menu(&buttons, hovered))
            } else {
                None
            };
            let (pose, size, opacity) =
                apply_origin_motion(base_pose, wmenu_size, 1.0, p_wmenu, spec_wmenu);
            let sort_depth = watch_sort_depth
                .map_or_else(|| pose.position.distance(head_pose.position), |d| d - 0.01);
            surfaces.push(RenderUiSurface {
                kind: UiSurfaceKind::WristMenu,
                pose,
                size_meters: size,
                opacity,
                texture_size: UVec2::new(WRIST_MENU_TEX_W, WRIST_MENU_TEX_H),
                upload: updated_rgba.map(SurfaceUpload::Full),
                sort_depth,
            });
        }

        // 5. Source Picker Popover
        let picker_info = self.picker_popover_pose(head_pose, left_wrist, right_wrist);
        if let Some((_, p, sz)) = picker_info {
            self.last_ui_poses.insert(UiSurfaceKind::SourcePicker, p);
            self.last_ui_sizes.insert(UiSurfaceKind::SourcePicker, sz);
        }
        let (p_pick, vis_pick, spec_pick) =
            self.tick_ui_motion(UiSurfaceKind::SourcePicker, now, picker_info.is_some());
        if vis_pick
            && p_pick > 0.005
            && let Some(&base_pose) = self.last_ui_poses.get(&UiSurfaceKind::SourcePicker)
        {
            let base_size = self
                .last_ui_sizes
                .get(&UiSurfaceKind::SourcePicker)
                .copied()
                .unwrap_or(PICKER_SIZE_M);
            let updated_rgba = if picker_info.is_some() {
                let hovered = hover_for(UiSurfaceKind::SourcePicker);
                let title = "Select Monitor / Window";
                let sig = hash_values(&[
                    self.picker_page as u64,
                    self.available_sources.len() as u64,
                    hash_str(title),
                    hover_sig(hovered),
                ]);
                if sig != self.last_picker_sig {
                    self.last_picker_sig = sig;
                    let buttons = build_picker_buttons(&self.available_sources, self.picker_page);
                    Some(render_source_picker(title, &buttons, hovered))
                } else {
                    None
                }
            } else {
                None
            };
            let (pose, size, opacity) =
                apply_origin_motion(base_pose, base_size, 1.0, p_pick, spec_pick);
            let sort_depth = picker_info
                .and_then(|(id, _, _)| panel_depth(&self.panels, id))
                .map_or_else(|| pose.position.distance(head_pose.position), |d| d - 0.02);
            surfaces.push(RenderUiSurface {
                kind: UiSurfaceKind::SourcePicker,
                pose,
                size_meters: size,
                opacity,
                texture_size: UVec2::new(PICKER_TEX_W, PICKER_TEX_H),
                upload: updated_rgba.map(SurfaceUpload::Full),
                sort_depth,
            });
        }

        // 6. Optical Slate Virtual Keyboard (Compact 75% / Full 100%, ANSI / JIS)
        // Uses cached unhovered base pixels + O(1) dirty-rect hover patches!
        if self.keyboard_open {
            self.last_ui_poses
                .insert(UiSurfaceKind::Keyboard, self.keyboard_pose);
        }
        let (p_kb, vis_kb, spec_kb) =
            self.tick_ui_motion(UiSurfaceKind::Keyboard, now, self.keyboard_open);
        if vis_kb
            && p_kb > 0.005
            && let Some(&base_pose) = self.last_ui_poses.get(&UiSurfaceKind::Keyboard)
        {
            let hovered = hover_for(UiSurfaceKind::Keyboard);
            let mode = self.prefs.keyboard_mode;
            let tex_size = keyboard_tex_size(mode);
            let base_sig = self.ensure_keyboard_buttons();
            let upload = self.kb_pixel_cache.update(
                tex_size,
                base_sig,
                hovered,
                &self.cached_kb_buttons,
                || render_keyboard(mode, &self.cached_kb_buttons, [None; 2]),
                draw_keyboard_button,
            );
            let (pose, size, opacity) =
                apply_origin_motion(base_pose, kb_size, 1.0, p_kb, spec_kb);
            surfaces.push(RenderUiSurface {
                kind: UiSurfaceKind::Keyboard,
                pose,
                size_meters: size,
                opacity,
                texture_size: tex_size,
                upload,
                sort_depth: pose.position.distance(head_pose.position),
            });
        }

        // 6b. Standalone Floating Numpad Overlay (O(1) dirty-rect hover patches)
        if self.numpad_open {
            self.last_ui_poses
                .insert(UiSurfaceKind::Numpad, self.numpad_pose);
        }
        let (p_np, vis_np, spec_np) =
            self.tick_ui_motion(UiSurfaceKind::Numpad, now, self.numpad_open);
        if vis_np
            && p_np > 0.005
            && let Some(&base_pose) = self.last_ui_poses.get(&UiSurfaceKind::Numpad)
        {
            let hovered = hover_for(UiSurfaceKind::Numpad);
            let tex_size = UVec2::new(NUMPAD_TEX_W, NUMPAD_TEX_H);
            let base_sig = self.ensure_numpad_buttons();
            let upload = self.np_pixel_cache.update(
                tex_size,
                base_sig,
                hovered,
                &self.cached_np_buttons,
                || render_numpad(&self.cached_np_buttons, [None; 2]),
                draw_numpad_button,
            );
            let (pose, size, opacity) =
                apply_origin_motion(base_pose, np_size, 1.0, p_np, spec_np);
            surfaces.push(RenderUiSurface {
                kind: UiSurfaceKind::Numpad,
                pose,
                size_meters: size,
                opacity,
                texture_size: tex_size,
                upload,
                sort_depth: pose.position.distance(head_pose.position),
            });
        }

        // 7. ALVR Live Telemetry & Statistics Panel
        let want_metrics = self.metrics_open && (self.visible || self.metrics_pinned);
        if want_metrics {
            self.last_ui_poses
                .insert(UiSurfaceKind::Metrics, self.metrics_pose);
        }
        let (p_met, vis_met, spec_met) =
            self.tick_ui_motion(UiSurfaceKind::Metrics, now, want_metrics);
        if vis_met
            && p_met > 0.005
            && let Some(&base_pose) = self.last_ui_poses.get(&UiSurfaceKind::Metrics)
        {
            let hovered = hover_for(UiSurfaceKind::Metrics);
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
                hover_sig(hovered),
            ]);
            let updated_rgba = if sig != self.last_metrics_sig {
                self.last_metrics_sig = sig;
                let lat_vec: Vec<f32> = self.latency_history.iter().copied().collect();
                let fps_vec: Vec<f32> = self.fps_history.iter().copied().collect();
                let buttons =
                    build_metrics_buttons(self.metrics_pinned, self.prefs.telemetry_refresh_rate);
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
            let (pose, size, opacity) =
                apply_origin_motion(base_pose, metrics_size, 1.0, p_met, spec_met);
            surfaces.push(RenderUiSurface {
                kind: UiSurfaceKind::Metrics,
                pose,
                size_meters: size,
                opacity,
                texture_size: UVec2::new(METRICS_TEX_W, METRICS_TEX_H),
                upload: updated_rgba.map(SurfaceUpload::Full),
                sort_depth: pose.position.distance(head_pose.position),
            });
        }

        // 8. Global Overlay Settings Panel
        if self.global_settings_open {
            self.last_ui_poses
                .insert(UiSurfaceKind::GlobalSettings, self.global_settings_pose);
        }
        let (p_gs, vis_gs, spec_gs) =
            self.tick_ui_motion(UiSurfaceKind::GlobalSettings, now, self.global_settings_open);
        if vis_gs
            && p_gs > 0.005
            && let Some(&base_pose) = self.last_ui_poses.get(&UiSurfaceKind::GlobalSettings)
        {
            let hovered = hover_for(UiSurfaceKind::GlobalSettings);
            let slot_counts = self.layout_store.slot_panel_counts();
            let sig = hash_values(&[
                self.global_settings_tab as u64,
                self.prefs.dominant_hand as u64,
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
                hover_sig(hovered),
            ]);
            let updated_rgba = if sig != self.last_global_settings_sig {
                self.last_global_settings_sig = sig;
                let buttons = build_global_settings_buttons(
                    self.global_settings_tab,
                    &self.prefs,
                    &slot_counts,
                    layout_feedback,
                );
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
            let (pose, size, opacity) =
                apply_origin_motion(base_pose, gs_size, 1.0, p_gs, spec_gs);
            surfaces.push(RenderUiSurface {
                kind: UiSurfaceKind::GlobalSettings,
                pose,
                size_meters: size,
                opacity,
                texture_size: UVec2::new(GLOBAL_SETTINGS_TEX_W, GLOBAL_SETTINGS_TEX_H),
                upload: updated_rgba.map(SurfaceUpload::Full),
                sort_depth: pose.position.distance(head_pose.position),
            });
        }

        // 9. Toast Notification
        while let Some((_, ts)) = self.notifications.front() {
            if now.saturating_duration_since(*ts) >= NOTIFICATION_LIFETIME {
                self.notifications.pop_front();
            } else {
                break;
            }
        }
        let notif_active = self.notifications.back().cloned();
        if notif_active.is_some() {
            self.last_ui_poses
                .insert(UiSurfaceKind::Notification, self.notification_pose(head_pose));
        }
        let (p_notif, vis_notif, spec_notif) =
            self.tick_ui_motion(UiSurfaceKind::Notification, now, notif_active.is_some());
        if vis_notif
            && p_notif > 0.005
            && let Some(&base_pose) = self.last_ui_poses.get(&UiSurfaceKind::Notification)
        {
            let updated_rgba = if let Some((notif, _)) = notif_active {
                if self.last_notif_id != Some(notif.id) {
                    self.last_notif_id = Some(notif.id);
                    Some(render_notification(&notif))
                } else {
                    None
                }
            } else {
                None
            };
            let (pose, size, opacity) =
                apply_origin_motion(base_pose, notif_size, 1.0, p_notif, spec_notif);
            surfaces.push(RenderUiSurface {
                kind: UiSurfaceKind::Notification,
                pose,
                size_meters: size,
                opacity,
                texture_size: UVec2::new(NOTIF_TEX_W, NOTIF_TEX_H),
                upload: updated_rgba.map(SurfaceUpload::Full),
                sort_depth: pose.position.distance(head_pose.position),
            });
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
    use crate::ui_widgets::KeyboardLayout;
    use alvr_overlay_protocol::{AtlasTileLayout, CaptureSourceId};

    #[test]
    fn panel_settings_scale_controls_work_for_monitors_and_windows() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(3840, 2160), 60, None);
        let mon_id = CaptureSourceId::Monitor {
            index: 0,
            device_name: r"\\.\DISPLAY1".into(),
        };
        let win_id = CaptureSourceId::Window { hwnd: 0x1234 };
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![
                CaptureSourceInfo {
                    id: mon_id.clone(),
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
        let src = CaptureSourceId::Monitor {
            index: 0,
            device_name: r"\\.\DISPLAY1".into(),
        };
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: src.clone(),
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
            false,
            false,
            false,
            false,
            false,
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
            false,
            false,
            false,
            false,
            false,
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
        assert!(mgr.keyboard_open);

        let initial_scale = mgr.prefs.keyboard_scale;
        let to_kb = (mgr.keyboard_pose.position - head.position).normalize();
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
        let primary_src = CaptureSourceId::Monitor {
            index: 0,
            device_name: r"\\.\DISPLAY1".into(),
        };
        let secondary_src = CaptureSourceId::Monitor {
            index: 1,
            device_name: r"\\.\DISPLAY2".into(),
        };
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![
                CaptureSourceInfo {
                    id: primary_src.clone(),
                    title: "Display 1".into(),
                    resolution: UVec2::new(1920, 1080),
                    is_primary: true,
                    scale_state: None,
                },
                CaptureSourceInfo {
                    id: secondary_src.clone(),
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
        assert!(mgr.metrics_open && mgr.global_settings_open && mgr.keyboard_open);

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
                    id: CaptureSourceId::Monitor {
                        index: 0,
                        device_name: "DISPLAY1".into(),
                    },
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
        let src = CaptureSourceId::Monitor {
            index: 0,
            device_name: r"\\.\DISPLAY1".into(),
        };
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: src.clone(),
                title: "Display 1".into(),
                resolution: UVec2::new(1920, 1080),
                is_primary: true,
                scale_state: None,
            }]),
            head,
        );

        let now = Instant::now();
        mgr.pending_packets.clear();

        // 1. Quest-only setting auto-saves immediately without pressing Save and does NOT spam UpdateHostConfig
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
                .any(|p| matches!(p, OverlayClientPacket::UpdateHostConfig(_))),
            "Quest-only prefs must not emit UpdateHostConfig"
        );

        // Shared host setting DOES sync to host
        mgr.execute_global_settings_action(now, GlobalSettingsAction::SetMaxFps(30), head);
        assert!(
            mgr.pending_packets
                .iter()
                .any(|p| matches!(p, OverlayClientPacket::UpdateHostConfig(c) if c.max_fps == 30)),
            "Shared max_fps change must emit UpdateHostConfig"
        );

        // Receiving PC HostConfig updates shared fields without clobbering Quest-only settings
        let mut pc_cfg = OverlayHostConfig::default();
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
        let src = CaptureSourceId::Monitor {
            index: 0,
            device_name: r"\\.\DISPLAY1".into(),
        };
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: src.clone(),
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
        let src = CaptureSourceId::Monitor {
            index: 0,
            device_name: r"\\.\DISPLAY1".into(),
        };
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: src.clone(),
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
        let src = CaptureSourceId::Monitor {
            index: 0,
            device_name: "DISPLAY1".into(),
        };
        mgr.handle_server_packet(
            OverlayServerPacket::AvailableSources(vec![CaptureSourceInfo {
                id: src,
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

    #[test]
    fn double_tap_shift_locks_until_tapped_again() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);

        // Single tap: one-shot shift, cleared by the next key.
        mgr.execute_keyboard_action(KeyboardAction::ToggleShift, head);
        assert!(mgr.kb_shift && !mgr.kb_shift_locked);
        mgr.execute_keyboard_action(KeyboardAction::VirtualKey(0x41), head);
        assert!(!mgr.kb_shift && !mgr.kb_shift_locked);

        // Double tap: locked, survives key presses.
        mgr.execute_keyboard_action(KeyboardAction::ToggleShift, head);
        mgr.execute_keyboard_action(KeyboardAction::ToggleShift, head);
        assert!(mgr.kb_shift && mgr.kb_shift_locked);
        mgr.execute_keyboard_action(KeyboardAction::VirtualKey(0x41), head);
        assert!(mgr.kb_shift && mgr.kb_shift_locked);

        // Tap while locked: released.
        mgr.execute_keyboard_action(KeyboardAction::ToggleShift, head);
        assert!(!mgr.kb_shift && !mgr.kb_shift_locked);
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

    #[test]
    fn win_tap_chords_next_key_and_screenshot_shortcut() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        let t0 = Instant::now();

        // Short tap arms Win (decided on release), next key is sent as Win+Shift+S.
        mgr.begin_win_press(t0, 1);
        mgr.update_win_hold(t0 + Duration::from_millis(80), 1, false);
        assert!(mgr.kb_win && mgr.win_indicator());
        mgr.execute_keyboard_action(KeyboardAction::ToggleShift, head);
        mgr.pending_packets.clear();
        mgr.execute_keyboard_action(KeyboardAction::VirtualKey(b'S' as u16), head);
        assert_eq!(
            key_events(&mgr),
            vec![
                (VK_LWIN, true),
                (0x10, true),
                (0x53, true),
                (0x53, false),
                (0x10, false),
                (VK_LWIN, false),
            ]
        );
        assert!(!mgr.kb_win && !mgr.kb_shift);

        // One-tap screenshot button sends the identical chord.
        let chord = key_events(&mgr);
        mgr.pending_packets.clear();
        mgr.execute_keyboard_action(KeyboardAction::ShortcutScreenshot, head);
        assert_eq!(key_events(&mgr), chord);
    }

    #[test]
    fn win_double_tap_sends_bare_win_press() {
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        let t0 = Instant::now();
        mgr.begin_win_press(t0, 1);
        mgr.update_win_hold(t0 + Duration::from_millis(60), 1, false);
        mgr.pending_packets.clear();
        mgr.begin_win_press(t0 + Duration::from_millis(200), 1);
        assert_eq!(key_events(&mgr), vec![(VK_LWIN, true), (VK_LWIN, false)]);
        assert!(!mgr.kb_win && mgr.win_hold.is_none());
    }

    #[test]
    fn win_press_and_hold_sends_real_held_key_until_release() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        let t0 = Instant::now();
        mgr.begin_win_press(t0, 1);
        mgr.update_win_hold(t0 + WIN_HOLD_THRESHOLD / 2, 1, true);
        assert!(key_events(&mgr).is_empty(), "no key-down before hold threshold");
        mgr.update_win_hold(t0 + WIN_HOLD_THRESHOLD, 1, true);
        assert_eq!(key_events(&mgr), vec![(VK_LWIN, true)]);
        assert!(mgr.win_indicator());

        // Other hand types while Win is held: key is sent bare (Win already down on host).
        mgr.pending_packets.clear();
        mgr.execute_keyboard_action(KeyboardAction::VirtualKey(b'D' as u16), head);
        assert_eq!(key_events(&mgr), vec![(0x44, true), (0x44, false)]);
        // The holding hand's state is untouched by the other hand's frame.
        mgr.update_win_hold(t0 + WIN_HOLD_THRESHOLD * 2, 0, false);
        assert!(mgr.win_hold.is_some());

        mgr.pending_packets.clear();
        mgr.update_win_hold(t0 + WIN_HOLD_THRESHOLD * 3, 1, false);
        assert_eq!(key_events(&mgr), vec![(VK_LWIN, false)]);
        assert!(!mgr.kb_win && !mgr.win_indicator());

        // Closing the keyboard mid-hold releases Win on the host.
        mgr.begin_win_press(t0 + WIN_HOLD_THRESHOLD * 4, 1);
        mgr.update_win_hold(t0 + WIN_HOLD_THRESHOLD * 6, 1, true);
        mgr.pending_packets.clear();
        mgr.execute_keyboard_action(KeyboardAction::Close, head);
        assert_eq!(key_events(&mgr), vec![(VK_LWIN, false)]);
        assert!(mgr.win_hold.is_none());
    }

    #[test]
    fn held_virtual_key_auto_repeats_after_delay() {
        let head = Pose {
            orientation: Quat::IDENTITY,
            position: Vec3::new(0.0, 1.6, 0.0),
        };
        let mut mgr = OverlayManager::new(true, UVec2::new(2560, 1440), 60, None);
        mgr.ensure_keyboard_buttons();
        let (idx, btn) = mgr
            .cached_kb_buttons
            .iter()
            .enumerate()
            .find(|(_, b)| b.action == KeyboardAction::VirtualKey(0x41))
            .expect("A key");
        let uv = Vec2::new(
            (btn.rect_uv[0] + btn.rect_uv[2]) * 0.5,
            (btn.rect_uv[1] + btn.rect_uv[3]) * 0.5,
        );
        let count_a = |m: &OverlayManager| {
            m.pending_packets
                .iter()
                .filter(|p| {
                    matches!(
                        p,
                        OverlayClientPacket::Key(OverlayKeyEvent::VirtualKey {
                            vk: 0x41,
                            pressed: true
                        })
                    )
                })
                .count()
        };
        let t0 = Instant::now();
        let mut frame = |m: &mut OverlayManager, t: Instant, clicked: bool| {
            m.key_repeat_carry[1] = m.key_repeat[1].take();
            m.handle_ui_interaction(
                t,
                1,
                HandSide::Right,
                UiSurfaceKind::Keyboard,
                uv,
                clicked,
                true,
                head,
            );
        };
        mgr.pending_packets.clear();
        frame(&mut mgr, t0, true);
        assert_eq!(count_a(&mgr), 1, "initial press types once");
        frame(&mut mgr, t0 + KEY_REPEAT_DELAY / 2, false);
        assert_eq!(count_a(&mgr), 1, "no repeat before the delay");
        frame(&mut mgr, t0 + KEY_REPEAT_DELAY, false);
        assert_eq!(count_a(&mgr), 2, "repeat starts after the delay");
        frame(&mut mgr, t0 + KEY_REPEAT_DELAY + KEY_REPEAT_INTERVAL / 2, false);
        assert_eq!(count_a(&mgr), 2);
        frame(&mut mgr, t0 + KEY_REPEAT_DELAY + KEY_REPEAT_INTERVAL, false);
        assert_eq!(count_a(&mgr), 3);
        // Releasing (no frame re-arm) stops repeating.
        mgr.key_repeat_carry[1] = None;
        mgr.key_repeat[1] = None;
        frame(&mut mgr, t0 + KEY_REPEAT_DELAY * 3, false);
        assert_eq!(count_a(&mgr), 3);
        let _ = idx;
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
                id: CaptureSourceId::Monitor {
                    index: 0,
                    device_name: "DISPLAY1".into(),
                },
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
            crate::ui_widgets::TelemetryRefreshRate::Hz2
        );
        // Initial packet queue includes default metrics interval
        assert!(mgr.pending_packets.iter().any(|p| matches!(
            p,
            OverlayClientPacket::SetMetricsIntervalMs(500)
        )));
        mgr.pending_packets.clear();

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
            crate::ui_widgets::TelemetryRefreshRate::Hz4
        );
        assert!(mgr.pending_packets.iter().any(|p| matches!(
            p,
            OverlayClientPacket::SetMetricsIntervalMs(250)
        )));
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
                id: CaptureSourceId::Monitor {
                    index: 0,
                    device_name: "DISPLAY1".into(),
                },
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
}
