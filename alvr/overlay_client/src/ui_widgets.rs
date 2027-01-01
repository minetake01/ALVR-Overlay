use crate::{
    geometry::CYLINDER_MAX_ANGLE_RAD,
    model::{OverlayAnchor, OverlayPanelConfig, OverlayShape},
    prefs::{
        DesktopInputMode, DominantHand, GlanceSensitivity, GlobalOverlayPrefs, KeyboardLayout,
        KeyboardMode, NotifPosition, OrientationMode, PanelUiExtras, RightClickMode, TelemetryRefreshRate,
    },
    ui_canvas::{FontWeight, IconKind, Rgba, UiCanvas},
    virtual_keys::{KeySurface, ModifierIndicator},
};
use alvr_common::glam::{UVec2, Vec2};
use alvr_packets::StreamMetricsSnapshot;
pub use alvr_overlay_protocol::{VoiceLanguage, VoiceModelId, VoiceStatus};
use alvr_overlay_protocol::{
    CaptureSourceId, CaptureSourceInfo, HostNotification, HostSystemStatus, OverlayId,
    ScaleStepDirection, SourceScaleState,
};

pub const TOOLBAR_TEX_W: u32 = 500;
pub const TOOLBAR_TEX_H: u32 = 72;
pub const SETTINGS_TEX_W: u32 = 660;
pub const SETTINGS_TEX_H: u32 = 380;
pub const WRIST_TEX_W: u32 = 420;
pub const WRIST_TEX_H: u32 = 152;
pub const WRIST_MENU_TEX_W: u32 = 520;
pub const WRIST_MENU_TEX_H: u32 = 200;
pub const PICKER_TEX_W: u32 = 600;
pub const PICKER_TEX_H: u32 = 440;
pub const KEYBOARD_COMPACT_TEX_W: u32 = 1080;
pub const KEYBOARD_COMPACT_TEX_H: u32 = 430;
pub const KEYBOARD_FULL_TEX_W: u32 = 1480;
pub const KEYBOARD_FULL_TEX_H: u32 = 430;
pub const NUMPAD_TEX_W: u32 = 300;
pub const NUMPAD_TEX_H: u32 = 380;
pub const METRICS_TEX_W: u32 = 600;
pub const METRICS_TEX_H: u32 = 420;
pub const GLOBAL_SETTINGS_TEX_W: u32 = 620;
pub const GLOBAL_SETTINGS_TEX_H: u32 = 410;
pub const NOTIF_TEX_W: u32 = 500;
pub const NOTIF_TEX_H: u32 = 110;

pub const PANEL_MIN_WIDTH_M: f32 = 0.40;
pub const PANEL_MAX_WIDTH_M: f32 = 8.0;
pub const DEFAULT_PANEL_MIN_WIDTH_M: f32 = 0.80;
pub const DEFAULT_PANEL_MAX_WIDTH_M: f32 = 4.0;

pub fn keyboard_tex_size(mode: KeyboardMode) -> UVec2 {
    match mode {
        KeyboardMode::Compact => UVec2::new(KEYBOARD_COMPACT_TEX_W, KEYBOARD_COMPACT_TEX_H),
        KeyboardMode::FullSize => UVec2::new(KEYBOARD_FULL_TEX_W, KEYBOARD_FULL_TEX_H),
    }
}

/// Texture dimensions for one key surface. The numpad ignores the keyboard mode.
pub fn key_surface_tex_size(surface: KeySurface, mode: KeyboardMode) -> UVec2 {
    match surface {
        KeySurface::Keyboard => keyboard_tex_size(mode),
        KeySurface::Numpad => UVec2::new(NUMPAD_TEX_W, NUMPAD_TEX_H),
    }
}

/// Computes a conservative pixel bounding box `[x, y, width, height]` for a button's UV rect,
/// padded by `pad` pixels for borders/anti-aliasing during incremental dirty-rect updates.
pub fn button_pixel_bbox(rect_uv: [f32; 4], tex_w: u32, tex_h: u32, pad: u32) -> (u32, u32, u32, u32) {
    let x0 = ((rect_uv[0] * tex_w as f32).floor() as i32 - pad as i32).clamp(0, tex_w as i32) as u32;
    let y0 = ((rect_uv[1] * tex_h as f32).floor() as i32 - pad as i32).clamp(0, tex_h as i32) as u32;
    let x1 = ((rect_uv[2] * tex_w as f32).ceil() as i32 + pad as i32).clamp(0, tex_w as i32) as u32;
    let y1 = ((rect_uv[3] * tex_h as f32).ceil() as i32 + pad as i32).clamp(0, tex_h as i32) as u32;
    (x0, y0, x1.saturating_sub(x0), y1.saturating_sub(y0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ButtonStyle {
    Normal,
    Active,
    WarmActive,
    Danger,
    Subtle,
    Slider,
    KeyAlpha,
    KeyMod,
    KeyPrimary,
}

#[derive(Clone, Debug)]
pub struct UiButton<A: Clone> {
    /// Normalized `(u0, v0, u1, v1)` where `(0, 0)` is top-left and `(1, 1)` is bottom-right.
    pub rect_uv: [f32; 4],
    /// Optional second rect for L-shaped keys (e.g. JIS/ISO inverted-L Enter bottom stem).
    pub extra_rect_uv: Option<[f32; 4]>,
    pub label: String,
    pub value_text: Option<String>,
    pub icon: Option<IconKind>,
    pub style: ButtonStyle,
    /// Present for slider widgets (`0.0..=1.0`).
    pub slider_value: Option<f32>,
    pub action: A,
}

impl<A: Clone> UiButton<A> {
    pub fn simple(rect_uv: [f32; 4], label: impl Into<String>, style: ButtonStyle, action: A) -> Self {
        Self {
            rect_uv,
            extra_rect_uv: None,
            label: label.into(),
            value_text: None,
            icon: None,
            style,
            slider_value: None,
            action,
        }
    }

    pub fn icon_btn(
        rect_uv: [f32; 4],
        icon: IconKind,
        style: ButtonStyle,
        action: A,
    ) -> Self {
        Self {
            rect_uv,
            extra_rect_uv: None,
            label: String::new(),
            value_text: None,
            icon: Some(icon),
            style,
            slider_value: None,
            action,
        }
    }

    pub fn contains_uv(&self, uv: Vec2) -> bool {
        let in_rect = |r: [f32; 4]| uv.x >= r[0] && uv.x <= r[2] && uv.y >= r[1] && uv.y <= r[3];
        if in_rect(self.rect_uv) {
            return true;
        }
        if let Some(extra) = self.extra_rect_uv {
            if in_rect(extra) {
                return true;
            }
            // Seamless vertical bridge connecting top wing and bottom stem
            let bridge = [extra[0], self.rect_uv[3], extra[2], extra[1]];
            if in_rect(bridge) {
                return true;
            }
        }
        false
    }

    /// Returns the 1 or 2 tight pixel-clear rects covered by this button without touching notches
    /// belonging to neighboring keys (e.g., `]` next to JIS L-shaped Enter).
    pub fn sub_rects_uv(&self) -> Vec<[f32; 4]> {
        if let Some(extra) = self.extra_rect_uv {
            // Top wing + full-height right stem (union covers the exact L-shape cleanly)
            vec![self.rect_uv, [extra[0], self.rect_uv[1], extra[2], extra[3]]]
        } else {
            vec![self.rect_uv]
        }
    }

    pub fn slider_fraction_from_uv(&self, uv: Vec2) -> f32 {
        slider_fraction_from_rect(self.rect_uv, uv)
    }
}

pub fn slider_fraction_from_rect(rect_uv: [f32; 4], uv: Vec2) -> f32 {
    let pad = (rect_uv[2] - rect_uv[0]) * 0.04;
    let x0 = rect_uv[0] + pad;
    let x1 = (rect_uv[2] - pad).max(x0 + 1e-4);
    ((uv.x - x0) / (x1 - x0)).clamp(0.0, 1.0)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolbarAction {
    OpenSourcePicker(OverlayId),
    ToggleSettings(OverlayId),
    ClosePanel(OverlayId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelSliderKind {
    Size,
    Opacity,
    Brightness,
    Curvature,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SettingsAction {
    TogglePin(OverlayId),
    ToggleMoveLock(OverlayId),
    ToggleCurve(OverlayId),
    ToggleBlockInput(OverlayId),
    SetAnchor(OverlayId, OverlayAnchor),
    DragSlider(OverlayId, PanelSliderKind),
    AdjustScale(OverlayId, ScaleStepDirection),
    RestoreScale(OverlayId),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WristWatchAction {
    AddPanel,
    ShowOverlay,
    ToggleKeyboard,
    ToggleQuickMenu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingsTab {
    General,
    Display,
    Keyboard,
    Alerts,
    Layouts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutSlotFeedback {
    Saved(usize),
    Loaded(usize),
    Cleared(usize),
    Error(usize),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WristMenuAction {
    RecenterWorldPanels,
    ToggleMetrics,
    ToggleGlobalSettings,
    ToggleLayouts,
    CloseAllPanels,
    ToggleMute,
    DragVolume,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MetricsAction {
    CycleRefreshRate,
    TogglePin,
    Close,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GlobalSliderKind {
    PointerSmoothing,
    ScrollSpeed,
    WristScale,
    DefaultWidth,
    KeyboardScale,
    NotificationScale,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GlobalSettingsAction {
    SelectTab(SettingsTab),
    SetDominantHand(DominantHand),
    SetDesktopInputMode(DesktopInputMode),
    SetRightClickMode(RightClickMode),
    SetReducedMotion(bool),
    SetUiHaptics(bool),
    SetUiSounds(bool),
    SetGlanceSensitivity(GlanceSensitivity),
    SetOrientationMode(OrientationMode),
    SetDefaultCurved(bool),
    SetMaxFps(u32),
    ToggleWristPosLocked,
    ResetWristOffset,
    SetWristShowDate(bool),
    SetWristShowSeconds(bool),
    SetKeyboardMode(KeyboardMode),
    SetKeyboardLayout(KeyboardLayout),
    SetKeyboardAutoHide(bool),
    SetAutoRecenterOnShow(bool),
    ToggleKeyboardNow,
    ToggleNumpadNow,
    SetNotificationsEnabled(bool),
    SetNotificationPos(NotifPosition),
    SetLowBatteryWarn(u8),
    SendTestNotification,
    DragSlider(GlobalSliderKind),
    SaveLayoutSlot(usize),
    LoadLayoutSlot(usize),
    ClearLayoutSlot(usize),
    Close,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PickerAction {
    SelectSource(CaptureSourceId),
    Refresh,
    PrevPage,
    NextPage,
    Close,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KeyAction {
    VirtualKey(u16),
    ShortcutCopy,
    ShortcutPaste,
    /// Win+Shift+S (Snipping Tool region capture).
    ShortcutScreenshot,
    ToggleShift,
    ToggleCtrl,
    ToggleAlt,
    /// Sticky Windows key: tap arms it for the next key (Win+X chords); double tap sends a bare
    /// Win press (Start menu); press-and-hold sends a real held-down Win key.
    ToggleWin,
    ToggleNumpad,
    ToggleVoice,
    ToggleMoveLock,
    Close,
}

/// Keyboard actions and numpad actions share one key-surface action model; the numpad simply
/// never builds the keyboard-only variants.
pub type KeyboardAction = KeyAction;
pub type NumpadAction = KeyAction;

pub fn hit_test_buttons<A: Clone>(buttons: &[UiButton<A>], uv: Vec2) -> Option<(usize, A)> {
    buttons
        .iter()
        .enumerate()
        .find(|(_, b)| b.contains_uv(uv))
        .map(|(i, b)| (i, b.action.clone()))
}

fn button_colors(style: ButtonStyle, hovered: bool) -> (Rgba, Option<Rgba>, Rgba) {
    let bg = match (style, hovered) {
        (ButtonStyle::Danger, true) => Rgba::BTN_DANGER_HOVER,
        (ButtonStyle::Danger, false) => Rgba::BTN_DANGER,
        (ButtonStyle::Active, true) => Rgba(54, 82, 130, 248),
        (ButtonStyle::Active, false) => Rgba::BTN_ACTIVE,
        (ButtonStyle::WarmActive, true) => Rgba(92, 68, 30, 248),
        (ButtonStyle::WarmActive, false) => Rgba(74, 54, 24, 242),
        (ButtonStyle::KeyPrimary, true) => Rgba::KEY_PRIMARY_HOVER,
        (ButtonStyle::KeyPrimary, false) => Rgba::KEY_PRIMARY,
        (ButtonStyle::KeyAlpha, false) => Rgba::KEY_ALPHA,
        (ButtonStyle::KeyMod, false) => Rgba::KEY_MOD,
        (_, true) => Rgba::BTN_HOVER,
        (ButtonStyle::Subtle, false) => Rgba::CARD_BG,
        _ => Rgba::BTN_NORMAL,
    };
    let border = if hovered {
        Some(if style == ButtonStyle::Danger {
            Rgba::DANGER_BORDER
        } else {
            Rgba::HOVER_RIM
        })
    } else {
        match style {
            ButtonStyle::Active => Some(Rgba::ACCENT),
            ButtonStyle::WarmActive => Some(Rgba::AMBER),
            ButtonStyle::KeyPrimary => Some(Rgba::KEY_PRIMARY_BORDER),
            ButtonStyle::KeyAlpha | ButtonStyle::KeyMod => Some(Rgba::KEY_RIM),
            _ => None,
        }
    };
    let fg = match style {
        ButtonStyle::Active => Rgba::ACCENT,
        ButtonStyle::WarmActive => Rgba::AMBER,
        ButtonStyle::KeyMod if !hovered => Rgba(198, 206, 220, 255),
        _ => Rgba::TEXT_PRIMARY,
    };
    (bg, border, fg)
}

/// Paints the shared surface-button chrome (hover-aware fill + optional border) and returns the
/// foreground color. Each surface only supplies its corner radius and border weight so the
/// background/border/hover logic lives in one place.
fn paint_button_chrome(
    canvas: &mut UiCanvas,
    rect_px: [f32; 4],
    radius: f32,
    border_width: f32,
    style: ButtonStyle,
    hovered: bool,
) -> Rgba {
    let [x, y, bw, bh] = rect_px;
    let (bg, border, fg) = button_colors(style, hovered);
    canvas.fill_rounded_rect(x, y, bw, bh, radius, bg);
    if let Some(b) = border {
        canvas.stroke_rounded_rect(x, y, bw, bh, radius, border_width, b);
    }
    fg
}

/// Shared slider card chrome: card background plus the hover rim.
fn paint_slider_card(
    canvas: &mut UiCanvas,
    rect_px: [f32; 4],
    radius: f32,
    hovered: bool,
) {
    let [x, y, bw, bh] = rect_px;
    canvas.fill_rounded_rect(x, y, bw, bh, radius, Rgba::CARD_BG);
    if hovered {
        canvas.stroke_rounded_rect(x, y, bw, bh, radius, 1.4, Rgba::HOVER_RIM);
    }
}

// ---------------------------------------------------------------------------
// 1. Whisper-Quiet Panel Control Rail
// ---------------------------------------------------------------------------

pub fn build_toolbar_buttons(
    panel: &OverlayPanelConfig,
    source_title: &str,
    source_tag: &str,
    pinned: bool,
    settings_open: bool,
) -> Vec<UiButton<ToolbarAction>> {
    vec![
        UiButton {
            rect_uv: [0.02, 0.14, 0.72, 0.86],
            extra_rect_uv: None,
            label: source_title.to_owned(),
            value_text: Some(if pinned {
                format!("Pinned  •  {source_tag}")
            } else {
                source_tag.to_owned()
            }),
            icon: Some(IconKind::ChevronDown),
            style: ButtonStyle::Subtle,
            slider_value: None,
            action: ToolbarAction::OpenSourcePicker(panel.id),
        },
        UiButton::icon_btn(
            [0.74, 0.14, 0.855, 0.86],
            IconKind::Gear,
            if settings_open {
                ButtonStyle::Active
            } else {
                ButtonStyle::Normal
            },
            ToolbarAction::ToggleSettings(panel.id),
        ),
        UiButton::icon_btn(
            [0.87, 0.14, 0.98, 0.86],
            IconKind::Close,
            ButtonStyle::Danger,
            ToolbarAction::ClosePanel(panel.id),
        ),
    ]
}

pub fn render_toolbar(
    buttons: &[UiButton<ToolbarAction>],
    hovered_idx: [Option<usize>; 2],
) -> Vec<u8> {
    let mut canvas = UiCanvas::new(TOOLBAR_TEX_W, TOOLBAR_TEX_H);
    let w = TOOLBAR_TEX_W as f32;
    let h = TOOLBAR_TEX_H as f32;

    canvas.fill_rounded_rect(2.0, 2.0, w - 4.0, h - 4.0, 20.0, Rgba::PANEL_BG);
    canvas.stroke_rounded_rect(2.0, 2.0, w - 4.0, h - 4.0, 20.0, 1.2, Rgba::PANEL_BORDER);

    for (idx, btn) in buttons.iter().enumerate() {
        let x = btn.rect_uv[0] * w;
        let y = btn.rect_uv[1] * h;
        let bw = (btn.rect_uv[2] - btn.rect_uv[0]) * w;
        let bh = (btn.rect_uv[3] - btn.rect_uv[1]) * h;
        let hovered = hovered_idx.contains(&Some(idx));
        let fg = paint_button_chrome(&mut canvas, [x, y, bw, bh], 13.0, 1.5, btn.style, hovered);

        if let Some(tag) = &btn.value_text {
            // Left status dot (Amber if pinned, Indigo-Sky otherwise)
            let dot_color = if tag.starts_with("Pinned") {
                Rgba::AMBER
            } else {
                Rgba::ACCENT
            };
            canvas.fill_circle(x + 18.0, y + bh * 0.5, 4.5, dot_color);
            let tw = canvas.measure_text_width_weighted(tag, 14.5, FontWeight::Medium);
            let title_w = (bw - tw - 76.0).max(50.0);
            canvas.draw_text_in_rect(
                &btn.label,
                x + 32.0,
                y,
                title_w,
                bh,
                18.5,
                FontWeight::SemiBold,
                Rgba::TEXT_PRIMARY,
                false,
            );
            canvas.draw_text_in_rect(
                tag,
                x + bw - tw - 36.0,
                y,
                tw + 4.0,
                bh,
                14.5,
                FontWeight::Medium,
                if tag.starts_with("Pinned") { Rgba::AMBER } else { Rgba::TEXT_MUTED },
                false,
            );
            if let Some(icon) = btn.icon {
                canvas.draw_icon(icon, x + bw - 20.0, y + bh * 0.5, 15.0, Rgba::TEXT_MUTED);
            }
        } else if let Some(icon) = btn.icon {
            canvas.draw_icon(icon, x + bw * 0.5, y + bh * 0.5, 21.0, fg);
        }
    }

    canvas.pixels
}

// ---------------------------------------------------------------------------
// 2. Two-Column Optical Slate Panel Inspector
// ---------------------------------------------------------------------------

pub fn build_settings_buttons(
    panel: &OverlayPanelConfig,
    extras: PanelUiExtras,
    scale_state: Option<SourceScaleState>,
) -> Vec<UiButton<SettingsAction>> {
    let is_curved = matches!(panel.shape, OverlayShape::Cylinder { .. });
    let size_frac =
        ((panel.width_meters - PANEL_MIN_WIDTH_M) / (PANEL_MAX_WIDTH_M - PANEL_MIN_WIDTH_M))
            .clamp(0.0, 1.0);
    let opac_frac = ((panel.opacity - 0.25) / 0.75).clamp(0.0, 1.0);
    let bright_frac = ((extras.brightness - 0.4) / 0.6).clamp(0.0, 1.0);
    let curve_frac = match panel.shape {
        OverlayShape::Quad => 0.0,
        OverlayShape::Cylinder { central_angle } => {
            (central_angle / CYLINDER_MAX_ANGLE_RAD).clamp(0.05, 1.0)
        }
    };

    let mut out = Vec::with_capacity(12);

    // Left column top: 2x2 Anchor selector
    let anchors = [
        (OverlayAnchor::World, "World", IconKind::Globe, [0.03, 0.13, 0.21, 0.26]),
        (OverlayAnchor::Head, "HMD", IconKind::Headset, [0.225, 0.13, 0.405, 0.26]),
        (OverlayAnchor::LeftWrist, "Left", IconKind::Hand, [0.03, 0.285, 0.21, 0.415]),
        (OverlayAnchor::RightWrist, "Right", IconKind::Hand, [0.225, 0.285, 0.405, 0.415]),
    ];
    for (anchor, label, icon, rect) in anchors {
        out.push(UiButton {
            rect_uv: rect,
            extra_rect_uv: None,
            label: label.into(),
            value_text: None,
            icon: Some(icon),
            style: if panel.anchor == anchor {
                ButtonStyle::Active
            } else {
                ButtonStyle::Subtle
            },
            slider_value: None,
            action: SettingsAction::SetAnchor(panel.id, anchor),
        });
    }

    // Left column bottom: 4 behavior switches
    let toggles = [
        (
            [0.03, 0.52, 0.405, 0.62],
            "Pin Always",
            if extras.pinned { "ON" } else { "OFF" },
            IconKind::Pin,
            if extras.pinned {
                ButtonStyle::WarmActive
            } else {
                ButtonStyle::Normal
            },
            SettingsAction::TogglePin(panel.id),
        ),
        (
            [0.03, 0.638, 0.405, 0.738],
            "Lock Position",
            if extras.move_locked { "ON" } else { "OFF" },
            if extras.move_locked {
                IconKind::Lock
            } else {
                IconKind::Unlock
            },
            if extras.move_locked {
                ButtonStyle::Active
            } else {
                ButtonStyle::Normal
            },
            SettingsAction::ToggleMoveLock(panel.id),
        ),
        (
            [0.03, 0.756, 0.405, 0.856],
            "Curved Glass",
            if is_curved { "ON" } else { "FLAT" },
            IconKind::Curve,
            if is_curved {
                ButtonStyle::Active
            } else {
                ButtonStyle::Normal
            },
            SettingsAction::ToggleCurve(panel.id),
        ),
        (
            [0.03, 0.874, 0.405, 0.968],
            "View Only",
            if !panel.interactive { "ON" } else { "OFF" },
            IconKind::BlockInput,
            if !panel.interactive {
                ButtonStyle::Active
            } else {
                ButtonStyle::Normal
            },
            SettingsAction::ToggleBlockInput(panel.id),
        ),
    ];
    for (rect, label, state_txt, icon, style, action) in toggles {
        out.push(UiButton {
            rect_uv: rect,
            extra_rect_uv: None,
            label: label.into(),
            value_text: Some(state_txt.into()),
            icon: Some(icon),
            style,
            slider_value: None,
            action,
        });
    }

    // Right column: 4 precision hairline sliders
    let sliders = [
        (
            [0.44, 0.13, 0.97, 0.315],
            "Size",
            format!("{:.2} m", panel.width_meters),
            IconKind::Resize,
            size_frac,
            PanelSliderKind::Size,
        ),
        (
            [0.44, 0.34, 0.97, 0.525],
            "Opacity",
            format!("{}%", (panel.opacity * 100.0).round() as u32),
            IconKind::Droplet,
            opac_frac,
            PanelSliderKind::Opacity,
        ),
        (
            [0.44, 0.55, 0.97, 0.735],
            "Brightness",
            format!("{}%", (extras.brightness * 100.0).round() as u32),
            IconKind::Sun,
            bright_frac,
            PanelSliderKind::Brightness,
        ),
        (
            [0.44, 0.76, 0.97, 0.968],
            "Curvature",
            if is_curved {
                format!("{}%", (curve_frac * 100.0).round() as u32)
            } else {
                "Flat".into()
            },
            IconKind::Curve,
            curve_frac,
            PanelSliderKind::Curvature,
        ),
    ];
    for (rect, label, val_txt, icon, frac, kind) in sliders {
        out.push(UiButton {
            rect_uv: rect,
            extra_rect_uv: None,
            label: label.into(),
            value_text: Some(val_txt),
            icon: Some(icon),
            style: ButtonStyle::Slider,
            slider_value: Some(frac),
            action: SettingsAction::DragSlider(panel.id, kind),
        });
    }

    if let Some(st) = scale_state {
        out.push(UiButton {
            rect_uv: [0.64, 0.025, 0.725, 0.105],
            extra_rect_uv: None,
            label: "−".into(),
            value_text: None,
            icon: None,
            style: if st.can_decrease {
                ButtonStyle::Normal
            } else {
                ButtonStyle::Subtle
            },
            slider_value: None,
            action: SettingsAction::AdjustScale(panel.id, ScaleStepDirection::Decrease),
        });
        out.push(UiButton {
            rect_uv: [0.735, 0.025, 0.875, 0.105],
            extra_rect_uv: None,
            label: format!("{}%", st.scale_percent),
            value_text: None,
            icon: None,
            style: if st.is_modified {
                ButtonStyle::Active
            } else {
                ButtonStyle::Subtle
            },
            slider_value: None,
            action: SettingsAction::RestoreScale(panel.id),
        });
        out.push(UiButton {
            rect_uv: [0.885, 0.025, 0.97, 0.105],
            extra_rect_uv: None,
            label: "+".into(),
            value_text: None,
            icon: None,
            style: if st.can_increase {
                ButtonStyle::Normal
            } else {
                ButtonStyle::Subtle
            },
            slider_value: None,
            action: SettingsAction::AdjustScale(panel.id, ScaleStepDirection::Increase),
        });
    }

    out
}

pub fn render_panel_settings(
    buttons: &[UiButton<SettingsAction>],
    hovered_idx: [Option<usize>; 2],
) -> Vec<u8> {
    let mut canvas = UiCanvas::new(SETTINGS_TEX_W, SETTINGS_TEX_H);
    let w = SETTINGS_TEX_W as f32;
    let h = SETTINGS_TEX_H as f32;

    canvas.fill_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 20.0, Rgba::PANEL_BG);
    canvas.stroke_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 20.0, 1.3, Rgba::PANEL_BORDER);

    // Architectural vertical divider between columns
    canvas.draw_line(0.422 * w, 24.0, 0.422 * w, h - 24.0, 1.2, Rgba::PANEL_BORDER);

    // Quiet uppercase micro-headers
    canvas.draw_text_weighted("ANCHOR", 0.036 * w, 0.055 * h, 160.0, 13.5, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
    canvas.draw_text_weighted("BEHAVIOR", 0.036 * w, 0.455 * h, 160.0, 13.5, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
    canvas.draw_text_weighted("OPTICS & SCALE", 0.448 * w, 0.055 * h, 240.0, 13.5, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);

    for (idx, btn) in buttons.iter().enumerate() {
        let x = btn.rect_uv[0] * w;
        let y = btn.rect_uv[1] * h;
        let bw = (btn.rect_uv[2] - btn.rect_uv[0]) * w;
        let bh = (btn.rect_uv[3] - btn.rect_uv[1]) * h;
        let hovered = hovered_idx.contains(&Some(idx));

        if btn.style == ButtonStyle::Slider {
            paint_slider_card(&mut canvas, [x, y, bw, bh], 12.0, hovered);
            let top_h = bh * 0.48;
            if let Some(icon) = btn.icon {
                canvas.draw_icon(icon, x + 20.0, y + top_h * 0.56, 16.0, Rgba::TEXT_MUTED);
            }
            canvas.draw_text_in_rect(
                &btn.label,
                x + 36.0,
                y + 2.0,
                160.0,
                top_h,
                16.5,
                FontWeight::Medium,
                Rgba::TEXT_PRIMARY,
                false,
            );
            if let Some(val) = &btn.value_text {
                let vw = canvas.measure_text_width_weighted(val, 15.5, FontWeight::SemiBold);
                canvas.draw_text_in_rect(
                    val,
                    x + bw - vw - 14.0,
                    y + 2.0,
                    vw + 4.0,
                    top_h,
                    15.5,
                    FontWeight::SemiBold,
                    Rgba::ACCENT,
                    false,
                );
            }
            canvas.draw_slider(
                x + 6.0,
                y + bh * 0.48,
                bw - 12.0,
                bh * 0.46,
                btn.slider_value.unwrap_or(0.0),
                hovered,
            );
            continue;
        }

        let fg = paint_button_chrome(&mut canvas, [x, y, bw, bh], 10.0, 1.5, btn.style, hovered);

        if let Some(state_txt) = &btn.value_text {
            if let Some(icon) = btn.icon {
                canvas.draw_icon(icon, x + 20.0, y + bh * 0.5, 16.0, fg);
            }
            canvas.draw_text_in_rect(
                &btn.label,
                x + 36.0,
                y,
                bw - 92.0,
                bh,
                16.0,
                FontWeight::Medium,
                Rgba::TEXT_PRIMARY,
                false,
            );
            let sw = canvas.measure_text_width_weighted(state_txt, 13.0, FontWeight::SemiBold);
            canvas.draw_text_in_rect(
                state_txt,
                x + bw - sw - 12.0,
                y,
                sw + 4.0,
                bh,
                13.0,
                FontWeight::SemiBold,
                if matches!(btn.style, ButtonStyle::Active | ButtonStyle::WarmActive) {
                    fg
                } else {
                    Rgba::TEXT_MUTED
                },
                false,
            );
        } else if let Some(icon) = btn.icon {
            canvas.draw_icon(icon, x + 20.0, y + bh * 0.5, 16.0, fg);
            canvas.draw_text_in_rect(
                &btn.label,
                x + 34.0,
                y,
                (bw - 40.0).max(20.0),
                bh,
                16.0,
                if btn.style == ButtonStyle::Active { FontWeight::SemiBold } else { FontWeight::Medium },
                Rgba::TEXT_PRIMARY,
                false,
            );
        } else {
            canvas.draw_text_in_rect(
                &btn.label,
                x + 4.0,
                y,
                (bw - 8.0).max(16.0),
                bh,
                16.5,
                if btn.style == ButtonStyle::Active {
                    FontWeight::SemiBold
                } else {
                    FontWeight::Medium
                },
                if btn.style == ButtonStyle::Subtle {
                    Rgba::TEXT_MUTED
                } else {
                    Rgba::TEXT_PRIMARY
                },
                true,
            );
        }
    }

    canvas.pixels
}

// ---------------------------------------------------------------------------
// 3. Ultra-Compact Single-Pill Wrist Watch (0.112 m x 0.041 m)
// ---------------------------------------------------------------------------

pub fn build_wrist_watch_buttons(
    overlay_visible: bool,
    can_add_panel: bool,
    keyboard_open: bool,
    quick_menu_open: bool,
) -> Vec<UiButton<WristWatchAction>> {
    let primary_btn = if overlay_visible {
        UiButton::icon_btn(
            [0.47, 0.17, 0.625, 0.83],
            IconKind::Plus,
            if can_add_panel {
                ButtonStyle::Normal
            } else {
                ButtonStyle::Subtle
            },
            WristWatchAction::AddPanel,
        )
    } else {
        UiButton::icon_btn(
            [0.47, 0.17, 0.625, 0.83],
            IconKind::Eye,
            ButtonStyle::Active,
            WristWatchAction::ShowOverlay,
        )
    };
    vec![
        primary_btn,
        UiButton::icon_btn(
            [0.642, 0.17, 0.797, 0.83],
            IconKind::Keyboard,
            if keyboard_open {
                ButtonStyle::Active
            } else {
                ButtonStyle::Normal
            },
            WristWatchAction::ToggleKeyboard,
        ),
        UiButton::icon_btn(
            [0.814, 0.17, 0.965, 0.83],
            IconKind::MoreDots,
            if quick_menu_open {
                ButtonStyle::Active
            } else {
                ButtonStyle::Normal
            },
            WristWatchAction::ToggleQuickMenu,
        ),
    ]
}

pub fn render_wrist_watch(
    status: &HostSystemStatus,
    hmd_battery: Option<u8>,
    session_secs: u64,
    show_date: bool,
    show_seconds: bool,
    buttons: &[UiButton<WristWatchAction>],
    hovered_idx: [Option<usize>; 2],
) -> Vec<u8> {
    let mut canvas = UiCanvas::new(WRIST_TEX_W, WRIST_TEX_H);
    let w = WRIST_TEX_W as f32;
    let h = WRIST_TEX_H as f32;

    // Single razor-slim horological obsidian pill
    canvas.fill_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 32.0, Rgba::PANEL_BG);
    canvas.stroke_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 32.0, 1.5, Rgba::PANEL_BORDER);

    // Left: Optional date + Bold HH:MM(:SS) + hairline micro-battery bar & % + subtle session minutes
    let time_str = if show_seconds {
        if status.local_time_hhmmss.is_empty() {
            "--:--:--"
        } else {
            &status.local_time_hhmmss
        }
    } else if status.local_time_hhmm.is_empty() {
        "--:--"
    } else {
        &status.local_time_hhmm
    };

    let gy = if show_date {
        let date_str = if status.local_date.is_empty() {
            "--/-- ---"
        } else {
            &status.local_date
        };
        canvas.draw_text_in_rect(
            date_str,
            24.0,
            15.0,
            158.0,
            20.0,
            15.0,
            FontWeight::Medium,
            Rgba::TEXT_MUTED,
            false,
        );
        if show_seconds {
            canvas.draw_text_in_rect(
                time_str,
                22.0,
                40.0,
                160.0,
                46.0,
                32.0,
                FontWeight::SemiBold,
                Rgba::TEXT_PRIMARY,
                false,
            );
        } else {
            canvas.draw_text_in_rect(
                time_str,
                24.0,
                37.0,
                158.0,
                50.0,
                40.0,
                FontWeight::SemiBold,
                Rgba::TEXT_PRIMARY,
                false,
            );
        }
        110.0
    } else {
        if show_seconds {
            canvas.draw_text_in_rect(
                time_str,
                22.0,
                24.0,
                160.0,
                54.0,
                33.0,
                FontWeight::SemiBold,
                Rgba::TEXT_PRIMARY,
                false,
            );
        } else {
            canvas.draw_text_weighted(
                time_str,
                24.0,
                22.0,
                160.0,
                44.0,
                FontWeight::SemiBold,
                Rgba::TEXT_PRIMARY,
                false,
            );
        }
        104.0
    };

    let hmd_pct = hmd_battery.unwrap_or(0);
    let bat_col = if hmd_pct >= 45 {
        Rgba::MINT
    } else if hmd_pct >= 20 {
        Rgba::AMBER
    } else {
        Rgba::DANGER_BORDER
    };
    // Tiny inline micro-gauge (38 x 8 px)
    let gx = 26.0;
    canvas.fill_rounded_rect(gx, gy, 38.0, 8.0, 4.0, Rgba::SLIDER_TRACK);
    let fill = (38.0 * (hmd_pct as f32 / 100.0)).max(5.0);
    canvas.fill_rounded_rect(gx, gy, fill, 8.0, 4.0, bat_col);

    let mins = session_secs / 60;
    let sub_line = match hmd_battery {
        Some(p) => format!("{p}%  •  {mins}m"),
        None => format!("--%  •  {mins}m"),
    };
    canvas.draw_text_in_rect(&sub_line, 72.0, gy - 6.0, 118.0, 20.0, 16.5, FontWeight::Medium, Rgba::TEXT_MUTED, false);

    // Subtle vertical divider before action cluster
    canvas.draw_line(0.445 * w, 24.0, 0.445 * w, h - 24.0, 1.2, Rgba::PANEL_BORDER);

    for (idx, btn) in buttons.iter().enumerate() {
        let x = btn.rect_uv[0] * w;
        let y = btn.rect_uv[1] * h;
        let bw = (btn.rect_uv[2] - btn.rect_uv[0]) * w;
        let bh = (btn.rect_uv[3] - btn.rect_uv[1]) * h;
        let hovered = hovered_idx.contains(&Some(idx));
        let fg = paint_button_chrome(&mut canvas, [x, y, bw, bh], 20.0, 1.6, btn.style, hovered);
        if let Some(icon) = btn.icon {
            canvas.draw_icon(icon, x + bw * 0.5, y + bh * 0.5, 24.0, fg);
        }
    }

    canvas.pixels
}

// ---------------------------------------------------------------------------
// 4. Origin-Aware Wrist Quick Menu Popover (opens above watch on `...`)
// ---------------------------------------------------------------------------

pub fn build_wrist_menu_buttons(
    muted: bool,
    master_volume: f32,
    metrics_open: bool,
    global_settings_open: bool,
    layouts_open: bool,
) -> Vec<UiButton<WristMenuAction>> {
    vec![
        // Row 1: 5 quick actions
        UiButton {
            rect_uv: [0.030, 0.08, 0.206, 0.48],
            extra_rect_uv: None,
            label: "Center".into(),
            value_text: None,
            icon: Some(IconKind::Recenter),
            style: ButtonStyle::Normal,
            slider_value: None,
            action: WristMenuAction::RecenterWorldPanels,
        },
        UiButton {
            rect_uv: [0.221, 0.08, 0.397, 0.48],
            extra_rect_uv: None,
            label: "Stats".into(),
            value_text: None,
            icon: Some(IconKind::Chart),
            style: if metrics_open {
                ButtonStyle::Active
            } else {
                ButtonStyle::Normal
            },
            slider_value: None,
            action: WristMenuAction::ToggleMetrics,
        },
        UiButton {
            rect_uv: [0.412, 0.08, 0.588, 0.48],
            extra_rect_uv: None,
            label: "Prefs".into(),
            value_text: None,
            icon: Some(IconKind::Gear),
            style: if global_settings_open {
                ButtonStyle::Active
            } else {
                ButtonStyle::Normal
            },
            slider_value: None,
            action: WristMenuAction::ToggleGlobalSettings,
        },
        UiButton {
            rect_uv: [0.603, 0.08, 0.779, 0.48],
            extra_rect_uv: None,
            label: "Layouts".into(),
            value_text: None,
            icon: Some(IconKind::Save),
            style: if layouts_open {
                ButtonStyle::Active
            } else {
                ButtonStyle::Normal
            },
            slider_value: None,
            action: WristMenuAction::ToggleLayouts,
        },
        UiButton {
            rect_uv: [0.794, 0.08, 0.970, 0.48],
            extra_rect_uv: None,
            label: "Clear".into(),
            value_text: None,
            icon: Some(IconKind::Trash),
            style: ButtonStyle::Danger,
            slider_value: None,
            action: WristMenuAction::CloseAllPanels,
        },
        // Row 2: Mute + precision volume slider
        UiButton::icon_btn(
            [0.030, 0.56, 0.165, 0.92],
            if muted {
                IconKind::AudioMuted
            } else {
                IconKind::Audio
            },
            if muted {
                ButtonStyle::Danger
            } else {
                ButtonStyle::Normal
            },
            WristMenuAction::ToggleMute,
        ),
        UiButton {
            rect_uv: [0.182, 0.56, 0.970, 0.92],
            extra_rect_uv: None,
            label: "Volume".into(),
            value_text: Some(if muted {
                "Muted".into()
            } else {
                format!("{}%", (master_volume * 100.0).round() as u32)
            }),
            icon: None,
            style: ButtonStyle::Slider,
            slider_value: Some(if muted { 0.0 } else { master_volume }),
            action: WristMenuAction::DragVolume,
        },
    ]
}

pub fn render_wrist_menu(
    buttons: &[UiButton<WristMenuAction>],
    hovered_idx: [Option<usize>; 2],
) -> Vec<u8> {
    let mut canvas = UiCanvas::new(WRIST_MENU_TEX_W, WRIST_MENU_TEX_H);
    let w = WRIST_MENU_TEX_W as f32;
    let h = WRIST_MENU_TEX_H as f32;

    canvas.fill_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 20.0, Rgba::PANEL_BG);
    canvas.stroke_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 20.0, 1.3, Rgba::PANEL_BORDER);

    for (idx, btn) in buttons.iter().enumerate() {
        let x = btn.rect_uv[0] * w;
        let y = btn.rect_uv[1] * h;
        let bw = (btn.rect_uv[2] - btn.rect_uv[0]) * w;
        let bh = (btn.rect_uv[3] - btn.rect_uv[1]) * h;
        let hovered = hovered_idx.contains(&Some(idx));

        if btn.style == ButtonStyle::Slider {
            paint_slider_card(&mut canvas, [x, y, bw, bh], 12.0, hovered);
            let top_h = bh * 0.46;
            canvas.draw_text_in_rect(&btn.label, x + 14.0, y + 2.0, 120.0, top_h, 15.0, FontWeight::Medium, Rgba::TEXT_MUTED, false);
            if let Some(val) = &btn.value_text {
                let vw = canvas.measure_text_width_weighted(val, 15.0, FontWeight::SemiBold);
                canvas.draw_text_in_rect(val, x + bw - vw - 14.0, y + 2.0, vw + 4.0, top_h, 15.0, FontWeight::SemiBold, Rgba::ACCENT, false);
            }
            canvas.draw_slider(
                x + 6.0,
                y + bh * 0.44,
                bw - 12.0,
                bh * 0.50,
                btn.slider_value.unwrap_or(0.0),
                hovered,
            );
            continue;
        }

        let fg = paint_button_chrome(&mut canvas, [x, y, bw, bh], 12.0, 1.5, btn.style, hovered);

        if let Some(icon) = btn.icon {
            if btn.label.is_empty() {
                canvas.draw_icon(icon, x + bw * 0.5, y + bh * 0.5, 22.0, fg);
            } else {
                canvas.draw_icon(icon, x + bw * 0.5, y + bh * 0.36, 20.0, fg);
                canvas.draw_text_in_rect(
                    &btn.label,
                    x + 4.0,
                    y + bh * 0.56,
                    bw - 8.0,
                    bh * 0.40,
                    14.5,
                    FontWeight::Medium,
                    Rgba::TEXT_PRIMARY,
                    true,
                );
            }
        }
    }

    canvas.pixels
}

// ---------------------------------------------------------------------------
// 5. Source Picker Popover (Monitors + WGC Windows)
// ---------------------------------------------------------------------------

const SOURCES_PER_PAGE: usize = 6;

pub fn build_picker_buttons(
    sources: &[CaptureSourceInfo],
    page: usize,
) -> Vec<UiButton<PickerAction>> {
    let mut buttons = vec![
        UiButton::simple([0.62, 0.045, 0.81, 0.135], "Refresh", ButtonStyle::Normal, PickerAction::Refresh),
        UiButton::icon_btn([0.83, 0.045, 0.96, 0.135], IconKind::Close, ButtonStyle::Danger, PickerAction::Close),
    ];

    let start = page * SOURCES_PER_PAGE;
    for (row, src) in sources.iter().skip(start).take(SOURCES_PER_PAGE).enumerate() {
        let y0 = 0.175 + row as f32 * 0.112;
        let y1 = y0 + 0.095;
        let (icon, tag) = match src.kind {
            alvr_overlay_protocol::CaptureSourceKind::Monitor => (
                IconKind::Monitor,
                format!(
                    "{}×{}{}",
                    src.resolution.x,
                    src.resolution.y,
                    if src.is_primary { "  Primary" } else { "" }
                ),
            ),
            alvr_overlay_protocol::CaptureSourceKind::Window => (
                IconKind::Window,
                format!("Window  {}×{}", src.resolution.x, src.resolution.y),
            ),
        };
        buttons.push(UiButton {
            rect_uv: [0.04, y0, 0.96, y1],
            extra_rect_uv: None,
            label: src.title.clone(),
            value_text: Some(tag),
            icon: Some(icon),
            style: ButtonStyle::Normal,
            slider_value: None,
            action: PickerAction::SelectSource(src.id.clone()),
        });
    }

    if page > 0 {
        buttons.push(UiButton::simple(
            [0.04, 0.875, 0.30, 0.955],
            "Prev",
            ButtonStyle::Subtle,
            PickerAction::PrevPage,
        ));
    }
    if start + SOURCES_PER_PAGE < sources.len() {
        buttons.push(UiButton::simple(
            [0.70, 0.875, 0.96, 0.955],
            "Next",
            ButtonStyle::Subtle,
            PickerAction::NextPage,
        ));
    }

    buttons
}

pub fn render_source_picker(
    title: &str,
    buttons: &[UiButton<PickerAction>],
    hovered_idx: [Option<usize>; 2],
) -> Vec<u8> {
    let mut canvas = UiCanvas::new(PICKER_TEX_W, PICKER_TEX_H);
    let w = PICKER_TEX_W as f32;
    let h = PICKER_TEX_H as f32;

    canvas.fill_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 20.0, Rgba::PANEL_BG);
    canvas.stroke_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 20.0, 1.3, Rgba::PANEL_BORDER);
    canvas.draw_text_in_rect(title, 26.0, 0.045 * h, 330.0, 0.090 * h, 20.5, FontWeight::SemiBold, Rgba::TEXT_PRIMARY, false);

    for (idx, btn) in buttons.iter().enumerate() {
        let x = btn.rect_uv[0] * w;
        let y = btn.rect_uv[1] * h;
        let bw = (btn.rect_uv[2] - btn.rect_uv[0]) * w;
        let bh = (btn.rect_uv[3] - btn.rect_uv[1]) * h;
        let hovered = hovered_idx.contains(&Some(idx));
        let fg = paint_button_chrome(&mut canvas, [x, y, bw, bh], 11.0, 1.5, btn.style, hovered);

        if let Some(tag) = &btn.value_text {
            if let Some(icon) = btn.icon {
                canvas.draw_icon(icon, x + 24.0, y + bh * 0.5, 20.0, Rgba::ACCENT);
            }
            let tw = canvas.measure_text_width_weighted(tag, 14.0, FontWeight::Regular);
            let title_w = (bw - tw - 72.0).max(80.0);
            canvas.draw_text_in_rect(&btn.label, x + 46.0, y, title_w, bh, 17.5, FontWeight::Medium, Rgba::TEXT_PRIMARY, false);
            canvas.draw_text_in_rect(tag, x + bw - tw - 14.0, y, tw + 4.0, bh, 14.0, FontWeight::Regular, Rgba::TEXT_MUTED, false);
        } else if let Some(icon) = btn.icon {
            canvas.draw_icon(icon, x + bw * 0.5, y + bh * 0.5, 19.0, fg);
        } else {
            canvas.draw_text_in_rect(
                &btn.label,
                x + 6.0,
                y,
                bw - 12.0,
                bh,
                16.5,
                FontWeight::Medium,
                Rgba::TEXT_PRIMARY,
                true,
            );
        }
    }

    canvas.pixels
}

// ---------------------------------------------------------------------------
// 6. Optical Slate Virtual Keyboard (Compact 75% & Full-Size 100%, ANSI & JIS)
// ---------------------------------------------------------------------------

struct KeySpec {
    col_u: f32,
    row: usize,
    w_u: f32,
    h_rows: usize,
    /// Optional bottom-stem `(col_u, row, w_u)` for a single inverted-L JIS/ISO Enter key.
    l_stem: Option<(f32, usize, f32)>,
    label: &'static str,
    shift_label: Option<&'static str>,
    icon: Option<IconKind>,
    is_alpha: bool,
    action: KeyboardAction,
}

impl KeySpec {
    const fn alpha(col_u: f32, row: usize, w_u: f32, label: &'static str, vk: u16) -> Self {
        Self {
            col_u,
            row,
            w_u,
            h_rows: 1,
            l_stem: None,
            label,
            shift_label: None,
            icon: None,
            is_alpha: true,
            action: KeyboardAction::VirtualKey(vk),
        }
    }

    const fn mod_key(col_u: f32, row: usize, w_u: f32, label: &'static str, vk: u16) -> Self {
        Self {
            col_u,
            row,
            w_u,
            h_rows: 1,
            l_stem: None,
            label,
            shift_label: None,
            icon: None,
            is_alpha: false,
            action: KeyboardAction::VirtualKey(vk),
        }
    }

    const fn icon_key(col_u: f32, row: usize, w_u: f32, icon: IconKind, vk: u16) -> Self {
        Self {
            col_u,
            row,
            w_u,
            h_rows: 1,
            l_stem: None,
            label: "",
            shift_label: None,
            icon: Some(icon),
            is_alpha: false,
            action: KeyboardAction::VirtualKey(vk),
        }
    }

    const fn icon_label_key(
        col_u: f32,
        row: usize,
        w_u: f32,
        icon: IconKind,
        label: &'static str,
        vk: u16,
    ) -> Self {
        Self {
            col_u,
            row,
            w_u,
            h_rows: 1,
            l_stem: None,
            label,
            shift_label: None,
            icon: Some(icon),
            is_alpha: false,
            action: KeyboardAction::VirtualKey(vk),
        }
    }

    const fn sym(
        col_u: f32,
        row: usize,
        w_u: f32,
        label: &'static str,
        shift_label: &'static str,
        vk: u16,
    ) -> Self {
        Self {
            col_u,
            row,
            w_u,
            h_rows: 1,
            l_stem: None,
            label,
            shift_label: Some(shift_label),
            icon: None,
            is_alpha: true,
            action: KeyboardAction::VirtualKey(vk),
        }
    }

    const fn tall(
        col_u: f32,
        row: usize,
        w_u: f32,
        h_rows: usize,
        label: &'static str,
        icon: Option<IconKind>,
        vk: u16,
    ) -> Self {
        Self {
            col_u,
            row,
            w_u,
            h_rows,
            l_stem: None,
            label,
            shift_label: None,
            icon,
            is_alpha: false,
            action: KeyboardAction::VirtualKey(vk),
        }
    }

    const fn jis_enter(top_col_u: f32, top_w_u: f32, bot_col_u: f32, bot_w_u: f32) -> Self {
        Self {
            col_u: top_col_u,
            row: 2,
            w_u: top_w_u,
            h_rows: 1,
            l_stem: Some((bot_col_u, 3, bot_w_u)),
            label: "",
            shift_label: None,
            icon: Some(IconKind::CornerDownLeft),
            is_alpha: false,
            action: KeyboardAction::VirtualKey(0x0D),
        }
    }

    const fn act(
        col_u: f32,
        row: usize,
        w_u: f32,
        label: &'static str,
        icon: Option<IconKind>,
        action: KeyboardAction,
    ) -> Self {
        Self {
            col_u,
            row,
            w_u,
            h_rows: 1,
            l_stem: None,
            label,
            shift_label: None,
            icon,
            is_alpha: false,
            action,
        }
    }
}

fn push_alpha_row(out: &mut Vec<KeySpec>, start_col: f32, row: usize, letters: &[u8]) {
    const LABELS: [&str; 26] = [
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R",
        "S", "T", "U", "V", "W", "X", "Y", "Z",
    ];
    for (i, &ch) in letters.iter().enumerate() {
        let idx = (ch - b'A') as usize;
        out.push(KeySpec::alpha(start_col + i as f32, row, 1.0, LABELS[idx], ch as u16));
    }
}

fn push_number_keys(out: &mut Vec<KeySpec>, start_col: f32, row: usize, layout: KeyboardLayout) {
    let specs: [(&str, &str, u16); 10] = match layout {
        KeyboardLayout::Ansi => [
            ("1", "!", b'1' as u16),
            ("2", "@", b'2' as u16),
            ("3", "#", b'3' as u16),
            ("4", "$", b'4' as u16),
            ("5", "%", b'5' as u16),
            ("6", "^", b'6' as u16),
            ("7", "&", b'7' as u16),
            ("8", "*", b'8' as u16),
            ("9", "(", b'9' as u16),
            ("0", ")", b'0' as u16),
        ],
        KeyboardLayout::Jis => [
            ("1", "!", b'1' as u16),
            ("2", "\"", b'2' as u16),
            ("3", "#", b'3' as u16),
            ("4", "$", b'4' as u16),
            ("5", "%", b'5' as u16),
            ("6", "&", b'6' as u16),
            ("7", "'", b'7' as u16),
            ("8", "(", b'8' as u16),
            ("9", ")", b'9' as u16),
            ("0", "0", b'0' as u16),
        ],
    };
    for (i, (l, sl, vk)) in specs.into_iter().enumerate() {
        out.push(KeySpec::sym(start_col + i as f32, row, 1.0, l, sl, vk));
    }
}

fn push_f_keys(out: &mut Vec<KeySpec>, start_col: f32, row: usize, grouped: bool) {
    const F_LABELS: [&str; 12] = [
        "F1", "F2", "F3", "F4", "F5", "F6", "F7", "F8", "F9", "F10", "F11", "F12",
    ];
    for i in 0..12 {
        let group_gap = if grouped { (i / 4) as f32 * 0.5 } else { 0.0 };
        out.push(KeySpec::mod_key(
            start_col + i as f32 + group_gap,
            row,
            1.0,
            F_LABELS[i],
            0x70 + i as u16,
        ));
    }
}

/// Main alphanumeric block rows 1-3, shared by the compact and full-size keyboards. The compact
/// keyboard adds one navigation key at column 15 of each row; the full-size keyboard leaves that
/// column free (navigation lives in its dedicated cluster).
fn push_main_rows(
    keys: &mut Vec<KeySpec>,
    layout: KeyboardLayout,
    mut row_extras: [Option<KeySpec>; 3],
) {

    match layout {
        KeyboardLayout::Ansi => {
            keys.push(KeySpec::sym(0.0, 1, 1.0, "`", "~", 0xC0));
            push_number_keys(keys, 1.0, 1, layout);
            keys.push(KeySpec::sym(11.0, 1, 1.0, "-", "_", 0xBD));
            keys.push(KeySpec::sym(12.0, 1, 1.0, "=", "+", 0xBB));
            keys.push(KeySpec::icon_key(13.0, 1, 2.0, IconKind::Backspace, 0x08));
            if let Some(extra) = row_extras[0].take() {
                keys.push(extra);
            }

            keys.push(KeySpec::mod_key(0.0, 2, 1.5, "Tab", 0x09));
            push_alpha_row(keys, 1.5, 2, b"QWERTYUIOP");
            keys.push(KeySpec::sym(11.5, 2, 1.0, "[", "{", 0xDB));
            keys.push(KeySpec::sym(12.5, 2, 1.0, "]", "}", 0xDD));
            keys.push(KeySpec::sym(13.5, 2, 1.5, "\\", "|", 0xDC));
            if let Some(extra) = row_extras[1].take() {
                keys.push(extra);
            }

            keys.push(KeySpec::mod_key(0.0, 3, 1.75, "Caps", 0x14));
            push_alpha_row(keys, 1.75, 3, b"ASDFGHJKL");
            keys.push(KeySpec::sym(10.75, 3, 1.0, ";", ":", 0xBA));
            keys.push(KeySpec::sym(11.75, 3, 1.0, "'", "\"", 0xDE));
            keys.push(KeySpec::icon_label_key(
                12.75,
                3,
                2.25,
                IconKind::CornerDownLeft,
                "Enter",
                0x0D,
            ));
            if let Some(extra) = row_extras[2].take() {
                keys.push(extra);
            }
        }
        KeyboardLayout::Jis => {
            keys.push(KeySpec::mod_key(0.0, 1, 1.0, "半/全", 0xF3));
            push_number_keys(keys, 1.0, 1, layout);
            keys.push(KeySpec::sym(11.0, 1, 1.0, "-", "=", 0xBD));
            keys.push(KeySpec::sym(12.0, 1, 1.0, "^", "~", 0xDE));
            keys.push(KeySpec::sym(13.0, 1, 1.0, "¥", "|", 0xDC));
            keys.push(KeySpec::icon_key(14.0, 1, 1.0, IconKind::Backspace, 0x08));
            if let Some(extra) = row_extras[0].take() {
                keys.push(extra);
            }

            keys.push(KeySpec::mod_key(0.0, 2, 1.5, "Tab", 0x09));
            push_alpha_row(keys, 1.5, 2, b"QWERTYUIOP");
            keys.push(KeySpec::sym(11.5, 2, 1.0, "@", "`", 0xC0));
            keys.push(KeySpec::sym(12.5, 2, 1.0, "[", "{", 0xDB));
            // Single inverted-L JIS Enter spanning Row 2 (13.5..15.0) and Row 3 (13.75..15.0)
            keys.push(KeySpec::jis_enter(13.5, 1.5, 13.75, 1.25));
            if let Some(extra) = row_extras[1].take() {
                keys.push(extra);
            }

            keys.push(KeySpec::mod_key(0.0, 3, 1.75, "英数", 0xF0));
            push_alpha_row(keys, 1.75, 3, b"ASDFGHJKL");
            keys.push(KeySpec::sym(10.75, 3, 1.0, ";", "+", 0xBB));
            keys.push(KeySpec::sym(11.75, 3, 1.0, ":", "*", 0xBA));
            keys.push(KeySpec::sym(12.75, 3, 1.0, "]", "}", 0xDD));
            if let Some(extra) = row_extras[2].take() {
                keys.push(extra);
            }
        }
    }
}

fn push_ansi_fourth_row(keys: &mut Vec<KeySpec>, full: bool) {
    keys.push(KeySpec::act(
        0.0,
        4,
        2.25,
        "Shift",
        Some(IconKind::Shift),
        KeyboardAction::ToggleShift,
    ));
    push_alpha_row(keys, 2.25, 4, b"ZXCVBNM");
    keys.push(KeySpec::sym(9.25, 4, 1.0, ",", "<", 0xBC));
    keys.push(KeySpec::sym(10.25, 4, 1.0, ".", ">", 0xBE));
    keys.push(KeySpec::sym(11.25, 4, 1.0, "/", "?", 0xBF));
    keys.push(KeySpec::act(
        12.25,
        4,
        if full { 2.75 } else { 1.75 },
        "Shift",
        Some(IconKind::Shift),
        KeyboardAction::ToggleShift,
    ));
    if !full {
        keys.push(KeySpec::icon_key(14.0, 4, 1.0, IconKind::ArrowUp, 0x26));
        keys.push(KeySpec::mod_key(15.0, 4, 1.0, "End", 0x23));
    }
}

fn push_ansi_fifth_row(keys: &mut Vec<KeySpec>, full: bool) {
    keys.push(KeySpec::act(0.0, 5, 1.25, "Ctrl", None, KeyboardAction::ToggleCtrl));
    keys.push(KeySpec::act(1.25, 5, 1.25, "Win", None, KeyboardAction::ToggleWin));
    keys.push(KeySpec::act(2.5, 5, 1.25, "Alt", None, KeyboardAction::ToggleAlt));
    keys.push(KeySpec::alpha(3.75, 5, 6.25, "Space", 0x20));
    if full {
        keys.push(KeySpec::act(10.0, 5, 1.25, "Alt", None, KeyboardAction::ToggleAlt));
        keys.push(KeySpec::act(11.25, 5, 1.25, "Win", None, KeyboardAction::ToggleWin));
        keys.push(KeySpec::mod_key(12.5, 5, 1.25, "Menu", 0x5D));
        keys.push(KeySpec::act(13.75, 5, 1.25, "Ctrl", None, KeyboardAction::ToggleCtrl));
    } else {
        keys.push(KeySpec::act(10.0, 5, 1.0, "Alt", None, KeyboardAction::ToggleAlt));
        keys.push(KeySpec::mod_key(11.0, 5, 1.0, "Menu", 0x5D));
        keys.push(KeySpec::act(12.0, 5, 1.0, "Ctrl", None, KeyboardAction::ToggleCtrl));
        keys.push(KeySpec::icon_key(13.0, 5, 1.0, IconKind::ArrowLeft, 0x25));
        keys.push(KeySpec::icon_key(14.0, 5, 1.0, IconKind::ArrowDown, 0x28));
        keys.push(KeySpec::icon_key(15.0, 5, 1.0, IconKind::ArrowRight, 0x27));
    }
}

fn push_jis_fourth_row(keys: &mut Vec<KeySpec>, full: bool) {
    let (left_w, shift_w, shift_label) = if full {
        (2.25, 1.75, "Shift")
    } else {
        (1.75, 1.25, "")
    };
    keys.push(KeySpec::act(
        0.0,
        4,
        left_w,
        "Shift",
        Some(IconKind::Shift),
        KeyboardAction::ToggleShift,
    ));
    push_alpha_row(keys, left_w, 4, b"ZXCVBNM");
    keys.push(KeySpec::sym(left_w + 7.0, 4, 1.0, ",", "<", 0xBC));
    keys.push(KeySpec::sym(left_w + 8.0, 4, 1.0, ".", ">", 0xBE));
    keys.push(KeySpec::sym(left_w + 9.0, 4, 1.0, "/", "?", 0xBF));
    keys.push(KeySpec::sym(left_w + 10.0, 4, 1.0, "\\", "_", 0xE2));
    keys.push(KeySpec::act(
        left_w + 11.0,
        4,
        shift_w,
        shift_label,
        Some(IconKind::Shift),
        KeyboardAction::ToggleShift,
    ));
    if !full {
        keys.push(KeySpec::icon_key(14.0, 4, 1.0, IconKind::ArrowUp, 0x26));
        keys.push(KeySpec::mod_key(15.0, 4, 1.0, "End", 0x23));
    }
}

fn push_jis_fifth_row(keys: &mut Vec<KeySpec>, full: bool) {
    keys.push(KeySpec::act(0.0, 5, 1.25, "Ctrl", None, KeyboardAction::ToggleCtrl));
    if full {
        keys.push(KeySpec::act(1.25, 5, 1.25, "Win", None, KeyboardAction::ToggleWin));
        keys.push(KeySpec::act(2.5, 5, 1.25, "Alt", None, KeyboardAction::ToggleAlt));
        keys.push(KeySpec::mod_key(3.75, 5, 1.25, "無変換", 0x1D));
        keys.push(KeySpec::alpha(5.0, 5, 4.25, "Space", 0x20));
        keys.push(KeySpec::mod_key(9.25, 5, 1.25, "変換", 0x1C));
        keys.push(KeySpec::mod_key(10.5, 5, 1.25, "かな", 0xF2));
        keys.push(KeySpec::act(11.75, 5, 1.0, "Alt", None, KeyboardAction::ToggleAlt));
        keys.push(KeySpec::mod_key(12.75, 5, 1.0, "Menu", 0x5D));
        keys.push(KeySpec::act(13.75, 5, 1.25, "Ctrl", None, KeyboardAction::ToggleCtrl));
    } else {
        keys.push(KeySpec::act(1.25, 5, 1.0, "Win", None, KeyboardAction::ToggleWin));
        keys.push(KeySpec::act(2.25, 5, 1.0, "Alt", None, KeyboardAction::ToggleAlt));
        keys.push(KeySpec::mod_key(3.25, 5, 1.25, "無変換", 0x1D));
        keys.push(KeySpec::alpha(4.5, 5, 4.0, "Space", 0x20));
        keys.push(KeySpec::mod_key(8.5, 5, 1.25, "変換", 0x1C));
        keys.push(KeySpec::mod_key(9.75, 5, 1.25, "かな", 0xF2));
        keys.push(KeySpec::act(11.0, 5, 1.0, "Alt", None, KeyboardAction::ToggleAlt));
        keys.push(KeySpec::act(12.0, 5, 1.0, "Ctrl", None, KeyboardAction::ToggleCtrl));
        keys.push(KeySpec::icon_key(13.0, 5, 1.0, IconKind::ArrowLeft, 0x25));
        keys.push(KeySpec::icon_key(14.0, 5, 1.0, IconKind::ArrowDown, 0x28));
        keys.push(KeySpec::icon_key(15.0, 5, 1.0, IconKind::ArrowRight, 0x27));
    }
}

fn build_compact_specs(layout: KeyboardLayout) -> (f32, Vec<KeySpec>) {
    let mut keys = Vec::with_capacity(88);

    // Row 0 (16.0u): Esc, F1..F12, PrtSc, Ins (above Backspace), Del (far right)
    keys.push(KeySpec::mod_key(0.0, 0, 1.0, "Esc", 0x1B));
    push_f_keys(&mut keys, 1.0, 0, false);
    keys.push(KeySpec::mod_key(13.0, 0, 1.0, "PrtSc", 0x2C));
    keys.push(KeySpec::mod_key(14.0, 0, 1.0, "Ins", 0x2D));
    keys.push(KeySpec::mod_key(15.0, 0, 1.0, "Del", 0x2E));

    push_main_rows(
        &mut keys,
        layout,
        [
            Some(KeySpec::mod_key(15.0, 1, 1.0, "PgUp", 0x21)),
            Some(KeySpec::mod_key(15.0, 2, 1.0, "PgDn", 0x22)),
            Some(KeySpec::mod_key(15.0, 3, 1.0, "Home", 0x24)),
        ],
    );

    match layout {
        KeyboardLayout::Ansi => {
            push_ansi_fourth_row(&mut keys, false);
            push_ansi_fifth_row(&mut keys, false);
        }
        KeyboardLayout::Jis => {
            push_jis_fourth_row(&mut keys, false);
            push_jis_fifth_row(&mut keys, false);
        }
    }

    (16.0, keys)
}

fn build_full_size_specs(layout: KeyboardLayout) -> (f32, Vec<KeySpec>) {
    let mut keys = Vec::with_capacity(116);

    // Main block (0.0..15.0u)
    keys.push(KeySpec::mod_key(0.0, 0, 1.5, "Esc", 0x1B));
    push_f_keys(&mut keys, 2.0, 0, true);

    push_main_rows(&mut keys, layout, [None, None, None]);

    match layout {
        KeyboardLayout::Ansi => {
            push_ansi_fourth_row(&mut keys, true);
            push_ansi_fifth_row(&mut keys, true);
        }
        KeyboardLayout::Jis => {
            push_jis_fourth_row(&mut keys, true);
            push_jis_fifth_row(&mut keys, true);
        }
    }

    // Dedicated Navigation / Arrow cluster (15.4..18.4u)
    let nav_x = 15.4;
    keys.push(KeySpec::mod_key(nav_x, 0, 1.0, "PrtSc", 0x2C));
    keys.push(KeySpec::mod_key(nav_x + 1.0, 0, 1.0, "ScrLk", 0x91));
    keys.push(KeySpec::mod_key(nav_x + 2.0, 0, 1.0, "Pause", 0x13));

    keys.push(KeySpec::mod_key(nav_x, 1, 1.0, "Ins", 0x2D));
    keys.push(KeySpec::mod_key(nav_x + 1.0, 1, 1.0, "Home", 0x24));
    keys.push(KeySpec::mod_key(nav_x + 2.0, 1, 1.0, "PgUp", 0x21));

    keys.push(KeySpec::mod_key(nav_x, 2, 1.0, "Del", 0x2E));
    keys.push(KeySpec::mod_key(nav_x + 1.0, 2, 1.0, "End", 0x23));
    keys.push(KeySpec::mod_key(nav_x + 2.0, 2, 1.0, "PgDn", 0x22));

    keys.push(KeySpec::icon_key(nav_x + 1.0, 4, 1.0, IconKind::ArrowUp, 0x26));
    keys.push(KeySpec::icon_key(nav_x, 5, 1.0, IconKind::ArrowLeft, 0x25));
    keys.push(KeySpec::icon_key(nav_x + 1.0, 5, 1.0, IconKind::ArrowDown, 0x28));
    keys.push(KeySpec::icon_key(nav_x + 2.0, 5, 1.0, IconKind::ArrowRight, 0x27));

    // Integrated Numpad (18.8..22.8u)
    let np_x = 18.8;
    keys.push(KeySpec::mod_key(np_x, 1, 1.0, "Num", 0x90));
    keys.push(KeySpec::mod_key(np_x + 1.0, 1, 1.0, "/", 0x6F));
    keys.push(KeySpec::mod_key(np_x + 2.0, 1, 1.0, "*", 0x6A));
    keys.push(KeySpec::mod_key(np_x + 3.0, 1, 1.0, "-", 0x6D));

    keys.push(KeySpec::alpha(np_x, 2, 1.0, "7", 0x67));
    keys.push(KeySpec::alpha(np_x + 1.0, 2, 1.0, "8", 0x68));
    keys.push(KeySpec::alpha(np_x + 2.0, 2, 1.0, "9", 0x69));
    keys.push(KeySpec::tall(np_x + 3.0, 2, 1.0, 2, "+", None, 0x6B));

    keys.push(KeySpec::alpha(np_x, 3, 1.0, "4", 0x64));
    keys.push(KeySpec::alpha(np_x + 1.0, 3, 1.0, "5", 0x65));
    keys.push(KeySpec::alpha(np_x + 2.0, 3, 1.0, "6", 0x66));

    keys.push(KeySpec::alpha(np_x, 4, 1.0, "1", 0x61));
    keys.push(KeySpec::alpha(np_x + 1.0, 4, 1.0, "2", 0x62));
    keys.push(KeySpec::alpha(np_x + 2.0, 4, 1.0, "3", 0x63));
    keys.push(KeySpec::tall(np_x + 3.0, 4, 1.0, 2, "", Some(IconKind::CornerDownLeft), 0x0D));

    keys.push(KeySpec::alpha(np_x, 5, 2.0, "0", 0x60));
    keys.push(KeySpec::alpha(np_x + 2.0, 5, 1.0, ".", 0x6E));

    (22.8, keys)
}
fn voice_button_appearance(status: &VoiceStatus) -> (String, ButtonStyle) {
    match status {
        VoiceStatus::Disabled => ("Voice: Off (Opt-in via Dashboard)".into(), ButtonStyle::Subtle),
        VoiceStatus::NeedsModel => ("Voice: Download Model in Dashboard".into(), ButtonStyle::Subtle),
        VoiceStatus::Downloading { model, progress } => {
            if *progress >= 0.0 {
                (
                    format!("Downloading {} {:.0}%", model.short_name(), progress * 100.0),
                    ButtonStyle::Active,
                )
            } else {
                (format!("Downloading {}...", model.short_name()), ButtonStyle::Active)
            }
        }
        VoiceStatus::Idle { model } => (format!("Voice ({})", model.short_name()), ButtonStyle::Normal),
        VoiceStatus::Listening => ("Listening — Tap to Transcribe".into(), ButtonStyle::Danger),
        VoiceStatus::Transcribing => ("Transcribing...".into(), ButtonStyle::WarmActive),
        VoiceStatus::Error(_) => ("Voice Error — Check Dashboard".into(), ButtonStyle::Danger),
    }
}

/// Host-side state of each VR keyboard modifier key, for key highlighting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModifierIndicators {
    pub shift: ModifierIndicator,
    pub ctrl: ModifierIndicator,
    pub alt: ModifierIndicator,
    pub win: ModifierIndicator,
}

fn modifier_style(ind: ModifierIndicator) -> ButtonStyle {
    match ind {
        ModifierIndicator::Off => ButtonStyle::KeyMod,
        ModifierIndicator::Active => ButtonStyle::Active,
        ModifierIndicator::Locked => ButtonStyle::WarmActive,
    }
}

/// Parameters used to build either key surface. Only the fields relevant to the chosen
/// `KeySurface` are read (the numpad ignores `mode`, `layout`, `mods`, `numpad_open` and
/// `voice_status`).
pub struct KeySurfaceParams<'a> {
    pub mode: KeyboardMode,
    pub layout: KeyboardLayout,
    pub mods: ModifierIndicators,
    pub move_locked: bool,
    pub numpad_open: bool,
    pub voice_status: &'a VoiceStatus,
}

impl<'a> KeySurfaceParams<'a> {
    pub fn numpad(move_locked: bool, voice_status: &'a VoiceStatus) -> Self {
        Self {
            mode: KeyboardMode::Compact,
            layout: KeyboardLayout::Ansi,
            mods: ModifierIndicators::default(),
            move_locked,
            numpad_open: false,
            voice_status,
        }
    }
}

/// Uniform grid used to place a key surface's keys. Keyboard and numpad both express their layout
/// as `KeySpec`s and then share this one placement path.
struct KeyGrid {
    pad_x: f32,
    unit_w: f32,
    half_gap_x: f32,
    start_y: f32,
    row_step: f32,
    row_h: f32,
}

impl KeyGrid {
    fn place(
        &self,
        specs: Vec<KeySpec>,
        mods: ModifierIndicators,
        buttons: &mut Vec<UiButton<KeyboardAction>>,
    ) {
        for spec in specs {
            let x0 = self.pad_x + spec.col_u * self.unit_w + self.half_gap_x;
            let x1 = self.pad_x + (spec.col_u + spec.w_u) * self.unit_w - self.half_gap_x;
            let y0 = self.start_y + spec.row as f32 * self.row_step;
            let y1 =
                y0 + self.row_h + (spec.h_rows.saturating_sub(1) as f32) * self.row_step;

            let style = match spec.action {
                KeyboardAction::ToggleShift => modifier_style(mods.shift),
                KeyboardAction::ToggleCtrl => modifier_style(mods.ctrl),
                KeyboardAction::ToggleAlt => modifier_style(mods.alt),
                KeyboardAction::ToggleWin => modifier_style(mods.win),
                KeyboardAction::VirtualKey(0x0D) => ButtonStyle::KeyPrimary,
                _ if spec.is_alpha => ButtonStyle::KeyAlpha,
                _ => ButtonStyle::KeyMod,
            };

            let display_label = if mods.shift != ModifierIndicator::Off {
                spec.shift_label.unwrap_or(spec.label).to_owned()
            } else {
                spec.label.to_owned()
            };

            let extra_rect_uv = spec.l_stem.map(|(sc, sr, sw)| {
                let sx0 = self.pad_x + sc * self.unit_w + self.half_gap_x;
                let sx1 = self.pad_x + (sc + sw) * self.unit_w - self.half_gap_x;
                let sy0 = self.start_y + sr as f32 * self.row_step;
                let sy1 = sy0 + self.row_h;
                [sx0, sy0, sx1, sy1]
            });

            buttons.push(UiButton {
                rect_uv: [x0, y0, x1, y1],
                extra_rect_uv,
                label: display_label,
                value_text: None,
                icon: spec.icon,
                style,
                slider_value: None,
                action: spec.action,
            });
        }
    }
}

fn build_keyboard_header_buttons(
    mode: KeyboardMode,
    move_locked: bool,
    numpad_open: bool,
    voice_status: &VoiceStatus,
) -> Vec<UiButton<KeyboardAction>> {
    let mut buttons = Vec::with_capacity(8);

    let is_compact = mode == KeyboardMode::Compact;
    let bar_y0 = 0.024;
    let bar_y1 = 0.130;

    // Clean, quiet top bar: Voice status/trigger on left, compact utility icon cluster on right.
    // Mode (Compact/Full) and Layout (ANSI/JIS) live in Settings / ALVR Dashboard.
    let btn_w = if is_compact { 0.044 } else { 0.036 };
    let gap = 0.006;
    let close_x1 = 0.986;
    let close_x0 = close_x1 - btn_w;
    let lock_x1 = close_x0 - gap;
    let lock_x0 = lock_x1 - btn_w;

    let (paste_x1, numpad_rect) = if is_compact {
        let np_x1 = lock_x0 - gap;
        let np_x0 = np_x1 - btn_w;
        (np_x0 - gap, Some([np_x0, bar_y0, np_x1, bar_y1]))
    } else {
        (lock_x0 - gap, None)
    };
    let paste_x0 = paste_x1 - btn_w;
    let copy_x1 = paste_x0 - gap;
    let copy_x0 = copy_x1 - btn_w;
    let shot_x1 = copy_x0 - gap;
    let shot_x0 = shot_x1 - btn_w;
    let voice_x1 = shot_x0 - 0.010;

    let (voice_label, voice_style) = voice_button_appearance(voice_status);
    buttons.push(UiButton {
        rect_uv: [0.014, bar_y0, voice_x1, bar_y1],
        extra_rect_uv: None,
        label: voice_label,
        value_text: None,
        icon: Some(IconKind::Mic),
        style: voice_style,
        slider_value: None,
        action: KeyboardAction::ToggleVoice,
    });

    buttons.push(UiButton::icon_btn(
        [shot_x0, bar_y0, shot_x1, bar_y1],
        IconKind::Screenshot,
        ButtonStyle::Normal,
        KeyboardAction::ShortcutScreenshot,
    ));
    buttons.push(UiButton::icon_btn(
        [copy_x0, bar_y0, copy_x1, bar_y1],
        IconKind::Copy,
        ButtonStyle::Normal,
        KeyboardAction::ShortcutCopy,
    ));
    buttons.push(UiButton::icon_btn(
        [paste_x0, bar_y0, paste_x1, bar_y1],
        IconKind::Paste,
        ButtonStyle::Normal,
        KeyboardAction::ShortcutPaste,
    ));
    if let Some(np_rect) = numpad_rect {
        buttons.push(UiButton::icon_btn(
            np_rect,
            IconKind::Numpad,
            if numpad_open {
                ButtonStyle::Active
            } else {
                ButtonStyle::Normal
            },
            KeyboardAction::ToggleNumpad,
        ));
    }
    buttons.push(UiButton::icon_btn(
        [lock_x0, bar_y0, lock_x1, bar_y1],
        if move_locked {
            IconKind::Lock
        } else {
            IconKind::Unlock
        },
        if move_locked {
            ButtonStyle::Active
        } else {
            ButtonStyle::Normal
        },
        KeyboardAction::ToggleMoveLock,
    ));
    buttons.push(UiButton::icon_btn(
        [close_x0, bar_y0, close_x1, bar_y1],
        IconKind::Close,
        ButtonStyle::Danger,
        KeyboardAction::Close,
    ));

    buttons
}

fn build_numpad_header_buttons(move_locked: bool) -> Vec<UiButton<KeyboardAction>> {
    vec![
        UiButton::icon_btn(
            [0.64, 0.028, 0.79, 0.132],
            if move_locked {
                IconKind::Lock
            } else {
                IconKind::Unlock
            },
            if move_locked {
                ButtonStyle::Active
            } else {
                ButtonStyle::Normal
            },
            NumpadAction::ToggleMoveLock,
        ),
        UiButton::icon_btn(
            [0.82, 0.028, 0.96, 0.132],
            IconKind::Close,
            ButtonStyle::Danger,
            NumpadAction::Close,
        ),
    ]
}

fn build_numpad_specs() -> Vec<KeySpec> {
    vec![
        KeySpec::mod_key(0.0, 0, 1.0, "Num", 0x90),
        KeySpec::mod_key(1.0, 0, 1.0, "/", 0x6F),
        KeySpec::mod_key(2.0, 0, 1.0, "*", 0x6A),
        KeySpec::mod_key(3.0, 0, 1.0, "-", 0x6D),
        KeySpec::alpha(0.0, 1, 1.0, "7", 0x67),
        KeySpec::alpha(1.0, 1, 1.0, "8", 0x68),
        KeySpec::alpha(2.0, 1, 1.0, "9", 0x69),
        KeySpec::tall(3.0, 1, 1.0, 2, "+", None, 0x6B),
        KeySpec::alpha(0.0, 2, 1.0, "4", 0x64),
        KeySpec::alpha(1.0, 2, 1.0, "5", 0x65),
        KeySpec::alpha(2.0, 2, 1.0, "6", 0x66),
        KeySpec::alpha(0.0, 3, 1.0, "1", 0x61),
        KeySpec::alpha(1.0, 3, 1.0, "2", 0x62),
        KeySpec::alpha(2.0, 3, 1.0, "3", 0x63),
        KeySpec::tall(
            3.0,
            3,
            1.0,
            2,
            "",
            Some(IconKind::CornerDownLeft),
            0x0D,
        ),
        KeySpec::alpha(0.0, 4, 2.0, "0", 0x60),
        KeySpec::alpha(2.0, 4, 1.0, ".", 0x6E),
    ]
}

/// Single key-surface button generation path shared by the keyboard and numpad.
pub fn build_key_buttons(
    surface: KeySurface,
    params: &KeySurfaceParams,
) -> Vec<UiButton<KeyboardAction>> {
    let mut buttons = Vec::with_capacity(124);
    let (specs, grid) = match surface {
        KeySurface::Keyboard => {
            buttons.extend(build_keyboard_header_buttons(
                params.mode,
                params.move_locked,
                params.numpad_open,
                params.voice_status,
            ));
            let (total_u, specs) = match params.mode {
                KeyboardMode::Compact => build_compact_specs(params.layout),
                KeyboardMode::FullSize => build_full_size_specs(params.layout),
            };
            let pad_x = 0.014;
            let unit_w = (1.0 - pad_x * 2.0) / total_u;
            let grid = KeyGrid {
                pad_x,
                unit_w,
                half_gap_x: (unit_w * 0.055).min(0.0024),
                start_y: 0.178,
                row_step: 0.132,
                row_h: 0.120,
            };
            (specs, grid)
        }
        KeySurface::Numpad => {
            buttons.extend(build_numpad_header_buttons(params.move_locked));
            let pad_x = 0.04;
            let unit_w = (1.0 - pad_x * 2.0) / 4.0;
            let grid = KeyGrid {
                pad_x,
                unit_w,
                half_gap_x: 0.010,
                start_y: 0.175,
                row_step: 0.160,
                row_h: 0.144,
            };
            (build_numpad_specs(), grid)
        }
    };
    grid.place(specs, params.mods, &mut buttons);
    buttons
}

pub fn build_keyboard_buttons(
    mode: KeyboardMode,
    layout: KeyboardLayout,
    mods: ModifierIndicators,
    move_locked: bool,
    numpad_open: bool,
    voice_status: &VoiceStatus,
) -> Vec<UiButton<KeyboardAction>> {
    build_key_buttons(
        KeySurface::Keyboard,
        &KeySurfaceParams {
            mode,
            layout,
            mods,
            move_locked,
            numpad_open,
            voice_status,
        },
    )
}

/// Draws a single key button (keyboard or numpad), used by both full renders and O(1) incremental
/// hover patches. The two surfaces share the background/border/hover chrome and differ only in
/// corner radius and icon/label typography.
pub fn draw_key_button(
    canvas: &mut UiCanvas,
    surface: KeySurface,
    btn: &UiButton<KeyboardAction>,
    hovered: bool,
) {
    let w = canvas.width as f32;
    let h = canvas.height as f32;
    let x = btn.rect_uv[0] * w;
    let y = btn.rect_uv[1] * h;
    let bw = (btn.rect_uv[2] - btn.rect_uv[0]) * w;
    let bh = (btn.rect_uv[3] - btn.rect_uv[1]) * h;
    let (bg, border, fg) = button_colors(btn.style, hovered);
    let border_w = if !hovered && matches!(btn.style, ButtonStyle::KeyAlpha | ButtonStyle::KeyMod) {
        1.0
    } else {
        1.5
    };

    if surface == KeySurface::Keyboard
        && let Some(extra) = btn.extra_rect_uv
    {
        let bx = extra[0] * w;
        let by = extra[1] * h;
        let bbw = (extra[2] - extra[0]) * w;
        let bbh = (extra[3] - extra[1]) * h;
        canvas.draw_l_shaped_key(
            [x, y, bw, bh],
            [bx, by, bbw, bbh],
            8.0,
            bg,
            border.map(|b| (border_w, b)),
        );
        let stem_h = (by + bbh) - y;
        if let Some(icon) = btn.icon {
            canvas.draw_icon(icon, bx + bbw * 0.5, y + stem_h * 0.5, 22.0, fg);
        }
        return;
    }

    let radius = match surface {
        KeySurface::Keyboard => 8.0,
        KeySurface::Numpad => 9.0,
    };
    canvas.fill_rounded_rect(x, y, bw, bh, radius, bg);
    if let Some(b) = border {
        canvas.stroke_rounded_rect(x, y, bw, bh, radius, border_w, b);
    }

    if surface == KeySurface::Numpad {
        if let Some(icon) = btn.icon {
            let sz = if icon == IconKind::CornerDownLeft {
                21.0
            } else {
                17.5
            };
            canvas.draw_icon(icon, x + bw * 0.5, y + bh * 0.5, sz, fg);
        } else {
            let (fs, weight) = if btn.label.len() > 2 {
                (14.5, FontWeight::Medium)
            } else if btn.style == ButtonStyle::KeyAlpha {
                (21.5, FontWeight::Medium)
            } else {
                (19.0, FontWeight::Medium)
            };
            canvas.draw_text_in_rect(
                &btn.label,
                x + 2.0,
                y,
                (bw - 4.0).max(8.0),
                bh,
                fs,
                weight,
                fg,
                true,
            );
        }
        return;
    }

    let is_top_bar_voice = matches!(btn.action, KeyboardAction::ToggleVoice);
    match (btn.icon, btn.label.is_empty()) {
        (Some(icon), true) => {
            let icon_sz = if matches!(icon, IconKind::Backspace | IconKind::CornerDownLeft) {
                20.0
            } else {
                18.5
            };
            canvas.draw_icon(icon, x + bw * 0.5, y + bh * 0.5, icon_sz, fg);
        }
        (Some(icon), false) if is_top_bar_voice => {
            canvas.draw_icon(icon, x + 20.0, y + bh * 0.5, 17.0, fg);
            canvas.draw_text_in_rect(
                &btn.label,
                x + 38.0,
                y,
                (bw - 48.0).max(16.0),
                bh,
                14.5,
                FontWeight::Medium,
                if matches!(btn.style, ButtonStyle::Subtle) { Rgba::TEXT_MUTED } else { Rgba::TEXT_PRIMARY },
                false,
            );
        }
        (Some(icon), false) => {
            // Centered [icon + gap + label] keycap (e.g. Enter, wide Shift)
            let icon_sz = 16.0;
            let gap = 6.0;
            let fs = 14.5;
            let weight = if btn.style == ButtonStyle::KeyPrimary {
                FontWeight::SemiBold
            } else {
                FontWeight::Medium
            };
            let tw = canvas.measure_text_width_weighted(&btn.label, fs, weight);
            let group_w = icon_sz + gap + tw;
            let gx = x + ((bw - group_w) * 0.5).max(6.0);
            canvas.draw_icon(icon, gx + icon_sz * 0.5, y + bh * 0.5, icon_sz, fg);
            canvas.draw_text_in_rect(
                &btn.label,
                gx + icon_sz + gap,
                y,
                (bw - icon_sz - gap - 8.0).max(12.0),
                bh,
                fs,
                weight,
                fg,
                false,
            );
        }
        (None, _) => {
            let is_space = btn.action == KeyboardAction::VirtualKey(0x20);
            let char_count = btn.label.chars().count();
            let (font_size, weight, text_col) = if is_space {
                (13.5, FontWeight::Regular, Rgba::TEXT_MUTED)
            } else if btn.style == ButtonStyle::KeyAlpha {
                let fs = if char_count == 1 { 19.5 } else { 15.0 };
                (fs, FontWeight::Medium, fg)
            } else {
                let fs = if char_count >= 5 {
                    12.5
                } else if char_count >= 3 {
                    13.5
                } else {
                    15.0
                };
                (fs, FontWeight::Medium, fg)
            };
            canvas.draw_text_in_rect(
                &btn.label,
                x + 2.0,
                y,
                (bw - 4.0).max(8.0),
                bh,
                font_size,
                weight,
                text_col,
                true,
            );
        }
    }
}

pub fn draw_keyboard_button(
    canvas: &mut UiCanvas,
    btn: &UiButton<KeyboardAction>,
    hovered: bool,
) {
    draw_key_button(canvas, KeySurface::Keyboard, btn, hovered);
}

pub fn draw_numpad_button(canvas: &mut UiCanvas, btn: &UiButton<NumpadAction>, hovered: bool) {
    draw_key_button(canvas, KeySurface::Numpad, btn, hovered);
}

/// Single key-surface renderer shared by the keyboard and numpad. The panel chrome differs per
/// surface; the button loop is shared.
pub fn render_key_surface(
    surface: KeySurface,
    mode: KeyboardMode,
    buttons: &[UiButton<KeyboardAction>],
    hovered_idx: [Option<usize>; 2],
) -> Vec<u8> {
    let tex = key_surface_tex_size(surface, mode);
    let mut canvas = UiCanvas::new(tex.x, tex.y);
    let w = tex.x as f32;
    let h = tex.y as f32;

    match surface {
        KeySurface::Keyboard => {
            canvas.fill_rounded_rect(5.0, 4.0, w - 10.0, 0.140 * h, 14.0, Rgba::PANEL_BG);
            canvas.stroke_rounded_rect(
                5.0,
                4.0,
                w - 10.0,
                0.140 * h,
                14.0,
                1.3,
                Rgba::PANEL_BORDER,
            );

            let deck_y = 0.158 * h;
            canvas.fill_rounded_rect(5.0, deck_y, w - 10.0, h - deck_y - 4.0, 16.0, Rgba::PANEL_BG);
            canvas.stroke_rounded_rect(
                5.0,
                deck_y,
                w - 10.0,
                h - deck_y - 4.0,
                16.0,
                1.3,
                Rgba::PANEL_BORDER,
            );
        }
        KeySurface::Numpad => {
            canvas.fill_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 18.0, Rgba::PANEL_BG);
            canvas.stroke_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 18.0, 1.3, Rgba::PANEL_BORDER);
            canvas.draw_icon(IconKind::Numpad, 26.0, 0.080 * h, 18.0, Rgba::ACCENT);
            canvas.draw_text_in_rect(
                "NUMPAD",
                44.0,
                0.028 * h,
                140.0,
                0.104 * h,
                15.5,
                FontWeight::SemiBold,
                Rgba::TEXT_PRIMARY,
                false,
            );
            canvas.draw_line(14.0, 0.152 * h, w - 14.0, 0.152 * h, 1.0, Rgba::PANEL_BORDER);
        }
    }

    for (idx, btn) in buttons.iter().enumerate() {
        draw_key_button(
            &mut canvas,
            surface,
            btn,
            hovered_idx.contains(&Some(idx)),
        );
    }

    canvas.pixels
}

pub fn render_keyboard(
    mode: KeyboardMode,
    buttons: &[UiButton<KeyboardAction>],
    hovered_idx: [Option<usize>; 2],
) -> Vec<u8> {
    render_key_surface(KeySurface::Keyboard, mode, buttons, hovered_idx)
}

// ---------------------------------------------------------------------------
// 6b. Standalone Floating Numpad Overlay (companion for Compact 75% Keyboard)
// ---------------------------------------------------------------------------

pub fn build_numpad_buttons(move_locked: bool) -> Vec<UiButton<NumpadAction>> {
    build_key_buttons(
        KeySurface::Numpad,
        &KeySurfaceParams::numpad(move_locked, &VoiceStatus::Disabled),
    )
}

pub fn render_numpad(buttons: &[UiButton<NumpadAction>], hovered_idx: [Option<usize>; 2]) -> Vec<u8> {
    render_key_surface(KeySurface::Numpad, KeyboardMode::Compact, buttons, hovered_idx)
}

// ---------------------------------------------------------------------------
// 7. ALVR Live Telemetry & Statistics Panel
// ---------------------------------------------------------------------------

pub fn build_metrics_buttons(
    pinned: bool,
    refresh_rate: TelemetryRefreshRate,
) -> Vec<UiButton<MetricsAction>> {
    vec![
        UiButton::simple(
            [0.535, 0.04, 0.695, 0.13],
            refresh_rate.label(),
            ButtonStyle::Normal,
            MetricsAction::CycleRefreshRate,
        ),
        UiButton {
            rect_uv: [0.71, 0.04, 0.87, 0.13],
            extra_rect_uv: None,
            label: "Pin".into(),
            value_text: None,
            icon: Some(IconKind::Pin),
            style: if pinned {
                ButtonStyle::WarmActive
            } else {
                ButtonStyle::Normal
            },
            slider_value: None,
            action: MetricsAction::TogglePin,
        },
        UiButton::icon_btn(
            [0.885, 0.04, 0.965, 0.13],
            IconKind::Close,
            ButtonStyle::Danger,
            MetricsAction::Close,
        ),
    ]
}

fn draw_sparkline(
    canvas: &mut UiCanvas,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    title: &str,
    unit: &str,
    samples: &[f32],
    min_bound: f32,
    color: Rgba,
) {
    canvas.fill_rounded_rect(x, y, w, h, 12.0, Rgba::CARD_BG);
    canvas.draw_text_weighted(title, x + 12.0, y + 8.0, w - 90.0, 12.5, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);

    let latest = samples.last().copied().unwrap_or(0.0);
    let max_val = samples
        .iter()
        .copied()
        .fold(min_bound, f32::max)
        .max(min_bound);
    let val_txt = format!("{latest:.1}{unit}");
    let vw = canvas.measure_text_width_weighted(&val_txt, 14.0, FontWeight::SemiBold);
    canvas.draw_text_weighted(&val_txt, x + w - vw - 12.0, y + 7.0, vw + 4.0, 14.0, FontWeight::SemiBold, color, false);

    let gx0 = x + 12.0;
    let gy0 = y + 32.0;
    let gw = w - 24.0;
    let gh = h - 42.0;
    // Subtle baseline grid
    canvas.draw_line(gx0, gy0 + gh * 0.5, gx0 + gw, gy0 + gh * 0.5, 1.0, Rgba(255, 255, 255, 14));
    canvas.draw_line(gx0, gy0 + gh, gx0 + gw, gy0 + gh, 1.0, Rgba(255, 255, 255, 20));

    if samples.len() >= 2 {
        let denom = (samples.len() - 1) as f32;
        for i in 0..(samples.len() - 1) {
            let x0 = gx0 + (i as f32 / denom) * gw;
            let x1 = gx0 + ((i + 1) as f32 / denom) * gw;
            let y0 = gy0 + gh * (1.0 - (samples[i] / max_val).clamp(0.0, 1.0));
            let y1 = gy0 + gh * (1.0 - (samples[i + 1] / max_val).clamp(0.0, 1.0));
            canvas.draw_line(x0, y0, x1, y1, 2.2, color);
        }
    }
}

pub fn render_metrics_panel(
    latest: &StreamMetricsSnapshot,
    latency_history: &[f32],
    fps_history: &[f32],
    hmd_battery: Option<u8>,
    pc_battery: Option<u8>,
    atlas_res: alvr_common::glam::UVec2,
    active_panels: usize,
    buttons: &[UiButton<MetricsAction>],
    hovered_idx: [Option<usize>; 2],
) -> Vec<u8> {
    let mut canvas = UiCanvas::new(METRICS_TEX_W, METRICS_TEX_H);
    let w = METRICS_TEX_W as f32;
    let h = METRICS_TEX_H as f32;

    canvas.fill_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 20.0, Rgba::PANEL_BG);
    canvas.stroke_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 20.0, 1.3, Rgba::PANEL_BORDER);

    // Header
    canvas.draw_icon(IconKind::Chart, 32.0, 0.085 * h, 20.0, Rgba::ACCENT);
    canvas.draw_text_in_rect("ALVR TELEMETRY", 52.0, 0.04 * h, 260.0, 0.09 * h, 18.5, FontWeight::SemiBold, Rgba::TEXT_PRIMARY, false);

    for (idx, btn) in buttons.iter().enumerate() {
        let x = btn.rect_uv[0] * w;
        let y = btn.rect_uv[1] * h;
        let bw = (btn.rect_uv[2] - btn.rect_uv[0]) * w;
        let bh = (btn.rect_uv[3] - btn.rect_uv[1]) * h;
        let hovered = hovered_idx.contains(&Some(idx));
        let fg = paint_button_chrome(&mut canvas, [x, y, bw, bh], 10.0, 1.5, btn.style, hovered);
        if let Some(icon) = btn.icon {
            if btn.label.is_empty() {
                canvas.draw_icon(icon, x + bw * 0.5, y + bh * 0.5, 18.0, fg);
            } else {
                canvas.draw_icon(icon, x + 22.0, y + bh * 0.5, 16.0, fg);
                canvas.draw_text_in_rect(&btn.label, x + 36.0, y, bw - 42.0, bh, 15.5, FontWeight::Medium, Rgba::TEXT_PRIMARY, false);
            }
        } else if !btn.label.is_empty() {
            canvas.draw_text_in_rect(&btn.label, x + 6.0, y, bw - 12.0, bh, 15.0, FontWeight::Medium, fg, true);
        }
    }

    // Top KPI Row (3 cards)
    let kpi_y = 0.16 * h;
    let kpi_h = 0.20 * h;
    let lat_col = if latest.total_latency_ms <= 45.0 {
        Rgba::MINT
    } else if latest.total_latency_ms <= 65.0 {
        Rgba::AMBER
    } else {
        Rgba::DANGER_BORDER
    };
    let fps_col = if latest.client_fps >= 68.0 {
        Rgba::MINT
    } else if latest.client_fps >= 45.0 {
        Rgba::AMBER
    } else {
        Rgba::TEXT_PRIMARY
    };
    let kpis = [
        (
            0.035 * w,
            0.295 * w,
            "FPS (HMD / PC)",
            format!("{:.0} / {:.0}", latest.client_fps, latest.server_fps),
            fps_col,
        ),
        (
            0.352 * w,
            0.295 * w,
            "TOTAL LATENCY",
            format!("{:.1} ms", latest.total_latency_ms),
            lat_col,
        ),
        (
            0.669 * w,
            0.296 * w,
            "BITRATE",
            format!("{:.1} Mbps", latest.video_bitrate_mbps),
            Rgba::ACCENT,
        ),
    ];
    for (kx, kw, label, val, col) in kpis {
        canvas.fill_rounded_rect(kx, kpi_y, kw, kpi_h, 12.0, Rgba::CARD_BG);
        canvas.draw_text_weighted(label, kx + 12.0, kpi_y + 11.0, kw - 24.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
        canvas.draw_text_weighted(&val, kx + 12.0, kpi_y + 36.0, kw - 24.0, 24.5, FontWeight::SemiBold, col, false);
    }

    // Middle Stacked Pipeline Latency Bar
    let bar_card_y = 0.39 * h;
    let bar_card_h = 0.21 * h;
    let bx = 0.035 * w;
    let bw = 0.93 * w;
    canvas.fill_rounded_rect(bx, bar_card_y, bw, bar_card_h, 12.0, Rgba::CARD_BG);
    canvas.draw_text_weighted(
        "PIPELINE BREAKDOWN",
        bx + 14.0,
        bar_card_y + 9.0,
        240.0,
        12.0,
        FontWeight::SemiBold,
        Rgba::TEXT_MUTED,
        false,
    );
    let pkt_txt = format!("{} pkt/s  •  Throughput {:.0} Mbps", latest.video_packets_per_sec, latest.throughput_mbps);
    let pw = canvas.measure_text_width_weighted(&pkt_txt, 12.5, FontWeight::Regular);
    canvas.draw_text_weighted(&pkt_txt, bx + bw - pw - 14.0, bar_card_y + 9.0, pw + 4.0, 12.5, FontWeight::Regular, Rgba::TEXT_MUTED, false);

    let segs = [
        ("Game", latest.game_latency_ms.max(0.0), Rgba::ACCENT),
        ("Enc", latest.encode_latency_ms.max(0.0), Rgba::AMBER),
        ("Net", latest.network_latency_ms.max(0.0), Rgba::MINT),
        ("Dec", latest.decode_latency_ms.max(0.0), Rgba(178, 136, 255, 255)),
        ("Client", latest.client_compositor_ms.max(0.0), Rgba::TEXT_MUTED),
    ];
    let sum_ms = segs.iter().map(|s| s.1).sum::<f32>().max(1.0);
    let track_x = bx + 14.0;
    let track_y = bar_card_y + 32.0;
    let track_w = bw - 28.0;
    canvas.fill_rounded_rect(track_x, track_y, track_w, 12.0, 6.0, Rgba::SLIDER_TRACK);
    let mut sx = track_x;
    for (_, ms, col) in &segs {
        let sw = (track_w * (*ms / sum_ms)).max(if *ms > 0.1 { 4.0 } else { 0.0 });
        if sw > 0.5 {
            canvas.fill_rounded_rect(sx, track_y, sw.min(track_x + track_w - sx), 12.0, 4.0, *col);
            sx += sw;
        }
    }

    // Legend under stacked bar
    let leg_y = bar_card_y + 52.0;
    let col_w = track_w / 5.0;
    for (i, (name, ms, col)) in segs.iter().enumerate() {
        let lx = track_x + i as f32 * col_w;
        canvas.fill_circle(lx + 5.0, leg_y + 10.0, 4.2, *col);
        let txt = format!("{name} {ms:.1}");
        canvas.draw_text_in_rect(&txt, lx + 14.0, leg_y, col_w - 16.0, 20.0, 13.5, FontWeight::Medium, Rgba::TEXT_PRIMARY, false);
    }

    // Bottom Rolling Sparklines (Latency & FPS)
    let chart_y = 0.63 * h;
    let chart_h = 0.26 * h;
    draw_sparkline(
        &mut canvas,
        0.035 * w,
        chart_y,
        0.452 * w,
        chart_h,
        "LATENCY HISTORY",
        " ms",
        latency_history,
        60.0,
        lat_col,
    );
    draw_sparkline(
        &mut canvas,
        0.513 * w,
        chart_y,
        0.452 * w,
        chart_h,
        "FPS HISTORY",
        " fps",
        fps_history,
        90.0,
        Rgba::ACCENT,
    );

    // Footer status strip
    let hmd_s = hmd_battery.map_or_else(|| "--%".into(), |b| format!("{b}%"));
    let pc_s = pc_battery.map_or_else(|| "AC".into(), |b| format!("{b}%"));
    let atlas_s = if atlas_res.x > 0 {
        format!("{}×{}", atlas_res.x, atlas_res.y)
    } else {
        "Idle".into()
    };
    let footer = if latest.pc_upscale_ms > 0.01 {
        format!(
            "HMD {hmd_s}  •  PC {pc_s}  •  SR {:.2}ms  •  Atlas {atlas_s}  •  {active_panels} Panel(s)",
            latest.pc_upscale_ms
        )
    } else {
        format!("HMD {hmd_s}   •   PC {pc_s}   •   Overlay Atlas {atlas_s}   •   {active_panels} Panel(s)")
    };
    canvas.draw_text_in_rect(&footer, 0.04 * w, 0.905 * h, 0.92 * w, 0.07 * h, 14.0, FontWeight::Regular, Rgba::TEXT_MUTED, true);

    canvas.pixels
}

// ---------------------------------------------------------------------------
// 8. Tabbed Global Overlay Settings UI (General | Display | Keyboard | Alerts)
// ---------------------------------------------------------------------------

pub fn build_global_settings_buttons(
    tab: SettingsTab,
    prefs: &GlobalOverlayPrefs,
    slot_counts: &[usize; 4],
    layout_feedback: Option<LayoutSlotFeedback>,
) -> Vec<UiButton<GlobalSettingsAction>> {
    let mut buttons = vec![
        // Header close action (settings auto-save immediately on every change)
        UiButton::icon_btn(
            [0.88, 0.04, 0.965, 0.13],
            IconKind::Close,
            ButtonStyle::Danger,
            GlobalSettingsAction::Close,
        ),
        // Top 5-tab segmented bar
        UiButton::simple(
            [0.035, 0.16, 0.213, 0.255],
            "General",
            if tab == SettingsTab::General { ButtonStyle::Active } else { ButtonStyle::Subtle },
            GlobalSettingsAction::SelectTab(SettingsTab::General),
        ),
        UiButton::simple(
            [0.223, 0.16, 0.401, 0.255],
            "Display",
            if tab == SettingsTab::Display { ButtonStyle::Active } else { ButtonStyle::Subtle },
            GlobalSettingsAction::SelectTab(SettingsTab::Display),
        ),
        UiButton::simple(
            [0.411, 0.16, 0.589, 0.255],
            "Keyboard",
            if tab == SettingsTab::Keyboard { ButtonStyle::Active } else { ButtonStyle::Subtle },
            GlobalSettingsAction::SelectTab(SettingsTab::Keyboard),
        ),
        UiButton::simple(
            [0.599, 0.16, 0.777, 0.255],
            "Alerts",
            if tab == SettingsTab::Alerts { ButtonStyle::Active } else { ButtonStyle::Subtle },
            GlobalSettingsAction::SelectTab(SettingsTab::Alerts),
        ),
        UiButton::simple(
            [0.787, 0.16, 0.965, 0.255],
            "Layouts",
            if tab == SettingsTab::Layouts { ButtonStyle::Active } else { ButtonStyle::Subtle },
            GlobalSettingsAction::SelectTab(SettingsTab::Layouts),
        ),
    ];

    match tab {
        SettingsTab::General => {
            let smooth_frac = (prefs.pointer_smoothing / 0.80).clamp(0.0, 1.0);
            let scroll_frac = ((prefs.scroll_speed - 0.10) / 0.50).clamp(0.0, 1.0);
            buttons.extend([
                // Left Col: Dominant Hand
                UiButton::simple(
                    [0.035, 0.35, 0.255, 0.46],
                    "Right (Watch L)",
                    if prefs.dominant_hand == DominantHand::Right { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetDominantHand(DominantHand::Right),
                ),
                UiButton::simple(
                    [0.268, 0.35, 0.485, 0.46],
                    "Left (Watch R)",
                    if prefs.dominant_hand == DominantHand::Left { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetDominantHand(DominantHand::Left),
                ),
                // Left Col: Right-Click Mode
                UiButton::simple(
                    [0.035, 0.56, 0.195, 0.67],
                    "Touch+Trig",
                    if prefs.right_click_mode == RightClickMode::TouchModTrigger { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetRightClickMode(RightClickMode::TouchModTrigger),
                ),
                UiButton::simple(
                    [0.205, 0.56, 0.365, 0.67],
                    "Click+Trig",
                    if prefs.right_click_mode == RightClickMode::ClickModTrigger { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetRightClickMode(RightClickMode::ClickModTrigger),
                ),
                UiButton::simple(
                    [0.375, 0.56, 0.485, 0.67],
                    "B / Y",
                    if prefs.right_click_mode == RightClickMode::DirectSecondary { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetRightClickMode(RightClickMode::DirectSecondary),
                ),
                // Left Col: Animations
                UiButton::simple(
                    [0.035, 0.77, 0.255, 0.88],
                    "Smooth",
                    if !prefs.reduced_motion { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetReducedMotion(false),
                ),
                UiButton::simple(
                    [0.268, 0.77, 0.485, 0.88],
                    "Instant",
                    if prefs.reduced_motion { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetReducedMotion(true),
                ),
                // Left Col: Re-center panels when the overlay is shown again (opt-in)
                UiButton::simple(
                    [0.035, 0.895, 0.485, 0.965],
                    if prefs.auto_recenter_on_show { "Recenter on Show: On" } else { "Recenter on Show: Off" },
                    if prefs.auto_recenter_on_show { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetAutoRecenterOnShow(!prefs.auto_recenter_on_show),
                ),
                // Right Col: Pointer Smoothing + Scroll Speed + UI Feedback toggles
                UiButton {
                    rect_uv: [0.525, 0.305, 0.965, 0.450],
                    extra_rect_uv: None,
                    label: "Pointer Smoothing".into(),
                    value_text: Some(format!("{:.0}%", smooth_frac * 100.0)),
                    icon: None,
                    style: ButtonStyle::Slider,
                    slider_value: Some(smooth_frac),
                    action: GlobalSettingsAction::DragSlider(GlobalSliderKind::PointerSmoothing),
                },
                UiButton {
                    rect_uv: [0.525, 0.465, 0.965, 0.610],
                    extra_rect_uv: None,
                    label: "Scroll Speed".into(),
                    value_text: Some(format!("{:.0}%", scroll_frac * 100.0)),
                    icon: None,
                    style: ButtonStyle::Slider,
                    slider_value: Some(scroll_frac),
                    action: GlobalSettingsAction::DragSlider(GlobalSliderKind::ScrollSpeed),
                },
                UiButton::simple(
                    [0.525, 0.675, 0.738, 0.765],
                    if prefs.ui_haptics { "Haptics: On" } else { "Haptics: Off" },
                    if prefs.ui_haptics { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetUiHaptics(!prefs.ui_haptics),
                ),
                UiButton::simple(
                    [0.752, 0.675, 0.965, 0.765],
                    if prefs.ui_sounds { "Sounds: On" } else { "Sounds: Off" },
                    if prefs.ui_sounds { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetUiSounds(!prefs.ui_sounds),
                ),
                // Right Col: how trigger presses on desktop panels reach the PC
                UiButton::simple(
                    [0.525, 0.780, 0.965, 0.865],
                    match prefs.desktop_input_mode {
                        DesktopInputMode::Mouse => "Desktop Input: Mouse",
                        DesktopInputMode::Touch => "Desktop Input: Touch",
                    },
                    if prefs.desktop_input_mode == DesktopInputMode::Touch { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetDesktopInputMode(prefs.desktop_input_mode.next()),
                ),
            ]);
        }
        SettingsTab::Display => {
            let wrist_frac = ((prefs.wrist_scale - 0.80) / 0.50).clamp(0.0, 1.0);
            let width_frac = ((prefs.default_width_m - DEFAULT_PANEL_MIN_WIDTH_M)
                / (DEFAULT_PANEL_MAX_WIDTH_M - DEFAULT_PANEL_MIN_WIDTH_M))
                .clamp(0.0, 1.0);
            buttons.extend([
                // Left Col: Wrist Glance Angle
                UiButton::simple(
                    [0.035, 0.340, 0.178, 0.435],
                    "Tight",
                    if prefs.glance_sensitivity == GlanceSensitivity::Tight { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetGlanceSensitivity(GlanceSensitivity::Tight),
                ),
                UiButton::simple(
                    [0.188, 0.340, 0.332, 0.435],
                    "Normal",
                    if prefs.glance_sensitivity == GlanceSensitivity::Normal { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetGlanceSensitivity(GlanceSensitivity::Normal),
                ),
                UiButton::simple(
                    [0.342, 0.340, 0.485, 0.435],
                    "Wide",
                    if prefs.glance_sensitivity == GlanceSensitivity::Wide { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetGlanceSensitivity(GlanceSensitivity::Wide),
                ),
                // Left Col: Wrist Clock Display (Date & Seconds)
                UiButton::simple(
                    [0.035, 0.505, 0.255, 0.600],
                    if prefs.wrist_show_date { "Date: On" } else { "Date: Off" },
                    if prefs.wrist_show_date { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetWristShowDate(!prefs.wrist_show_date),
                ),
                UiButton::simple(
                    [0.268, 0.505, 0.485, 0.600],
                    if prefs.wrist_show_seconds { "Sec: On" } else { "Sec: Off" },
                    if prefs.wrist_show_seconds { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetWristShowSeconds(!prefs.wrist_show_seconds),
                ),
                // Left Col: New Panel Shape
                UiButton::simple(
                    [0.035, 0.670, 0.255, 0.765],
                    "Curved",
                    if prefs.default_curved { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetDefaultCurved(true),
                ),
                UiButton::simple(
                    [0.268, 0.670, 0.485, 0.765],
                    "Flat",
                    if !prefs.default_curved { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetDefaultCurved(false),
                ),
                // Left Col: Overlay Stream Max FPS
                UiButton::simple(
                    [0.035, 0.835, 0.178, 0.930],
                    "30 fps",
                    if prefs.max_fps <= 30 { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetMaxFps(30),
                ),
                UiButton::simple(
                    [0.188, 0.835, 0.332, 0.930],
                    "45 fps",
                    if prefs.max_fps > 30 && prefs.max_fps <= 45 { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetMaxFps(45),
                ),
                UiButton::simple(
                    [0.342, 0.835, 0.485, 0.930],
                    "60 fps",
                    if prefs.max_fps > 45 { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetMaxFps(60),
                ),
                // Right Col: Panel Orientation Mode + Wrist Watch Scale + Default Panel Width
                UiButton::simple(
                    [0.525, 0.35, 0.665, 0.46],
                    "Auto",
                    if prefs.orientation_mode == OrientationMode::Auto { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetOrientationMode(OrientationMode::Auto),
                ),
                UiButton::simple(
                    [0.675, 0.35, 0.815, 0.46],
                    "Horizon",
                    if prefs.orientation_mode == OrientationMode::Horizon { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetOrientationMode(OrientationMode::Horizon),
                ),
                UiButton::simple(
                    [0.825, 0.35, 0.965, 0.46],
                    "Head",
                    if prefs.orientation_mode == OrientationMode::HeadAligned { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetOrientationMode(OrientationMode::HeadAligned),
                ),
                UiButton {
                    rect_uv: [0.525, 0.495, 0.965, 0.665],
                    extra_rect_uv: None,
                    label: "Wrist Watch Scale".into(),
                    value_text: Some(format!("{:.2}×", prefs.wrist_scale)),
                    icon: None,
                    style: ButtonStyle::Slider,
                    slider_value: Some(wrist_frac),
                    action: GlobalSettingsAction::DragSlider(GlobalSliderKind::WristScale),
                },
                UiButton {
                    rect_uv: [0.525, 0.685, 0.965, 0.855],
                    extra_rect_uv: None,
                    label: "Default Panel Width".into(),
                    value_text: Some(format!("{:.2} m", prefs.default_width_m)),
                    icon: None,
                    style: ButtonStyle::Slider,
                    slider_value: Some(width_frac),
                    action: GlobalSettingsAction::DragSlider(GlobalSliderKind::DefaultWidth),
                },
                UiButton {
                    rect_uv: [0.525, 0.875, 0.790, 0.955],
                    extra_rect_uv: None,
                    label: if prefs.wrist_pos_locked {
                        "Watch Locked".into()
                    } else {
                        "Lock Watch Pos".into()
                    },
                    value_text: None,
                    icon: Some(if prefs.wrist_pos_locked {
                        IconKind::Lock
                    } else {
                        IconKind::Unlock
                    }),
                    style: if prefs.wrist_pos_locked {
                        ButtonStyle::Active
                    } else {
                        ButtonStyle::Subtle
                    },
                    slider_value: None,
                    action: GlobalSettingsAction::ToggleWristPosLocked,
                },
                UiButton::simple(
                    [0.802, 0.875, 0.965, 0.955],
                    "Reset Pos",
                    ButtonStyle::Subtle,
                    GlobalSettingsAction::ResetWristOffset,
                ),
            ]);
        }
        SettingsTab::Keyboard => {
            let kb_frac = ((prefs.keyboard_scale - 0.75) / 0.55).clamp(0.0, 1.0);
            buttons.extend([
                UiButton::simple(
                    [0.035, 0.35, 0.255, 0.46],
                    "Compact 75%",
                    if prefs.keyboard_mode == KeyboardMode::Compact { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetKeyboardMode(KeyboardMode::Compact),
                ),
                UiButton::simple(
                    [0.268, 0.35, 0.485, 0.46],
                    "Full 100%",
                    if prefs.keyboard_mode == KeyboardMode::FullSize { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetKeyboardMode(KeyboardMode::FullSize),
                ),
                UiButton::simple(
                    [0.035, 0.56, 0.255, 0.67],
                    "ANSI (US)",
                    if prefs.keyboard_layout == KeyboardLayout::Ansi { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetKeyboardLayout(KeyboardLayout::Ansi),
                ),
                UiButton::simple(
                    [0.268, 0.56, 0.485, 0.67],
                    "JIS (JP)",
                    if prefs.keyboard_layout == KeyboardLayout::Jis { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetKeyboardLayout(KeyboardLayout::Jis),
                ),
                UiButton::simple(
                    [0.035, 0.77, 0.255, 0.88],
                    "Hide w/ Overlays",
                    if prefs.keyboard_auto_hide { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetKeyboardAutoHide(true),
                ),
                UiButton::simple(
                    [0.268, 0.77, 0.485, 0.88],
                    "Keep Open",
                    if !prefs.keyboard_auto_hide { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetKeyboardAutoHide(false),
                ),
                UiButton {
                    rect_uv: [0.525, 0.35, 0.965, 0.57],
                    extra_rect_uv: None,
                    label: "Keyboard Scale".into(),
                    value_text: Some(format!("{:.2}×", prefs.keyboard_scale)),
                    icon: None,
                    style: ButtonStyle::Slider,
                    slider_value: Some(kb_frac),
                    action: GlobalSettingsAction::DragSlider(GlobalSliderKind::KeyboardScale),
                },
                UiButton::simple(
                    if prefs.keyboard_mode == KeyboardMode::FullSize {
                        [0.525, 0.61, 0.965, 0.74]
                    } else {
                        [0.525, 0.61, 0.738, 0.74]
                    },
                    "Keyboard",
                    ButtonStyle::Normal,
                    GlobalSettingsAction::ToggleKeyboardNow,
                ),
            ]);
            if prefs.keyboard_mode != KeyboardMode::FullSize {
                buttons.push(UiButton::simple(
                    [0.752, 0.61, 0.965, 0.74],
                    "Numpad",
                    ButtonStyle::Normal,
                    GlobalSettingsAction::ToggleNumpadNow,
                ));
            }
        }
        SettingsTab::Alerts => {
            let n_frac = ((prefs.notification_scale - 0.75) / 0.55).clamp(0.0, 1.0);
            buttons.extend([
                // Left Col: Windows Notifications ON/OFF
                UiButton::simple(
                    [0.035, 0.35, 0.255, 0.46],
                    "Enabled",
                    if prefs.notifications_enabled { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetNotificationsEnabled(true),
                ),
                UiButton::simple(
                    [0.268, 0.35, 0.485, 0.46],
                    "Muted",
                    if !prefs.notifications_enabled { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetNotificationsEnabled(false),
                ),
                // Left Col: Toast Position
                UiButton::simple(
                    [0.035, 0.56, 0.178, 0.67],
                    "Top-R",
                    if prefs.notification_pos == NotifPosition::TopRight { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetNotificationPos(NotifPosition::TopRight),
                ),
                UiButton::simple(
                    [0.188, 0.56, 0.332, 0.67],
                    "Top-C",
                    if prefs.notification_pos == NotifPosition::TopCenter { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetNotificationPos(NotifPosition::TopCenter),
                ),
                UiButton::simple(
                    [0.342, 0.56, 0.485, 0.67],
                    "Bot-C",
                    if prefs.notification_pos == NotifPosition::BottomCenter { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetNotificationPos(NotifPosition::BottomCenter),
                ),
                // Left Col: Low Battery Warning Threshold
                UiButton::simple(
                    [0.035, 0.77, 0.140, 0.88],
                    "Off",
                    if prefs.low_battery_warn_pct == 0 { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetLowBatteryWarn(0),
                ),
                UiButton::simple(
                    [0.150, 0.77, 0.255, 0.88],
                    "15%",
                    if prefs.low_battery_warn_pct == 15 { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetLowBatteryWarn(15),
                ),
                UiButton::simple(
                    [0.265, 0.77, 0.370, 0.88],
                    "20%",
                    if prefs.low_battery_warn_pct == 20 { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetLowBatteryWarn(20),
                ),
                UiButton::simple(
                    [0.380, 0.77, 0.485, 0.88],
                    "30%",
                    if prefs.low_battery_warn_pct == 30 { ButtonStyle::Active } else { ButtonStyle::Subtle },
                    GlobalSettingsAction::SetLowBatteryWarn(30),
                ),
                // Right Col: Notification Scale + Test Notification button
                UiButton {
                    rect_uv: [0.525, 0.35, 0.965, 0.57],
                    extra_rect_uv: None,
                    label: "Notification Scale".into(),
                    value_text: Some(format!("{:.2}×", prefs.notification_scale)),
                    icon: None,
                    style: ButtonStyle::Slider,
                    slider_value: Some(n_frac),
                    action: GlobalSettingsAction::DragSlider(GlobalSliderKind::NotificationScale),
                },
                UiButton::simple(
                    [0.525, 0.63, 0.965, 0.77],
                    "Send Test Notification",
                    ButtonStyle::Normal,
                    GlobalSettingsAction::SendTestNotification,
                ),
            ]);
        }
        SettingsTab::Layouts => {
            for (slot, &count) in slot_counts.iter().enumerate() {
                let y0 = 0.315 + slot as f32 * 0.162;
                let y1 = y0 + 0.138;
                let (load_label, load_style) = match layout_feedback {
                    Some(LayoutSlotFeedback::Loaded(s)) if s == slot => ("Loaded", ButtonStyle::Active),
                    _ if count > 0 => ("Load", ButtonStyle::Normal),
                    _ => ("Load", ButtonStyle::Subtle),
                };
                let (save_label, save_style) = match layout_feedback {
                    Some(LayoutSlotFeedback::Saved(s)) if s == slot => ("Saved", ButtonStyle::Active),
                    Some(LayoutSlotFeedback::Error(s)) if s == slot => ("Error", ButtonStyle::Danger),
                    _ => ("Save", ButtonStyle::Normal),
                };
                let clear_style = match layout_feedback {
                    Some(LayoutSlotFeedback::Cleared(s)) if s == slot => ButtonStyle::Active,
                    _ if count > 0 => ButtonStyle::Danger,
                    _ => ButtonStyle::Subtle,
                };
                buttons.extend([
                    UiButton::simple(
                        [0.535, y0, 0.685, y1],
                        load_label,
                        load_style,
                        GlobalSettingsAction::LoadLayoutSlot(slot),
                    ),
                    UiButton::simple(
                        [0.697, y0, 0.847, y1],
                        save_label,
                        save_style,
                        GlobalSettingsAction::SaveLayoutSlot(slot),
                    ),
                    UiButton::icon_btn(
                        [0.859, y0, 0.965, y1],
                        IconKind::Trash,
                        clear_style,
                        GlobalSettingsAction::ClearLayoutSlot(slot),
                    ),
                ]);
            }
        }
    }

    buttons
}

pub fn render_global_settings(
    tab: SettingsTab,
    slot_counts: &[usize; 4],
    active_slot: usize,
    buttons: &[UiButton<GlobalSettingsAction>],
    hovered_idx: [Option<usize>; 2],
) -> Vec<u8> {
    let mut canvas = UiCanvas::new(GLOBAL_SETTINGS_TEX_W, GLOBAL_SETTINGS_TEX_H);
    let w = GLOBAL_SETTINGS_TEX_W as f32;
    let h = GLOBAL_SETTINGS_TEX_H as f32;

    canvas.fill_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 20.0, Rgba::PANEL_BG);
    canvas.stroke_rounded_rect(3.0, 3.0, w - 6.0, h - 6.0, 20.0, 1.3, Rgba::PANEL_BORDER);

    canvas.draw_icon(IconKind::Gear, 32.0, 0.085 * h, 20.0, Rgba::ACCENT);
    canvas.draw_text_in_rect("OVERLAY SETTINGS", 52.0, 0.04 * h, 280.0, 0.09 * h, 18.5, FontWeight::SemiBold, Rgba::TEXT_PRIMARY, false);
    canvas.draw_line(22.0, 0.28 * h, w - 22.0, 0.28 * h, 1.1, Rgba::PANEL_BORDER);
    if tab != SettingsTab::Layouts {
        canvas.draw_line(0.505 * w, 0.30 * h, 0.505 * w, h - 22.0, 1.1, Rgba::PANEL_BORDER);
    }

    match tab {
        SettingsTab::General => {
            canvas.draw_text_weighted("DOMINANT HAND", 0.038 * w, 0.302 * h, 240.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("RIGHT-CLICK (A/X + TRIGGER)", 0.038 * w, 0.512 * h, 270.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("MOTION & ANIMATIONS", 0.038 * w, 0.722 * h, 250.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("UI FEEDBACK", 0.528 * w, 0.632 * h, 240.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.fill_rounded_rect(0.525 * w, 0.880 * h, 0.44 * w, 0.085 * h, 10.0, Rgba::CARD_BG);
            canvas.draw_text_in_rect(
                "Grip+Trig: Scale  •  2x Left X: Toggle",
                0.53 * w,
                0.880 * h,
                0.43 * w,
                0.085 * h,
                13.0,
                FontWeight::Regular,
                Rgba::TEXT_MUTED,
                true,
            );
        }
        SettingsTab::Display => {
            canvas.draw_text_weighted("WRIST GLANCE ANGLE", 0.038 * w, 0.298 * h, 240.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("WRIST CLOCK", 0.038 * w, 0.463 * h, 240.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("DEFAULT PANEL SHAPE", 0.038 * w, 0.628 * h, 240.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("OVERLAY STREAM MAX FPS", 0.038 * w, 0.793 * h, 260.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("PANEL ORIENTATION", 0.528 * w, 0.302 * h, 240.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
        }
        SettingsTab::Keyboard => {
            canvas.draw_text_weighted("FORM FACTOR", 0.038 * w, 0.302 * h, 240.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("KEY LAYOUT", 0.038 * w, 0.512 * h, 240.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("ON OVERLAY HIDE", 0.038 * w, 0.722 * h, 240.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.fill_rounded_rect(0.525 * w, 0.785 * h, 0.44 * w, 0.145 * h, 10.0, Rgba::CARD_BG);
            canvas.draw_text_in_rect(
                "Voice models: ALVR Dashboard → Overlay",
                0.535 * w,
                0.790 * h,
                0.42 * w,
                0.068 * h,
                13.0,
                FontWeight::Regular,
                Rgba::TEXT_MUTED,
                true,
            );
            canvas.draw_text_in_rect(
                "Grip: Move • +Trig: Scale • Stick X: Tilt",
                0.535 * w,
                0.858 * h,
                0.42 * w,
                0.068 * h,
                12.5,
                FontWeight::Regular,
                Rgba::TEXT_MUTED,
                true,
            );
        }
        SettingsTab::Alerts => {
            canvas.draw_text_weighted("WINDOWS TOAST NOTIFICATIONS", 0.038 * w, 0.302 * h, 270.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("NOTIFICATION PLACEMENT", 0.038 * w, 0.512 * h, 250.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("HMD LOW BATTERY WARNING", 0.038 * w, 0.722 * h, 260.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
            canvas.draw_text_weighted("PREVIEW", 0.528 * w, 0.302 * h, 240.0, 12.0, FontWeight::SemiBold, Rgba::TEXT_MUTED, false);
        }
        SettingsTab::Layouts => {
            for (slot, &count) in slot_counts.iter().enumerate() {
                let y0 = (0.315 + slot as f32 * 0.162) * h;
                let bh = 0.138 * h;
                let x = 0.035 * w;
                let bw = 0.485 * w;
                let is_active = slot == active_slot && count > 0;
                canvas.fill_rounded_rect(x, y0, bw, bh, 12.0, Rgba::CARD_BG);
                if is_active {
                    canvas.stroke_rounded_rect(x, y0, bw, bh, 12.0, 1.4, Rgba::ACCENT);
                }
                let title = if is_active {
                    format!("Slot {}  •  Active", slot + 1)
                } else {
                    format!("Slot {}", slot + 1)
                };
                let subtitle = match count {
                    0 => "Empty".into(),
                    1 => "1 panel saved".into(),
                    n => format!("{n} panels saved"),
                };
                canvas.draw_text_in_rect(
                    &title,
                    x + 14.0,
                    y0 + 4.0,
                    bw - 24.0,
                    bh * 0.50,
                    16.0,
                    FontWeight::SemiBold,
                    if is_active { Rgba::ACCENT } else { Rgba::TEXT_PRIMARY },
                    false,
                );
                canvas.draw_text_in_rect(
                    &subtitle,
                    x + 14.0,
                    y0 + bh * 0.48,
                    bw - 24.0,
                    bh * 0.44,
                    13.0,
                    FontWeight::Regular,
                    Rgba::TEXT_MUTED,
                    false,
                );
            }
        }
    }

    for (idx, btn) in buttons.iter().enumerate() {
        let x = btn.rect_uv[0] * w;
        let y = btn.rect_uv[1] * h;
        let bw = (btn.rect_uv[2] - btn.rect_uv[0]) * w;
        let bh = (btn.rect_uv[3] - btn.rect_uv[1]) * h;
        let hovered = hovered_idx.contains(&Some(idx));

        if btn.style == ButtonStyle::Slider {
            paint_slider_card(&mut canvas, [x, y, bw, bh], 12.0, hovered);
            let top_h = bh * 0.48;
            canvas.draw_text_in_rect(&btn.label, x + 14.0, y + 2.0, 175.0, top_h, 16.0, FontWeight::Medium, Rgba::TEXT_PRIMARY, false);
            if let Some(val) = &btn.value_text {
                let vw = canvas.measure_text_width_weighted(val, 15.0, FontWeight::SemiBold);
                canvas.draw_text_in_rect(val, x + bw - vw - 14.0, y + 2.0, vw + 4.0, top_h, 15.0, FontWeight::SemiBold, Rgba::ACCENT, false);
            }
            canvas.draw_slider(
                x + 6.0,
                y + bh * 0.48,
                bw - 12.0,
                bh * 0.46,
                btn.slider_value.unwrap_or(0.0),
                hovered,
            );
            continue;
        }

        let fg = paint_button_chrome(&mut canvas, [x, y, bw, bh], 10.0, 1.5, btn.style, hovered);
        if let Some(icon) = btn.icon {
            if btn.label.is_empty() {
                canvas.draw_icon(icon, x + bw * 0.5, y + bh * 0.5, 18.0, fg);
            } else {
                canvas.draw_icon(icon, x + 22.0, y + bh * 0.5, 16.0, fg);
                let weight = if btn.style == ButtonStyle::Active {
                    FontWeight::SemiBold
                } else {
                    FontWeight::Medium
                };
                canvas.draw_text_in_rect(
                    &btn.label,
                    x + 36.0,
                    y,
                    (bw - 42.0).max(20.0),
                    bh,
                    14.0,
                    weight,
                    Rgba::TEXT_PRIMARY,
                    false,
                );
            }
        } else {
            let fs = if btn.label.len() > 13 {
                13.0
            } else if btn.label.len() > 8 {
                14.0
            } else {
                15.0
            };
            let weight = if btn.style == ButtonStyle::Active {
                FontWeight::SemiBold
            } else {
                FontWeight::Medium
            };
            canvas.draw_text_in_rect(&btn.label, x + 4.0, y, bw - 8.0, bh, fs, weight, Rgba::TEXT_PRIMARY, true);
        }
    }

    canvas.pixels
}

// ---------------------------------------------------------------------------
// 9. Optical Slate Toast Notification
// ---------------------------------------------------------------------------

fn draw_notification(canvas: &mut UiCanvas, notif: &HostNotification, top: f32) {
    let w = NOTIF_TEX_W as f32;
    let h = NOTIF_TEX_H as f32;

    canvas.fill_rounded_rect(3.0, top + 3.0, w - 6.0, h - 6.0, 18.0, Rgba::PANEL_BG);
    canvas.stroke_rounded_rect(
        3.0,
        top + 3.0,
        w - 6.0,
        h - 6.0,
        18.0,
        1.3,
        Rgba::PANEL_BORDER,
    );
    canvas.fill_rounded_rect(14.0, top + 18.0, 4.0, h - 36.0, 2.0, Rgba::ACCENT);

    let header = if notif.app_name.is_empty() {
        notif.title.clone()
    } else {
        format!("{} — {}", notif.app_name, notif.title)
    };
    canvas.draw_text_weighted(
        &header,
        28.0,
        top + 20.0,
        w - 44.0,
        19.0,
        FontWeight::SemiBold,
        Rgba::TEXT_PRIMARY,
        false,
    );
    canvas.draw_text_weighted(
        &notif.body,
        28.0,
        top + 54.0,
        w - 44.0,
        16.5,
        FontWeight::Regular,
        Rgba::TEXT_MUTED,
        false,
    );
}

pub fn render_notification(notif: &HostNotification) -> Vec<u8> {
    let mut canvas = UiCanvas::new(NOTIF_TEX_W, NOTIF_TEX_H);
    draw_notification(&mut canvas, notif, 0.0);
    canvas.pixels
}

/// Renders the whole queued notification stack in arrival order (oldest first, top to bottom).
pub fn render_notifications(notifs: &[HostNotification]) -> (Vec<u8>, UVec2) {
    let height = NOTIF_TEX_H * notifs.len().max(1) as u32;
    let mut canvas = UiCanvas::new(NOTIF_TEX_W, height);
    for (index, notif) in notifs.iter().enumerate() {
        draw_notification(&mut canvas, notif, (index as u32 * NOTIF_TEX_H) as f32);
    }
    (canvas.pixels, UVec2::new(NOTIF_TEX_W, height))
}

#[cfg(test)]
mod tests {
    use super::*;
    use alvr_common::Pose;

    #[test]
    fn rail_inspector_and_watch_buttons_hit_test_cleanly_without_overlap() {
        let panel = OverlayPanelConfig {
            id: OverlayId(1),
            source_id: CaptureSourceId(0),
            source_title: "Display 1".into(),
            anchor: OverlayAnchor::World,
            local_pose: Pose::IDENTITY,
            width_meters: 1.4,
            shape: OverlayShape::Quad,
            opacity: 1.0,
            interactive: true,
        };

        let rail = build_toolbar_buttons(&panel, "Display 1", "Primary", false, false);
        assert_eq!(rail.len(), 3);
        for (i, b) in rail.iter().enumerate() {
            let center = Vec2::new((b.rect_uv[0] + b.rect_uv[2]) * 0.5, (b.rect_uv[1] + b.rect_uv[3]) * 0.5);
            assert_eq!(hit_test_buttons(&rail, center).map(|(idx, _)| idx), Some(i));
        }

        let inspector = build_settings_buttons(
            &panel,
            PanelUiExtras::new(),
            Some(SourceScaleState {
                scale_percent: 75,
                can_decrease: true,
                can_increase: true,
                is_modified: true,
            }),
        );
        for (i, b) in inspector.iter().enumerate() {
            let center = Vec2::new((b.rect_uv[0] + b.rect_uv[2]) * 0.5, (b.rect_uv[1] + b.rect_uv[3]) * 0.5);
            assert_eq!(hit_test_buttons(&inspector, center).map(|(idx, _)| idx), Some(i));
        }

        let watch = build_wrist_watch_buttons(true, true, false, true);
        assert_eq!(watch.len(), 3);
        for (i, b) in watch.iter().enumerate() {
            let center = Vec2::new((b.rect_uv[0] + b.rect_uv[2]) * 0.5, (b.rect_uv[1] + b.rect_uv[3]) * 0.5);
            assert_eq!(hit_test_buttons(&watch, center).map(|(idx, _)| idx), Some(i));
        }
        let watch_hidden = build_wrist_watch_buttons(false, true, false, false);
        assert_eq!(watch_hidden[0].action, WristWatchAction::ShowOverlay);
        assert_eq!(watch_hidden[0].icon, Some(IconKind::Eye));

        let menu = build_wrist_menu_buttons(false, 0.72, false, false, false);
        for (i, b) in menu.iter().enumerate() {
            let center = Vec2::new((b.rect_uv[0] + b.rect_uv[2]) * 0.5, (b.rect_uv[1] + b.rect_uv[3]) * 0.5);
            assert_eq!(hit_test_buttons(&menu, center).map(|(idx, _)| idx), Some(i));
        }

        let metrics_btns = build_metrics_buttons(false, TelemetryRefreshRate::Hz2);
        assert_eq!(metrics_btns.len(), 3);
        for (i, b) in metrics_btns.iter().enumerate() {
            let center = Vec2::new((b.rect_uv[0] + b.rect_uv[2]) * 0.5, (b.rect_uv[1] + b.rect_uv[3]) * 0.5);
            assert_eq!(hit_test_buttons(&metrics_btns, center).map(|(idx, _)| idx), Some(i));
        }
        assert_eq!(
            render_metrics_panel(
                &StreamMetricsSnapshot::default(),
                &[32.0, 34.0, 31.5],
                &[72.0, 72.0, 71.8],
                Some(82),
                Some(94),
                alvr_common::glam::UVec2::new(2560, 1440),
                1,
                &metrics_btns,
                [None; 2],
            )
            .len(),
            (METRICS_TEX_W * METRICS_TEX_H * 4) as usize
        );

        for tab in [
            SettingsTab::General,
            SettingsTab::Display,
            SettingsTab::Keyboard,
            SettingsTab::Alerts,
            SettingsTab::Layouts,
        ] {
            let gs_btns = build_global_settings_buttons(
                tab,
                &GlobalOverlayPrefs::new(45, true),
                &[1, 0, 2, 0],
                None,
            );
            for (i, b) in gs_btns.iter().enumerate() {
                let center = Vec2::new((b.rect_uv[0] + b.rect_uv[2]) * 0.5, (b.rect_uv[1] + b.rect_uv[3]) * 0.5);
                assert_eq!(hit_test_buttons(&gs_btns, center).map(|(idx, _)| idx), Some(i));
            }
            assert_eq!(
                render_global_settings(tab, &[1, 0, 2, 0], 0, &gs_btns, [Some(2), None]).len(),
                (GLOBAL_SETTINGS_TEX_W * GLOBAL_SETTINGS_TEX_H * 4) as usize
            );
        }

        assert_eq!(render_toolbar(&rail, [Some(0), None]).len(), (TOOLBAR_TEX_W * TOOLBAR_TEX_H * 4) as usize);
        assert_eq!(render_panel_settings(&inspector, [Some(8), Some(9)]).len(), (SETTINGS_TEX_W * SETTINGS_TEX_H * 4) as usize);
    }

    #[test]
    fn compact_full_ansi_jis_keyboards_and_numpad_hit_test_cleanly() {
        for mode in [KeyboardMode::Compact, KeyboardMode::FullSize] {
            for layout in [KeyboardLayout::Ansi, KeyboardLayout::Jis] {
                let btns = build_keyboard_buttons(
                    mode,
                    layout,
                    ModifierIndicators::default(),
                    false,
                    false,
                    &VoiceStatus::Disabled,
                );
                assert!(btns.len() >= 80);
                for (i, b) in btns.iter().enumerate() {
                    let center = Vec2::new(
                        (b.rect_uv[0] + b.rect_uv[2]) * 0.5,
                        (b.rect_uv[1] + b.rect_uv[3]) * 0.5,
                    );
                    assert_eq!(
                        hit_test_buttons(&btns, center).map(|(idx, _)| idx),
                        Some(i),
                        "overlap at mode={mode:?} layout={layout:?} btn={} ({})",
                        i,
                        b.label
                    );
                }
                let tex = keyboard_tex_size(mode);
                let px = render_keyboard(mode, &btns, [Some(0), Some(15)]);
                assert_eq!(px.len(), (tex.x * tex.y * 4) as usize);
            }
        }

        let np_btns = build_numpad_buttons(false);
        assert_eq!(np_btns.len(), 19);
        for (i, b) in np_btns.iter().enumerate() {
            let center = Vec2::new(
                (b.rect_uv[0] + b.rect_uv[2]) * 0.5,
                (b.rect_uv[1] + b.rect_uv[3]) * 0.5,
            );
            assert_eq!(hit_test_buttons(&np_btns, center).map(|(idx, _)| idx), Some(i));
        }
        assert_eq!(
            render_numpad(&np_btns, [Some(5), Some(9)]).len(),
            (NUMPAD_TEX_W * NUMPAD_TEX_H * 4) as usize
        );
    }

    #[test]
    fn unified_key_surface_builder_and_renderer_match_the_surface_wrappers() {
        let mods = ModifierIndicators::default();
        for mode in [KeyboardMode::Compact, KeyboardMode::FullSize] {
            for layout in [KeyboardLayout::Ansi, KeyboardLayout::Jis] {
                let keyboard = build_keyboard_buttons(
                    mode,
                    layout,
                    mods,
                    false,
                    false,
                    &VoiceStatus::Disabled,
                );
                let unified = build_key_buttons(
                    KeySurface::Keyboard,
                    &KeySurfaceParams {
                        mode,
                        layout,
                        mods,
                        move_locked: false,
                        numpad_open: false,
                        voice_status: &VoiceStatus::Disabled,
                    },
                );
                assert_eq!(keyboard.len(), unified.len());
                assert!(
                    keyboard
                        .iter()
                        .zip(&unified)
                        .all(|(a, b)| a.rect_uv == b.rect_uv && a.action == b.action)
                );
                assert_eq!(
                    render_keyboard(mode, &keyboard, [Some(1), None]),
                    render_key_surface(KeySurface::Keyboard, mode, &unified, [Some(1), None])
                );
            }
        }

        for move_locked in [false, true] {
            let numpad = build_numpad_buttons(move_locked);
            let unified = build_key_buttons(
                KeySurface::Numpad,
                &KeySurfaceParams::numpad(move_locked, &VoiceStatus::Disabled),
            );
            assert_eq!(numpad.len(), unified.len());
            assert!(
                numpad
                    .iter()
                    .zip(&unified)
                    .all(|(a, b)| a.rect_uv == b.rect_uv && a.action == b.action)
            );
            assert_eq!(key_surface_tex_size(KeySurface::Numpad, KeyboardMode::FullSize), UVec2::new(NUMPAD_TEX_W, NUMPAD_TEX_H));
            assert_eq!(
                render_numpad(&numpad, [Some(2), None]),
                render_key_surface(KeySurface::Numpad, KeyboardMode::FullSize, &unified, [Some(2), None])
            );
        }
    }
}
