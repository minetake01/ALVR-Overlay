//! Client-local overlay preferences and their defaults.
//!
//! These types describe state that is only meaningful on the headset. They are persisted in
//! `overlay_prefs.json`; the wire protocol only carries types that are actually exchanged with the
//! host. `max_fps` and `notifications_enabled` are deliberately mirrored with the host config
//! because they are shared controls; all other fields stay strictly local to the headset.

use serde::{Deserialize, Serialize};

/// Default local offset (meters) of the wrist watch relative to the host wrist grip pose
/// (right-handed reference: left wrist; X is mirrored when left-handed).
pub const DEFAULT_WRIST_OFFSET: [f32; 3] = [-0.012, 0.082, 0.058];

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TelemetryRefreshRate {
    /// 0.5 Hz (every 2000 ms)
    Hz05,
    /// 1 Hz (every 1000 ms)
    Hz1,
    /// 2 Hz (every 500 ms, default)
    #[default]
    Hz2,
    /// 4 Hz (every 250 ms)
    Hz4,
    /// 10 Hz (every 100 ms)
    Hz10,
}

impl TelemetryRefreshRate {
    pub fn interval_ms(self) -> u32 {
        match self {
            Self::Hz05 => 2000,
            Self::Hz1 => 1000,
            Self::Hz2 => 500,
            Self::Hz4 => 250,
            Self::Hz10 => 100,
        }
    }

    pub fn interval(self) -> std::time::Duration {
        std::time::Duration::from_millis(self.interval_ms() as u64)
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Hz05 => "0.5 Hz",
            Self::Hz1 => "1 Hz",
            Self::Hz2 => "2 Hz",
            Self::Hz4 => "4 Hz",
            Self::Hz10 => "10 Hz",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Hz05 => Self::Hz1,
            Self::Hz1 => Self::Hz2,
            Self::Hz2 => Self::Hz4,
            Self::Hz4 => Self::Hz10,
            Self::Hz10 => Self::Hz05,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KeyboardMode {
    /// 75% compact keyboard with inverted-T arrows nestled in the bottom-right corner and optional
    /// standalone floating Numpad overlay.
    #[default]
    Compact,
    /// Full-size 100% keyboard with dedicated navigation/arrow cluster and integrated numpad.
    FullSize,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KeyboardLayout {
    #[default]
    Ansi,
    Jis,
}

/// How trigger presses on desktop panels reach the PC.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DesktopInputMode {
    /// The laser moves the mouse cursor and the trigger clicks.
    #[default]
    Mouse,
    /// The trigger puts a finger on the screen where the laser points; aiming alone does nothing.
    Touch,
}

impl DesktopInputMode {
    pub fn next(self) -> Self {
        match self {
            Self::Mouse => Self::Touch,
            Self::Touch => Self::Mouse,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RightClickMode {
    /// Touch A/X + Pull Trigger (standard Quest Touch modifier) or direct B/Y.
    #[default]
    TouchModTrigger,
    /// Press A/X + Pull Trigger (avoids accidental capacitive touch) or direct B/Y.
    ClickModTrigger,
    /// Direct B/Y button only.
    DirectSecondary,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DominantHand {
    /// Right-handed: Wrist Watch sits on the Left wrist.
    #[default]
    Right,
    /// Left-handed: Wrist Watch sits on the Right wrist.
    Left,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GlanceSensitivity {
    Tight,
    #[default]
    Normal,
    Wide,
}

impl GlanceSensitivity {
    /// Cosine of the half-angle gaze cone required to reveal the wrist watch.
    pub fn enter_dot_threshold(self) -> f32 {
        match self {
            Self::Tight => 0.970,  // ~14° half-angle
            Self::Normal => 0.951, // ~18° half-angle
            Self::Wide => 0.914,   // ~24° half-angle
        }
    }

    /// Cosine of the wider hysteresis half-angle cone that keeps an already-visible watch open
    /// while reading or glancing up to its quick menu.
    pub fn maintain_dot_threshold(self) -> f32 {
        match self {
            Self::Tight => 0.934,  // ~21° half-angle
            Self::Normal => 0.899, // ~26° half-angle
            Self::Wide => 0.848,   // ~32° half-angle
        }
    }
}

/// Controls how world-anchored overlays and floating UI orient relative to the horizon vs. head.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OrientationMode {
    /// Horizon-leveled when upright; smoothly follows head pitch and roll when lying down
    /// (looking steeply up/down or tilting head sideways).
    #[default]
    Auto,
    /// Always leveled to world horizon (vertical up, no roll).
    Horizon,
    /// Always follows full 3D head orientation (gaze direction and roll).
    HeadAligned,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NotifPosition {
    #[default]
    TopRight,
    TopCenter,
    BottomCenter,
}

/// Quest-side overlay preferences persisted locally in `overlay_prefs.json`.
///
/// Only `max_fps` and `notifications_enabled` are mirrored with PC `OverlayHostConfig`; all other
/// fields are strictly local to the headset so PC Dashboard changes never overwrite them.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct GlobalOverlayPrefs {
    pub dominant_hand: DominantHand,
    pub desktop_input_mode: DesktopInputMode,
    pub right_click_mode: RightClickMode,
    pub reduced_motion: bool,
    pub ui_haptics: bool,
    pub ui_sounds: bool,
    pub pointer_smoothing: f32,
    pub scroll_speed: f32,
    pub glance_sensitivity: GlanceSensitivity,
    pub wrist_scale: f32,
    pub wrist_offset: [f32; 3],
    pub wrist_pos_locked: bool,
    pub wrist_show_date: bool,
    pub wrist_show_seconds: bool,
    pub telemetry_refresh_rate: TelemetryRefreshRate,
    pub orientation_mode: OrientationMode,
    pub default_curved: bool,
    pub default_width_m: f32,
    pub max_fps: u32,
    pub keyboard_mode: KeyboardMode,
    pub keyboard_layout: KeyboardLayout,
    pub keyboard_scale: f32,
    pub keyboard_auto_hide: bool,
    /// Opt-in: re-center world panels in front of the head whenever the overlay is shown again.
    pub auto_recenter_on_show: bool,
    pub notifications_enabled: bool,
    pub notification_scale: f32,
    pub notification_pos: NotifPosition,
    pub low_battery_warn_pct: u8,
}

impl Default for GlobalOverlayPrefs {
    fn default() -> Self {
        Self::new(45, true)
    }
}

impl GlobalOverlayPrefs {
    pub fn new(default_max_fps: u32, supports_cylinder: bool) -> Self {
        Self {
            dominant_hand: DominantHand::Right,
            desktop_input_mode: DesktopInputMode::Mouse,
            right_click_mode: RightClickMode::TouchModTrigger,
            reduced_motion: false,
            ui_haptics: true,
            ui_sounds: true,
            pointer_smoothing: 0.40,
            scroll_speed: 0.28,
            glance_sensitivity: GlanceSensitivity::Normal,
            wrist_scale: 1.0,
            wrist_offset: DEFAULT_WRIST_OFFSET,
            wrist_pos_locked: false,
            wrist_show_date: false,
            wrist_show_seconds: false,
            telemetry_refresh_rate: TelemetryRefreshRate::Hz2,
            orientation_mode: OrientationMode::Auto,
            default_curved: supports_cylinder,
            default_width_m: 1.35,
            max_fps: default_max_fps.clamp(30, 60),
            keyboard_mode: KeyboardMode::Compact,
            keyboard_layout: KeyboardLayout::Ansi,
            keyboard_scale: 1.0,
            keyboard_auto_hide: true,
            auto_recenter_on_show: false,
            notifications_enabled: true,
            notification_scale: 1.0,
            notification_pos: NotifPosition::TopRight,
            low_battery_warn_pct: 20,
        }
    }
}

/// Client-only ergonomic flags layered on top of `OverlayPanelConfig`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PanelUiExtras {
    pub pinned: bool,
    pub move_locked: bool,
    pub brightness: f32,
}

impl Default for PanelUiExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl PanelUiExtras {
    pub fn new() -> Self {
        Self {
            pinned: false,
            move_locked: false,
            brightness: 1.0,
        }
    }
}
