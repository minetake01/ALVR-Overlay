use alvr_common::glam::{UVec2, Vec2};
use alvr_session::CodecType;
use serde::{Deserialize, Serialize};
use std::time::Duration;

/// Multiplexed ALVR stream ID dedicated to overlay atlas video frames.
pub const OVERLAY_VIDEO: u16 = 6;

/// Unique identifier for a floating overlay panel in VR space.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct OverlayId(pub u32);

/// Opaque, host-issued identity of a capturable desktop source.
///
/// The numeric value is only meaningful to the host that issued it. Platform handles, enumeration
/// order and source metadata are resolved on the host and never become part of the identity.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CaptureSourceId(pub u64);

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CaptureSourceKind {
    #[default]
    Monitor,
    Window,
}

/// Display-scale adjustment state for a monitor or resizable window.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceScaleState {
    /// Effective visual scale percentage relative to the source's baseline (`100` = original).
    /// Lower means a wider workspace / smaller UI; higher means larger UI.
    pub scale_percent: u32,
    /// Whether the source can be made wider (smaller UI / `-` button enabled).
    pub can_decrease: bool,
    /// Whether the source can be made larger (bigger UI / `+` button enabled).
    pub can_increase: bool,
    /// Whether the source is currently modified from its original baseline (`Reset` enabled).
    pub is_modified: bool,
}

/// Metadata describing an available PC capture source.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct CaptureSourceInfo {
    pub id: CaptureSourceId,
    pub kind: CaptureSourceKind,
    pub title: String,
    pub resolution: UVec2,
    pub is_primary: bool,
    /// Present for monitors and resizable windows whose display scale can be adjusted on the host.
    #[serde(default)]
    pub scale_state: Option<SourceScaleState>,
}

/// Pixel rectangle within the packed overlay video atlas.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct AtlasRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Layout mapping one overlay panel to its region inside the encoded video atlas.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct AtlasTileLayout {
    pub overlay_id: OverlayId,
    pub source_id: CaptureSourceId,
    pub atlas_rect: AtlasRect,
    pub source_resolution: UVec2,
}

/// Complete atlas layout matching a given `layout_version`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct AtlasLayout {
    pub layout_version: u64,
    pub atlas_resolution: UVec2,
    pub tiles: Vec<AtlasTileLayout>,
}

/// Header prepended to every encoded overlay video packet on `OVERLAY_VIDEO`.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct OverlayVideoPacketHeader {
    pub timestamp: Duration,
    pub layout_version: u64,
    pub is_idr: bool,
}

/// Codec and CSD configuration for initializing the client's overlay video decoder.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct OverlayDecoderConfig {
    pub codec: CodecType,
    pub atlas_resolution: UVec2,
    pub config_buffer: Vec<u8>,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Back,
    Forward,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub enum OverlayPointerEvent {
    Move {
        overlay_id: OverlayId,
        uv: Vec2,
    },
    Button {
        overlay_id: OverlayId,
        uv: Vec2,
        button: MouseButton,
        pressed: bool,
    },
    Scroll {
        overlay_id: OverlayId,
        uv: Vec2,
        delta_x: f32,
        delta_y: f32,
    },
}

/// Finger contact on a desktop panel. `contact` identifies the finger from `Down` to `Up`.
///
/// `Move` is repeated even while the finger rests, because the host OS cancels contacts that stop
/// reporting.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
pub enum OverlayTouchEvent {
    Down {
        overlay_id: OverlayId,
        contact: u32,
        uv: Vec2,
    },
    Move {
        overlay_id: OverlayId,
        contact: u32,
        uv: Vec2,
    },
    Up {
        contact: u32,
    },
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub enum OverlayKeyEvent {
    VirtualKey { vk: u16, pressed: bool },
    UnicodeChar(char),
    Text(String),
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioDeviceVolume {
    pub master_volume: f32,
    pub muted: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct HostNotification {
    pub id: u64,
    pub app_name: String,
    pub title: String,
    pub body: String,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub struct HostSystemStatus {
    pub pc_battery_percent: Option<u8>,
    pub audio: AudioDeviceVolume,
    pub local_time_hhmm: String,
    pub local_time_hhmmss: String,
    pub local_date: String,
}

/// Curated opt-in local speech-to-text models downloadable on demand on the PC host.
///
/// Every model runs through the pinned transcribe.cpp runtime (GGUF weights).
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VoiceModelId {
    CohereTranscribe2,
    CohereTranscribe2Nano,
    #[serde(alias = "WhisperLargeV3TurboQ5")]
    WhisperLargeV3Turbo,
    #[serde(alias = "WhisperSmallQ5")]
    WhisperSmall,
    ParakeetTdtV3,
    Qwen3Asr06B,
}

impl VoiceModelId {
    pub const ALL: &'static [Self] = &[
        Self::CohereTranscribe2,
        Self::CohereTranscribe2Nano,
        Self::WhisperLargeV3Turbo,
        Self::WhisperSmall,
        Self::ParakeetTdtV3,
        Self::Qwen3Asr06B,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            Self::CohereTranscribe2 => "Cohere Transcribe 2 (Q5_K_M)",
            Self::CohereTranscribe2Nano => "Cohere Transcribe 2 Nano (Q8_0)",
            Self::WhisperLargeV3Turbo => "Whisper Large-v3-Turbo (Q5_K_M)",
            Self::WhisperSmall => "Whisper Small (Q8_0)",
            Self::ParakeetTdtV3 => "Parakeet TDT 0.6B v3 (Q8_0)",
            Self::Qwen3Asr06B => "Qwen3-ASR 0.6B (Q8_0)",
        }
    }

    pub fn short_name(self) -> &'static str {
        match self {
            Self::CohereTranscribe2 => "Cohere 2",
            Self::CohereTranscribe2Nano => "Cohere 2 Nano",
            Self::WhisperLargeV3Turbo => "Whisper Turbo",
            Self::WhisperSmall => "Whisper Small",
            Self::ParakeetTdtV3 => "Parakeet v3",
            Self::Qwen3Asr06B => "Qwen3-ASR",
        }
    }

    pub fn size_label(self) -> &'static str {
        match self {
            Self::CohereTranscribe2 => "~1.7 GB",
            Self::CohereTranscribe2Nano => "~528 MB",
            Self::WhisperLargeV3Turbo => "~620 MB",
            Self::WhisperSmall => "~270 MB",
            Self::ParakeetTdtV3 => "~740 MB",
            Self::Qwen3Asr06B => "~850 MB",
        }
    }

    pub fn languages_label(self) -> &'static str {
        match self {
            Self::CohereTranscribe2 | Self::CohereTranscribe2Nano => "14 languages (JP/EN)",
            Self::WhisperLargeV3Turbo | Self::WhisperSmall => "Multilingual (JP/EN)",
            Self::ParakeetTdtV3 => "25 European languages (no Japanese)",
            Self::Qwen3Asr06B => "30 languages (JP/EN)",
        }
    }

    /// Model family shown in the Dashboard.
    pub fn family_label(self) -> &'static str {
        match self {
            Self::CohereTranscribe2 | Self::CohereTranscribe2Nano => "Cohere Transcribe",
            Self::WhisperLargeV3Turbo | Self::WhisperSmall => "Whisper",
            Self::ParakeetTdtV3 => "Parakeet",
            Self::Qwen3Asr06B => "Qwen3-ASR",
        }
    }

    /// Whether the model can transcribe the requested recognition language at all.
    pub fn supports_language(self, lang: VoiceLanguage) -> bool {
        match self {
            // Parakeet v3 covers European languages only.
            Self::ParakeetTdtV3 => lang != VoiceLanguage::Japanese,
            _ => true,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VoiceLanguage {
    #[default]
    Auto,
    Japanese,
    English,
}

impl VoiceLanguage {
    /// Language hint passed to the recognizer, or `None` to let the model auto-detect.
    pub fn code(self) -> Option<&'static str> {
        match self {
            Self::Auto => None,
            Self::Japanese => Some("ja"),
            Self::English => Some("en"),
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
pub enum VoiceStatus {
    /// Voice input is opted-out (default). Nothing is downloaded or loaded.
    #[default]
    Disabled,
    /// Voice input is enabled, but no model is downloaded/selected yet.
    NeedsModel,
    /// Model or runtime is currently downloading on the PC host.
    Downloading {
        model: VoiceModelId,
        /// `0.0..=1.0`, or negative when total content length is unknown.
        progress: f32,
    },
    /// Ready to record speech on demand.
    Idle { model: VoiceModelId },
    /// Actively capturing microphone audio.
    Listening,
    /// Running local STT inference and typing recognized text.
    Transcribing,
    /// Recoverable error surfaced clearly to VR and Dashboard.
    Error(String),
}

/// Direction for stepping a monitor or window's display scale.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleStepDirection {
    /// Wider workspace / smaller UI (lower OS DPI, higher monitor resolution, or larger window).
    Decrease,
    /// Larger UI (lower monitor resolution back toward baseline, higher OS DPI, or smaller window).
    Increase,
}

/// The small set of host settings that is intentionally shared with the headset.
///
/// All other host settings (bitrate, sharpening, display-scale state, helper opt-ins and voice
/// configuration) stay on the PC and never cross the wire.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct SharedHostConfig {
    pub max_fps: u32,
    pub max_atlas_resolution: UVec2,
    pub notifications_enabled: bool,
}

impl Default for SharedHostConfig {
    fn default() -> Self {
        Self {
            max_fps: 45,
            max_atlas_resolution: UVec2::new(3840, 2160),
            notifications_enabled: true,
        }
    }
}

/// Overlay control packets sent reliably from PC server to VR client.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum OverlayServerPacket {
    DecoderConfig(OverlayDecoderConfig),
    AtlasLayout(AtlasLayout),
    AvailableSources(Vec<CaptureSourceInfo>),
    SystemStatus(HostSystemStatus),
    Notification(HostNotification),
    HostConfig(SharedHostConfig),
    VoiceStatus(VoiceStatus),
    Error(String),
}

/// Overlay control packets sent reliably from VR client to PC server.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
pub enum OverlayClientPacket {
    RequestSources,
    RequestIdr,
    SetActiveTiles {
        tiles: Vec<(OverlayId, CaptureSourceId)>,
        max_atlas_resolution: UVec2,
        max_fps: u32,
    },
    SetStreamingActive(bool),
    Pointer(OverlayPointerEvent),
    Touch(OverlayTouchEvent),
    Key(OverlayKeyEvent),
    SetMasterVolume {
        volume: f32,
        muted: bool,
    },
    /// Informs the server which hands are currently interacting with an overlay so server-side
    /// hand-tracking gesture synthesis does not leak clicks into SteamVR games.
    SetHandOverlayCapture {
        left: bool,
        right: bool,
    },
    /// Syncs the fields that are intentionally shared between VR and PC. Host-only fields are
    /// never sent from the headset, so they cannot be overwritten by a stale client copy.
    UpdateSharedHostConfig {
        max_fps: u32,
        notifications_enabled: bool,
    },
    /// Starts or stops push-to-toggle voice dictation on the PC host (only when opted in).
    VoiceToggle,
    /// Steps a monitor's or window's display scale wider (`Decrease`) or larger (`Increase`).
    /// All changes are restored automatically on disconnect.
    AdjustSourceScale {
        source_id: CaptureSourceId,
        direction: ScaleStepDirection,
        max_resolution: UVec2,
    },
    /// Restores a monitor or window to its original baseline scale/resolution/size and forgets
    /// any saved per-monitor scale.
    RestoreSourceScale { source_id: CaptureSourceId },
}

/// Returns true if two resolutions share the same aspect ratio within a 1% tolerance
/// (e.g. 1366x768 vs 16:9).
pub fn same_aspect_ratio(a: UVec2, b: UVec2) -> bool {
    if a.x == 0 || a.y == 0 || b.x == 0 || b.y == 0 {
        return false;
    }
    let lhs = a.x as u64 * b.y as u64;
    let rhs = a.y as u64 * b.x as u64;
    lhs.abs_diff(rhs) * 100 <= rhs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn server_packet_roundtrip() {
        let packet = OverlayServerPacket::AtlasLayout(AtlasLayout {
            layout_version: 7,
            atlas_resolution: UVec2::new(2560, 1440),
            tiles: vec![
                AtlasTileLayout {
                overlay_id: OverlayId(1),
                    source_id: CaptureSourceId(1),
                    atlas_rect: AtlasRect {
                        x: 0,
                        y: 0,
                        width: 1920,
                        height: 1080,
                    },
                    source_resolution: UVec2::new(1920, 1080),
                },
                AtlasTileLayout {
                overlay_id: OverlayId(2),
                    source_id: CaptureSourceId(2),
                    atlas_rect: AtlasRect {
                        x: 1920,
                        y: 0,
                        width: 640,
                        height: 480,
                    },
                    source_resolution: UVec2::new(640, 480),
                },
            ],
        });
        let encoded = serde_json::to_vec(&packet).unwrap();
        let decoded: OverlayServerPacket = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, packet);
    }

    #[test]
    fn client_packet_roundtrip() {
        let packet = OverlayClientPacket::Pointer(OverlayPointerEvent::Scroll {
            overlay_id: OverlayId(3),
            uv: Vec2::new(0.25, 0.75),
            delta_x: 0.0,
            delta_y: -1.5,
        });
        let encoded = serde_json::to_vec(&packet).unwrap();
        let decoded: OverlayClientPacket = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(decoded, packet);
    }

    #[test]
    fn shared_host_config_defaults_are_explicit() {
        let cfg = SharedHostConfig::default();
        assert_eq!(cfg.max_fps, 45);
        assert_eq!(cfg.max_atlas_resolution, UVec2::new(3840, 2160));
        assert!(cfg.notifications_enabled);
    }
}
