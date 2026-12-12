use alvr_common::{anyhow::Result, glam::UVec2};
use alvr_overlay_protocol::{
    AtlasLayout, AudioDeviceVolume, CaptureSourceId, CaptureSourceInfo, HostNotification,
    HostSystemStatus, OverlayKeyEvent, OverlayPointerEvent,
};
use alvr_session::CodecType;

/// Encoded bitstream unit returned by an `EncoderBackend`.
pub struct EncodedOverlayFrame {
    pub codec: CodecType,
    pub csd_0: Option<Vec<u8>>,
    pub payload: Vec<u8>,
    pub is_idr: bool,
}

/// Abstract desktop/window capture + atlas compositing backend.
///
/// Initial implementation: Windows DXGI Desktop Duplication (+ optional WGC) on D3D11.
/// Future implementations: Linux PipeWire / DMA-BUF, macOS ScreenCaptureKit.
pub trait CaptureBackend: Send {
    fn enumerate_sources(&mut self) -> Result<Vec<CaptureSourceInfo>>;

    /// Reconfigures the active atlas layout (monitors/windows to composite into the single atlas).
    fn configure_atlas(&mut self, layout: &AtlasLayout) -> Result<()>;

    /// Releases all active monitor/window capture sessions (used when clearing tiles or rolling back
    /// after a failed pipeline reconfiguration).
    fn clear_atlas(&mut self);

    /// Sets pre-encode Contrast Adaptive Sharpening (CAS) strength (`0.0..=1.0`).
    fn set_sharpening(&mut self, _strength: f32) {}

    /// Acquires newly updated frames for active sources and composites them into the atlas surface.
    /// Returns `true` if any tile changed since the previous call (dirty frame).
    fn acquire_and_composite(&mut self, timeout_ms: u32) -> Result<bool>;

    /// Opaque platform GPU texture pointer (`ID3D11Texture2D*` on Windows) for zero-copy encoding.
    fn atlas_native_texture(&self) -> *mut std::ffi::c_void;

    /// Opaque platform GPU device pointer (`ID3D11Device*` on Windows) owning the atlas texture.
    fn native_device(&self) -> *mut std::ffi::c_void;

    /// Maps a source to its desktop virtual-screen rectangle `(x, y, width, height)` for pointer injection.
    fn source_desktop_rect(&self, source: &CaptureSourceId) -> Option<(i32, i32, u32, u32)>;
}

/// Abstract hardware video encoder backend for the packed overlay atlas.
///
/// Initial implementation: NVIDIA NVENC (D3D11 direct).
/// Future implementations: AMD AMF, Intel VPL, Linux VAAPI / NVENC.
pub trait EncoderBackend: Send {
    fn reconfigure(
        &mut self,
        native_device: *mut std::ffi::c_void,
        resolution: UVec2,
        codec: CodecType,
        max_fps: u32,
        bitrate_bps: u32,
    ) -> Result<()>;

    fn encode(
        &mut self,
        native_texture: *mut std::ffi::c_void,
        force_idr: bool,
    ) -> Result<Option<EncodedOverlayFrame>>;
}

/// Abstract OS mouse / keyboard injection backend.
pub trait InputInjector: Send {
    fn inject_pointer(
        &mut self,
        event: OverlayPointerEvent,
        target_desktop_rect: (i32, i32, u32, u32),
    ) -> Result<()>;

    fn inject_key(&mut self, event: OverlayKeyEvent) -> Result<()>;

    /// Enables/disables forwarding input to the opt-in elevated input helper (if supported).
    fn set_elevated_relay(&mut self, _enabled: bool) {}
}

/// Abstract host system status (volume, battery, clock) backend.
pub trait SystemStatusBackend: Send {
    fn query_status(&mut self) -> HostSystemStatus;
    fn set_master_volume(&mut self, volume: AudioDeviceVolume) -> Result<()>;
}

/// Abstract host OS notification listener backend.
pub trait NotificationBackend: Send {
    fn drain_notifications(&mut self) -> Vec<HostNotification>;
}
