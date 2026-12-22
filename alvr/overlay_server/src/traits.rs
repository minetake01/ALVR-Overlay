use alvr_common::{anyhow::Result, glam::UVec2};
use alvr_overlay_protocol::{
    AtlasLayout, AudioDeviceVolume, CaptureSourceId, HostNotification, HostSystemStatus,
    OverlayKeyEvent, OverlayPointerEvent,
};
use alvr_session::CodecType;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Platform-owned handle for a capturable source.
///
/// This type never crosses the wire; it stays inside the host and may contain OS-specific handles.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CaptureSourceKey {
    Monitor { device_name: String },
    Window { hwnd: u64 },
}

/// A capturable source as reported by a platform backend, before the runtime assigns a stable
/// opaque [`CaptureSourceId`].
#[derive(Clone, Debug)]
pub struct PlatformCaptureSource {
    pub key: CaptureSourceKey,
    /// Stable host-side identity used to assign [`CaptureSourceId`] across enumerations.
    pub stable_key: String,
    pub title: String,
    pub resolution: UVec2,
    pub is_primary: bool,
}

/// Encoded bitstream unit returned by an `EncoderBackend`.
pub struct EncodedOverlayFrame {
    pub codec: CodecType,
    pub csd_0: Option<Vec<u8>>,
    pub payload: Vec<u8>,
    pub is_idr: bool,
}

/// Opaque handles for the current atlas frame. The capture and encoder backends are created by the
/// same platform factory, so only that platform knows how to interpret these handles.
#[derive(Clone, Copy)]
pub struct NativeFrame {
    pub texture: *mut std::ffi::c_void,
    pub device: *mut std::ffi::c_void,
}

/// Abstract desktop/window capture + atlas compositing backend.
///
/// The current implementation is Windows DXGI Desktop Duplication (+ optional WGC); future
/// backends can reuse the platform-neutral source and frame contracts.
pub trait CaptureBackend: Send {
    fn enumerate_sources(&mut self) -> Result<Vec<PlatformCaptureSource>>;

    /// Reconfigures the active atlas layout (monitors/windows to composite into the single atlas).
    fn configure_atlas(
        &mut self,
        layout: &AtlasLayout,
        source_keys: &HashMap<CaptureSourceId, CaptureSourceKey>,
    ) -> Result<()>;

    /// Releases all active monitor/window capture sessions (used when clearing tiles or rolling back
    /// after a failed pipeline reconfiguration).
    fn clear_atlas(&mut self);

    /// Sets the optional backend-specific pre-encode sharpening strength (`0.0..=1.0`).
    /// Platforms without such a filter may ignore it.
    fn set_sharpening(&mut self, _strength: f32) {}

    /// Acquires newly updated frames for active sources and composites them into the atlas surface.
    /// Returns `true` if any tile changed since the previous call (dirty frame).
    fn acquire_and_composite(&mut self, timeout_ms: u32) -> Result<bool>;

    /// Opaque handles for the atlas texture and its owning device.
    fn atlas_native_frame(&self) -> NativeFrame;

    /// Maps a source to its desktop virtual-screen rectangle `(x, y, width, height)` for pointer injection.
    fn source_desktop_rect(&self, source: &CaptureSourceKey) -> Option<(i32, i32, u32, u32)>;
}

/// Abstract hardware video encoder backend for the packed overlay atlas.
///
/// The encoder must be created by the same platform factory as the capture backend that produced
/// [`NativeFrame`].
pub trait EncoderBackend: Send {
    fn reconfigure(
        &mut self,
        frame: NativeFrame,
        resolution: UVec2,
        codec: CodecType,
        max_fps: u32,
        bitrate_bps: u32,
    ) -> Result<()>;

    fn encode(
        &mut self,
        frame: NativeFrame,
        force_idr: bool,
    ) -> Result<Option<EncodedOverlayFrame>>;
}

/// Finger contact resolved to a virtual-desktop pixel.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum DesktopTouchEvent {
    Down { contact: u32, position: (i32, i32) },
    Move { contact: u32, position: (i32, i32) },
    Up { contact: u32 },
}

/// Abstract OS mouse / touch / keyboard injection backend.
pub trait InputInjector: Send {
    fn inject_pointer(
        &mut self,
        event: OverlayPointerEvent,
        target_desktop_rect: (i32, i32, u32, u32),
    ) -> Result<()>;

    fn inject_touch(&mut self, event: DesktopTouchEvent) -> Result<()>;

    fn inject_key(&mut self, event: OverlayKeyEvent) -> Result<()>;
}

/// Platform-specific extension for forwarding input to an opt-in elevated helper.
/// Kept out of [`InputInjector`] so the generic input contract stays OS-independent.
pub trait InputRelayControl: Send {
    fn set_elevated_relay(&mut self, enabled: bool);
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
