pub mod atlas;
pub mod display_mode;
pub mod host_config;
pub mod nal;
pub mod runtime;
pub mod traits;
pub mod upscaler_assets;
pub mod voice;

#[cfg(windows)]
pub mod win32;

pub use runtime::{OverlayServerCallbacks, OverlayServerRuntime, PlatformBackends};

use alvr_common::anyhow::Result;
use alvr_session::CodecType;
use std::path::PathBuf;

/// Starts the platform-appropriate overlay server runtime.
///
/// Currently implemented for Windows + NVIDIA NVENC; other OS/GPU backends plug in via
/// [`traits::CaptureBackend`] and [`traits::EncoderBackend`].
pub fn start_default_runtime(
    codec: CodecType,
    config_dir: PathBuf,
    executables_dir: PathBuf,
    callbacks: OverlayServerCallbacks,
) -> OverlayServerRuntime {
    let config_dir_for_factory = config_dir.clone();
    OverlayServerRuntime::start(codec, config_dir, callbacks, move || {
        create_platform_backends(config_dir_for_factory, executables_dir)
    })
}

#[cfg(windows)]
fn create_platform_backends(
    _config_dir: PathBuf,
    executables_dir: PathBuf,
) -> Result<PlatformBackends> {
    let (input, input_relay) =
        win32::elevated_input::RelayInputInjector::new_with_control(&executables_dir);
    Ok(PlatformBackends {
        capture: Box::new(win32::capture_dxgi::DxgiCaptureBackend::new()?),
        encoder: Box::new(win32::nvenc::NvencEncoderBackend::new()),
        input: Box::new(input),
        input_relay: Some(Box::new(input_relay)),
        system: Box::new(win32::system::Win32SystemStatusBackend::new()),
        notifications: Box::new(win32::notifications::Win32NotificationBackend::new()),
    })
}

#[cfg(not(windows))]
fn create_platform_backends(
    _config_dir: PathBuf,
    _executables_dir: PathBuf,
) -> Result<PlatformBackends> {
    alvr_common::anyhow::bail!(
        "Overlay server backend is currently implemented for Windows + NVIDIA NVENC only"
    )
}

#[cfg(all(test, windows))]
mod hardware_tests {
    use super::*;
    use crate::{
        atlas::AtlasPacker,
        traits::{CaptureBackend, EncoderBackend, NativeFrame},
    };
    use alvr_common::glam::UVec2;
    use alvr_overlay_protocol::{CaptureSourceId, OverlayId};
    use std::collections::HashMap;

    /// Hardware integration smoke test: captures a real desktop monitor via DXGI DD,
    /// blits into the D3D11 atlas on NVIDIA, and encodes a real HEVC IDR frame via NVENC.
    #[test]
    #[ignore = "requires interactive Windows desktop session and NVIDIA GPU"]
    fn live_dxgi_atlas_and_nvenc_hevc_idr_smoke() {
        let mut capture = win32::capture_dxgi::DxgiCaptureBackend::new()
            .expect("DxgiCaptureBackend::new failed");
        let sources = capture
            .enumerate_sources()
            .expect("enumerate_sources failed");
        assert!(!sources.is_empty(), "No monitors found");
        let primary = sources
            .iter()
            .find(|s| s.is_primary)
            .unwrap_or(&sources[0]);
        eprintln!(
            "Enumerated {} monitor(s); testing primary: {} ({}x{})",
            sources.len(),
            primary.title,
            primary.resolution.x,
            primary.resolution.y
        );

        let mut packer = AtlasPacker::default();
        let primary_id = CaptureSourceId(1);
        let mut source_keys = HashMap::new();
        source_keys.insert(primary_id, primary.key.clone());
        let layout = packer
            .pack(
                &[(OverlayId(1), primary_id, primary.resolution)],
                UVec2::new(2560, 1440),
            )
            .expect("AtlasPacker::pack failed");

        capture
            .configure_atlas(&layout, &source_keys)
            .expect("configure_atlas failed");

        // Poll up to 20 times to acquire at least one initial desktop frame.
        let mut acquired = false;
        for _ in 0..20 {
            if capture
                .acquire_and_composite(50)
                .expect("acquire_and_composite failed")
            {
                acquired = true;
                break;
            }
        }
        eprintln!("DXGI initial frame acquired: {acquired}");

        let mut encoder = win32::nvenc::NvencEncoderBackend::new();
        encoder
            .reconfigure(
                capture.atlas_native_frame(),
                layout.atlas_resolution,
                CodecType::Hevc,
                60,
                20_000_000,
            )
            .expect("NVENC reconfigure failed");

        let frame = encoder
            .encode(capture.atlas_native_frame(), true)
            .expect("NVENC encode failed")
            .expect("NVENC returned empty packet for forced IDR");

        assert!(frame.is_idr, "Expected IDR frame");
        assert!(
            frame.csd_0.as_ref().is_some_and(|c| !c.is_empty()),
            "Expected non-empty HEVC VPS/SPS/PPS csd_0"
        );
        assert!(
            frame.payload.len() > 64,
            "Expected non-trivial encoded bitstream, got {} bytes",
            frame.payload.len()
        );
        eprintln!(
            "Encoded live HEVC IDR frame: atlas={}x{}, csd={} bytes, payload={} bytes",
            layout.atlas_resolution.x,
            layout.atlas_resolution.y,
            frame.csd_0.as_ref().unwrap().len(),
            frame.payload.len()
        );
    }

    /// Verifies D3D11 device + atlas texture creation + NVENC HEVC IDR encode directly on the
    /// NVIDIA GPU without requiring an active interactive desktop session for DXGI duplication.
    #[test]
    #[ignore = "requires NVIDIA GPU with NVENC"]
    fn live_nvenc_hevc_idr_smoke() {
        use windows::Win32::Graphics::Direct3D11::{
            D3D11_BIND_RENDER_TARGET, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT, ID3D11Device,
        };
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::core::Interface;

        let capture = win32::capture_dxgi::DxgiCaptureBackend::new()
            .expect("DxgiCaptureBackend::new failed");
        let dev_ptr = capture.atlas_native_frame().device;
        assert!(!dev_ptr.is_null());

        let device: ID3D11Device = unsafe {
            let borrowed = ID3D11Device::from_raw_borrowed(&dev_ptr).unwrap();
            borrowed.clone()
        };

        let desc = D3D11_TEXTURE2D_DESC {
            Width: 1920,
            Height: 1088,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: D3D11_BIND_RENDER_TARGET.0 as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };
        let mut tex = None;
        unsafe { device.CreateTexture2D(&desc, None, Some(&mut tex)) }.unwrap();
        let tex = tex.unwrap();

        let mut encoder = win32::nvenc::NvencEncoderBackend::new();
        encoder
            .reconfigure(
                capture.atlas_native_frame(),
                UVec2::new(1920, 1088),
                CodecType::Hevc,
                60,
                20_000_000,
            )
            .expect("NVENC reconfigure failed");

        let frame = encoder
            .encode(
                NativeFrame {
                    texture: tex.as_raw(),
                    device: dev_ptr,
                },
                true,
            )
            .expect("NVENC encode failed")
            .expect("NVENC returned empty packet");

        assert!(frame.is_idr);
        assert!(frame.csd_0.as_ref().is_some_and(|c| !c.is_empty()));
        assert!(frame.payload.len() > 64);
        eprintln!(
            "Live RTX NVENC HEVC IDR verified: 1920x1088, csd={} bytes, payload={} bytes",
            frame.csd_0.as_ref().unwrap().len(),
            frame.payload.len()
        );
    }
}
