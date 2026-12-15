use crate::{
    nal::parse_annex_b_frame,
    traits::{EncodedOverlayFrame, EncoderBackend, NativeFrame},
};
use alvr_common::{
    anyhow::{Result, bail},
    glam::UVec2,
};
use alvr_session::CodecType;
use std::ffi::{CStr, c_char, c_void};

#[repr(C)]
struct OverlayNvencHandle {
    _private: [u8; 0],
}

type OverlayPacketCallback =
    unsafe extern "C" fn(user_data: *mut c_void, data: *const u8, len: usize);

unsafe extern "C" {
    fn overlay_nvenc_create(
        device: *mut c_void,
        width: u32,
        height: u32,
        codec: u32,
        max_fps: u32,
        bitrate_bps: u32,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut OverlayNvencHandle;

    fn overlay_nvenc_encode(
        handle: *mut OverlayNvencHandle,
        source_texture: *mut c_void,
        force_idr: i32,
        callback: OverlayPacketCallback,
        user_data: *mut c_void,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> i32;

    fn overlay_nvenc_destroy(handle: *mut OverlayNvencHandle);
}

unsafe extern "C" fn collect_packet_cb(user_data: *mut c_void, data: *const u8, len: usize) {
    let out = unsafe { &mut *(user_data as *mut Vec<u8>) };
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    out.extend_from_slice(slice);
}

fn read_err_buf(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

pub struct NvencEncoderBackend {
    handle: *mut OverlayNvencHandle,
    codec: CodecType,
    resolution: UVec2,
}

// Handle is exclusively owned and accessed from the single OverlayServerRuntime thread.
unsafe impl Send for NvencEncoderBackend {}

impl Default for NvencEncoderBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl NvencEncoderBackend {
    pub fn new() -> Self {
        Self {
            handle: std::ptr::null_mut(),
            codec: CodecType::Hevc,
            resolution: UVec2::ZERO,
        }
    }

    fn destroy(&mut self) {
        if !self.handle.is_null() {
            unsafe { overlay_nvenc_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl Drop for NvencEncoderBackend {
    fn drop(&mut self) {
        self.destroy();
    }
}

impl EncoderBackend for NvencEncoderBackend {
    fn reconfigure(
        &mut self,
        frame: NativeFrame,
        resolution: UVec2,
        codec: CodecType,
        max_fps: u32,
        bitrate_bps: u32,
    ) -> Result<()> {
        self.destroy();

        let codec_id = match codec {
            CodecType::H264 => 0,
            CodecType::Hevc => 1,
            CodecType::AV1 => {
                bail!("Overlay NVENC backend supports H.264 and HEVC for Quest 2 compatibility")
            }
        };

        let mut err_buf = [0 as c_char; 512];
        let handle = unsafe {
            overlay_nvenc_create(
                frame.device,
                resolution.x,
                resolution.y,
                codec_id,
                max_fps.clamp(1, 120),
                bitrate_bps,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        if handle.is_null() {
            bail!(
                "Failed to initialize overlay NVENC encoder ({}x{}, {:?}): {}",
                resolution.x,
                resolution.y,
                codec,
                read_err_buf(&err_buf)
            );
        }

        self.handle = handle;
        self.codec = codec;
        self.resolution = resolution;
        Ok(())
    }

    fn encode(
        &mut self,
        frame: NativeFrame,
        force_idr: bool,
    ) -> Result<Option<EncodedOverlayFrame>> {
        if self.handle.is_null() {
            bail!("Overlay NVENC encoder is not initialized");
        }

        let mut encoded_bytes = Vec::<u8>::with_capacity(64 * 1024);
        let mut err_buf = [0 as c_char; 512];

        let status = unsafe {
            overlay_nvenc_encode(
                self.handle,
                frame.texture,
                i32::from(force_idr),
                collect_packet_cb,
                (&mut encoded_bytes as *mut Vec<u8>).cast(),
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };

        if status != 0 {
            bail!("Overlay NVENC encode failed: {}", read_err_buf(&err_buf));
        }

        if encoded_bytes.is_empty() {
            return Ok(None);
        }

        let parsed = parse_annex_b_frame(self.codec, &encoded_bytes);
        if parsed.payload.is_empty() {
            return Ok(None);
        }

        Ok(Some(EncodedOverlayFrame {
            codec: self.codec,
            csd_0: parsed.csd_0,
            payload: parsed.payload,
            is_idr: parsed.is_idr || force_idr,
        }))
    }
}
