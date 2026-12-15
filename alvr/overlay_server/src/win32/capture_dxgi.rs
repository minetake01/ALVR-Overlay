use crate::{
    traits::{CaptureBackend, CaptureSourceKey, NativeFrame, PlatformCaptureSource},
    win32::capture_wgc::{ActiveWgcWindowTile, enumerate_capturable_windows},
};
use alvr_common::{
    anyhow::{Context, Result, anyhow, bail},
    glam::UVec2,
    info, warn,
};
use alvr_overlay_protocol::{AtlasLayout, AtlasRect, CaptureSourceId};
use std::collections::HashMap;
use windows::{
    Win32::{
        Foundation::{HMODULE, RECT},
        Graphics::{
            Direct3D::{
                D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_0,
                D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP,
                Fxc::D3DCompile,
            },
            Direct3D11::{
                D3D11_BIND_CONSTANT_BUFFER, D3D11_BIND_RENDER_TARGET, D3D11_BIND_SHADER_RESOURCE,
                D3D11_BLEND_DESC, D3D11_BLEND_INV_SRC_ALPHA, D3D11_BLEND_ONE, D3D11_BLEND_OP_ADD,
                D3D11_BLEND_SRC_ALPHA, D3D11_BUFFER_DESC, D3D11_COLOR_WRITE_ENABLE_ALL,
                D3D11_CPU_ACCESS_READ, D3D11_CPU_ACCESS_WRITE, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                D3D11_FILTER_MIN_MAG_MIP_LINEAR, D3D11_MAP_READ, D3D11_MAP_WRITE_DISCARD,
                D3D11_MAPPED_SUBRESOURCE, D3D11_RENDER_TARGET_BLEND_DESC, D3D11_SAMPLER_DESC,
                D3D11_SDK_VERSION, D3D11_TEXTURE_ADDRESS_CLAMP, D3D11_TEXTURE2D_DESC,
                D3D11_USAGE_DEFAULT, D3D11_USAGE_DYNAMIC, D3D11_USAGE_STAGING, D3D11_VIEWPORT,
                D3D11CreateDevice, ID3D11BlendState, ID3D11Buffer, ID3D11Device,
                ID3D11DeviceContext, ID3D11PixelShader, ID3D11RenderTargetView,
                ID3D11SamplerState, ID3D11ShaderResourceView, ID3D11Texture2D, ID3D11VertexShader,
            },
            Dxgi::{
                Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC},
                CreateDXGIFactory1, DXGI_ERROR_ACCESS_LOST, DXGI_ERROR_NOT_FOUND,
                DXGI_ERROR_WAIT_TIMEOUT, DXGI_OUTDUPL_FRAME_INFO, DXGI_OUTDUPL_POINTER_SHAPE_INFO,
                DXGI_OUTDUPL_POINTER_SHAPE_TYPE_COLOR,
                DXGI_OUTDUPL_POINTER_SHAPE_TYPE_MASKED_COLOR,
                DXGI_OUTDUPL_POINTER_SHAPE_TYPE_MONOCHROME, IDXGIAdapter1, IDXGIFactory1,
                IDXGIOutput1, IDXGIOutputDuplication, IDXGIResource,
            },
        },
        System::StationsAndDesktops::{CloseDesktop, DESKTOP_ACCESS_FLAGS, OpenInputDesktop, SetThreadDesktop},
        UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetThreadDpiAwarenessContext},
    },
    core::Interface,
};

const NVIDIA_VENDOR_ID: u32 = 0x10DE;

#[repr(C)]
#[derive(Clone, Copy)]
struct BlitConstants {
    src_size: [f32; 2],
    dst_size: [f32; 2],
    cas_strength: f32,
    is_cursor: u32,
    _pad: [f32; 2],
}

const BLIT_HLSL: &str = r#"
Texture2D srcTex : register(t0);
SamplerState srcSampler : register(s0);

cbuffer BlitParams : register(b0) {
    float2 srcSize;
    float2 dstSize;
    float  casStrength;
    uint   isCursor;
    float2 _pad;
};

struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut vs_main(uint vid : SV_VertexID) {
    VSOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return o;
}

static const float PI = 3.14159265359;

float lanczos2_weight(float x) {
    float ax = abs(x);
    if (ax < 1e-5) {
        return 1.0;
    }
    if (ax >= 2.0) {
        return 0.0;
    }
    float px = PI * ax;
    return (sin(px) / px) * (sin(px * 0.5) / (px * 0.5));
}

float3 sample_lanczos2(float2 uv) {
    float2 coord = uv * srcSize - 0.5;
    int2 base = int2(floor(coord));
    float2 f = coord - float2(base);
    int2 maxCoord = max(int2(srcSize) - 1, int2(0, 0));

    float wx[4];
    float wy[4];
    [unroll] for (int i = 0; i < 4; ++i) {
        wx[i] = lanczos2_weight(float(i - 1) - f.x);
        wy[i] = lanczos2_weight(float(i - 1) - f.y);
    }

    float3 sum = float3(0.0, 0.0, 0.0);
    float wsum = 0.0;
    [unroll] for (int y = 0; y < 4; ++y) {
        int sy = clamp(base.y + y - 1, 0, maxCoord.y);
        [unroll] for (int x = 0; x < 4; ++x) {
            int sx = clamp(base.x + x - 1, 0, maxCoord.x);
            float w = wx[x] * wy[y];
            sum += srcTex.Load(int3(sx, sy, 0)).rgb * w;
            wsum += w;
        }
    }
    return saturate(sum / max(wsum, 1e-5));
}

float3 sample_filtered(float2 uv) {
    if (abs(srcSize.x - dstSize.x) < 0.5 && abs(srcSize.y - dstSize.y) < 0.5) {
        int2 p = clamp(int2(uv * srcSize), int2(0, 0), max(int2(srcSize) - 1, int2(0, 0)));
        return srcTex.Load(int3(p, 0)).rgb;
    }
    return sample_lanczos2(uv);
}

float4 ps_main(VSOut i) : SV_Target {
    if (isCursor != 0) {
        return srcTex.Sample(srcSampler, i.uv);
    }

    float3 c = sample_filtered(i.uv);
    if (casStrength <= 0.001) {
        return float4(c, 1.0);
    }

    // Pre-encode 5-tap AMD FidelityFX Contrast Adaptive Sharpening (CAS) in destination pixel space.
    float2 invDst = 1.0 / max(dstSize, float2(1.0, 1.0));
    float3 n = sample_filtered(saturate(i.uv + float2(0.0, -invDst.y)));
    float3 s = sample_filtered(saturate(i.uv + float2(0.0,  invDst.y)));
    float3 w = sample_filtered(saturate(i.uv + float2(-invDst.x, 0.0)));
    float3 e = sample_filtered(saturate(i.uv + float2( invDst.x, 0.0)));

    float3 mn = min(c, min(min(n, s), min(w, e)));
    float3 mx = max(c, max(max(n, s), max(w, e)));
    float3 amp = sqrt(saturate(min(mn, 1.0 - mx) / max(mx, 1e-4)));
    float peak = -1.0 / lerp(8.0, 5.0, saturate(casStrength));
    float3 weight = amp * peak;

    float3 sharpened = saturate((c + (n + s + w + e) * weight) / (1.0 + 4.0 * weight));
    return float4(sharpened, 1.0);
}
"#;

#[derive(Clone)]
struct MonitorDescriptor {
    key: CaptureSourceKey,
    title: String,
    adapter_index: u32,
    output_index: u32,
    adapter_vendor_id: u32,
    desktop_rect: RECT,
    is_primary: bool,
}

impl MonitorDescriptor {
    fn resolution(&self) -> UVec2 {
        UVec2::new(
            (self.desktop_rect.right - self.desktop_rect.left).max(0) as u32,
            (self.desktop_rect.bottom - self.desktop_rect.top).max(0) as u32,
        )
    }
}

struct CursorState {
    visible: bool,
    pos_x: i32,
    pos_y: i32,
    width: u32,
    height: u32,
    texture: Option<ID3D11Texture2D>,
    srv: Option<ID3D11ShaderResourceView>,
    rgba_buf: Vec<u8>,
}

impl Default for CursorState {
    fn default() -> Self {
        Self {
            visible: false,
            pos_x: 0,
            pos_y: 0,
            width: 0,
            height: 0,
            texture: None,
            srv: None,
            rgba_buf: Vec::new(),
        }
    }
}

struct ActiveMonitorTile {
    descriptor: MonitorDescriptor,
    /// One or more destination rects in the atlas (deduplicates DXGI `DuplicateOutput` when the
    /// same monitor is assigned to multiple overlay panels).
    atlas_rects: Vec<AtlasRect>,
    /// When the monitor is attached to a non-NVIDIA adapter (e.g., integrated AMD GPU on a
    /// hybrid system), we duplicate on that adapter's D3D11 device and stage into the NVIDIA atlas.
    capture_device: ID3D11Device,
    capture_context: ID3D11DeviceContext,
    is_same_device: bool,
    duplication: Option<IDXGIOutputDuplication>,
    /// Latest acquired texture on the NVIDIA atlas device for blitting into the atlas.
    nvidia_source_tex: Option<ID3D11Texture2D>,
    nvidia_source_srv: Option<ID3D11ShaderResourceView>,
    /// CPU staging texture on capture adapter (only used for cross-adapter hybrid GPU monitors).
    cross_adapter_staging: Option<ID3D11Texture2D>,
    cursor: CursorState,
    has_ever_acquired: bool,
}

/// Ensures `IDXGIOutputDuplication::ReleaseFrame` is always invoked even on early `?` returns.
struct FrameReleaseGuard<'a>(&'a IDXGIOutputDuplication);

impl Drop for FrameReleaseGuard<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = self.0.ReleaseFrame();
        }
    }
}

pub struct DxgiCaptureBackend {
    factory: IDXGIFactory1,
    nv_adapter_index: u32,
    nv_device: ID3D11Device,
    nv_context: ID3D11DeviceContext,
    vs: ID3D11VertexShader,
    ps: ID3D11PixelShader,
    sampler: ID3D11SamplerState,
    alpha_blend: ID3D11BlendState,
    blit_cbuf: ID3D11Buffer,
    cas_strength: f32,
    atlas_tex: Option<ID3D11Texture2D>,
    atlas_rtv: Option<ID3D11RenderTargetView>,
    atlas_resolution: UVec2,
    monitors: Vec<MonitorDescriptor>,
    active_tiles: Vec<ActiveMonitorTile>,
    active_wgc_tiles: Vec<ActiveWgcWindowTile>,
    source_rects: HashMap<CaptureSourceKey, (i32, i32, u32, u32)>,
    force_composite_once: bool,
}

// Exclusively owned by OverlayServerRuntime worker thread.
unsafe impl Send for DxgiCaptureBackend {}

impl DxgiCaptureBackend {
    pub fn new() -> Result<Self> {
        let factory: IDXGIFactory1 =
            unsafe { CreateDXGIFactory1() }.context("Failed to create DXGI factory")?;

        let (nv_adapter_index, nv_adapter) = find_nvidia_adapter(&factory)?;
        let (nv_device, nv_context) = create_d3d11_device(&nv_adapter)
            .context("Failed to create D3D11 device on NVIDIA adapter")?;

        let (vs, ps, sampler, alpha_blend, blit_cbuf) = create_blit_pipeline(&nv_device)?;

        let mut backend = Self {
            factory,
            nv_adapter_index,
            nv_device,
            nv_context,
            vs,
            ps,
            sampler,
            alpha_blend,
            blit_cbuf,
            cas_strength: 0.50,
            atlas_tex: None,
            atlas_rtv: None,
            atlas_resolution: UVec2::ZERO,
            monitors: Vec::new(),
            active_tiles: Vec::new(),
            active_wgc_tiles: Vec::new(),
            source_rects: HashMap::new(),
            force_composite_once: false,
        };

        backend.refresh_monitors()?;
        Ok(backend)
    }

    fn refresh_monitors(&mut self) -> Result<()> {
        self.monitors.clear();
        self.source_rects.clear();

        let mut global_monitor_idx = 0u32;
        let mut adapter_idx = 0u32;
        loop {
            let adapter = match unsafe { self.factory.EnumAdapters1(adapter_idx) } {
                Ok(a) => a,
                Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
                Err(e) => return Err(e).context("EnumAdapters1 failed"),
            };

            let adapter_desc = unsafe { adapter.GetDesc1() }?;
            let mut output_idx = 0u32;
            loop {
                let output = match unsafe { adapter.EnumOutputs(output_idx) } {
                    Ok(o) => o,
                    Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => break,
                    Err(e) => return Err(e).context("EnumOutputs failed"),
                };

                let desc = unsafe { output.GetDesc() }?;
                if desc.AttachedToDesktop.as_bool() {
                    let device_name = utf16_to_string(&desc.DeviceName);
                    let rect = desc.DesktopCoordinates;
                    let width = (rect.right - rect.left).max(0) as u32;
                    let height = (rect.bottom - rect.top).max(0) as u32;
                    let is_primary = rect.left == 0 && rect.top == 0;
                    let key = CaptureSourceKey::Monitor {
                        device_name: device_name.clone(),
                    };

                    let title = if is_primary {
                        format!("Display {} (Primary {}x{})", global_monitor_idx + 1, width, height)
                    } else {
                        format!("Display {} ({}x{})", global_monitor_idx + 1, width, height)
                    };

                    self.source_rects
                        .insert(key.clone(), (rect.left, rect.top, width, height));
                    self.monitors.push(MonitorDescriptor {
                        key,
                        title,
                        adapter_index: adapter_idx,
                        output_index: output_idx,
                        adapter_vendor_id: adapter_desc.VendorId,
                        desktop_rect: rect,
                        is_primary,
                    });
                    global_monitor_idx += 1;
                }
                output_idx += 1;
            }
            adapter_idx += 1;
        }

        if self.monitors.is_empty() {
            bail!("No desktop monitors attached to any DXGI output");
        }
        Ok(())
    }

    fn ensure_atlas_texture(&mut self, resolution: UVec2) -> Result<()> {
        if self.atlas_resolution == resolution && self.atlas_tex.is_some() {
            return Ok(());
        }

        let desc = D3D11_TEXTURE2D_DESC {
            Width: resolution.x,
            Height: resolution.y,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DEFAULT,
            BindFlags: (D3D11_BIND_RENDER_TARGET.0 | D3D11_BIND_SHADER_RESOURCE.0) as u32,
            CPUAccessFlags: 0,
            MiscFlags: 0,
        };

        let mut tex = None;
        unsafe { self.nv_device.CreateTexture2D(&desc, None, Some(&mut tex)) }
            .context("Failed to create overlay atlas texture")?;
        let tex = tex.ok_or_else(|| anyhow!("CreateTexture2D returned null atlas texture"))?;

        let mut rtv = None;
        unsafe { self.nv_device.CreateRenderTargetView(&tex, None, Some(&mut rtv)) }
            .context("Failed to create overlay atlas RTV")?;
        let rtv = rtv.ok_or_else(|| anyhow!("CreateRenderTargetView returned null RTV"))?;

        // Clear atlas to opaque black so padding areas between tiles are deterministic.
        unsafe {
            self.nv_context
                .ClearRenderTargetView(&rtv, &[0.0, 0.0, 0.0, 1.0]);
        }

        self.atlas_tex = Some(tex);
        self.atlas_rtv = Some(rtv);
        self.atlas_resolution = resolution;
        Ok(())
    }

    fn create_duplication(
        &self,
        desc: &MonitorDescriptor,
        device: &ID3D11Device,
    ) -> Result<IDXGIOutputDuplication> {
        // DESKTOP_ALL_ACCESS (0x01FF): never downgrade the worker thread's desktop handle to
        // read-only rights, because subsequent WGC CreateForWindow calls on this thread create
        // internal CoreMessaging windows and FailFast (0xE0464645) without DESKTOP_CREATEWINDOW.
        const DESKTOP_ALL_ACCESS: u32 = 0x01FF;
        unsafe {
            SetThreadDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            if let Ok(desktop) = OpenInputDesktop(
                windows::Win32::System::StationsAndDesktops::DESKTOP_CONTROL_FLAGS(0),
                false,
                DESKTOP_ACCESS_FLAGS(DESKTOP_ALL_ACCESS),
            ) {
                let _ = SetThreadDesktop(desktop);
                let _ = CloseDesktop(desktop);
            }
        }
        let adapter = unsafe { self.factory.EnumAdapters1(desc.adapter_index) }?;
        let output = unsafe { adapter.EnumOutputs(desc.output_index) }?;
        let output1: IDXGIOutput1 = output.cast()?;
        unsafe { output1.DuplicateOutput(device) }.with_context(|| {
            format!(
                "IDXGIOutput1::DuplicateOutput failed for {} (adapter {}, vendor 0x{:04X})",
                desc.title, desc.adapter_index, desc.adapter_vendor_id
            )
        })
    }

    fn update_blit_constants(
        &self,
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        is_cursor: bool,
    ) {
        let constants = BlitConstants {
            src_size: [src_w.max(1) as f32, src_h.max(1) as f32],
            dst_size: [dst_w.max(1) as f32, dst_h.max(1) as f32],
            cas_strength: if is_cursor { 0.0 } else { self.cas_strength },
            is_cursor: u32::from(is_cursor),
            _pad: [0.0, 0.0],
        };
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        unsafe {
            if self
                .nv_context
                .Map(
                    &self.blit_cbuf,
                    0,
                    D3D11_MAP_WRITE_DISCARD,
                    0,
                    Some(&mut mapped),
                )
                .is_ok()
            {
                std::ptr::write(mapped.pData.cast::<BlitConstants>(), constants);
                self.nv_context.Unmap(&self.blit_cbuf, 0);
            }
            self.nv_context
                .PSSetConstantBuffers(0, Some(&[Some(self.blit_cbuf.clone())]));
        }
    }

    fn blit_tile_and_cursor(&self, tile: &ActiveMonitorTile) {
        let Some(rtv) = &self.atlas_rtv else {
            return;
        };
        let Some(srv) = &tile.nvidia_source_srv else {
            return;
        };
        let (src_w, src_h) = if let Some(tex) = &tile.nvidia_source_tex {
            let mut d = D3D11_TEXTURE2D_DESC::default();
            unsafe { tex.GetDesc(&mut d) };
            (d.Width, d.Height)
        } else {
            let r = tile.descriptor.resolution();
            (r.x, r.y)
        };

        for atlas_rect in &tile.atlas_rects {
            let viewport = D3D11_VIEWPORT {
                TopLeftX: atlas_rect.x as f32,
                TopLeftY: atlas_rect.y as f32,
                Width: atlas_rect.width as f32,
                Height: atlas_rect.height as f32,
                MinDepth: 0.0,
                MaxDepth: 1.0,
            };

            self.update_blit_constants(src_w, src_h, atlas_rect.width, atlas_rect.height, false);

            unsafe {
                self.nv_context
                    .OMSetRenderTargets(Some(&[Some(rtv.clone())]), None);
                self.nv_context.OMSetBlendState(None, None, 0xFFFFFFFF);
                self.nv_context.RSSetViewports(Some(&[viewport]));
                self.nv_context
                    .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
                self.nv_context.VSSetShader(&self.vs, None);
                self.nv_context.PSSetShader(&self.ps, None);
                self.nv_context
                    .PSSetSamplers(0, Some(&[Some(self.sampler.clone())]));
                self.nv_context
                    .PSSetShaderResources(0, Some(&[Some(srv.clone())]));
                self.nv_context.Draw(4, 0);

                // Alpha-blend hardware mouse cursor onto the tile if visible.
                if tile.cursor.visible
                    && tile.cursor.width > 0
                    && tile.cursor.height > 0
                    && let Some(cursor_srv) = &tile.cursor.srv
                {
                    let src_res = tile.descriptor.resolution();
                    if src_res.x > 0 && src_res.y > 0 {
                        let scale_x = atlas_rect.width as f32 / src_res.x as f32;
                        let scale_y = atlas_rect.height as f32 / src_res.y as f32;

                        let cursor_vp = D3D11_VIEWPORT {
                            TopLeftX: atlas_rect.x as f32 + tile.cursor.pos_x as f32 * scale_x,
                            TopLeftY: atlas_rect.y as f32 + tile.cursor.pos_y as f32 * scale_y,
                            Width: (tile.cursor.width as f32 * scale_x).max(1.0),
                            Height: (tile.cursor.height as f32 * scale_y).max(1.0),
                            MinDepth: 0.0,
                            MaxDepth: 1.0,
                        };

                        self.update_blit_constants(
                            tile.cursor.width,
                            tile.cursor.height,
                            cursor_vp.Width as u32,
                            cursor_vp.Height as u32,
                            true,
                        );
                        self.nv_context
                            .OMSetBlendState(&self.alpha_blend, None, 0xFFFFFFFF);
                        self.nv_context.RSSetViewports(Some(&[cursor_vp]));
                        self.nv_context
                            .PSSetShaderResources(0, Some(&[Some(cursor_srv.clone())]));
                        self.nv_context.Draw(4, 0);
                    }
                }

                // Unbind SRV to keep D3D11 resource state clean.
                self.nv_context.PSSetShaderResources(0, Some(&[None]));
            }
        }
    }

    fn blit_wgc_tile(&self, tile: &ActiveWgcWindowTile) {
        let Some(rtv) = &self.atlas_rtv else {
            return;
        };
        let Some(srv) = &tile.nvidia_source_srv else {
            return;
        };
        let (src_w, src_h) = if let Some(tex) = &tile.nvidia_source_tex {
            let mut d = D3D11_TEXTURE2D_DESC::default();
            unsafe { tex.GetDesc(&mut d) };
            (d.Width, d.Height)
        } else {
            (tile.atlas_rect.width, tile.atlas_rect.height)
        };

        let viewport = D3D11_VIEWPORT {
            TopLeftX: tile.atlas_rect.x as f32,
            TopLeftY: tile.atlas_rect.y as f32,
            Width: tile.atlas_rect.width as f32,
            Height: tile.atlas_rect.height as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };

        self.update_blit_constants(
            src_w,
            src_h,
            tile.atlas_rect.width,
            tile.atlas_rect.height,
            false,
        );

        unsafe {
            self.nv_context
                .OMSetRenderTargets(Some(&[Some(rtv.clone())]), None);
            self.nv_context.OMSetBlendState(None, None, 0xFFFFFFFF);
            self.nv_context.RSSetViewports(Some(&[viewport]));
            self.nv_context
                .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
            self.nv_context.VSSetShader(&self.vs, None);
            self.nv_context.PSSetShader(&self.ps, None);
            self.nv_context
                .PSSetSamplers(0, Some(&[Some(self.sampler.clone())]));
            self.nv_context
                .PSSetShaderResources(0, Some(&[Some(srv.clone())]));
            self.nv_context.Draw(4, 0);
            self.nv_context.PSSetShaderResources(0, Some(&[None]));
        }
    }
}

impl CaptureBackend for DxgiCaptureBackend {
    fn enumerate_sources(&mut self) -> Result<Vec<PlatformCaptureSource>> {
        self.refresh_monitors()?;
        let mut sources: Vec<PlatformCaptureSource> = self
            .monitors
            .iter()
            .map(|m| PlatformCaptureSource {
                key: m.key.clone(),
                stable_key: match &m.key {
                    CaptureSourceKey::Monitor { device_name } => {
                        format!("monitor\0{device_name}")
                    }
                    CaptureSourceKey::Window { .. } => {
                        unreachable!("monitor descriptors only describe monitors")
                    }
                },
                title: m.title.clone(),
                resolution: m.resolution(),
                is_primary: m.is_primary,
            })
            .collect();
        sources.extend(enumerate_capturable_windows());
        Ok(sources)
    }

    fn clear_atlas(&mut self) {
        self.active_tiles.clear();
        self.active_wgc_tiles.clear();
    }

    fn set_sharpening(&mut self, strength: f32) {
        self.cas_strength = strength.clamp(0.0, 1.0);
    }

    fn configure_atlas(
        &mut self,
        layout: &AtlasLayout,
        source_keys: &HashMap<CaptureSourceId, CaptureSourceKey>,
    ) -> Result<()> {
        self.refresh_monitors()?;
        self.ensure_atlas_texture(layout.atlas_resolution)?;
        // Preserve live WGC window sessions across atlas reconfigurations (e.g. window resizes)
        // so the capture doesn't drop to black while waiting for a fresh frame.
        let mut prev_wgc = std::mem::take(&mut self.active_wgc_tiles);
        self.active_tiles.clear();
        let mut reused_wgc_with_frame = false;

        let setup_res: Result<()> = (|| {
            for tile in &layout.tiles {
                let Some(source_key) = source_keys.get(&tile.source_id) else {
                    // The runtime keeps a placeholder tile for a temporarily unavailable source.
                    // The atlas was cleared above, so leaving this region untouched shows an
                    // unavailable (black) placeholder until the source returns.
                    continue;
                };
                match source_key {
                    CaptureSourceKey::Monitor { .. } => {
                        if let Some(existing) = self
                            .active_tiles
                            .iter_mut()
                            .find(|t| t.descriptor.key == *source_key)
                        {
                            existing.atlas_rects.push(tile.atlas_rect);
                            continue;
                        }

                        let desc = self
                            .monitors
                            .iter()
                            .find(|m| m.key == *source_key)
                            .cloned()
                            .ok_or_else(|| {
                                anyhow!(
                                    "Requested capture source {:?} is not an available DXGI monitor",
                                    source_key
                                )
                            })?;

                        let is_same_device = desc.adapter_index == self.nv_adapter_index;
                        let (capture_device, capture_context) = if is_same_device {
                            (self.nv_device.clone(), self.nv_context.clone())
                        } else {
                            info!(
                                "Monitor {} is on adapter {} (vendor 0x{:04X}); enabling cross-adapter staging to NVIDIA encoder",
                                desc.title, desc.adapter_index, desc.adapter_vendor_id
                            );
                            let adapter = unsafe { self.factory.EnumAdapters1(desc.adapter_index) }?;
                            create_d3d11_device(&adapter)?
                        };

                        let duplication = self.create_duplication(&desc, &capture_device)?;

                        self.active_tiles.push(ActiveMonitorTile {
                            descriptor: desc,
                            atlas_rects: vec![tile.atlas_rect],
                            capture_device,
                            capture_context,
                            is_same_device,
                            duplication: Some(duplication),
                            nvidia_source_tex: None,
                            nvidia_source_srv: None,
                            cross_adapter_staging: None,
                            cursor: CursorState::default(),
                            has_ever_acquired: false,
                        });
                    }
                    CaptureSourceKey::Window { hwnd } => {
                        let wgc_tile =
                            if let Some(pos) = prev_wgc.iter().position(|t| t.hwnd == *hwnd) {
                                let mut existing = prev_wgc.swap_remove(pos);
                                existing.atlas_rect = tile.atlas_rect;
                                if existing.nvidia_source_srv.is_some() {
                                    reused_wgc_with_frame = true;
                                }
                                existing
                            } else {
                                ActiveWgcWindowTile::new(&self.nv_device, *hwnd, tile.atlas_rect)?
                            };
                        self.active_wgc_tiles.push(wgc_tile);
                    }
                }
            }
            Ok(())
        })();

        if let Err(e) = setup_res {
            self.clear_atlas();
            return Err(e);
        }

        if let Some(rtv) = &self.atlas_rtv {
            unsafe {
                self.nv_context
                    .ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 1.0]);
            }
        }
        self.force_composite_once = reused_wgc_with_frame;
        Ok(())
    }

    fn acquire_and_composite(&mut self, timeout_ms: u32) -> Result<bool> {
        let mut any_dirty = std::mem::take(&mut self.force_composite_once);
        let per_tile_timeout = if self.active_tiles.len() <= 1 {
            timeout_ms
        } else {
            (timeout_ms / self.active_tiles.len() as u32).max(1)
        };

        for idx in 0..self.active_tiles.len() {
            let needs_recreate = self.active_tiles[idx].duplication.is_none();
            if needs_recreate {
                let desc = self.active_tiles[idx].descriptor.clone();
                let dev = self.active_tiles[idx].capture_device.clone();
                match self.create_duplication(&desc, &dev) {
                    Ok(dupl) => self.active_tiles[idx].duplication = Some(dupl),
                    Err(e) => {
                        warn!("Waiting to reacquire DXGI duplication for {}: {e:#}", desc.title);
                        continue;
                    }
                }
            }

            let tile = &mut self.active_tiles[idx];
            let Some(dupl) = tile.duplication.clone() else {
                continue;
            };

            let mut frame_info = DXGI_OUTDUPL_FRAME_INFO::default();
            let mut desktop_resource: Option<IDXGIResource> = None;
            let wait = if tile.has_ever_acquired {
                per_tile_timeout
            } else {
                per_tile_timeout.max(50)
            };

            let acquire_res = unsafe {
                dupl.AcquireNextFrame(wait, &mut frame_info, &mut desktop_resource)
            };

            match acquire_res {
                Err(e) if e.code() == DXGI_ERROR_WAIT_TIMEOUT => continue,
                Err(e) if e.code() == DXGI_ERROR_ACCESS_LOST => {
                    warn!(
                        "DXGI_ERROR_ACCESS_LOST on {}; recreating duplication",
                        tile.descriptor.title
                    );
                    tile.duplication = None;
                    continue;
                }
                Err(e) => return Err(e).context("AcquireNextFrame failed"),
                Ok(()) => {}
            }

            let _release_guard = FrameReleaseGuard(&dupl);
            let mut tile_dirty = false;

            // Update hardware mouse pointer state if changed.
            if frame_info.LastMouseUpdateTime != 0 {
                tile.cursor.visible = frame_info.PointerPosition.Visible.as_bool();
                tile.cursor.pos_x = frame_info.PointerPosition.Position.x;
                tile.cursor.pos_y = frame_info.PointerPosition.Position.y;
                tile_dirty = true;

                if frame_info.PointerShapeBufferSize > 0 {
                    update_cursor_shape(
                        &self.nv_device,
                        &self.nv_context,
                        &dupl,
                        frame_info.PointerShapeBufferSize,
                        &mut tile.cursor,
                    );
                }
            }

            // Copy desktop frame texture onto the NVIDIA device.
            if (frame_info.LastPresentTime != 0 || !tile.has_ever_acquired)
                && let Some(resource) = desktop_resource
            {
                let frame_tex: ID3D11Texture2D = resource.cast()?;
                let mut src_desc = D3D11_TEXTURE2D_DESC::default();
                unsafe { frame_tex.GetDesc(&mut src_desc) };

                ensure_tile_nvidia_texture(
                    &self.nv_device,
                    tile,
                    src_desc.Width,
                    src_desc.Height,
                )?;

                if tile.is_same_device {
                    if let Some(dst) = &tile.nvidia_source_tex {
                        unsafe { self.nv_context.CopyResource(dst, &frame_tex) };
                    }
                } else {
                    copy_cross_adapter(
                        &self.nv_context,
                        tile,
                        &frame_tex,
                        src_desc.Width,
                        src_desc.Height,
                    )?;
                }

                tile.has_ever_acquired = true;
                tile_dirty = true;
            }

            drop(_release_guard);

            if tile_dirty {
                any_dirty = true;
            }
        }

        for wgc in &mut self.active_wgc_tiles {
            match wgc.acquire_latest(&self.nv_device, &self.nv_context) {
                Ok(true) => any_dirty = true,
                Ok(false) => {}
                Err(e) => {
                    warn!("WGC window 0x{:X} capture error: {e:#}", wgc.hwnd);
                }
            }
        }

        // Prevent a 100% CPU busy-spin when capturing WGC window tiles with zero DXGI monitors.
        if !any_dirty && self.active_tiles.is_empty() && timeout_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(timeout_ms as u64));
        }

        if any_dirty {
            for tile in &self.active_tiles {
                self.blit_tile_and_cursor(tile);
            }
            for wgc in &self.active_wgc_tiles {
                self.blit_wgc_tile(wgc);
            }
            unsafe { self.nv_context.Flush() };
        }

        Ok(any_dirty)
    }

    fn atlas_native_frame(&self) -> NativeFrame {
        NativeFrame {
            texture: self
                .atlas_tex
                .as_ref()
                .map_or(std::ptr::null_mut(), Interface::as_raw),
            device: self.nv_device.as_raw(),
        }
    }

    fn source_desktop_rect(&self, source: &CaptureSourceKey) -> Option<(i32, i32, u32, u32)> {
        match source {
            CaptureSourceKey::Monitor { .. } => self.source_rects.get(source).copied(),
            CaptureSourceKey::Window { hwnd } => crate::display_mode::window_rect(*hwnd),
        }
    }
}

fn find_nvidia_adapter(factory: &IDXGIFactory1) -> Result<(u32, IDXGIAdapter1)> {
    let mut idx = 0u32;
    loop {
        let adapter = match unsafe { factory.EnumAdapters1(idx) } {
            Ok(a) => a,
            Err(e) if e.code() == DXGI_ERROR_NOT_FOUND => {
                bail!("No NVIDIA GPU adapter (vendor 0x10DE) found for NVENC overlay encoding");
            }
            Err(e) => return Err(e).context("EnumAdapters1 failed"),
        };

        let desc = unsafe { adapter.GetDesc1() }?;
        if desc.VendorId == NVIDIA_VENDOR_ID {
            info!(
                "Selected NVIDIA adapter #{idx}: {}",
                utf16_to_string(&desc.Description)
            );
            return Ok((idx, adapter));
        }
        idx += 1;
    }
}

fn create_d3d11_device(adapter: &IDXGIAdapter1) -> Result<(ID3D11Device, ID3D11DeviceContext)> {
    let feature_levels = [D3D_FEATURE_LEVEL_11_0];
    let mut device = None;
    let mut context = None;
    unsafe {
        D3D11CreateDevice(
            adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&feature_levels),
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )
    }?;
    Ok((
        device.ok_or_else(|| anyhow!("D3D11CreateDevice returned null device"))?,
        context.ok_or_else(|| anyhow!("D3D11CreateDevice returned null context"))?,
    ))
}

fn create_blit_pipeline(
    device: &ID3D11Device,
) -> Result<(
    ID3D11VertexShader,
    ID3D11PixelShader,
    ID3D11SamplerState,
    ID3D11BlendState,
    ID3D11Buffer,
)> {
    let compile = |entry: &str, target: &str| -> Result<Vec<u8>> {
        let mut blob = None;
        let mut err_blob = None;
        let entry_c = std::ffi::CString::new(entry)?;
        let target_c = std::ffi::CString::new(target)?;
        let res = unsafe {
            D3DCompile(
                BLIT_HLSL.as_ptr().cast(),
                BLIT_HLSL.len(),
                None,
                None,
                None,
                windows::core::PCSTR(entry_c.as_ptr().cast()),
                windows::core::PCSTR(target_c.as_ptr().cast()),
                0,
                0,
                &mut blob,
                Some(&mut err_blob),
            )
        };
        if let Err(e) = res {
            let msg = err_blob
                .map(|b| unsafe {
                    std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize())
                })
                .map(|s| String::from_utf8_lossy(s).into_owned())
                .unwrap_or_default();
            bail!("HLSL compile ({entry}) failed: {e}: {msg}");
        }
        let blob = blob.ok_or_else(|| anyhow!("D3DCompile returned null blob"))?;
        let bytes = unsafe {
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize())
        };
        Ok(bytes.to_vec())
    };

    let vs_bytes = compile("vs_main", "vs_5_0")?;
    let ps_bytes = compile("ps_main", "ps_5_0")?;

    let mut vs = None;
    unsafe { device.CreateVertexShader(&vs_bytes, None, Some(&mut vs)) }?;
    let vs = vs.ok_or_else(|| anyhow!("CreateVertexShader returned null"))?;

    let mut ps = None;
    unsafe { device.CreatePixelShader(&ps_bytes, None, Some(&mut ps)) }?;
    let ps = ps.ok_or_else(|| anyhow!("CreatePixelShader returned null"))?;

    let sampler_desc = D3D11_SAMPLER_DESC {
        Filter: D3D11_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D11_TEXTURE_ADDRESS_CLAMP,
        AddressV: D3D11_TEXTURE_ADDRESS_CLAMP,
        AddressW: D3D11_TEXTURE_ADDRESS_CLAMP,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    let mut sampler = None;
    unsafe { device.CreateSamplerState(&sampler_desc, Some(&mut sampler)) }?;
    let sampler = sampler.ok_or_else(|| anyhow!("CreateSamplerState returned null"))?;

    let mut blend_desc = D3D11_BLEND_DESC::default();
    blend_desc.RenderTarget[0] = D3D11_RENDER_TARGET_BLEND_DESC {
        BlendEnable: true.into(),
        SrcBlend: D3D11_BLEND_SRC_ALPHA,
        DestBlend: D3D11_BLEND_INV_SRC_ALPHA,
        BlendOp: D3D11_BLEND_OP_ADD,
        SrcBlendAlpha: D3D11_BLEND_ONE,
        DestBlendAlpha: D3D11_BLEND_INV_SRC_ALPHA,
        BlendOpAlpha: D3D11_BLEND_OP_ADD,
        RenderTargetWriteMask: D3D11_COLOR_WRITE_ENABLE_ALL.0 as u8,
    };
    let mut alpha_blend = None;
    unsafe { device.CreateBlendState(&blend_desc, Some(&mut alpha_blend)) }?;
    let alpha_blend = alpha_blend.ok_or_else(|| anyhow!("CreateBlendState returned null"))?;

    let cbuf_desc = D3D11_BUFFER_DESC {
        ByteWidth: std::mem::size_of::<BlitConstants>() as u32,
        Usage: D3D11_USAGE_DYNAMIC,
        BindFlags: D3D11_BIND_CONSTANT_BUFFER.0 as u32,
        CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
        MiscFlags: 0,
        StructureByteStride: 0,
    };
    let mut blit_cbuf = None;
    unsafe { device.CreateBuffer(&cbuf_desc, None, Some(&mut blit_cbuf)) }?;
    let blit_cbuf = blit_cbuf.ok_or_else(|| anyhow!("CreateBuffer returned null"))?;

    Ok((vs, ps, sampler, alpha_blend, blit_cbuf))
}

fn ensure_tile_nvidia_texture(
    nv_device: &ID3D11Device,
    tile: &mut ActiveMonitorTile,
    width: u32,
    height: u32,
) -> Result<()> {
    if let Some(existing) = &tile.nvidia_source_tex {
        let mut desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { existing.GetDesc(&mut desc) };
        if desc.Width == width && desc.Height == height {
            return Ok(());
        }
    }

    let desc = D3D11_TEXTURE2D_DESC {
        Width: width,
        Height: height,
        MipLevels: 1,
        ArraySize: 1,
        Format: DXGI_FORMAT_B8G8R8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Usage: if tile.is_same_device {
            D3D11_USAGE_DEFAULT
        } else {
            D3D11_USAGE_DYNAMIC
        },
        BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
        CPUAccessFlags: if tile.is_same_device {
            0
        } else {
            D3D11_CPU_ACCESS_WRITE.0 as u32
        },
        MiscFlags: 0,
    };

    let mut tex = None;
    unsafe { nv_device.CreateTexture2D(&desc, None, Some(&mut tex)) }?;
    let tex = tex.ok_or_else(|| anyhow!("Failed to create tile source texture"))?;

    let mut srv = None;
    unsafe { nv_device.CreateShaderResourceView(&tex, None, Some(&mut srv)) }?;
    let srv = srv.ok_or_else(|| anyhow!("Failed to create tile SRV"))?;

    tile.nvidia_source_tex = Some(tex);
    tile.nvidia_source_srv = Some(srv);

    if !tile.is_same_device {
        let staging_desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_STAGING,
            BindFlags: 0,
            CPUAccessFlags: D3D11_CPU_ACCESS_READ.0 as u32,
            MiscFlags: 0,
        };
        let mut staging = None;
        unsafe {
            tile.capture_device
                .CreateTexture2D(&staging_desc, None, Some(&mut staging))
        }?;
        tile.cross_adapter_staging = staging;
    }

    Ok(())
}

fn copy_cross_adapter(
    nv_context: &ID3D11DeviceContext,
    tile: &ActiveMonitorTile,
    frame_tex: &ID3D11Texture2D,
    width: u32,
    height: u32,
) -> Result<()> {
    let Some(staging) = &tile.cross_adapter_staging else {
        return Ok(());
    };
    let Some(dst_tex) = &tile.nvidia_source_tex else {
        return Ok(());
    };

    unsafe {
        tile.capture_context.CopyResource(staging, frame_tex);

        let mut src_map = D3D11_MAPPED_SUBRESOURCE::default();
        tile.capture_context
            .Map(staging, 0, D3D11_MAP_READ, 0, Some(&mut src_map))?;

        let mut dst_map = D3D11_MAPPED_SUBRESOURCE::default();
        let map_dst = nv_context.Map(dst_tex, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut dst_map));
        if let Ok(()) = map_dst {
            let row_bytes = (width as usize) * 4;
            for row in 0..(height as usize) {
                let src_ptr = src_map.pData.cast::<u8>().add(row * src_map.RowPitch as usize);
                let dst_ptr = dst_map.pData.cast::<u8>().add(row * dst_map.RowPitch as usize);
                std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, row_bytes);
            }
            nv_context.Unmap(dst_tex, 0);
        }

        tile.capture_context.Unmap(staging, 0);
        map_dst?;
    }
    Ok(())
}

fn update_cursor_shape(
    nv_device: &ID3D11Device,
    nv_context: &ID3D11DeviceContext,
    dupl: &IDXGIOutputDuplication,
    buffer_size: u32,
    cursor: &mut CursorState,
) {
    let mut raw = vec![0u8; buffer_size as usize];
    let mut required = 0u32;
    let mut shape_info = DXGI_OUTDUPL_POINTER_SHAPE_INFO::default();

    let res = unsafe {
        dupl.GetFramePointerShape(
            buffer_size,
            raw.as_mut_ptr().cast(),
            &mut required,
            &mut shape_info,
        )
    };
    if res.is_err() || shape_info.Width == 0 || shape_info.Height == 0 {
        return;
    }

    let width = shape_info.Width;
    let height = if shape_info.Type == DXGI_OUTDUPL_POINTER_SHAPE_TYPE_MONOCHROME.0 as u32 {
        shape_info.Height / 2
    } else {
        shape_info.Height
    };
    if width == 0 || height == 0 {
        return;
    }

    cursor.rgba_buf.resize((width * height * 4) as usize, 0);
    let pitch = shape_info.Pitch as usize;

    if shape_info.Type == DXGI_OUTDUPL_POINTER_SHAPE_TYPE_COLOR.0 as u32
        || shape_info.Type == DXGI_OUTDUPL_POINTER_SHAPE_TYPE_MASKED_COLOR.0 as u32
    {
        for y in 0..height as usize {
            for x in 0..width as usize {
                let src_off = y * pitch + x * 4;
                let dst_off = (y * width as usize + x) * 4;
                if src_off + 4 <= raw.len() {
                    let b = raw[src_off];
                    let g = raw[src_off + 1];
                    let r = raw[src_off + 2];
                    let a = if shape_info.Type
                        == DXGI_OUTDUPL_POINTER_SHAPE_TYPE_MASKED_COLOR.0 as u32
                    {
                        // MASKED_COLOR: mask byte 0x00 = opaque RGB pixel; 0xFF = XOR with background
                        // (0xFF with RGB=0 is transparent).
                        if raw[src_off + 3] != 0 {
                            if (r | g | b) == 0 { 0x00 } else { 0xC8 }
                        } else {
                            0xFF
                        }
                    } else {
                        raw[src_off + 3]
                    };
                    cursor.rgba_buf[dst_off] = b;
                    cursor.rgba_buf[dst_off + 1] = g;
                    cursor.rgba_buf[dst_off + 2] = r;
                    cursor.rgba_buf[dst_off + 3] = a;
                }
            }
        }
    } else if shape_info.Type == DXGI_OUTDUPL_POINTER_SHAPE_TYPE_MONOCHROME.0 as u32 {
        for y in 0..height as usize {
            for x in 0..width as usize {
                let byte_idx = y * pitch + x / 8;
                let xor_byte_idx = (y + height as usize) * pitch + x / 8;
                let bit = 0x80u8 >> (x % 8);
                let and_bit = raw.get(byte_idx).copied().unwrap_or(0xFF) & bit != 0;
                let xor_bit = raw.get(xor_byte_idx).copied().unwrap_or(0) & bit != 0;

                let dst_off = (y * width as usize + x) * 4;
                let (val, alpha) = match (and_bit, xor_bit) {
                    (false, false) => (0u8, 255u8),   // Black
                    (false, true) => (255u8, 255u8),  // White
                    (true, false) => (0u8, 0u8),      // Transparent
                    (true, true) => (255u8, 200u8),   // Inverted -> light highlight
                };
                cursor.rgba_buf[dst_off] = val;
                cursor.rgba_buf[dst_off + 1] = val;
                cursor.rgba_buf[dst_off + 2] = val;
                cursor.rgba_buf[dst_off + 3] = alpha;
            }
        }
    }

    let needs_recreate = cursor.width != width || cursor.height != height || cursor.texture.is_none();
    if needs_recreate {
        let desc = D3D11_TEXTURE2D_DESC {
            Width: width,
            Height: height,
            MipLevels: 1,
            ArraySize: 1,
            Format: DXGI_FORMAT_B8G8R8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Usage: D3D11_USAGE_DYNAMIC,
            BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
            CPUAccessFlags: D3D11_CPU_ACCESS_WRITE.0 as u32,
            MiscFlags: 0,
        };
        let mut tex = None;
        if unsafe { nv_device.CreateTexture2D(&desc, None, Some(&mut tex)) }.is_err() {
            return;
        }
        let Some(tex) = tex else {
            return;
        };
        let mut srv = None;
        if unsafe { nv_device.CreateShaderResourceView(&tex, None, Some(&mut srv)) }.is_err() {
            return;
        }
        cursor.texture = Some(tex);
        cursor.srv = srv;
        cursor.width = width;
        cursor.height = height;
    }

    if let Some(tex) = &cursor.texture {
        let mut mapped = D3D11_MAPPED_SUBRESOURCE::default();
        if unsafe { nv_context.Map(tex, 0, D3D11_MAP_WRITE_DISCARD, 0, Some(&mut mapped)) }.is_ok() {
            let row_bytes = (width as usize) * 4;
            for y in 0..height as usize {
                unsafe {
                    let dst = mapped.pData.cast::<u8>().add(y * mapped.RowPitch as usize);
                    let src = cursor.rgba_buf.as_ptr().add(y * row_bytes);
                    std::ptr::copy_nonoverlapping(src, dst, row_bytes);
                }
            }
            unsafe { nv_context.Unmap(tex, 0) };
        }
    }
}

fn utf16_to_string(buf: &[u16]) -> String {
    let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf16_lossy(&buf[..len])
}
