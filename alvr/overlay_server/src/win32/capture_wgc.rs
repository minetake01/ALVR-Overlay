use alvr_common::{
    anyhow::{Context, Result, anyhow},
    glam::UVec2,
};
use crate::traits::{CaptureSourceKey, PlatformCaptureSource};
use alvr_overlay_protocol::AtlasRect;
use windows::{
    Graphics::{
        Capture::{Direct3D11CaptureFramePool, GraphicsCaptureItem, GraphicsCaptureSession},
        DirectX::{Direct3D11::IDirect3DDevice, DirectXPixelFormat},
        SizeInt32,
    },
    Win32::{
        Foundation::{HWND, LPARAM, RECT},
        Graphics::{
            Direct3D11::{
                D3D11_BIND_SHADER_RESOURCE, D3D11_TEXTURE2D_DESC, D3D11_USAGE_DEFAULT,
                ID3D11Device, ID3D11DeviceContext, ID3D11ShaderResourceView, ID3D11Texture2D,
            },
            Dwm::{DWMWA_CLOAKED, DwmGetWindowAttribute},
            Dxgi::{
                Common::{DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_SAMPLE_DESC},
                IDXGIDevice,
            },
        },
        System::WinRT::{
            Direct3D11::{CreateDirect3D11DeviceFromDXGIDevice, IDirect3DDxgiInterfaceAccess},
            Graphics::Capture::IGraphicsCaptureItemInterop,
            RO_INIT_MULTITHREADED, RoInitialize,
        },
        UI::WindowsAndMessaging::{
            EnumWindows, GWL_EXSTYLE, GetWindowLongW, GetWindowRect, GetWindowTextLengthW,
            GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindow, IsWindowVisible,
            WS_EX_TOOLWINDOW,
        },
    },
    core::{BOOL, Interface, factory},
};

const MAX_ENUMERATED_WINDOWS: usize = 24;

pub fn enumerate_capturable_windows() -> Vec<PlatformCaptureSource> {
    let mut results = Vec::<PlatformCaptureSource>::new();

    unsafe extern "system" fn enum_cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let out = unsafe { &mut *(lparam.0 as *mut Vec<PlatformCaptureSource>) };
        if out.len() >= MAX_ENUMERATED_WINDOWS {
            return BOOL(0);
        }

        if unsafe { !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() } {
            return BOOL(1);
        }

        let ex_style = unsafe { GetWindowLongW(hwnd, GWL_EXSTYLE) } as u32;
        if (ex_style & WS_EX_TOOLWINDOW.0) != 0 {
            return BOOL(1);
        }

        // Skip cloaked UWP/background shell windows.
        let mut cloaked: u32 = 0;
        let dwm_res = unsafe {
            DwmGetWindowAttribute(
                hwnd,
                DWMWA_CLOAKED,
                (&mut cloaked as *mut u32).cast(),
                std::mem::size_of::<u32>() as u32,
            )
        };
        if dwm_res.is_ok() && cloaked != 0 {
            return BOOL(1);
        }

        let title_len = unsafe { GetWindowTextLengthW(hwnd) };
        if title_len <= 0 {
            return BOOL(1);
        }

        let mut buf = vec![0u16; (title_len + 1) as usize];
        let written = unsafe { GetWindowTextW(hwnd, &mut buf) };
        if written <= 0 {
            return BOOL(1);
        }
        let title = String::from_utf16_lossy(&buf[..written as usize]);
        if title == "Program Manager" || title == "Windows Input Experience" {
            return BOOL(1);
        }

        let mut rect = RECT::default();
        if unsafe { GetWindowRect(hwnd, &mut rect) }.is_err() {
            return BOOL(1);
        }
        let width = (rect.right - rect.left).max(0) as u32;
        let height = (rect.bottom - rect.top).max(0) as u32;
        if width < 160 || height < 120 {
            return BOOL(1);
        }
        let mut process_id = 0u32;
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process_id));
        }

        out.push(PlatformCaptureSource {
            key: CaptureSourceKey::Window {
                hwnd: hwnd.0 as usize as u64,
            },
            stable_key: format!(
                "window\0{process_id}\0{title}\0{}",
                hwnd.0 as usize as u64
            ),
            title,
            resolution: UVec2::new(width, height),
            is_primary: false,
        });

        BOOL(1)
    }

    unsafe {
        let _ = EnumWindows(
            Some(enum_cb),
            LPARAM((&mut results as *mut Vec<PlatformCaptureSource>) as isize),
        );
    }

    results
}

pub struct ActiveWgcWindowTile {
    pub hwnd: u64,
    pub atlas_rect: AtlasRect,
    winrt_device: IDirect3DDevice,
    _item: GraphicsCaptureItem,
    frame_pool: Direct3D11CaptureFramePool,
    session: GraphicsCaptureSession,
    last_size: SizeInt32,
    pub nvidia_source_tex: Option<ID3D11Texture2D>,
    pub nvidia_source_srv: Option<ID3D11ShaderResourceView>,
}

// Exclusively owned by OverlayServerRuntime worker thread.
unsafe impl Send for ActiveWgcWindowTile {}

impl ActiveWgcWindowTile {
    pub fn new(nv_device: &ID3D11Device, hwnd_raw: u64, atlas_rect: AtlasRect) -> Result<Self> {
        let hwnd = HWND(hwnd_raw as usize as *mut _);
        if !unsafe { IsWindow(Some(hwnd)).as_bool() } {
            return Err(anyhow!("Target window HWND 0x{hwnd_raw:X} is no longer valid"));
        }
        if unsafe { IsIconic(hwnd).as_bool() } {
            return Err(anyhow!("Target window HWND 0x{hwnd_raw:X} is minimized"));
        }

        unsafe {
            let _ = RoInitialize(RO_INIT_MULTITHREADED);
        }

        let dxgi_device: IDXGIDevice = nv_device.cast()?;
        let inspectable = unsafe { CreateDirect3D11DeviceFromDXGIDevice(&dxgi_device) }
            .context("CreateDirect3D11DeviceFromDXGIDevice failed")?;
        let winrt_device: IDirect3DDevice = inspectable.cast()?;

        let interop = factory::<GraphicsCaptureItem, IGraphicsCaptureItemInterop>()
            .context("Failed to acquire IGraphicsCaptureItemInterop")?;
        let item: GraphicsCaptureItem = unsafe { interop.CreateForWindow(hwnd) }
            .with_context(|| format!("WGC CreateForWindow failed for HWND 0x{hwnd_raw:X}"))?;

        let size = item.Size()?;
        if size.Width <= 0 || size.Height <= 0 {
            return Err(anyhow!("Target window has zero capture size"));
        }

        let frame_pool = Direct3D11CaptureFramePool::CreateFreeThreaded(
            &winrt_device,
            DirectXPixelFormat::B8G8R8A8UIntNormalized,
            2,
            size,
        )
        .context("Direct3D11CaptureFramePool::CreateFreeThreaded failed")?;

        let session = frame_pool
            .CreateCaptureSession(&item)
            .context("CreateCaptureSession failed")?;
        let _ = session.SetIsCursorCaptureEnabled(true);
        let _ = session.SetIsBorderRequired(false);
        session.StartCapture().context("WGC StartCapture failed")?;

        Ok(Self {
            hwnd: hwnd_raw,
            atlas_rect,
            winrt_device,
            _item: item,
            frame_pool,
            session,
            last_size: size,
            nvidia_source_tex: None,
            nvidia_source_srv: None,
        })
    }

    /// Drains any queued WGC frames and copies the newest frame onto `nvidia_source_tex`.
    /// Returns `true` if a new frame was acquired.
    pub fn acquire_latest(
        &mut self,
        nv_device: &ID3D11Device,
        nv_context: &ID3D11DeviceContext,
    ) -> Result<bool> {
        let mut latest_frame = None;
        while let Ok(frame) = self.frame_pool.TryGetNextFrame() {
            latest_frame = Some(frame);
        }

        let Some(frame) = latest_frame else {
            return Ok(false);
        };

        let content_size = frame.ContentSize()?;
        if content_size.Width > 0
            && content_size.Height > 0
            && (content_size.Width != self.last_size.Width
                || content_size.Height != self.last_size.Height)
        {
            self.frame_pool
                .Recreate(
                    &self.winrt_device,
                    DirectXPixelFormat::B8G8R8A8UIntNormalized,
                    2,
                    content_size,
                )
                .context("Direct3D11CaptureFramePool::Recreate failed")?;
            self.last_size = content_size;
        }

        let surface = frame.Surface()?;
        let access: IDirect3DDxgiInterfaceAccess = surface.cast()?;
        let src_tex: ID3D11Texture2D = unsafe { access.GetInterface() }?;

        let mut src_desc = D3D11_TEXTURE2D_DESC::default();
        unsafe { src_tex.GetDesc(&mut src_desc) };
        if src_desc.Width == 0 || src_desc.Height == 0 {
            return Ok(false);
        }
        if src_desc.Format != DXGI_FORMAT_B8G8R8A8_UNORM {
            return Err(anyhow!(
                "Unexpected WGC surface format {:?} (expected B8G8R8A8_UNORM)",
                src_desc.Format
            ));
        }

        let needs_alloc = match &self.nvidia_source_tex {
            Some(existing) => {
                let mut d = D3D11_TEXTURE2D_DESC::default();
                unsafe { existing.GetDesc(&mut d) };
                d.Width != src_desc.Width
                    || d.Height != src_desc.Height
                    || d.Format != src_desc.Format
            }
            None => true,
        };

        if needs_alloc {
            let desc = D3D11_TEXTURE2D_DESC {
                Width: src_desc.Width,
                Height: src_desc.Height,
                MipLevels: 1,
                ArraySize: 1,
                Format: DXGI_FORMAT_B8G8R8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Usage: D3D11_USAGE_DEFAULT,
                BindFlags: D3D11_BIND_SHADER_RESOURCE.0 as u32,
                CPUAccessFlags: 0,
                MiscFlags: 0,
            };
            let mut tex = None;
            unsafe { nv_device.CreateTexture2D(&desc, None, Some(&mut tex)) }?;
            let tex = tex.ok_or_else(|| anyhow!("Failed to create WGC source texture"))?;
            let mut srv = None;
            unsafe { nv_device.CreateShaderResourceView(&tex, None, Some(&mut srv)) }?;
            self.nvidia_source_tex = Some(tex);
            self.nvidia_source_srv = srv;
        }

        if let Some(dst) = &self.nvidia_source_tex {
            unsafe { nv_context.CopyResource(dst, &src_tex) };
        }

        Ok(true)
    }
}

impl Drop for ActiveWgcWindowTile {
    fn drop(&mut self) {
        let _ = self.session.Close();
        let _ = self.frame_pool.Close();
    }
}
