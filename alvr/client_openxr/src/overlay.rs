use crate::graphics;
use alvr_client_core::{
    ClientCoreContext,
    video_decoder::{self, VideoDecoderConfig, VideoDecoderSource},
};
use alvr_common::{
    Pose,
    anyhow::Result,
    error,
    glam::UVec2,
    info,
    parking_lot::Mutex,
};
use alvr_graphics::{
    GraphicsContext, OverlayAtlasRenderer, OverlayUiBatch, OverlayUiRenderer, OverlayUiSurface,
    UiRectPatch,
};
use alvr_overlay_client::{
    CYLINDER_MAX_ANGLE_RAD, CYLINDER_MIN_ANGLE_RAD, OrderedOverlayLayer, OverlayManager,
    OverlayShape, RenderOverlayPanel, RenderUiSurface, SurfaceUpload, UiSurfaceKind,
    cylinder_layer_pose, cylinder_radius, laser, sort_overlay_layers,
    ui_widgets::{
        GLOBAL_SETTINGS_TEX_H, GLOBAL_SETTINGS_TEX_W, KEYBOARD_COMPACT_TEX_H,
        KEYBOARD_COMPACT_TEX_W, METRICS_TEX_H, METRICS_TEX_W, NOTIF_TEX_H, NOTIF_TEX_W,
        NUMPAD_TEX_H, NUMPAD_TEX_W, PICKER_TEX_H, PICKER_TEX_W, SETTINGS_TEX_H, SETTINGS_TEX_W,
        TOOLBAR_TEX_H, TOOLBAR_TEX_W, WRIST_MENU_TEX_H, WRIST_MENU_TEX_W, WRIST_TEX_H, WRIST_TEX_W,
    },
};
use alvr_overlay_protocol::{OverlayDecoderConfig, OverlayServerPacket};
use alvr_packets::StreamMetricsSnapshot;
use alvr_session::MediacodecProperty;
use alvr_system_info::Platform;
use openxr as xr;
use std::{
    collections::{HashMap, VecDeque},
    ptr,
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

const CURSOR_TEX_SIZE: u32 = laser::RETICLE_TEX_SIZE;
const BEAM_TEX_SIZE: u32 = laser::BEAM_TEX_SIZE;

pub enum OverlayLayerItem<'a> {
    Quad(xr::CompositionLayerQuad<'a, xr::OpenGlEs>),
    Cylinder(xr::CompositionLayerCylinderKHR<'a, xr::OpenGlEs>),
}

impl<'a> OverlayLayerItem<'a> {
    pub fn as_base(&self) -> &xr::CompositionLayerBase<'a, xr::OpenGlEs> {
        match self {
            OverlayLayerItem::Quad(q) => q,
            OverlayLayerItem::Cylinder(c) => c,
        }
    }
}

struct UiSwapchainSlot {
    swapchain: xr::Swapchain<xr::OpenGlEs>,
    surface: OverlayUiSurface,
    has_uploaded: bool,
}

impl UiSwapchainSlot {
    fn new(
        xr_session: &xr::Session<xr::OpenGlEs>,
        gfx_ctx: &Rc<GraphicsContext>,
        ui_renderer: &OverlayUiRenderer,
        size: UVec2,
        format: u32,
    ) -> Self {
        let swapchain = graphics::create_swapchain(xr_session, gfx_ctx, size, format, None);
        let images = swapchain.enumerate_images().unwrap();
        let surface = ui_renderer.create_surface(&images, size);
        Self {
            swapchain,
            surface,
            has_uploaded: false,
        }
    }

    fn acquire_and_record(
        &mut self,
        batch: &mut OverlayUiBatch,
        ui_renderer: &OverlayUiRenderer,
        upload: &SurfaceUpload,
    ) {
        let idx = self.swapchain.acquire_image().unwrap();
        self.swapchain.wait_image(xr::Duration::INFINITE).unwrap();
        match upload {
            SurfaceUpload::Full(rgba) => {
                ui_renderer.record_full_upload(batch, &self.surface, rgba, idx);
            }
            SurfaceUpload::Patches(patches) => {
                let refs: Vec<UiRectPatch<'_>> = patches
                    .iter()
                    .map(|p| UiRectPatch {
                        x: p.x,
                        y: p.y,
                        width: p.width,
                        height: p.height,
                        rgba: &p.rgba,
                    })
                    .collect();
                ui_renderer.record_patch_upload(batch, &self.surface, &refs, idx);
            }
        }
        self.has_uploaded = true;
    }

    fn release(&mut self) {
        self.swapchain.release_image().unwrap();
    }
}

/// Manages the dedicated 2nd `MediaCodec` decoder, sRGB mipmapped atlas OpenXR swapchain,
/// client-rendered overlay UI Quads (wrist watch, floating toolbar, source picker, virtual keyboard
/// & standalone numpad, telemetry, settings, Windows toast notifications), 3D laser beam + reticle,
/// and OpenXR `Quad` / `CylinderKHR` submission.
pub struct OpenXrOverlayPipeline {
    xr_session: xr::Session<xr::OpenGlEs>,
    gfx_ctx: Rc<GraphicsContext>,
    ui_swapchain_format: u32,
    manager: Arc<Mutex<OverlayManager>>,
    decoder: Option<(VideoDecoderConfig, VideoDecoderSource)>,
    decoder_options: Vec<(String, MediacodecProperty)>,
    force_software_decoder: bool,
    atlas_swapchain: Option<xr::Swapchain<xr::OpenGlEs>>,
    atlas_renderer: Option<OverlayAtlasRenderer>,
    atlas_resolution: UVec2,
    has_decoded_frame: bool,
    cursor_swapchain: xr::Swapchain<xr::OpenGlEs>,
    beam_swapchain: xr::Swapchain<xr::OpenGlEs>,
    ui_renderer: OverlayUiRenderer,
    ui_slots: HashMap<UiSurfaceKind, UiSwapchainSlot>,
    /// `(decoder timestamp, atlas layout version)` queued for decoded frames.
    frame_versions: Arc<Mutex<VecDeque<(Duration, u64)>>>,
    supports_cylinder: bool,
    supports_color_scale: bool,
    layer_settings: Option<Box<xr::sys::CompositionLayerSettingsFB>>,
    cached_panels: Vec<RenderOverlayPanel>,
    panel_color_scales: Vec<xr::sys::CompositionLayerColorScaleBiasKHR>,
    ui_color_scales: Vec<xr::sys::CompositionLayerColorScaleBiasKHR>,
    last_battery_poll: Instant,
}

impl OpenXrOverlayPipeline {
    pub fn new(
        xr_session: xr::Session<xr::OpenGlEs>,
        gfx_ctx: Rc<GraphicsContext>,
        platform: Platform,
        decoder_options: Vec<(String, MediacodecProperty)>,
        force_software_decoder: bool,
    ) -> Self {
        let exts = xr_session.instance().exts();
        let supports_cylinder = exts.khr_composition_layer_cylinder.is_some();
        let supports_layer_settings = exts.fb_composition_layer_settings.is_some();
        let supports_color_scale = exts.khr_composition_layer_color_scale_bias.is_some();

        // Use sRGB swapchain format (GL_SRGB8_ALPHA8 when supported) so desktop colors and dark
        // glass UI panels have accurate gamma and deep blacks without double-gamma washout.
        let ui_swapchain_format = graphics::swapchain_format(&gfx_ctx, &xr_session, false);

        // Allow up to 4K atlas on Quest 2+ so single 1080p panels stay 1:1 native while 4K
        // monitors or multi-panel layouts avoid heavy downscaling.
        let (max_atlas_res, max_fps) = match platform {
            Platform::Quest1 => (UVec2::new(1920, 1080), 30),
            Platform::Quest2 | Platform::PicoNeo3 => (UVec2::new(3840, 2160), 45),
            _ => (UVec2::new(3840, 2160), 60),
        };

        let layer_settings = supports_layer_settings.then(|| {
            Box::new(xr::sys::CompositionLayerSettingsFB {
                ty: xr::StructureType::COMPOSITION_LAYER_SETTINGS_FB,
                next: ptr::null(),
                layer_flags: xr::CompositionLayerSettingsFlagsFB::QUALITY_SUPER_SAMPLING
                    | xr::CompositionLayerSettingsFlagsFB::QUALITY_SHARPENING,
            })
        });

        let ui_renderer = OverlayUiRenderer::new(Rc::clone(&gfx_ctx), ui_swapchain_format);

        let cursor_swapchain = create_static_quad_swapchain(
            &xr_session,
            &gfx_ctx,
            &ui_renderer,
            CURSOR_TEX_SIZE,
            ui_swapchain_format,
            &laser::reticle_rgba(),
        );
        let beam_swapchain = create_static_quad_swapchain(
            &xr_session,
            &gfx_ctx,
            &ui_renderer,
            BEAM_TEX_SIZE,
            ui_swapchain_format,
            &laser::beam_rgba(),
        );

        let mut ui_slots = HashMap::new();
        ui_slots.insert(
            UiSurfaceKind::Toolbar,
            UiSwapchainSlot::new(
                &xr_session,
                &gfx_ctx,
                &ui_renderer,
                UVec2::new(TOOLBAR_TEX_W, TOOLBAR_TEX_H),
                ui_swapchain_format,
            ),
        );
        ui_slots.insert(
            UiSurfaceKind::PanelSettings,
            UiSwapchainSlot::new(
                &xr_session,
                &gfx_ctx,
                &ui_renderer,
                UVec2::new(SETTINGS_TEX_W, SETTINGS_TEX_H),
                ui_swapchain_format,
            ),
        );
        ui_slots.insert(
            UiSurfaceKind::WristWatch,
            UiSwapchainSlot::new(
                &xr_session,
                &gfx_ctx,
                &ui_renderer,
                UVec2::new(WRIST_TEX_W, WRIST_TEX_H),
                ui_swapchain_format,
            ),
        );
        ui_slots.insert(
            UiSurfaceKind::WristMenu,
            UiSwapchainSlot::new(
                &xr_session,
                &gfx_ctx,
                &ui_renderer,
                UVec2::new(WRIST_MENU_TEX_W, WRIST_MENU_TEX_H),
                ui_swapchain_format,
            ),
        );
        ui_slots.insert(
            UiSurfaceKind::SourcePicker,
            UiSwapchainSlot::new(
                &xr_session,
                &gfx_ctx,
                &ui_renderer,
                UVec2::new(PICKER_TEX_W, PICKER_TEX_H),
                ui_swapchain_format,
            ),
        );
        ui_slots.insert(
            UiSurfaceKind::Keyboard,
            UiSwapchainSlot::new(
                &xr_session,
                &gfx_ctx,
                &ui_renderer,
                UVec2::new(KEYBOARD_COMPACT_TEX_W, KEYBOARD_COMPACT_TEX_H),
                ui_swapchain_format,
            ),
        );
        ui_slots.insert(
            UiSurfaceKind::Numpad,
            UiSwapchainSlot::new(
                &xr_session,
                &gfx_ctx,
                &ui_renderer,
                UVec2::new(NUMPAD_TEX_W, NUMPAD_TEX_H),
                ui_swapchain_format,
            ),
        );
        ui_slots.insert(
            UiSurfaceKind::Metrics,
            UiSwapchainSlot::new(
                &xr_session,
                &gfx_ctx,
                &ui_renderer,
                UVec2::new(METRICS_TEX_W, METRICS_TEX_H),
                ui_swapchain_format,
            ),
        );
        ui_slots.insert(
            UiSurfaceKind::GlobalSettings,
            UiSwapchainSlot::new(
                &xr_session,
                &gfx_ctx,
                &ui_renderer,
                UVec2::new(GLOBAL_SETTINGS_TEX_W, GLOBAL_SETTINGS_TEX_H),
                ui_swapchain_format,
            ),
        );
        ui_slots.insert(
            UiSurfaceKind::Notification,
            UiSwapchainSlot::new(
                &xr_session,
                &gfx_ctx,
                &ui_renderer,
                UVec2::new(NOTIF_TEX_W, NOTIF_TEX_H),
                ui_swapchain_format,
            ),
        );

        let storage_dir = Some(alvr_client_core::config_dir());
        let manager = Arc::new(Mutex::new(OverlayManager::new(
            supports_cylinder,
            max_atlas_res,
            max_fps,
            storage_dir,
        )));

        Self {
            xr_session,
            gfx_ctx,
            ui_swapchain_format,
            manager,
            decoder: None,
            decoder_options,
            force_software_decoder,
            atlas_swapchain: None,
            atlas_renderer: None,
            atlas_resolution: UVec2::ZERO,
            has_decoded_frame: false,
            cursor_swapchain,
            beam_swapchain,
            ui_renderer,
            ui_slots,
            frame_versions: Arc::new(Mutex::new(VecDeque::new())),
            supports_cylinder,
            supports_color_scale,
            layer_settings,
            cached_panels: Vec::with_capacity(4),
            panel_color_scales: Vec::with_capacity(4),
            ui_color_scales: Vec::with_capacity(10),
            last_battery_poll: Instant::now() - Duration::from_secs(10),
        }
    }

    pub fn manager(&self) -> Arc<Mutex<OverlayManager>> {
        Arc::clone(&self.manager)
    }

    pub fn handle_server_packet(
        &mut self,
        core_ctx: &Arc<ClientCoreContext>,
        packet: OverlayServerPacket,
        head_pose: Pose,
    ) {
        if let OverlayServerPacket::DecoderConfig(cfg) = &packet {
            self.reinitialize_decoder_and_swapchain(core_ctx, cfg);
        }
        self.manager.lock().handle_server_packet(packet, head_pose);
    }

    pub fn handle_stream_metrics(&mut self, snapshot: StreamMetricsSnapshot) {
        self.manager.lock().handle_stream_metrics(snapshot);
    }

    fn reinitialize_decoder_and_swapchain(
        &mut self,
        core_ctx: &Arc<ClientCoreContext>,
        cfg: &OverlayDecoderConfig,
    ) {
        info!(
            "Initializing overlay decoder ({:?}, {}x{})",
            cfg.codec, cfg.atlas_resolution.x, cfg.atlas_resolution.y
        );

        let new_config = VideoDecoderConfig {
            codec: cfg.codec,
            force_software_decoder: self.force_software_decoder,
            max_buffering_frames: 1.0,
            buffering_history_weight: 0.5,
            options: self.decoder_options.clone(),
            config_buffer: cfg.config_buffer.clone(),
        };

        let needs_new_decoder = self
            .decoder
            .as_ref()
            .is_none_or(|(existing, _)| *existing != new_config);

        if needs_new_decoder {
            let (mut sink, source) = video_decoder::create_decoder(new_config.clone(), {
                move |maybe_ts: Result<Duration>| {
                    if let Err(e) = maybe_ts {
                        error!("Overlay video decoder error: {e}");
                    }
                }
            });
            self.decoder = Some((new_config, source));
            self.has_decoded_frame = false;
            self.frame_versions.lock().clear();

            let pending_versions = Arc::clone(&self.frame_versions);
            core_ctx.set_overlay_decoder_input_callback(Box::new(
                move |timestamp, layout_version, buffer| {
                    {
                        let mut versions = pending_versions.lock();
                        versions.push_back((timestamp, layout_version));
                        while versions.len() > 64 {
                            versions.pop_front();
                        }
                    }
                    sink.push_nal(timestamp, buffer)
                },
            ));
        }

        if self.atlas_resolution != cfg.atlas_resolution || self.atlas_swapchain.is_none() {
            let max_dim = cfg.atlas_resolution.x.max(cfg.atlas_resolution.y).max(1);
            let mip_count = ((max_dim as f32).log2().floor() as u32 + 1).clamp(1, 8);
            let format = self.ui_swapchain_format;
            let is_srgb = format == alvr_graphics::SRGB_FORMAT_GL;

            let swapchain = graphics::create_swapchain_with_mips(
                &self.xr_session,
                &self.gfx_ctx,
                cfg.atlas_resolution,
                format,
                mip_count,
                None,
            );
            let tex_ids: Vec<u32> = swapchain
                .enumerate_images()
                .unwrap()
                .iter()
                .map(|i| *i as u32)
                .collect();

            // Non-Meta headsets lack XR_FB_composition_layer_settings sharpening, so enable our
            // lightweight client-side 5-tap CAS shader automatically there.
            let enable_cas = self.layer_settings.is_none();

            let renderer = OverlayAtlasRenderer::new(
                Rc::clone(&self.gfx_ctx),
                tex_ids,
                cfg.atlas_resolution,
                is_srgb,
                enable_cas,
                mip_count > 1,
            );

            self.atlas_swapchain = Some(swapchain);
            self.atlas_renderer = Some(renderer);
            self.atlas_resolution = cfg.atlas_resolution;
            self.has_decoded_frame = false;
        }
    }

    /// Non-blocking update of decoded desktop atlas frame + dirty client UI swapchains.
    pub fn update_frame(
        &mut self,
        head_pose: Pose,
        left_wrist: Option<Pose>,
        right_wrist: Option<Pose>,
    ) -> Vec<RenderUiSurface> {
        #[cfg(target_os = "android")]
        if self.last_battery_poll.elapsed() >= Duration::from_secs(5) {
            let (gauge, _) = alvr_system_info::get_battery_status();
            self.manager
                .lock()
                .set_hmd_battery((gauge * 100.0).round().clamp(0.0, 100.0) as u8);
            self.last_battery_poll = Instant::now();
        }
        #[cfg(not(target_os = "android"))]
        let _ = &mut self.last_battery_poll;

        let current_layout_version = self.manager.lock().atlas_layout_version();
        if let Some((_, source)) = &mut self.decoder
            && let Some((timestamp, buffer_ptr)) = source.get_frame()
            && !buffer_ptr.is_null()
        {
            let frame_layout_version = {
                let mut versions = self.frame_versions.lock();
                versions
                    .iter()
                    .position(|(queued_timestamp, _)| *queued_timestamp == timestamp)
                    .map(|position| {
                        let version = versions[position].1;
                        for _ in 0..=position {
                            versions.pop_front();
                        }
                        version
                    })
            };
            let stale_frame = frame_layout_version
                .zip(current_layout_version)
                .is_some_and(|(frame_version, current_version)| {
                    frame_version < current_version
                });
            if !stale_frame
                && let (Some(swapchain), Some(renderer)) =
                    (&mut self.atlas_swapchain, &self.atlas_renderer)
            {
                let idx = swapchain.acquire_image().unwrap();
                swapchain.wait_image(xr::Duration::INFINITE).unwrap();
                renderer.render(buffer_ptr, idx);
                swapchain.release_image().unwrap();
                self.has_decoded_frame = true;
            }
        }

        let (panels_snapshot, ui_surfaces) = {
            let mut mgr = self.manager.lock();
            let panels = mgr.render_panels(head_pose, left_wrist, right_wrist);
            let surfaces = mgr.render_ui_surfaces(head_pose, left_wrist, right_wrist);
            (panels, surfaces)
        };

        let settings_ptr: *const std::ffi::c_void = self
            .layer_settings
            .as_deref()
            .map_or(ptr::null(), |s| ptr::from_ref(s).cast());
        self.cached_panels = panels_snapshot;
        self.panel_color_scales.clear();
        for panel in &self.cached_panels {
            self.panel_color_scales
                .push(xr::sys::CompositionLayerColorScaleBiasKHR {
                    ty: xr::StructureType::COMPOSITION_LAYER_COLOR_SCALE_BIAS_KHR,
                    next: settings_ptr,
                    color_scale: xr::Color4f {
                        r: panel.brightness,
                        g: panel.brightness,
                        b: panel.brightness,
                        a: panel.opacity,
                    },
                    color_bias: xr::Color4f {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    },
                });
        }

        self.ui_color_scales.clear();
        let mut batch_encoder: Option<OverlayUiBatch> = None;
        let mut acquired_kinds: Vec<UiSurfaceKind> = Vec::new();
        for surf in &ui_surfaces {
            self.ui_color_scales
                .push(xr::sys::CompositionLayerColorScaleBiasKHR {
                    ty: xr::StructureType::COMPOSITION_LAYER_COLOR_SCALE_BIAS_KHR,
                    next: settings_ptr,
                    color_scale: xr::Color4f {
                        r: 1.0,
                        g: 1.0,
                        b: 1.0,
                        a: surf.opacity,
                    },
                    color_bias: xr::Color4f {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 0.0,
                    },
                });
            if let Some(upload) = &surf.upload {
                let needs_recreate = self
                    .ui_slots
                    .get(&surf.kind)
                    .is_none_or(|s| s.surface.size() != surf.texture_size);
                if needs_recreate {
                    self.ui_slots.insert(
                        surf.kind,
                        UiSwapchainSlot::new(
                            &self.xr_session,
                            &self.gfx_ctx,
                            &self.ui_renderer,
                            surf.texture_size,
                            self.ui_swapchain_format,
                        ),
                    );
                }
                if let Some(slot) = self.ui_slots.get_mut(&surf.kind) {
                    let enc = batch_encoder.get_or_insert_with(|| self.ui_renderer.begin_batch());
                    slot.acquire_and_record(enc, &self.ui_renderer, upload);
                    acquired_kinds.push(surf.kind);
                }
            }
        }
        if let Some(enc) = batch_encoder {
            self.ui_renderer.submit_batch(enc);
            for kind in acquired_kinds {
                if let Some(slot) = self.ui_slots.get_mut(&kind) {
                    slot.release();
                }
            }
        }

        ui_surfaces
    }

    /// Builds OpenXR desktop `Quad`/`CylinderKHR` layers + animated client UI Quads + 3D laser beams.
    pub fn build_layers<'a>(
        &'a self,
        stage_space: &'a xr::Space,
        head_pose: Pose,
        _left_wrist: Option<Pose>,
        _right_wrist: Option<Pose>,
        ui_surfaces: &[RenderUiSurface],
    ) -> Vec<OverlayLayerItem<'a>> {
        let lasers = self.manager.lock().active_lasers();
        let panels = &self.cached_panels;

        let mut layers = Vec::with_capacity(panels.len() + ui_surfaces.len() + 4);
        let atlas_h = self.atlas_resolution.y as i32;

        // 1 & 2. Desktop panels and client-rendered UI Quads sorted together strictly back-to-front
        // (farthest first, closest last) so OpenXR painter's-algorithm compositing preserves true
        // 3D depth order between wrist watch/menu, keyboard, settings, and desktop panels.
        for item in sort_overlay_layers(panels, ui_surfaces) {
            match item {
                OrderedOverlayLayer::Panel(panel_idx) => {
                    if !self.has_decoded_frame {
                        continue;
                    }
                    let Some(atlas_swapchain) = &self.atlas_swapchain else {
                        continue;
                    };
                    let panel = &panels[panel_idx];
                    let gl_offset_y = (atlas_h
                        - (panel.atlas_rect.y as i32 + panel.atlas_rect.height as i32))
                        .max(0);
                    let rect = xr::Rect2Di {
                        offset: xr::Offset2Di {
                            x: panel.atlas_rect.x as i32,
                            y: gl_offset_y,
                        },
                        extent: xr::Extent2Di {
                            width: panel.atlas_rect.width as i32,
                            height: panel.atlas_rect.height as i32,
                        },
                    };

                    let sub_image = xr::SwapchainSubImage::new()
                        .swapchain(atlas_swapchain)
                        .image_array_index(0)
                        .image_rect(rect);

                    let use_color_scale = self.supports_color_scale
                        && (panel.opacity < 0.99 || panel.brightness < 0.99);
                    let flags = if self.supports_color_scale && panel.opacity < 0.99 {
                        xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA
                            | xr::CompositionLayerFlags::UNPREMULTIPLIED_ALPHA
                    } else {
                        xr::CompositionLayerFlags::EMPTY
                    };

                    let next_ptr: *const std::ffi::c_void = if use_color_scale
                        && let Some(scale) = self.panel_color_scales.get(panel_idx)
                    {
                        ptr::from_ref(scale).cast()
                    } else if let Some(settings) = self.layer_settings.as_deref() {
                        ptr::from_ref(settings).cast()
                    } else {
                        ptr::null()
                    };

                    match panel.shape {
                        OverlayShape::Cylinder { central_angle } if self.supports_cylinder => {
                            let angle =
                                central_angle.clamp(CYLINDER_MIN_ANGLE_RAD, CYLINDER_MAX_ANGLE_RAD);
                            let radius = cylinder_radius(panel.size_meters.x, angle);
                            let cyl_pose = cylinder_layer_pose(panel.screen_center_pose, radius);
                            let aspect_ratio =
                                panel.size_meters.x / panel.size_meters.y.max(0.01);

                            let cyl = xr::CompositionLayerCylinderKHR::new()
                                .layer_flags(flags)
                                .space(stage_space)
                                .eye_visibility(xr::EyeVisibility::BOTH)
                                .sub_image(sub_image)
                                .pose(crate::to_xr_pose(cyl_pose))
                                .radius(radius)
                                .central_angle(angle)
                                .aspect_ratio(aspect_ratio);

                            let cyl = if !next_ptr.is_null() {
                                unsafe {
                                    xr::CompositionLayerCylinderKHR::from_raw(
                                        xr::sys::CompositionLayerCylinderKHR {
                                            next: next_ptr,
                                            ..cyl.into_raw()
                                        },
                                    )
                                }
                            } else {
                                cyl
                            };

                            layers.push(OverlayLayerItem::Cylinder(cyl));
                        }
                        _ => {
                            let quad = xr::CompositionLayerQuad::new()
                                .layer_flags(flags)
                                .space(stage_space)
                                .eye_visibility(xr::EyeVisibility::BOTH)
                                .sub_image(sub_image)
                                .pose(crate::to_xr_pose(panel.screen_center_pose))
                                .size(xr::Extent2Df {
                                    width: panel.size_meters.x,
                                    height: panel.size_meters.y,
                                });

                            let quad = if !next_ptr.is_null() {
                                unsafe {
                                    xr::CompositionLayerQuad::from_raw(
                                        xr::sys::CompositionLayerQuad {
                                            next: next_ptr,
                                            ..quad.into_raw()
                                        },
                                    )
                                }
                            } else {
                                quad
                            };

                            layers.push(OverlayLayerItem::Quad(quad));
                        }
                    }
                }
                OrderedOverlayLayer::Ui(ui_idx) => {
                    let surf = &ui_surfaces[ui_idx];
                    let Some(slot) = self.ui_slots.get(&surf.kind) else {
                        continue;
                    };
                    if !slot.has_uploaded || surf.opacity <= 0.005 {
                        continue;
                    }
                    let rect = xr::Rect2Di {
                        offset: xr::Offset2Di { x: 0, y: 0 },
                        extent: xr::Extent2Di {
                            width: surf.texture_size.x as i32,
                            height: surf.texture_size.y as i32,
                        },
                    };
                    let quad = xr::CompositionLayerQuad::new()
                        .layer_flags(
                            xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA
                                | xr::CompositionLayerFlags::UNPREMULTIPLIED_ALPHA,
                        )
                        .space(stage_space)
                        .eye_visibility(xr::EyeVisibility::BOTH)
                        .sub_image(
                            xr::SwapchainSubImage::new()
                                .swapchain(&slot.swapchain)
                                .image_array_index(0)
                                .image_rect(rect),
                        )
                        .pose(crate::to_xr_pose(surf.pose))
                        .size(xr::Extent2Df {
                            width: surf.size_meters.x,
                            height: surf.size_meters.y,
                        });

                    let next_ptr: *const std::ffi::c_void = if self.supports_color_scale
                        && surf.opacity < 0.995
                        && let Some(scale) = self.ui_color_scales.get(ui_idx)
                    {
                        ptr::from_ref(scale).cast()
                    } else if let Some(settings) = self.layer_settings.as_deref() {
                        ptr::from_ref(settings).cast()
                    } else {
                        ptr::null()
                    };

                    let quad = if !next_ptr.is_null() {
                        unsafe {
                            xr::CompositionLayerQuad::from_raw(xr::sys::CompositionLayerQuad {
                                next: next_ptr,
                                ..quad.into_raw()
                            })
                        }
                    } else {
                        quad
                    };

                    layers.push(OverlayLayerItem::Quad(quad));
                }
            }
        }

        // 3. 3D glowing laser beam + surface reticle Quads
        let beam_rect = xr::Rect2Di {
            offset: xr::Offset2Di { x: 0, y: 0 },
            extent: xr::Extent2Di {
                width: BEAM_TEX_SIZE as i32,
                height: BEAM_TEX_SIZE as i32,
            },
        };
        let cursor_rect = xr::Rect2Di {
            offset: xr::Offset2Di { x: 0, y: 0 },
            extent: xr::Extent2Di {
                width: CURSOR_TEX_SIZE as i32,
                height: CURSOR_TEX_SIZE as i32,
            },
        };

        for visual in lasers.into_iter().flatten() {
            let quads = laser::beam_quad(&visual, head_pose.position)
                .map(|q| (q, &self.beam_swapchain, beam_rect))
                .into_iter()
                .chain([(
                    laser::reticle_quad(&visual, head_pose.position),
                    &self.cursor_swapchain,
                    cursor_rect,
                )]);
            for (q, swapchain, rect) in quads {
                layers.push(OverlayLayerItem::Quad(
                    xr::CompositionLayerQuad::new()
                        .layer_flags(
                            xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA
                                | xr::CompositionLayerFlags::UNPREMULTIPLIED_ALPHA,
                        )
                        .space(stage_space)
                        .eye_visibility(xr::EyeVisibility::BOTH)
                        .sub_image(
                            xr::SwapchainSubImage::new()
                                .swapchain(swapchain)
                                .image_array_index(0)
                                .image_rect(rect),
                        )
                        .pose(crate::to_xr_pose(q.pose))
                        .size(xr::Extent2Df {
                            width: q.width,
                            height: q.height,
                        }),
                ));
            }
        }

        layers
    }
}

fn create_static_quad_swapchain(
    xr_session: &xr::Session<xr::OpenGlEs>,
    gfx_ctx: &Rc<GraphicsContext>,
    ui_renderer: &OverlayUiRenderer,
    size: u32,
    format: u32,
    rgba: &[u8],
) -> xr::Swapchain<xr::OpenGlEs> {
    let mut swapchain =
        graphics::create_swapchain(xr_session, gfx_ctx, UVec2::splat(size), format, None);
    let images = swapchain.enumerate_images().unwrap();
    let surface = ui_renderer.create_surface(&images, UVec2::splat(size));
    let idx = swapchain.acquire_image().unwrap();
    swapchain.wait_image(xr::Duration::INFINITE).unwrap();
    ui_renderer.upload_and_render(&surface, rgba, idx);
    swapchain.release_image().unwrap();
    swapchain
}
