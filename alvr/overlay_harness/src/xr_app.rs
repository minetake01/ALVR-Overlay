//! OpenXR (D3D11) front end: feeds controller/head input from the runtime into the harness and
//! submits the overlay panels, UI surfaces and laser as composition layers, like the Quest client.
//!
//! Runs on Meta XR Simulator (D3D11 is translated to its Vulkan compositor). Layer opacity and
//! panel brightness use `XR_KHR_composition_layer_color_scale_bias`, which the simulator lacks,
//! so they are only visible on a headset.

use crate::{harness::Harness, xr_tools};
use alvr_common::{
    Pose,
    anyhow::{Context, Result, bail},
    glam::{Quat, UVec2, Vec2, Vec3},
    info,
};
use alvr_overlay_client::{
    CYLINDER_MAX_ANGLE_RAD, CYLINDER_MIN_ANGLE_RAD, HandOverlayInput, HapticPulse,
    OrderedOverlayLayer, SurfaceUpload, UiSurfaceKind, cylinder_layer_pose, cylinder_radius, laser,
    sort_overlay_layers,
};
use alvr_overlay_client::OverlayShape;
use openxr as xr;
use std::{
    cell::RefCell,
    collections::HashMap,
    path::PathBuf,
    rc::Rc,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};
use windows::{
    Win32::{
        Foundation::HMODULE,
        Graphics::{
            Direct3D::{D3D_DRIVER_TYPE_UNKNOWN, D3D_FEATURE_LEVEL_11_0},
            Direct3D11::{
                D3D11_CREATE_DEVICE_BGRA_SUPPORT, D3D11_SDK_VERSION, D3D11CreateDevice,
                ID3D11Device, ID3D11DeviceContext, ID3D11Texture2D,
            },
            Dxgi::{
                Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB},
                CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory1,
            },
        },
    },
    core::Interface,
};

const FORM_FACTOR: xr::FormFactor = xr::FormFactor::HEAD_MOUNTED_DISPLAY;
const VIEW_TYPE: xr::ViewConfigurationType = xr::ViewConfigurationType::PRIMARY_STEREO;

pub struct Options {
    pub storage_dir: Option<PathBuf>,
}

struct Gpu {
    device: ID3D11Device,
    context: ID3D11DeviceContext,
}

/// A swapchain whose single image is rewritten from CPU RGBA on demand.
struct TextureSwapchain {
    swapchain: xr::Swapchain<xr::D3D11>,
    images: Vec<ID3D11Texture2D>,
    size: UVec2,
    shadow_rgba: Vec<u8>,
    uploaded: bool,
}

impl TextureSwapchain {
    fn new(session: &xr::Session<xr::D3D11>, format: u32, size: UVec2) -> Result<Self> {
        let swapchain = session.create_swapchain(&xr::SwapchainCreateInfo {
            create_flags: xr::SwapchainCreateFlags::EMPTY,
            usage_flags: xr::SwapchainUsageFlags::COLOR_ATTACHMENT
                | xr::SwapchainUsageFlags::TRANSFER_DST,
            format,
            sample_count: 1,
            width: size.x,
            height: size.y,
            face_count: 1,
            array_size: 1,
            mip_count: 1,
        })?;
        let images = swapchain
            .enumerate_images()?
            .into_iter()
            .map(|raw| {
                unsafe { ID3D11Texture2D::from_raw_borrowed(&raw) }
                    .unwrap()
                    .clone()
            })
            .collect();
        Ok(Self {
            swapchain,
            images,
            size,
            shadow_rgba: vec![0u8; (size.x * size.y * 4) as usize],
            uploaded: false,
        })
    }

    fn upload_surface(&mut self, gpu: &Gpu, upload: &SurfaceUpload) -> Result<()> {
        match upload {
            SurfaceUpload::Full(rgba) => {
                self.shadow_rgba.copy_from_slice(rgba);
            }
            SurfaceUpload::Patches(patches) => {
                let dst_stride = (self.size.x * 4) as usize;
                for p in patches {
                    let src_stride = (p.width * 4) as usize;
                    let col_off = (p.x * 4) as usize;
                    for row in 0..p.height as usize {
                        let dst_off = (p.y as usize + row) * dst_stride + col_off;
                        let src_off = row * src_stride;
                        self.shadow_rgba[dst_off..dst_off + src_stride]
                            .copy_from_slice(&p.rgba[src_off..src_off + src_stride]);
                    }
                }
            }
        }
        let rgba = self.shadow_rgba.clone();
        self.upload(gpu, &rgba)
    }

    fn upload(&mut self, gpu: &Gpu, rgba: &[u8]) -> Result<()> {
        let idx = self.swapchain.acquire_image()?;
        self.swapchain.wait_image(xr::Duration::INFINITE)?;
        unsafe {
            gpu.context.UpdateSubresource(
                &self.images[idx as usize],
                0,
                None,
                rgba.as_ptr().cast(),
                self.size.x * 4,
                0,
            );
        }
        self.swapchain.release_image()?;
        self.uploaded = true;
        Ok(())
    }

    fn sub_image(&self) -> xr::SwapchainSubImage<'_, xr::D3D11> {
        xr::SwapchainSubImage::new()
            .swapchain(&self.swapchain)
            .image_array_index(0)
            .image_rect(xr::Rect2Di {
                offset: xr::Offset2Di { x: 0, y: 0 },
                extent: xr::Extent2Di {
                    width: self.size.x as i32,
                    height: self.size.y as i32,
                },
            })
    }
}

struct Input {
    action_set: xr::ActionSet,
    trigger: xr::Action<f32>,
    trigger_click: xr::Action<bool>,
    squeeze: xr::Action<f32>,
    squeeze_click: xr::Action<bool>,
    stick: xr::Action<xr::Vector2f>,
    stick_click: xr::Action<bool>,
    primary: xr::Action<bool>, // X / A click
    primary_touch: xr::Action<bool>,
    secondary: xr::Action<bool>, // Y / B click
    haptic: xr::Action<xr::Haptic>,
    hands: [xr::Path; 2],
    aim_spaces: [xr::Space; 2],
    grip_spaces: [xr::Space; 2],
}

impl Input {
    fn new(instance: &xr::Instance, session: &xr::Session<xr::D3D11>) -> Result<Self> {
        let hands = [
            instance.string_to_path("/user/hand/left")?,
            instance.string_to_path("/user/hand/right")?,
        ];
        let set = instance.create_action_set("overlay", "Overlay", 0)?;
        let aim = set.create_action::<xr::Posef>("aim", "Aim", &hands)?;
        let grip = set.create_action::<xr::Posef>("grip", "Grip", &hands)?;
        let trigger = set.create_action::<f32>("trigger", "Trigger", &hands)?;
        let trigger_click = set.create_action::<bool>("trigger_click", "Trigger click", &hands)?;
        let squeeze = set.create_action::<f32>("squeeze", "Squeeze", &hands)?;
        let squeeze_click = set.create_action::<bool>("squeeze_click", "Squeeze click", &hands)?;
        let stick = set.create_action::<xr::Vector2f>("stick", "Thumbstick", &hands)?;
        let stick_click = set.create_action::<bool>("stick_click", "Thumbstick click", &hands)?;
        let primary = set.create_action::<bool>("primary", "X/A", &hands)?;
        let primary_touch = set.create_action::<bool>("primary_touch", "X/A touch", &hands)?;
        let secondary = set.create_action::<bool>("secondary", "Y/B", &hands)?;
        let haptic = set.create_action::<xr::Haptic>("haptic", "Haptic", &hands)?;

        let p = |path: &str| instance.string_to_path(path);
        let mut bindings = vec![];
        for side in ["left", "right"] {
            let (primary_btn, secondary_btn) = if side == "left" {
                ("x", "y")
            } else {
                ("a", "b")
            };
            let base = format!("/user/hand/{side}/input");
            bindings.extend([
                xr::Binding::new(&aim, p(&format!("{base}/aim/pose"))?),
                xr::Binding::new(&grip, p(&format!("{base}/grip/pose"))?),
                xr::Binding::new(&trigger, p(&format!("{base}/trigger/value"))?),
                xr::Binding::new(&trigger_click, p(&format!("{base}/trigger/click"))?),
                xr::Binding::new(&squeeze, p(&format!("{base}/squeeze/value"))?),
                xr::Binding::new(&squeeze_click, p(&format!("{base}/squeeze/click"))?),
                xr::Binding::new(&stick, p(&format!("{base}/thumbstick"))?),
                xr::Binding::new(&stick_click, p(&format!("{base}/thumbstick/click"))?),
                xr::Binding::new(&primary, p(&format!("{base}/{primary_btn}/click"))?),
                xr::Binding::new(&primary_touch, p(&format!("{base}/{primary_btn}/touch"))?),
                xr::Binding::new(&secondary, p(&format!("{base}/{secondary_btn}/click"))?),
                xr::Binding::new(&haptic, p(&format!("/user/hand/{side}/output/haptic"))?),
            ]);
        }
        instance.suggest_interaction_profile_bindings(
            p("/interaction_profiles/oculus/touch_controller")?,
            &bindings,
        )?;
        session.attach_action_sets(&[&set])?;

        let space = |action: &xr::Action<xr::Posef>, hand| {
            action.create_space(session, hand, xr::Posef::IDENTITY)
        };
        Ok(Self {
            aim_spaces: [space(&aim, hands[0])?, space(&aim, hands[1])?],
            grip_spaces: [space(&grip, hands[0])?, space(&grip, hands[1])?],
            action_set: set,
            trigger,
            trigger_click,
            squeeze,
            squeeze_click,
            stick,
            stick_click,
            primary,
            primary_touch,
            secondary,
            haptic,
            hands,
        })
    }

    fn apply_haptic(&self, session: &xr::Session<xr::D3D11>, pulse: HapticPulse) {
        let _ = self.haptic.apply_feedback(
            session,
            self.hands[pulse.hand as usize],
            &xr::HapticVibration::new()
                .amplitude(pulse.amplitude.clamp(0.0, 1.0))
                .frequency(pulse.frequency_hz.max(0.0))
                .duration(xr::Duration::from_nanos(pulse.duration.as_nanos() as _)),
        );
    }

    fn poll(
        &self,
        session: &xr::Session<xr::D3D11>,
        stage: &xr::Space,
        time: xr::Time,
    ) -> Result<[HandOverlayInput; 2]> {
        session.sync_actions(&[(&self.action_set).into()])?;

        let locate = |space: &xr::Space| -> Option<Pose> {
            let loc = space.locate(stage, time).ok()?;
            loc.location_flags
                .contains(
                    xr::SpaceLocationFlags::POSITION_VALID
                        | xr::SpaceLocationFlags::ORIENTATION_VALID,
                )
                .then(|| to_pose(loc.pose))
        };

        let mut out = [HandOverlayInput::default(); 2];
        for (idx, hand) in self.hands.iter().enumerate() {
            let b = |a: &xr::Action<bool>| a.state(session, *hand).is_ok_and(|s| s.current_state);
            let f = |a: &xr::Action<f32>| a.state(session, *hand).map_or(0.0, |s| s.current_state);
            let stick = self.stick.state(session, *hand).map_or(Vec2::ZERO, |s| {
                Vec2::new(s.current_state.x, s.current_state.y)
            });
            let trigger_value = f(&self.trigger);
            let primary_click = trigger_value > 0.65 || b(&self.trigger_click);
            let squeeze = f(&self.squeeze) > 0.65 || b(&self.squeeze_click);

            // Same mapping as client_openxr::interaction::poll_overlay_hand_inputs
            out[idx] = HandOverlayInput {
                aim_pose: locate(&self.aim_spaces[idx]),
                wrist_pose: locate(&self.grip_spaces[idx]),
                primary_trigger: trigger_value,
                primary_click,
                secondary_click: b(&self.secondary),
                right_click_touch_mod: b(&self.primary_touch),
                right_click_press_mod: b(&self.primary),
                grab_held: squeeze,
                stick,
                toggle_button: idx == 0 && squeeze && b(&self.stick_click),
                quick_toggle_tap: idx == 0 && b(&self.primary),
                hand_pinch_distance_m: None,
            };
        }
        Ok(out)
    }
}

fn to_pose(p: xr::Posef) -> Pose {
    Pose {
        orientation: Quat::from_xyzw(
            p.orientation.x,
            p.orientation.y,
            p.orientation.z,
            p.orientation.w,
        ),
        position: Vec3::new(p.position.x, p.position.y, p.position.z),
    }
}

fn to_xr_pose(p: Pose) -> xr::Posef {
    xr::Posef {
        orientation: xr::Quaternionf {
            x: p.orientation.x,
            y: p.orientation.y,
            z: p.orientation.z,
            w: p.orientation.w,
        },
        position: xr::Vector3f {
            x: p.position.x,
            y: p.position.y,
            z: p.position.z,
        },
    }
}

fn create_gpu(requirements: &xr::d3d::Requirements) -> Result<Gpu> {
    let factory: IDXGIFactory1 = unsafe { CreateDXGIFactory1() }?;
    let mut index = 0;
    let adapter: IDXGIAdapter1 = loop {
        let adapter =
            unsafe { factory.EnumAdapters1(index) }.context("OpenXR runtime adapter not found")?;
        let luid = unsafe { adapter.GetDesc1() }?.AdapterLuid;
        if luid.LowPart == requirements.adapter_luid.LowPart
            && luid.HighPart == requirements.adapter_luid.HighPart
        {
            break adapter;
        }
        index += 1;
    };

    let mut device = None;
    let mut context = None;
    unsafe {
        D3D11CreateDevice(
            &adapter,
            D3D_DRIVER_TYPE_UNKNOWN,
            HMODULE::default(),
            D3D11_CREATE_DEVICE_BGRA_SUPPORT,
            Some(&[D3D_FEATURE_LEVEL_11_0]),
            D3D11_SDK_VERSION,
            Some(&mut device),
            None,
            Some(&mut context),
        )
    }?;
    Ok(Gpu {
        device: device.context("no D3D11 device")?,
        context: context.context("no D3D11 context")?,
    })
}

fn choose_format(session: &xr::Session<xr::D3D11>) -> Result<u32> {
    let formats = session.enumerate_swapchain_formats()?;
    // sRGB first, matching the Quest client's GL_SRGB8_ALPHA8 choice.
    for format in [DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_UNORM] {
        if formats.contains(&(format.0 as u32)) {
            return Ok(format.0 as u32);
        }
    }
    bail!("runtime offers no RGBA8 swapchain format: {formats:?}")
}

pub fn run(options: Options, quit: Arc<AtomicBool>) -> Result<()> {
    let entry = unsafe { xr::Entry::load() }
        .context("OpenXR loader not found (put openxr_loader.dll next to the exe or on PATH)")?;
    let available = entry.enumerate_extensions()?;
    if !available.khr_d3d11_enable {
        bail!("the active OpenXR runtime does not support XR_KHR_D3D11_enable");
    }

    let mut extensions = xr::ExtensionSet::default();
    extensions.khr_d3d11_enable = true;
    extensions.khr_composition_layer_cylinder = available.khr_composition_layer_cylinder;
    let has_tools = xr_tools::operator_layer_provides_tools(&entry);
    if has_tools {
        let mut name = xr_tools::EXTENSION_NAME.as_bytes().to_vec();
        name.push(0);
        extensions.other.push(name);
    }

    let instance = entry.create_instance(
        &xr::ApplicationInfo {
            application_name: "ALVR Overlay Harness",
            application_version: 1,
            engine_name: "alvr",
            engine_version: 1,
            api_version: xr::Version::new(1, 0, 0),
        },
        &extensions,
        &[],
    )?;
    let props = instance.properties()?;
    info!(
        "OpenXR runtime: {} {}",
        props.runtime_name, props.runtime_version
    );

    let system = instance.system(FORM_FACTOR)?;
    let gpu = create_gpu(&instance.graphics_requirements::<xr::D3D11>(system)?)?;
    let (session, mut frame_waiter, mut frame_stream) = unsafe {
        instance.create_session::<xr::D3D11>(
            system,
            &xr::d3d::SessionCreateInfoD3D11 {
                device: gpu.device.as_raw(),
            },
        )
    }?;

    let supports_cylinder = extensions.khr_composition_layer_cylinder;
    let harness = Rc::new(RefCell::new(Harness::new(
        supports_cylinder,
        options.storage_dir,
    )));
    xr_tools::install_main_thread_harness(Rc::clone(&harness));
    let tool_queue = if has_tools {
        xr_tools::register(&instance)
    } else {
        info!(
            "{} not available; run with tools\\ai-test\\overlay-harness.ps1 for agent tools",
            xr_tools::EXTENSION_NAME
        );
        None
    };

    let stage = session
        .create_reference_space(xr::ReferenceSpaceType::STAGE, xr::Posef::IDENTITY)
        .or_else(|_| {
            session.create_reference_space(xr::ReferenceSpaceType::LOCAL, xr::Posef::IDENTITY)
        })?;
    let view_space =
        session.create_reference_space(xr::ReferenceSpaceType::VIEW, xr::Posef::IDENTITY)?;
    let input = Input::new(&instance, &session)?;

    let format = choose_format(&session)?;
    let mut ui_slots: HashMap<UiSurfaceKind, TextureSwapchain> = HashMap::new();
    let mut atlas: Option<TextureSwapchain> = None;
    let mut beam = TextureSwapchain::new(&session, format, UVec2::splat(laser::BEAM_TEX_SIZE))?;
    beam.upload(&gpu, &laser::beam_rgba())?;
    let mut reticle =
        TextureSwapchain::new(&session, format, UVec2::splat(laser::RETICLE_TEX_SIZE))?;
    reticle.upload(&gpu, &laser::reticle_rgba())?;

    let mut event_storage = xr::EventDataBuffer::new();
    let mut running = false;
    let mut frame_count = 0u32;
    let mut last_stats = Instant::now();
    loop {
        if quit.load(Ordering::Relaxed) {
            match session.request_exit() {
                Ok(()) => (),
                Err(xr::sys::Result::ERROR_SESSION_NOT_RUNNING) => break,
                Err(e) => return Err(e.into()),
            }
        }

        while let Some(event) = instance.poll_event(&mut event_storage)? {
            match event {
                xr::Event::SessionStateChanged(e) => {
                    info!("session state: {:?}", e.state());
                    match e.state() {
                        xr::SessionState::READY => {
                            session.begin(VIEW_TYPE)?;
                            running = true;
                        }
                        xr::SessionState::STOPPING => {
                            session.end()?;
                            running = false;
                        }
                        xr::SessionState::EXITING | xr::SessionState::LOSS_PENDING => {
                            return Ok(());
                        }
                        _ => (),
                    }
                }
                xr::Event::InstanceLossPending(_) => return Ok(()),
                _ => (),
            }
        }
        if !running {
            std::thread::sleep(std::time::Duration::from_millis(50));
            continue;
        }

        let wait_start = Instant::now();
        let frame_state = frame_waiter.wait()?;
        let waited = wait_start.elapsed();
        frame_stream.begin()?;
        frame_count += 1;
        if last_stats.elapsed().as_secs() >= 10 {
            info!(
                "{:.1} fps, last xrWaitFrame {:.1} ms",
                frame_count as f32 / last_stats.elapsed().as_secs_f32(),
                waited.as_secs_f32() * 1000.0
            );
            frame_count = 0;
            last_stats = Instant::now();
        }
        let time = frame_state.predicted_display_time;

        if let Some(queue) = &tool_queue {
            queue.serve(&harness);
        }

        let head = view_space
            .locate(&stage, time)
            .ok()
            .filter(|l| {
                l.location_flags
                    .contains(xr::SpaceLocationFlags::ORIENTATION_VALID)
            })
            .map_or_else(crate::harness::default_head, |l| to_pose(l.pose));
        let hands = input.poll(&session, &stage, time)?;

        let mut h = harness.borrow_mut();
        let feedback = h.update_input(Instant::now(), head, hands);
        for ev in feedback {
            if let Some(pulse) = ev.haptic {
                input.apply_haptic(&session, pulse);
            }
        }
        let (panels, surfaces) = h.update_frame();

        if let Some(canvas) = h.take_atlas() {
            let size = UVec2::new(canvas.width, canvas.height);
            if atlas.as_ref().is_none_or(|a| a.size != size) {
                atlas = Some(TextureSwapchain::new(&session, format, size)?);
            }
            atlas.as_mut().unwrap().upload(&gpu, &canvas.pixels)?;
        }
        for surface in &surfaces {
            if let Some(upload) = &surface.upload {
                let needs_recreate = ui_slots
                    .get(&surface.kind)
                    .is_none_or(|s| s.size != surface.texture_size);
                if needs_recreate {
                    ui_slots.insert(
                        surface.kind,
                        TextureSwapchain::new(&session, format, surface.texture_size)?,
                    );
                }
                if let Some(slot) = ui_slots.get_mut(&surface.kind) {
                    slot.upload_surface(&gpu, upload)?;
                }
            }
        }
        let lasers = h.manager.active_lasers();
        drop(h);

        if !frame_state.should_render {
            frame_stream.end(time, xr::EnvironmentBlendMode::OPAQUE, &[])?;
            continue;
        }

        let alpha = xr::CompositionLayerFlags::BLEND_TEXTURE_SOURCE_ALPHA
            | xr::CompositionLayerFlags::UNPREMULTIPLIED_ALPHA;
        let mut quads: Vec<xr::CompositionLayerQuad<xr::D3D11>> = vec![];
        let mut cylinders: Vec<xr::CompositionLayerCylinderKHR<xr::D3D11>> = vec![];
        // Submission order = draw order: panels & UI sorted back-to-front, then laser on top.
        let mut order: Vec<(bool, usize)> = vec![];
        let uploaded_atlas = atlas.as_ref().filter(|a| a.uploaded);

        for item in sort_overlay_layers(&panels, &surfaces) {
            match item {
                OrderedOverlayLayer::Panel(i) => {
                    let Some(atlas) = uploaded_atlas else {
                        continue;
                    };
                    let panel = &panels[i];
                    let r = panel.atlas_rect;
                    let sub_image = xr::SwapchainSubImage::new()
                        .swapchain(&atlas.swapchain)
                        .image_array_index(0)
                        .image_rect(xr::Rect2Di {
                            offset: xr::Offset2Di {
                                x: r.x as i32,
                                y: r.y as i32,
                            },
                            extent: xr::Extent2Di {
                                width: r.width as i32,
                                height: r.height as i32,
                            },
                        });
                    match panel.shape {
                        OverlayShape::Cylinder { central_angle } if supports_cylinder => {
                            let angle =
                                central_angle.clamp(CYLINDER_MIN_ANGLE_RAD, CYLINDER_MAX_ANGLE_RAD);
                            let radius = cylinder_radius(panel.size_meters.x, angle);
                            order.push((true, cylinders.len()));
                            cylinders.push(
                                xr::CompositionLayerCylinderKHR::new()
                                    .space(&stage)
                                    .eye_visibility(xr::EyeVisibility::BOTH)
                                    .sub_image(sub_image)
                                    .pose(to_xr_pose(cylinder_layer_pose(
                                        panel.screen_center_pose,
                                        radius,
                                    )))
                                    .radius(radius)
                                    .central_angle(angle)
                                    .aspect_ratio(
                                        panel.size_meters.x / panel.size_meters.y.max(0.01),
                                    ),
                            );
                        }
                        _ => {
                    order.push((false, quads.len()));
                    quads.push(
                        xr::CompositionLayerQuad::new()
                            .layer_flags(alpha)
                            .space(&stage)
                                    .eye_visibility(xr::EyeVisibility::BOTH)
                                    .sub_image(sub_image)
                                    .pose(to_xr_pose(panel.screen_center_pose))
                                    .size(xr::Extent2Df {
                                        width: panel.size_meters.x,
                                        height: panel.size_meters.y,
                                    }),
                            );
                        }
                    }
                }
                OrderedOverlayLayer::Ui(i) => {
                    let surface = &surfaces[i];
                    let Some(slot) = ui_slots.get(&surface.kind).filter(|s| s.uploaded) else {
                        continue;
                    };
                    if surface.opacity <= 0.005 {
                        continue;
                    }
                    order.push((false, quads.len()));
                    quads.push(
                        xr::CompositionLayerQuad::new()
                            .layer_flags(alpha)
                            .space(&stage)
                            .eye_visibility(xr::EyeVisibility::BOTH)
                            .sub_image(slot.sub_image())
                            .pose(to_xr_pose(surface.pose))
                            .size(xr::Extent2Df {
                                width: surface.size_meters.x,
                                height: surface.size_meters.y,
                            }),
                    );
                }
            }
        }

        for l in lasers.into_iter().flatten() {
            let parts = laser::beam_quad(&l, head.position)
                .map(|q| (q, &beam))
                .into_iter()
                .chain([(laser::reticle_quad(&l, head.position), &reticle)]);
            for (q, texture) in parts {
                order.push((false, quads.len()));
                quads.push(
                    xr::CompositionLayerQuad::new()
                        .layer_flags(alpha)
                        .space(&stage)
                        .eye_visibility(xr::EyeVisibility::BOTH)
                        .sub_image(texture.sub_image())
                        .pose(to_xr_pose(q.pose))
                        .size(xr::Extent2Df {
                            width: q.width,
                            height: q.height,
                        }),
                );
            }
        }

        let layers: Vec<&xr::CompositionLayerBase<xr::D3D11>> = order
            .iter()
            .map(
                |&(is_cylinder, i)| -> &xr::CompositionLayerBase<xr::D3D11> {
                    if is_cylinder {
                        &cylinders[i]
                    } else {
                        &quads[i]
                    }
                },
            )
            .collect();
        frame_stream.end(time, xr::EnvironmentBlendMode::OPAQUE, &layers)?;
    }

    Ok(())
}
