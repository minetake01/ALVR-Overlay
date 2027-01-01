mod foveated_encoding;
mod graphics;
mod props;
mod tracking;

#[allow(
    non_camel_case_types,
    non_upper_case_globals,
    dead_code,
    non_snake_case,
    clippy::unseparated_literal_suffix
)]
mod bindings {
    include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
}
use bindings::*;

use alvr_common::{
    BUTTON_INFO, HAND_LEFT_ID, HAND_RIGHT_ID, HAND_TRACKER_LEFT_ID, HAND_TRACKER_RIGHT_ID, HEAD_ID,
    Pose, ViewParams, error,
    glam::Quat,
    parking_lot::{Mutex, RwLock},
    settings_schema::Switch,
    warn,
};
use alvr_filesystem as afs;
use alvr_packets::{ButtonValue, Haptics};
use alvr_server_core::{
    HandType, ServerCoreContext, ServerCoreEvent, ServerNegotiatedStreamingConfig,
};
use alvr_session::{
    BodyTrackingSinkConfig, CodecType, ControllersConfig, ControllersEmulationMode,
    PcUpscalingMethod, VassComputePath,
};
use foveated_encoding::EyeTrackedFoveation;
use std::{
    collections::VecDeque,
    ffi::{CString, OsStr, c_char, c_void},
    path::PathBuf,
    ptr,
    sync::{
        Once,
        atomic::{AtomicBool, AtomicU32, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

const FOVEATION_CENTER_HISTORY_CAPACITY: usize = 360;

static SERVER_CORE_CONTEXT: RwLock<Option<ServerCoreContext>> = RwLock::new(None);
static LOCAL_VIEW_PARAMS: RwLock<[ViewParams; 2]> = RwLock::new([ViewParams::DUMMY; 2]);
static HEAD_POSE_QUEUE: Mutex<VecDeque<(Duration, Pose)>> = Mutex::new(VecDeque::new());
static FOVEATION_CENTER_QUEUE: Mutex<VecDeque<(Duration, [[f32; 2]; 2])>> =
    Mutex::new(VecDeque::new());
static EYE_TRACKED_FOVEATION: Mutex<Option<EyeTrackedFoveation>> = Mutex::new(None);
static EVENT_LOOP_HANDLE: Mutex<Option<thread::JoinHandle<()>>> = Mutex::new(None);
static IDLE_INIT_HANDLE: Mutex<Option<thread::JoinHandle<()>>> = Mutex::new(None);
static FACTORY_INIT_DATA: Mutex<Option<FactoryInitData>> = Mutex::new(None);
static CONFIG_DIR: RwLock<Option<PathBuf>> = RwLock::new(None);

static PC_UPSCALE_JITTER_ACTIVE: AtomicBool = AtomicBool::new(false);
static PC_UPSCALE_JITTER_EYE_W: AtomicU32 = AtomicU32::new(0);
static PC_UPSCALE_JITTER_EYE_H: AtomicU32 = AtomicU32::new(0);
static PC_UPSCALE_JITTER_PHASE: AtomicU32 = AtomicU32::new(0);

const PC_UPSCALE_JITTER_PHASES: u32 = 8;

fn halton_sequence(mut index: u32, base: u32) -> f64 {
    let mut f = 1.0_f64;
    let mut r = 0.0_f64;
    while index > 0 {
        f /= base as f64;
        r += f * (index % base) as f64;
        index /= base;
    }
    r
}

fn apply_pc_upscale_pose_jitter(orientation: Quat) -> Quat {
    if !PC_UPSCALE_JITTER_ACTIVE.load(Ordering::Relaxed) {
        return orientation;
    }
    let eye_w = PC_UPSCALE_JITTER_EYE_W.load(Ordering::Relaxed);
    let eye_h = PC_UPSCALE_JITTER_EYE_H.load(Ordering::Relaxed);
    if eye_w == 0 || eye_h == 0 {
        return orientation;
    }

    let fov = LOCAL_VIEW_PARAMS.read()[0].fov;
    let dx = (fov.right.tan() as f64) - (fov.left.tan() as f64);
    let dy = (fov.up.tan() as f64) - (fov.down.tan() as f64);
    if dx <= 1e-6 || dy <= 1e-6 {
        return orientation;
    }

    let tan_x = dx / eye_w as f64;
    let tan_y = dy / eye_h as f64;

    let phase = (PC_UPSCALE_JITTER_PHASE.load(Ordering::Relaxed) % PC_UPSCALE_JITTER_PHASES) + 1;
    let jx = halton_sequence(phase, 2) - 0.5;
    let jy = halton_sequence(phase, 3) - 0.5;

    let yaw = (jx * tan_x).atan() as f32;
    let pitch = (jy * tan_y).atan() as f32;
    let q_jitter = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch);

    (orientation * q_jitter).normalize()
}

struct FactoryInitData {
    filesystem_layout: afs::Layout,
    early_hmd_initialization: bool,
}

fn make_settings(negotiated: Option<&ServerNegotiatedStreamingConfig>) -> Settings {
    let settings = alvr_server_core::settings();
    let video = &settings.video;
    let nvenc = &video.encoder_config.nvenc;
    let amf = &video.encoder_config.amf;
    let hdr = &video.encoder_config.hdr;

    let mut capture_frame_dir = [0_i8; 1024];
    let cstr = CString::new(settings.extra.capture.capture_frame_dir.as_str()).unwrap_or_default();
    let bytes = cstr.as_bytes_with_nul();
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr().cast(),
            capture_frame_dir.as_mut_ptr(),
            bytes.len().min(1024),
        )
    };

    let (controllers_enabled, controller_is_tracker, use_separate_hand_trackers) =
        if let Switch::Enabled(config) = &settings.headset.controllers {
            (
                true,
                matches!(config.emulation_mode, ControllersEmulationMode::ViveTracker),
                config
                    .hand_skeleton
                    .as_option()
                    .is_some_and(|c| c.steamvr_input_2_0),
            )
        } else {
            (false, false, false)
        };

    let body_tracking_vive_enabled =
        if let Switch::Enabled(config) = &settings.headset.body_tracking {
            matches!(config.sink, BodyTrackingSinkConfig::FakeViveTracker)
        } else if let Switch::Enabled(config) = &settings.headset.multimodal_tracking {
            config.detached_controllers_steamvr_sink
        } else {
            false
        };

    let body_tracking_has_legs = settings
        .headset
        .body_tracking
        .as_option()
        .map(|c| c.sources.meta.prefer_full_body)
        .unwrap_or(false);

    let foveated_encoding = negotiated.and_then(|n| n.foveated_encoding);
    let foveation_params = foveated_encoding.unwrap_or_default();

    let (enable_color_correction, brightness, contrast, saturation, gamma, sharpening) =
        if let Switch::Enabled(config) = &video.color_correction {
            (
                true,
                config.brightness,
                config.contrast,
                config.saturation,
                config.gamma,
                config.sharpening,
            )
        } else {
            (false, 0.0, 0.0, 0.0, 0.0, 0.0)
        };

    let (
        enable_pc_upscaling,
        pc_upscaling_method,
        pc_upscaling_sharpness,
        pc_upscaling_pose_jitter,
        pc_upscaling_vass_path,
    ) = if let Switch::Enabled(config) = &video.pc_upscaling {
        (
            true,
            match config.method {
                PcUpscalingMethod::Fsr1 => 0_u32,
                PcUpscalingMethod::Vass13 => 1_u32,
            },
            config.sharpness.clamp(0.0, 1.0),
            config.pose_jitter,
            match config.vass_compute_path {
                VassComputePath::Auto => 0_u32,
                VassComputePath::Compatibility => 1_u32,
                VassComputePath::Matrix => 2_u32,
            },
        )
    } else {
        (false, 0_u32, 0.0, false, 0_u32)
    };

    let mut pc_upscaling_assets_dir = [0_i8; 1024];
    if let Some(config_dir) = CONFIG_DIR.read().as_ref() {
        let dir = alvr_overlay_server::upscaler_assets::vass_assets_dir(config_dir);
        let dir_str = dir.to_string_lossy();
        let cstr = CString::new(dir_str.as_ref()).unwrap_or_default();
        let bytes = cstr.as_bytes_with_nul();
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr().cast(),
                pc_upscaling_assets_dir.as_mut_ptr(),
                bytes.len().min(1024),
            );
        }
    }

    let (render_width, render_height, target_width, target_height, refresh_rate) =
        if let Some(n) = negotiated {
            (
                n.transcoding_view_resolution.x * 2,
                n.transcoding_view_resolution.y,
                n.emulated_headset_view_resolution.x * 2,
                n.emulated_headset_view_resolution.y,
                n.refresh_rate as i32,
            )
        } else {
            let openvr = alvr_server_core::steamvr_hmd_init_config();
            (
                openvr.eye_resolution_width * 2,
                openvr.eye_resolution_height,
                openvr.target_eye_resolution_width * 2,
                openvr.target_eye_resolution_height,
                openvr.refresh_rate as i32,
            )
        };

    let (codec, h264_profile, use_10bit_encoder, encoding_gamma, enable_hdr) =
        if let Some(n) = negotiated {
            (
                n.codec as i32,
                n.h264_profile as i32,
                n.use_10bit_encoder,
                n.encoding_gamma as f64,
                n.enable_hdr,
            )
        } else {
            (0, 0, false, 0.0, false)
        };

    Settings {
        m_refreshRate: refresh_rate,
        m_renderWidth: render_width,
        m_renderHeight: render_height,
        m_recommendedTargetWidth: target_width as i32,
        m_recommendedTargetHeight: target_height as i32,
        m_nAdapterIndex: video.adapter_index as i32,
        m_captureFrameDir: capture_frame_dir,
        m_enableFoveatedEncoding: foveated_encoding.is_some(),
        m_foveatedEncoding: FfiFoveatedEncodingParams {
            encodedViewResolution: foveation_params.encoded_view_resolution,
            viewRatio: foveation_params.view_ratio,
            centerSize: foveation_params.center_size,
            centerShifts: foveation_params.center_shifts,
            edgeRatio: foveation_params.edge_ratio,
        },
        m_enableColorCorrection: enable_color_correction,
        m_brightness: brightness,
        m_contrast: contrast,
        m_saturation: saturation,
        m_gamma: gamma,
        m_sharpening: sharpening,
        m_enablePcUpscaling: enable_pc_upscaling,
        m_pcUpscalingMethod: pc_upscaling_method,
        m_pcUpscalingSharpness: pc_upscaling_sharpness,
        m_pcUpscalingPoseJitter: pc_upscaling_pose_jitter,
        m_pcUpscalingVassPath: pc_upscaling_vass_path,
        m_pcUpscalingAssetsDir: pc_upscaling_assets_dir,
        m_codec: codec,
        m_h264Profile: h264_profile,
        m_use10bitEncoder: use_10bit_encoder,
        m_encodingGamma: encoding_gamma,
        m_enableHdr: enable_hdr,
        m_forceHdrSrgbCorrection: hdr.force_hdr_srgb_correction,
        m_clampHdrExtendedRange: hdr.clamp_hdr_extended_range,
        m_enableAmfPreAnalysis: amf.enable_pre_analysis,
        m_enableVbaq: video.encoder_config.enable_vbaq,
        m_enableAmfHmqb: amf.enable_hmqb,
        m_useAmfPreproc: amf.use_preproc,
        m_amfPreProcSigma: amf.preproc_sigma,
        m_amfPreProcTor: amf.preproc_tor,
        m_encoderQualityPreset: video.encoder_config.quality_preset as u32,
        m_amdBitrateCorruptionFix: video.bitrate.image_corruption_fix,
        m_nvencQualityPreset: nvenc.quality_preset as u32,
        m_rateControlMode: video.encoder_config.rate_control_mode as u32,
        m_fillerData: video.encoder_config.filler_data,
        m_entropyCoding: video.encoder_config.entropy_coding as u32,
        m_forceSwEncoding: video.encoder_config.software.force_software_encoding,
        m_swThreadCount: video.encoder_config.software.thread_count,
        m_nvencTuningPreset: nvenc.tuning_preset as u32,
        m_nvencMultiPass: nvenc.multi_pass as u32,
        m_nvencAdaptiveQuantizationMode: nvenc.adaptive_quantization_mode as u32,
        m_nvencLowDelayKeyFrameScale: nvenc.low_delay_key_frame_scale,
        m_nvencRefreshRate: nvenc.refresh_rate,
        m_nvencEnableIntraRefresh: nvenc.enable_intra_refresh,
        m_nvencIntraRefreshPeriod: nvenc.intra_refresh_period,
        m_nvencIntraRefreshCount: nvenc.intra_refresh_count,
        m_nvencMaxNumRefFrames: nvenc.max_num_ref_frames,
        m_nvencGopLength: nvenc.gop_length,
        m_nvencPFrameStrategy: nvenc.p_frame_strategy,
        m_nvencRateControlMode: nvenc.rate_control_mode,
        m_nvencRcBufferSize: nvenc.rc_buffer_size,
        m_nvencRcInitialDelay: nvenc.rc_initial_delay,
        m_nvencRcMaxBitrate: nvenc.rc_max_bitrate,
        m_nvencRcAverageBitrate: nvenc.rc_average_bitrate,
        m_nvencEnableWeightedPrediction: nvenc.enable_weighted_prediction,
        m_minimumIdrIntervalMs: settings.connection.minimum_idr_interval_ms,
        m_enableViveTrackerProxy: settings.headset.enable_vive_tracker_proxy,
        m_trackingRefOnly: settings.headset.tracking_ref_only,
        m_enableLinuxVulkanAsyncCompute: settings.extra.patches.linux_async_compute,
        m_enableLinuxAsyncReprojection: settings.extra.patches.linux_async_reprojection,
        m_enableControllers: controllers_enabled,
        m_controllerIsTracker: controller_is_tracker,
        m_enableBodyTrackingFakeVive: body_tracking_vive_enabled,
        m_bodyTrackingHasLegs: body_tracking_has_legs,
        m_useSeparateHandTrackers: use_separate_hand_trackers,
    }
}

fn spawn_event_loop(events_receiver: mpsc::Receiver<ServerCoreEvent>) {
    let handle = thread::spawn(move || {
        if let Some(context) = &*SERVER_CORE_CONTEXT.read() {
            context.start_connection();
        }

        let mut last_resync = Instant::now();
        loop {
            let event = match events_receiver.recv_timeout(Duration::from_millis(5)) {
                Ok(event) => event,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            };

            match event {
                ServerCoreEvent::SetOpenvrProperty { device_id, prop } => {
                    props::set_openvr_prop(None, device_id, prop)
                }
                ServerCoreEvent::ClientConnected(config) => unsafe {
                    FOVEATION_CENTER_QUEUE.lock().clear();
                    *EYE_TRACKED_FOVEATION.lock() = config
                        .foveated_encoding
                        .filter(|_| {
                            alvr_server_core::settings()
                                .headset
                                .face_tracking
                                .as_option()
                                .is_some_and(|config| config.sink.eye_tracked_foveated_encoding)
                        })
                        .map(|params| {
                            EyeTrackedFoveation::new(params, config.transcoding_view_resolution)
                        });
                    if InitializeStreaming(make_settings(Some(&config))) {
                        RequestDriverResync();
                    } else {
                        SERVER_CORE_CONTEXT.write().take();

                        ShutdownSteamvr();
                    }
                },

                ServerCoreEvent::ClientDisconnected => unsafe {
                    DeinitializeStreaming();
                    *EYE_TRACKED_FOVEATION.lock() = None;
                    FOVEATION_CENTER_QUEUE.lock().clear();
                    PC_UPSCALE_JITTER_ACTIVE.store(false, Ordering::Relaxed);
                    PC_UPSCALE_JITTER_PHASE.store(0, Ordering::Relaxed);
                },
                ServerCoreEvent::Battery(info) => unsafe {
                    SetBattery(info.device_id, info.gauge_value, info.is_plugged)
                },
                ServerCoreEvent::PlayspaceSync(bounds) => unsafe {
                    SetChaperoneArea(bounds.x, bounds.y)
                },
                ServerCoreEvent::LocalViewParams(params) => unsafe {
                    *LOCAL_VIEW_PARAMS.write() = params;
                    if let Some(foveation) = &mut *EYE_TRACKED_FOVEATION.lock() {
                        foveation.view_params = Some(params);
                    }

                    let ffi_params = [
                        tracking::to_ffi_view_params(params[0]),
                        tracking::to_ffi_view_params(params[1]),
                    ];
                    SetLocalViewParams(ffi_params.as_ptr());
                },
                ServerCoreEvent::Tracking { poll_timestamp } => {
                    let headset_config = &alvr_server_core::settings().headset;

                    let controllers_config = headset_config.controllers.clone().into_option();
                    let track_body = headset_config.body_tracking.enabled();

                    let tracked = controllers_config.as_ref().is_some_and(|c| c.tracked);
                    let detached_controllers = headset_config
                        .multimodal_tracking
                        .as_option()
                        .is_some_and(|c| c.detached_controllers_steamvr_sink);

                    if let Some(context) = &*SERVER_CORE_CONTEXT.read() {
                        if let Some(foveation) = &mut *EYE_TRACKED_FOVEATION.lock() {
                            foveation.update(
                                poll_timestamp,
                                context.get_combined_eye_gaze(poll_timestamp),
                                Instant::now(),
                            );
                        }

                        let target_timestamp =
                            poll_timestamp + context.get_motion_to_photon_latency();
                        let controllers_pose_time_offset = context.get_tracker_pose_time_offset();
                        // We need to remove the additional offset that SteamVR adds
                        let target_controller_timestamp =
                            target_timestamp.saturating_sub(controllers_pose_time_offset);

                        let ffi_head_motion = if let Some(motion) =
                            context.get_device_motion(*HEAD_ID, poll_timestamp)
                        {
                            let mut motion = motion.predict(poll_timestamp, target_timestamp);
                            motion.pose.orientation =
                                apply_pc_upscale_pose_jitter(motion.pose.orientation);

                            let mut head_pose_queue_lock = HEAD_POSE_QUEUE.lock();
                            head_pose_queue_lock.push_back((poll_timestamp, motion.pose));
                            while head_pose_queue_lock.len() > 360 {
                                head_pose_queue_lock.pop_front();
                            }

                            tracking::to_ffi_motion(*HEAD_ID, motion)
                        } else {
                            FfiDeviceMotion::default()
                        };

                        let (ffi_left_controller_motion, ffi_right_controller_motion) =
                            if tracked && let Some(config) = &controllers_config {
                                let ffi_left_controller_motion = context
                                    .get_device_motion(*HAND_LEFT_ID, poll_timestamp)
                                    .map(|motion| {
                                        let motion = motion
                                            .predict(poll_timestamp, target_controller_timestamp);
                                        let motion = tracking::offset_controller_motion(
                                            config,
                                            *HAND_LEFT_ID,
                                            motion,
                                        );
                                        tracking::to_ffi_motion(*HAND_LEFT_ID, motion)
                                    });
                                let ffi_right_controller_motion = context
                                    .get_device_motion(*HAND_RIGHT_ID, poll_timestamp)
                                    .map(|motion| {
                                        let motion = motion
                                            .predict(poll_timestamp, target_controller_timestamp);
                                        let motion = tracking::offset_controller_motion(
                                            config,
                                            *HAND_RIGHT_ID,
                                            motion,
                                        );
                                        tracking::to_ffi_motion(*HAND_RIGHT_ID, motion)
                                    });

                                (ffi_left_controller_motion, ffi_right_controller_motion)
                            } else {
                                (None, None)
                            };

                        let (
                            ffi_left_hand_skeleton,
                            ffi_right_hand_skeleton,
                            use_separate_hand_trackers,
                            predict_hand_skeleton,
                        ) = if let Some(ControllersConfig {
                            hand_skeleton: Switch::Enabled(hand_skeleton_config),
                            ..
                        }) = controllers_config
                        {
                            let left_hand_skeleton = context
                                .get_hand_skeleton(HandType::Left, poll_timestamp)
                                .map(|s| {
                                    tracking::to_openvr_ffi_hand_skeleton(
                                        headset_config,
                                        *HAND_LEFT_ID,
                                        &s,
                                    )
                                });
                            let right_hand_skeleton = context
                                .get_hand_skeleton(HandType::Right, poll_timestamp)
                                .map(|s| {
                                    tracking::to_openvr_ffi_hand_skeleton(
                                        headset_config,
                                        *HAND_RIGHT_ID,
                                        &s,
                                    )
                                });

                            (
                                tracked.then_some(left_hand_skeleton).flatten(),
                                tracked.then_some(right_hand_skeleton).flatten(),
                                hand_skeleton_config.steamvr_input_2_0,
                                hand_skeleton_config.predict,
                            )
                        } else {
                            (None, None, false, false)
                        };

                        let ffi_left_hand_data = FfiHandData {
                            controllerMotion: if let Some(motion) = &ffi_left_controller_motion {
                                motion
                            } else {
                                ptr::null()
                            },
                            handSkeleton: if let Some(skeleton) = &ffi_left_hand_skeleton {
                                skeleton
                            } else {
                                ptr::null()
                            },
                            isHandTracker: use_separate_hand_trackers
                                && ffi_left_controller_motion.is_none()
                                && ffi_left_hand_skeleton.is_some(),
                            predictHandSkeleton: predict_hand_skeleton,
                        };
                        let ffi_right_hand_data = FfiHandData {
                            controllerMotion: if let Some(motion) = &ffi_right_controller_motion {
                                motion
                            } else {
                                ptr::null()
                            },
                            handSkeleton: if let Some(skeleton) = &ffi_right_hand_skeleton {
                                skeleton
                            } else {
                                ptr::null()
                            },
                            isHandTracker: use_separate_hand_trackers
                                && ffi_right_controller_motion.is_none()
                                && ffi_right_hand_skeleton.is_some(),
                            predictHandSkeleton: predict_hand_skeleton,
                        };

                        let ffi_body_tracker_motions = if track_body || detached_controllers {
                            tracking::BODY_TRACKER_IDS
                                .iter()
                                .filter_map(|id| {
                                    Some(tracking::to_ffi_motion(
                                        *id,
                                        context.get_device_motion(*id, poll_timestamp)?,
                                    ))
                                })
                                .collect::<Vec<_>>()
                        } else {
                            vec![]
                        };

                        // There are two pairs of controllers/hand tracking devices registered in
                        // OpenVR, two lefts and two rights. If enabled with use_separate_hand_trackers,
                        // we select at runtime which device to use (selected for left and right hand
                        // independently. Selection is done by setting deviceIsConnected.
                        unsafe {
                            SetTracking(
                                poll_timestamp.as_nanos() as _,
                                controllers_pose_time_offset.as_secs_f32(),
                                ffi_head_motion,
                                ffi_left_hand_data,
                                ffi_right_hand_data,
                                ffi_body_tracker_motions.as_ptr(),
                                ffi_body_tracker_motions.len() as i32,
                            )
                        };
                    }
                }
                ServerCoreEvent::Buttons(entries) => {
                    for entry in entries {
                        let value = match entry.value {
                            ButtonValue::Binary(value) => FfiButtonValue {
                                type_: FfiButtonType_BUTTON_TYPE_BINARY,
                                __bindgen_anon_1: FfiButtonValue__bindgen_ty_1 {
                                    binary: value.into(),
                                },
                            },

                            ButtonValue::Scalar(value) => FfiButtonValue {
                                type_: FfiButtonType_BUTTON_TYPE_SCALAR,
                                __bindgen_anon_1: FfiButtonValue__bindgen_ty_1 { scalar: value },
                            },
                        };
                        unsafe { SetButton(entry.path_id, value) };
                    }
                }
                ServerCoreEvent::RequestIDR => unsafe { RequestIDR() },
                ServerCoreEvent::CaptureFrame => unsafe { CaptureFrame() },
                ServerCoreEvent::GameRenderLatencyFeedback(game_latency) => {
                    if cfg!(target_os = "linux") && game_latency.as_secs_f32() > 0.25 {
                        let now = Instant::now();
                        if now.saturating_duration_since(last_resync).as_secs_f32() > 0.1 {
                            last_resync = now;
                            warn!("Desync detected. Attempting recovery.");
                            unsafe {
                                RequestDriverResync();
                            }
                        }
                    }
                }
                ServerCoreEvent::ShutdownPending | ServerCoreEvent::RestartPending => {
                    // Dropping the context
                    SERVER_CORE_CONTEXT.write().take();

                    // todo: send different HUD message for shutdown or restart
                    unsafe { ShutdownSteamvr() };
                }
                ServerCoreEvent::ProximityState(headset_is_worn) => unsafe {
                    SetProximityState(headset_is_worn)
                },
            }
        }

        unsafe { ShutdownOpenvrClient() };
    });
    *EVENT_LOOP_HANDLE.lock() = Some(handle);
}

#[unsafe(export_name = "DriverReadyIdle")]
extern "C" fn driver_ready_idle(set_default_chap: bool) {
    let handle = thread::spawn(move || {
        unsafe { InitOpenvrClient() };

        if set_default_chap {
            // call this when inside a new thread. Calling this on the parent thread will crash SteamVR
            unsafe {
                SetChaperoneArea(2.0, 2.0);
            }
        }
    });
    *IDLE_INIT_HANDLE.lock() = Some(handle);
}

/// # Safety
/// `instance_ptr` is a valid pointer to a `TrackedDevice` instance
#[unsafe(export_name = "RegisterButtons")]
pub unsafe extern "C" fn register_buttons(instance_ptr: *mut c_void, device_id: u64) {
    let mapped_device_id = if device_id == *HAND_TRACKER_LEFT_ID {
        *HAND_LEFT_ID
    } else if device_id == *HAND_TRACKER_RIGHT_ID {
        *HAND_RIGHT_ID
    } else {
        device_id
    };

    for button_id in alvr_server_core::registered_button_set() {
        if let Some(info) = BUTTON_INFO.get(&button_id) {
            if info.device_id == mapped_device_id {
                unsafe { RegisterButton(instance_ptr, button_id) };
            }
        } else {
            error!("Cannot register unrecognized button ID {button_id}");
        }
    }
}

#[unsafe(export_name = "HapticsSend")]
extern "C" fn send_haptics(device_id: u64, duration_s: f32, frequency: f32, amplitude: f32) {
    if let Ok(duration) = Duration::try_from_secs_f32(duration_s)
        && let Some(context) = &*SERVER_CORE_CONTEXT.read()
    {
        context.send_haptics(Haptics {
            device_id,
            duration,
            frequency,
            amplitude,
        });
    }
}

#[unsafe(export_name = "SetVideoConfigNals")]
extern "C" fn set_video_config_nals(buffer_ptr: *const u8, len: i32, codec: i32) {
    let codec = if codec == 0 {
        CodecType::H264
    } else if codec == 1 {
        CodecType::Hevc
    } else {
        CodecType::AV1
    };

    let mut config_buffer = vec![0; len as usize];

    unsafe { ptr::copy_nonoverlapping(buffer_ptr, config_buffer.as_mut_ptr(), len as usize) };

    if let Some(context) = &*SERVER_CORE_CONTEXT.read() {
        context.set_video_config_nals(config_buffer, codec);
    }
}

#[repr(C)]
struct FfiNalInfo {
    start: u32,
    body: u32,
    end: u32,
    nal_type: u8,
}

/// Shared Annex-B NAL splitter used by both the main and overlay C++ encoders.
#[unsafe(export_name = "AlvrSplitAnnexB")]
extern "C" fn alvr_split_annex_b(
    codec: i32,
    data: *const u8,
    len: u32,
    out: *mut FfiNalInfo,
    capacity: u32,
) -> u32 {
    if data.is_null() || len == 0 {
        return 0;
    }
    let codec = match codec {
        0 => CodecType::H264,
        1 => CodecType::Hevc,
        _ => CodecType::AV1,
    };
    let bytes = unsafe { std::slice::from_raw_parts(data, len as usize) };
    let nals = alvr_overlay_server::nal::split_annex_b_nals(codec, bytes);

    if !out.is_null() && capacity > 0 {
        let out = unsafe { std::slice::from_raw_parts_mut(out, capacity as usize) };
        for (dest, nal) in out.iter_mut().zip(nals.iter()) {
            *dest = FfiNalInfo {
                start: nal.start as u32,
                body: nal.body as u32,
                end: nal.end as u32,
                nal_type: nal.nal_type,
            };
        }
    }

    nals.len() as u32
}

#[unsafe(export_name = "GetEyeTrackedFoveationCenters")]
extern "C" fn get_eye_tracked_foveation_centers(timestamp_ns: u64) -> FfiFoveationCenters {
    let centers = EYE_TRACKED_FOVEATION
        .lock()
        .as_ref()
        .and_then(|foveation| foveation.centers(Duration::from_nanos(timestamp_ns)));

    FfiFoveationCenters {
        valid: centers.is_some(),
        centerShifts: centers.unwrap_or_default(),
    }
}

#[unsafe(export_name = "ReportEncoderFoveationCenters")]
extern "C" fn report_encoder_foveation_centers(
    timestamp_ns: u64,
    left_x: f32,
    left_y: f32,
    right_x: f32,
    right_y: f32,
) {
    let queue_mut = &mut *FOVEATION_CENTER_QUEUE.lock();
    queue_mut.push_back((
        Duration::from_nanos(timestamp_ns),
        [[left_x, left_y], [right_x, right_y]],
    ));
    while queue_mut.len() > FOVEATION_CENTER_HISTORY_CAPACITY {
        queue_mut.pop_front();
    }
}

#[unsafe(export_name = "VideoSend")]
extern "C" fn send_video(timestamp_ns: u64, buffer_ptr: *mut u8, len: i32, is_idr: bool) {
    if let Some(context) = &*SERVER_CORE_CONTEXT.read() {
        let timestamp = Duration::from_nanos(timestamp_ns);
        let buffer = unsafe { std::slice::from_raw_parts(buffer_ptr, len as usize) };

        let Some(head_pose) = HEAD_POSE_QUEUE
            .lock()
            .iter()
            .find_map(|(ts, pose)| (*ts == timestamp).then_some(*pose))
        else {
            // We can't submit the frame without its pose
            return;
        };

        let local_views_params = LOCAL_VIEW_PARAMS.read();

        let global_view_params = [
            ViewParams {
                pose: head_pose * local_views_params[0].pose,
                fov: local_views_params[0].fov,
            },
            ViewParams {
                pose: head_pose * local_views_params[1].pose,
                fov: local_views_params[1].fov,
            },
        ];

        // Keep entries until eviction, an encoder may output multiple NALs for one frame.
        let foveation_center_shifts =
            FOVEATION_CENTER_QUEUE
                .lock()
                .iter()
                .rev()
                .find_map(|(frame_timestamp, centers)| {
                    (*frame_timestamp == timestamp).then_some(*centers)
                });

        context.send_video_nal(
            timestamp,
            global_view_params,
            foveation_center_shifts,
            is_idr,
            buffer.to_vec(),
        );
    }
}

#[unsafe(export_name = "GetDynamicEncoderParams")]
extern "C" fn get_dynamic_encoder_params() -> FfiDynamicEncoderParams {
    if let Some(context) = &*SERVER_CORE_CONTEXT.read()
        && let Some(params) = context.get_dynamic_encoder_params()
    {
        FfiDynamicEncoderParams {
            updated: 1,
            bitrate_bps: params.bitrate_bps as u64,
            framerate: params.framerate,
        }
    } else {
        FfiDynamicEncoderParams::default()
    }
}

#[unsafe(export_name = "ReportComposed")]
extern "C" fn report_composed(timestamp_ns: u64, offset_ns: u64) {
    if let Some(context) = &*SERVER_CORE_CONTEXT.read() {
        context.report_composed(
            Duration::from_nanos(timestamp_ns),
            Duration::from_nanos(offset_ns),
        );
    }
}

#[unsafe(export_name = "ReportPresent")]
extern "C" fn report_present(timestamp_ns: u64, offset_ns: u64) {
    if let Some(context) = &*SERVER_CORE_CONTEXT.read() {
        context.report_present(
            Duration::from_nanos(timestamp_ns),
            Duration::from_nanos(offset_ns),
        );
    }
}

#[unsafe(export_name = "ReportPcUpscaleTimeMs")]
extern "C" fn report_pc_upscale_time_ms(ms: f32) {
    if let Some(context) = &*SERVER_CORE_CONTEXT.read() {
        context.report_pc_upscale_time_ms(ms);
    }
}

#[unsafe(export_name = "UpdatePcUpscaleJitterState")]
extern "C" fn update_pc_upscale_jitter_state(
    active: bool,
    eye_width: u32,
    eye_height: u32,
    advance_phase: bool,
) {
    PC_UPSCALE_JITTER_ACTIVE.store(active, Ordering::Relaxed);
    if active && eye_width > 0 && eye_height > 0 {
        PC_UPSCALE_JITTER_EYE_W.store(eye_width, Ordering::Relaxed);
        PC_UPSCALE_JITTER_EYE_H.store(eye_height, Ordering::Relaxed);
        if advance_phase {
            PC_UPSCALE_JITTER_PHASE.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(windows)]
fn sleep_precise(duration: Duration) {
    use std::cell::Cell;

    const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
    const TIMER_ALL_ACCESS: u32 = 0x001F_0003;
    const INFINITE: u32 = 0xFFFF_FFFF;
    const SPIN_MARGIN: Duration = Duration::from_micros(500);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateWaitableTimerExW(
            lp_timer_attributes: *mut c_void,
            lp_timer_name: *const u16,
            dw_flags: u32,
            dw_desired_access: u32,
        ) -> *mut c_void;
        fn SetWaitableTimer(
            h_timer: *mut c_void,
            lp_due_time: *const i64,
            l_period: i32,
            pfn_completion_routine: *mut c_void,
            lp_arg_to_completion_routine: *mut c_void,
            f_resume: i32,
        ) -> i32;
        fn WaitForSingleObject(h_handle: *mut c_void, dw_milliseconds: u32) -> u32;
    }

    thread_local! {
        static HIGH_RES_TIMER: Cell<*mut c_void> = const { Cell::new(ptr::null_mut()) };
    }

    let deadline = Instant::now() + duration;
    if let Some(sleep_part) = duration.checked_sub(SPIN_MARGIN)
        && !sleep_part.is_zero()
    {
        let timer = HIGH_RES_TIMER.with(|cell| {
            let mut h = cell.get();
            if h.is_null() {
                h = unsafe {
                    CreateWaitableTimerExW(
                        ptr::null_mut(),
                        ptr::null(),
                        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                        TIMER_ALL_ACCESS,
                    )
                };
                cell.set(h);
            }
            h
        });

        if !timer.is_null() {
            // Relative time in 100-nanosecond intervals (negative = relative).
            let due_time = -((sleep_part.as_nanos() / 100).max(1) as i64);
            let ok = unsafe {
                SetWaitableTimer(timer, &due_time, 0, ptr::null_mut(), ptr::null_mut(), 0)
            };
            if ok != 0 {
                unsafe { WaitForSingleObject(timer, INFINITE) };
            } else {
                thread::sleep(sleep_part);
            }
        } else {
            thread::sleep(sleep_part);
        }
    }

    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

#[cfg(not(windows))]
fn sleep_precise(duration: Duration) {
    thread::sleep(duration);
}

#[unsafe(export_name = "WaitForVSync")]
extern "C" fn wait_for_vsync() {
    // Default 120Hz-ish wait if StatisticsManager isn't up.
    // We use 120Hz-ish so that SteamVR doesn't accidentally get
    // any weird ideas about our display Hz with its frame pacing.
    static PRE_HEADSET_STATS_WAIT_INTERVAL: Duration = Duration::from_millis(8);

    // NB: don't sleep while locking SERVER_DATA_MANAGER or SERVER_CORE_CONTEXT
    let sleep_duration = SERVER_CORE_CONTEXT
        .read()
        .as_ref()
        .and_then(|ctx| ctx.duration_until_next_vsync());

    if let Some(duration) = sleep_duration {
        if alvr_server_core::settings()
            .video
            .enforce_server_frame_pacing
        {
            sleep_precise(duration);
        } else {
            thread::yield_now();
        }
    } else {
        // StatsManager isn't up because the headset hasn't connected,
        // safety fallback to prevent deadlocking.
        thread::sleep(PRE_HEADSET_STATS_WAIT_INTERVAL);
    }
}

#[unsafe(export_name = "ShutdownRuntime")]
pub extern "C" fn shutdown_driver() {
    SERVER_CORE_CONTEXT.write().take();

    // join driver threads so the dll isn't unloaded while they're still running
    if let Some(handle) = EVENT_LOOP_HANDLE.lock().take() {
        handle.join().ok();
    }
    if let Some(handle) = IDLE_INIT_HANDLE.lock().take() {
        handle.join().ok();
    }
}

/// This is the SteamVR/OpenVR entry point
/// # Safety
#[unsafe(no_mangle)]
pub unsafe extern "C" fn HmdDriverFactory(
    interface_name: *const c_char,
    return_code: *mut i32,
) -> *mut c_void {
    let Ok(driver_dir) = alvr_server_io::get_driver_dir_from_registered() else {
        return ptr::null_mut();
    };
    let Some(filesystem_layout) =
        alvr_filesystem::filesystem_layout_from_openvr_driver_root_dir(&driver_dir)
    else {
        return ptr::null_mut();
    };

    let system = sysinfo::System::new_all();
    let dashboard_processes = system
        .processes_by_name(OsStr::new(&afs::dashboard_fname()))
        .collect::<Vec<_>>();

    // When there is already a ALVR dashboard running, initialize the HMD device early to
    // avoid buggy SteamVR behavior
    // defer heavy init to InitializeRuntime() so a factory probe
    // (e.g. steam.exe enumerating drivers) doesn't spawn threads
    *FACTORY_INIT_DATA.lock() = Some(FactoryInitData {
        filesystem_layout,
        early_hmd_initialization: !dashboard_processes.is_empty(),
    });

    unsafe { CppOpenvrEntryPoint(interface_name, return_code) }
}

#[unsafe(export_name = "LogError")]
unsafe extern "C" fn log_error(string_ptr: *const c_char) {
    unsafe { alvr_server_core::alvr_error(string_ptr) };
}

#[unsafe(export_name = "LogWarn")]
unsafe extern "C" fn log_warn(string_ptr: *const c_char) {
    unsafe { alvr_server_core::alvr_warn(string_ptr) };
}

#[unsafe(export_name = "LogInfo")]
unsafe extern "C" fn log_info(string_ptr: *const c_char) {
    unsafe { alvr_server_core::alvr_info(string_ptr) };
}

#[unsafe(export_name = "LogDebug")]
unsafe extern "C" fn log_debug(string_ptr: *const c_char) {
    unsafe { alvr_server_core::alvr_dbg_server_impl(string_ptr) };
}

#[unsafe(export_name = "LogEncoder")]
unsafe extern "C" fn log_encoder(string_ptr: *const c_char) {
    unsafe { alvr_server_core::alvr_dbg_encoder(string_ptr) };
}

#[unsafe(export_name = "LogPeriodically")]
unsafe extern "C" fn log_periodically(tag_ptr: *const c_char, string_ptr: *const c_char) {
    unsafe { alvr_server_core::alvr_log_periodically(tag_ptr, string_ptr) };
}

#[unsafe(export_name = "PathStringToHash")]
unsafe extern "C" fn path_string_to_hash(path: *const c_char) -> u64 {
    unsafe { alvr_server_core::alvr_path_to_id(path) }
}

#[unsafe(export_name = "GetSerialNumber")]
extern "C" fn get_serial_number(device_id: u64, out_str: *mut c_char) -> u64 {
    props::get_serial_number(device_id, out_str)
}

#[unsafe(export_name = "SetOpenvrProps")]
extern "C" fn set_openvr_props(instance_ptr: *mut c_void, device_id: u64) {
    props::set_device_openvr_props(instance_ptr, device_id)
}

// called from DriverProvider::Init()
#[unsafe(export_name = "InitializeRuntime")]
pub extern "C" fn initialize_runtime() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let Some(init_data) = FACTORY_INIT_DATA.lock().take() else {
            return;
        };
        let filesystem_layout = init_data.filesystem_layout;
        *CONFIG_DIR.write() = Some(filesystem_layout.config_dir.clone());

        alvr_server_core::initialize_environment(filesystem_layout.clone());

        let log_to_disk = alvr_server_core::settings().extra.logging.log_to_disk;

        alvr_server_core::init_logging(
            log_to_disk.then(|| filesystem_layout.session_log()),
            Some(filesystem_layout.crash_log()),
        );

        unsafe {
            g_sessionPath = CString::new(filesystem_layout.session().to_string_lossy().to_string())
                .unwrap()
                .into_raw();
            g_driverRootDir = CString::new(
                filesystem_layout
                    .openvr_driver_root_dir
                    .to_string_lossy()
                    .to_string(),
            )
            .unwrap()
            .into_raw();
        };

        graphics::initialize_shaders();

        unsafe {
            CppInit(init_data.early_hmd_initialization, make_settings(None));
        }

        let (context, events_receiver) = ServerCoreContext::new();

        *SERVER_CORE_CONTEXT.write() = Some(context);

        spawn_event_loop(events_receiver);
    });
}
