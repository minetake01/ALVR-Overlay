use crate::{
    atlas::{AtlasPacker, FramePacer},
    display_mode::DisplayModeController,
    host_config::{host_config_modified_time, load_host_config, save_host_config},
    traits::{
        CaptureBackend, EncoderBackend, InputInjector, NotificationBackend, SystemStatusBackend,
    },
    voice::VoiceSessionController,
};
use alvr_common::{
    anyhow::Result,
    error,
    glam::UVec2,
    info,
    parking_lot::{Condvar, Mutex},
};
use alvr_overlay_protocol::{
    AtlasLayout, AudioDeviceVolume, CaptureSourceId, CaptureSourceInfo, OverlayClientPacket,
    OverlayDecoderConfig, OverlayId, OverlayKeyEvent, OverlayPointerEvent, OverlayServerPacket,
    OverlayVideoPacketHeader,
};
use alvr_session::CodecType;
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::Arc,
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

const MIN_OVERLAY_BITRATE_MBPS: u32 = 10;
const MAX_OVERLAY_BITRATE_MBPS: u32 = 100;
const DEFAULT_MAX_FPS: u32 = 60;
const DEFAULT_MAX_ATLAS_RES: UVec2 = UVec2::new(3840, 2160);
const SYSTEM_STATUS_INTERVAL: Duration = Duration::from_millis(500);
const HOST_CONFIG_POLL_INTERVAL: Duration = Duration::from_secs(1);

pub struct OverlayServerCallbacks {
    pub send_control: Arc<dyn Fn(OverlayServerPacket) + Send + Sync>,
    pub send_video: Arc<dyn Fn(OverlayVideoPacketHeader, Vec<u8>) + Send + Sync>,
    pub on_hand_overlay_capture: Arc<dyn Fn(bool, bool) + Send + Sync>,
}

struct SharedCommandQueue {
    commands: VecDeque<OverlayClientPacket>,
    shutdown: bool,
}

/// Manages PC-side overlay capture, atlas compositing, hardware encoding, and OS input injection
/// on a dedicated worker thread isolated from SteamVR's VR compositor loop.
pub struct OverlayServerRuntime {
    queue: Arc<(Mutex<SharedCommandQueue>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl OverlayServerRuntime {
    pub fn start(
        codec: CodecType,
        config_dir: PathBuf,
        callbacks: OverlayServerCallbacks,
        backend_factory: impl FnOnce() -> Result<PlatformBackends> + Send + 'static,
    ) -> Self {
        let queue = Arc::new((
            Mutex::new(SharedCommandQueue {
                commands: VecDeque::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));

        let worker_queue = Arc::clone(&queue);
        let worker = thread::Builder::new()
            .name("alvr-overlay-server".into())
            .spawn(move || {
                match backend_factory() {
                    Ok(backends) => {
                        run_worker(codec, config_dir, callbacks, backends, worker_queue)
                    }
                    Err(e) => {
                        let msg = format!("Overlay server initialization failed: {e:#}");
                        error!("{msg}");
                        (callbacks.send_control)(OverlayServerPacket::Error(msg));
                    }
                }
            })
            .expect("failed to spawn overlay server thread");

        Self {
            queue,
            worker: Some(worker),
        }
    }

    pub fn handle_client_packet(&self, packet: OverlayClientPacket) {
        let (lock, cvar) = &*self.queue;
        let mut q = lock.lock();
        if !q.shutdown {
            q.commands.push_back(packet);
            cvar.notify_one();
        }
    }
}

impl Drop for OverlayServerRuntime {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.queue;
        {
            let mut q = lock.lock();
            q.shutdown = true;
            cvar.notify_all();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

pub struct PlatformBackends {
    pub capture: Box<dyn CaptureBackend>,
    pub encoder: Box<dyn EncoderBackend>,
    pub input: Box<dyn InputInjector>,
    pub system: Box<dyn SystemStatusBackend>,
    pub notifications: Box<dyn NotificationBackend>,
}

fn run_worker(
    codec: CodecType,
    config_dir: PathBuf,
    callbacks: OverlayServerCallbacks,
    mut backends: PlatformBackends,
    queue: Arc<(Mutex<SharedCommandQueue>, Condvar)>,
) {
    let mut packer = AtlasPacker::default();
    let mut pacer = FramePacer::new(DEFAULT_MAX_FPS);
    let mut active_layout: Option<AtlasLayout> = None;
    let mut streaming_active = false;
    let mut has_captured_frame = false;
    let mut last_csd: Option<Vec<u8>> = None;
    let mut host_cfg = load_host_config(&config_dir);
    let mut last_cfg_mtime = host_config_modified_time(&config_dir);
    let mut max_fps = host_cfg.max_fps.clamp(1, 120);
    let mut max_atlas_res = if host_cfg.max_atlas_resolution.x >= 160
        && host_cfg.max_atlas_resolution.y >= 160
    {
        host_cfg.max_atlas_resolution
    } else {
        DEFAULT_MAX_ATLAS_RES
    };
    let mut bitrate_bps =
        host_cfg.bitrate_mbps.clamp(MIN_OVERLAY_BITRATE_MBPS, MAX_OVERLAY_BITRATE_MBPS) * 1_000_000;
    backends
        .capture
        .set_sharpening(host_cfg.pre_encode_sharpening);
    backends
        .input
        .set_elevated_relay(host_cfg.elevated_input_helper);
    let mut last_status_sent = Instant::now() - SYSTEM_STATUS_INTERVAL;
    let mut last_sent_status: Option<alvr_overlay_protocol::HostSystemStatus> = None;
    let mut last_cfg_poll = Instant::now();
    let mut voice_ctrl = VoiceSessionController::new();
    let mut last_voice_status = voice_ctrl.current_status(&config_dir, &host_cfg);
    let mut display_mode = DisplayModeController::new(config_dir.clone());
    let mut pending_display_refresh = false;
    let epoch = Instant::now();

    if host_cfg.auto_apply_display_scale {
        for (device_name, &saved) in &host_cfg.saved_monitor_scales {
            if let Err(e) = display_mode.apply_saved_scale(device_name, saved) {
                let msg = format!("Applying saved display scale for {device_name} failed: {e:#}");
                error!("{msg}");
                (callbacks.send_control)(OverlayServerPacket::Error(msg));
            }
        }
    }

    // Sync initial host config & voice state to VR client (opt-in voice defaults to Disabled)
    (callbacks.send_control)(OverlayServerPacket::HostConfig(host_cfg.clone()));
    (callbacks.send_control)(OverlayServerPacket::VoiceStatus(last_voice_status.clone()));

    // Proactively send initial available monitors so client can open immediately.
    match enumerate_enriched_sources(&mut backends, &display_mode, max_atlas_res) {
        Ok(sources) => {
            (callbacks.send_control)(OverlayServerPacket::AvailableSources(sources));
        }
        Err(e) => {
            let msg = format!("Overlay source enumeration failed: {e:#}");
            error!("{msg}");
            (callbacks.send_control)(OverlayServerPacket::Error(msg));
        }
    }

    let (lock, cvar) = &*queue;

    loop {
        // Drain pending client commands. When hidden/idle, park until a command arrives so
        // hidden overlays consume 0% GPU/CPU/network.
        let mut pending = Vec::new();
        {
            let mut q = lock.lock();
            if !streaming_active && q.commands.is_empty() && !q.shutdown {
                cvar.wait_for(&mut q, Duration::from_millis(250));
            }
            if q.shutdown {
                break;
            }
            while let Some(cmd) = q.commands.pop_front() {
                pending.push(cmd);
            }
        }

        for cmd in pending {
            match cmd {
                OverlayClientPacket::RequestSources => {
                    match enumerate_enriched_sources(&mut backends, &display_mode, max_atlas_res) {
                        Ok(sources) => {
                            (callbacks.send_control)(OverlayServerPacket::AvailableSources(sources));
                        }
                        Err(e) => {
                            let msg = format!("Overlay source enumeration failed: {e:#}");
                            error!("{msg}");
                            (callbacks.send_control)(OverlayServerPacket::Error(msg));
                        }
                    }
                }
                OverlayClientPacket::RequestIdr => {
                    pacer.request_idr();
                }
                OverlayClientPacket::SetStreamingActive(active) => {
                    if !active {
                        streaming_active = false;
                    } else if active_layout.is_some() {
                        streaming_active = true;
                        pacer.request_idr();
                    } else {
                        // Client turned overlay on without explicitly picking tiles yet:
                        // default to the primary monitor so single-click toggle works immediately.
                        match backends.capture.enumerate_sources() {
                            Ok(sources) => {
                                if let Some(primary) = sources
                                    .iter()
                                    .find(|s| s.is_primary)
                                    .or_else(|| sources.first())
                                {
                                    let requested = vec![(OverlayId(1), primary.id.clone())];
                                    if let Err(e) = reconfigure_pipeline(
                                        &requested,
                                        max_atlas_res,
                                        max_fps,
                                        bitrate_bps,
                                        codec,
                                        &mut packer,
                                        &mut pacer,
                                        &mut backends,
                                        &mut active_layout,
                                        &mut last_csd,
                                        &callbacks,
                                    ) {
                                        let msg = format!("Overlay pipeline init failed: {e:#}");
                                        error!("{msg}");
                                        (callbacks.send_control)(OverlayServerPacket::Error(msg));
                                        clear_pipeline(
                                            &mut backends,
                                            &mut active_layout,
                                            &mut streaming_active,
                                            &mut has_captured_frame,
                                            &mut last_csd,
                                        );
                                    } else {
                                        streaming_active = true;
                                        has_captured_frame = false;
                                        pacer.request_idr();
                                    }
                                } else {
                                    clear_pipeline(
                                        &mut backends,
                                        &mut active_layout,
                                        &mut streaming_active,
                                        &mut has_captured_frame,
                                        &mut last_csd,
                                    );
                                }
                            }
                            Err(e) => {
                                let msg = format!("Overlay source enumeration failed: {e:#}");
                                error!("{msg}");
                                (callbacks.send_control)(OverlayServerPacket::Error(msg));
                                clear_pipeline(
                                    &mut backends,
                                    &mut active_layout,
                                    &mut streaming_active,
                                    &mut has_captured_frame,
                                    &mut last_csd,
                                );
                            }
                        }
                    }
                }
                OverlayClientPacket::SetActiveTiles {
                    tiles,
                    max_atlas_resolution,
                    max_fps: requested_fps,
                } => {
                    max_atlas_res = max_atlas_resolution;
                    max_fps = requested_fps.clamp(1, 120);
                    if tiles.is_empty() {
                        clear_pipeline(
                            &mut backends,
                            &mut active_layout,
                            &mut streaming_active,
                            &mut has_captured_frame,
                            &mut last_csd,
                        );
                    } else if let Err(e) = reconfigure_pipeline(
                        &tiles,
                        max_atlas_res,
                        max_fps,
                        bitrate_bps,
                        codec,
                        &mut packer,
                        &mut pacer,
                        &mut backends,
                        &mut active_layout,
                        &mut last_csd,
                        &callbacks,
                    ) {
                        let msg = format!("Overlay tile reconfigure failed: {e:#}");
                        error!("{msg}");
                        (callbacks.send_control)(OverlayServerPacket::Error(msg));
                        clear_pipeline(
                            &mut backends,
                            &mut active_layout,
                            &mut streaming_active,
                            &mut has_captured_frame,
                            &mut last_csd,
                        );
                    } else {
                        has_captured_frame = false;
                    }
                }
                OverlayClientPacket::Pointer(event) => {
                    let overlay_id = match event {
                        OverlayPointerEvent::Move { overlay_id, .. }
                        | OverlayPointerEvent::Button { overlay_id, .. }
                        | OverlayPointerEvent::Scroll { overlay_id, .. } => overlay_id,
                    };
                    if let Some(layout) = &active_layout
                        && let Some(tile) = layout.tiles.iter().find(|t| t.overlay_id == overlay_id)
                        && let Some(rect) = backends.capture.source_desktop_rect(&tile.source_id)
                        && let Err(e) = backends.input.inject_pointer(event, rect)
                    {
                        error!("Overlay pointer injection failed: {e:#}");
                    }
                }
                OverlayClientPacket::Key(event) => {
                    if let Err(e) = backends.input.inject_key(event) {
                        error!("Overlay key injection failed: {e:#}");
                    }
                }
                OverlayClientPacket::UpdateHostConfig(new_cfg) => {
                    host_cfg = new_cfg;
                    voice_ctrl.on_config_updated(&host_cfg);
                    backends
                        .input
                        .set_elevated_relay(host_cfg.elevated_input_helper);
                    if let Err(e) = save_host_config(&config_dir, &host_cfg) {
                        error!("Failed to save overlay host config: {e:#}");
                    }
                    last_cfg_mtime = host_config_modified_time(&config_dir);
                    let vs = voice_ctrl.current_status(&config_dir, &host_cfg);
                    if vs != last_voice_status {
                        last_voice_status = vs.clone();
                        (callbacks.send_control)(OverlayServerPacket::VoiceStatus(vs));
                    }
                }
                OverlayClientPacket::VoiceToggle => {
                    let send_control = Arc::clone(&callbacks.send_control);
                    let q_text = Arc::clone(&queue);
                    voice_ctrl.toggle(
                        config_dir.clone(),
                        &host_cfg,
                        Arc::new(move |status| {
                            (send_control)(OverlayServerPacket::VoiceStatus(status));
                        }),
                        Arc::new(move |text| {
                            let (lock, cvar) = &*q_text;
                            let mut q = lock.lock();
                            if !q.shutdown {
                                q.commands
                                    .push_back(OverlayClientPacket::Key(OverlayKeyEvent::Text(text)));
                                cvar.notify_one();
                            }
                        }),
                    );
                    last_voice_status = voice_ctrl.current_status(&config_dir, &host_cfg);
                }
                OverlayClientPacket::SetMasterVolume { volume, muted } => {
                    if let Err(e) = backends.system.set_master_volume(AudioDeviceVolume {
                        master_volume: volume,
                        muted,
                    }) {
                        error!("Overlay volume update failed: {e:#}");
                    } else {
                        let status = backends.system.query_status();
                        last_sent_status = Some(status.clone());
                        (callbacks.send_control)(OverlayServerPacket::SystemStatus(status));
                        last_status_sent = Instant::now();
                    }
                }
                OverlayClientPacket::SetHandOverlayCapture { left, right } => {
                    (callbacks.on_hand_overlay_capture)(left, right);
                }
                OverlayClientPacket::SetMetricsIntervalMs(_) => {
                    // Handled directly by `alvr_server_core` StatisticsManager.
                }
                OverlayClientPacket::AdjustSourceScale {
                    source_id,
                    direction,
                    max_resolution,
                } => match source_id {
                    CaptureSourceId::Monitor { device_name, .. } => {
                        match display_mode.step_monitor(&device_name, direction, max_resolution) {
                            Ok(Some((applied, is_original))) => {
                                pending_display_refresh = true;
                                if is_original {
                                    host_cfg.saved_monitor_scales.remove(&device_name);
                                } else {
                                    host_cfg.saved_monitor_scales.insert(device_name, applied);
                                }
                                if let Err(e) = save_host_config(&config_dir, &host_cfg) {
                                    error!("Failed to save monitor display scale: {e:#}");
                                }
                                last_cfg_mtime = host_config_modified_time(&config_dir);
                                (callbacks.send_control)(OverlayServerPacket::HostConfig(
                                    host_cfg.clone(),
                                ));
                            }
                            Ok(None) => {
                                if let Ok(sources) = enumerate_enriched_sources(
                                    &mut backends,
                                    &display_mode,
                                    max_atlas_res,
                                ) {
                                    (callbacks.send_control)(
                                        OverlayServerPacket::AvailableSources(sources),
                                    );
                                }
                            }
                            Err(e) => {
                                let msg =
                                    format!("Adjusting display scale for {device_name} failed: {e:#}");
                                error!("{msg}");
                                (callbacks.send_control)(OverlayServerPacket::Error(msg));
                            }
                        }
                    }
                    CaptureSourceId::Window { hwnd } => {
                        match display_mode.step_window(hwnd, direction, max_resolution) {
                            Ok(true) => {
                                pending_display_refresh = true;
                            }
                            Ok(false) => {
                                if let Ok(sources) = enumerate_enriched_sources(
                                    &mut backends,
                                    &display_mode,
                                    max_atlas_res,
                                ) {
                                    (callbacks.send_control)(
                                        OverlayServerPacket::AvailableSources(sources),
                                    );
                                }
                            }
                            Err(e) => {
                                let msg = format!("Resizing window 0x{hwnd:X} failed: {e:#}");
                                error!("{msg}");
                                (callbacks.send_control)(OverlayServerPacket::Error(msg));
                            }
                        }
                    }
                },
                OverlayClientPacket::RestoreSourceScale { source_id } => match source_id {
                    CaptureSourceId::Monitor { device_name, .. } => {
                        match display_mode.restore_monitor(&device_name) {
                            Ok(changed) => {
                                if host_cfg.saved_monitor_scales.remove(&device_name).is_some() {
                                    if let Err(e) = save_host_config(&config_dir, &host_cfg) {
                                        error!("Failed to save host config after restore: {e:#}");
                                    }
                                    last_cfg_mtime = host_config_modified_time(&config_dir);
                                    (callbacks.send_control)(OverlayServerPacket::HostConfig(
                                        host_cfg.clone(),
                                    ));
                                }
                                if changed {
                                    pending_display_refresh = true;
                                } else if let Ok(sources) = enumerate_enriched_sources(
                                    &mut backends,
                                    &display_mode,
                                    max_atlas_res,
                                ) {
                                    (callbacks.send_control)(
                                        OverlayServerPacket::AvailableSources(sources),
                                    );
                                }
                            }
                            Err(e) => {
                                let msg =
                                    format!("Restoring display scale for {device_name} failed: {e:#}");
                                error!("{msg}");
                                (callbacks.send_control)(OverlayServerPacket::Error(msg));
                            }
                        }
                    }
                    CaptureSourceId::Window { hwnd } => match display_mode.restore_window(hwnd) {
                        Ok(true) => {
                            pending_display_refresh = true;
                        }
                        Ok(false) => {
                            if let Ok(sources) = enumerate_enriched_sources(
                                &mut backends,
                                &display_mode,
                                max_atlas_res,
                            ) {
                                (callbacks.send_control)(OverlayServerPacket::AvailableSources(
                                    sources,
                                ));
                            }
                        }
                        Err(e) => {
                            let msg = format!("Restoring window 0x{hwnd:X} failed: {e:#}");
                            error!("{msg}");
                            (callbacks.send_control)(OverlayServerPacket::Error(msg));
                        }
                    },
                },
            }
        }

        if pending_display_refresh {
            pending_display_refresh = false;
            refresh_after_display_change(
                max_atlas_res,
                max_fps,
                bitrate_bps,
                codec,
                &display_mode,
                &mut packer,
                &mut pacer,
                &mut backends,
                &mut active_layout,
                &mut streaming_active,
                &mut has_captured_frame,
                &mut last_csd,
                &callbacks,
            );
        }

        let now = Instant::now();

        // Periodically publish host status (clock, battery, volume) when changed, and notifications.
        if now.saturating_duration_since(last_status_sent) >= SYSTEM_STATUS_INTERVAL {
            let status = backends.system.query_status();
            if last_sent_status.as_ref() != Some(&status) {
                last_sent_status = Some(status.clone());
                (callbacks.send_control)(OverlayServerPacket::SystemStatus(status));
            }
            last_status_sent = now;
        }
        for notif in backends.notifications.drain_notifications() {
            (callbacks.send_control)(OverlayServerPacket::Notification(notif));
        }

        // Watch for ALVR Dashboard edits to overlay_host_config.json or completed model downloads.
        if now.saturating_duration_since(last_cfg_poll) >= HOST_CONFIG_POLL_INTERVAL {
            last_cfg_poll = now;
            let mtime = host_config_modified_time(&config_dir);
            if mtime != last_cfg_mtime {
                last_cfg_mtime = mtime;
                let updated = load_host_config(&config_dir);
                if updated != host_cfg {
                    let prev_bitrate = bitrate_bps;
                    let prev_res = max_atlas_res;
                    let prev_fps = max_fps;
                    let prev_sharp = host_cfg.pre_encode_sharpening;
                    let prev_auto = host_cfg.auto_apply_display_scale;
                    let prev_saved = host_cfg.saved_monitor_scales.clone();

                    host_cfg = updated;
                    voice_ctrl.on_config_updated(&host_cfg);
                    backends
                        .input
                        .set_elevated_relay(host_cfg.elevated_input_helper);

                    let mut display_changed = false;
                    if !host_cfg.auto_apply_display_scale && prev_auto {
                        match display_mode.restore_all() {
                            Ok(changed) => display_changed |= changed,
                            Err(e) => {
                                let msg = format!("Restoring display scales failed: {e:#}");
                                error!("{msg}");
                                (callbacks.send_control)(OverlayServerPacket::Error(msg));
                            }
                        }
                    } else if host_cfg.auto_apply_display_scale && !prev_auto {
                        for (device_name, &saved) in &host_cfg.saved_monitor_scales {
                            match display_mode.apply_saved_scale(device_name, saved) {
                                Ok(changed) => display_changed |= changed,
                                Err(e) => {
                                    let msg = format!(
                                        "Applying saved display scale for {device_name} failed: {e:#}"
                                    );
                                    error!("{msg}");
                                    (callbacks.send_control)(OverlayServerPacket::Error(msg));
                                }
                            }
                        }
                    } else {
                        for device_name in prev_saved.keys() {
                            if !host_cfg.saved_monitor_scales.contains_key(device_name) {
                                match display_mode.restore_monitor(device_name) {
                                    Ok(changed) => display_changed |= changed,
                                    Err(e) => {
                                        let msg = format!(
                                            "Restoring display scale for {device_name} failed: {e:#}"
                                        );
                                        error!("{msg}");
                                        (callbacks.send_control)(OverlayServerPacket::Error(msg));
                                    }
                                }
                            }
                        }
                    }

                    bitrate_bps = host_cfg
                        .bitrate_mbps
                        .clamp(MIN_OVERLAY_BITRATE_MBPS, MAX_OVERLAY_BITRATE_MBPS)
                        * 1_000_000;
                    if host_cfg.max_atlas_resolution.x >= 160
                        && host_cfg.max_atlas_resolution.y >= 160
                    {
                        max_atlas_res = host_cfg.max_atlas_resolution;
                    }
                    max_fps = host_cfg.max_fps.clamp(1, 120);

                    if (host_cfg.pre_encode_sharpening - prev_sharp).abs() > 1e-4 {
                        backends
                            .capture
                            .set_sharpening(host_cfg.pre_encode_sharpening);
                        pacer.mark_dirty();
                    }

                    (callbacks.send_control)(OverlayServerPacket::HostConfig(host_cfg.clone()));

                    if display_changed
                        && let Ok(sources) =
                            enumerate_enriched_sources(&mut backends, &display_mode, max_atlas_res)
                    {
                        (callbacks.send_control)(OverlayServerPacket::AvailableSources(sources));
                    }

                    // Live-reconfigure active pipeline if Dashboard changed encoding or display mode.
                    if (bitrate_bps != prev_bitrate
                        || max_atlas_res != prev_res
                        || max_fps != prev_fps
                        || display_changed)
                        && let Some(existing) = active_layout.as_ref()
                    {
                        let current_tiles: Vec<(OverlayId, CaptureSourceId)> = existing
                            .tiles
                            .iter()
                            .map(|t| (t.overlay_id, t.source_id.clone()))
                            .collect();
                        if !current_tiles.is_empty() {
                            if let Err(e) = reconfigure_pipeline(
                                &current_tiles,
                                max_atlas_res,
                                max_fps,
                                bitrate_bps,
                                codec,
                                &mut packer,
                                &mut pacer,
                                &mut backends,
                                &mut active_layout,
                                &mut last_csd,
                                &callbacks,
                            ) {
                                let msg = format!("Overlay live reconfigure failed: {e:#}");
                                error!("{msg}");
                                (callbacks.send_control)(OverlayServerPacket::Error(msg));
                                clear_pipeline(
                                    &mut backends,
                                    &mut active_layout,
                                    &mut streaming_active,
                                    &mut has_captured_frame,
                                    &mut last_csd,
                                );
                            } else {
                                has_captured_frame = false;
                            }
                        }
                    }
                }
            }
            if !voice_ctrl.is_busy() {
                let vs = voice_ctrl.current_status(&config_dir, &host_cfg);
                if vs != last_voice_status {
                    last_voice_status = vs.clone();
                    (callbacks.send_control)(OverlayServerPacket::VoiceStatus(vs));
                }
            }
        }

        if !streaming_active {
            continue;
        }

        let Some(layout) = &active_layout else {
            continue;
        };

        // Acquire & composite updated desktop frames (short timeout keeps control loop responsive).
        match backends.capture.acquire_and_composite(8) {
            Ok(true) => {
                has_captured_frame = true;
                pacer.mark_dirty();
            }
            Ok(false) => {}
            Err(e) => {
                let msg = format!("Overlay capture failed: {e:#}");
                error!("{msg}");
                (callbacks.send_control)(OverlayServerPacket::Error(msg));
                streaming_active = false;
                continue;
            }
        }

        if !has_captured_frame {
            continue;
        }

        if let Some(force_idr) = pacer.should_encode(Instant::now()) {
            let tex = backends.capture.atlas_native_texture();
            if tex.is_null() {
                continue;
            }
            match backends.encoder.encode(tex, force_idr) {
                Ok(Some(frame)) => {
                    if let Some(csd) = frame.csd_0
                        && last_csd.as_ref() != Some(&csd)
                    {
                        (callbacks.send_control)(OverlayServerPacket::DecoderConfig(
                            OverlayDecoderConfig {
                                codec: frame.codec,
                                atlas_resolution: layout.atlas_resolution,
                                config_buffer: csd.clone(),
                            },
                        ));
                        last_csd = Some(csd);
                    }

                    let header = OverlayVideoPacketHeader {
                        timestamp: Instant::now().saturating_duration_since(epoch),
                        layout_version: layout.layout_version,
                        is_idr: frame.is_idr,
                    };
                    (callbacks.send_video)(header, frame.payload);
                }
                Ok(None) => {}
                Err(e) => {
                    let msg = format!("Overlay encode failed: {e:#}");
                    error!("{msg}");
                    (callbacks.send_control)(OverlayServerPacket::Error(msg));
                    streaming_active = false;
                }
            }
        }
    }

    clear_pipeline(
        &mut backends,
        &mut active_layout,
        &mut streaming_active,
        &mut has_captured_frame,
        &mut last_csd,
    );
    voice_ctrl.stop_recording();
    if let Err(e) = display_mode.restore_all() {
        error!("Failed to restore primary display resolution on shutdown: {e:#}");
    }
    info!("Overlay server worker stopped");
}

fn enumerate_enriched_sources(
    backends: &mut PlatformBackends,
    display_mode: &DisplayModeController,
    max_atlas_res: UVec2,
) -> Result<Vec<CaptureSourceInfo>> {
    let mut sources = backends.capture.enumerate_sources()?;
    for src in &mut sources {
        src.scale_state = match &src.id {
            CaptureSourceId::Monitor { device_name, .. } => {
                display_mode.monitor_scale_state(device_name, max_atlas_res)
            }
            CaptureSourceId::Window { hwnd } => {
                display_mode.window_scale_state(*hwnd, max_atlas_res)
            }
        };
    }
    Ok(sources)
}

/// After a monitor or window scale changed: publish new sources and re-create the capture
/// pipeline for the active tiles at the new size.
#[allow(clippy::too_many_arguments)]
fn refresh_after_display_change(
    max_atlas_res: UVec2,
    max_fps: u32,
    bitrate_bps: u32,
    codec: CodecType,
    display_mode: &DisplayModeController,
    packer: &mut AtlasPacker,
    pacer: &mut FramePacer,
    backends: &mut PlatformBackends,
    active_layout: &mut Option<AtlasLayout>,
    streaming_active: &mut bool,
    has_captured_frame: &mut bool,
    last_csd: &mut Option<Vec<u8>>,
    callbacks: &OverlayServerCallbacks,
) {
    if let Ok(sources) = enumerate_enriched_sources(backends, display_mode, max_atlas_res) {
        (callbacks.send_control)(OverlayServerPacket::AvailableSources(sources));
    }
    let Some(existing) = active_layout.as_ref() else {
        return;
    };
    let tiles: Vec<(OverlayId, CaptureSourceId)> = existing
        .tiles
        .iter()
        .map(|t| (t.overlay_id, t.source_id.clone()))
        .collect();
    if tiles.is_empty() {
        return;
    }
    if let Err(e) = reconfigure_pipeline(
        &tiles,
        max_atlas_res,
        max_fps,
        bitrate_bps,
        codec,
        packer,
        pacer,
        backends,
        active_layout,
        last_csd,
        callbacks,
    ) {
        let msg = format!("Overlay reconfigure after resolution change failed: {e:#}");
        error!("{msg}");
        (callbacks.send_control)(OverlayServerPacket::Error(msg));
        clear_pipeline(
            backends,
            active_layout,
            streaming_active,
            has_captured_frame,
            last_csd,
        );
    } else {
        *has_captured_frame = false;
    }
}

fn clear_pipeline(
    backends: &mut PlatformBackends,
    active_layout: &mut Option<AtlasLayout>,
    streaming_active: &mut bool,
    has_captured_frame: &mut bool,
    last_csd: &mut Option<Vec<u8>>,
) {
    backends.capture.clear_atlas();
    *active_layout = None;
    *streaming_active = false;
    *has_captured_frame = false;
    *last_csd = None;
}

#[expect(clippy::too_many_arguments)]
fn reconfigure_pipeline(
    requested_tiles: &[(OverlayId, CaptureSourceId)],
    max_atlas_res: UVec2,
    max_fps: u32,
    bitrate_bps: u32,
    codec: CodecType,
    packer: &mut AtlasPacker,
    pacer: &mut FramePacer,
    backends: &mut PlatformBackends,
    active_layout: &mut Option<AtlasLayout>,
    last_csd: &mut Option<Vec<u8>>,
    callbacks: &OverlayServerCallbacks,
) -> Result<()> {
    let available = backends.capture.enumerate_sources()?;
    let mut tile_inputs = Vec::with_capacity(requested_tiles.len());
    for (overlay_id, src_id) in requested_tiles {
        let info = available
            .iter()
            .find(|s| &s.id == src_id)
            .ok_or_else(|| alvr_common::anyhow::anyhow!("Capture source {src_id:?} not found"))?;
        tile_inputs.push((*overlay_id, src_id.clone(), info.resolution));
    }

    let layout = packer.pack(&tile_inputs, max_atlas_res)?;
    backends.capture.configure_atlas(&layout)?;

    backends.encoder.reconfigure(
        backends.capture.native_device(),
        layout.atlas_resolution,
        codec,
        max_fps,
        bitrate_bps,
    )?;

    pacer.set_max_fps(max_fps);
    pacer.request_idr();
    *last_csd = None;

    info!(
        "Configured overlay atlas v{}: {}x{} ({} tiles, {} fps cap, {} Mbps)",
        layout.layout_version,
        layout.atlas_resolution.x,
        layout.atlas_resolution.y,
        layout.tiles.len(),
        max_fps,
        bitrate_bps / 1_000_000
    );

    (callbacks.send_control)(OverlayServerPacket::AtlasLayout(layout.clone()));
    *active_layout = Some(layout);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::{EncodedOverlayFrame, NotificationBackend, SystemStatusBackend};
    use alvr_common::anyhow::bail;
    use alvr_overlay_protocol::{
        AudioDeviceVolume, CaptureSourceInfo, HostNotification, HostSystemStatus,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct MockCapture {
        sources: Arc<Mutex<Vec<CaptureSourceInfo>>>,
        clear_count: Arc<AtomicUsize>,
        acquire_count: Arc<AtomicUsize>,
        active: Arc<AtomicBool>,
    }

    impl CaptureBackend for MockCapture {
        fn enumerate_sources(&mut self) -> Result<Vec<CaptureSourceInfo>> {
            Ok(self.sources.lock().clone())
        }

        fn configure_atlas(&mut self, _layout: &AtlasLayout) -> Result<()> {
            self.active.store(true, Ordering::SeqCst);
            Ok(())
        }

        fn clear_atlas(&mut self) {
            self.active.store(false, Ordering::SeqCst);
            self.clear_count.fetch_add(1, Ordering::SeqCst);
        }

        fn acquire_and_composite(&mut self, _timeout_ms: u32) -> Result<bool> {
            self.acquire_count.fetch_add(1, Ordering::SeqCst);
            thread::sleep(Duration::from_millis(5));
            Ok(true)
        }

        fn atlas_native_texture(&self) -> *mut std::ffi::c_void {
            1usize as *mut std::ffi::c_void
        }

        fn native_device(&self) -> *mut std::ffi::c_void {
            1usize as *mut std::ffi::c_void
        }

        fn source_desktop_rect(&self, _source: &CaptureSourceId) -> Option<(i32, i32, u32, u32)> {
            Some((0, 0, 1920, 1080))
        }
    }

    struct MockEncoder {
        fail_next_reconfigure: Arc<AtomicBool>,
        initialized: Arc<AtomicBool>,
        encode_while_uninit: Arc<AtomicUsize>,
    }

    impl EncoderBackend for MockEncoder {
        fn reconfigure(
            &mut self,
            _native_device: *mut std::ffi::c_void,
            _resolution: UVec2,
            _codec: CodecType,
            _max_fps: u32,
            _bitrate_bps: u32,
        ) -> Result<()> {
            self.initialized.store(false, Ordering::SeqCst);
            if self.fail_next_reconfigure.swap(false, Ordering::SeqCst) {
                bail!("injected encoder reconfigure failure");
            }
            self.initialized.store(true, Ordering::SeqCst);
            Ok(())
        }

        fn encode(
            &mut self,
            _native_texture: *mut std::ffi::c_void,
            force_idr: bool,
        ) -> Result<Option<EncodedOverlayFrame>> {
            if !self.initialized.load(Ordering::SeqCst) {
                self.encode_while_uninit.fetch_add(1, Ordering::SeqCst);
                bail!("encode called on uninitialized encoder");
            }
            Ok(Some(EncodedOverlayFrame {
                codec: CodecType::Hevc,
                csd_0: Some(vec![0, 0, 0, 1, 0x40]),
                payload: vec![0, 0, 0, 1, 0x26],
                is_idr: force_idr,
            }))
        }
    }

    struct DummyInput;
    impl InputInjector for DummyInput {
        fn inject_pointer(&mut self, _: OverlayPointerEvent, _: (i32, i32, u32, u32)) -> Result<()> {
            Ok(())
        }
        fn inject_key(&mut self, _: OverlayKeyEvent) -> Result<()> {
            Ok(())
        }
    }

    struct DummySystem;
    impl SystemStatusBackend for DummySystem {
        fn query_status(&mut self) -> HostSystemStatus {
            HostSystemStatus {
                pc_battery_percent: None,
                audio: AudioDeviceVolume {
                    master_volume: 1.0,
                    muted: false,
                },
                local_time_hhmm: "00:00".into(),
                local_time_hhmmss: "00:00:00".into(),
                local_date: "01/01 Thu".into(),
            }
        }
        fn set_master_volume(&mut self, _: AudioDeviceVolume) -> Result<()> {
            Ok(())
        }
    }

    struct DummyNotif;
    impl NotificationBackend for DummyNotif {
        fn drain_notifications(&mut self) -> Vec<HostNotification> {
            Vec::new()
        }
    }

    fn monitor_src(idx: u32) -> CaptureSourceInfo {
        CaptureSourceInfo {
            id: CaptureSourceId::Monitor {
                index: idx,
                device_name: format!(r"\\.\DISPLAY{}", idx + 1),
            },
            title: format!("Display {}", idx + 1),
            resolution: UVec2::new(1920, 1080),
            is_primary: idx == 0,
            scale_state: None,
        }
    }

    #[test]
    fn reconfigure_failure_rolls_back_pipeline_and_empty_tiles_clears_capture() {
        let sources = Arc::new(Mutex::new(vec![monitor_src(0)]));
        let clear_count = Arc::new(AtomicUsize::new(0));
        let acquire_count = Arc::new(AtomicUsize::new(0));
        let capture_active = Arc::new(AtomicBool::new(false));
        let fail_enc = Arc::new(AtomicBool::new(false));
        let enc_init = Arc::new(AtomicBool::new(false));
        let encode_while_uninit = Arc::new(AtomicUsize::new(0));

        let src_c = Arc::clone(&sources);
        let clr_c = Arc::clone(&clear_count);
        let acq_c = Arc::clone(&acquire_count);
        let act_c = Arc::clone(&capture_active);
        let fail_c = Arc::clone(&fail_enc);
        let init_c = Arc::clone(&enc_init);
        let uninit_c = Arc::clone(&encode_while_uninit);

        let dir = std::env::temp_dir().join(format!("alvr_rt_test1_{}", std::process::id()));
        let rt = OverlayServerRuntime::start(
            CodecType::Hevc,
            dir,
            OverlayServerCallbacks {
                send_control: Arc::new(|_| {}),
                send_video: Arc::new(|_, _| {}),
                on_hand_overlay_capture: Arc::new(|_, _| {}),
            },
            move || {
                Ok(PlatformBackends {
                    capture: Box::new(MockCapture {
                        sources: src_c,
                        clear_count: clr_c,
                        acquire_count: acq_c,
                        active: act_c,
                    }),
                    encoder: Box::new(MockEncoder {
                        fail_next_reconfigure: fail_c,
                        initialized: init_c,
                        encode_while_uninit: uninit_c,
                    }),
                    input: Box::new(DummyInput),
                    system: Box::new(DummySystem),
                    notifications: Box::new(DummyNotif),
                })
            },
        );

        let mon0 = monitor_src(0).id;
        rt.handle_client_packet(OverlayClientPacket::SetActiveTiles {
            tiles: vec![(OverlayId(1), mon0.clone())],
            max_atlas_resolution: UVec2::new(2560, 1440),
            max_fps: 60,
        });
        rt.handle_client_packet(OverlayClientPacket::SetStreamingActive(true));
        thread::sleep(Duration::from_millis(40));
        assert!(capture_active.load(Ordering::SeqCst));

        // Inject encoder failure on next reconfigure -> must clear capture and roll back layout
        fail_enc.store(true, Ordering::SeqCst);
        rt.handle_client_packet(OverlayClientPacket::SetActiveTiles {
            tiles: vec![(OverlayId(1), mon0.clone())],
            max_atlas_resolution: UVec2::new(2560, 1440),
            max_fps: 30,
        });
        thread::sleep(Duration::from_millis(40));
        assert!(
            !capture_active.load(Ordering::SeqCst),
            "capture must be cleared on reconfigure failure"
        );
        assert!(clear_count.load(Ordering::SeqCst) >= 1);

        // Sending empty tiles must also clear capture cleanly
        rt.handle_client_packet(OverlayClientPacket::SetActiveTiles {
            tiles: vec![(OverlayId(1), mon0)],
            max_atlas_resolution: UVec2::new(2560, 1440),
            max_fps: 60,
        });
        thread::sleep(Duration::from_millis(40));
        assert!(capture_active.load(Ordering::SeqCst));

        rt.handle_client_packet(OverlayClientPacket::SetActiveTiles {
            tiles: vec![],
            max_atlas_resolution: UVec2::new(2560, 1440),
            max_fps: 60,
        });
        thread::sleep(Duration::from_millis(40));
        assert!(
            !capture_active.load(Ordering::SeqCst),
            "empty tiles must release active capture sessions"
        );

        // Re-enabling streaming after failure must never encode against an uninitialized encoder
        assert_eq!(encode_while_uninit.load(Ordering::SeqCst), 0);
        drop(rt);
    }

    #[test]
    fn streaming_active_with_no_sources_does_not_spin_or_acquire() {
        let sources = Arc::new(Mutex::new(Vec::new()));
        let clear_count = Arc::new(AtomicUsize::new(0));
        let acquire_count = Arc::new(AtomicUsize::new(0));
        let capture_active = Arc::new(AtomicBool::new(false));

        let acq_c = Arc::clone(&acquire_count);
        let dir = std::env::temp_dir().join(format!("alvr_rt_test2_{}", std::process::id()));
        let rt = OverlayServerRuntime::start(
            CodecType::Hevc,
            dir,
            OverlayServerCallbacks {
                send_control: Arc::new(|_| {}),
                send_video: Arc::new(|_, _| {}),
                on_hand_overlay_capture: Arc::new(|_, _| {}),
            },
            move || {
                Ok(PlatformBackends {
                    capture: Box::new(MockCapture {
                        sources,
                        clear_count,
                        acquire_count: acq_c,
                        active: capture_active,
                    }),
                    encoder: Box::new(MockEncoder {
                        fail_next_reconfigure: Arc::new(AtomicBool::new(false)),
                        initialized: Arc::new(AtomicBool::new(false)),
                        encode_while_uninit: Arc::new(AtomicUsize::new(0)),
                    }),
                    input: Box::new(DummyInput),
                    system: Box::new(DummySystem),
                    notifications: Box::new(DummyNotif),
                })
            },
        );

        rt.handle_client_packet(OverlayClientPacket::SetStreamingActive(true));
        thread::sleep(Duration::from_millis(60));
        assert_eq!(
            acquire_count.load(Ordering::SeqCst),
            0,
            "must not enter capture loop when no layout is configured"
        );
        drop(rt);
    }
}
