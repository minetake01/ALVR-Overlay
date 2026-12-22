use crate::{
    atlas::{AtlasPacker, FramePacer},
    display_mode::DisplayModeController,
    host_config::{host_config_modified_time, load_host_config, update_host_config},
    traits::{
        CaptureBackend, CaptureSourceKey, DesktopTouchEvent, EncoderBackend, InputInjector,
        InputRelayControl, NotificationBackend, PlatformCaptureSource, SystemStatusBackend,
    },
    voice::VoiceSessionController,
};
use alvr_common::{
    anyhow::Result,
    error,
    glam::{UVec2, Vec2},
    info,
    warn,
    parking_lot::{Condvar, Mutex},
};
use alvr_overlay_protocol::{
    AtlasLayout, AudioDeviceVolume, CaptureSourceId, CaptureSourceInfo, CaptureSourceKind,
    OverlayClientPacket, OverlayDecoderConfig, OverlayId, OverlayKeyEvent, OverlayPointerEvent,
    OverlayServerPacket, OverlayTouchEvent, OverlayVideoPacketHeader, VoiceStatus,
};
use alvr_session::CodecType;
use std::{
    collections::{HashMap, VecDeque},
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
const MAX_RUNTIME_RETRIES: u32 = 3;
const SOURCE_POLL_INTERVAL: Duration = Duration::from_secs(2);
const PLACEHOLDER_TILE_RESOLUTION: UVec2 = UVec2::new(512, 256);

fn runtime_retry_backoff(attempt: u32) -> Duration {
    Duration::from_millis(500u64 << attempt.saturating_sub(1).min(3))
}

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
    pub input_relay: Option<Box<dyn InputRelayControl>>,
    pub system: Box<dyn SystemStatusBackend>,
    pub notifications: Box<dyn NotificationBackend>,
}

impl PlatformBackends {
    fn set_elevated_relay(&mut self, enabled: bool) {
        if let Some(relay) = &mut self.input_relay {
            relay.set_elevated_relay(enabled);
        }
    }
}

#[derive(Default)]
struct SourceIdRegistry {
    stable_ids: HashMap<String, CaptureSourceId>,
    next_window_id: u64,
    by_id: HashMap<CaptureSourceId, CaptureSourceKey>,
}

impl SourceIdRegistry {
    fn assign(
        &mut self,
        sources: &[PlatformCaptureSource],
    ) -> HashMap<CaptureSourceKey, CaptureSourceId> {
        let mut assigned = HashMap::new();
        for source in sources {
            let id = if let Some(id) = self.stable_ids.get(&source.stable_key) {
                *id
            } else {
                let id = match &source.key {
                    CaptureSourceKey::Monitor { .. } => {
                        CaptureSourceId(stable_hash_id(&source.stable_key))
                    }
                    CaptureSourceKey::Window { .. } => {
                        self.next_window_id = self.next_window_id.wrapping_add(1).max(1);
                        CaptureSourceId(0x8000_0000_0000_0000 | self.next_window_id)
                    }
                };
                self.stable_ids.insert(source.stable_key.clone(), id);
                id
            };
            assigned.insert(source.key.clone(), id);
        }
        self.by_id.clear();
        for (key, id) in &assigned {
            self.by_id.insert(*id, key.clone());
        }
        assigned
    }

    fn key_for(&self, id: &CaptureSourceId) -> Option<&CaptureSourceKey> {
        self.by_id.get(id)
    }
}

fn stable_hash_id(stable_key: &str) -> u64 {
    // FNV-1a gives a deterministic identity for monitors that survives host restarts. The high
    // bit is reserved for ephemeral per-session window identities.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in stable_key.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash & 0x7fff_ffff_ffff_ffff
}

type DesktopRect = (i32, i32, u32, u32);

/// Desktop area currently shown on an overlay panel.
fn panel_desktop_rect(
    overlay_id: OverlayId,
    active_layout: Option<&AtlasLayout>,
    source_ids: &SourceIdRegistry,
    capture: &dyn CaptureBackend,
) -> Option<DesktopRect> {
    let tile = active_layout?
        .tiles
        .iter()
        .find(|t| t.overlay_id == overlay_id)?;
    capture.source_desktop_rect(source_ids.key_for(&tile.source_id)?)
}

/// A finger whose panel no longer shows a source is lifted instead of being left on the desktop.
fn resolve_touch(
    event: OverlayTouchEvent,
    panel_rect: impl Fn(OverlayId) -> Option<DesktopRect>,
) -> DesktopTouchEvent {
    let pixel = |overlay_id, uv: Vec2| {
        let (x, y, w, h) = panel_rect(overlay_id)?;
        let offset = uv.clamp(Vec2::ZERO, Vec2::ONE)
            * UVec2::new(w.saturating_sub(1), h.saturating_sub(1)).as_vec2();
        Some((x + offset.x.round() as i32, y + offset.y.round() as i32))
    };
    match event {
        OverlayTouchEvent::Down { overlay_id, contact, uv } => match pixel(overlay_id, uv) {
            Some(position) => DesktopTouchEvent::Down { contact, position },
            None => DesktopTouchEvent::Up { contact },
        },
        OverlayTouchEvent::Move { overlay_id, contact, uv } => match pixel(overlay_id, uv) {
            Some(position) => DesktopTouchEvent::Move { contact, position },
            None => DesktopTouchEvent::Up { contact },
        },
        OverlayTouchEvent::Up { contact } => DesktopTouchEvent::Up { contact },
    }
}

struct EnumeratedSources {
    infos: Vec<CaptureSourceInfo>,
    keys: HashMap<CaptureSourceId, CaptureSourceKey>,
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
    let mut retry_tiles: Option<Vec<(OverlayId, CaptureSourceId)>> = None;
    let mut retry_at: Option<Instant> = None;
    let mut retry_attempts = 0u32;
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
    backends.set_elevated_relay(host_cfg.elevated_input_helper);
    let mut last_status_sent = Instant::now() - SYSTEM_STATUS_INTERVAL;
    let mut last_sent_status: Option<alvr_overlay_protocol::HostSystemStatus> = None;
    let mut last_cfg_poll = Instant::now();
    let mut last_source_poll = Instant::now();
    let mut last_source_ids: Vec<CaptureSourceId> = Vec::new();
    let mut voice_ctrl = VoiceSessionController::new();
    let last_voice_status = Arc::new(Mutex::new(
        voice_ctrl.current_status(&config_dir, &host_cfg),
    ));
    let mut display_mode = DisplayModeController::new(config_dir.clone());
    let mut source_ids = SourceIdRegistry::default();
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
    (callbacks.send_control)(OverlayServerPacket::HostConfig(host_cfg.shared()));
    (callbacks.send_control)(OverlayServerPacket::VoiceStatus(
        last_voice_status.lock().clone(),
    ));

    // Proactively send initial available monitors so client can open immediately.
    match enumerate_enriched_sources(&mut backends, &display_mode, max_atlas_res, &mut source_ids) {
        Ok(sources) => {
            last_source_ids = sources.infos.iter().map(|source| source.id).collect();
            (callbacks.send_control)(OverlayServerPacket::AvailableSources(sources.infos));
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
                    match enumerate_enriched_sources(&mut backends, &display_mode, max_atlas_res, &mut source_ids) {
                        Ok(sources) => {
                            (callbacks.send_control)(OverlayServerPacket::AvailableSources(
                                sources.infos,
                            ));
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
                    retry_tiles = None;
                    retry_at = None;
                    retry_attempts = 0;
                    if !active {
                        streaming_active = false;
                    } else if active_layout.is_some() {
                        streaming_active = true;
                        pacer.request_idr();
                    } else {
                        // Client turned overlay on without explicitly picking tiles yet:
                        // default to the primary monitor so single-click toggle works immediately.
                        match enumerate_enriched_sources(
                            &mut backends,
                            &display_mode,
                            max_atlas_res,
                            &mut source_ids,
                        ) {
                            Ok(sources) => {
                                if let Some(primary) = sources
                                    .infos
                                    .iter()
                                    .find(|s| s.is_primary)
                                    .or_else(|| sources.infos.first())
                                {
                                    let requested = vec![(OverlayId(1), primary.id)];
                                    if let Err(e) = reconfigure_pipeline(
                                        &requested,
                                        max_atlas_res,
                                        max_fps,
                                        bitrate_bps,
                                        codec,
                                        &display_mode,
                                        &mut source_ids,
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
                    retry_tiles = None;
                    retry_at = None;
                    retry_attempts = 0;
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
                        &display_mode,
                        &mut source_ids,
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
                    if let Some(rect) = panel_desktop_rect(
                        overlay_id,
                        active_layout.as_ref(),
                        &source_ids,
                        &*backends.capture,
                    ) && let Err(e) = backends.input.inject_pointer(event, rect)
                    {
                        error!("Overlay pointer injection failed: {e:#}");
                    }
                }
                OverlayClientPacket::Touch(event) => {
                    let event = resolve_touch(event, |overlay_id| {
                        panel_desktop_rect(
                            overlay_id,
                            active_layout.as_ref(),
                            &source_ids,
                            &*backends.capture,
                        )
                    });
                    if let Err(e) = backends.input.inject_touch(event) {
                        error!("Overlay touch injection failed: {e:#}");
                    }
                }
                OverlayClientPacket::Key(event) => {
                    if let Err(e) = backends.input.inject_key(event) {
                        error!("Overlay key injection failed: {e:#}");
                    }
                }
                OverlayClientPacket::UpdateSharedHostConfig {
                    max_fps: requested_fps,
                    notifications_enabled,
                } => {
                    // The file is the single source of truth. Let the normal poll below apply the
                    // change so the headset and Dashboard take exactly the same code path.
                    match update_host_config(&config_dir, |cfg| {
                        cfg.max_fps = requested_fps;
                        cfg.notifications_enabled = notifications_enabled;
                    }) {
                        Ok(_) => {
                            last_cfg_mtime = None;
                            last_cfg_poll = Instant::now() - HOST_CONFIG_POLL_INTERVAL;
                        }
                        Err(e) => {
                            let msg =
                                format!("Failed to save shared overlay settings: {e:#}");
                            error!("{msg}");
                            (callbacks.send_control)(OverlayServerPacket::Error(msg));
                        }
                    }
                }
                OverlayClientPacket::VoiceToggle => {
                    let send_control = Arc::clone(&callbacks.send_control);
                    let last_status = Arc::clone(&last_voice_status);
                    let q_text = Arc::clone(&queue);
                    voice_ctrl.toggle(
                        config_dir.clone(),
                        &host_cfg,
                        Arc::new(move |status| {
                            *last_status.lock() = status.clone();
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
                OverlayClientPacket::AdjustSourceScale {
                    source_id,
                    direction,
                    max_resolution,
                } => match source_ids.key_for(&source_id).cloned() {
                    Some(CaptureSourceKey::Monitor { device_name }) => {
                        match display_mode.step_monitor(&device_name, direction, max_resolution) {
                            Ok(Some((applied, is_original))) => {
                                pending_display_refresh = true;
                                match update_host_config(&config_dir, |cfg| {
                                    if is_original {
                                        cfg.saved_monitor_scales.remove(&device_name);
                                    } else {
                                        cfg.saved_monitor_scales
                                            .insert(device_name.clone(), applied);
                                    }
                                }) {
                                    Ok(_) => {
                                        last_cfg_mtime = None;
                                        last_cfg_poll =
                                            Instant::now() - HOST_CONFIG_POLL_INTERVAL;
                                    }
                                    Err(e) => {
                                        let msg = format!(
                                            "Failed to save display scale for {device_name}: {e:#}"
                                        );
                                        error!("{msg}");
                                        (callbacks.send_control)(OverlayServerPacket::Error(msg));
                                    }
                                }
                            }
                            Ok(None) => {
                                if let Ok(sources) = enumerate_enriched_sources(
                                    &mut backends,
                                    &display_mode,
                                    max_atlas_res,
                                    &mut source_ids,
                                ) {
                                    (callbacks.send_control)(
                                        OverlayServerPacket::AvailableSources(sources.infos),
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
                    Some(CaptureSourceKey::Window { hwnd }) => {
                        match display_mode.step_window(hwnd, direction, max_resolution) {
                            Ok(true) => {
                                pending_display_refresh = true;
                            }
                            Ok(false) => {
                                if let Ok(sources) = enumerate_enriched_sources(
                                    &mut backends,
                                    &display_mode,
                                    max_atlas_res,
                                    &mut source_ids,
                                ) {
                                    (callbacks.send_control)(
                                        OverlayServerPacket::AvailableSources(sources.infos),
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
                    None => {
                        let msg = format!("Unknown overlay capture source {source_id:?}");
                        error!("{msg}");
                        (callbacks.send_control)(OverlayServerPacket::Error(msg));
                    }
                },
                OverlayClientPacket::RestoreSourceScale { source_id } => match source_ids
                    .key_for(&source_id)
                    .cloned()
                {
                    Some(CaptureSourceKey::Monitor { device_name }) => {
                        match display_mode.restore_monitor(&device_name) {
                            Ok(changed) => {
                                match update_host_config(&config_dir, |cfg| {
                                    cfg.saved_monitor_scales.remove(&device_name);
                                }) {
                                    Ok(_) => {
                                        last_cfg_mtime = None;
                                        last_cfg_poll =
                                            Instant::now() - HOST_CONFIG_POLL_INTERVAL;
                                    }
                                    Err(e) => {
                                        let msg = format!(
                                            "Failed to save host config after restore: {e:#}"
                                        );
                                        error!("{msg}");
                                        (callbacks.send_control)(OverlayServerPacket::Error(msg));
                                    }
                                }
                                if changed {
                                    pending_display_refresh = true;
                                } else if let Ok(sources) = enumerate_enriched_sources(
                                    &mut backends,
                                    &display_mode,
                                    max_atlas_res,
                                    &mut source_ids,
                                ) {
                                    (callbacks.send_control)(
                                        OverlayServerPacket::AvailableSources(sources.infos),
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
                    Some(CaptureSourceKey::Window { hwnd }) => match display_mode.restore_window(hwnd) {
                        Ok(true) => {
                            pending_display_refresh = true;
                        }
                        Ok(false) => {
                            if let Ok(sources) = enumerate_enriched_sources(
                                &mut backends,
                                &display_mode,
                                max_atlas_res,
                                &mut source_ids,
                            ) {
                                (callbacks.send_control)(OverlayServerPacket::AvailableSources(
                                    sources.infos,
                                ));
                            }
                        }
                        Err(e) => {
                            let msg = format!("Restoring window 0x{hwnd:X} failed: {e:#}");
                            error!("{msg}");
                            (callbacks.send_control)(OverlayServerPacket::Error(msg));
                        }
                    },
                    None => {
                        let msg = format!("Unknown overlay capture source {source_id:?}");
                        error!("{msg}");
                        (callbacks.send_control)(OverlayServerPacket::Error(msg));
                    }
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
                &mut source_ids,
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
            if host_cfg.notifications_enabled {
                (callbacks.send_control)(OverlayServerPacket::Notification(notif));
            }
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
                    {
                        let current = voice_ctrl.current_status(&config_dir, &host_cfg);
                        let mut last = last_voice_status.lock();
                        if *last != current {
                            *last = current.clone();
                            (callbacks.send_control)(OverlayServerPacket::VoiceStatus(current));
                        }
                    }
                    backends.set_elevated_relay(host_cfg.elevated_input_helper);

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

                    (callbacks.send_control)(OverlayServerPacket::HostConfig(host_cfg.shared()));

                    if display_changed
                        && let Ok(sources) =
                            enumerate_enriched_sources(&mut backends, &display_mode, max_atlas_res, &mut source_ids)
                    {
                        (callbacks.send_control)(OverlayServerPacket::AvailableSources(
                            sources.infos,
                        ));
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
                                &display_mode,
                                &mut source_ids,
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
                let changed = {
                    let mut last = last_voice_status.lock();
                    if vs != *last && !matches!(*last, VoiceStatus::Error(_)) {
                        *last = vs.clone();
                        true
                    } else {
                        false
                    }
                };
                if changed {
                    (callbacks.send_control)(OverlayServerPacket::VoiceStatus(vs));
                }
            }
        }

        if now.saturating_duration_since(last_source_poll) >= SOURCE_POLL_INTERVAL {
            last_source_poll = now;
            if let Ok(sources) =
                enumerate_enriched_sources(&mut backends, &display_mode, max_atlas_res, &mut source_ids)
            {
                let ids: Vec<CaptureSourceId> =
                    sources.infos.iter().map(|source| source.id).collect();
                if ids != last_source_ids {
                    let relevant_change = active_layout.as_ref().is_some_and(|layout| {
                        layout.tiles.iter().any(|tile| {
                            last_source_ids.contains(&tile.source_id)
                                != ids.contains(&tile.source_id)
                        })
                    });
                    last_source_ids = ids;
                    (callbacks.send_control)(OverlayServerPacket::AvailableSources(
                        sources.infos,
                    ));
                    if relevant_change
                        && streaming_active
                        && let Some(layout) = active_layout.as_ref()
                    {
                        let tiles: Vec<(OverlayId, CaptureSourceId)> = layout
                            .tiles
                            .iter()
                            .map(|tile| (tile.overlay_id, tile.source_id))
                            .collect();
                        if !tiles.is_empty()
                            && let Err(e) = reconfigure_pipeline(
                                &tiles,
                                max_atlas_res,
                                max_fps,
                                bitrate_bps,
                                codec,
                                &display_mode,
                                &mut source_ids,
                                &mut packer,
                                &mut pacer,
                                &mut backends,
                                &mut active_layout,
                                &mut last_csd,
                                &callbacks,
                            )
                        {
                            let msg =
                                format!("Overlay source-change reconfigure failed: {e:#}");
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

        if !streaming_active {
            if let (Some(tiles), Some(retry_deadline)) = (retry_tiles.clone(), retry_at)
                && Instant::now() >= retry_deadline
            {
                retry_at = None;
                match reconfigure_pipeline(
                    &tiles,
                    max_atlas_res,
                    max_fps,
                    bitrate_bps,
                    codec,
                    &display_mode,
                    &mut source_ids,
                    &mut packer,
                    &mut pacer,
                    &mut backends,
                    &mut active_layout,
                    &mut last_csd,
                    &callbacks,
                ) {
                    Ok(()) => {
                        streaming_active = true;
                        has_captured_frame = false;
                        retry_tiles = None;
                        retry_attempts = 0;
                        pacer.request_idr();
                        info!("Overlay pipeline recovered after runtime failure");
                    }
                    Err(e) => {
                        let msg = format!("Overlay pipeline recovery failed: {e:#}");
                        error!("{msg}");
                        retry_attempts = retry_attempts.saturating_add(1);
                        if retry_attempts >= MAX_RUNTIME_RETRIES {
                            (callbacks.send_control)(OverlayServerPacket::Error(msg));
                            retry_tiles = None;
                        } else {
                            retry_at =
                                Some(Instant::now() + runtime_retry_backoff(retry_attempts));
                        }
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
            if !streaming_active {
                continue;
            }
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
                retry_tiles = Some(
                    layout
                        .tiles
                        .iter()
                        .map(|tile| (tile.overlay_id, tile.source_id))
                        .collect(),
                );
                retry_attempts = retry_attempts.saturating_add(1);
                if retry_attempts >= MAX_RUNTIME_RETRIES {
                    (callbacks.send_control)(OverlayServerPacket::Error(msg));
                    retry_tiles = None;
                    retry_at = None;
                } else {
                    retry_at = Some(Instant::now() + runtime_retry_backoff(retry_attempts));
                    warn!("Overlay capture failed; retry {retry_attempts}/{MAX_RUNTIME_RETRIES} scheduled");
                }
                clear_pipeline(
                    &mut backends,
                    &mut active_layout,
                    &mut streaming_active,
                    &mut has_captured_frame,
                    &mut last_csd,
                );
                streaming_active = false;
                continue;
            }
        }

        if !has_captured_frame {
            continue;
        }

        if let Some(force_idr) = pacer.should_encode(Instant::now()) {
            let frame = backends.capture.atlas_native_frame();
            if frame.texture.is_null() {
                continue;
            }
            match backends.encoder.encode(frame, force_idr) {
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
                    retry_tiles = Some(
                        layout
                            .tiles
                            .iter()
                            .map(|tile| (tile.overlay_id, tile.source_id))
                            .collect(),
                    );
                    retry_attempts = retry_attempts.saturating_add(1);
                    if retry_attempts >= MAX_RUNTIME_RETRIES {
                        (callbacks.send_control)(OverlayServerPacket::Error(msg));
                        retry_tiles = None;
                        retry_at = None;
                    } else {
                        retry_at = Some(Instant::now() + runtime_retry_backoff(retry_attempts));
                        warn!("Overlay encode failed; retry {retry_attempts}/{MAX_RUNTIME_RETRIES} scheduled");
                    }
                    clear_pipeline(
                        &mut backends,
                        &mut active_layout,
                        &mut streaming_active,
                        &mut has_captured_frame,
                        &mut last_csd,
                    );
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
    ids: &mut SourceIdRegistry,
) -> Result<EnumeratedSources> {
    let sources = backends.capture.enumerate_sources()?;
    let assigned = ids.assign(&sources);
    let mut infos = Vec::with_capacity(sources.len());
    let mut keys = HashMap::with_capacity(sources.len());
    for src in sources {
        let id = assigned[&src.key];
        let kind = match &src.key {
            CaptureSourceKey::Monitor { .. } => CaptureSourceKind::Monitor,
            CaptureSourceKey::Window { .. } => CaptureSourceKind::Window,
        };
        let scale_state = match &src.key {
            CaptureSourceKey::Monitor { device_name } => {
                display_mode.monitor_scale_state(device_name, max_atlas_res)
            }
            CaptureSourceKey::Window { hwnd } => {
                display_mode.window_scale_state(*hwnd, max_atlas_res)
            }
        };
        keys.insert(id, src.key);
        infos.push(CaptureSourceInfo {
            id,
            kind,
            title: src.title,
            resolution: src.resolution,
            is_primary: src.is_primary,
            scale_state,
        });
    }
    Ok(EnumeratedSources { infos, keys })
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
    ids: &mut SourceIdRegistry,
    packer: &mut AtlasPacker,
    pacer: &mut FramePacer,
    backends: &mut PlatformBackends,
    active_layout: &mut Option<AtlasLayout>,
    streaming_active: &mut bool,
    has_captured_frame: &mut bool,
    last_csd: &mut Option<Vec<u8>>,
    callbacks: &OverlayServerCallbacks,
) {
    if let Ok(sources) =
        enumerate_enriched_sources(backends, display_mode, max_atlas_res, ids)
    {
        (callbacks.send_control)(OverlayServerPacket::AvailableSources(sources.infos));
    }
    let Some(existing) = active_layout.as_ref() else {
        return;
    };
    let tiles: Vec<(OverlayId, CaptureSourceId)> = existing
        .tiles
        .iter()
        .map(|t| (t.overlay_id, t.source_id))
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
        display_mode,
        ids,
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
    display_mode: &DisplayModeController,
    ids: &mut SourceIdRegistry,
    packer: &mut AtlasPacker,
    pacer: &mut FramePacer,
    backends: &mut PlatformBackends,
    active_layout: &mut Option<AtlasLayout>,
    last_csd: &mut Option<Vec<u8>>,
    callbacks: &OverlayServerCallbacks,
) -> Result<()> {
    let available =
        enumerate_enriched_sources(backends, display_mode, max_atlas_res, ids)?;
    let mut tile_inputs = Vec::with_capacity(requested_tiles.len());
    for (overlay_id, src_id) in requested_tiles {
        let resolution = available
            .infos
            .iter()
            .find(|source| &source.id == src_id)
            .map_or(PLACEHOLDER_TILE_RESOLUTION, |source| source.resolution);
        tile_inputs.push((*overlay_id, *src_id, resolution));
    }

    let layout = packer.pack(&tile_inputs, max_atlas_res)?;
    backends
        .capture
        .configure_atlas(&layout, &available.keys)?;

    backends.encoder.reconfigure(
        backends.capture.atlas_native_frame(),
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
    use crate::traits::{
        EncodedOverlayFrame, NativeFrame, NotificationBackend, SystemStatusBackend,
    };
    use alvr_common::anyhow::bail;
    use alvr_overlay_protocol::{
        AudioDeviceVolume, HostNotification, HostSystemStatus,
    };
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn touch_maps_to_the_panel_area_and_lifts_when_the_panel_is_gone() {
        let down = |x, y| OverlayTouchEvent::Down {
            overlay_id: OverlayId(1),
            contact: 1,
            uv: Vec2::new(x, y),
        };
        // Monitor left of the primary one: virtual-desktop coordinates are negative.
        let rect = |_| Some((-1920, 0, 1920, 1080));
        assert_eq!(
            resolve_touch(down(0.0, 0.0), rect),
            DesktopTouchEvent::Down { contact: 1, position: (-1920, 0) }
        );
        assert_eq!(
            resolve_touch(down(1.2, 1.0), rect),
            DesktopTouchEvent::Down { contact: 1, position: (-1, 1079) }
        );
        let moved = OverlayTouchEvent::Move {
            overlay_id: OverlayId(1),
            contact: 1,
            uv: Vec2::ZERO,
        };
        assert_eq!(resolve_touch(moved, |_| None), DesktopTouchEvent::Up { contact: 1 });
    }

    struct MockCapture {
        sources: Arc<Mutex<Vec<PlatformCaptureSource>>>,
        clear_count: Arc<AtomicUsize>,
        acquire_count: Arc<AtomicUsize>,
        active: Arc<AtomicBool>,
    }

    impl CaptureBackend for MockCapture {
        fn enumerate_sources(&mut self) -> Result<Vec<PlatformCaptureSource>> {
            Ok(self.sources.lock().clone())
        }

        fn configure_atlas(
            &mut self,
            _layout: &AtlasLayout,
            _source_keys: &HashMap<CaptureSourceId, CaptureSourceKey>,
        ) -> Result<()> {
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

        fn atlas_native_frame(&self) -> NativeFrame {
            NativeFrame {
                texture: 1usize as *mut std::ffi::c_void,
                device: 1usize as *mut std::ffi::c_void,
            }
        }

        fn source_desktop_rect(&self, _source: &CaptureSourceKey) -> Option<(i32, i32, u32, u32)> {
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
            _frame: NativeFrame,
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
            _frame: NativeFrame,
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
        fn inject_touch(&mut self, _: DesktopTouchEvent) -> Result<()> {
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

    fn monitor_src(idx: u32) -> PlatformCaptureSource {
        PlatformCaptureSource {
            key: CaptureSourceKey::Monitor {
                device_name: format!(r"\\.\DISPLAY{}", idx + 1),
            },
            stable_key: format!("monitor\0{}", format!(r"\\.\DISPLAY{}", idx + 1)),
            title: format!("Display {}", idx + 1),
            resolution: UVec2::new(1920, 1080),
            is_primary: idx == 0,
        }
    }

    fn monitor_id(idx: u32) -> CaptureSourceId {
        CaptureSourceId(stable_hash_id(&format!(
            "monitor\0{}",
            format!(r"\\.\DISPLAY{}", idx + 1)
        )))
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
                    input_relay: None,
                    system: Box::new(DummySystem),
                    notifications: Box::new(DummyNotif),
                })
            },
        );

        let mon0 = monitor_id(0);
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
                    input_relay: None,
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

    #[test]
    fn source_ids_are_stable_for_monitors_and_fresh_after_window_disappears() {
        let monitor = monitor_src(0);
        let mut window = monitor_src(1);
        window.key = CaptureSourceKey::Window { hwnd: 0x1234 };
        window.stable_key = "window\0app\0Editor\00x1234".into();
        window.is_primary = false;

        let mut registry = SourceIdRegistry::default();
        let first = registry.assign(&[monitor.clone(), window.clone()]);
        let monitor_id = first[&monitor.key];
        let first_window_id = first[&window.key];

        let second = registry.assign(std::slice::from_ref(&monitor));
        assert_eq!(second[&monitor.key], monitor_id);

        let third = registry.assign(&[monitor, window.clone()]);
        assert_eq!(third[&window.key], first_window_id);

        let mut reused_window = window.clone();
        reused_window.stable_key = "window\0other\0Editor\00x1234".into();
        let fourth = registry.assign(std::slice::from_ref(&reused_window));
        assert_ne!(
            fourth[&window.key], first_window_id,
            "a window handle reused by a different window must get a fresh id"
        );
    }
}
