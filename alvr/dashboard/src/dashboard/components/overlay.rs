use alvr_common::{glam::UVec2, parking_lot::Mutex};
use alvr_gui_common::theme;
use alvr_overlay_protocol::{VoiceLanguage, VoiceModelId};
use alvr_overlay_server::{
    display_mode::{
        HigherResolutionAvailability, MonitorDisplayStatus, enumerate_monitor_display_statuses,
        open_nvidia_control_panel,
    },
    host_config::{
        OverlayHostConfig, host_config_modified_time, save_host_config_changes,
        try_load_host_config,
    },
    voice::{
        MicRecorder, delete_model, download_model, is_model_installed, list_input_devices,
        models_root, runtime_label, transcribe_samples,
    },
};
use eframe::egui::{self, Color32, ComboBox, Frame, Grid, Margin, ProgressBar, RichText, ScrollArea, Slider, Ui};
use std::{
    path::PathBuf,
    sync::Arc,
    thread,
    time::{Instant, SystemTime},
};

struct DownloadJobState {
    model: VoiceModelId,
    progress: f32,
    stage: String,
    finished: bool,
    error: Option<String>,
}

struct TestVoiceState {
    busy: bool,
    status: String,
    transcript: Option<String>,
    error: Option<String>,
}

const ATLAS_RESOLUTION_PRESETS: [(UVec2, &str); 3] = [
    (UVec2::new(1920, 1080), "1080p (1920x1080)"),
    (UVec2::new(2560, 1440), "1440p (2560x1440)"),
    (UVec2::new(3840, 2160), "4K (3840x2160)"),
];

pub struct OverlayTab {
    config_dir: PathBuf,
    config: OverlayHostConfig,
    /// Copy last loaded from / written to disk; edits are merged into the latest file so
    /// server-side changes (for example display-scale state) are never overwritten.
    base_config: OverlayHostConfig,
    last_mtime: Option<SystemTime>,
    last_reload_check: Instant,
    /// Live per-monitor resolution, scale factor, DPI, and upgrade availability.
    monitor_statuses: Vec<MonitorDisplayStatus>,
    mic_devices: Vec<String>,
    download_job: Option<Arc<Mutex<DownloadJobState>>>,
    test_recorder: Option<MicRecorder>,
    test_voice: Arc<Mutex<TestVoiceState>>,
    last_error: Option<String>,
    /// `Some(..)` while the UAC launch of the elevated input helper is pending or failed.
    elevated_helper_launch: Arc<Mutex<Option<Result<(), String>>>>,
    elevated_helper_launching: Arc<std::sync::atomic::AtomicBool>,
    elevated_helper_running: bool,
    last_elevated_helper_check: Option<Instant>,
    elevated_job_kind: Arc<Mutex<ElevatedJobKind>>,
    elevated_job_finished: Arc<Mutex<Option<(ElevatedJobKind, Result<(), String>)>>>,
    /// Cached "no-UAC scheduled task is registered" state (`None` = re-check).
    no_uac_task_installed: Option<bool>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(windows), allow(dead_code))]
enum ElevatedJobKind {
    StartHelper,
    InstallTask,
    UninstallTask,
}

impl OverlayTab {
    pub fn new() -> Self {
        let config_dir = crate::get_filesystem_layout().config_dir;
        let (config, load_error) = match try_load_host_config(&config_dir) {
            Ok(Some(config)) => (config, None),
            Ok(None) => (OverlayHostConfig::default(), None),
            Err(e) => (
                OverlayHostConfig::default(),
                Some(format!("Failed to load overlay config: {e:#}")),
            ),
        };
        let last_mtime = host_config_modified_time(&config_dir);
        let monitor_statuses =
            enumerate_monitor_display_statuses(&config_dir, config.max_atlas_resolution);
        let mic_devices = list_input_devices();
        Self {
            config_dir,
            base_config: config.clone(),
            config,
            last_mtime,
            last_reload_check: Instant::now(),
            monitor_statuses,
            mic_devices,
            download_job: None,
            test_recorder: None,
            test_voice: Arc::new(Mutex::new(TestVoiceState {
                busy: false,
                status: String::new(),
                transcript: None,
                error: None,
            })),
            last_error: load_error,
            elevated_helper_launch: Arc::new(Mutex::new(None)),
            elevated_helper_launching: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            elevated_helper_running: false,
            last_elevated_helper_check: None,
            elevated_job_kind: Arc::new(Mutex::new(ElevatedJobKind::StartHelper)),
            elevated_job_finished: Arc::new(Mutex::new(None)),
            no_uac_task_installed: None,
        }
    }

    /// Starts the elevated helper at Dashboard launch when the user has opted in.
    pub fn start_elevated_helper_if_enabled(&mut self, ctx: egui::Context) {
        #[cfg(windows)]
        if self.config.elevated_input_helper
            && !alvr_overlay_server::win32::elevated_input::is_helper_running()
        {
            self.start_elevated_helper(ctx);
        }
        #[cfg(not(windows))]
        let _ = ctx;
    }

    /// Runs a blocking elevated operation (UAC prompt, scheduled task) off the UI thread.
    /// Returns `false` if another elevated operation is still in progress.
    #[cfg(windows)]
    fn spawn_elevated_job(
        &mut self,
        kind: ElevatedJobKind,
        ctx: egui::Context,
        job: impl FnOnce() -> alvr_common::anyhow::Result<()> + Send + 'static,
    ) -> bool {
        use std::sync::atomic::Ordering;

        if self.elevated_helper_launching.swap(true, Ordering::SeqCst) {
            return false;
        }
        *self.elevated_job_kind.lock() = kind;
        let result = Arc::clone(&self.elevated_helper_launch);
        let launching = Arc::clone(&self.elevated_helper_launching);
        let finished = Arc::clone(&self.elevated_job_finished);
        *result.lock() = None;
        thread::Builder::new()
            .name("alvr-overlay-elevate".into())
            .spawn(move || {
                let res = job().map_err(|e| format!("{e:#}"));
                *result.lock() = Some(res.clone());
                *finished.lock() = Some((kind, res));
                launching.store(false, Ordering::SeqCst);
                ctx.request_repaint();
            })
            .ok();
        self.last_elevated_helper_check = None;
        true
    }

    #[cfg(windows)]
    fn start_elevated_helper(&mut self, ctx: egui::Context) {
        use alvr_overlay_server::win32::{
            elevated_input::{current_user_sid_string, is_helper_running, launch_elevated_helper},
            helper_task,
        };

        if is_helper_running() {
            return;
        }
        let executables_dir = crate::get_filesystem_layout().executables_dir;
        let config_dir = self.config_dir.clone();
        let no_uac = self.config.elevated_input_helper_no_uac;
        self.spawn_elevated_job(ElevatedJobKind::StartHelper, ctx, move || {
            if no_uac {
                // Re-register (one UAC prompt) when the task is missing or the installed copy is
                // older than this build's helper, then start it through the task without UAC.
                let no_uac_result = (|| {
                    if !helper_task::is_task_installed()
                        || helper_task::is_installed_copy_outdated(&executables_dir)
                    {
                        helper_task::request_install(
                            &executables_dir,
                            &config_dir,
                            &current_user_sid_string()?,
                        )?;
                    }
                    helper_task::run_task()
                })();
                if no_uac_result.is_ok() {
                    return no_uac_result;
                }
                // The scheduled task path failed (for example the task was removed while the
                // dashboard was closed). Fall back to a single direct UAC launch.
            }
            launch_elevated_helper(&executables_dir, &config_dir)
        });
    }

    #[cfg(windows)]
    fn install_no_uac_task(&mut self, ctx: egui::Context) {
        use alvr_overlay_server::win32::{elevated_input::current_user_sid_string, helper_task};

        let executables_dir = crate::get_filesystem_layout().executables_dir;
        let config_dir = self.config_dir.clone();
        self.spawn_elevated_job(ElevatedJobKind::InstallTask, ctx, move || {
            helper_task::request_install(&executables_dir, &config_dir, &current_user_sid_string()?)?;
            if !alvr_overlay_server::win32::elevated_input::is_helper_running() {
                helper_task::run_task()?;
            }
            Ok(())
        });
    }

    #[cfg(windows)]
    fn uninstall_no_uac_task(&mut self, ctx: egui::Context) {
        use alvr_overlay_server::win32::helper_task;

        if !helper_task::is_task_installed() {
            return;
        }
        let executables_dir = crate::get_filesystem_layout().executables_dir;
        self.spawn_elevated_job(ElevatedJobKind::UninstallTask, ctx, move || {
            helper_task::request_uninstall(&executables_dir)
        });
    }

    /// Applies the outcome of a finished elevated operation to the settings.
    #[cfg(windows)]
    fn handle_finished_elevated_job(&mut self) {
        let Some((kind, res)) = self.elevated_job_finished.lock().take() else {
            return;
        };
        match (kind, res) {
            (ElevatedJobKind::InstallTask, Err(e)) => {
                // Registration declined or failed: keep the safer UAC-per-start mode.
                self.config.elevated_input_helper_no_uac = false;
                self.save();
                self.last_error = Some(format!("Registering the no-UAC start task failed: {e}"));
            }
            (ElevatedJobKind::UninstallTask, Err(e)) => {
                self.last_error = Some(format!(
                    "Removing the no-UAC start task failed: {e}. Remove \"{}\" in Task Scheduler \
                     to finish.",
                    alvr_overlay_server::win32::helper_task::TASK_NAME
                ));
            }
            _ => {}
        }
        self.no_uac_task_installed = None;
    }

    /// Offers removal when the no-UAC task is still registered although the option is off
    /// (e.g. the setting was changed elsewhere or a removal was declined).
    #[cfg(windows)]
    fn stale_no_uac_task_ui(&mut self, ui: &mut Ui) {
        use std::sync::atomic::Ordering;

        if self.config.elevated_input_helper_no_uac
            || self.elevated_helper_launching.load(Ordering::SeqCst)
        {
            return;
        }
        let installed = *self
            .no_uac_task_installed
            .get_or_insert_with(alvr_overlay_server::win32::helper_task::is_task_installed);
        if !installed {
            return;
        }
        ui.horizontal(|ui| {
            ui.add_space(24.0);
            ui.label(
                RichText::new("The no-UAC start task is still registered.")
                    .size(12.0)
                    .color(theme::KO_RED),
            );
            if ui.button("Remove task").clicked() {
                self.uninstall_no_uac_task(ui.ctx().clone());
            }
        });
    }

    #[cfg(windows)]
    fn elevated_helper_status_ui(&mut self, ui: &mut Ui) {
        use std::sync::atomic::Ordering;

        if self
            .last_elevated_helper_check
            .is_none_or(|t| t.elapsed().as_secs_f32() >= 2.0)
        {
            self.last_elevated_helper_check = Some(Instant::now());
            self.elevated_helper_running =
                alvr_overlay_server::win32::elevated_input::is_helper_running();
        }
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_secs(2));

        let launching = self.elevated_helper_launching.load(Ordering::SeqCst);
        let launch_error = match &*self.elevated_helper_launch.lock() {
            Some(Err(e)) => Some(e.clone()),
            _ => None,
        };
        ui.horizontal(|ui| {
            ui.add_space(24.0);
            if self.elevated_helper_running {
                ui.label(
                    RichText::new("Elevated input helper is running")
                        .size(12.0)
                        .color(theme::OK_GREEN),
                );
            } else if launching {
                ui.spinner();
                let text = match *self.elevated_job_kind.lock() {
                    ElevatedJobKind::StartHelper if self.config.elevated_input_helper_no_uac => {
                        "Starting the helper..."
                    }
                    _ => "Waiting for the administrator (UAC) prompt...",
                };
                ui.label(RichText::new(text).size(12.0));
            } else {
                ui.label(
                    RichText::new(
                        launch_error.unwrap_or_else(|| "Elevated input helper is not running".into()),
                    )
                    .size(12.0)
                    .color(theme::KO_RED),
                );
                if ui.button("Start helper").clicked() {
                    self.start_elevated_helper(ui.ctx().clone());
                }
            }
        });
    }

    fn save(&mut self) {
        match save_host_config_changes(&self.config_dir, &self.base_config, &self.config) {
            Ok(merged) => {
                self.config = merged.clone();
                self.base_config = merged;
                self.last_mtime = host_config_modified_time(&self.config_dir);
                self.last_error = None;
            }
            Err(e) => {
                self.last_error = Some(format!("Failed to save overlay config: {e:#}"));
            }
        }
    }

    fn nvidia_control_panel_button(&mut self, ui: &mut Ui) {
        if ui
            .button("NVIDIA Control Panel")
            .on_hover_text(
                "Manage 3D settings → DSR - Factors: enable DL 1.78x (2560x1440) or 4.00x \
                 (3840x2160), then click Refresh.",
            )
            .clicked()
            && let Err(e) = open_nvidia_control_panel()
        {
            self.last_error = Some(format!("{e:#}"));
        }
    }

    fn refresh_monitor_statuses(&mut self) {
        self.monitor_statuses = enumerate_monitor_display_statuses(
            &self.config_dir,
            self.config.max_atlas_resolution,
        );
    }

    fn poll_external_changes(&mut self) {
        if self.last_reload_check.elapsed().as_secs_f32() >= 1.5 {
            self.last_reload_check = Instant::now();
            let mtime = host_config_modified_time(&self.config_dir);
            if mtime != self.last_mtime {
                self.last_mtime = mtime;
                match try_load_host_config(&self.config_dir) {
                    Ok(config) => {
                        self.config = config.clone().unwrap_or_default();
                        self.base_config = self.config.clone();
                    }
                    Err(e) => {
                        self.last_error =
                            Some(format!("Failed to reload overlay config: {e:#}"));
                    }
                }
                self.refresh_monitor_statuses();
            }
        }
    }

    fn start_download(&mut self, model: VoiceModelId, ctx: egui::Context) {
        if self.download_job.is_some() {
            return;
        }
        let state = Arc::new(Mutex::new(DownloadJobState {
            model,
            progress: 0.0,
            stage: format!("Starting download for {}...", model.display_name()),
            finished: false,
            error: None,
        }));
        self.download_job = Some(Arc::clone(&state));
        let config_dir = self.config_dir.clone();

        thread::Builder::new()
            .name("alvr-overlay-model-dl".into())
            .spawn(move || {
                let state_cb = Arc::clone(&state);
                let ctx_cb = ctx.clone();
                let res = download_model(&config_dir, model, move |p, stage| {
                    let mut s = state_cb.lock();
                    s.progress = p;
                    s.stage = stage.to_owned();
                    ctx_cb.request_repaint();
                });
                let mut s = state.lock();
                s.finished = true;
                match res {
                    Ok(()) => {
                        s.progress = 1.0;
                        s.stage = "Installed".into();
                    }
                    Err(e) => {
                        s.error = Some(format!("{e:#}"));
                    }
                }
                ctx.request_repaint();
            })
            .ok();
    }

    fn section_frame() -> Frame {
        Frame::new()
            .fill(theme::LIGHTER_BG)
            .corner_radius(8.0)
            .inner_margin(Margin::same(14))
    }

    pub fn ui(&mut self, ui: &mut Ui) {
        let atlas_before = self.config.max_atlas_resolution;
        self.poll_external_changes();
        if self.config.max_atlas_resolution != atlas_before {
            self.refresh_monitor_statuses();
        }

        // Handle finished download completion
        if let Some(job_arc) = &self.download_job {
            let done_info = {
                let job = job_arc.lock();
                if job.finished {
                    Some((job.model, job.error.clone()))
                } else {
                    None
                }
            };
            if let Some((model, err)) = done_info {
                self.download_job = None;
                if let Some(msg) = err {
                    self.last_error = Some(msg);
                } else {
                    self.config.voice_model = Some(model);
                    self.save();
                }
            }
        }

        #[cfg(windows)]
        self.handle_finished_elevated_job();

        let mut changed = false;

        ScrollArea::vertical().show(ui, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("Changes are saved automatically and synced live to connected headsets.")
                        .color(theme::FG),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Reset Defaults").clicked() {
                        #[cfg(windows)]
                        if self.config.elevated_input_helper_no_uac {
                            self.uninstall_no_uac_task(ui.ctx().clone());
                        }
                        self.config = OverlayHostConfig::default();
                        changed = true;
                        self.refresh_monitor_statuses();
                    }
                });
            });

            if let Some(err) = &self.last_error {
                ui.add_space(6.0);
                ui.label(RichText::new(err).color(theme::KO_RED));
            }

            ui.add_space(10.0);

            // 1. Video & Encoding (PC streamer settings)
            Self::section_frame().show(ui, |ui| {
                ui.heading("Video & Encoding");
                ui.add_space(6.0);
                Grid::new("overlay_video_grid")
                    .num_columns(2)
                    .spacing([24.0, 8.0])
                    .show(ui, |ui| {
                        ui.label("Overlay Bitrate");
                        changed |= ui
                            .add(
                                Slider::new(&mut self.config.bitrate_mbps, 10..=100)
                                    .suffix(" Mbps"),
                            )
                            .changed();
                        ui.end_row();

                        ui.label("Max Atlas Resolution");
                        ui.horizontal(|ui| {
                            for (res, label) in ATLAS_RESOLUTION_PRESETS {
                                if ui
                                    .selectable_value(
                                        &mut self.config.max_atlas_resolution,
                                        res,
                                        label,
                                    )
                                    .changed()
                                {
                                    changed = true;
                                    self.refresh_monitor_statuses();
                                }
                            }
                        });
                        ui.end_row();

                        ui.label("Max FPS");
                        ui.horizontal(|ui| {
                            for fps in [30u32, 45, 60] {
                                changed |= ui
                                    .selectable_value(
                                        &mut self.config.max_fps,
                                        fps,
                                        format!("{fps} fps"),
                                    )
                                    .changed();
                            }
                        });
                        ui.end_row();

                        ui.label("Pre-Encode Sharpening (CAS)");
                        let mut sharp_pct = (self.config.pre_encode_sharpening * 100.0).round() as u32;
                        if ui
                            .add(Slider::new(&mut sharp_pct, 0..=100).suffix("%"))
                            .changed()
                        {
                            self.config.pre_encode_sharpening = sharp_pct as f32 / 100.0;
                            changed = true;
                        }
                        ui.end_row();

                        let any_available = self
                            .monitor_statuses
                            .iter()
                            .any(|m| m.availability == HigherResolutionAvailability::Available);
                        let smallest_blocked = self
                            .monitor_statuses
                            .iter()
                            .filter_map(|m| match m.availability {
                                HigherResolutionAvailability::BlockedByAtlasLimit(res) => Some(res),
                                _ => None,
                            })
                            .min_by_key(|r| (r.x, r.y));
                        let mut refresh_needed = false;

                        ui.label("Display Scale");
                        ui.horizontal_wrapped(|ui| {
                            changed |= ui
                                .checkbox(
                                    &mut self.config.auto_apply_display_scale,
                                    "Re-apply VR scale on connect",
                                )
                                .on_hover_text(
                                    "Re-applies each monitor's display scale (OS DPI / higher \
                                     resolution) set in the VR panel settings when a headset \
                                     connects, and restores the original on disconnect. Turning \
                                     this off restores all monitors immediately.",
                                )
                                .changed();
                            if !any_available {
                                if let Some(needed) = smallest_blocked {
                                    if let Some(&(preset, label)) = ATLAS_RESOLUTION_PRESETS
                                        .iter()
                                        .find(|(r, _)| r.x >= needed.x && r.y >= needed.y)
                                        && ui
                                            .button(format!("Set Max Atlas to {label}"))
                                            .on_hover_text(format!(
                                                "Higher monitor resolutions exist (from {}x{}) \
                                                 above the current Max Atlas Resolution.",
                                                needed.x, needed.y
                                            ))
                                            .clicked()
                                    {
                                        self.config.max_atlas_resolution = preset;
                                        changed = true;
                                        refresh_needed = true;
                                    }
                                } else {
                                    self.nvidia_control_panel_button(ui);
                                }
                            }
                            if ui
                                .button("Refresh")
                                .on_hover_text("Re-check connected monitors' resolutions and DPI.")
                                .clicked()
                            {
                                refresh_needed = true;
                            }
                        });
                        ui.end_row();

                        if !self.monitor_statuses.is_empty() {
                            ui.label("Monitors");
                            ui.scope(|ui| {
                                ui.spacing_mut().item_spacing.y = 2.0;
                                ui.vertical(|ui| {
                                    let statuses = self.monitor_statuses.clone();
                                    for m in statuses {
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 6.0;
                                            let label = if m.is_primary {
                                                format!("Display {} (Primary)", m.display_index + 1)
                                            } else {
                                                format!("Display {}", m.display_index + 1)
                                            };
                                            let scale = m.scale_factor();
                                            let mut summary = format!(
                                                "{}×{} ({scale:.2}x)",
                                                m.current_resolution.x, m.current_resolution.y
                                            );
                                            if let Some(dpi) = m.dpi_percent {
                                                summary.push_str(&format!(" • {dpi}%"));
                                            }
                                            ui.label(RichText::new(label).size(12.0).strong());
                                            ui.label(
                                                RichText::new(summary)
                                                    .size(12.0)
                                                    .color(theme::FG),
                                            );

                                            if let Some(saved) = self
                                                .config
                                                .saved_monitor_scales
                                                .get(&m.device_name)
                                                .copied()
                                            {
                                                if saved.resolution != m.current_resolution
                                                    || saved.dpi_percent != m.dpi_percent
                                                {
                                                    let saved_scale = if m.original_resolution.x > 0
                                                    {
                                                        saved.resolution.x as f32
                                                            / m.original_resolution.x as f32
                                                    } else {
                                                        1.0
                                                    };
                                                    let dpi_txt = saved
                                                        .dpi_percent
                                                        .map_or(String::new(), |d| {
                                                            format!(" • {d}%")
                                                        });
                                                    ui.label(
                                                        RichText::new(format!(
                                                            "→ {}×{} ({saved_scale:.2}x){dpi_txt}",
                                                            saved.resolution.x, saved.resolution.y
                                                        ))
                                                        .size(11.5)
                                                        .color(theme::FG),
                                                    );
                                                }
                                                if ui
                                                    .small_button("Reset")
                                                    .on_hover_text(
                                                        "Forget this monitor's saved display \
                                                         scale and restore it immediately if \
                                                         connected.",
                                                    )
                                                    .clicked()
                                                {
                                                    self.config
                                                        .saved_monitor_scales
                                                        .remove(&m.device_name);
                                                    changed = true;
                                                    refresh_needed = true;
                                                }
                                            }
                                        });
                                    }
                                });
                            });
                            ui.end_row();
                        }

                        if refresh_needed {
                            self.refresh_monitor_statuses();
                        }
                    });
            });

            ui.add_space(12.0);

            // 2. Host Integration
            Self::section_frame().show(ui, |ui| {
                ui.heading("Host Integration");
                ui.add_space(6.0);
                changed |= ui
                    .checkbox(
                        &mut self.config.notifications_enabled,
                        "Forward Windows toast notifications into VR",
                    )
                    .changed();

                #[cfg(windows)]
                {
                    ui.add_space(6.0);
                    let toggled = ui
                        .checkbox(
                            &mut self.config.elevated_input_helper,
                            "Allow operating administrator windows (opt-in, requires UAC)",
                        )
                        .on_hover_text(
                            "Windows blocks input from SteamVR into apps running as \
                             administrator. When enabled, a small helper is started with \
                             administrator rights (UAC prompt) to relay VR pointer and keyboard \
                             input. It only accepts input from SteamVR on this PC and exits when \
                             this option is turned off.",
                        )
                        .changed();
                    if toggled {
                        changed = true;
                        if self.config.elevated_input_helper {
                            // Persist first: the helper exits immediately if the opt-in is off.
                            self.save();
                            self.start_elevated_helper(ui.ctx().clone());
                        } else if self.config.elevated_input_helper_no_uac {
                            // Turning the feature off also removes the no-UAC start task.
                            self.config.elevated_input_helper_no_uac = false;
                            self.uninstall_no_uac_task(ui.ctx().clone());
                        }
                    }
                    if self.config.elevated_input_helper {
                        ui.horizontal(|ui| {
                            ui.add_space(24.0);
                            let toggled = ui
                                .checkbox(
                                    &mut self.config.elevated_input_helper_no_uac,
                                    "Start the helper without UAC prompts (opt-in)",
                                )
                                .on_hover_text(
                                    "Registers a Windows Task Scheduler task (one UAC prompt) \
                                     that starts the helper with administrator rights, so later \
                                     starts need no UAC prompt. The helper is copied to an \
                                     admin-only folder under Program Files so other programs \
                                     cannot replace it. Lower security: any program running as \
                                     you can start the helper without a prompt. Turning this off \
                                     removes the task (one UAC prompt).",
                                )
                                .changed();
                            if toggled {
                                changed = true;
                                self.save();
                                if self.config.elevated_input_helper_no_uac {
                                    self.install_no_uac_task(ui.ctx().clone());
                                } else {
                                    self.uninstall_no_uac_task(ui.ctx().clone());
                                }
                            }
                        });
                        self.elevated_helper_status_ui(ui);
                    }
                    self.stale_no_uac_task_ui(ui);
                }
            });

            ui.add_space(12.0);

            // 3. Opt-In Voice Input (Local Speech-to-Text)
            Self::section_frame().show(ui, |ui| {
                ui.heading("Voice Input (Opt-In Local Speech-to-Text)");
                ui.add_space(4.0);
                ui.label(
                    RichText::new(
                        "Strictly opt-in: disabled by default and nothing is downloaded until you explicitly click Download for a model below.",
                    )
                    .size(12.5)
                    .color(Color32::from_rgb(165, 175, 190)),
                );
                ui.add_space(8.0);

                changed |= ui
                    .checkbox(
                        &mut self.config.voice_enabled,
                        "Enable Voice Input button on the VR Keyboard",
                    )
                    .changed();

                if self.config.voice_enabled {
                    ui.add_space(8.0);
                    Grid::new("overlay_voice_cfg_grid")
                        .num_columns(2)
                        .spacing([24.0, 8.0])
                        .show(ui, |ui| {
                            ui.label("Recognition Language");
                            ui.horizontal(|ui| {
                                changed |= ui
                                    .selectable_value(
                                        &mut self.config.voice_language,
                                        VoiceLanguage::Auto,
                                        "Auto",
                                    )
                                    .changed();
                                changed |= ui
                                    .selectable_value(
                                        &mut self.config.voice_language,
                                        VoiceLanguage::Japanese,
                                        "Japanese (ja)",
                                    )
                                    .changed();
                                changed |= ui
                                    .selectable_value(
                                        &mut self.config.voice_language,
                                        VoiceLanguage::English,
                                        "English (en)",
                                    )
                                    .changed();
                            });
                            ui.end_row();

                            ui.label("Microphone Input");
                            ui.horizontal(|ui| {
                                let current_label = self
                                    .config
                                    .voice_mic_device
                                    .as_deref()
                                    .unwrap_or("System Default");
                                ComboBox::from_id_salt("overlay_voice_mic_combo")
                                    .selected_text(current_label)
                                    .width(320.0)
                                    .show_ui(ui, |ui| {
                                        if ui
                                            .selectable_label(
                                                self.config.voice_mic_device.is_none(),
                                                "System Default",
                                            )
                                            .clicked()
                                        {
                                            self.config.voice_mic_device = None;
                                            changed = true;
                                        }
                                        for dev in &self.mic_devices {
                                            let selected =
                                                self.config.voice_mic_device.as_deref() == Some(dev.as_str());
                                            if ui.selectable_label(selected, dev).clicked() {
                                                self.config.voice_mic_device = Some(dev.clone());
                                                changed = true;
                                            }
                                        }
                                    });
                                if ui.button("Refresh").clicked() {
                                    self.mic_devices = list_input_devices();
                                }
                            });
                            ui.end_row();
                        });

                    ui.add_space(10.0);
                    ui.label(
                        RichText::new(format!(
                            "Runtime: {} (runs fully on this PC, GPU when available)",
                            runtime_label()
                        ))
                        .size(12.0)
                        .color(Color32::from_rgb(150, 160, 175)),
                    );
                    ui.label(
                        RichText::new(format!(
                            "Models directory: {}",
                            models_root(&self.config_dir).display()
                        ))
                        .size(12.0)
                        .color(Color32::from_rgb(150, 160, 175)),
                    );
                    ui.add_space(6.0);

                    if let Some(job_arc) = &self.download_job {
                        let (stage, prog) = {
                            let j = job_arc.lock();
                            (j.stage.clone(), j.progress)
                        };
                        ui.label(RichText::new(stage).color(theme::ACCENT));
                        if prog >= 0.0 {
                            ui.add(ProgressBar::new(prog).show_percentage());
                        } else {
                            ui.spinner();
                        }
                        ui.add_space(8.0);
                    }

                    let busy_downloading = self.download_job.is_some();
                    let mut to_download: Option<VoiceModelId> = None;
                    let mut to_delete: Option<VoiceModelId> = None;

                    Grid::new("overlay_voice_models_grid")
                        .striped(true)
                        .spacing([14.0, 8.0])
                        .show(ui, |ui| {
                            ui.strong("Model");
                            ui.strong("Family");
                            ui.strong("Languages");
                            ui.strong("Size");
                            ui.strong("Status / Action");
                            ui.end_row();

                            for &model in VoiceModelId::ALL {
                                let installed = is_model_installed(&self.config_dir, model);
                                let active = installed && self.config.voice_model == Some(model);

                                ui.label(model.display_name());
                                ui.label(model.family_label());
                                ui.label(model.languages_label());
                                ui.label(model.size_label());

                                ui.horizontal(|ui| {
                                    if active {
                                        ui.label(RichText::new("Active").color(theme::OK_GREEN).strong());
                                    } else if installed {
                                        if ui.button("Use").clicked() {
                                            self.config.voice_model = Some(model);
                                            changed = true;
                                        }
                                    } else if ui
                                        .add_enabled(!busy_downloading, egui::Button::new("Download"))
                                        .clicked()
                                    {
                                        to_download = Some(model);
                                    }

                                    if installed
                                        && ui
                                            .add_enabled(!busy_downloading, egui::Button::new("Delete"))
                                            .clicked()
                                    {
                                        to_delete = Some(model);
                                    }
                                });
                                ui.end_row();
                            }
                        });

                    if let Some(m) = to_download {
                        self.start_download(m, ui.ctx().clone());
                    }
                    if let Some(m) = to_delete {
                        if let Err(e) = delete_model(&self.config_dir, m) {
                            self.last_error = Some(format!("Failed to delete model: {e:#}"));
                        } else {
                            if self.config.voice_model == Some(m) {
                                self.config.voice_model = None;
                            }
                            changed = true;
                        }
                    }

                    // Live Mic & STT Test inside Dashboard
                    ui.add_space(10.0);
                    let active_ready = self
                        .config
                        .voice_model
                        .filter(|&m| is_model_installed(&self.config_dir, m));
                    let (test_busy, test_status, test_transcript, test_err) = {
                        let tv = self.test_voice.lock();
                        (
                            tv.busy,
                            tv.status.clone(),
                            tv.transcript.clone(),
                            tv.error.clone(),
                        )
                    };

                    ui.horizontal(|ui| {
                        if self.test_recorder.is_some() {
                            if ui
                                .button(RichText::new("■ Stop & Transcribe").color(theme::KO_RED))
                                .clicked()
                                && let Some(rec) = self.test_recorder.take()
                                && let Some(model) = active_ready
                            {
                                let (samples, _secs) = rec.stop_and_take_samples();
                                let tv = Arc::clone(&self.test_voice);
                                {
                                    let mut l = tv.lock();
                                    l.busy = true;
                                    l.status = "Transcribing...".into();
                                    l.error = None;
                                    l.transcript = None;
                                }
                                let dir = self.config_dir.clone();
                                let lang = self.config.voice_language;
                                let ctx = ui.ctx().clone();
                                thread::spawn(move || {
                                    let res = transcribe_samples(&dir, model, lang, &samples);
                                    let mut l = tv.lock();
                                    l.busy = false;
                                    match res {
                                        Ok(text) => {
                                            l.status = "Done".into();
                                            l.transcript = Some(text);
                                        }
                                        Err(e) => {
                                            l.status = String::new();
                                            l.error = Some(format!("{e:#}"));
                                        }
                                    }
                                    ctx.request_repaint();
                                });
                            }
                            ui.label(RichText::new("Listening...").color(theme::ACCENT));
                        } else {
                            let can_test = active_ready.is_some() && !test_busy;
                            if ui
                                .add_enabled(can_test, egui::Button::new("🎤 Test Mic & Transcribe"))
                                .clicked()
                            {
                                match MicRecorder::start(self.config.voice_mic_device.as_deref()) {
                                    Ok(rec) => {
                                        self.test_recorder = Some(rec);
                                        let mut tv = self.test_voice.lock();
                                        tv.error = None;
                                        tv.status = "Recording...".into();
                                    }
                                    Err(e) => {
                                        self.test_voice.lock().error =
                                            Some(format!("Mic open failed: {e:#}"));
                                    }
                                }
                            }
                            if !test_status.is_empty() {
                                ui.label(test_status);
                            }
                        }
                    });

                    if let Some(err) = test_err {
                        ui.label(RichText::new(err).color(theme::KO_RED));
                    }
                    if let Some(text) = test_transcript {
                        ui.label(
                            RichText::new(format!("Result: \"{text}\"")).color(theme::OK_GREEN),
                        );
                    }
                }
            });
        });

        if changed {
            self.save();
        }
    }
}
