use super::{
    NestingInfo, SettingControl,
    presets::{PresetControl, builtin_schema},
};
use crate::dashboard::ServerRequest;
use alvr_gui_common::{DisplayString, theme};
use alvr_session::{SessionSettings, Settings};
use eframe::egui::{Align, Frame, Grid, Layout, RichText, ScrollArea, Ui};
#[cfg(target_os = "windows")]
use eframe::egui::ProgressBar;
#[cfg(target_arch = "wasm32")]
use instant::Instant;
use serde_json as json;
use settings_schema::SchemaNode;
#[cfg(target_os = "windows")]
use std::{
    path::PathBuf,
    sync::{Arc, Mutex},
    thread,
};
use std::time::Duration;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

const DATA_UPDATE_INTERVAL: Duration = Duration::from_secs(1);
const MIN_COLUMN_SIZE: f32 = 300.0;

#[cfg(target_os = "windows")]
#[derive(Clone, Default)]
struct VassDownloadUiState {
    downloading: bool,
    progress: f32,
    status_message: Option<String>,
    error_message: Option<String>,
}

struct TopLevelEntry {
    id: DisplayString,
    control: SettingControl,
}

pub struct SettingsTab {
    selected_top_tab_id: String,
    resolution_preset: PresetControl,
    framerate_preset: PresetControl,
    encoder_preset: PresetControl,
    foveation_preset: PresetControl,
    codec_preset: PresetControl,
    game_audio_preset: PresetControl,
    microphone_preset: PresetControl,
    hand_tracking_interaction_preset: PresetControl,
    eye_face_tracking_preset: PresetControl,
    top_level_entries: Vec<TopLevelEntry>,
    session_settings_json: Option<json::Value>,
    last_update_instant: Instant,
    #[cfg(target_os = "windows")]
    vass_config_dir: PathBuf,
    #[cfg(target_os = "windows")]
    vass_download_state: Arc<Mutex<VassDownloadUiState>>,
}

impl SettingsTab {
    pub fn new() -> Self {
        let nesting_info = NestingInfo {
            path: vec!["session_settings".into()],
            indentation_level: 0,
        };
        let schema = Settings::schema(alvr_session::session_settings_default());

        // Top level node must be a section
        let SchemaNode::Section { entries, .. } = schema else {
            unreachable!();
        };

        let top_level_entries = entries
            .into_iter()
            .map(|entry| {
                let id = entry.name;
                let display = super::get_display_name(&id, &entry.strings);

                let mut nesting_info = nesting_info.clone();
                nesting_info.path.push(id.clone().into());

                TopLevelEntry {
                    id: DisplayString { id, display },
                    control: SettingControl::new(nesting_info, entry.content),
                }
            })
            .collect();

        Self {
            selected_top_tab_id: "presets".into(),
            resolution_preset: PresetControl::new(builtin_schema::resolution_schema()),
            framerate_preset: PresetControl::new(builtin_schema::framerate_schema()),
            encoder_preset: PresetControl::new(builtin_schema::encoder_preset_schema()),
            foveation_preset: PresetControl::new(builtin_schema::foveation_preset_schema()),
            codec_preset: PresetControl::new(builtin_schema::codec_preset_schema()),
            game_audio_preset: PresetControl::new(builtin_schema::game_audio_schema()),
            microphone_preset: PresetControl::new(builtin_schema::microphone_schema()),
            hand_tracking_interaction_preset: PresetControl::new(
                builtin_schema::hand_tracking_interaction_schema(),
            ),
            eye_face_tracking_preset: PresetControl::new(builtin_schema::eye_face_tracking_schema()),
            top_level_entries,
            session_settings_json: None,
            last_update_instant: Instant::now(),
            #[cfg(target_os = "windows")]
            vass_config_dir: crate::get_filesystem_layout().config_dir,
            #[cfg(target_os = "windows")]
            vass_download_state: Arc::new(Mutex::new(VassDownloadUiState::default())),
        }
    }

    pub fn update_session(&mut self, session_settings: &SessionSettings) {
        let settings_json = json::to_value(session_settings).unwrap();

        self.resolution_preset
            .update_session_settings(&settings_json);
        self.framerate_preset
            .update_session_settings(&settings_json);
        self.encoder_preset.update_session_settings(&settings_json);
        self.foveation_preset
            .update_session_settings(&settings_json);
        self.codec_preset.update_session_settings(&settings_json);
        self.game_audio_preset
            .update_session_settings(&settings_json);
        self.microphone_preset
            .update_session_settings(&settings_json);
        self.hand_tracking_interaction_preset
            .update_session_settings(&settings_json);
        self.eye_face_tracking_preset
            .update_session_settings(&settings_json);

        self.session_settings_json = Some(settings_json);
    }

    pub fn ui(&mut self, ui: &mut Ui) -> Vec<ServerRequest> {
        let mut requests = vec![];

        let now = Instant::now();
        if now > self.last_update_instant + DATA_UPDATE_INTERVAL {
            if self.session_settings_json.is_none() {
                requests.push(ServerRequest::GetSession);
            }

            self.last_update_instant = now;
        }

        let mut path_value_pairs = vec![];
        ui.with_layout(Layout::left_to_right(Align::Min), |ui| {
            Frame::group(ui.style())
                .fill(theme::DARKER_BG)
                .inner_margin(theme::FRAME_PADDING)
                .show(ui, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        ui.selectable_value(
                            &mut self.selected_top_tab_id,
                            "presets".into(),
                            RichText::new("Presets").raised().size(15.0),
                        );
                        for entry in &mut self.top_level_entries {
                            ui.selectable_value(
                                &mut self.selected_top_tab_id,
                                entry.id.id.clone(),
                                RichText::new(entry.id.display.clone()).raised().size(15.0),
                            );
                        }
                    })
                })
        });

        if self.selected_top_tab_id == "presets" {
            ScrollArea::new([false, true])
                .id_salt("presets_scroll")
                .show(ui, |ui| {
                    Grid::new("presets_grid")
                        .striped(true)
                        .num_columns(2)
                        .min_col_width(MIN_COLUMN_SIZE)
                        .show(ui, |ui| {
                            path_value_pairs.extend(self.resolution_preset.ui(ui));
                            ui.end_row();

                            path_value_pairs.extend(self.framerate_preset.ui(ui));
                            ui.end_row();

                            path_value_pairs.extend(self.encoder_preset.ui(ui));
                            ui.end_row();

                            path_value_pairs.extend(self.foveation_preset.ui(ui));
                            ui.end_row();

                            path_value_pairs.extend(self.codec_preset.ui(ui));
                            ui.end_row();

                            path_value_pairs.extend(self.game_audio_preset.ui(ui));
                            ui.end_row();

                            path_value_pairs.extend(self.microphone_preset.ui(ui));
                            ui.end_row();

                            path_value_pairs.extend(self.hand_tracking_interaction_preset.ui(ui));
                            ui.end_row();

                            path_value_pairs.extend(self.eye_face_tracking_preset.ui(ui));
                            ui.end_row();
                        })
                });
        } else {
            ScrollArea::new([false, true])
                .id_salt(format!("{}_scroll", self.selected_top_tab_id))
                .show(ui, |ui| {
                    Grid::new(format!("{}_grid", self.selected_top_tab_id))
                        .striped(true)
                        .num_columns(2)
                        .min_col_width(MIN_COLUMN_SIZE)
                        .show(ui, |ui| {
                            if let Some(session_fragment) = &mut self.session_settings_json {
                                let session_fragments_mut =
                                    session_fragment.as_object_mut().unwrap();

                                let entry = self
                                    .top_level_entries
                                    .iter_mut()
                                    .find(|entry: &&mut TopLevelEntry| {
                                        entry.id.id == self.selected_top_tab_id
                                    })
                                    .unwrap();

                                let response = entry.control.ui(
                                    ui,
                                    &mut session_fragments_mut[&entry.id.id],
                                    false,
                                );

                                if let Some(response) = response {
                                    path_value_pairs.push(response);
                                }

                                ui.end_row();
                            }
                        });

                    #[cfg(target_os = "windows")]
                    if self.selected_top_tab_id == "video" {
                        ui.add_space(10.0);
                        self.vass_assets_ui(ui);
                    }
                });
        }

        if !path_value_pairs.is_empty() {
            requests.push(ServerRequest::SetSessionValues(path_value_pairs));
        }

        requests
    }

    #[cfg(target_os = "windows")]
    fn vass_assets_ui(&mut self, ui: &mut Ui) {
        use alvr_overlay_server::upscaler_assets::{
            VASS_RELEASE_TAG, delete_vass_assets, download_vass_assets, is_vass_installed,
            vass_assets_dir,
        };

        let installed = is_vass_installed(&self.vass_config_dir);
        let state_snapshot = self.vass_download_state.lock().unwrap().clone();

        Frame::group(ui.style())
            .fill(theme::DARKER_BG)
            .inner_margin(theme::FRAME_PADDING)
            .show(ui, |ui| {
                ui.heading("PC-side Neural Upscaler Assets (VASS 1.3)");
                ui.label(
                    "Optional model weights (FSL-1.1-MIT, non-competing use) and precompiled Vulkan SPIR-V shaders (MIT) from AmplifiedFrames, verified by pinned SHA-256. Only needed when PC-side upscaling method is set to VASS 1.3.",
                );
                ui.add_space(4.0);

                ui.horizontal(|ui| {
                    let status_text = if state_snapshot.downloading {
                        "Status: Downloading & verifying SHA-256..."
                    } else if installed {
                        "Status: Installed and verified"
                    } else {
                        "Status: Not installed"
                    };
                    ui.label(RichText::new(status_text).strong());
                    ui.label(format!(
                        "({} • {})",
                        VASS_RELEASE_TAG,
                        vass_assets_dir(&self.vass_config_dir).display()
                    ));
                });

                if state_snapshot.downloading {
                    ui.add_space(4.0);
                    ui.add(
                        ProgressBar::new(state_snapshot.progress)
                            .show_percentage()
                            .animate(true),
                    );
                    ui.ctx().request_repaint_after(Duration::from_millis(100));
                }

                if let Some(msg) = &state_snapshot.status_message {
                    ui.colored_label(theme::OK_GREEN, msg);
                }
                if let Some(err) = &state_snapshot.error_message {
                    ui.colored_label(theme::KO_RED, err);
                }

                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    let dl_label = if installed {
                        "Re-download VASS 1.3"
                    } else {
                        "Download VASS 1.3 (~30 MB archive -> ~6 MB extracted)"
                    };
                    if ui
                        .add_enabled(!state_snapshot.downloading, eframe::egui::Button::new(dl_label))
                        .clicked()
                    {
                        let config_dir = self.vass_config_dir.clone();
                        let state = Arc::clone(&self.vass_download_state);
                        {
                            let mut guard = state.lock().unwrap();
                            guard.downloading = true;
                            guard.progress = 0.0;
                            guard.status_message = None;
                            guard.error_message = None;
                        }
                        thread::spawn(move || {
                            let res = download_vass_assets(&config_dir, |p| {
                                if let Ok(mut g) = state.lock() {
                                    g.progress = p;
                                }
                            });
                            if let Ok(mut g) = state.lock() {
                                g.downloading = false;
                                match res {
                                    Ok(()) => {
                                        g.progress = 1.0;
                                        g.status_message = Some(
                                            "VASS 1.3 installed and verified. Restart SteamVR if currently streaming.".into(),
                                        );
                                        g.error_message = None;
                                    }
                                    Err(e) => {
                                        g.error_message = Some(format!("Download failed: {e:#}"));
                                    }
                                }
                            }
                        });
                    }

                    if installed
                        && ui
                            .add_enabled(
                                !state_snapshot.downloading,
                                eframe::egui::Button::new("Delete VASS 1.3"),
                            )
                            .clicked()
                    {
                        let mut guard = self.vass_download_state.lock().unwrap();
                        match delete_vass_assets(&self.vass_config_dir) {
                            Ok(()) => {
                                guard.status_message = Some("VASS 1.3 assets removed.".into());
                                guard.error_message = None;
                            }
                            Err(e) => {
                                guard.error_message = Some(format!("Delete failed: {e:#}"));
                            }
                        }
                    }
                });
            });
    }
}
