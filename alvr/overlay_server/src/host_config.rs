use alvr_common::{
    anyhow::{Context, Result, bail},
    error,
    glam::UVec2,
    warn,
};
use alvr_overlay_protocol::{SharedHostConfig, VoiceLanguage, VoiceModelId};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Map, Value};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::{ErrorKind, Write},
    path::{Path, PathBuf},
    thread,
    time::{Duration, Instant, SystemTime},
};

pub const HOST_CONFIG_FILE: &str = alvr_filesystem::OVERLAY_HOST_CONFIG_FILE;
const HOST_CONFIG_VERSION: u32 = 1;
const LOCK_FILE: &str = "overlay_host_config.lock";
const LOCK_TIMEOUT: Duration = Duration::from_secs(3);
const STALE_LOCK_AGE: Duration = Duration::from_secs(10);

/// Saved display-scale target for a monitor, re-applied when a headset connects.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct SavedMonitorScale {
    pub resolution: UVec2,
    #[serde(default)]
    pub dpi_percent: Option<u32>,
}

/// Host-side overlay configuration shared by the PC Dashboard and the overlay server.
#[derive(Serialize, Deserialize, Clone, Debug, PartialEq)]
#[serde(default)]
pub struct OverlayHostConfig {
    pub max_fps: u32,
    /// Target video bitrate for the overlay stream in Mbps.
    pub bitrate_mbps: u32,
    /// Maximum packed atlas resolution.
    pub max_atlas_resolution: UVec2,
    /// Pre-encode Contrast Adaptive Sharpening (CAS) strength (`0.0..=1.0`).
    pub pre_encode_sharpening: f32,
    /// Re-applies `saved_monitor_scales` to matching monitors when a headset connects.
    pub auto_apply_display_scale: bool,
    pub saved_monitor_scales: BTreeMap<String, SavedMonitorScale>,
    /// Forwards Windows toast notifications into VR.
    pub notifications_enabled: bool,
    /// Opt-in: relay VR input through an elevated helper.
    pub elevated_input_helper: bool,
    /// Opt-in: start the elevated helper without a UAC prompt via Task Scheduler.
    pub elevated_input_helper_no_uac: bool,
    /// Opt-in voice dictation switch.
    pub voice_enabled: bool,
    pub voice_model: Option<VoiceModelId>,
    pub voice_language: VoiceLanguage,
    pub voice_mic_device: Option<String>,
}

impl Default for OverlayHostConfig {
    fn default() -> Self {
        Self::new(45)
    }
}

impl OverlayHostConfig {
    pub fn new(default_max_fps: u32) -> Self {
        Self {
            max_fps: default_max_fps.clamp(30, 60),
            bitrate_mbps: 40,
            max_atlas_resolution: UVec2::new(3840, 2160),
            pre_encode_sharpening: 0.50,
            auto_apply_display_scale: true,
            saved_monitor_scales: BTreeMap::new(),
            notifications_enabled: true,
            elevated_input_helper: false,
            elevated_input_helper_no_uac: false,
            voice_enabled: false,
            voice_model: None,
            voice_language: VoiceLanguage::Auto,
            voice_mic_device: None,
        }
    }

    pub fn shared(&self) -> SharedHostConfig {
        SharedHostConfig {
            max_fps: self.max_fps,
            max_atlas_resolution: self.max_atlas_resolution,
            notifications_enabled: self.notifications_enabled,
        }
    }
}

pub fn host_config_path(config_dir: &Path) -> PathBuf {
    config_dir.join(alvr_filesystem::OVERLAY_HOST_CONFIG_FILE)
}

/// Loads the host overlay configuration, falling back to defaults when the file is missing or
/// unreadable. Callers that can surface errors to the user should use [`try_load_host_config`].
pub fn load_host_config(config_dir: &Path) -> OverlayHostConfig {
    match try_load_host_config(config_dir) {
        Ok(config) => config.unwrap_or_default(),
        Err(e) => {
            error!("Failed to load overlay host config: {e:#}");
            OverlayHostConfig::default()
        }
    }
}

/// Loads and repairs the host overlay configuration. Returns `Ok(None)` only when the file does
/// not exist. Fields with invalid values are reset individually so unrelated settings and voice
/// choices are preserved.
pub fn try_load_host_config(config_dir: &Path) -> Result<Option<OverlayHostConfig>> {
    let path = host_config_path(config_dir);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            return Err(e).with_context(|| format!("failed to read {}", path.display()));
        }
    };
    Ok(Some(parse_host_config(&text)))
}

/// Parses `overlay_host_config.json`, migrating older files one field at a time.
pub fn parse_host_config(text: &str) -> OverlayHostConfig {
    let mut value: Value = match serde_json::from_str(text) {
        Ok(value) => value,
        Err(e) => {
            warn!("Ignoring unreadable overlay host config: {e}");
            return OverlayHostConfig::default();
        }
    };
    let Some(object) = value.as_object_mut() else {
        warn!("Ignoring overlay host config with non-object root");
        return OverlayHostConfig::default();
    };
    let version = object
        .remove("version")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;
    if version > HOST_CONFIG_VERSION {
        warn!(
            "Overlay host config was written by a newer version ({version} > {HOST_CONFIG_VERSION})"
        );
    }
    repair_config_value(object);
    match serde_json::from_value::<OverlayHostConfig>(value) {
        Ok(config) => config,
        Err(e) => {
            warn!("Failed to parse overlay host config after field repair: {e}");
            OverlayHostConfig::default()
        }
    }
}

fn repair_field<T: DeserializeOwned + Serialize>(
    object: &mut Map<String, Value>,
    name: &str,
    default: T,
) {
    let parsed = match object.remove(name) {
        Some(raw) => match serde_json::from_value::<T>(raw) {
            Ok(value) => value,
            Err(e) => {
                warn!("Ignoring invalid overlay host config field `{name}`: {e}");
                default
            }
        },
        None => default,
    };
    if let Ok(value) = serde_json::to_value(parsed) {
        object.insert(name.to_owned(), value);
    }
}

fn repair_saved_monitor_scales(object: &mut Map<String, Value>) {
    let mut repaired = BTreeMap::new();
    if let Some(raw) = object.remove("saved_monitor_scales") {
        match raw {
            Value::Object(entries) => {
                for (device_name, value) in entries {
                    match serde_json::from_value::<SavedMonitorScale>(value) {
                        Ok(scale) => {
                            repaired.insert(device_name, scale);
                        }
                        Err(e) => {
                            warn!(
                                "Ignoring invalid saved display scale for {device_name}: {e}"
                            );
                        }
                    }
                }
            }
            Value::Null => {}
            _ => warn!("Ignoring invalid `saved_monitor_scales` value"),
        }
    }
    if let Ok(value) = serde_json::to_value(repaired) {
        object.insert("saved_monitor_scales".to_owned(), value);
    }
}

fn repair_config_value(object: &mut Map<String, Value>) {
    let defaults = OverlayHostConfig::default();
    repair_field(object, "max_fps", defaults.max_fps);
    repair_field(object, "bitrate_mbps", defaults.bitrate_mbps);
    repair_field(
        object,
        "max_atlas_resolution",
        defaults.max_atlas_resolution,
    );
    repair_field(
        object,
        "pre_encode_sharpening",
        defaults.pre_encode_sharpening,
    );
    repair_field(
        object,
        "auto_apply_display_scale",
        defaults.auto_apply_display_scale,
    );
    repair_saved_monitor_scales(object);
    repair_field(object, "notifications_enabled", defaults.notifications_enabled);
    repair_field(
        object,
        "elevated_input_helper",
        defaults.elevated_input_helper,
    );
    repair_field(
        object,
        "elevated_input_helper_no_uac",
        defaults.elevated_input_helper_no_uac,
    );
    repair_field(object, "voice_enabled", defaults.voice_enabled);
    repair_field(object, "voice_model", defaults.voice_model);
    repair_field(object, "voice_language", defaults.voice_language);
    repair_field(object, "voice_mic_device", defaults.voice_mic_device);
}

struct ConfigFileLock {
    path: PathBuf,
}

impl ConfigFileLock {
    fn acquire(config_dir: &Path) -> Result<Self> {
        fs::create_dir_all(config_dir)
            .with_context(|| format!("failed to create config dir {}", config_dir.display()))?;
        let path = config_dir.join(LOCK_FILE);
        let start = Instant::now();
        loop {
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
            {
                Ok(mut file) => {
                    let _ = writeln!(file, "{}", std::process::id());
                    return Ok(Self { path });
                }
                Err(e) if e.kind() == ErrorKind::AlreadyExists => {
                    if let Ok(metadata) = fs::metadata(&path)
                        && let Ok(modified) = metadata.modified()
                        && modified.elapsed().unwrap_or_default() > STALE_LOCK_AGE
                    {
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                    if start.elapsed() > LOCK_TIMEOUT {
                        bail!(
                            "timed out waiting for overlay host config lock {}",
                            path.display()
                        );
                    }
                    thread::sleep(Duration::from_millis(10));
                }
                Err(e) => {
                    return Err(e)
                        .with_context(|| format!("failed to create lock {}", path.display()));
                }
            }
        }
    }
}

impl Drop for ConfigFileLock {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn save_host_config_locked(config_dir: &Path, config: &OverlayHostConfig) -> Result<()> {
    let path = host_config_path(config_dir);
    let tmp = config_dir.join(format!(
        "{HOST_CONFIG_FILE}.{}.tmp",
        std::process::id()
    ));
    let mut value = serde_json::to_value(config)?;
    if let Some(object) = value.as_object_mut() {
        object.insert(
            "version".to_owned(),
            Value::from(HOST_CONFIG_VERSION),
        );
    }
    let json = serde_json::to_string_pretty(&value)?;
    fs::write(&tmp, json).with_context(|| format!("failed to write {}", tmp.display()))?;
    fs::rename(&tmp, &path).with_context(|| format!("failed to replace {}", path.display()))?;
    Ok(())
}

/// Atomically writes the complete host configuration. Prefer [`update_host_config`] or
/// [`save_host_config_changes`] when another writer may be active.
pub fn save_host_config(config_dir: &Path, cfg: &OverlayHostConfig) -> Result<()> {
    let _lock = ConfigFileLock::acquire(config_dir)?;
    save_host_config_locked(config_dir, cfg)
}

/// Serializes read-modify-write edits to the host configuration file.
pub fn update_host_config(
    config_dir: &Path,
    edit: impl FnOnce(&mut OverlayHostConfig),
) -> Result<OverlayHostConfig> {
    let _lock = ConfigFileLock::acquire(config_dir)?;
    let mut config = try_load_host_config(config_dir)?.unwrap_or_default();
    edit(&mut config);
    save_host_config_locked(config_dir, &config)?;
    Ok(config)
}

fn merge_host_config(
    base: &OverlayHostConfig,
    current: &OverlayHostConfig,
    latest: &OverlayHostConfig,
) -> OverlayHostConfig {
    let mut merged = latest.clone();
    macro_rules! merge_field {
        ($field:ident) => {
            if base.$field != current.$field {
                merged.$field = current.$field.clone();
            }
        };
    }
    merge_field!(max_fps);
    merge_field!(bitrate_mbps);
    merge_field!(max_atlas_resolution);
    merge_field!(pre_encode_sharpening);
    merge_field!(auto_apply_display_scale);
    merge_field!(notifications_enabled);
    merge_field!(elevated_input_helper);
    merge_field!(elevated_input_helper_no_uac);
    merge_field!(voice_enabled);
    merge_field!(voice_model);
    merge_field!(voice_language);
    merge_field!(voice_mic_device);

    for (device_name, value) in &current.saved_monitor_scales {
        if base.saved_monitor_scales.get(device_name) != Some(value) {
            merged
                .saved_monitor_scales
                .insert(device_name.clone(), *value);
        }
    }
    for device_name in base.saved_monitor_scales.keys() {
        if !current.saved_monitor_scales.contains_key(device_name) {
            merged.saved_monitor_scales.remove(device_name);
        }
    }
    merged
}

/// Saves only the fields that the editor changed relative to the copy it loaded. Unrelated edits
/// made by the overlay server (for example display-scale state) are preserved.
pub fn save_host_config_changes(
    config_dir: &Path,
    base: &OverlayHostConfig,
    current: &OverlayHostConfig,
) -> Result<OverlayHostConfig> {
    let _lock = ConfigFileLock::acquire(config_dir)?;
    let latest = try_load_host_config(config_dir)?.unwrap_or_default();
    let merged = merge_host_config(base, current, &latest);
    save_host_config_locked(config_dir, &merged)?;
    Ok(merged)
}

pub fn host_config_modified_time(config_dir: &Path) -> Option<SystemTime> {
    fs::metadata(host_config_path(config_dir))
        .ok()
        .and_then(|m| m.modified().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_voice_model_ids_are_migrated_without_resetting_other_settings() {
        let migrated = parse_host_config(
            r#"{"max_fps":60,"voice_enabled":true,"voice_model":"WhisperSmallQ5"}"#,
        );
        assert_eq!(migrated.max_fps, 60);
        assert!(migrated.voice_enabled);
        assert_eq!(migrated.voice_model, Some(VoiceModelId::WhisperSmall));

        let removed = parse_host_config(
            r#"{"max_fps":60,"voice_enabled":true,"voice_model":"Phonon25Multi"}"#,
        );
        assert_eq!(removed.max_fps, 60);
        assert!(removed.voice_enabled);
        assert_eq!(removed.voice_model, None);

        assert_eq!(parse_host_config("not json"), OverlayHostConfig::default());
    }

    #[test]
    fn unrelated_invalid_field_does_not_reset_the_rest() {
        let repaired = parse_host_config(
            r#"{"max_fps":30,"notifications_enabled":false,"voice_language":"Klingon","bitrate_mbps":55}"#,
        );
        assert_eq!(repaired.max_fps, 30);
        assert_eq!(repaired.bitrate_mbps, 55);
        assert!(!repaired.notifications_enabled);
        assert_eq!(repaired.voice_language, VoiceLanguage::Auto);
    }

    #[test]
    fn host_config_roundtrip_preserves_opt_in_voice_default() {
        let dir = std::env::temp_dir().join(format!(
            "alvr_overlay_host_cfg_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let default_cfg = load_host_config(&dir);
        assert!(!default_cfg.voice_enabled);
        assert!(default_cfg.voice_model.is_none());

        let mut custom = default_cfg;
        custom.max_fps = 60;
        custom.bitrate_mbps = 55;
        custom.notifications_enabled = false;
        save_host_config(&dir, &custom).unwrap();

        let reloaded = load_host_config(&dir);
        assert_eq!(reloaded, custom);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn concurrent_editor_changes_are_merged() {
        let dir = std::env::temp_dir().join(format!(
            "alvr_overlay_host_cfg_merge_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let base = OverlayHostConfig::default();
        let mut current = base.clone();
        current.max_fps = 30;

        let mut server_side = base.clone();
        server_side.bitrate_mbps = 77;
        save_host_config(&dir, &server_side).unwrap();

        let merged = save_host_config_changes(&dir, &base, &current).unwrap();
        assert_eq!(merged.max_fps, 30);
        assert_eq!(merged.bitrate_mbps, 77);
        let reloaded = load_host_config(&dir);
        assert_eq!(reloaded, merged);
        let _ = fs::remove_dir_all(&dir);
    }
}
