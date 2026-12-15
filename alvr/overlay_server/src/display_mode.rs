use alvr_common::{
    anyhow::{Result, anyhow, bail},
    glam::UVec2,
    info, warn,
};
use crate::host_config::SavedMonitorScale;
use alvr_overlay_protocol::{ScaleStepDirection, SourceScaleState, same_aspect_ratio};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    fs,
    path::{Path, PathBuf},
};

const DISPLAY_BACKUP_FILE: &str = alvr_filesystem::OVERLAY_DISPLAY_BACKUP_FILE;
const WINDOW_BACKUP_FILE: &str = alvr_filesystem::OVERLAY_WINDOW_BACKUP_FILE;

/// Standard Windows DPI scale steps exposed by DisplayConfig (25% / 50% increments).
pub const WINDOWS_DPI_SCALES: &[u32] = &[
    100, 125, 150, 175, 200, 225, 250, 300, 350, 400, 450, 500,
];

const WINDOW_MIN_WIDTH: u32 = 320;
const WINDOW_MIN_HEIGHT: u32 = 240;
const WINDOW_STEP_FACTOR: f64 = 1.10;
/// Minimum effective scale percentage gap between adjacent monitor ladder rungs (< 100%).
const MONITOR_LADDER_MIN_GAP_PCT: u32 = 5;

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct SavedDisplayMode {
    pub device_name: String,
    pub width: u32,
    pub height: u32,
    pub refresh_hz: u32,
    pub bits_per_pel: u32,
    /// Original Windows DPI scaling percentage (e.g. 100, 125, 150) before ALVR changed it.
    #[serde(default)]
    pub dpi_percent: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
struct SavedWindowRect {
    left: i32,
    top: i32,
    width: u32,
    height: u32,
    was_maximized: bool,
    #[serde(default)]
    title: String,
}

/// One rung on a monitor's unified display-scale ladder, ordered from widest workspace
/// (smallest effective UI) to largest UI.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MonitorScaleStep {
    pub resolution: UVec2,
    pub dpi_percent: Option<u32>,
    /// Effective UI scale percentage relative to the monitor's original baseline (`100` = original).
    pub effective_scale_percent: u32,
}

fn backup_path(config_dir: &Path) -> PathBuf {
    config_dir.join(DISPLAY_BACKUP_FILE)
}

fn write_backups(config_dir: &Path, saved: &BTreeMap<String, SavedDisplayMode>) -> Result<()> {
    if saved.is_empty() {
        remove_backups(config_dir);
        return Ok(());
    }
    fs::create_dir_all(config_dir)?;
    let tmp = config_dir.join(format!("{DISPLAY_BACKUP_FILE}.tmp"));
    fs::write(&tmp, serde_json::to_string_pretty(saved)?)?;
    fs::rename(&tmp, backup_path(config_dir))?;
    Ok(())
}

fn read_backups(config_dir: &Path) -> BTreeMap<String, SavedDisplayMode> {
    let Ok(text) = fs::read_to_string(backup_path(config_dir)) else {
        return BTreeMap::new();
    };
    serde_json::from_str(&text).unwrap_or_default()
}

fn remove_backups(config_dir: &Path) {
    let _ = fs::remove_file(backup_path(config_dir));
}

fn window_backup_path(config_dir: &Path) -> PathBuf {
    config_dir.join(WINDOW_BACKUP_FILE)
}

fn write_window_backups(
    config_dir: &Path,
    saved: &HashMap<u64, SavedWindowRect>,
) -> Result<()> {
    if saved.is_empty() {
        remove_window_backups(config_dir);
        return Ok(());
    }
    fs::create_dir_all(config_dir)?;
    let tmp = config_dir.join(format!("{WINDOW_BACKUP_FILE}.tmp"));
    fs::write(&tmp, serde_json::to_string_pretty(saved)?)?;
    fs::rename(&tmp, window_backup_path(config_dir))?;
    Ok(())
}

fn read_window_backups(config_dir: &Path) -> HashMap<u64, SavedWindowRect> {
    let Ok(text) = fs::read_to_string(window_backup_path(config_dir)) else {
        return HashMap::new();
    };
    match serde_json::from_str(&text) {
        Ok(saved) => saved,
        Err(e) => {
            warn!("Failed to read overlay window backup: {e:#}");
            HashMap::new()
        }
    }
}

fn remove_window_backups(config_dir: &Path) {
    let _ = fs::remove_file(window_backup_path(config_dir));
}

/// Builds the unified display-scale ladder for a monitor, ordered from widest workspace
/// (smallest effective UI) to largest UI:
/// 1. Below baseline (`effective_scale_percent < 100`): combines `original_res` and higher
///    same-aspect resolutions across supported OS DPI steps so users get fine-grained steps
///    (e.g. 50% -> 63% -> 75% -> 88% -> 94% -> 100%), deduplicating rungs within 5% (preferring
///    lower resolution for lighter encoding load).
/// 2. Baseline `(original_res, original_dpi)` at `100%`.
/// 3. Above baseline (`effective_scale_percent > 100`): `original_res` across higher OS DPI steps.
pub fn build_monitor_scale_ladder(
    supported_resolutions: &[UVec2],
    original_res: UVec2,
    original_dpi: Option<u32>,
    supported_dpi_steps: &[u32],
    max_resolution: UVec2,
) -> Vec<MonitorScaleStep> {
    if original_res.x == 0 || original_res.y == 0 {
        return Vec::new();
    }
    let baseline_dpi = original_dpi.unwrap_or(100).max(1) as f64;

    let mut resolutions: Vec<UVec2> = supported_resolutions
        .iter()
        .copied()
        .filter(|r| same_aspect_ratio(*r, original_res))
        .filter(|r| r.x >= original_res.x && r.y >= original_res.y)
        .filter(|r| r.x <= max_resolution.x && r.y <= max_resolution.y)
        .collect();
    if !resolutions.contains(&original_res) {
        resolutions.push(original_res);
    }
    resolutions.sort_by_key(|r| (r.x, r.y));
    resolutions.dedup();

    let mut dpi_steps: Vec<Option<u32>> = if !supported_dpi_steps.is_empty() {
        let mut s = supported_dpi_steps.to_vec();
        if let Some(d) = original_dpi
            && !s.contains(&d)
        {
            s.push(d);
        }
        s.sort_unstable();
        s.dedup();
        s.into_iter().map(Some).collect()
    } else {
        vec![original_dpi]
    };
    dpi_steps.dedup();

    let baseline = MonitorScaleStep {
        resolution: original_res,
        dpi_percent: original_dpi,
        effective_scale_percent: 100,
    };

    let mut wider: Vec<MonitorScaleStep> = Vec::new();
    for &res in &resolutions {
        for &dpi in &dpi_steps {
            if res == original_res && dpi == original_dpi {
                continue;
            }
            let dpi_f = dpi.unwrap_or(100) as f64;
            let pct = (dpi_f * (original_res.x as f64 / res.x as f64) * (100.0 / baseline_dpi))
                .round()
                .max(1.0) as u32;
            if pct < 100 {
                wider.push(MonitorScaleStep {
                    resolution: res,
                    dpi_percent: dpi,
                    effective_scale_percent: pct,
                });
            }
        }
    }
    wider.sort_by_key(|s| (s.effective_scale_percent, s.resolution.x, s.dpi_percent));
    let mut filtered_wider: Vec<MonitorScaleStep> = Vec::new();
    for step in wider {
        if 100u32.saturating_sub(step.effective_scale_percent) < MONITOR_LADDER_MIN_GAP_PCT {
            continue;
        }
        if let Some(last) = filtered_wider.last_mut()
            && step
                .effective_scale_percent
                .saturating_sub(last.effective_scale_percent)
                < MONITOR_LADDER_MIN_GAP_PCT
        {
            if step.resolution.x < last.resolution.x {
                *last = step;
            }
            continue;
        }
        filtered_wider.push(step);
    }

    let mut ladder = filtered_wider;
    ladder.push(baseline);
    for &dpi in &dpi_steps {
        let Some(d) = dpi else {
            continue;
        };
        let pct = (d as f64 * 100.0 / baseline_dpi).round().max(1.0) as u32;
        if pct > 100 {
            ladder.push(MonitorScaleStep {
                resolution: original_res,
                dpi_percent: Some(d),
                effective_scale_percent: pct,
            });
        }
    }
    ladder
}

/// Finds the index in `ladder` closest to the monitor's current `(resolution, dpi_percent)`.
pub fn locate_in_ladder(
    ladder: &[MonitorScaleStep],
    current_res: UVec2,
    current_dpi: Option<u32>,
) -> Option<usize> {
    if ladder.is_empty() {
        return None;
    }
    if let Some(idx) = ladder
        .iter()
        .position(|s| s.resolution == current_res && s.dpi_percent == current_dpi)
    {
        return Some(idx);
    }
    // Fallback: match by resolution first, then closest DPI.
    if let Some((idx, _)) = ladder
        .iter()
        .enumerate()
        .filter(|(_, s)| s.resolution == current_res)
        .min_by_key(|(_, s)| {
            s.dpi_percent
                .unwrap_or(100)
                .abs_diff(current_dpi.unwrap_or(100))
        })
    {
        return Some(idx);
    }
    // Otherwise pick the step with the closest effective resolution width.
    ladder
        .iter()
        .enumerate()
        .min_by_key(|(_, s)| s.resolution.x.abs_diff(current_res.x))
        .map(|(i, _)| i)
}

/// Computes the next target window size (aspect-ratio preserving) for a scale step.
/// - `Decrease` (wider workspace / smaller UI) enlarges the window up to `max_size`.
/// - `Increase` (larger UI) shrinks the window down to the minimum bounds.
/// Snaps cleanly to `original` when stepping across it.
pub fn next_window_size(
    current: UVec2,
    original: UVec2,
    max_size: UVec2,
    direction: ScaleStepDirection,
) -> Option<UVec2> {
    if current.x == 0 || current.y == 0 || original.x == 0 || original.y == 0 {
        return None;
    }
    let aspect = original.y as f64 / original.x as f64;
    let max_w = max_size
        .x
        .min(((max_size.y as f64) / aspect).floor() as u32)
        .max(original.x.min(max_size.x));
    let min_w = WINDOW_MIN_WIDTH
        .max(((WINDOW_MIN_HEIGHT as f64) / aspect).ceil() as u32)
        .min(original.x);

    let raw_w = match direction {
        ScaleStepDirection::Decrease => (current.x as f64 * WINDOW_STEP_FACTOR).round() as u32,
        ScaleStepDirection::Increase => (current.x as f64 / WINDOW_STEP_FACTOR).round() as u32,
    };

    // Snap to original when stepping back across it (or reaching the work-area cap for a
    // formerly maximized window whose DWM frame slightly exceeded the work area).
    let snapped_to_orig = match direction {
        ScaleStepDirection::Decrease
            if current.x < original.x && (raw_w >= original.x || raw_w >= max_w) =>
        {
            true
        }
        ScaleStepDirection::Increase if current.x > original.x && raw_w <= original.x => true,
        _ => false,
    };
    if snapped_to_orig {
        return Some(original);
    }

    let target_w = raw_w.clamp(min_w, max_w);
    let target_h = (target_w as f64 * aspect).round().max(1.0) as u32;
    let valid_direction = match direction {
        ScaleStepDirection::Decrease => target_w > current.x,
        ScaleStepDirection::Increase => target_w < current.x,
    };
    valid_direction.then_some(UVec2::new(target_w, target_h))
}

/// Returns the unique `(width, height)` resolutions supported by `device_name`.
pub fn monitor_supported_resolutions(device_name: &str) -> Vec<UVec2> {
    let Ok(current) = platform::query_monitor_mode(device_name) else {
        return Vec::new();
    };
    let Ok(modes) = platform::enumerate_modes(device_name) else {
        return Vec::new();
    };
    let mut unique: Vec<UVec2> = modes
        .into_iter()
        .filter(|&(_, _, _, bpp)| bpp >= current.bits_per_pel.min(32))
        .map(|(w, h, _, _)| UVec2::new(w, h))
        .collect();
    unique.sort_by_key(|r| (r.x, r.y));
    unique.dedup();
    unique
}

/// Whether a monitor has higher same-aspect resolutions available (used by Dashboard hints).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HigherResolutionAvailability {
    Available,
    BlockedByAtlasLimit(UVec2),
    NoHigherMode,
}

pub fn classify_higher_resolution(
    supported: &[UVec2],
    baseline: UVec2,
    max_resolution: UVec2,
) -> HigherResolutionAvailability {
    let has_within_atlas = supported.iter().copied().any(|r| {
        same_aspect_ratio(r, baseline)
            && r.x > baseline.x
            && r.y > baseline.y
            && r.x <= max_resolution.x
            && r.y <= max_resolution.y
    });
    if has_within_atlas {
        return HigherResolutionAvailability::Available;
    }
    let smallest_above = supported
        .iter()
        .copied()
        .filter(|r| same_aspect_ratio(*r, baseline) && r.x > baseline.x && r.y > baseline.y)
        .min_by_key(|r| (r.x, r.y));
    match smallest_above {
        Some(smallest) => HigherResolutionAvailability::BlockedByAtlasLimit(smallest),
        None => HigherResolutionAvailability::NoHigherMode,
    }
}

/// Live per-monitor display summary for the Dashboard UI.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MonitorDisplayStatus {
    pub device_name: String,
    pub display_index: u32,
    pub is_primary: bool,
    pub current_resolution: UVec2,
    pub original_resolution: UVec2,
    pub dpi_percent: Option<u32>,
    pub availability: HigherResolutionAvailability,
}

impl MonitorDisplayStatus {
    /// Current width ratio relative to the monitor's original (baseline) resolution.
    pub fn scale_factor(&self) -> f32 {
        if self.original_resolution.x == 0 {
            1.0
        } else {
            self.current_resolution.x as f32 / self.original_resolution.x as f32
        }
    }
}

/// Enumerates all active Windows monitors with their current/baseline resolutions, DPI scale,
/// and higher-resolution availability.
pub fn enumerate_monitor_display_statuses(
    config_dir: &Path,
    max_resolution: UVec2,
) -> Vec<MonitorDisplayStatus> {
    let backups = read_backups(config_dir);
    let Ok(devices) = platform::enumerate_active_monitors() else {
        return Vec::new();
    };
    devices
        .into_iter()
        .enumerate()
        .filter_map(|(idx, (device_name, is_primary))| {
            let cur = platform::query_monitor_mode(&device_name).ok()?;
            let current_resolution = UVec2::new(cur.width, cur.height);
            let original_resolution = backups
                .get(&device_name)
                .map(|orig| UVec2::new(orig.width, orig.height))
                .unwrap_or(current_resolution);
            let supported = monitor_supported_resolutions(&device_name);
            let availability =
                classify_higher_resolution(&supported, original_resolution, max_resolution);
            Some(MonitorDisplayStatus {
                device_name,
                display_index: idx as u32,
                is_primary,
                current_resolution,
                original_resolution,
                dpi_percent: cur.dpi_percent,
                availability,
            })
        })
        .collect()
}

/// Opens the NVIDIA Control Panel so users can enable DSR / DLDSR resolutions.
pub fn open_nvidia_control_panel() -> Result<()> {
    platform::open_nvidia_control_panel()
}

/// Picks the best supported display mode matching `target` resolution, preferring the refresh rate
/// closest to `preferred_hz` (ties broken by higher refresh rate).
pub fn pick_best_mode(
    candidates: &[(u32, u32, u32, u32)], // (width, height, refresh_hz, bits_per_pel)
    target: UVec2,
    preferred_hz: u32,
    preferred_bpp: u32,
) -> Option<(u32, u32, u32, u32)> {
    candidates
        .iter()
        .copied()
        .filter(|&(w, h, _, bpp)| w == target.x && h == target.y && bpp >= preferred_bpp.min(32))
        .min_by_key(|&(_, _, hz, _)| {
            let diff = hz.abs_diff(preferred_hz);
            (diff, std::cmp::Reverse(hz))
        })
}

/// Returns the desktop rectangle of a window, used both for display-scale control and for mapping
/// overlay pointer coordinates back to the desktop.
pub fn window_rect(hwnd_raw: u64) -> Option<(i32, i32, u32, u32)> {
    platform::query_window_rect(hwnd_raw)
}

/// Manages temporary per-monitor resolution/DPI scaling and per-window resizing with crash-safe
/// monitor backup persistence and automatic restoration on drop.
pub struct DisplayModeController {
    config_dir: PathBuf,
    saved_originals: BTreeMap<String, SavedDisplayMode>,
    saved_windows: HashMap<u64, SavedWindowRect>,
}

impl DisplayModeController {
    pub fn new(config_dir: PathBuf) -> Self {
        let mut ctrl = Self {
            saved_originals: read_backups(&config_dir),
            saved_windows: read_window_backups(&config_dir),
            config_dir,
        };
        ctrl.recover_stale_backups();
        ctrl
    }

    fn recover_stale_backups(&mut self) {
        let devices: Vec<String> = self.saved_originals.keys().cloned().collect();
        for device in devices {
            match self.restore_monitor(&device) {
                Ok(true) => info!("Restored display {device} from crash backup"),
                Ok(false) => {}
                Err(e) => warn!("Failed to restore stale display mode backup for {device}: {e:#}"),
            }
        }

        let hwnds: Vec<u64> = self.saved_windows.keys().copied().collect();
        for hwnd in hwnds {
            let Some(saved) = self.saved_windows.get(&hwnd) else {
                continue;
            };
            let title_matches =
                platform::window_title(hwnd).is_some_and(|title| title == saved.title);
            if !title_matches {
                warn!(
                    "Dropping stale window backup for 0x{hwnd:X}: the HWND now belongs to a different window"
                );
                let mut updated = self.saved_windows.clone();
                updated.remove(&hwnd);
                if let Err(e) = write_window_backups(&self.config_dir, &updated) {
                    warn!("Failed to persist window backup cleanup: {e:#}");
                }
                self.saved_windows = updated;
                continue;
            }
            match self.restore_window(hwnd) {
                Ok(true) => info!("Restored window 0x{hwnd:X} from crash backup"),
                Ok(false) => {}
                Err(e) => warn!("Failed to restore stale window backup for 0x{hwnd:X}: {e:#}"),
            }
        }
    }

    fn monitor_ladder(
        &self,
        device_name: &str,
        max_resolution: UVec2,
    ) -> Option<(Vec<MonitorScaleStep>, SavedDisplayMode, SavedDisplayMode)> {
        let current = platform::query_monitor_mode(device_name).ok()?;
        let original = self
            .saved_originals
            .get(device_name)
            .cloned()
            .unwrap_or_else(|| current.clone());
        let supported = monitor_supported_resolutions(device_name);
        let dpi_steps = platform::supported_dpi_steps(device_name);
        let ladder = build_monitor_scale_ladder(
            &supported,
            UVec2::new(original.width, original.height),
            original.dpi_percent,
            &dpi_steps,
            max_resolution,
        );
        Some((ladder, current, original))
    }

    /// Computes [`SourceScaleState`] for a monitor.
    pub fn monitor_scale_state(
        &self,
        device_name: &str,
        max_resolution: UVec2,
    ) -> Option<SourceScaleState> {
        let (ladder, current, original) = self.monitor_ladder(device_name, max_resolution)?;
        if ladder.len() <= 1 && !self.saved_originals.contains_key(device_name) {
            return None;
        }
        let cur_res = UVec2::new(current.width, current.height);
        let orig_res = UVec2::new(original.width, original.height);
        let idx = locate_in_ladder(&ladder, cur_res, current.dpi_percent)?;
        let is_modified = cur_res != orig_res || current.dpi_percent != original.dpi_percent;
        Some(SourceScaleState {
            scale_percent: ladder[idx].effective_scale_percent,
            can_decrease: idx > 0,
            can_increase: idx + 1 < ladder.len(),
            is_modified,
        })
    }

    /// Applies an explicit `(resolution, dpi_percent)` target to `device_name`.
    /// Returns `Ok(true)` if either resolution or DPI changed.
    pub fn apply_monitor_scale(
        &mut self,
        device_name: &str,
        target_res: UVec2,
        target_dpi: Option<u32>,
    ) -> Result<bool> {
        if target_res.x < 640 || target_res.y < 480 {
            bail!("Invalid resolution {}x{}", target_res.x, target_res.y);
        }
        let current = platform::query_monitor_mode(device_name)?;
        let original = self
            .saved_originals
            .get(device_name)
            .cloned()
            .unwrap_or_else(|| current.clone());

        let orig_res = UVec2::new(original.width, original.height);
        let target_is_original = target_res == orig_res
            && (target_dpi.is_none() || target_dpi == original.dpi_percent);
        if target_is_original {
            return self.restore_monitor(device_name);
        }

        let res_changed = current.width != target_res.x || current.height != target_res.y;
        let dpi_changed = target_dpi.is_some() && target_dpi != current.dpi_percent;
        if !res_changed && !dpi_changed {
            return Ok(false);
        }

        let newly_saved = !self.saved_originals.contains_key(device_name);
        if newly_saved {
            self.saved_originals
                .insert(device_name.to_owned(), original.clone());
            write_backups(&self.config_dir, &self.saved_originals)?;
        }

        if res_changed {
            let supported = platform::enumerate_modes(device_name)?;
            let (w, h, hz, bpp) = pick_best_mode(
                &supported,
                target_res,
                original.refresh_hz,
                original.bits_per_pel,
            )
            .ok_or_else(|| {
                anyhow!(
                    "Monitor {} does not support {}x{}",
                    device_name,
                    target_res.x,
                    target_res.y
                )
            })?;
            let next_mode = SavedDisplayMode {
                device_name: device_name.to_owned(),
                width: w,
                height: h,
                refresh_hz: hz,
                bits_per_pel: bpp,
                dpi_percent: target_dpi,
            };
            if let Err(e) = platform::apply_mode(&next_mode) {
                if newly_saved {
                    self.saved_originals.remove(device_name);
                    let _ = write_backups(&self.config_dir, &self.saved_originals);
                }
                return Err(e);
            }
        }

        if let Some(dpi) = target_dpi
            && let Err(e) = platform::set_dpi_percent(device_name, dpi)
        {
            if !res_changed && newly_saved {
                self.saved_originals.remove(device_name);
                let _ = write_backups(&self.config_dir, &self.saved_originals);
            }
            return Err(anyhow!(
                "Setting DPI scaling ({dpi}%) for {device_name} failed: {e:#}"
            ));
        }

        info!(
            "Updated display {} to {}x{} (DPI {:?})",
            device_name, target_res.x, target_res.y, target_dpi
        );
        Ok(true)
    }

    /// Steps a monitor one rung along its unified display-scale ladder.
    /// Returns `Ok(Some((applied_scale, is_original)))` when changed.
    pub fn step_monitor(
        &mut self,
        device_name: &str,
        direction: ScaleStepDirection,
        max_resolution: UVec2,
    ) -> Result<Option<(SavedMonitorScale, bool)>> {
        let Some((ladder, current, original)) = self.monitor_ladder(device_name, max_resolution)
        else {
            return Ok(None);
        };
        let cur_res = UVec2::new(current.width, current.height);
        let Some(idx) = locate_in_ladder(&ladder, cur_res, current.dpi_percent) else {
            return Ok(None);
        };
        let next_idx = match direction {
            ScaleStepDirection::Decrease => idx.checked_sub(1),
            ScaleStepDirection::Increase => (idx + 1 < ladder.len()).then_some(idx + 1),
        };
        let Some(next_idx) = next_idx else {
            return Ok(None);
        };
        let step = ladder[next_idx];
        let changed = self.apply_monitor_scale(device_name, step.resolution, step.dpi_percent)?;
        if !changed {
            return Ok(None);
        }
        let orig_res = UVec2::new(original.width, original.height);
        let is_original = step.resolution == orig_res && step.dpi_percent == original.dpi_percent;
        Ok(Some((
            SavedMonitorScale {
                resolution: step.resolution,
                dpi_percent: step.dpi_percent,
            },
            is_original,
        )))
    }

    /// Re-applies a saved monitor scale when a headset connects, skipping modes no longer offered.
    pub fn apply_saved_scale(
        &mut self,
        device_name: &str,
        saved: SavedMonitorScale,
    ) -> Result<bool> {
        let current = platform::query_monitor_mode(device_name)?;
        let cur_res = UVec2::new(current.width, current.height);
        if saved.resolution != cur_res {
            let supported = monitor_supported_resolutions(device_name);
            if !supported.contains(&saved.resolution) {
                return Ok(false);
            }
        }
        self.apply_monitor_scale(device_name, saved.resolution, saved.dpi_percent)
    }

    /// Restores a single monitor's original display mode and DPI scaling.
    pub fn restore_monitor(&mut self, device_name: &str) -> Result<bool> {
        let Some(original) = self.saved_originals.get(device_name).cloned() else {
            return Ok(false);
        };
        let current = platform::query_monitor_mode(device_name).ok();
        if current
            .as_ref()
            .is_none_or(|c| c.width != original.width || c.height != original.height)
        {
            platform::apply_mode(&original)?;
        }
        if let Some(dpi) = original.dpi_percent
        {
            platform::set_dpi_percent(&original.device_name, dpi)?;
        }
        let mut updated = self.saved_originals.clone();
        updated.remove(device_name);
        write_backups(&self.config_dir, &updated)?;
        self.saved_originals = updated;
        info!(
            "Restored display {} to {}x{}@{}Hz (DPI {:?})",
            original.device_name,
            original.width,
            original.height,
            original.refresh_hz,
            original.dpi_percent
        );
        Ok(true)
    }

    /// Computes [`SourceScaleState`] for a capturable window (returns `None` for non-resizable windows).
    pub fn window_scale_state(
        &self,
        hwnd: u64,
        max_resolution: UVec2,
    ) -> Option<SourceScaleState> {
        if !platform::is_window_resizable(hwnd) {
            return None;
        }
        let (_, _, cur_w, cur_h) = platform::query_window_rect(hwnd)?;
        let cur = UVec2::new(cur_w, cur_h);
        let orig = self
            .saved_windows
            .get(&hwnd)
            .map(|s| UVec2::new(s.width, s.height))
            .unwrap_or(cur);
        let max_size = platform::window_max_size(hwnd, max_resolution);
        let is_maximized = platform::is_window_maximized(hwnd);
        let can_decrease = !is_maximized
            && next_window_size(cur, orig, max_size, ScaleStepDirection::Decrease).is_some();
        let can_increase =
            next_window_size(cur, orig, max_size, ScaleStepDirection::Increase).is_some();
        let is_modified = self.saved_windows.contains_key(&hwnd) && cur != orig;
        let scale_percent = if cur.x > 0 {
            (orig.x as f64 / cur.x as f64 * 100.0).round().max(1.0) as u32
        } else {
            100
        };
        Some(SourceScaleState {
            scale_percent,
            can_decrease,
            can_increase,
            is_modified,
        })
    }

    /// Resizes a window one step wider (`Decrease`) or larger (`Increase`).
    pub fn step_window(
        &mut self,
        hwnd: u64,
        direction: ScaleStepDirection,
        max_resolution: UVec2,
    ) -> Result<bool> {
        if !platform::is_window_resizable(hwnd) {
            return Ok(false);
        }
        let Some((left, top, cur_w, cur_h)) = platform::query_window_rect(hwnd) else {
            bail!("Window 0x{hwnd:X} is no longer valid");
        };
        let cur = UVec2::new(cur_w, cur_h);
        let orig = self
            .saved_windows
            .get(&hwnd)
            .map(|s| UVec2::new(s.width, s.height))
            .unwrap_or(cur);
        if direction == ScaleStepDirection::Decrease && platform::is_window_maximized(hwnd) {
            return Ok(false);
        }
        let max_size = platform::window_max_size(hwnd, max_resolution);
        let Some(target) = next_window_size(cur, orig, max_size, direction) else {
            return Ok(false);
        };
        if target == orig && self.saved_windows.contains_key(&hwnd) {
            return self.restore_window(hwnd);
        }
        let newly_saved = !self.saved_windows.contains_key(&hwnd);
        if newly_saved {
            self.saved_windows.insert(
                hwnd,
                SavedWindowRect {
                left,
                top,
                width: cur_w,
                height: cur_h,
                was_maximized: platform::is_window_maximized(hwnd),
                    title: platform::window_title(hwnd).unwrap_or_default(),
                },
            );
            if let Err(e) = write_window_backups(&self.config_dir, &self.saved_windows) {
                self.saved_windows.remove(&hwnd);
                return Err(e);
            }
        }
        if let Err(e) = platform::resize_window(hwnd, target) {
            if newly_saved {
                self.saved_windows.remove(&hwnd);
                let _ = write_window_backups(&self.config_dir, &self.saved_windows);
            }
            return Err(e);
        }
        info!(
            "Resized window 0x{hwnd:X} from {}x{} to {}x{}",
            cur.x, cur.y, target.x, target.y
        );
        Ok(true)
    }

    /// Restores a window to its original position, size, and maximized state.
    pub fn restore_window(&mut self, hwnd: u64) -> Result<bool> {
        let Some(orig) = self.saved_windows.get(&hwnd).cloned() else {
            return Ok(false);
        };
        platform::restore_window_rect(hwnd, orig.left, orig.top, orig.width, orig.height, orig.was_maximized)?;
        let mut updated = self.saved_windows.clone();
        updated.remove(&hwnd);
        write_window_backups(&self.config_dir, &updated)?;
        self.saved_windows = updated;
        info!(
            "Restored window 0x{hwnd:X} to {}x{}",
            orig.width, orig.height
        );
        Ok(true)
    }

    /// Restores all modified monitors and windows to their original state.
    pub fn restore_all(&mut self) -> Result<bool> {
        let devices: Vec<String> = self.saved_originals.keys().cloned().collect();
        let mut any_restored = false;
        let mut last_err = None;
        for device in devices {
            match self.restore_monitor(&device) {
                Ok(true) => any_restored = true,
                Ok(false) => {}
                Err(e) => last_err = Some(e),
            }
        }
        let hwnds: Vec<u64> = self.saved_windows.keys().copied().collect();
        for hwnd in hwnds {
            match self.restore_window(hwnd) {
                Ok(true) => any_restored = true,
                Ok(false) => {}
                Err(e) => {
                    warn!("Failed to restore window 0x{hwnd:X}: {e:#}");
                    last_err = Some(e);
                }
            }
        }
        if let Some(e) = last_err {
            return Err(e);
        }
        Ok(any_restored)
    }
}

impl Drop for DisplayModeController {
    fn drop(&mut self) {
        if let Err(e) = self.restore_all() {
            warn!("Failed to restore display settings on exit: {e:#}");
        }
    }
}

#[cfg(windows)]
mod platform {
    use super::{SavedDisplayMode, WINDOWS_DPI_SCALES};
    use alvr_common::{
        anyhow::{Result, anyhow, bail},
        glam::UVec2,
    };
    use windows::{
        Win32::{
            Devices::Display::{
                DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME, DISPLAYCONFIG_DEVICE_INFO_HEADER,
                DISPLAYCONFIG_DEVICE_INFO_TYPE, DISPLAYCONFIG_MODE_INFO, DISPLAYCONFIG_PATH_INFO,
                DISPLAYCONFIG_SOURCE_DEVICE_NAME, DisplayConfigGetDeviceInfo,
                DisplayConfigSetDeviceInfo, GetDisplayConfigBufferSizes, QDC_ONLY_ACTIVE_PATHS,
                QueryDisplayConfig,
            },
            Foundation::{ERROR_SUCCESS, HWND, LUID, RECT},
            Graphics::Gdi::{
                CDS_FULLSCREEN, ChangeDisplaySettingsExW, DEVMODEW, DISP_CHANGE_SUCCESSFUL,
                DISPLAY_DEVICE_ACTIVE, DISPLAY_DEVICE_PRIMARY_DEVICE, DISPLAY_DEVICEW,
                DM_BITSPERPEL, DM_DISPLAYFREQUENCY, DM_PELSHEIGHT, DM_PELSWIDTH,
                ENUM_CURRENT_SETTINGS, ENUM_DISPLAY_SETTINGS_MODE, EnumDisplayDevicesW,
                EnumDisplaySettingsW, GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO,
                MonitorFromWindow, RDW_ALLCHILDREN, RDW_INVALIDATE, RDW_UPDATENOW, RedrawWindow,
            },
            UI::WindowsAndMessaging::{
                GWL_STYLE, GetWindowLongW, GetWindowRect, GetWindowTextLengthW, GetWindowTextW,
                IsWindow, IsZoomed, SW_MAXIMIZE, SW_RESTORE, SWP_FRAMECHANGED, SWP_NOACTIVATE,
                SWP_NOZORDER, SetWindowPos, ShowWindow, WS_THICKFRAME,
            },
        },
        core::PCWSTR,
    };

    const DISPLAYCONFIG_DEVICE_INFO_GET_DPI_SCALE: i32 = -3;
    const DISPLAYCONFIG_DEVICE_INFO_SET_DPI_SCALE: i32 = -4;

    #[repr(C)]
    struct DisplayConfigSourceDpiScaleGet {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER,
        min_scale_rel: i32,
        cur_scale_rel: i32,
        max_scale_rel: i32,
    }

    #[repr(C)]
    struct DisplayConfigSourceDpiScaleSet {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER,
        scale_rel: i32,
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn from_wide_null(buf: &[u16]) -> String {
        let len = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
        String::from_utf16_lossy(&buf[..len])
    }

    pub fn enumerate_active_monitors() -> Result<Vec<(String, bool)>> {
        let mut out = Vec::new();
        let mut idx = 0u32;
        loop {
            let mut dd = DISPLAY_DEVICEW {
                cb: std::mem::size_of::<DISPLAY_DEVICEW>() as u32,
                ..Default::default()
            };
            if !unsafe { EnumDisplayDevicesW(None, idx, &mut dd, 0) }.as_bool() {
                break;
            }
            if (dd.StateFlags & DISPLAY_DEVICE_ACTIVE).0 != 0 {
                let name = from_wide_null(&dd.DeviceName);
                let is_primary = (dd.StateFlags & DISPLAY_DEVICE_PRIMARY_DEVICE).0 != 0;
                out.push((name, is_primary));
            }
            idx += 1;
        }
        out.sort_by_key(|(name, is_primary)| (!*is_primary, name.clone()));
        Ok(out)
    }

    fn find_display_config_source(device_name: &str) -> Result<(LUID, u32)> {
        let mut path_count = 0u32;
        let mut mode_count = 0u32;
        let err = unsafe {
            GetDisplayConfigBufferSizes(QDC_ONLY_ACTIVE_PATHS, &mut path_count, &mut mode_count)
        };
        if err != ERROR_SUCCESS {
            bail!("GetDisplayConfigBufferSizes failed with error {}", err.0);
        }
        let mut paths = vec![DISPLAYCONFIG_PATH_INFO::default(); path_count as usize];
        let mut modes = vec![DISPLAYCONFIG_MODE_INFO::default(); mode_count as usize];
        let err = unsafe {
            QueryDisplayConfig(
                QDC_ONLY_ACTIVE_PATHS,
                &mut path_count,
                paths.as_mut_ptr(),
                &mut mode_count,
                modes.as_mut_ptr(),
                None,
            )
        };
        if err != ERROR_SUCCESS {
            bail!("QueryDisplayConfig failed with error {}", err.0);
        }
        paths.truncate(path_count as usize);

        for path in &paths {
            let mut src_name = DISPLAYCONFIG_SOURCE_DEVICE_NAME {
                header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                    r#type: DISPLAYCONFIG_DEVICE_INFO_GET_SOURCE_NAME,
                    size: std::mem::size_of::<DISPLAYCONFIG_SOURCE_DEVICE_NAME>() as u32,
                    adapterId: path.sourceInfo.adapterId,
                    id: path.sourceInfo.id,
                },
                ..Default::default()
            };
            let status = unsafe {
                DisplayConfigGetDeviceInfo(
                    &mut src_name.header as *mut DISPLAYCONFIG_DEVICE_INFO_HEADER,
                )
            };
            if status == 0 && from_wide_null(&src_name.viewGdiDeviceName) == device_name {
                return Ok((path.sourceInfo.adapterId, path.sourceInfo.id));
            }
        }
        bail!("DisplayConfig source not found for {device_name}")
    }

    fn query_dpi_scale_info(device_name: &str) -> Result<(LUID, u32, i32, i32, i32)> {
        let (adapter_id, source_id) = find_display_config_source(device_name)?;
        let mut info = DisplayConfigSourceDpiScaleGet {
            header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                r#type: DISPLAYCONFIG_DEVICE_INFO_TYPE(DISPLAYCONFIG_DEVICE_INFO_GET_DPI_SCALE),
                size: std::mem::size_of::<DisplayConfigSourceDpiScaleGet>() as u32,
                adapterId: adapter_id,
                id: source_id,
            },
            min_scale_rel: 0,
            cur_scale_rel: 0,
            max_scale_rel: 0,
        };
        let status = unsafe {
            DisplayConfigGetDeviceInfo(&mut info.header as *mut DISPLAYCONFIG_DEVICE_INFO_HEADER)
        };
        if status != 0 {
            bail!("DisplayConfigGetDeviceInfo(GET_DPI_SCALE) failed with code {status}");
        }
        Ok((
            adapter_id,
            source_id,
            info.min_scale_rel,
            info.cur_scale_rel,
            info.max_scale_rel,
        ))
    }

    pub fn query_dpi_percent(device_name: &str) -> Option<u32> {
        let (_, _, min_rel, cur_rel, _) = query_dpi_scale_info(device_name).ok()?;
        let rec_idx = -min_rel;
        let idx = (rec_idx + cur_rel).clamp(0, WINDOWS_DPI_SCALES.len() as i32 - 1) as usize;
        Some(WINDOWS_DPI_SCALES[idx])
    }

    pub fn supported_dpi_steps(device_name: &str) -> Vec<u32> {
        let Ok((_, _, min_rel, _, max_rel)) = query_dpi_scale_info(device_name) else {
            return Vec::new();
        };
        let rec_idx = -min_rel;
        let max_idx = (rec_idx + max_rel).clamp(0, WINDOWS_DPI_SCALES.len() as i32 - 1) as usize;
        WINDOWS_DPI_SCALES[..=max_idx].to_vec()
    }

    pub fn set_dpi_percent(device_name: &str, percent: u32) -> Result<()> {
        let (adapter_id, source_id, min_rel, _, max_rel) = query_dpi_scale_info(device_name)?;
        let rec_idx = -min_rel;
        let max_idx = (rec_idx + max_rel).clamp(0, WINDOWS_DPI_SCALES.len() as i32 - 1) as usize;
        let target_idx = WINDOWS_DPI_SCALES[..=max_idx]
            .iter()
            .enumerate()
            .min_by_key(|&(_, &p)| p.abs_diff(percent))
            .map(|(i, _)| i as i32)
            .unwrap_or(rec_idx);
        let scale_rel = target_idx - rec_idx;
        let set_req = DisplayConfigSourceDpiScaleSet {
            header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
                r#type: DISPLAYCONFIG_DEVICE_INFO_TYPE(DISPLAYCONFIG_DEVICE_INFO_SET_DPI_SCALE),
                size: std::mem::size_of::<DisplayConfigSourceDpiScaleSet>() as u32,
                adapterId: adapter_id,
                id: source_id,
            },
            scale_rel,
        };
        let status = unsafe {
            DisplayConfigSetDeviceInfo(
                &set_req.header as *const DISPLAYCONFIG_DEVICE_INFO_HEADER,
            )
        };
        if status != 0 {
            bail!(
                "DisplayConfigSetDeviceInfo(SET_DPI_SCALE -> {percent}%) failed with code {status}"
            );
        }
        Ok(())
    }

    pub fn query_monitor_mode(device_name: &str) -> Result<SavedDisplayMode> {
        let wide = to_wide_null(device_name);
        let mut dm = DEVMODEW {
            dmSize: std::mem::size_of::<DEVMODEW>() as u16,
            ..Default::default()
        };
        if !unsafe { EnumDisplaySettingsW(PCWSTR(wide.as_ptr()), ENUM_CURRENT_SETTINGS, &mut dm) }
            .as_bool()
        {
            return Err(anyhow!(
                "EnumDisplaySettingsW(ENUM_CURRENT_SETTINGS) failed for {device_name}"
            ));
        }
        Ok(SavedDisplayMode {
            device_name: device_name.to_owned(),
            width: dm.dmPelsWidth,
            height: dm.dmPelsHeight,
            refresh_hz: dm.dmDisplayFrequency,
            bits_per_pel: dm.dmBitsPerPel,
            dpi_percent: query_dpi_percent(device_name),
        })
    }

    pub fn enumerate_modes(device_name: &str) -> Result<Vec<(u32, u32, u32, u32)>> {
        let wide = to_wide_null(device_name);
        let mut modes = Vec::new();
        let mut idx = 0u32;
        loop {
            let mut dm = DEVMODEW {
                dmSize: std::mem::size_of::<DEVMODEW>() as u16,
                ..Default::default()
            };
            if !unsafe {
                EnumDisplaySettingsW(
                    PCWSTR(wide.as_ptr()),
                    ENUM_DISPLAY_SETTINGS_MODE(idx),
                    &mut dm,
                )
            }
            .as_bool()
            {
                break;
            }
            modes.push((
                dm.dmPelsWidth,
                dm.dmPelsHeight,
                dm.dmDisplayFrequency,
                dm.dmBitsPerPel,
            ));
            idx += 1;
        }
        Ok(modes)
    }

    pub fn open_nvidia_control_panel() -> Result<()> {
        use alvr_common::anyhow::Context;
        use std::{os::windows::process::CommandExt, path::PathBuf, process::Command};
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        const STORE_APP_ID: &str = r"shell:AppsFolder\NVIDIACorp.NVIDIAControlPanel_56jybvy8sckqj!NVIDIACorp.NVIDIAControlPanel";
        const STORE_PAGE: &str = "ms-windows-store://pdp/?ProductId=9NF8H0H7WMLT";

        let legacy = std::env::var_os("ProgramFiles")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(r"C:\Program Files"))
            .join(r"NVIDIA Corporation\Control Panel Client\nvcplui.exe");
        if legacy.is_file() {
            Command::new(&legacy)
                .spawn()
                .context("Failed to launch NVIDIA Control Panel")?;
            return Ok(());
        }

        let store_installed = Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "if (Get-AppxPackage NVIDIACorp.NVIDIAControlPanel) { exit 0 } else { exit 1 }",
            ])
            .creation_flags(CREATE_NO_WINDOW)
            .status()
            .is_ok_and(|s| s.success());
        if store_installed {
            Command::new("explorer.exe")
                .arg(STORE_APP_ID)
                .spawn()
                .context("Failed to launch NVIDIA Control Panel")?;
            return Ok(());
        }

        let _ = Command::new("explorer.exe").arg(STORE_PAGE).spawn();
        bail!("NVIDIA Control Panel is not installed; opened its Microsoft Store page.")
    }

    pub fn apply_mode(mode: &SavedDisplayMode) -> Result<()> {
        let wide = to_wide_null(&mode.device_name);
        let mut dm = DEVMODEW {
            dmSize: std::mem::size_of::<DEVMODEW>() as u16,
            dmPelsWidth: mode.width,
            dmPelsHeight: mode.height,
            dmDisplayFrequency: mode.refresh_hz,
            dmBitsPerPel: mode.bits_per_pel,
            dmFields: DM_PELSWIDTH | DM_PELSHEIGHT | DM_DISPLAYFREQUENCY | DM_BITSPERPEL,
            ..Default::default()
        };
        let status = unsafe {
            ChangeDisplaySettingsExW(
                PCWSTR(wide.as_ptr()),
                Some(&mut dm),
                None,
                CDS_FULLSCREEN,
                None,
            )
        };
        if status != DISP_CHANGE_SUCCESSFUL {
            bail!(
                "ChangeDisplaySettingsExW({} -> {}x{}@{}Hz) failed with code {}",
                mode.device_name,
                mode.width,
                mode.height,
                mode.refresh_hz,
                status.0
            );
        }
        Ok(())
    }

    pub fn is_window_resizable(hwnd_raw: u64) -> bool {
        let hwnd = HWND(hwnd_raw as usize as *mut _);
        if !unsafe { IsWindow(Some(hwnd)).as_bool() } {
            return false;
        }
        let style = unsafe { GetWindowLongW(hwnd, GWL_STYLE) } as u32;
        (style & WS_THICKFRAME.0) != 0
    }

    pub fn is_window_maximized(hwnd_raw: u64) -> bool {
        let hwnd = HWND(hwnd_raw as usize as *mut _);
        unsafe { IsZoomed(hwnd).as_bool() }
    }

    pub fn window_title(hwnd_raw: u64) -> Option<String> {
        let hwnd = HWND(hwnd_raw as usize as *mut _);
        if !unsafe { IsWindow(Some(hwnd)).as_bool() } {
            return None;
        }
        let len = unsafe { GetWindowTextLengthW(hwnd) };
        if len <= 0 {
            return None;
        }
        let mut buf = vec![0u16; (len + 1) as usize];
        let written = unsafe { GetWindowTextW(hwnd, &mut buf) };
        if written <= 0 {
            return None;
        }
        Some(String::from_utf16_lossy(&buf[..written as usize]))
    }

    pub fn query_window_rect(hwnd_raw: u64) -> Option<(i32, i32, u32, u32)> {
        let hwnd = HWND(hwnd_raw as usize as *mut _);
        let mut rect = RECT::default();
        unsafe { GetWindowRect(hwnd, &mut rect) }.ok()?;
        let w = (rect.right - rect.left).max(0) as u32;
        let h = (rect.bottom - rect.top).max(0) as u32;
        if w == 0 || h == 0 {
            return None;
        }
        Some((rect.left, rect.top, w, h))
    }

    fn window_monitor_work_rect(hwnd: HWND) -> Option<RECT> {
        let hmon = unsafe { MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST) };
        if hmon.is_invalid() {
            return None;
        }
        let mut mi = MONITORINFO {
            cbSize: std::mem::size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if !unsafe { GetMonitorInfoW(hmon, &mut mi) }.as_bool() {
            return None;
        }
        Some(mi.rcWork)
    }

    pub fn window_max_size(hwnd_raw: u64, max_resolution: UVec2) -> UVec2 {
        let hwnd = HWND(hwnd_raw as usize as *mut _);
        let Some(work) = window_monitor_work_rect(hwnd) else {
            return max_resolution;
        };
        let work_w = (work.right - work.left).max(320) as u32;
        let work_h = (work.bottom - work.top).max(240) as u32;
        UVec2::new(work_w.min(max_resolution.x), work_h.min(max_resolution.y))
    }

    pub fn resize_window(hwnd_raw: u64, target: UVec2) -> Result<()> {
        let hwnd = HWND(hwnd_raw as usize as *mut _);
        if !unsafe { IsWindow(Some(hwnd)).as_bool() } {
            bail!("Window 0x{hwnd_raw:X} is no longer valid");
        }
        if unsafe { IsZoomed(hwnd).as_bool() } {
            let _ = unsafe { ShowWindow(hwnd, SW_RESTORE) };
        }
        let (mut left, mut top, _, _) =
            query_window_rect(hwnd_raw).ok_or_else(|| anyhow!("GetWindowRect failed"))?;
        if let Some(work) = window_monitor_work_rect(hwnd) {
            let max_left = (work.right - target.x as i32).max(work.left);
            let max_top = (work.bottom - target.y as i32).max(work.top);
            left = left.clamp(work.left, max_left);
            top = top.clamp(work.top, max_top);
        }
        unsafe {
            SetWindowPos(
                hwnd,
                None,
                left,
                top,
                target.x as i32,
                target.y as i32,
                SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
            )
        }
        .map_err(|e| anyhow!("SetWindowPos(0x{hwnd_raw:X}) failed: {e}"))?;
        unsafe {
            let _ = RedrawWindow(
                Some(hwnd),
                None,
                None,
                RDW_INVALIDATE | RDW_UPDATENOW | RDW_ALLCHILDREN,
            );
        }
        Ok(())
    }

    pub fn restore_window_rect(
        hwnd_raw: u64,
        left: i32,
        top: i32,
        width: u32,
        height: u32,
        was_maximized: bool,
    ) -> Result<()> {
        let hwnd = HWND(hwnd_raw as usize as *mut _);
        if !unsafe { IsWindow(Some(hwnd)).as_bool() } {
            return Ok(());
        }
        if was_maximized {
            let _ = unsafe { ShowWindow(hwnd, SW_MAXIMIZE) };
            return Ok(());
        }
        if unsafe { IsZoomed(hwnd).as_bool() } {
            let _ = unsafe { ShowWindow(hwnd, SW_RESTORE) };
        }
        unsafe {
            SetWindowPos(
                hwnd,
                None,
                left,
                top,
                width as i32,
                height as i32,
                SWP_NOZORDER | SWP_NOACTIVATE,
            )
        }
        .map_err(|e| anyhow!("SetWindowPos restore(0x{hwnd_raw:X}) failed: {e}"))?;
        Ok(())
    }
}

#[cfg(not(windows))]
mod platform {
    use super::SavedDisplayMode;
    use alvr_common::{
        anyhow::{Result, bail},
        glam::UVec2,
    };

    pub fn enumerate_active_monitors() -> Result<Vec<(String, bool)>> {
        Ok(Vec::new())
    }

    pub fn query_monitor_mode(_device_name: &str) -> Result<SavedDisplayMode> {
        bail!("Display scale adjustment is currently supported on Windows only")
    }

    pub fn enumerate_modes(_device_name: &str) -> Result<Vec<(u32, u32, u32, u32)>> {
        Ok(Vec::new())
    }

    pub fn supported_dpi_steps(_device_name: &str) -> Vec<u32> {
        Vec::new()
    }

    pub fn set_dpi_percent(_device_name: &str, _percent: u32) -> Result<()> {
        bail!("DPI scaling adjustment is currently supported on Windows only")
    }

    pub fn open_nvidia_control_panel() -> Result<()> {
        bail!("NVIDIA Control Panel is available on Windows only")
    }

    pub fn apply_mode(_mode: &SavedDisplayMode) -> Result<()> {
        bail!("Display scale adjustment is currently supported on Windows only")
    }

    pub fn is_window_resizable(_hwnd_raw: u64) -> bool {
        false
    }

    pub fn is_window_maximized(_hwnd_raw: u64) -> bool {
        false
    }

    pub fn window_title(_hwnd_raw: u64) -> Option<String> {
        None
    }

    pub fn query_window_rect(_hwnd_raw: u64) -> Option<(i32, i32, u32, u32)> {
        None
    }

    pub fn window_max_size(_hwnd_raw: u64, max_resolution: UVec2) -> UVec2 {
        max_resolution
    }

    pub fn resize_window(_hwnd_raw: u64, _target: UVec2) -> Result<()> {
        bail!("Window resizing is currently supported on Windows only")
    }

    pub fn restore_window_rect(
        _hwnd_raw: u64,
        _left: i32,
        _top: i32,
        _width: u32,
        _height: u32,
        _was_maximized: bool,
    ) -> Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monitor_scale_ladder_combines_higher_resolutions_and_dpi_steps() {
        let modes = [
            UVec2::new(1920, 1080),
            UVec2::new(2560, 1440),
            UVec2::new(3840, 2160),
        ];
        let dpi_steps = [100, 125, 150, 175];
        let ladder = build_monitor_scale_ladder(
            &modes,
            UVec2::new(1920, 1080),
            Some(100),
            &dpi_steps,
            UVec2::new(3840, 2160),
        );
        let pcts: Vec<u32> = ladder.iter().map(|s| s.effective_scale_percent).collect();
        assert_eq!(pcts, vec![50, 63, 75, 88, 94, 100, 125, 150, 175]);
        assert_eq!(ladder[0].resolution, UVec2::new(3840, 2160));
        assert_eq!(ladder[1].resolution, UVec2::new(3840, 2160));
        assert_eq!(ladder[1].dpi_percent, Some(125));
        // 75% tie between 1440p@100% and 4K@150% prefers lighter 1440p@100%.
        assert_eq!(ladder[2].resolution, UVec2::new(2560, 1440));
        assert_eq!(ladder[2].dpi_percent, Some(100));
        assert_eq!(
            locate_in_ladder(&ladder, UVec2::new(1920, 1080), Some(100)),
            Some(5)
        );
    }

    #[test]
    fn monitor_scale_ladder_lowers_dpi_before_raising_resolution() {
        let modes = [UVec2::new(1920, 1080), UVec2::new(2560, 1440)];
        let dpi_steps = [100, 125, 150];
        let ladder = build_monitor_scale_ladder(
            &modes,
            UVec2::new(1920, 1080),
            Some(150),
            &dpi_steps,
            UVec2::new(3840, 2160),
        );
        let base_idx = locate_in_ladder(&ladder, UVec2::new(1920, 1080), Some(150)).unwrap();
        assert_eq!(ladder[base_idx].effective_scale_percent, 100);
        assert_eq!(ladder[base_idx - 1].resolution, UVec2::new(1920, 1080));
        assert_eq!(ladder[base_idx - 1].dpi_percent, Some(125));
    }

    #[test]
    fn next_window_size_preserves_aspect_clamps_and_snaps_to_original() {
        let orig = UVec2::new(1000, 600);
        let max_sz = UVec2::new(1920, 1080);

        // Decrease (wider workspace) grows window by 1.10x.
        let wider = next_window_size(orig, orig, max_sz, ScaleStepDirection::Decrease).unwrap();
        assert_eq!(wider, UVec2::new(1100, 660));

        // Stepping back (Increase) snaps cleanly to original.
        let back = next_window_size(wider, orig, max_sz, ScaleStepDirection::Increase).unwrap();
        assert_eq!(back, orig);

        // Already at or above max (e.g. maximized window with DWM shadow overhang) -> never shrinks on Decrease.
        let maximized_rect = UVec2::new(1936, 1056);
        let work_area = UVec2::new(1920, 1040);
        assert_eq!(
            next_window_size(
                maximized_rect,
                maximized_rect,
                work_area,
                ScaleStepDirection::Decrease
            ),
            None
        );

        // Maximized window shrunk via Increase (+), then widened back via Decrease (-) snaps
        // cleanly to original so it restores to maximized (100%) instead of clamping at 101%.
        let shrunk = next_window_size(
            maximized_rect,
            maximized_rect,
            work_area,
            ScaleStepDirection::Increase,
        )
        .unwrap();
        assert_eq!(
            next_window_size(shrunk, maximized_rect, work_area, ScaleStepDirection::Decrease),
            Some(maximized_rect)
        );
    }

    #[test]
    fn pick_best_mode_prefers_closest_refresh_rate() {
        let modes = vec![
            (1920, 1080, 60, 32),
            (1920, 1080, 120, 32),
            (1920, 1080, 144, 32),
            (2560, 1440, 144, 32),
        ];
        assert_eq!(
            pick_best_mode(&modes, UVec2::new(1920, 1080), 144, 32),
            Some((1920, 1080, 144, 32))
        );
        assert_eq!(
            pick_best_mode(&modes, UVec2::new(1920, 1080), 90, 32),
            Some((1920, 1080, 120, 32))
        );
        assert_eq!(
            pick_best_mode(&modes, UVec2::new(3840, 2160), 60, 32),
            None
        );
    }

    #[test]
    fn higher_resolution_classification_distinguishes_atlas_limit() {
        let modes = [
            UVec2::new(1920, 1080),
            UVec2::new(2560, 1440),
            UVec2::new(3840, 2160),
        ];
        let cur = UVec2::new(1920, 1080);
        assert_eq!(
            classify_higher_resolution(&modes, cur, UVec2::new(3840, 2160)),
            HigherResolutionAvailability::Available
        );
        assert_eq!(
            classify_higher_resolution(&modes, cur, UVec2::new(1920, 1080)),
            HigherResolutionAvailability::BlockedByAtlasLimit(UVec2::new(2560, 1440))
        );
        assert_eq!(
            classify_higher_resolution(&modes[..1], cur, UVec2::new(3840, 2160)),
            HigherResolutionAvailability::NoHigherMode
        );
    }

    #[test]
    fn backups_roundtrip_multiple_monitors_and_cleanup() {
        let dir = std::env::temp_dir().join(format!(
            "alvr_display_mode_backup_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut map = BTreeMap::new();
        map.insert(
            r"\\.\DISPLAY1".to_owned(),
            SavedDisplayMode {
                device_name: r"\\.\DISPLAY1".to_owned(),
                width: 1920,
                height: 1080,
                refresh_hz: 144,
                bits_per_pel: 32,
                dpi_percent: Some(100),
            },
        );
        map.insert(
            r"\\.\DISPLAY2".to_owned(),
            SavedDisplayMode {
                device_name: r"\\.\DISPLAY2".to_owned(),
                width: 1920,
                height: 1080,
                refresh_hz: 60,
                bits_per_pel: 32,
                dpi_percent: Some(125),
            },
        );
        write_backups(&dir, &map).unwrap();
        assert_eq!(read_backups(&dir), map);
        remove_backups(&dir);
        assert!(read_backups(&dir).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn window_backups_roundtrip_with_title_identity() {
        let dir = std::env::temp_dir().join(format!(
            "alvr_display_window_backup_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut saved = HashMap::new();
        saved.insert(
            0x1234,
            SavedWindowRect {
                left: 10,
                top: 20,
                width: 800,
                height: 600,
                was_maximized: false,
                title: "Editor".into(),
            },
        );
        write_window_backups(&dir, &saved).unwrap();
        assert_eq!(read_window_backups(&dir), saved);
        write_window_backups(&dir, &HashMap::new()).unwrap();
        assert!(read_window_backups(&dir).is_empty());
        let _ = fs::remove_dir_all(&dir);
    }
}
