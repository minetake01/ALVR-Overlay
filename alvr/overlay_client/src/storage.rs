use crate::model::OverlayPanelConfig;
use crate::prefs::{GlobalOverlayPrefs, PanelUiExtras};
use alvr_common::{error, info, warn};
use alvr_overlay_protocol::OverlayId;
use serde::{Serialize, de::DeserializeOwned};
use serde::{Deserialize};
use std::{
    collections::HashMap,
    fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

const LAYOUT_FILENAME: &str = "overlay_layout.json";
const PREFS_FILENAME: &str = "overlay_prefs.json";
const STORAGE_VERSION: u32 = 1;
pub const LAYOUT_SLOT_COUNT: usize = 4;

#[derive(Serialize, Deserialize)]
struct Versioned<T> {
    #[serde(default)]
    version: u32,
    #[serde(flatten)]
    data: T,
}

fn save_json<T: Serialize>(
    dir: &Path,
    filename: &str,
    value: &T,
    what: &str,
) -> Result<(), String> {
    if let Err(e) = fs::create_dir_all(dir) {
        let msg = format!("Failed to create {what} dir: {e}");
        error!("{msg}");
        return Err(msg);
    }
    let path = dir.join(filename);
    let payload = Versioned {
        version: STORAGE_VERSION,
        data: value,
    };
    let json = serde_json::to_string_pretty(&payload).map_err(|e| {
        let msg = format!("Failed to serialize {what}: {e}");
        error!("{msg}");
        msg
    })?;
    let tmp = path.with_extension("json.tmp");
    if let Err(e) = fs::write(&tmp, json) {
        let _ = fs::remove_file(&tmp);
        let msg = format!("Failed to write {what} to {}: {e}", tmp.display());
        error!("{msg}");
        return Err(msg);
    }
    if let Err(e) = fs::rename(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        let msg = format!("Failed to replace {what} {}: {e}", path.display());
        error!("{msg}");
        return Err(msg);
    }
    Ok(())
}

fn load_json<T: DeserializeOwned>(
    dir: &Path,
    filename: &str,
    what: &str,
) -> Result<Option<T>, String> {
    let path: PathBuf = dir.join(filename);
    let content = match fs::read_to_string(&path) {
        Ok(content) => content,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(None),
        Err(e) => {
            let msg = format!("Failed to read {what} {}: {e}", path.display());
            error!("{msg}");
            return Err(msg);
        }
    };
    let stored: Versioned<T> = serde_json::from_str(&content).map_err(|e| {
        let msg = format!("Failed to parse {what} {}: {e}", path.display());
        error!("{msg}");
        msg
    })?;
    if stored.version > STORAGE_VERSION {
        warn!(
            "{what} {} was written by a newer version ({} > {})",
            path.display(),
            stored.version,
            STORAGE_VERSION
        );
    }
    Ok(Some(stored.data))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SavedPanelEntry {
    #[serde(flatten)]
    pub config: OverlayPanelConfig,
    #[serde(default)]
    pub extras: PanelUiExtras,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LayoutStore {
    pub active_slot: usize,
    pub slots: [Vec<SavedPanelEntry>; LAYOUT_SLOT_COUNT],
}

impl Default for LayoutStore {
    fn default() -> Self {
        Self {
            active_slot: 0,
            slots: std::array::from_fn(|_| Vec::new()),
        }
    }
}

impl LayoutStore {
    pub fn slot_panel_counts(&self) -> [usize; LAYOUT_SLOT_COUNT] {
        std::array::from_fn(|i| self.slots[i].len())
    }

    pub fn set_slot(
        &mut self,
        slot: usize,
        panels: &[OverlayPanelConfig],
        extras: &HashMap<OverlayId, PanelUiExtras>,
    ) {
        if slot >= LAYOUT_SLOT_COUNT {
            return;
        }
        self.slots[slot] = panels
            .iter()
            .map(|p| SavedPanelEntry {
                config: p.clone(),
                extras: extras.get(&p.id).copied().unwrap_or_else(PanelUiExtras::new),
            })
            .collect();
        self.active_slot = slot;
    }

    pub fn clear_slot(&mut self, slot: usize) {
        if slot >= LAYOUT_SLOT_COUNT {
            return;
        }
        self.slots[slot].clear();
    }

    pub fn get_slot(
        &self,
        slot: usize,
    ) -> Option<(Vec<OverlayPanelConfig>, HashMap<OverlayId, PanelUiExtras>)> {
        let entries = self.slots.get(slot)?;
        if entries.is_empty() {
            return None;
        }
        let mut panels = Vec::with_capacity(entries.len());
        let mut extras = HashMap::with_capacity(entries.len());
        for entry in entries {
            extras.insert(entry.config.id, entry.extras);
            panels.push(entry.config.clone());
        }
        Some((panels, extras))
    }
}

/// Persists multi-slot layout presets (panel transforms, shapes, sizes, opacities, and extras) to
/// `dir/overlay_layout.json`.
pub fn save_layout_store(dir: &Path, store: &LayoutStore) -> Result<(), String> {
    save_json(dir, LAYOUT_FILENAME, store, "overlay layouts")?;
    info!(
        "Saved overlay layouts (active slot #{}) to {}",
        store.active_slot + 1,
        dir.join(LAYOUT_FILENAME).display()
    );
    Ok(())
}

pub fn load_layout_store(dir: &Path) -> Result<LayoutStore, String> {
    let mut store = load_json::<LayoutStore>(dir, LAYOUT_FILENAME, "overlay layouts")?
        .unwrap_or_default();
    if store.active_slot >= LAYOUT_SLOT_COUNT {
        store.active_slot = 0;
    }
    Ok(store)
}

/// Persists Quest-side overlay preferences to `dir/overlay_prefs.json`.
pub fn save_prefs(dir: &Path, prefs: &GlobalOverlayPrefs) -> Result<(), String> {
    save_json(dir, PREFS_FILENAME, prefs, "overlay prefs")
}

pub fn load_prefs(dir: &Path) -> Result<Option<GlobalOverlayPrefs>, String> {
    load_json::<GlobalOverlayPrefs>(dir, PREFS_FILENAME, "overlay prefs")
}
