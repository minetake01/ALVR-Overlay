//! Opt-in local speech-to-text (STT): model/runtime manager, microphone capture (`cpal`) and
//! inference through the pinned [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)
//! shared library.
//!
//! * The native runtime (`transcribe.dll` / `libtranscribe.so` / `libtranscribe.dylib`) is
//!   downloaded on demand from a pinned GitHub release, verified against a pinned SHA-256 and
//!   loaded dynamically with `libloading`. Windows/Linux use the CUDA build when an NVIDIA driver
//!   is present and the Vulkan build otherwise; macOS uses Metal. Both GPU builds fall back to
//!   the CPU backend automatically.
//! * Models are GGUF files fetched from pinned Hugging Face revisions and verified against a
//!   pinned SHA-256 before they receive their final name.
//! * Everything stays local: audio never leaves the machine.
//!
//! Strictly opt-in: nothing is ever downloaded or executed unless the user explicitly enables
//! voice input and downloads a model.
//!
//! Set `ALVR_OVERLAY_STT_BACKEND` to `auto` (default), `cuda`, `vulkan` or `cpu` to force a
//! compute backend.

use alvr_common::{
    anyhow::{Context, Result, anyhow, bail},
    parking_lot::Mutex,
    warn,
};
use crate::host_config::OverlayHostConfig;
use alvr_overlay_protocol::{VoiceLanguage, VoiceModelId, VoiceStatus};
use cpal::{
    Sample, SampleFormat,
    traits::{DeviceTrait, HostTrait, StreamTrait},
};
use flate2::read::GzDecoder;
use libloading::Library;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    fs::{self, File},
    io::{Read, Write},
    path::{Component, Path, PathBuf},
    ptr,
    sync::{Arc, Once},
    thread,
    time::{Duration, Instant},
};

// ---------------------------------------------------------------------------------------------
// Pinned runtime + model catalog
// ---------------------------------------------------------------------------------------------

const RUNTIME_VERSION: &str = "0.6.0";
const RUNTIME_RELEASE_BASE: &str =
    "https://github.com/handy-computer/transcribe.cpp/releases/download/v0.6.0";

/// One prebuilt transcribe.cpp native archive from the pinned GitHub release.
struct RuntimeLane {
    /// Short id used for the install directory, e.g. `cuda`.
    id: &'static str,
    /// Human readable backend description.
    label: &'static str,
    cuda: bool,
    archive: &'static str,
    sha256: &'static str,
    /// Shared library file name inside the archive.
    library: &'static str,
}

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
const RUNTIME_LANES: &[RuntimeLane] = &[
    RuntimeLane {
        id: "cuda",
        label: "CUDA / Vulkan / CPU",
        cuda: true,
        archive: "transcribe-native-0.6.0-windows-x86_64-cuda.tar.gz",
        sha256: "6478edc9fba3c0be3b7c8b53a657624175b61a10acbc3680ec4507f70f855246",
        library: "transcribe.dll",
    },
    RuntimeLane {
        id: "vulkan",
        label: "Vulkan / CPU",
        cuda: false,
        archive: "transcribe-native-0.6.0-windows-x86_64-cpu-vulkan.tar.gz",
        sha256: "d30604227513b5b6545544940806379b5d4e2349efd47265d4db6611cdab453f",
        library: "transcribe.dll",
    },
];

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const RUNTIME_LANES: &[RuntimeLane] = &[
    RuntimeLane {
        id: "cuda",
        label: "CUDA / Vulkan / CPU",
        cuda: true,
        archive: "transcribe-native-0.6.0-linux-x86_64-cuda.tar.gz",
        sha256: "aeb41e9c1dc8a05c77240da4a3700a912d8b4c3863e84792f5d6f8ff124b9a31",
        library: "libtranscribe.so",
    },
    RuntimeLane {
        id: "vulkan",
        label: "Vulkan / CPU",
        cuda: false,
        archive: "transcribe-native-0.6.0-linux-x86_64-cpu-vulkan.tar.gz",
        sha256: "6c5825c73f98f7413c66450fabb31e9c3213434f9491356aa78e09ea8964da6d",
        library: "libtranscribe.so",
    },
];

#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const RUNTIME_LANES: &[RuntimeLane] = &[RuntimeLane {
    id: "vulkan",
    label: "Vulkan / CPU",
    cuda: false,
    archive: "transcribe-native-0.6.0-linux-aarch64-cpu-vulkan.tar.gz",
    sha256: "22f68478b923c78cb3a9bd2e7a014dc3f978397db81cffc379d47c53299184f4",
    library: "libtranscribe.so",
}];

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const RUNTIME_LANES: &[RuntimeLane] = &[RuntimeLane {
    id: "metal",
    label: "Metal / CPU",
    cuda: false,
    archive: "transcribe-native-0.6.0-macos-arm64-metal.tar.gz",
    sha256: "fd0449374270bf29e38669dbb503d9ab646b0ee6f04a6fff208f2e76c41bde2a",
    library: "libtranscribe.dylib",
}];

#[cfg(all(target_os = "macos", target_arch = "x86_64"))]
const RUNTIME_LANES: &[RuntimeLane] = &[RuntimeLane {
    id: "cpu",
    label: "CPU",
    cuda: false,
    archive: "transcribe-native-0.6.0-macos-x86_64-cpu.tar.gz",
    sha256: "0b5382a82b973c6d2bed58a6fb309af0eb863fc3296a220d5f548dc2c7c3967f",
    library: "libtranscribe.dylib",
}];

#[cfg(not(any(
    all(target_os = "windows", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "x86_64"),
    all(target_os = "linux", target_arch = "aarch64"),
    all(target_os = "macos", target_arch = "aarch64"),
    all(target_os = "macos", target_arch = "x86_64"),
)))]
const RUNTIME_LANES: &[RuntimeLane] = &[];

/// A GGUF model file pinned to an immutable Hugging Face revision.
struct ModelSpec {
    repo: &'static str,
    revision: &'static str,
    file: &'static str,
    sha256: &'static str,
    size: u64,
}

fn model_spec(model: VoiceModelId) -> ModelSpec {
    match model {
        VoiceModelId::CohereTranscribe2 => ModelSpec {
            repo: "cohere-transcribe-2.0-gguf",
            revision: "c5ee570b152bafdede71a08da15a10526d889209",
            file: "cohere-transcribe-2.0-Q5_K_M.gguf",
            sha256: "dc4636fdfaee6f073eedc9f596277571b0d8ae978d5cb350aea1b68f9b1d6c72",
            size: 1_660_023_168,
        },
        VoiceModelId::CohereTranscribe2Nano => ModelSpec {
            repo: "cohere-transcribe-2.0-nano-gguf",
            revision: "e964315c3683c5c767418452ccce0819f455ac11",
            file: "cohere-transcribe-2.0-nano-Q8_0.gguf",
            sha256: "2afb16bce03e75f2c25aefc3dbc0eaba8734a98a6ddb3bba50147d6b6fcbcd89",
            size: 527_797_280,
        },
        VoiceModelId::WhisperLargeV3Turbo => ModelSpec {
            repo: "whisper-large-v3-turbo-gguf",
            revision: "18ada752005f5fddef499256f9a458d0b37a203a",
            file: "whisper-large-v3-turbo-Q5_K_M.gguf",
            sha256: "06fc9923c09fb3ae878ea12c34d1be3ed18fad039ab14b4b045c7b6c40af56b2",
            size: 619_628_096,
        },
        VoiceModelId::WhisperSmall => ModelSpec {
            repo: "whisper-small-gguf",
            revision: "4afdc7942ecf1997f359deae48a63506b062eac4",
            file: "whisper-small-Q8_0.gguf",
            sha256: "9b9c8811bbcc82a7766f0fb0925614bdacb0923b2cc630daeac17108b655b860",
            size: 269_751_136,
        },
        VoiceModelId::ParakeetTdtV3 => ModelSpec {
            repo: "parakeet-tdt-0.6b-v3-gguf",
            revision: "d8d8c32cb2017c57e5307767343e97870f8a7f53",
            file: "parakeet-tdt-0.6b-v3-Q8_0.gguf",
            sha256: "5859f77944efcd8eafa23a6350731960b2b55b2203df51f319665c807d802cc7",
            size: 739_508_576,
        },
        VoiceModelId::Qwen3Asr06B => ModelSpec {
            repo: "Qwen3-ASR-0.6B-gguf",
            revision: "7e7c69a577fa2725dfedbe34b5e999336e30a19b",
            file: "Qwen3-ASR-0.6B-Q8_0.gguf",
            sha256: "f081b2d5e23bd669d92cc331d722a8a0681943b8e6f34b48996fd5c319b5acd8",
            size: 850_423_456,
        },
    }
}

fn model_url(spec: &ModelSpec) -> String {
    format!(
        "https://huggingface.co/handy-computer/{}/resolve/{}/{}",
        spec.repo, spec.revision, spec.file
    )
}

// ---------------------------------------------------------------------------------------------
// Paths and installation state
// ---------------------------------------------------------------------------------------------

pub fn models_root(config_dir: &Path) -> PathBuf {
    config_dir.join(alvr_filesystem::OVERLAY_VOICE_MODELS_DIR)
}

fn model_path(config_dir: &Path, model: VoiceModelId) -> PathBuf {
    models_root(config_dir)
        .join("gguf")
        .join(model_spec(model).file)
}

fn runtimes_root(config_dir: &Path) -> PathBuf {
    models_root(config_dir).join("runtime")
}

fn runtime_dir(config_dir: &Path, lane: &RuntimeLane) -> PathBuf {
    runtimes_root(config_dir).join(format!("{RUNTIME_VERSION}-{}", lane.id))
}

const RUNTIME_VERIFIED_MARKER: &str = ".verified";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackendPref {
    Auto,
    Cpu,
    Vulkan,
    Cuda,
}

fn backend_override() -> BackendPref {
    match std::env::var("ALVR_OVERLAY_STT_BACKEND")
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("cpu") => BackendPref::Cpu,
        Some("vulkan") => BackendPref::Vulkan,
        Some("cuda") => BackendPref::Cuda,
        _ => BackendPref::Auto,
    }
}

fn cuda_driver_present() -> bool {
    #[cfg(windows)]
    {
        let root = std::env::var_os("SystemRoot").unwrap_or_else(|| "C:\\Windows".into());
        Path::new(&root).join("System32").join("nvcuda.dll").is_file()
    }
    #[cfg(target_os = "linux")]
    {
        [
            "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
            "/usr/lib64/libcuda.so.1",
            "/usr/lib/wsl/lib/libcuda.so.1",
        ]
        .iter()
        .any(|p| Path::new(p).is_file())
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        false
    }
}

/// Picks the native archive for this machine: CUDA when an NVIDIA driver is present (or forced),
/// otherwise the Vulkan/Metal/CPU build.
fn select_lane() -> Result<&'static RuntimeLane> {
    let want_cuda = match backend_override() {
        BackendPref::Cuda => true,
        BackendPref::Auto => cuda_driver_present(),
        BackendPref::Cpu | BackendPref::Vulkan => false,
    };
    RUNTIME_LANES
        .iter()
        .find(|l| l.cuda == want_cuda)
        .or_else(|| RUNTIME_LANES.iter().find(|l| !l.cuda))
        .ok_or_else(|| {
            anyhow!(
                "Local speech recognition (transcribe.cpp) has no prebuilt runtime for this platform"
            )
        })
}

/// Short description of the runtime that will be used, for the Dashboard.
pub fn runtime_label() -> String {
    match select_lane() {
        Ok(lane) => format!("transcribe.cpp v{RUNTIME_VERSION} ({})", lane.label),
        Err(_) => "transcribe.cpp (unsupported platform)".to_owned(),
    }
}

fn is_runtime_installed(config_dir: &Path) -> bool {
    let Ok(lane) = select_lane() else {
        return false;
    };
    let dir = runtime_dir(config_dir, lane);
    dir.join(lane.library).is_file() && dir.join(RUNTIME_VERIFIED_MARKER).is_file()
}

fn is_model_file_present(config_dir: &Path, model: VoiceModelId) -> bool {
    fs::metadata(model_path(config_dir, model))
        .is_ok_and(|m| m.is_file() && m.len() == model_spec(model).size)
}

/// Checks locally whether a model (and the runtime) is downloaded and ready. Never touches the
/// network.
pub fn is_model_installed(config_dir: &Path, model: VoiceModelId) -> bool {
    is_runtime_installed(config_dir) && is_model_file_present(config_dir, model)
}

#[derive(Serialize, Deserialize, Clone, Debug)]
struct VoiceDownloadState {
    model: VoiceModelId,
    progress: f32,
    pid: u32,
}

fn download_state_path(config_dir: &Path) -> PathBuf {
    config_dir.join(alvr_filesystem::OVERLAY_VOICE_DOWNLOAD_FILE)
}

fn write_download_state(config_dir: &Path, state: Option<&VoiceDownloadState>) -> Result<()> {
    let path = download_state_path(config_dir);
    match state {
        Some(state) => {
            fs::create_dir_all(config_dir)?;
            let tmp = config_dir.join(format!("{}.tmp", alvr_filesystem::OVERLAY_VOICE_DOWNLOAD_FILE));
            fs::write(&tmp, serde_json::to_vec(state)?)?;
            fs::rename(&tmp, path)?;
        }
        None => {
            let _ = fs::remove_file(path);
        }
    }
    Ok(())
}

#[cfg(windows)]
fn process_is_running(pid: u32) -> bool {
    use windows::Win32::{
        Foundation::CloseHandle,
        System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION},
    };
    unsafe {
        match OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
            Ok(handle) => {
                let _ = CloseHandle(handle);
                true
            }
            Err(_) => false,
        }
    }
}

#[cfg(not(windows))]
fn process_is_running(pid: u32) -> bool {
    pid == std::process::id() || std::path::Path::new(&format!("/proc/{pid}")).exists()
}

fn active_download_state(config_dir: &Path) -> Option<VoiceDownloadState> {
    let path = download_state_path(config_dir);
    let text = fs::read_to_string(&path).ok()?;
    match serde_json::from_str::<VoiceDownloadState>(&text) {
        Ok(state) if process_is_running(state.pid) => Some(state),
        Ok(_) | Err(_) => {
            let _ = fs::remove_file(path);
            None
        }
    }
}

/// Computes the ready/idle status from local disk state only (zero network, zero downloads).
pub fn idle_status_for_config(config_dir: &Path, cfg: &OverlayHostConfig) -> VoiceStatus {
    if !cfg.voice_enabled {
        return VoiceStatus::Disabled;
    }
    if let Some(download) = active_download_state(config_dir) {
        return VoiceStatus::Downloading {
            model: download.model,
            progress: download.progress,
        };
    }
    match cfg.voice_model {
        Some(model) if is_model_installed(config_dir, model) => VoiceStatus::Idle { model },
        _ => VoiceStatus::NeedsModel,
    }
}

/// Removes a previously downloaded model from disk (the shared runtime stays installed).
pub fn delete_model(config_dir: &Path, model: VoiceModelId) -> Result<()> {
    {
        let mut engine = ENGINE.lock();
        if engine.as_ref().is_some_and(|e| e.model_id == model) {
            *engine = None;
        }
    }
    let path = model_path(config_dir, model);
    if path.exists() {
        fs::remove_file(&path)
            .with_context(|| format!("failed to delete {}", path.display()))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Verified downloads
// ---------------------------------------------------------------------------------------------

/// Downloads `url` to `dest`, verifying the SHA-256 digest before the final name appears.
fn download_verified(
    url: &str,
    dest: &Path,
    expected_sha256: &str,
    on_progress: &dyn Fn(f32, &str),
    stage_label: &str,
) -> Result<()> {
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut tmp_name = dest
        .file_name()
        .ok_or_else(|| anyhow!("invalid download destination {}", dest.display()))?
        .to_owned();
    tmp_name.push(".part");
    let tmp = dest.with_file_name(tmp_name);

    let result = (|| -> Result<()> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            // Models can be >1 GB; do not cap total time, only stalls.
            .timeout_global(None)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_recv_body(Some(Duration::from_secs(120)))
            .build()
            .into();

        on_progress(0.0, stage_label);
        let response = agent
            .get(url)
            .header("User-Agent", "ALVR-Overlay-STT")
            .call()
            .with_context(|| format!("HTTP GET failed for {url}"))?;

        let total_len: Option<u64> = response
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse().ok());

        let mut reader = response.into_body().into_reader();
        let mut file = File::create(&tmp)?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut downloaded: u64 = 0;

        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            file.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
            downloaded += n as u64;
            let frac = total_len.map_or(-1.0, |tot| {
                if tot == 0 {
                    -1.0
                } else {
                    (downloaded as f32 / tot as f32).clamp(0.0, 1.0)
                }
            });
            on_progress(frac, stage_label);
        }
        file.flush()?;
        drop(file);

        let actual = format!("{:x}", hasher.finalize());
        if !actual.eq_ignore_ascii_case(expected_sha256) {
            bail!("SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}");
        }

        if dest.exists() {
            let _ = fs::remove_file(dest);
        }
        fs::rename(&tmp, dest)?;
        on_progress(1.0, stage_label);
        Ok(())
    })();

    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Strips the archive's top-level directory and rejects anything that is not a plain relative
/// path (`..`, absolute paths, drive prefixes).
fn safe_relative_path(path: &Path) -> Option<PathBuf> {
    let mut comps = path.components();
    // First component is the archive's top-level directory.
    match comps.next()? {
        Component::Normal(_) => {}
        _ => return None,
    }
    let mut out = PathBuf::new();
    for c in comps {
        match c {
            Component::Normal(part) => out.push(part),
            Component::CurDir => {}
            _ => return None,
        }
    }
    if out.as_os_str().is_empty() {
        None
    } else {
        Some(out)
    }
}

fn extract_runtime_archive(archive_path: &Path, dest: &Path) -> Result<()> {
    let file = File::open(archive_path)?;
    let mut archive = tar::Archive::new(GzDecoder::new(file));
    fs::create_dir_all(dest)?;
    for entry in archive.entries()? {
        let mut entry = entry?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let rel = entry.path()?.into_owned();
        let Some(rel) = safe_relative_path(&rel) else {
            bail!("unsafe path in runtime archive: {}", rel.display());
        };
        let out = dest.join(rel);
        if let Some(parent) = out.parent() {
            fs::create_dir_all(parent)?;
        }
        entry.unpack(&out)?;
    }
    Ok(())
}

fn ensure_runtime(config_dir: &Path, on_progress: &dyn Fn(f32, &str)) -> Result<()> {
    if is_runtime_installed(config_dir) {
        return Ok(());
    }
    let lane = select_lane()?;
    let dir = runtime_dir(config_dir, lane);
    let staging = dir.with_file_name(format!("{RUNTIME_VERSION}-{}.staging", lane.id));
    let archive_path = runtimes_root(config_dir).join(lane.archive);

    let _ = fs::remove_dir_all(&staging);
    let _ = fs::remove_dir_all(&dir);

    download_verified(
        &format!("{RUNTIME_RELEASE_BASE}/{}", lane.archive),
        &archive_path,
        lane.sha256,
        on_progress,
        "Downloading transcribe.cpp runtime...",
    )?;

    on_progress(-1.0, "Extracting transcribe.cpp runtime...");
    let extracted = extract_runtime_archive(&archive_path, &staging).and_then(|()| {
        if !staging.join(lane.library).is_file() {
            bail!(
                "{} was not found in the downloaded runtime archive",
                lane.library
            );
        }
        fs::write(staging.join(RUNTIME_VERIFIED_MARKER), lane.sha256)?;
        fs::rename(&staging, &dir)?;
        Ok(())
    });
    let _ = fs::remove_file(&archive_path);
    if extracted.is_err() {
        let _ = fs::remove_dir_all(&staging);
    }
    extracted
}

/// Explicitly downloads the chosen model (and the runtime if missing). Must ONLY be called after
/// explicit user action.
pub fn download_model(
    config_dir: &Path,
    model: VoiceModelId,
    on_progress: impl Fn(f32, &str),
) -> Result<()> {
    use std::cell::Cell;

    let pid = std::process::id();
    let initial_state = VoiceDownloadState {
        model,
        progress: 0.0,
        pid,
    };
    if let Err(e) = write_download_state(config_dir, Some(&initial_state)) {
        warn!("Failed to publish voice download progress: {e:#}");
    }

    let last_progress = Cell::new(f32::NAN);
    let last_write = Cell::new(None::<Instant>);
    let report = |progress: f32, stage: &str| {
        let previous = last_progress.get();
        let should_write = previous.is_nan()
            || (progress - previous).abs() >= 0.01
            || progress < 0.0
            || last_write
                .get()
                .is_none_or(|instant| instant.elapsed() >= Duration::from_millis(500));
        if should_write {
            last_progress.set(progress);
            last_write.set(Some(Instant::now()));
            let state = VoiceDownloadState {
                model,
                progress,
                pid,
            };
            if let Err(e) = write_download_state(config_dir, Some(&state)) {
                warn!("Failed to publish voice download progress: {e:#}");
            }
        }
        on_progress(progress, stage);
    };

    let result = (|| {
        ensure_runtime(config_dir, &report)?;
        if is_model_file_present(config_dir, model) {
            return Ok(());
        }
        let spec = model_spec(model);
        download_verified(
            &model_url(&spec),
            &model_path(config_dir, model),
            spec.sha256,
            &report,
            &format!("Downloading {}...", model.display_name()),
        )
    })();
    if let Err(e) = write_download_state(config_dir, None) {
        warn!("Failed to clear voice download progress: {e:#}");
    }
    result
}

// ---------------------------------------------------------------------------------------------
// transcribe.cpp FFI
// ---------------------------------------------------------------------------------------------

const TRANSCRIBE_OK: c_int = 0;
const TRANSCRIBE_ERR_OOM: c_int = 7;
const TRANSCRIBE_ERR_BACKEND: c_int = 8;
/// Result-bearing statuses: the decode stopped early but the partial transcript is readable.
const TRANSCRIBE_ERR_OUTPUT_TRUNCATED: c_int = 18;
const TRANSCRIBE_ERR_OUTPUT_REPETITION: c_int = 19;

const TRANSCRIBE_ABI_MODEL_LOAD_PARAMS: c_int = 0;
const TRANSCRIBE_ABI_SESSION_PARAMS: c_int = 1;
const TRANSCRIBE_ABI_RUN_PARAMS: c_int = 2;

const TRANSCRIBE_BACKEND_AUTO: c_int = 0;
const TRANSCRIBE_BACKEND_CPU: c_int = 1;
const TRANSCRIBE_BACKEND_VULKAN: c_int = 3;
const TRANSCRIBE_BACKEND_CUDA: c_int = 5;

const TRANSCRIBE_TIMESTAMPS_NONE: c_int = 0;
const TRANSCRIBE_FEATURE_TRANSCRIPT_STYLE: c_int = 11;
const TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN: c_int = 2;

#[repr(C)]
struct ModelLoadParams {
    struct_size: u64,
    backend: c_int,
    device: *mut c_void,
    no_mmap: bool,
    metadata_only: bool,
}

#[repr(C)]
struct SessionParams {
    struct_size: u64,
    n_threads: c_int,
    kv_type: c_int,
    n_ctx: i32,
}

#[repr(C)]
struct RunParams {
    struct_size: u64,
    task: c_int,
    timestamps: c_int,
    pnc: c_int,
    itn: c_int,
    diarize: c_int,
    language: *const c_char,
    target_language: *const c_char,
    keep_special_tags: bool,
    family: *const c_void,
    spec_k_drafts: i32,
    vocabulary: *const *const c_char,
    n_vocabulary: i32,
    prompt: *const c_char,
    prefix: *const c_char,
    transcript_style: c_int,
}

type LogCallback = unsafe extern "C" fn(level: c_int, msg: *const c_char, userdata: *mut c_void);

/// Resolved entry points of the loaded native library. Intentionally leaked: the library stays
/// mapped for the lifetime of the process.
struct Api {
    _lib: Library,
    version: unsafe extern "C" fn() -> *const c_char,
    abi_struct_size: unsafe extern "C" fn(c_int) -> usize,
    abi_struct_align: unsafe extern "C" fn(c_int) -> usize,
    log_set: unsafe extern "C" fn(Option<LogCallback>, *mut c_void),
    init_backends: unsafe extern "C" fn(*const c_char) -> c_int,
    model_load_params_init: unsafe extern "C" fn(*mut ModelLoadParams),
    run_params_init: unsafe extern "C" fn(*mut RunParams),
    model_load_file:
        unsafe extern "C" fn(*const c_char, *const ModelLoadParams, *mut *mut c_void) -> c_int,
    model_free: unsafe extern "C" fn(*mut c_void),
    session_init:
        unsafe extern "C" fn(*mut c_void, *const SessionParams, *mut *mut c_void) -> c_int,
    session_free: unsafe extern "C" fn(*mut c_void),
    run: unsafe extern "C" fn(*mut c_void, *const f32, c_int, *const RunParams) -> c_int,
    full_text: unsafe extern "C" fn(*const c_void) -> *const c_char,
    status_string: unsafe extern "C" fn(c_int) -> *const c_char,
    model_supports: unsafe extern "C" fn(*const c_void, c_int) -> bool,
    model_backend: unsafe extern "C" fn(*const c_void) -> *const c_char,
}

unsafe fn sym<T: Copy>(lib: &Library, name: &str) -> Result<T> {
    let symbol: libloading::Symbol<T> = unsafe { lib.get(name.as_bytes()) }
        .map_err(|e| anyhow!("transcribe.cpp runtime is missing `{name}`: {e}"))?;
    Ok(*symbol)
}

unsafe fn cstr_to_string(p: *const c_char) -> String {
    if p.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }
}

unsafe extern "C" fn log_callback(level: c_int, msg: *const c_char, _userdata: *mut c_void) {
    let text = unsafe { cstr_to_string(msg) };
    let text = text.trim_end();
    if text.is_empty() {
        return;
    }
    // transcribe_log_level: 2 = WARN, 3 = ERROR; everything else is verbose ggml chatter.
    match level {
        2 => alvr_common::warn!("transcribe.cpp: {text}"),
        3 => alvr_common::error!("transcribe.cpp: {text}"),
        _ => alvr_common::debug!("transcribe.cpp: {text}"),
    }
}

#[cfg(windows)]
fn open_library(path: &Path) -> Result<Library> {
    use libloading::os::windows::{
        LOAD_LIBRARY_SEARCH_DEFAULT_DIRS, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR,
    };
    // Resolve `ggml.dll` & co. from the runtime directory only, never from PATH/cwd.
    let lib = unsafe {
        libloading::os::windows::Library::load_with_flags(
            path,
            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS,
        )
    }
    .with_context(|| format!("failed to load {}", path.display()))?;
    Ok(lib.into())
}

#[cfg(not(windows))]
fn open_library(path: &Path) -> Result<Library> {
    unsafe { Library::new(path) }.with_context(|| format!("failed to load {}", path.display()))
}

fn check_abi<T>(lib_size: usize, lib_align: usize, what: &str) -> Result<()> {
    if lib_size != std::mem::size_of::<T>() || lib_align != std::mem::align_of::<T>() {
        bail!(
            "transcribe.cpp ABI mismatch for {what}: runtime sizeof/alignof = {lib_size}/{lib_align}, \
             expected {}/{}",
            std::mem::size_of::<T>(),
            std::mem::align_of::<T>()
        );
    }
    Ok(())
}

fn load_native(config_dir: &Path) -> Result<&'static Api> {
    let lane = select_lane()?;
    if !is_runtime_installed(config_dir) {
        bail!("The transcribe.cpp runtime is not downloaded yet");
    }
    let dir = std::path::absolute(runtime_dir(config_dir, lane))?;
    let lib_path = dir.join(lane.library);
    let lib = open_library(&lib_path)?;

    let api = unsafe {
        Api {
            version: sym(&lib, "transcribe_version")?,
            abi_struct_size: sym(&lib, "transcribe_abi_struct_size")?,
            abi_struct_align: sym(&lib, "transcribe_abi_struct_align")?,
            log_set: sym(&lib, "transcribe_log_set")?,
            init_backends: sym(&lib, "transcribe_init_backends")?,
            model_load_params_init: sym(&lib, "transcribe_model_load_params_init")?,
            run_params_init: sym(&lib, "transcribe_run_params_init")?,
            model_load_file: sym(&lib, "transcribe_model_load_file")?,
            model_free: sym(&lib, "transcribe_model_free")?,
            session_init: sym(&lib, "transcribe_session_init")?,
            session_free: sym(&lib, "transcribe_session_free")?,
            run: sym(&lib, "transcribe_run")?,
            full_text: sym(&lib, "transcribe_full_text")?,
            status_string: sym(&lib, "transcribe_status_string")?,
            model_supports: sym(&lib, "transcribe_model_supports")?,
            model_backend: sym(&lib, "transcribe_model_backend")?,
            _lib: lib,
        }
    };

    let version = unsafe { cstr_to_string((api.version)()) };
    if version != RUNTIME_VERSION {
        bail!("transcribe.cpp runtime version mismatch: expected {RUNTIME_VERSION}, found {version}");
    }
    unsafe {
        check_abi::<ModelLoadParams>(
            (api.abi_struct_size)(TRANSCRIBE_ABI_MODEL_LOAD_PARAMS),
            (api.abi_struct_align)(TRANSCRIBE_ABI_MODEL_LOAD_PARAMS),
            "model load params",
        )?;
        check_abi::<SessionParams>(
            (api.abi_struct_size)(TRANSCRIBE_ABI_SESSION_PARAMS),
            (api.abi_struct_align)(TRANSCRIBE_ABI_SESSION_PARAMS),
            "session params",
        )?;
        check_abi::<RunParams>(
            (api.abi_struct_size)(TRANSCRIBE_ABI_RUN_PARAMS),
            (api.abi_struct_align)(TRANSCRIBE_ABI_RUN_PARAMS),
            "run params",
        )?;
    }

    unsafe { (api.log_set)(Some(log_callback), ptr::null_mut()) };

    // Dynamic backend modules (CPU variants, Vulkan, CUDA, ...) live next to the library.
    let dir_c = CString::new(
        dir.to_str()
            .ok_or_else(|| anyhow!("runtime path is not valid UTF-8"))?,
    )?;
    let status = unsafe { (api.init_backends)(dir_c.as_ptr()) };
    if status != TRANSCRIBE_OK {
        bail!(
            "transcribe.cpp could not initialize any compute backend: {}",
            unsafe { cstr_to_string((api.status_string)(status)) }
        );
    }

    alvr_common::info!(
        "Loaded transcribe.cpp {RUNTIME_VERSION} runtime ({}) from {}",
        lane.label,
        dir.display()
    );
    Ok(Box::leak(Box::new(api)))
}

static NATIVE: Mutex<Option<&'static Api>> = Mutex::new(None);

fn native_api(config_dir: &Path) -> Result<&'static Api> {
    let mut guard = NATIVE.lock();
    if let Some(api) = *guard {
        return Ok(api);
    }
    let api = load_native(config_dir)?;
    *guard = Some(api);
    Ok(api)
}

fn status_message(api: &Api, status: c_int) -> String {
    format!("{} (status {status})", unsafe {
        cstr_to_string((api.status_string)(status))
    })
}

// ---------------------------------------------------------------------------------------------
// Loaded engine (model + session), cached between dictations and unloaded when idle
// ---------------------------------------------------------------------------------------------

/// How long a loaded model stays resident after the last dictation. GPU models hold VRAM that a
/// running VR title needs, so keep this short.
const ENGINE_IDLE_UNLOAD: Duration = Duration::from_secs(45);

struct Engine {
    api: &'static Api,
    model: *mut c_void,
    session: *mut c_void,
    model_id: VoiceModelId,
    on_cpu: bool,
    supports_style: bool,
    last_used: Instant,
}

// The raw handles are only ever touched while holding the `ENGINE` mutex.
unsafe impl Send for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            (self.api.session_free)(self.session);
            (self.api.model_free)(self.model);
        }
    }
}

static ENGINE: Mutex<Option<Engine>> = Mutex::new(None);
static IDLE_WATCHER: Once = Once::new();

fn spawn_idle_watcher() {
    IDLE_WATCHER.call_once(|| {
        let _ = thread::Builder::new()
            .name("alvr-overlay-stt-idle".into())
            .spawn(|| {
                loop {
                    thread::sleep(Duration::from_secs(5));
                    let mut engine = ENGINE.lock();
                    if engine
                        .as_ref()
                        .is_some_and(|e| e.last_used.elapsed() >= ENGINE_IDLE_UNLOAD)
                    {
                        alvr_common::debug!("Unloading idle speech recognition model");
                        *engine = None;
                    }
                }
            });
    });
}

fn preferred_backend() -> c_int {
    match backend_override() {
        BackendPref::Auto => TRANSCRIBE_BACKEND_AUTO,
        BackendPref::Cpu => TRANSCRIBE_BACKEND_CPU,
        BackendPref::Vulkan => TRANSCRIBE_BACKEND_VULKAN,
        BackendPref::Cuda => TRANSCRIBE_BACKEND_CUDA,
    }
}

fn load_engine(
    api: &'static Api,
    path: &Path,
    model_id: VoiceModelId,
    backend: c_int,
) -> Result<Engine> {
    let path_c = CString::new(
        path.to_str()
            .ok_or_else(|| anyhow!("model path is not valid UTF-8"))?,
    )?;

    let mut load_params: ModelLoadParams = unsafe { std::mem::zeroed() };
    unsafe { (api.model_load_params_init)(&mut load_params) };
    load_params.backend = backend;

    let mut model: *mut c_void = ptr::null_mut();
    let status = unsafe { (api.model_load_file)(path_c.as_ptr(), &load_params, &mut model) };
    if status != TRANSCRIBE_OK || model.is_null() {
        bail!(
            "failed to load {}: {}",
            model_id.display_name(),
            status_message(api, status)
        );
    }

    let mut session: *mut c_void = ptr::null_mut();
    let status = unsafe { (api.session_init)(model, ptr::null(), &mut session) };
    if status != TRANSCRIBE_OK || session.is_null() {
        unsafe { (api.model_free)(model) };
        bail!(
            "failed to create a session for {}: {}",
            model_id.display_name(),
            status_message(api, status)
        );
    }

    let supports_style =
        unsafe { (api.model_supports)(model, TRANSCRIBE_FEATURE_TRANSCRIPT_STYLE) };
    let backend_name = unsafe { cstr_to_string((api.model_backend)(model)) };
    alvr_common::info!(
        "Loaded {} on backend `{backend_name}`",
        model_id.display_name()
    );

    Ok(Engine {
        api,
        model,
        session,
        model_id,
        on_cpu: backend == TRANSCRIBE_BACKEND_CPU,
        supports_style,
        last_used: Instant::now(),
    })
}

/// Makes sure `slot` holds a loaded engine for `model_id`. A GPU load failure (driver problem,
/// out of VRAM) transparently falls back to the CPU backend.
fn ensure_engine(
    slot: &mut Option<Engine>,
    api: &'static Api,
    config_dir: &Path,
    model_id: VoiceModelId,
    force_cpu: bool,
) -> Result<()> {
    if slot
        .as_ref()
        .is_some_and(|e| e.model_id == model_id && (!force_cpu || e.on_cpu))
    {
        return Ok(());
    }
    *slot = None;

    let path = model_path(config_dir, model_id);
    let backend = if force_cpu {
        TRANSCRIBE_BACKEND_CPU
    } else {
        preferred_backend()
    };
    match load_engine(api, &path, model_id, backend) {
        Ok(engine) => *slot = Some(engine),
        Err(e) if backend != TRANSCRIBE_BACKEND_CPU => {
            alvr_common::warn!("GPU model load failed ({e:#}); falling back to CPU");
            *slot = Some(load_engine(api, &path, model_id, TRANSCRIBE_BACKEND_CPU)?);
        }
        Err(e) => return Err(e),
    }
    Ok(())
}

struct RunFailure {
    status: c_int,
    message: String,
}

fn run_engine(
    engine: &mut Engine,
    lang: VoiceLanguage,
    pcm: &[f32],
) -> std::result::Result<String, RunFailure> {
    let api = engine.api;
    let lang_c = lang.code().map(|c| CString::new(c).expect("static language code"));

    let mut params: RunParams = unsafe { std::mem::zeroed() };
    unsafe { (api.run_params_init)(&mut params) };
    // Dictation needs text only; skipping timestamps avoids extra work and unsupported-kind errors.
    params.timestamps = TRANSCRIBE_TIMESTAMPS_NONE;
    params.language = lang_c.as_ref().map_or(ptr::null(), |c| c.as_ptr());
    if engine.supports_style {
        // Dictation reads better without fillers and false starts.
        params.transcript_style = TRANSCRIBE_TRANSCRIPT_STYLE_CLEAN;
    }

    let status = unsafe {
        (api.run)(
            engine.session,
            pcm.as_ptr(),
            pcm.len() as c_int,
            &params,
        )
    };
    let partial_ok = status == TRANSCRIBE_ERR_OUTPUT_TRUNCATED
        || status == TRANSCRIBE_ERR_OUTPUT_REPETITION;
    if status != TRANSCRIBE_OK && !partial_ok {
        return Err(RunFailure {
            status,
            message: status_message(api, status),
        });
    }
    if partial_ok {
        alvr_common::warn!(
            "Transcript is incomplete: {}",
            status_message(api, status)
        );
    }

    let raw = unsafe { cstr_to_string((api.full_text)(engine.session)) };
    Ok(raw
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" "))
}

/// Loads the model in the background so it is ready by the time the user stops speaking.
pub fn prewarm(config_dir: &Path, model: VoiceModelId) {
    if !is_model_installed(config_dir, model) {
        return;
    }
    let config_dir = config_dir.to_path_buf();
    let _ = thread::Builder::new()
        .name("alvr-overlay-stt-prewarm".into())
        .spawn(move || {
            let Ok(api) = native_api(&config_dir) else {
                return;
            };
            spawn_idle_watcher();
            let mut slot = ENGINE.lock();
            match ensure_engine(&mut slot, api, &config_dir, model, false) {
                Ok(()) => {
                    if let Some(e) = slot.as_mut() {
                        e.last_used = Instant::now();
                    }
                }
                Err(e) => alvr_common::warn!("Speech model prewarm failed: {e:#}"),
            }
        });
}

/// Runs local STT on 16 kHz mono `f32` PCM using the chosen downloaded model.
pub fn transcribe_samples(
    config_dir: &Path,
    model: VoiceModelId,
    lang: VoiceLanguage,
    samples: &[f32],
) -> Result<String> {
    if !is_model_installed(config_dir, model) {
        bail!("Model {} is not downloaded yet", model.display_name());
    }
    if !model.supports_language(lang) {
        bail!(
            "{} does not support the selected recognition language; choose another model or set the language to Auto/English",
            model.display_name()
        );
    }
    if samples.is_empty() {
        return Ok(String::new());
    }

    // The library requires finite samples in [-1, 1].
    let pcm: Vec<f32> = samples
        .iter()
        .map(|s| if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 })
        .collect();

    let api = native_api(config_dir)?;
    spawn_idle_watcher();
    let mut slot = ENGINE.lock();

    for attempt in 0..2 {
        ensure_engine(&mut slot, api, config_dir, model, attempt == 1)?;
        let engine = slot.as_mut().expect("engine was just ensured");
        match run_engine(engine, lang, &pcm) {
            Ok(text) => {
                engine.last_used = Instant::now();
                return Ok(text);
            }
            Err(failure)
                if attempt == 0
                    && !engine.on_cpu
                    && matches!(failure.status, TRANSCRIBE_ERR_BACKEND | TRANSCRIBE_ERR_OOM) =>
            {
                alvr_common::warn!(
                    "GPU transcription failed ({}); retrying on CPU",
                    failure.message
                );
            }
            Err(failure) => bail!("transcription failed: {}", failure.message),
        }
    }
    bail!("transcription failed")
}

// ---------------------------------------------------------------------------------------------
// Microphone capture
// ---------------------------------------------------------------------------------------------

/// Lists available OS microphone input devices (includes Quest virtual mic when ALVR mic is active).
pub fn list_input_devices() -> Vec<String> {
    let host = cpal::default_host();
    let Ok(devices) = host.input_devices() else {
        return Vec::new();
    };
    devices
        .filter_map(|d| d.name().ok())
        .filter(|n| !n.is_empty())
        .collect()
}

/// Active microphone recorder capturing PCM audio via `cpal` into memory.
pub struct MicRecorder {
    _stream: cpal::Stream,
    samples: Arc<Mutex<Vec<f32>>>,
    sample_rate: u32,
}

// `cpal::Stream` is owned exclusively inside the voice recorder lifecycle on Windows WASAPI.
unsafe impl Send for MicRecorder {}

impl MicRecorder {
    pub fn start(preferred_device: Option<&str>) -> Result<Self> {
        let host = cpal::default_host();
        let device = if let Some(target) = preferred_device {
            host.input_devices()?
                .find(|d| d.name().ok().as_deref() == Some(target))
                .or_else(|| host.default_input_device())
        } else {
            host.default_input_device()
        }
        .ok_or_else(|| alvr_common::anyhow::anyhow!("No microphone input device found"))?;

        let supported = device
            .default_input_config()
            .context("failed to query default microphone format")?;
        let sample_rate = supported.sample_rate().0;
        let channels = supported.channels() as usize;
        let config: cpal::StreamConfig = supported.clone().into();
        let samples = Arc::new(Mutex::new(Vec::<f32>::with_capacity(sample_rate as usize * 10)));
        let buf_cb = Arc::clone(&samples);

        let err_fn = |err| {
            alvr_common::error!("Voice recorder stream error: {err}");
        };

        let stream = match supported.sample_format() {
            SampleFormat::F32 => device.build_input_stream(
                &config,
                move |data: &[f32], _| push_mono(&buf_cb, data, channels),
                err_fn,
                None,
            )?,
            SampleFormat::I16 => device.build_input_stream(
                &config,
                move |data: &[i16], _| {
                    let converted: Vec<f32> = data.iter().map(|s| s.to_sample::<f32>()).collect();
                    push_mono(&buf_cb, &converted, channels);
                },
                err_fn,
                None,
            )?,
            SampleFormat::U16 => device.build_input_stream(
                &config,
                move |data: &[u16], _| {
                    let converted: Vec<f32> = data.iter().map(|s| s.to_sample::<f32>()).collect();
                    push_mono(&buf_cb, &converted, channels);
                },
                err_fn,
                None,
            )?,
            other => bail!("Unsupported microphone sample format: {other:?}"),
        };

        stream.play().context("failed to start microphone capture")?;
        Ok(Self {
            _stream: stream,
            samples,
            sample_rate,
        })
    }

    /// Stops recording and returns the audio resampled to 16 kHz mono together with the
    /// recorded duration in seconds.
    pub fn stop_and_take_samples(self) -> (Vec<f32>, f32) {
        drop(self._stream);
        let raw = std::mem::take(&mut *self.samples.lock());
        let duration_secs = raw.len() as f32 / self.sample_rate.max(1) as f32;
        (resample_linear(&raw, self.sample_rate, 16_000), duration_secs)
    }
}

fn push_mono(dst: &Arc<Mutex<Vec<f32>>>, interleaved: &[f32], channels: usize) {
    let mut lock = dst.lock();
    // Cap at 60 seconds to prevent unbounded memory growth if left open accidentally.
    if lock.len() >= 48_000 * 60 {
        return;
    }
    if channels <= 1 {
        lock.extend_from_slice(interleaved);
    } else {
        let inv = 1.0 / channels as f32;
        for frame in interleaved.chunks_exact(channels) {
            let sum: f32 = frame.iter().copied().sum();
            lock.push(sum * inv);
        }
    }
}

pub fn resample_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == 0 || dst_rate == 0 {
        return Vec::new();
    }
    if src_rate == dst_rate {
        return input.to_vec();
    }
    let ratio = src_rate as f64 / dst_rate as f64;
    let out_len = ((input.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let src_pos = i as f64 * ratio;
        let idx = (src_pos.floor() as usize).min(input.len() - 1);
        let next = (idx + 1).min(input.len() - 1);
        let frac = (src_pos - idx as f64) as f32;
        out.push(input[idx] * (1.0 - frac) + input[next] * frac);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Dictation controller
// ---------------------------------------------------------------------------------------------

/// Stateful voice dictation controller owned by `OverlayServerRuntime`.
pub struct VoiceSessionController {
    recorder: Option<MicRecorder>,
    transcribing: Arc<std::sync::atomic::AtomicBool>,
}

impl Default for VoiceSessionController {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceSessionController {
    pub fn new() -> Self {
        Self {
            recorder: None,
            transcribing: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    pub fn stop_recording(&mut self) {
        self.recorder = None;
    }

    pub fn on_config_updated(&mut self, cfg: &OverlayHostConfig) {
        if !cfg.voice_enabled {
            self.stop_recording();
        }
    }

    pub fn is_busy(&self) -> bool {
        self.recorder.is_some()
            || self
                .transcribing
                .load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn current_status(&self, config_dir: &Path, cfg: &OverlayHostConfig) -> VoiceStatus {
        if self.recorder.is_some() {
            VoiceStatus::Listening
        } else if self
            .transcribing
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            VoiceStatus::Transcribing
        } else {
            idle_status_for_config(config_dir, cfg)
        }
    }

    /// Toggles dictation: Start listening -> Stop & transcribe asynchronously -> deliver text.
    pub fn toggle(
        &mut self,
        config_dir: PathBuf,
        cfg: &OverlayHostConfig,
        on_status: Arc<dyn Fn(VoiceStatus) + Send + Sync>,
        on_text: Arc<dyn Fn(String) + Send + Sync>,
    ) {
        if !cfg.voice_enabled {
            on_status(VoiceStatus::Disabled);
            return;
        }
        let Some(model) = cfg.voice_model else {
            on_status(VoiceStatus::NeedsModel);
            return;
        };
        if !is_model_installed(&config_dir, model) {
            on_status(VoiceStatus::NeedsModel);
            return;
        }
        if self
            .transcribing
            .load(std::sync::atomic::Ordering::Relaxed)
        {
            return;
        }

        if let Some(recorder) = self.recorder.take() {
            let (samples, secs) = recorder.stop_and_take_samples();
            if secs < 0.15 {
                on_status(VoiceStatus::Idle { model });
                return;
            }
            self.transcribing
                .store(true, std::sync::atomic::Ordering::Relaxed);
            on_status(VoiceStatus::Transcribing);
            let flag = Arc::clone(&self.transcribing);
            let lang = cfg.voice_language;
            let on_status_err = Arc::clone(&on_status);
            let flag_err = Arc::clone(&self.transcribing);
            let spawn_res = thread::Builder::new()
                .name("alvr-overlay-voice-stt".into())
                .spawn(move || {
                    let res = transcribe_samples(&config_dir, model, lang, &samples);
                    flag.store(false, std::sync::atomic::Ordering::Relaxed);
                    match res {
                        Ok(text) => {
                            if !text.is_empty() {
                                on_text(text);
                            }
                            on_status(VoiceStatus::Idle { model });
                        }
                        Err(e) => {
                            on_status(VoiceStatus::Error(format!("{e:#}")));
                        }
                    }
                });
            if let Err(e) = spawn_res {
                flag_err.store(false, std::sync::atomic::Ordering::Relaxed);
                on_status_err(VoiceStatus::Error(format!(
                    "Failed to spawn voice transcription thread: {e}"
                )));
            }
        } else {
            if !model.supports_language(cfg.voice_language) {
                on_status(VoiceStatus::Error(format!(
                    "{} does not support Japanese; pick another model or set the language to Auto/English",
                    model.short_name()
                )));
                return;
            }
            match MicRecorder::start(cfg.voice_mic_device.as_deref()) {
                Ok(rec) => {
                    self.recorder = Some(rec);
                    on_status(VoiceStatus::Listening);
                    // Load the model while the user is speaking.
                    prewarm(&config_dir, model);
                }
                Err(e) => {
                    on_status(VoiceStatus::Error(format!("Mic open failed: {e:#}")));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opt_in_voice_defaults_disabled_and_never_reports_installed_on_empty_dir() {
        let dir = std::env::temp_dir().join(format!(
            "alvr_overlay_voice_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let cfg = OverlayHostConfig::default();
        assert_eq!(idle_status_for_config(&dir, &cfg), VoiceStatus::Disabled);
        for &m in VoiceModelId::ALL {
            assert!(!is_model_installed(&dir, m));
        }

        let mut enabled_cfg = cfg;
        enabled_cfg.voice_enabled = true;
        assert_eq!(
            idle_status_for_config(&dir, &enabled_cfg),
            VoiceStatus::NeedsModel
        );
    }

    #[test]
    fn active_download_state_is_reported_as_downloading() {
        let dir = std::env::temp_dir().join(format!(
            "alvr_voice_download_state_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let cfg = OverlayHostConfig {
            voice_enabled: true,
            ..Default::default()
        };
        assert_eq!(idle_status_for_config(&dir, &cfg), VoiceStatus::NeedsModel);

        let state = VoiceDownloadState {
            model: VoiceModelId::WhisperSmall,
            progress: 0.42,
            pid: std::process::id(),
        };
        write_download_state(&dir, Some(&state)).unwrap();
        assert_eq!(
            idle_status_for_config(&dir, &cfg),
            VoiceStatus::Downloading {
                model: VoiceModelId::WhisperSmall,
                progress: 0.42,
            }
        );
        write_download_state(&dir, None).unwrap();
        assert_eq!(idle_status_for_config(&dir, &cfg), VoiceStatus::NeedsModel);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn linear_resampler_downsamples_to_16k() {
        let samples_48k: Vec<f32> = (0..480).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let resampled = resample_linear(&samples_48k, 48_000, 16_000);
        assert_eq!(resampled.len(), 160);
        assert!(resample_linear(&[], 48_000, 16_000).is_empty());
    }

    #[test]
    fn pinned_catalog_is_well_formed() {
        let is_sha256 = |s: &str| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit());
        for lane in RUNTIME_LANES {
            assert!(is_sha256(lane.sha256), "{}", lane.archive);
            assert!(lane.archive.contains(RUNTIME_VERSION), "{}", lane.archive);
            assert!(lane.archive.ends_with(".tar.gz"));
        }
        let mut files = std::collections::HashSet::new();
        for &m in VoiceModelId::ALL {
            let spec = model_spec(m);
            assert!(is_sha256(spec.sha256), "{m:?}");
            assert_eq!(spec.revision.len(), 40, "{m:?} must be pinned to a commit");
            assert!(spec.file.ends_with(".gguf"));
            assert!(spec.size > 100_000_000, "{m:?}");
            assert!(files.insert(spec.file), "duplicate model file {}", spec.file);
            assert!(model_url(&spec).contains(spec.revision));
        }
    }

    #[test]
    fn archive_paths_are_sanitized() {
        let ok = safe_relative_path(Path::new("transcribe-native-x/licenses/LICENSE"));
        assert_eq!(ok, Some(PathBuf::from("licenses").join("LICENSE")));
        assert_eq!(
            safe_relative_path(Path::new("top/transcribe.dll")),
            Some(PathBuf::from("transcribe.dll"))
        );
        assert_eq!(safe_relative_path(Path::new("top/../evil.dll")), None);
        assert_eq!(safe_relative_path(Path::new("../evil.dll")), None);
        assert_eq!(safe_relative_path(Path::new("top")), None);
        #[cfg(windows)]
        assert_eq!(safe_relative_path(Path::new(r"C:\evil.dll")), None);
        #[cfg(unix)]
        assert_eq!(safe_relative_path(Path::new("/etc/passwd")), None);
    }

    /// A tampered or truncated download must never receive its final file name.
    #[test]
    #[ignore = "needs network access"]
    fn download_with_wrong_sha256_is_rejected_and_cleaned_up() {
        let dir = std::env::temp_dir().join(format!("alvr_stt_hash_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let dest = dir.join("catalog.db.sha256");
        let url = format!("{RUNTIME_RELEASE_BASE}/catalog.db.sha256");

        let err = download_verified(&url, &dest, &"0".repeat(64), &|_, _| {}, "test").unwrap_err();
        assert!(format!("{err:#}").contains("SHA-256 mismatch"), "{err:#}");
        assert!(!dest.exists(), "mismatching file must not be installed");
        assert!(!dir.join("catalog.db.sha256.part").exists(), "partial file must be removed");

        // The digest published in the release for this asset is accepted.
        download_verified(
            &url,
            &dest,
            "c218d8f7cfed2ad3764a07880c8819df9cb0f0e093ec00fd1ed2e25a04488ab5",
            &|_, _| {},
            "test",
        )
        .unwrap();
        assert!(dest.is_file());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sha256_digest_formats_as_lower_hex() {
        let digest = format!("{:x}", Sha256::digest(b"abc"));
        assert_eq!(
            digest,
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    /// End-to-end check against the real runtime and model.
    ///
    /// Downloads the pinned runtime and model (verifying SHA-256), then transcribes a 16-bit mono
    /// WAV. Configure with:
    /// * `ALVR_STT_TEST_WAV`   - path to a 16-bit PCM mono WAV (any sample rate)
    /// * `ALVR_STT_TEST_MODEL` - `VoiceModelId` debug name, e.g. `WhisperSmall`
    /// * `ALVR_STT_TEST_LANG`  - optional: `ja` / `en` (default auto)
    /// * `ALVR_STT_TEST_DIR`   - optional persistent directory for downloads
    /// * `ALVR_STT_TEST_EXPECT` - optional substring the transcript must contain
    #[test]
    #[ignore = "downloads the runtime and a model; needs ALVR_STT_TEST_WAV"]
    fn live_transcribe_wav() {
        let wav_path = std::env::var("ALVR_STT_TEST_WAV").expect("ALVR_STT_TEST_WAV");
        let model_name = std::env::var("ALVR_STT_TEST_MODEL").unwrap_or_else(|_| "WhisperSmall".into());
        let model = VoiceModelId::ALL
            .iter()
            .copied()
            .find(|m| format!("{m:?}") == model_name)
            .unwrap_or_else(|| panic!("unknown model {model_name}"));
        let lang = match std::env::var("ALVR_STT_TEST_LANG").as_deref() {
            Ok("ja") => VoiceLanguage::Japanese,
            Ok("en") => VoiceLanguage::English,
            _ => VoiceLanguage::Auto,
        };
        let dir = std::env::var_os("ALVR_STT_TEST_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("alvr_stt_live_test"));

        let last = std::sync::Mutex::new(String::new());
        download_model(&dir, model, |p, stage| {
            let mut last = last.lock().unwrap();
            if *last != stage {
                eprintln!("[{:>3.0}%] {stage}", p.max(0.0) * 100.0);
                *last = stage.to_owned();
            }
        })
        .expect("download_model");
        assert!(is_model_installed(&dir, model));

        // Minimal 16-bit PCM mono WAV reader.
        let bytes = fs::read(&wav_path).unwrap();
        assert_eq!(&bytes[0..4], b"RIFF");
        let mut pos = 12;
        let (mut rate, mut data) = (16_000u32, &bytes[0..0]);
        while pos + 8 <= bytes.len() {
            let id = &bytes[pos..pos + 4];
            let len = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
            let body = &bytes[pos + 8..(pos + 8 + len).min(bytes.len())];
            if id == b"fmt " {
                assert_eq!(u16::from_le_bytes(body[0..2].try_into().unwrap()), 1, "PCM only");
                assert_eq!(u16::from_le_bytes(body[2..4].try_into().unwrap()), 1, "mono only");
                rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                assert_eq!(u16::from_le_bytes(body[14..16].try_into().unwrap()), 16);
            } else if id == b"data" {
                data = body;
            }
            pos += 8 + len + (len & 1);
        }
        let pcm: Vec<f32> = data
            .iter()
            .step_by(2)
            .zip(data.iter().skip(1).step_by(2))
            .map(|(&lo, &hi)| i16::from_le_bytes([lo, hi]) as f32 / 32768.0)
            .collect();
        let pcm = resample_linear(&pcm, rate, 16_000);

        let started = Instant::now();
        let text = transcribe_samples(&dir, model, lang, &pcm).expect("transcribe_samples");
        eprintln!(
            "{} ({:.1}s audio) -> {:?} in {:.2}s",
            model.display_name(),
            pcm.len() as f32 / 16_000.0,
            text,
            started.elapsed().as_secs_f32()
        );
        assert!(!text.is_empty(), "empty transcript");
        if let Ok(expect) = std::env::var("ALVR_STT_TEST_EXPECT") {
            assert!(text.contains(&expect), "{text:?} does not contain {expect:?}");
        }
    }
}
