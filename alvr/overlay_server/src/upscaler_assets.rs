//! Opt-in on-demand asset manager for PC-side VASS 1.3 neural upscaling.
//!
//! Downloads the pinned AmplifiedFrames release archive, verifies its SHA-256 digest, and extracts
//! only the VASS 1.3 model weights (FSL-1.1-MIT), precompiled Vulkan SPIR-V shaders (MIT), and
//! accompanying license notices into `<config_dir>/upscaler/vass_1_3/`.
//!
//! Strictly opt-in: nothing is ever downloaded unless the user explicitly triggers a download.

use alvr_common::anyhow::{Context, Result, anyhow, bail};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    time::Duration,
};

pub const VASS_RELEASE_TAG: &str = "v0.1.0-pre6";
pub const VASS_ARCHIVE_URL: &str =
    "https://github.com/hellcat-M18/AmplifiedFrames/releases/download/v0.1.0-pre6/AmplifiedFrames-v0.1.0-pre6.zip";
pub const VASS_ARCHIVE_SHA256: &str =
    "fefd7a5715813cd933080167dedee9f9785db9dc61c61416b79255896c3d4191";
pub const VASS_ARCHIVE_SIZE_BYTES: u64 = 30_084_417;

const VERIFIED_MARKER: &str = ".vass_1_3_verified";

const REQUIRED_REL_PATHS: &[&str] = &[
    "model.kvk",
    "meta.json",
    "kern_vk_spv/f16/load.spv",
    "kern_vk_spv/f16/warpHist.spv",
    "kern_vk_spv/f16/diff.spv",
    "kern_vk_spv/f16/entryH.spv",
    "kern_vk_spv/f16/botH.spv",
    "kern_vk_spv/f16/headH.spv",
    "kern_vk_spv/f16/entryCM.spv",
    "kern_vk_spv/f16/botCM.spv",
    "kern_vk_spv/f16/headCM.spv",
    "kern_vk_spv/f16/filterRcas.spv",
];

pub fn vass_assets_dir(config_dir: &Path) -> PathBuf {
    config_dir.join("upscaler").join("vass_1_3")
}

/// Checks locally whether the VASS 1.3 model weights and Vulkan SPIR-V shaders are installed.
/// Never touches the network.
pub fn is_vass_installed(config_dir: &Path) -> bool {
    let dir = vass_assets_dir(config_dir);
    if !dir.join(VERIFIED_MARKER).is_file() {
        return false;
    }
    REQUIRED_REL_PATHS.iter().all(|rel| dir.join(rel).is_file())
}

/// Deletes the installed VASS 1.3 assets from disk.
pub fn delete_vass_assets(config_dir: &Path) -> Result<()> {
    let dir = vass_assets_dir(config_dir);
    if dir.exists() {
        fs::remove_dir_all(&dir)
            .with_context(|| format!("failed to remove {}", dir.display()))?;
    }
    Ok(())
}

/// Downloads the pinned AmplifiedFrames release archive, verifies SHA-256, and extracts only
/// the VASS 1.3 model weights, SPIR-V shaders, and license notices into `vass_assets_dir`.
pub fn download_vass_assets(config_dir: &Path, mut on_progress: impl FnMut(f32)) -> Result<()> {
    let root = config_dir.join("upscaler");
    fs::create_dir_all(&root)
        .with_context(|| format!("failed to create {}", root.display()))?;

    let tmp_zip = root.join("vass_1_3_download.zip.tmp");
    let staging_dir = root.join("vass_1_3.staging");
    let final_dir = vass_assets_dir(config_dir);

    let _ = fs::remove_file(&tmp_zip);
    if staging_dir.exists() {
        let _ = fs::remove_dir_all(&staging_dir);
    }

    let result = (|| -> Result<()> {
        on_progress(0.0);

        let agent = ureq::Agent::new_with_config(
            ureq::config::Config::builder()
                .timeout_global(Some(Duration::from_secs(600)))
                .build(),
        );
        let response = agent
            .get(VASS_ARCHIVE_URL)
            .header("User-Agent", "ALVR-Overlay-Upscaler")
            .call()
            .with_context(|| format!("failed to GET {VASS_ARCHIVE_URL}"))?;

        let total_bytes = response
            .headers()
            .get("content-length")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(VASS_ARCHIVE_SIZE_BYTES)
            .max(1);

        let mut reader = response.into_body().into_reader();
        let mut out_file = File::create(&tmp_zip)
            .with_context(|| format!("failed to create {}", tmp_zip.display()))?;
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 64 * 1024];
        let mut downloaded: u64 = 0;

        loop {
            let n = reader.read(&mut buf)?;
            if n == 0 {
                break;
            }
            out_file.write_all(&buf[..n])?;
            hasher.update(&buf[..n]);
            downloaded += n as u64;
            on_progress(((downloaded as f32 / total_bytes as f32) * 0.85).clamp(0.0, 0.85));
        }
        out_file.flush()?;
        drop(out_file);

        let actual_hex = format!("{:x}", hasher.finalize());
        if actual_hex != VASS_ARCHIVE_SHA256 {
            bail!(
                "SHA-256 mismatch for AmplifiedFrames archive: expected {VASS_ARCHIVE_SHA256}, got {actual_hex}"
            );
        }

        on_progress(0.90);
        extract_vass_from_zip(&tmp_zip, &staging_dir)?;

        for rel in REQUIRED_REL_PATHS {
            if !staging_dir.join(rel).is_file() {
                bail!("expected file missing after extraction: {rel}");
            }
        }

        fs::write(
            staging_dir.join(VERIFIED_MARKER),
            format!("release={VASS_RELEASE_TAG}\nsha256={VASS_ARCHIVE_SHA256}\n"),
        )?;

        if final_dir.exists() {
            fs::remove_dir_all(&final_dir)
                .with_context(|| format!("failed to replace {}", final_dir.display()))?;
        }
        fs::rename(&staging_dir, &final_dir).with_context(|| {
            format!(
                "failed to move {} to {}",
                staging_dir.display(),
                final_dir.display()
            )
        })?;

        on_progress(1.0);
        Ok(())
    })();

    let _ = fs::remove_file(&tmp_zip);
    if result.is_err() && staging_dir.exists() {
        let _ = fs::remove_dir_all(&staging_dir);
    }
    result
}

fn map_archive_entry(raw_name: &str) -> Option<PathBuf> {
    let name = raw_name.replace('\\', "/");
    if name.contains("..") || name.ends_with('/') {
        return None;
    }

    if let Some(rest) = name.strip_prefix("AmplifiedFrames/models/sr/vass_1_3_tanfxaa/") {
        if !rest.is_empty() {
            return Some(PathBuf::from(rest));
        }
    }
    if let Some(rest) =
        name.strip_prefix("AmplifiedFrames/driver_amplified_frames/bin/win64/kern_vk_spv/")
    {
        if !rest.is_empty() {
            return Some(PathBuf::from("kern_vk_spv").join(rest));
        }
    }
    match name.as_str() {
        "AmplifiedFrames/LICENSE" => Some(PathBuf::from("LICENSE_CODE_MIT.txt")),
        "AmplifiedFrames/models/LICENSE.md" => Some(PathBuf::from("LICENSE_MODELS_FSL.md")),
        "AmplifiedFrames/models/README.md" => Some(PathBuf::from("MODELS_README.md")),
        _ => None,
    }
}

fn extract_vass_from_zip(zip_path: &Path, staging_dir: &Path) -> Result<()> {
    fs::create_dir_all(staging_dir)?;
    let file = File::open(zip_path)
        .with_context(|| format!("failed to open {}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| anyhow!("failed to read zip archive: {e}"))?;

    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| anyhow!("failed to read zip entry {i}: {e}"))?;
        let Some(rel_dest) = map_archive_entry(entry.name()) else {
            continue;
        };
        let dest = staging_dir.join(rel_dest);
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut out = File::create(&dest)
            .with_context(|| format!("failed to create {}", dest.display()))?;
        io::copy(&mut entry, &mut out)?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_only_vass_assets_and_blocks_traversal() {
        assert_eq!(
            map_archive_entry("AmplifiedFrames/models/sr/vass_1_3_tanfxaa/model.kvk"),
            Some(PathBuf::from("model.kvk"))
        );
        assert_eq!(
            map_archive_entry(
                "AmplifiedFrames/driver_amplified_frames/bin/win64/kern_vk_spv/f16/botCM.spv"
            ),
            Some(PathBuf::from("kern_vk_spv").join("f16/botCM.spv"))
        );
        assert_eq!(
            map_archive_entry("AmplifiedFrames/models/LICENSE.md"),
            Some(PathBuf::from("LICENSE_MODELS_FSL.md"))
        );
        assert_eq!(map_archive_entry("AmplifiedFrames/AmplifiedFrames.exe"), None);
        assert_eq!(
            map_archive_entry("AmplifiedFrames/models/sr/vass_1_3_tanfxaa/../evil.bin"),
            None
        );
    }
}
