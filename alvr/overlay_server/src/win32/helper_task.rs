//! Opt-in "start without UAC" mode for the elevated input helper
//! (`OverlayHostConfig::elevated_input_helper_no_uac`).
//!
//! Registering (one UAC prompt) copies the helper into an admin-only folder under Program Files and
//! creates an on-demand Task Scheduler task that runs that copy with highest privileges as the
//! current user. Afterwards the non-elevated Dashboard can start the helper with `schtasks /run`
//! without any UAC prompt. The copy lives in Program Files so that user-level processes cannot
//! replace the executable the task elevates.

use super::elevated_input::launch_elevated_helper_with_args;
use alvr_common::anyhow::{Context, Result, bail};
use std::{
    fs,
    os::windows::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

pub const TASK_NAME: &str = r"ALVR\Overlay Input Helper";
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

/// Admin-only location of the helper copy started by the scheduled task.
pub fn installed_helper_exe() -> PathBuf {
    let program_files =
        std::env::var_os("ProgramFiles").map_or_else(|| PathBuf::from(r"C:\Program Files"), PathBuf::from);
    program_files
        .join("ALVR")
        .join("OverlayInputHelper")
        .join(alvr_filesystem::overlay_input_helper_fname())
}

fn schtasks(args: &[&str]) -> Result<bool> {
    let status = Command::new("schtasks.exe")
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .creation_flags(CREATE_NO_WINDOW)
        .status()
        .context("failed to run schtasks.exe")?;
    Ok(status.success())
}

/// Returns `true` if the no-UAC task is registered.
pub fn is_task_installed() -> bool {
    installed_helper_exe().is_file() && schtasks(&["/query", "/tn", TASK_NAME]).unwrap_or(false)
}

/// Returns `true` if the installed helper copy differs from the one bundled with this build.
pub fn is_installed_copy_outdated(executables_dir: &Path) -> bool {
    match (
        fs::read(executables_dir.join(alvr_filesystem::overlay_input_helper_fname())),
        fs::read(installed_helper_exe()),
    ) {
        (Ok(bundled), Ok(installed)) => bundled != installed,
        _ => false,
    }
}

/// Starts the helper through the scheduled task, without a UAC prompt.
pub fn run_task() -> Result<()> {
    if !schtasks(&["/run", "/tn", TASK_NAME])? {
        bail!("failed to start the scheduled task \"{TASK_NAME}\"");
    }
    Ok(())
}

/// Registers (or updates) the task. Shows one UAC prompt; blocks until it is answered.
pub fn request_install(executables_dir: &Path, config_dir: &Path, user_sid: &str) -> Result<()> {
    let config = config_dir.to_string_lossy();
    launch_elevated_helper_with_args(
        executables_dir,
        &format!(
            "--install-task --user-sid {user_sid} --config-dir \"{}\"",
            config.trim_end_matches('\\')
        ),
        true,
    )?;
    if !is_task_installed() {
        bail!("registering the scheduled task failed");
    }
    Ok(())
}

/// Removes the task and the Program Files copy. Shows one UAC prompt; blocks until answered.
pub fn request_uninstall(executables_dir: &Path) -> Result<()> {
    launch_elevated_helper_with_args(executables_dir, "--uninstall-task", true)?;
    if is_task_installed() {
        bail!("removing the scheduled task failed");
    }
    Ok(())
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn task_xml(exe: &Path, config_dir: &Path, user_sid: &str) -> String {
    let args = format!(
        "--config-dir \"{}\"",
        config_dir.to_string_lossy().trim_end_matches('\\')
    );
    format!(
        r#"<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo>
    <Description>Relays ALVR overlay VR input to windows running as administrator. Started on demand by the ALVR Dashboard (opt-in).</Description>
  </RegistrationInfo>
  <Principals>
    <Principal id="Author">
      <UserId>{sid}</UserId>
      <LogonType>InteractiveToken</LogonType>
      <RunLevel>HighestAvailable</RunLevel>
    </Principal>
  </Principals>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <AllowHardTerminate>true</AllowHardTerminate>
    <StartWhenAvailable>false</StartWhenAvailable>
    <AllowStartOnDemand>true</AllowStartOnDemand>
    <Enabled>true</Enabled>
    <Hidden>false</Hidden>
    <ExecutionTimeLimit>PT0S</ExecutionTimeLimit>
    <Priority>7</Priority>
    <IdleSettings>
      <StopOnIdleEnd>false</StopOnIdleEnd>
      <RestartOnIdle>false</RestartOnIdle>
    </IdleSettings>
  </Settings>
  <Actions Context="Author">
    <Exec>
      <Command>{cmd}</Command>
      <Arguments>{args}</Arguments>
    </Exec>
  </Actions>
</Task>
"#,
        sid = xml_escape(user_sid),
        cmd = xml_escape(&exe.to_string_lossy()),
        args = xml_escape(&args),
    )
}

fn is_valid_sid(sid: &str) -> bool {
    sid.starts_with("S-1-") && sid.chars().all(|c| c.is_ascii_digit() || c == '-' || c == 'S')
}

/// Elevated part of `request_install`, run by the helper started with `--install-task`.
pub fn install_task_elevated(config_dir: &Path, user_sid: &str) -> Result<()> {
    if !is_valid_sid(user_sid) {
        bail!("invalid user SID {user_sid}");
    }
    let source = std::env::current_exe()?;
    let target = installed_helper_exe();
    // Stop a running copy so the executable can be replaced.
    let _ = schtasks(&["/end", "/tn", TASK_NAME]);
    fs::create_dir_all(target.parent().unwrap())?;
    let mut copied = false;
    for _ in 0..20 {
        if fs::copy(&source, &target).is_ok() {
            copied = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    if !copied {
        bail!("failed to copy the helper to {}", target.display());
    }

    let xml_path = std::env::temp_dir().join(format!(
        "alvr_overlay_input_helper_task_{}.xml",
        std::process::id()
    ));
    let mut bytes = vec![0xFF, 0xFE];
    for unit in task_xml(&target, config_dir, user_sid).encode_utf16() {
        bytes.extend_from_slice(&unit.to_le_bytes());
    }
    fs::write(&xml_path, bytes)?;
    let xml_arg = xml_path.to_string_lossy().into_owned();
    let ok = schtasks(&["/create", "/tn", TASK_NAME, "/xml", &xml_arg, "/f"]);
    let _ = fs::remove_file(&xml_path);
    if !ok? {
        bail!("schtasks /create failed");
    }
    Ok(())
}

/// Elevated part of `request_uninstall`, run by the helper started with `--uninstall-task`.
pub fn uninstall_task_elevated() -> Result<()> {
    let _ = schtasks(&["/end", "/tn", TASK_NAME]);
    let _ = schtasks(&["/delete", "/tn", TASK_NAME, "/f"]);
    let target = installed_helper_exe();
    for _ in 0..20 {
        if !target.exists() || fs::remove_file(&target).is_ok() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    if let Some(dir) = target.parent() {
        let _ = fs::remove_dir(dir);
        if let Some(parent) = dir.parent() {
            let _ = fs::remove_dir(parent);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn task_xml_escapes_paths_and_uses_highest_privileges() {
        let xml = task_xml(
            Path::new(r"C:\Program Files\ALVR\a&b.exe"),
            Path::new(r"D:\ALVR <x>\"),
            "S-1-5-21-1-2-3-1001",
        );
        assert!(xml.contains(r"C:\Program Files\ALVR\a&amp;b.exe"));
        assert!(xml.contains(r"--config-dir &quot;D:\ALVR &lt;x&gt;&quot;"));
        assert!(xml.contains("<RunLevel>HighestAvailable</RunLevel>"));
        assert!(xml.contains("<UserId>S-1-5-21-1-2-3-1001</UserId>"));
        assert!(is_valid_sid("S-1-5-21-1-2-3-1001"));
        assert!(!is_valid_sid("S-1-5\" /evil"));
    }

    /// Validates the task XML against Task Scheduler without admin rights by registering a
    /// least-privilege variant under a temporary name.
    #[test]
    #[ignore = "registers a temporary scheduled task"]
    fn task_xml_is_accepted_by_task_scheduler() {
        let sid = super::super::elevated_input::current_user_sid_string().unwrap();
        let xml = task_xml(Path::new(r"C:\Windows\System32\cmd.exe"), Path::new(r"C:\tmp"), &sid)
            .replace("HighestAvailable", "LeastPrivilege");
        let path = std::env::temp_dir().join("alvr_task_xml_test.xml");
        let mut bytes = vec![0xFF, 0xFE];
        for unit in xml.encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        fs::write(&path, bytes).unwrap();
        let name = r"ALVR\XmlValidationTest";
        let ok = schtasks(&["/create", "/tn", name, "/xml", &path.to_string_lossy(), "/f"]).unwrap();
        let _ = schtasks(&["/delete", "/tn", name, "/f"]);
        let _ = fs::remove_file(&path);
        assert!(ok, "schtasks rejected the task XML");
    }
}
