//! Opt-in elevated input relay for the ALVR overlay. Launched by the ALVR Dashboard via UAC (or via
//! the opt-in no-UAC scheduled task) when "Allow operating administrator windows" is enabled; see
//! `win32::elevated_input` and `win32::helper_task`.
#![cfg_attr(windows, windows_subsystem = "windows")]

#[cfg(windows)]
fn main() {
    use alvr_overlay_server::win32::{elevated_input, helper_task};

    let mut args = std::env::args_os().skip(1);
    let mut config_dir = None;
    let mut user_sid = None;
    let mut install_task = false;
    let mut uninstall_task = false;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--config-dir") => config_dir = args.next().map(std::path::PathBuf::from),
            Some("--user-sid") => user_sid = args.next().and_then(|s| s.into_string().ok()),
            Some("--install-task") => install_task = true,
            Some("--uninstall-task") => uninstall_task = true,
            _ => {}
        }
    }
    let config_dir = config_dir.unwrap_or_else(|| {
        std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(|p| p.to_owned()))
            .unwrap_or_default()
    });

    let result = if uninstall_task {
        helper_task::uninstall_task_elevated()
    } else if install_task {
        match user_sid {
            Some(sid) => helper_task::install_task_elevated(&config_dir, &sid),
            None => Err(alvr_common::anyhow::anyhow!("--user-sid is required")),
        }
    } else {
        elevated_input::run_helper(config_dir)
    };
    if let Err(e) = result {
        eprintln!("alvr_overlay_input_helper: {e:#}");
        std::process::exit(1);
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("alvr_overlay_input_helper is only supported on Windows");
}
