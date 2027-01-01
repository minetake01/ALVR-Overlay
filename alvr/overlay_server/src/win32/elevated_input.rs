//! Opt-in elevated input relay (`OverlayHostConfig::elevated_input_helper`).
//!
//! The overlay server runs inside SteamVR's `vrserver.exe` at medium integrity, so Windows UIPI
//! silently drops `SendInput` events aimed at windows of elevated (administrator) processes.
//! When the user opts in, the ALVR Dashboard launches `alvr_overlay_input_helper.exe` through a UAC
//! prompt. The elevated helper owns a local named pipe and replays the pointer/touch/keyboard events
//! it receives from the overlay server at high integrity.
//!
//! Safeguards:
//! - The helper only runs while the opt-in setting is enabled and exits as soon as it is disabled.
//! - The pipe rejects remote clients, is limited to the current user + session, and the helper
//!   only accepts clients whose image is `vrserver.exe`.
//! - The overlay server only forwards input to a pipe server whose image is the helper executable
//!   shipped next to the streamer, so a squatting process cannot capture VR keyboard input.

use crate::{
    host_config::load_host_config,
    traits::{DesktopTouchEvent, InputInjector, InputRelayControl},
    win32::input::Win32InputInjector,
};
use alvr_common::anyhow::{Context, Result, anyhow, bail};
use alvr_overlay_protocol::{OverlayKeyEvent, OverlayPointerEvent};
use serde::{Deserialize, Serialize};
use std::{
    ffi::OsString,
    fs::File,
    io::{Read, Write},
    mem::ManuallyDrop,
    os::windows::{
        ffi::OsStringExt,
        io::{FromRawHandle, OwnedHandle},
    },
    path::{Path, PathBuf},
    thread,
    time::Duration,
};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
};
use windows::{
    Win32::{
        Foundation::{
            CloseHandle, ERROR_CANCELLED, ERROR_FILE_NOT_FOUND, ERROR_PIPE_CONNECTED,
            GENERIC_WRITE, GetLastError, HANDLE, HLOCAL, LocalFree,
        },
        Security::{
            Authorization::{
                ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW,
                SDDL_REVISION_1,
            },
            GetTokenInformation, PSECURITY_DESCRIPTOR, SECURITY_ATTRIBUTES, TOKEN_QUERY,
            TOKEN_USER, TokenUser,
        },
        Storage::FileSystem::{
            CreateFileW, FILE_FLAG_FIRST_PIPE_INSTANCE, FILE_FLAGS_AND_ATTRIBUTES, FILE_READ_ATTRIBUTES,
            FILE_SHARE_NONE, OPEN_EXISTING, PIPE_ACCESS_INBOUND,
        },
        System::{
            Com::{COINIT_APARTMENTTHREADED, COINIT_DISABLE_OLE1DDE, CoInitializeEx},
            Pipes::{
                ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe,
                GetNamedPipeClientProcessId, GetNamedPipeServerProcessId, PIPE_READMODE_BYTE,
                PIPE_REJECT_REMOTE_CLIENTS, PIPE_TYPE_BYTE, PIPE_WAIT, WaitNamedPipeW,
            },
            RemoteDesktop::ProcessIdToSessionId,
            Threading::{
                GetCurrentProcess, GetCurrentProcessId, GetExitCodeProcess, INFINITE, OpenProcess,
                OpenProcessToken, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
                QueryFullProcessImageNameW, WaitForSingleObject,
            },
        },
        UI::{
            HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext},
            Shell::{SEE_MASK_NOASYNC, SEE_MASK_NOCLOSEPROCESS, SHELLEXECUTEINFOW, ShellExecuteExW},
            WindowsAndMessaging::SW_HIDE,
        },
    },
    core::{HSTRING, PCWSTR, PWSTR, w},
};

/// Only `vrserver.exe` (which hosts the ALVR driver and overlay server) may drive the helper.
const ALLOWED_CLIENT_EXE: &str = "vrserver.exe";
const MAX_MESSAGE_BYTES: usize = 1 << 20;
const CONFIG_POLL_INTERVAL: Duration = Duration::from_secs(2);

/// Increase whenever [`HelperMessage`] or a type it contains changes. A helper left running from
/// another build drops the connection, and input with it, on messages it does not know. With the
/// version in the pipe name it is not found at all: input is injected locally and the Dashboard
/// starts the matching helper.
const PROTOCOL_VERSION: u32 = 2;

#[derive(Serialize, Deserialize, Debug)]
pub enum HelperMessage {
    Pointer {
        event: OverlayPointerEvent,
        rect: (i32, i32, u32, u32),
    },
    Touch(DesktopTouchEvent),
    Key(OverlayKeyEvent),
}

fn current_session_id() -> u32 {
    let mut session = 0;
    unsafe {
        let _ = ProcessIdToSessionId(GetCurrentProcessId(), &mut session);
    }
    session
}

/// Per Windows session pipe name so helpers of different logged-on users never collide.
fn pipe_name() -> String {
    format!(
        r"\\.\pipe\alvr_overlay_input_helper_v{PROTOCOL_VERSION}_s{}",
        current_session_id()
    )
}

fn process_image_path(pid: u32) -> Result<PathBuf> {
    let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) }
        .with_context(|| format!("OpenProcess({pid}) failed"))?;
    let mut buf = vec![0u16; 32768];
    let mut len = buf.len() as u32;
    let res = unsafe {
        QueryFullProcessImageNameW(process, PROCESS_NAME_WIN32, PWSTR(buf.as_mut_ptr()), &mut len)
    };
    unsafe {
        let _ = CloseHandle(process);
    }
    res.with_context(|| format!("QueryFullProcessImageNameW({pid}) failed"))?;
    Ok(PathBuf::from(OsString::from_wide(&buf[..len as usize])))
}

fn same_path(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a.to_string_lossy().eq_ignore_ascii_case(&b.to_string_lossy()),
    }
}

fn file_name_is(path: &Path, expected: &str) -> bool {
    path.file_name()
        .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case(expected))
}

/// Returns `true` while an elevated input helper owns the pipe of this Windows session.
pub fn is_helper_running() -> bool {
    let name = HSTRING::from(pipe_name());
    if unsafe { WaitNamedPipeW(&name, 1) }.as_bool() {
        return true;
    }
    // A busy (connected) instance times out instead of reporting "not found".
    let err = unsafe { GetLastError() };
    err != ERROR_FILE_NOT_FOUND
}

/// Launches the helper elevated via the UAC "runas" verb. Blocks until the UAC prompt is answered,
/// so call it off the UI thread.
pub fn launch_elevated_helper(executables_dir: &Path, config_dir: &Path) -> Result<()> {
    let config_dir_str = config_dir.to_string_lossy();
    launch_elevated_helper_with_args(
        executables_dir,
        &format!("--config-dir \"{}\"", config_dir_str.trim_end_matches('\\')),
        false,
    )
}

/// Runs the bundled helper elevated with `params`. With `wait_for_exit`, blocks until the helper
/// process exits and fails if it returned a non-zero exit code.
pub fn launch_elevated_helper_with_args(
    executables_dir: &Path,
    params: &str,
    wait_for_exit: bool,
) -> Result<()> {
    let exe = executables_dir.join(alvr_filesystem::overlay_input_helper_fname());
    if !exe.is_file() {
        bail!("{} not found", exe.display());
    }
    let params = HSTRING::from(params);
    let file = HSTRING::from(exe.as_os_str());
    unsafe {
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    }
    let mut info = SHELLEXECUTEINFOW {
        cbSize: std::mem::size_of::<SHELLEXECUTEINFOW>() as u32,
        fMask: SEE_MASK_NOASYNC | if wait_for_exit { SEE_MASK_NOCLOSEPROCESS } else { 0 },
        lpVerb: w!("runas"),
        lpFile: PCWSTR(file.as_ptr()),
        lpParameters: PCWSTR(params.as_ptr()),
        nShow: SW_HIDE.0,
        ..Default::default()
    };
    match unsafe { ShellExecuteExW(&mut info) } {
        Ok(()) => {}
        Err(e) if e.code() == ERROR_CANCELLED.to_hresult() => {
            bail!("the administrator (UAC) prompt was declined")
        }
        Err(e) => return Err(anyhow!("failed to launch {}: {e}", exe.display())),
    }
    if wait_for_exit && !info.hProcess.is_invalid() {
        let mut code = 1u32;
        unsafe {
            WaitForSingleObject(info.hProcess, INFINITE);
            let _ = GetExitCodeProcess(info.hProcess, &mut code);
            let _ = CloseHandle(info.hProcess);
        }
        if code != 0 {
            bail!("the elevated helper failed (exit code {code})");
        }
    }
    Ok(())
}

/// Client side used by the overlay server inside `vrserver.exe`.
pub struct HelperClient {
    pipe: File,
}

impl HelperClient {
    /// Connects to the helper and verifies that the pipe server is `expected_helper_exe`.
    pub fn connect(expected_helper_exe: &Path) -> Result<Self> {
        let name = HSTRING::from(pipe_name());
        let handle = unsafe {
            CreateFileW(
                &name,
                // FILE_READ_ATTRIBUTES is needed by GetNamedPipeServerProcessId.
                GENERIC_WRITE.0 | FILE_READ_ATTRIBUTES.0,
                FILE_SHARE_NONE,
                None,
                OPEN_EXISTING,
                FILE_FLAGS_AND_ATTRIBUTES(0),
                None,
            )
        }
        .context("elevated input helper pipe is not available")?;
        let pipe = File::from(unsafe { OwnedHandle::from_raw_handle(handle.0) });

        let mut server_pid = 0;
        unsafe { GetNamedPipeServerProcessId(handle, &mut server_pid) }
            .context("GetNamedPipeServerProcessId failed")?;
        let server_exe = process_image_path(server_pid)?;
        // The opt-in no-UAC scheduled task runs an admin-only copy under Program Files.
        if !same_path(&server_exe, expected_helper_exe)
            && !same_path(&server_exe, &super::helper_task::installed_helper_exe())
        {
            bail!(
                "refusing to forward input to unexpected pipe server {}",
                server_exe.display()
            );
        }
        Ok(Self { pipe })
    }

    pub fn send(&mut self, msg: &HelperMessage) -> Result<()> {
        let json = serde_json::to_vec(msg)?;
        let mut frame = Vec::with_capacity(json.len() + 4);
        frame.extend_from_slice(&(json.len() as u32).to_le_bytes());
        frame.extend_from_slice(&json);
        self.pipe.write_all(&frame)?;
        Ok(())
    }
}

const RECONNECT_INTERVAL: Duration = Duration::from_secs(2);

/// Overlay server input backend: injects locally with `SendInput`, or, while the opt-in elevated
/// relay is enabled and its helper is running, forwards everything to the helper so elevated
/// windows can be operated too. Falls back to local injection whenever the helper is unavailable.
pub struct RelayInputInjector {
    local: Win32InputInjector,
    helper_exe: PathBuf,
    relay_enabled: Arc<AtomicBool>,
    observed_enabled: bool,
    client: Option<HelperClient>,
    last_connect_attempt: Option<std::time::Instant>,
}

/// Control handle shared with the generic runtime so the elevation concept stays out of
/// [`InputInjector`].
pub struct RelayControl {
    enabled: Arc<AtomicBool>,
}

impl InputRelayControl for RelayControl {
    fn set_elevated_relay(&mut self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Relaxed);
    }
}

impl RelayInputInjector {
    pub fn new_with_control(executables_dir: &Path) -> (Self, RelayControl) {
        let enabled = Arc::new(AtomicBool::new(false));
        let injector = Self {
            local: Win32InputInjector::new(),
            helper_exe: executables_dir.join(alvr_filesystem::overlay_input_helper_fname()),
            relay_enabled: Arc::clone(&enabled),
            observed_enabled: false,
            client: None,
            last_connect_attempt: None,
        };
        (injector, RelayControl { enabled })
    }

    fn relay(&mut self, msg: &HelperMessage) -> bool {
        let enabled = self.relay_enabled.load(Ordering::Relaxed);
        if enabled != self.observed_enabled {
            self.observed_enabled = enabled;
            self.last_connect_attempt = None;
            if !enabled {
                // Dropping the pipe makes the helper release keys it still holds.
                self.client = None;
            }
        }
        if !enabled {
            return false;
        }
        if self.client.is_none() {
            let now = std::time::Instant::now();
            if self
                .last_connect_attempt
                .is_some_and(|t| now.duration_since(t) < RECONNECT_INTERVAL)
            {
                return false;
            }
            self.last_connect_attempt = Some(now);
            match HelperClient::connect(&self.helper_exe) {
                Ok(mut client) => {
                    alvr_common::info!("Connected to elevated overlay input helper");
                    // Keys held down by local injection (e.g. a held Win key) become the helper's
                    // responsibility, so their release is sent exactly once and a hold survives
                    // the switch. Re-sending key-down is harmless (looks like key auto-repeat).
                    let held = self.local.take_held_keys();
                    let handed_over = held.iter().all(|&vk| {
                        client
                            .send(&HelperMessage::Key(OverlayKeyEvent::VirtualKey {
                                vk,
                                pressed: true,
                            }))
                            .is_ok()
                    });
                    if !handed_over {
                        self.local.restore_held_keys(held);
                        return false;
                    }
                    // A contact cannot change its injecting process, so a press spanning the switch
                    // ends here; its remaining events are ignored by the helper.
                    if let Err(e) = self.local.lift_touches() {
                        alvr_common::warn!("Lifting touches for the elevated helper failed: {e:#}");
                    }
                    self.client = Some(client);
                }
                Err(e) => {
                    alvr_common::debug!("Elevated overlay input helper unavailable: {e:#}");
                    return false;
                }
            }
        }
        if let Some(client) = &mut self.client
            && client.send(msg).is_ok()
        {
            return true;
        }
        self.client = None;
        false
    }
}

impl InputInjector for RelayInputInjector {
    fn inject_pointer(
        &mut self,
        event: OverlayPointerEvent,
        target_desktop_rect: (i32, i32, u32, u32),
    ) -> Result<()> {
        if self.relay(&HelperMessage::Pointer {
            event,
            rect: target_desktop_rect,
        }) {
            return Ok(());
        }
        self.local.inject_pointer(event, target_desktop_rect)
    }

    fn inject_touch(&mut self, event: DesktopTouchEvent) -> Result<()> {
        if self.relay(&HelperMessage::Touch(event)) {
            return Ok(());
        }
        self.local.inject_touch(event)
    }

    fn inject_key(&mut self, event: OverlayKeyEvent) -> Result<()> {
        if self.relay(&HelperMessage::Key(event.clone())) {
            return Ok(());
        }
        self.local.inject_key(event)
    }

}

pub fn current_user_sid_string() -> Result<String> {
    unsafe {
        let mut token = HANDLE::default();
        OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token)?;
        let mut len = 0u32;
        let _ = GetTokenInformation(token, TokenUser, None, 0, &mut len);
        let mut buf = vec![0u64; (len as usize).div_ceil(8).max(1)];
        let res = GetTokenInformation(
            token,
            TokenUser,
            Some(buf.as_mut_ptr().cast()),
            (buf.len() * 8) as u32,
            &mut len,
        );
        let _ = CloseHandle(token);
        res?;
        let user = &*(buf.as_ptr() as *const TOKEN_USER);
        let mut sid_str = PWSTR::null();
        ConvertSidToStringSidW(user.User.Sid, &mut sid_str)?;
        let sid = sid_str.to_string();
        let _ = LocalFree(Some(HLOCAL(sid_str.0.cast())));
        Ok(sid?)
    }
}

fn verify_client(pipe: HANDLE) -> Result<()> {
    let mut pid = 0;
    unsafe { GetNamedPipeClientProcessId(pipe, &mut pid) }
        .context("GetNamedPipeClientProcessId failed")?;
    let mut session = u32::MAX;
    unsafe { ProcessIdToSessionId(pid, &mut session) }?;
    if session != current_session_id() {
        bail!("client {pid} belongs to another Windows session");
    }
    let exe = process_image_path(pid)?;
    if !file_name_is(&exe, ALLOWED_CLIENT_EXE) {
        bail!("rejected client {}", exe.display());
    }
    Ok(())
}

fn serve_client(pipe: HANDLE) {
    // The pipe handle is reused for the next client, so never close it here.
    let file = ManuallyDrop::new(unsafe { File::from_raw_handle(pipe.0) });
    let mut reader: &File = &file;
    // Dropped at the end of the session: releases keys still held by this client.
    let mut injector = Win32InputInjector::new();
    let mut len_buf = [0u8; 4];
    while reader.read_exact(&mut len_buf).is_ok() {
        let len = u32::from_le_bytes(len_buf) as usize;
        if len > MAX_MESSAGE_BYTES {
            break;
        }
        let mut buf = vec![0u8; len];
        if reader.read_exact(&mut buf).is_err() {
            break;
        }
        let Ok(msg) = serde_json::from_slice::<HelperMessage>(&buf) else {
            break;
        };
        let _ = match msg {
            HelperMessage::Pointer { event, rect } => injector.inject_pointer(event, rect),
            HelperMessage::Touch(event) => injector.inject_touch(event),
            HelperMessage::Key(event) => injector.inject_key(event),
        };
    }
}

/// Entry point of `alvr_overlay_input_helper.exe`. Exits immediately unless the opt-in setting is
/// enabled, and afterwards as soon as it gets disabled.
pub fn run_helper(config_dir: PathBuf) -> Result<()> {
    if !load_host_config(&config_dir).elevated_input_helper {
        return Ok(());
    }
    // Absolute SendInput coordinates must match the per-monitor-aware overlay capture.
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }

    {
        let config_dir = config_dir.clone();
        thread::spawn(move || {
            loop {
                thread::sleep(CONFIG_POLL_INTERVAL);
                if !load_host_config(&config_dir).elevated_input_helper {
                    std::process::exit(0);
                }
            }
        });
    }

    // SYSTEM, Administrators and the current user only; medium integrity label so the
    // non-elevated vrserver.exe of the same user can open it for writing.
    let sddl = HSTRING::from(format!(
        "D:P(A;;GA;;;SY)(A;;GA;;;BA)(A;;GRGW;;;{})S:(ML;;NW;;;ME)",
        current_user_sid_string()?
    ));
    let mut sd = PSECURITY_DESCRIPTOR::default();
    unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(&sddl, SDDL_REVISION_1, &mut sd, None)
    }
    .context("failed to build pipe security descriptor")?;
    let sa = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: sd.0,
        bInheritHandle: false.into(),
    };

    let name = HSTRING::from(pipe_name());
    let pipe = unsafe {
        CreateNamedPipeW(
            &name,
            PIPE_ACCESS_INBOUND | FILE_FLAG_FIRST_PIPE_INSTANCE,
            PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT | PIPE_REJECT_REMOTE_CLIENTS,
            1,
            0,
            64 * 1024,
            0,
            Some(&sa),
        )
    };
    if pipe.is_invalid() {
        // Most likely another helper instance already owns the pipe.
        return Ok(());
    }

    loop {
        match unsafe { ConnectNamedPipe(pipe, None) } {
            Ok(()) => {}
            Err(e) if e.code() == ERROR_PIPE_CONNECTED.to_hresult() => {}
            Err(_) => {
                thread::sleep(Duration::from_millis(200));
                continue;
            }
        }
        if verify_client(pipe).is_ok() {
            serve_client(pipe);
        }
        unsafe {
            let _ = DisconnectNamedPipe(pipe);
        }
    }
}
