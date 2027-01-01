use alvr_filesystem::{self as afs, Layout};
use std::{
    env,
    fmt::{self, Display, Formatter},
    fs,
    path::PathBuf,
    vec,
};
use xshell::{Shell, cmd};

#[derive(Clone, Copy)]
pub enum Profile {
    Debug,
    Release,
    Distribution,
}

impl Display for Profile {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        let string = match self {
            Profile::Distribution => "distribution",
            Profile::Release => "release",
            Profile::Debug => "debug",
        };
        write!(f, "{string}")
    }
}

pub fn build_server_lib(profile: Profile, root: Option<String>, reproducible: bool) {
    let sh = Shell::new().unwrap();

    let mut flags = vec![];
    match profile {
        Profile::Distribution => {
            flags.push("--profile");
            flags.push("distribution");
        }
        Profile::Release => flags.push("--release"),
        Profile::Debug => (),
    }
    if reproducible {
        flags.push("--locked");
    }
    let flags_ref = &flags;

    let artifacts_dir = afs::target_dir().join(profile.to_string());

    let build_dir = afs::build_dir().join("alvr_server_core");
    sh.create_dir(&build_dir).unwrap();

    if let Some(root) = root {
        sh.set_var("ALVR_ROOT_DIR", root);
    }

    let _push_guard = sh.push_dir(afs::crate_dir("server_core"));
    cmd!(sh, "cargo build {flags_ref...}").run().unwrap();

    sh.copy_file(
        artifacts_dir.join(afs::dynlib_fname("alvr_server_core")),
        &build_dir,
    )
    .unwrap();

    if cfg!(windows) {
        sh.copy_file(artifacts_dir.join("alvr_server_core.pdb"), &build_dir)
            .unwrap();
    }

    let out = build_dir.join("alvr_server_core.h");
    cmd!(sh, "cbindgen --output {out}").run().unwrap();
}

pub fn build_streamer(
    profile: Profile,
    gpl: bool,
    root: Option<String>,
    reproducible: bool,
    profiling: bool,
    keep_config: bool,
) {
    let sh = Shell::new().unwrap();

    let build_layout = Layout::new(&afs::streamer_build_dir());

    let mut common_flags = vec![];
    match profile {
        Profile::Distribution => {
            common_flags.push("--profile");
            common_flags.push("distribution");
        }
        Profile::Release => common_flags.push("--release"),
        Profile::Debug => (),
    }
    if reproducible {
        common_flags.push("--locked");
    }

    let artifacts_dir = if cfg!(all(windows, target_arch = "aarch64")) {
        // Fix for cross compilation
        const TARGET: &str = "x86_64-pc-windows-msvc";

        common_flags.push("--target");
        common_flags.push(TARGET);

        afs::target_dir().join(TARGET).join(profile.to_string())
    } else {
        afs::target_dir().join(profile.to_string())
    };

    let common_flags_ref = &common_flags;

    let preserved_files = if keep_config {
        [
            build_layout.session(),
            build_layout.overlay_host_config(),
            build_layout.overlay_display_backup(),
            build_layout.overlay_window_backup(),
        ]
        .into_iter()
        .filter_map(|path| fs::read(&path).ok().map(|bytes| (path, bytes)))
        .collect::<Vec<_>>()
    } else {
        vec![]
    };
    let models_dir = build_layout.overlay_voice_models_dir();
    let models_backup = afs::streamer_build_dir()
        .parent()
        .unwrap()
        .join("alvr_streamer_overlay_models_preserve");
    if keep_config && models_dir.is_dir() {
        if models_backup.exists() {
            fs::remove_dir_all(&models_backup).ok();
        }
        fs::rename(&models_dir, &models_backup).ok();
    }
    let upscaler_dir = build_layout.config_dir.join("upscaler");
    let upscaler_backup = afs::streamer_build_dir()
        .parent()
        .unwrap()
        .join("alvr_streamer_upscaler_preserve");
    if keep_config && upscaler_dir.is_dir() {
        if upscaler_backup.exists() {
            fs::remove_dir_all(&upscaler_backup).ok();
        }
        fs::rename(&upscaler_dir, &upscaler_backup).ok();
    }

    sh.remove_path(afs::streamer_build_dir()).ok();
    sh.create_dir(build_layout.openvr_driver_lib_dir()).unwrap();
    sh.create_dir(&build_layout.executables_dir).unwrap();

    for (path, bytes) in preserved_files {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).ok();
        }
        fs::write(path, bytes).ok();
    }
    if keep_config && models_backup.is_dir() {
        fs::rename(&models_backup, &models_dir).ok();
    }
    if keep_config && upscaler_backup.is_dir() {
        fs::rename(&upscaler_backup, &upscaler_dir).ok();
    }

    if let Some(root) = root {
        sh.set_var("ALVR_ROOT_DIR", root);
    }

    // build server
    {
        let gpl_flag = if gpl {
            vec!["--features", "gpl"]
        } else {
            vec![]
        };

        let profiling_flag = if profiling {
            vec!["--features", "alvr_server_core/trace-performance"]
        } else {
            vec![]
        };

        let _push_guard = sh.push_dir(afs::crate_dir("server_openvr"));
        cmd!(
            sh,
            "cargo build {common_flags_ref...} {gpl_flag...} {profiling_flag...}"
        )
        .run()
        .unwrap();

        sh.copy_file(
            artifacts_dir.join(afs::dynlib_fname("alvr_server_openvr")),
            build_layout.openvr_driver_lib(),
        )
        .unwrap();

        if cfg!(windows) {
            sh.copy_file(
                artifacts_dir.join("alvr_server_openvr.pdb"),
                build_layout
                    .openvr_driver_lib_dir()
                    .join("alvr_server_openvr.pdb"),
            )
            .unwrap();
        }
    }

    // Build dashboard
    {
        let _push_guard = sh.push_dir(afs::crate_dir("dashboard"));
        cmd!(sh, "cargo build {common_flags_ref...}").run().unwrap();

        sh.copy_file(
            artifacts_dir.join(afs::exec_fname("alvr_dashboard")),
            build_layout.dashboard_exe(),
        )
        .unwrap();
    }

    // Build the opt-in elevated overlay input helper
    if cfg!(windows) {
        let _push_guard = sh.push_dir(afs::crate_dir("overlay_server"));
        cmd!(
            sh,
            "cargo build {common_flags_ref...} --bin alvr_overlay_input_helper"
        )
        .run()
        .unwrap();

        sh.copy_file(
            artifacts_dir.join(afs::overlay_input_helper_fname()),
            build_layout
                .executables_dir
                .join(afs::overlay_input_helper_fname()),
        )
        .unwrap();
    }

    // copy dependencies
    if cfg!(windows) {
        sh.copy_file(
            afs::workspace_dir().join("openvr/bin/win64/openvr_api.dll"),
            build_layout.openvr_driver_lib_dir(),
        )
        .unwrap();

        // copy ffmpeg binaries
        if gpl {
            let bin_dir = &build_layout.openvr_driver_lib_dir();
            sh.create_dir(bin_dir).unwrap();
            for lib_path in sh
                .read_dir(afs::deps_dir().join("windows/ffmpeg/bin"))
                .unwrap()
                .into_iter()
                .filter(|path| path.file_name().unwrap().to_string_lossy().contains(".dll"))
            {
                sh.copy_file(lib_path.clone(), bin_dir).unwrap();
            }
        }

        // copy libvpl.dll
        sh.copy_file(
            afs::deps_dir().join("windows/libvpl/alvr_build/bin/libvpl.dll"),
            build_layout.openvr_driver_lib_dir(),
        )
        .unwrap();
    } else if cfg!(target_os = "linux") {
        // build compositor wrapper
        let _push_guard = sh.push_dir(afs::crate_dir("vrcompositor_wrapper"));
        cmd!(sh, "cargo build {common_flags_ref...}").run().unwrap();
        sh.create_dir(&build_layout.vrcompositor_wrapper_dir)
            .unwrap();
        sh.copy_file(
            artifacts_dir.join("alvr_vrcompositor_wrapper"),
            build_layout.vrcompositor_wrapper(),
        )
        .unwrap();
        sh.copy_file(
            afs::target_dir().join("alvr_drm_lease_shim.so"),
            build_layout.drm_lease_shim(),
        )
        .unwrap();

        // build vulkan layer
        let _push_guard = sh.push_dir(afs::crate_dir("vulkan_layer"));
        cmd!(sh, "cargo build {common_flags_ref...}").run().unwrap();
        sh.create_dir(&build_layout.libraries_dir).unwrap();
        sh.copy_file(
            artifacts_dir.join(afs::dynlib_fname("alvr_vulkan_layer")),
            build_layout.vulkan_layer(),
        )
        .unwrap();

        // copy vulkan layer manifest
        sh.create_dir(&build_layout.vulkan_layer_manifest_dir)
            .unwrap();
        sh.copy_file(
            afs::crate_dir("vulkan_layer").join("layer/alvr_x86_64.json"),
            build_layout.vulkan_layer_manifest(),
        )
        .unwrap();

        sh.copy_file(
            afs::workspace_dir().join("openvr/bin/linux64/libopenvr_api.so"),
            build_layout.openvr_driver_lib_dir(),
        )
        .unwrap();

        let firewall_script = afs::crate_dir("xtask").join("firewall/alvr_fw_config.sh");
        let firewalld = afs::crate_dir("xtask").join("firewall/alvr-firewalld.xml");
        let ufw = afs::crate_dir("xtask").join("firewall/ufw-alvr");

        // copy linux specific firewalls
        sh.copy_file(firewall_script, build_layout.firewall_script())
            .unwrap();
        sh.copy_file(firewalld, build_layout.firewalld_config())
            .unwrap();
        sh.copy_file(ufw, build_layout.ufw_config()).unwrap();
    }

    // copy static resources
    {
        // copy driver manifest
        sh.copy_file(
            afs::crate_dir("xtask").join("resources/driver.vrdrivermanifest"),
            build_layout.openvr_driver_manifest(),
        )
        .unwrap();
    }
}

pub fn build_launcher(profile: Profile, reproducible: bool) {
    let sh = Shell::new().unwrap();

    let mut common_flags = vec![];
    match profile {
        Profile::Distribution => {
            common_flags.push("--profile");
            common_flags.push("distribution");
        }
        Profile::Release => common_flags.push("--release"),
        Profile::Debug => (),
    }
    if reproducible {
        common_flags.push("--locked");
    }
    let common_flags_ref = &common_flags;

    sh.create_dir(afs::launcher_build_dir()).unwrap();

    cmd!(sh, "cargo build -p alvr_launcher {common_flags_ref...}")
        .run()
        .unwrap();

    sh.copy_file(
        afs::target_dir()
            .join(profile.to_string())
            .join(afs::exec_fname("alvr_launcher")),
        afs::launcher_build_exe_path(),
    )
    .unwrap();
}

fn build_android_lib_impl(dir_name: &str, profile: Profile, link_stdcpp: bool, all_targets: bool) {
    let sh = Shell::new().unwrap();

    let mut ndk_flags = vec!["--no-strip", "-p", "28", "-t", "arm64-v8a"];

    if all_targets {
        ndk_flags.extend(["-t", "armeabi-v7a", "-t", "x86_64", "-t", "x86"]);
    }

    let mut rust_flags = vec![];
    match profile {
        Profile::Distribution => {
            rust_flags.push("--profile");
            rust_flags.push("distribution")
        }
        Profile::Release => rust_flags.push("--release"),
        Profile::Debug => (),
    }
    if !link_stdcpp {
        rust_flags.push("--no-default-features");
    }
    let rust_flags_ref = &rust_flags;

    let build_dir = afs::build_dir().join(format!("alvr_{dir_name}"));
    sh.create_dir(&build_dir).unwrap();

    let _push_guard = sh.push_dir(afs::crate_dir(dir_name));
    cmd!(
        sh,
        "cargo ndk {ndk_flags...} -o {build_dir} build {rust_flags_ref...}"
    )
    .run()
    .unwrap();

    let out = build_dir.join(format!("alvr_{dir_name}.h"));
    cmd!(sh, "cbindgen --output {out}").run().unwrap();
}

pub fn build_android_client_core_lib(profile: Profile, link_stdcpp: bool, all_targets: bool) {
    build_android_lib_impl("client_core", profile, link_stdcpp, all_targets)
}

pub fn build_android_client_openxr_lib(profile: Profile, link_stdcpp: bool) {
    build_android_lib_impl("client_openxr", profile, link_stdcpp, false)
}

/// Restores the original client_openxr Cargo.toml when dropped (also on panic).
struct ManifestRestoreGuard {
    path: PathBuf,
    original: String,
}

impl Drop for ManifestRestoreGuard {
    fn drop(&mut self) {
        fs::write(&self.path, &self.original).unwrap();
    }
}

/// Locate the Meta XR Operator standalone bundle. `XR_OPERATOR_DIR` takes precedence, otherwise
/// the newest version installed by `metavr tools install xroperator` is used.
fn find_xr_operator_dir() -> PathBuf {
    if let Ok(dir) = env::var("XR_OPERATOR_DIR") {
        return PathBuf::from(dir);
    }

    let tools_dir = PathBuf::from(env::var("APPDATA").expect("APPDATA not set"))
        .join("metavr/tools/meta-xr-operator");
    let mut candidates = fs::read_dir(&tools_dir)
        .unwrap_or_else(|_| {
            panic!(
                "Meta XR Operator not found in {}. Run `metavr tools install xroperator` or set XR_OPERATOR_DIR",
                tools_dir.display()
            )
        })
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("android").is_dir())
        .collect::<Vec<_>>();
    candidates.sort();

    candidates
        .pop()
        .expect("No Meta XR Operator bundle with an android/ folder found")
}

/// Stage OpenXR loaders + Meta XR Operator API layer and point the client manifest at them.
/// Debug-only: the layer opens an MCP server (port 8720) that can drive the app.
fn prepare_xr_operator_manifest(build_dir: &std::path::Path) -> ManifestRestoreGuard {
    let operator_android_dir = find_xr_operator_dir().join("android");
    println!(
        "Bundling Meta XR Operator from {}",
        operator_android_dir.display()
    );

    let staging_dir = build_dir.join("xr_operator_staging");
    fs::remove_dir_all(&staging_dir).ok();
    let libs_dir = staging_dir.join("libs/arm64-v8a");
    let layers_dir = staging_dir.join("assets/openxr/1/api_layers/implicit.d");
    fs::create_dir_all(&libs_dir).unwrap();
    fs::create_dir_all(&layers_dir).unwrap();

    let loaders_dir = afs::deps_dir().join("android_openxr/arm64-v8a");
    for entry in fs::read_dir(&loaders_dir).unwrap_or_else(|_| {
        panic!(
            "{} missing, run `cargo xtask prepare-deps --platform android` first",
            loaders_dir.display()
        )
    }) {
        let path = entry.unwrap().path();
        fs::copy(&path, libs_dir.join(path.file_name().unwrap())).unwrap();
    }

    for entry in fs::read_dir(&operator_android_dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        if name.starts_with("libXrApiLayer_METAX_operator") && name.ends_with(".so") {
            fs::copy(&path, libs_dir.join(&name)).unwrap();
        } else if name.starts_with("XrApiLayer_METAX_operator") && name.ends_with(".json") {
            fs::copy(&path, layers_dir.join(&name)).unwrap();
        }
    }

    let manifest_path = afs::crate_dir("client_openxr").join("Cargo.toml");
    let original = fs::read_to_string(&manifest_path).unwrap();
    let guard = ManifestRestoreGuard {
        path: manifest_path.clone(),
        original: original.clone(),
    };

    let staging = staging_dir.to_string_lossy().replace('\\', "/");
    let runtime_libs_line = r#"runtime_libs = "../../deps/android_openxr""#;
    assert!(
        original.contains(runtime_libs_line),
        "client_openxr Cargo.toml layout changed; update prepare_xr_operator_manifest"
    );
    let mut modified = original.replace(
        runtime_libs_line,
        &format!("runtime_libs = \"{staging}/libs\"\nassets = \"{staging}/assets\""),
    );
    // Unlocks the controller/pose automation tools (requires debug.oculus.experimentalEnabled=1)
    modified.push_str(
        "\n[[package.metadata.android.uses_feature]]\nname = \"com.oculus.experimental.enabled\"\nrequired = false\n",
    );
    fs::write(&manifest_path, modified).unwrap();

    guard
}

pub fn build_android_client(profile: Profile) {
    build_android_client_with_options(profile, false);
}

pub fn build_android_client_with_options(profile: Profile, xr_operator: bool) {
    assert!(
        !xr_operator || matches!(profile, Profile::Debug),
        "--xr-operator is only allowed for debug builds"
    );

    let sh = Shell::new().unwrap();

    let mut flags = vec![];
    match profile {
        Profile::Distribution => {
            flags.push("--profile");
            flags.push("distribution")
        }
        Profile::Release => flags.push("--release"),
        Profile::Debug => (),
    }
    let flags_ref = &flags;

    const ARTIFACT_NAME: &str = "alvr_client_android";

    let target_dir = afs::target_dir();
    let build_dir = afs::build_dir().join(ARTIFACT_NAME);
    sh.create_dir(&build_dir).unwrap();

    // Create debug keystore (signing will be overwritten by CI)
    if env::var(format!(
        "CARGO_APK_{}_KEYSTORE",
        profile.to_string().to_uppercase()
    ))
    .is_err()
        && matches!(profile, Profile::Release | Profile::Distribution)
    {
        let keystore_path = build_dir.join("debug.keystore");
        if !keystore_path.exists() {
            let keytool = PathBuf::from(env::var("JAVA_HOME").expect("Env var JAVA_HOME not set"))
                .join("bin")
                .join(afs::exec_fname("keytool"));
            let pass = "alvrclient";

            let other = vec![
                "-genkey",
                "-v",
                "-alias",
                "androiddebugkey",
                "-dname",
                "CN=Android Debug,O=Android,C=US",
                "-keyalg",
                "RSA",
                "-keysize",
                "2048",
                "-validity",
                "10000",
            ];

            cmd!(
                sh,
                "{keytool} -keystore {keystore_path} -storepass {pass} -keypass {pass} {other...}"
            )
            .run()
            .unwrap();
        }
    }

    let manifest_guard = xr_operator.then(|| prepare_xr_operator_manifest(&build_dir));

    let _push_guard = sh.push_dir(afs::crate_dir("client_openxr"));
    cmd!(
        sh,
        "cargo apk build --target-dir={target_dir} {flags_ref...}"
    )
    .run()
    .unwrap();

    drop(manifest_guard);

    let output_name = if xr_operator {
        format!("{ARTIFACT_NAME}_xr_operator.apk")
    } else {
        format!("{ARTIFACT_NAME}.apk")
    };
    sh.copy_file(
        afs::target_dir()
            .join(profile.to_string())
            .join("apk/alvr_client_openxr.apk"),
        build_dir.join(output_name),
    )
    .unwrap();
}
