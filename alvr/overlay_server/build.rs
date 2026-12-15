fn main() {
    #[cfg(target_os = "windows")]
    {
        let nvenc_dir = "../server_openvr/cpp/platform/win32";
        let alvr_cpp_dir = "../server_openvr/cpp";

        println!("cargo:rerun-if-changed=cpp/overlay_nvenc.cpp");
        println!("cargo:rerun-if-changed={nvenc_dir}/NvEncoder.cpp");
        println!("cargo:rerun-if-changed={nvenc_dir}/NvEncoderD3D11.cpp");
        println!("cargo:rerun-if-changed={nvenc_dir}/NvEncoderVui.h");

        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .include(alvr_cpp_dir)
            .include(nvenc_dir)
            .file("cpp/overlay_nvenc.cpp")
            .file(format!("{nvenc_dir}/NvEncoder.cpp"))
            .file(format!("{nvenc_dir}/NvEncoderD3D11.cpp"))
            .define("NOMINMAX", None)
            .define("WIN32_LEAN_AND_MEAN", None)
            .warnings(false)
            .compile("alvr_overlay_nvenc");

        println!("cargo:rustc-link-lib=d3d11");
        println!("cargo:rustc-link-lib=dxgi");
    }
}
