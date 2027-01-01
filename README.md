<p align="center"> <img width="500" src="resources/ALVR-Grey.svg"/> </p>

<p align="center">
  <b>English</b> | <a href="README.ja.md">日本語</a>
</p>

# ALVR-Overlay — High-Clarity OpenXR Desktop Overlay Fork

Stream PC VR games to standalone headsets over Wi-Fi / USB, with a built-in **native-resolution desktop and window overlay** rendered directly as OpenXR hardware composition layers.

> This repository is an independent fork of [alvr-org/ALVR](https://github.com/alvr-org/ALVR) (originally forked from [polygraphene/ALVR](https://github.com/polygraphene/ALVR)).  
> Please report overlay-related issues on this fork's issue tracker rather than upstream ALVR.

---

## Why This Fork?

Traditional SteamVR desktop overlays are rasterized into the game's distorted eye render target and then compressed together with the VR game stream (often with Fixed Foveated Rendering), making small desktop text blurry. Conversely, standalone desktop streamers offer sharp text via compositor quad layers, but cannot be used as an in-game overlay while playing SteamVR titles such as VRChat.

This fork combines both approaches inside ALVR:

- **Native-Resolution Clarity**: Desktop monitors and application windows are captured on the PC into a dedicated D3D11 texture atlas, encoded on a separate NVENC session, decoded by a dedicated second `MediaCodec` decoder on the headset, and presented directly through OpenXR `XrCompositionLayerQuad` / `XrCompositionLayerCylinderKHR` hardware layers (with `GL_SRGB8_ALPHA8`, mipmaps, and `XR_FB_composition_layer_settings` supersampling & sharpening), bypassing SteamVR eye-buffer resampling and FFR.
- **In-Game Overlay UX**: Usable inside SteamVR games (including VRChat) with client-side input masking and server-side hand gesture suppression so clicking, dragging, or scrolling an overlay never leaks into the VR game.
- **Zero Idle Overhead**: Capture and encoding are event-driven and paused when overlays are hidden or static.

---

## Overlay Features

### Display & Capture
- **Multi-Monitor & Window Capture**: Captures monitors via `DXGI Desktop Duplication` (including hybrid iGPU + NVIDIA dGPU setups) and individual windows via `Windows.Graphics.Capture` (WGC).
- **Single-Atlas / Single-Decoder Pipeline**: Packs up to **4 simultaneous panels** into one D3D11 texture atlas encoded by **1 NVENC session** (`HEVC` / `H.264`) and decoded by **1 dedicated overlay decoder** (2 hardware decoders total including the main VR stream, preserving VPU headroom on Quest 2).
- **Hardware Compositor Layers**: Flat (`Quad`) and curved (`CylinderKHR`) panels, sRGB color pipeline (`GL_SRGB8_ALPHA8`), mipmap generation, per-panel opacity (`XR_KHR_composition_layer_color_scale_bias`), and `XR_FB_composition_layer_settings` quality flags.

### Interaction & UI ("Optical Slate" Spatial UI)
> For full visual tokens, spatial proportions, motion curves, and gaze-reveal specifications, see [Overlay Design Guidelines](docs/overlay-design-guidelines.md).

- **Gaze-Only Ultra-Compact Single-Pill Wrist Watch**: Appears only when you deliberately look at your non-dominant wrist (tight gaze cone + `90 ms` dwell + angular hysteresis, hiding promptly when looking away). Shows time, inline HMD battery gauge, session minutes, and 3 quiet actions (`Show/Hide`, `Keyboard`, `••• Quick Menu`) in a `11.2 × 4.1 cm` pill. Tapping `•••` opens an origin-aware quick menu with `+ Add`, `Center`, `Stats`, `Prefs`, `Save`, `Clear`, Volume slider, and active panel switcher.
- **ALVR Live Telemetry & Statistics Panel (`Stats`)**: Displays real-time ALVR pipeline metrics (Client/Server FPS, Total Latency, Bitrate, Packet Rate, stacked `Game / Encode / Net / Decode / Client` latency breakdown bar, and rolling 20-second Latency & FPS sparklines). Can be pinned to stay visible in-game.
- **In-VR Overlay Settings (`Prefs`)**: Configure desktop input (`Mouse` / `Touch`), Right-Click mode (`Touch A/X + Trigger`, `Click A/X + Trigger`, `Direct B/Y`), animation mode (`Smooth` / `Instant`), wrist glance sensitivity, default panel shape/width, scroll speed, and overlay max FPS (`30 / 45 / 60`).
- **Control Rail & 2-Column Panel Inspector**: Each focused panel shows a slim `[Source Pill ▾] [⚙] [✕]` rail below its bottom edge. Clicking `⚙` opens an origin-aware 2-column inspector (`World / HMD / Left / Right` anchor, `Pin Always`, `Lock Position`, `Curved Glass`, `View Only`, and live draggable sliders for `Size`, `Opacity`, `Brightness`, `Curvature`).
- **Interruptible Spatial Animations**: GPU-composited `< 220 ms` ease-out transitions (`cubic-bezier(0.23, 1, 0.32, 1)`), origin-anchored popovers (`scale 0.94 → 1.0`), asymmetric fast exits, and zero animation on high-frequency typing/pointing.
- **Dual-Mode Virtual Keyboard (Compact 75% & Full-Size 100%, ANSI / JIS) + Standalone Numpad**: Switch between a 75% compact layout (`PrtSc`/`Ins`/`Del` top-right, inverted-T arrow cluster bottom-right, plus a pop-out floating **Numpad** overlay `[123]`) and a 100% full-size layout, with both **ANSI (US)** and **JIS (JP 109)** keymaps delegating text conversion directly to the OS. Uses O(1) incremental dirty-rect rendering and batched GPU uploads for rock-solid frame rates even during rapid key hover.
- **Opt-In Local Voice Input (Speech-to-Text)**: Disabled by default with zero upfront downloads. Enable in **ALVR Dashboard → Overlay** to download and switch on demand between local models — **Cohere Transcribe 2** and **Transcribe 2 Nano**, **Whisper Large-v3-Turbo (Q5_K_M)**, **Whisper Small (Q8_0)**, **Parakeet TDT 0.6B v3 (Q8_0)** and **Qwen3-ASR 0.6B (Q8_0)** — then dictate straight from the VR keyboard's mic button. Everything runs locally through a pinned [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) `v0.6.0` runtime (CUDA or Vulkan, with CPU fallback); the runtime and models are downloaded on demand and verified against pinned SHA-256 digests.
- **ALVR Dashboard Overlay Tab**: Configure PC-side overlay settings — FPS cap, notifications, display-scale controls, microphone selection, opt-in voice models, and the elevated input helper — from ALVR Dashboard, synced live to the headset (`overlay_host_config.json`). Headset-only preferences (keyboard layout, wrist gaze, right-click mode, etc.) remain in the in-VR Settings (`overlay_prefs.json`).
- **Windows Toast Notifications**: Forwards Windows notifications (`UserNotificationListener`) as non-intrusive head-up toasts.
- **Hand Tracking**: The laser runs from the shoulder through the index knuckle, so bending the fingers does not move the aim. Gestures match VRChat: thumb-index pinch is Use (click), a clenched fist is Grab (move). No laser is shown while the palm faces your face.
- **Persistent Layout Slots**: Up to 4 layout slots store panel positions, sizes, curvature, anchors, and opacity in `overlay_layout.json`. Saving is explicit through the Save action / slot controls, not automatic.

---

## Controls

| Action | Controller / Hand Input |
| :--- | :--- |
| **Toggle Overlay Show / Hide** | **Double-Tap Left X** or **Left Grip + Left Thumbstick Click** (or Wrist Watch toggle) |
| **Open Ultra-Compact Wrist Watch** | Look directly at your non-dominant wrist (`0.14–0.68 m`, `90 ms` gaze dwell; sensitivity adjustable in `Prefs`) |
| **Left Click / Drag / Slide** | **Trigger** (or Hand Tracking thumb-index pinch) |
| **Right Click** | **Touch A (Right) / X (Left) + Trigger** (configurable to Click+Trigger or direct **B / Y** in `Prefs`) |
| **Touch: Tap / Swipe / Long-Press** | Set `Desktop Input: Touch` in `Prefs → General`, then use **Trigger** as a finger: pull to tap, move while pulled to swipe, keep pulled to long-press (both hands together pinch). Aiming alone does not move the cursor, and the A / X right-click modifier is not used; **B / Y** still right-clicks |
| **Scroll** | **Thumbstick** while aiming at a desktop/window panel |
| **Move Panel / Keyboard / Stats / Prefs** | Hold **Grip (Squeeze)** while aiming (Hand Tracking: clench your fist while pointing at it) |
| **Scale / Resize (Single-Handed)** | Hold **Grip + Trigger** on a panel and move hand **forward (enlarge) / back (shrink)** (Hand Tracking: keep middle, ring and little fingers clenched and pinch thumb and index) |
| **Scale / Resize (Two-Handed)** | Hold **Both Grips** while grabbing a panel and spread / pinch hands |
| **Adjust Distance (while grabbing)** | **Thumbstick Up / Down** |
| **Adjust Curvature (while grabbing)** | **Thumbstick Left / Right** (flat ↔ curved cylinder) |

---

## Compatibility & Requirements

### Headsets
All ALVR-supported OpenXR Android headsets are supported:

| VR Headset | Support | Default Overlay Atlas Cap |
| :---: | :---: | :---: |
| **Quest 2** (Primary test target) | :heavy_check_mark: | `2560×1440 @ 45 fps` |
| **Quest 3 / 3S / Pro** | :heavy_check_mark: | `2560×1440 @ 60 fps` |
| **Pico Neo 3** | :heavy_check_mark: | `2560×1440 @ 45 fps` |
| **Pico 4 / 4 Ultra** | :heavy_check_mark: | `2560×1440 @ 60 fps` |
| **VIVE Focus 3 / Vision / XR Elite** | :heavy_check_mark: | `2560×1440 @ 60 fps` |
| **Play For Dream YVR 1 / 2 / MR** | :heavy_check_mark: | `2560×1440 @ 60 fps` |
| **Quest 1** | :heavy_check_mark: | `1920×1080 @ 30 fps` |

### PC Host
- **OS**: Windows 10 / 11 (required for the overlay server backend).
- **GPU**: NVIDIA GPU with NVENC support (GTX 1000 series or newer). Hybrid iGPU + NVIDIA dGPU systems are supported.
- **SteamVR**: Required as in upstream ALVR.
- **Extensibility**: Overlay server subsystems are abstracted behind traits (`CaptureBackend`, `EncoderBackend`, `InputInjector`, `SystemStatusBackend`, `NotificationBackend`) in `alvr/overlay_server` so Linux / AMD / Intel backends can be plugged in later.

---

## Architecture

To keep diffs against upstream ALVR minimal, overlay functionality is isolated into three dedicated workspace crates:

| Crate / File | Responsibility |
| :--- | :--- |
| `alvr/overlay_protocol` | Wire protocol (`OverlayClientPacket`, `OverlayServerPacket`), panel/atlas/host-config/voice/system-status/notification types |
| `alvr/overlay_server` | Backend traits, `AtlasPacker`, `FramePacer`, Annex-B NAL parser, Win32 DXGI DD + WGC capture, NVENC FFI, Win32 input injection, WASAPI volume/battery, WinRT notifications, opt-in local STT engine (`transcribe.cpp`: Cohere Transcribe 2 / Whisper / Parakeet / Qwen3-ASR) |
| `alvr/overlay_client` | Quad/Cylinder raycasting, `InputMaskState`, `OverlayManager`, optimized SDF UI canvas (`ui_canvas.rs`) with O(1) dirty-rect caching, widgets (`ui_widgets.rs`), layout persistence |
| `alvr/dashboard` | Dedicated `Overlay` tab in ALVR Dashboard for overlay preferences and opt-in voice model download/management |
| `alvr/graphics/src/overlay.rs` | `OverlayAtlasRenderer` (OES → sRGB mipmapped swapchain) and `OverlayUiRenderer` (`wgpu` staging → FBO render pass, UBWC-safe on Adreno) |
| `alvr/client_openxr/src/overlay.rs` | Dedicated 2nd `MediaCodec` decoder, OpenXR `Quad` / `CylinderKHR` + `XR_FB_composition_layer_settings` + `XR_KHR_composition_layer_color_scale_bias` submission |

---

## Build from Source

### Prerequisites (Windows Host + Android Client)
- Rust toolchain (managed via `rust-toolchain.toml`)
- Visual Studio Build Tools / C++ toolchain, `cmake`, `pkg-config`, `unzip`
- JDK 21 (`JAVA_HOME`), Android SDK (`ANDROID_HOME`), Android NDK r26 (`ANDROID_NDK_HOME`), `cargo-apk`

### 1. Clone & Initialize Submodules
```bash
git clone --recursive https://github.com/minetake01/ALVR-Overlay.git
cd ALVR-Overlay
```
(If already cloned without `--recursive`, run `git submodule update --init --recursive`.)

### 2. Prepare Dependencies
```powershell
cargo xtask prepare-deps --platform windows --ci
cargo xtask prepare-deps --platform android --ci
```

### 3. Build Windows Streamer
```powershell
cargo xtask build-streamer --release
```
Output is placed in `build/alvr_streamer_windows/`. Launch `ALVR Dashboard.exe` (or `ALVR Launcher.exe`) and register the driver in SteamVR.

### 4. Build & Install Android OpenXR Client APK
```powershell
cargo xtask build-client --release
adb install -r build/alvr_client_android/alvr_client_android.apk
```

### 5. Run Overlay Tests
```powershell
# Unit tests (protocol, atlas packer, frame pacer, NAL parser, raycast, input mask, UI widgets)
cargo test -p alvr_overlay_protocol -p alvr_overlay_server -p alvr_overlay_client -p alvr_packets

# Optional live hardware smoke tests (requires interactive Windows session + NVIDIA GPU)
cargo test -p alvr_overlay_server -- --ignored --nocapture
```

---

## Upstream ALVR Documentation

For general ALVR setup, networking, and SteamVR troubleshooting, see the upstream wiki:
- [Installation Guide](https://github.com/alvr-org/ALVR/wiki/Installation-guide)
- [Troubleshooting](https://github.com/alvr-org/ALVR/wiki/Troubleshooting)
- [Building From Source](https://github.com/alvr-org/ALVR/wiki/Building-From-Source)

## License

This project is licensed under the [MIT License](LICENSE), retaining all original ALVR copyright notices (`polygraphene`, `alvr-org`).
