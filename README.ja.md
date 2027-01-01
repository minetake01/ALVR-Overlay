<p align="center"> <img width="500" src="resources/ALVR-Grey.svg"/> </p>

<p align="center">
  <a href="README.md">English</a> | <b>日本語</b>
</p>

# ALVR-Overlay — 高精細 OpenXR デスクトップオーバーレイ フォーク

PC VR ゲームを Wi-Fi / USB 経由でスタンドアロン VR ヘッドセットへストリーミングする [ALVR](https://github.com/alvr-org/ALVR) に、**OpenXR ハードウェアコンポジタレイヤーによるネイティブ解像度のデスクトップ／ウィンドウオーバーレイ**を統合したフォークです。

> 本リポジトリは [alvr-org/ALVR](https://github.com/alvr-org/ALVR)（元リポジトリ: [polygraphene/ALVR](https://github.com/polygraphene/ALVR)）の独自フォークです。  
> オーバーレイ機能に関する不具合報告や質問は、本家 ALVR ではなく本リポジトリの Issue にお願いします。

---

## 目的・背景

従来の SteamVR デスクトップオーバーレイアプリは、VR ゲームの歪み補正前アイバッファへ描画されたあとゲーム映像とまとめて圧縮（かつ中心窩レンダリング FFR の影響）を受けるため、デスクトップ上の細かい文字が滲みやすい課題がありました。一方、単体のデスクトップストリーマーはコンポジタレイヤーにより非常に鮮明に表示できますが、VRChat 等のゲームプレイ中にオーバーレイとして重ねて操作できません。

本フォークでは ALVR 内部に専用パイプラインを統合することで、両者の利点を両立しています。

- **ネイティブ解像度の鮮明さ**: PC 画面や個別ウィンドウを専用の D3D11 テクスチャアトラスにキャプチャし、VR 本編とは独立した NVENC セッションでエンコード、HMD 側では専用の 2 本目の `MediaCodec` デコーダで復号して OpenXR の `XrCompositionLayerQuad` / `XrCompositionLayerCylinderKHR`（`GL_SRGB8_ALPHA8` + ミップマップ + `XR_FB_composition_layer_settings` スーパーサンプリング／シャープニング）として直接合成します。SteamVR のリサンプリングや FFR を一切通さないため、小さい文字もくっきり表示されます。
- **ゲーム内オーバーレイとしての利便性**: VRChat 等の SteamVR ゲームをプレイしながら表示・操作でき、オーバーレイ操作中はクライアント側のコントローラー入力マスク（ホバー開始時の合成リリース含む）およびサーバー側のハンドジェスチャー抑制によりゲーム側への誤入力を防ぎます。
- **待機時オーバーヘッド 0%**: 非表示時や画面に変化がない静止時はイベント駆動でエンコードを停止します。

---

## 主なオーバーレイ機能

### キャプチャ・描画
- **マルチモニター & ウィンドウ単位キャプチャ**: `DXGI Desktop Duplication` による全モニターキャプチャ（iGPU + NVIDIA dGPU のハイブリッド構成対応）に加え、`Windows.Graphics.Capture`（WGC）による個別ウィンドウキャプチャに対応。
- **単一アトラス・単一デコーダ設計**: 最大 **4 パネル** を 1 枚の D3D11 アトラスにパックし、**1 本の NVENC セッション**（`HEVC` / `H.264`）と HMD 側の **1 本のオーバーレイ専用デコーダ**（VR 本編と合わせて計 2 本）で処理するため、Quest 2 の VPU 負荷を抑えつつ高画質を維持します。
- **ハードウェア合成レイヤー**: 平面（`Quad`）／曲面（`CylinderKHR`）切替、sRGB 色空間（`GL_SRGB8_ALPHA8`）、ミップマップ生成、パネル別透過（`XR_KHR_composition_layer_color_scale_bias`）、`XR_FB_composition_layer_settings` 品質フラグに対応。

### 操作・UI（「Optical Slate」空間 UI デザイン）
> デザインの意思決定方針・カラートークン・空間寸法・アニメーション仕様・視線トリガー設計の詳細は [デザインガイドライン](docs/overlay-design-guidelines.md) を参照してください。

- **視線連動・超小型単一ピル型リストウォッチ**: 通常時は完全に非表示で、非利き手首へ視線を向けた時のみ表示（狭い視線コーン + `90 ms` ドウェル + 角度ヒステリシス、視線を外すと速やかにフェードアウト）。`11.2 × 4.1 cm` の極小サイズで時刻・インライン HMD バッテリーバー・経過時間と 3 つの最小アクション（表示切替・キーボード・`•••` クイックメニュー）のみを表示し、`•••` 押下でウォッチ直上からオリジン連動ポップオーバー（`Add` / `Center` / `Stats` / `Prefs` / `Save` / `Clear` / 音量スライダー / パネル切替）が展開します。
- **ALVR ライブメトリクス・統計パネル (`Stats`)**: ALVR ダッシュボード相当のリアルタイム統計（HMD/PC FPS・総遅延・ビットレート・パケットレート、`Game / Enc / Net / Dec / Client` の積層遅延バー、直近 20 秒の遅延＆FPS スパークライン）を VR 内に表示。ピン留めしてゲーム中も常駐表示可能です。
- **VR 内グローバル設定 UI (`Prefs`)**: デスクトップ操作方式（`Mouse` / `Touch`）、右クリック方式（`Touch+Trig` / `Click+Trig` / `B・Y`）、アニメーション切替（`Smooth` / `Instant`）、リストウォッチ視線感度、新規パネル既定形状／幅、スクロール速度、オーバーレイ上限 FPS（`30 / 45 / 60`）を VR 内で変更できます。
- **スリム操作レール & 2 カラム設定インスペクター**: フォーカス中パネル下部にスリムな `[ソース名 ▾] [⚙] [✕]` レールを配置。`⚙` 押下で 2 カラム設定シート（アンカー・`Pin Always`・`Lock Position`・`Curved Glass`・`View Only`・ドラッグ対応 `Size / Opacity / Brightness / Curvature` スライダー）が展開します。
- **割り込み可能な高速空間アニメーション**: すべて 220ms 未満の `cubic-bezier(0.23, 1, 0.32, 1)` イーズアウト、トリガー基準（`scale 0.94 → 1.0`）の出現、約 25% 高速な退場、高頻度操作（タイピング・ポインター）は無アニメーションを徹底し、OpenXR コンポジタ GPU 上でゼロ再描画フェードします。
- **コンパクト 75% / フルサイズ 100% 仮想キーボード（ANSI / JIS 切替）＋ 独立テンキー**: 右上に `PrtSc / Ins / Del`・右下に逆 T 字十字キーを収めた 75% コンパクト配列（独立浮遊 **テンキー** オーバーレイ `[123]` 呼び出し対応）と 100% フルサイズ配列を切替可能。**ANSI（英語）**／**JIS（日本語 109）** 配列の両方に対応し、文字変換は OS 標準の IME をそのまま利用します。さらにホバー時の O(1) ダーティ矩形部分描画・GPU 部分転送により、キーボード操作中のフレームレート低下を解消しています。
- **オプトイン式ローカル音声入力（Speech-to-Text）**: 初期状態は OFF・事前ダウンロードゼロ。**ALVR Dashboard の `Overlay` タブ** からオプトインを有効にし、**Cohere Transcribe 2** / **Transcribe 2 Nano**・**Whisper Large-v3-Turbo (Q5_K_M)**・**Whisper Small (Q8_0)**・**Parakeet TDT 0.6B v3 (Q8_0)**・**Qwen3-ASR 0.6B (Q8_0)** から任意に選んでダウンロード・切替でき、VR キーボードのマイクボタンから音声入力できます。推論はすべてローカルで、固定バージョン（`v0.6.0`）の [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)（CUDA または Vulkan、CPU へ自動フォールバック）を使います。ランタイムとモデルは必要になったときだけダウンロードし、固定した SHA-256 で検証します。
- **ALVR Dashboard `Overlay` タブ**: PC 側のオーバーレイ設定（上限 FPS、通知、表示スケール、マイク選択、オプトイン音声モデルのダウンロード／削除／テスト、昇格入力ヘルパー）を管理し、HMD 側とリアルタイム同期します（`overlay_host_config.json`）。キーボード配列・手首視線角度・右クリック方式など HMD 側だけで完結する設定は VR 内の設定（`overlay_prefs.json`）で管理します。
- **Windows トースト通知転送**: `UserNotificationListener` 経由で Windows の通知を VR 内にトースト表示。
- **ハンドトラッキング操作**: 肩から人差し指の付け根へ伸びるレーザーで指すため、指を曲げても狙いがずれません。操作は VRChat と同じで、親指・人差し指のピンチが Use（クリック）、握り込みが Grab（移動）です。手のひらを顔に向けている間はレーザーを出しません。
- **レイアウトスロット**: 最大 4 つのスロットにパネルの配置・サイズ・曲率・アンカー・不透明度を `overlay_layout.json` へ保存します。保存は明示的なスロット保存操作で行い、自動保存ではありません。

---

## 操作方法

| 操作 | コントローラー / ハンド入力 |
| :--- | :--- |
| **オーバーレイ表示 / 非表示切替** | **左 X ボタン 2 回押し** または **左グリップ＋左スティック押し込み**（リストウォッチからも切替可能） |
| **超小型リストウォッチ表示** | 非利き手首へ視線を向ける（`0.14〜0.68 m`・`90 ms` 注視で表示、視線を外すと自動非表示、`Prefs` で感度変更可） |
| **左クリック / ドラッグ / スライダー操作** | **トリガー**（またはハンドトラッキングで親指・人差し指ピンチ） |
| **右クリック** | **右 A / 左 X に触れながらトリガー**（`Prefs` で押し込み＋トリガーまたは **B / Y** 単体へ切替可） |
| **タッチ操作（タップ / スワイプ / 長押し）** | `Prefs → General` で `Desktop Input: Touch` に切り替え、**トリガー** を指として使用。引くとタップ、引いたまま動かすとスワイプ、引き続けると長押し（両手同時でピンチ）。指すだけではカーソルは動かず、A / X 併用の右クリックは無効（**B / Y** の右クリックは有効） |
| **スクロール** | パネルにポインターを合わせた状態で **スティック操作** |
| **パネル / キーボード / 統計 / 設定の移動** | 対象にポインターを合わせて **グリップ（握り）長押し**（ハンドトラッキングでは対象を指した状態で手を握り込む） |
| **拡大縮小（片手）** | パネルを **グリップで掴みながらトリガーを押し**、手を **前に出す（拡大）／手前に引く（縮小）**（ハンドトラッキングでは中指・薬指・小指を握ったまま親指・人差し指をピンチ） |
| **拡大縮小（両手）** | パネルを掴んだ状態で **両手グリップ** を押し、両手の距離を広げる／狭める |
| **奥行き（距離）調整（掴み中）** | **スティック上下** |
| **曲率調整（掴み中）** | **スティック左右**（平面 ↔ 曲面シリンダー） |

---

## 対応環境・要件

### 対応 VR ヘッドセット
ALVR が対応する OpenXR Android ヘッドセット全般で動作します。

| VR ヘッドセット | 対応状況 | オーバーレイ既定アトラス上限 |
| :---: | :---: | :---: |
| **Quest 2**（実機検証済み） | :heavy_check_mark: | `2560×1440 @ 45 fps` |
| **Quest 3 / 3S / Pro** | :heavy_check_mark: | `2560×1440 @ 60 fps` |
| **Pico Neo 3** | :heavy_check_mark: | `2560×1440 @ 45 fps` |
| **Pico 4 / 4 Ultra** | :heavy_check_mark: | `2560×1440 @ 60 fps` |
| **VIVE Focus 3 / Vision / XR Elite** | :heavy_check_mark: | `2560×1440 @ 60 fps` |
| **Play For Dream YVR 1 / 2 / MR** | :heavy_check_mark: | `2560×1440 @ 60 fps` |
| **Quest 1** | :heavy_check_mark: | `1920×1080 @ 30 fps` |

### PC ホスト側
- **OS**: Windows 10 / 11（オーバーレイサーバー機能）
- **GPU**: NVENC 対応 NVIDIA GPU（GTX 1000 シリーズ以降）。ノート PC やデスクトップの iGPU + NVIDIA dGPU ハイブリッド環境にも対応。
- **SteamVR**: 本家 ALVR と同様に必須。
- **拡張性**: `alvr/overlay_server` は `CaptureBackend` / `EncoderBackend` / `InputInjector` / `SystemStatusBackend` / `NotificationBackend` のトレイトで抽象化されており、将来的な Linux・AMD・Intel バックエンド追加を想定した構造になっています。

---

## アーキテクチャ概要

本家 ALVR への差分を最小限に抑えるため、オーバーレイ機能は専用のワークスペースクレートに分離しています。

| クレート / ファイル | 役割 |
| :--- | :--- |
| `alvr/overlay_protocol` | 通信プロトコル（`OverlayClientPacket` / `OverlayServerPacket`）、パネル・アトラス・ホスト設定・音声入力・システム状態・通知の型定義 |
| `alvr/overlay_server` | バックエンドトレイト、`AtlasPacker`、`FramePacer`、Annex-B NAL パーサ、Win32 DXGI DD + WGC キャプチャ、NVENC FFI、Win32 入力送出、WASAPI 音量／バッテリー、WinRT 通知、オプトイン音声認識エンジン（`transcribe.cpp`：Cohere Transcribe 2 / Whisper / Parakeet / Qwen3-ASR） |
| `alvr/overlay_client` | Quad/Cylinder レイキャスト、`InputMaskState`、`OverlayManager`、O(1) ダーティ矩形キャッシュ付き高速 SDF UI キャンバス（`ui_canvas.rs`）＆ウィジェット（`ui_widgets.rs`）、レイアウト永続化 |
| `alvr/dashboard` | オーバーレイ設定およびオプトイン音声モデルのダウンロード・管理を行う ALVR Dashboard 専用 `Overlay` タブ |
| `alvr/graphics/src/overlay.rs` | `OverlayAtlasRenderer`（OES → sRGB ミップマップ付きスワップチェーン）および `OverlayUiRenderer`（`wgpu` ステージング → FBO 描画、Adreno UBWC 安全設計） |
| `alvr/client_openxr/src/overlay.rs` | 専用 2 本目 `MediaCodec` デコーダ管理、OpenXR `Quad` / `CylinderKHR` + `XR_FB_composition_layer_settings` + `XR_KHR_composition_layer_color_scale_bias` 提出 |

---

## ソースからのビルド手順

### 必要なツール（Windows ホスト + Android クライアント）
- Rust ツールチェーン（`rust-toolchain.toml` で自動選択）
- Visual Studio Build Tools（C++ ビルドツール）、`cmake`、`pkg-config`、`unzip`
- JDK 21（`JAVA_HOME`）、Android SDK（`ANDROID_HOME`）、Android NDK r26（`ANDROID_NDK_HOME`）、`cargo-apk`

### 1. クローンとサブモジュール初期化
```bash
git clone --recursive https://github.com/minetake01/ALVR-Overlay.git
cd ALVR-Overlay
```
（`--recursive` なしでクローンした場合は `git submodule update --init --recursive` を実行してください。）

### 2. 依存ライブラリの準備
```powershell
cargo xtask prepare-deps --platform windows --ci
cargo xtask prepare-deps --platform android --ci
```

### 3. Windows ストリーマーのビルド
```powershell
cargo xtask build-streamer --release
```
生成物は `build/alvr_streamer_windows/` に出力されます。`ALVR Dashboard.exe` を起動して SteamVR にドライバーを登録してください。

### 4. Android OpenXR クライアント APK のビルド・インストール
```powershell
cargo xtask build-client --release
adb install -r build/alvr_client_android/alvr_client_android.apk
```

### 5. テストの実行
```powershell
# ユニットテスト（プロトコル、アトラス配置、フレームペーサー、NAL パーサ、レイキャスト、入力マスク、UI ウィジェット）
cargo test -p alvr_overlay_protocol -p alvr_overlay_server -p alvr_overlay_client -p alvr_packets

# 実機ハードウェアスモークテスト（要 Windows デスクトップセッション + NVIDIA GPU）
cargo test -p alvr_overlay_server -- --ignored --nocapture
```

---

## 本家 ALVR ドキュメント

一般的な ALVR のセットアップ・ネットワーク設定・トラブルシューティングについては、本家 ALVR の Wiki を参照してください。
- [Installation Guide](https://github.com/alvr-org/ALVR/wiki/Installation-guide)
- [Troubleshooting](https://github.com/alvr-org/ALVR/wiki/Troubleshooting)
- [Building From Source](https://github.com/alvr-org/ALVR/wiki/Building-From-Source)

## ライセンス

本プロジェクトは [MIT License](LICENSE) の下で公開されています（オリジナル ALVR の著作権表示 `polygraphene`・`alvr-org` を継承）。
