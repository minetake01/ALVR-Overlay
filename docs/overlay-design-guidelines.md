# ALVR OpenXR Overlay デザインガイドライン — 「Optical Slate」

本ドキュメントは、ALVR OpenXR ネイティブオーバーレイ UI のデザインテーマと意思決定方針を定めるガイドラインです。  
個々の画面寸法や実装パラメータの仕様書ではなく、**今後新しい UI・機能・操作系を設計または見直す際に立ち返るための普遍的な判断基準**として維持します。

---

## 1. デザインテーマ：Optical Slate（光学スレート）

**コンセプト**: *VR 空間の照明と世界観に干渉しない、静謐な光学ガラス計器*

VR 空間はゲームやソーシャル空間ごとに背景の明度・彩度・雰囲気が大きく変化します。オーバーレイ UI が強い彩度や過剰な装飾を持つと没入感を損ね、同時に文字の視認性も低下します。**Optical Slate** は次の 3 つの美学を軸にします。

1. **無彩色ベースの暗色光学面**: 純黒ではなくわずかに温度感を持った深い暗色スレートを基調とし、明るい空間でも暗い空間でも背景から静かに分離させる。
2. **繊細な境界表現**: 強い影や太い枠に頼らず、極細の半透明ハイライト境界で面と階層を示す。
3. **抑制されたアクセントと意味論的な色使い**: 通常状態は無彩色に抑え、選択・操作中の要素にのみ単一のアクセント色を用いる。緑・琥珀・赤といった信号色は、状態診断（正常・注意・警告／破壊的操作）のみに限定する。

---

## 2. 意思決定方針（Design Decision Principles）

UI 構成・機能配置・表現で判断に迷った場合は、以下の優先順位で意思決定します。

### 1. 段階的開示（Progressive Disclosure）
- 常に視界に入る領域や主要操作面には、**日常的に使う最小限の要素だけ**を置く。
- 変更頻度の低い設定（配列切替・フォームファクタ・詳細オプション等）はメインの操作面から切り離し、設定画面やホスト側ダッシュボードへ退避させる。

### 2. 視界と没入の保護（Zero Unwanted Intrusion）
- UI は「必要な瞬間にだけ現れ、意識が逸れたら即座に消える」ことを原則とする。
- 特に手首などの常時トラッキング対象に紐づく UI は、通常プレイ中の誤表示を徹底して防ぎ、**意図的に視線を向けた時のみ**静かに現れるように設計する。

### 3. 実装裏付けの厳守（Zero Fake Controls）
- 画面に配置するボタン・トグル・設定項目・統計値は、すべて実際の動作と 1:1 で結びついていること。
- 効果のない設定や未実装のプレースホルダを UI に残さない。

### 4. ネイティブ合成と低遅延の優先（Hardware & Performance First）
- VR におけるフレームレート低下は快適性を直接損なうため、見た目の装飾よりも **フレーム予算の維持と描画・転送コストの最小化** を常に優先する。
- 透過・フェード・輝度・曲面といった光学変化はハードウェアコンポジタに委ね、CPU 側の再描画や転送は実際に変化した最小領域に限定する。

### 5. 高頻度操作への無演出（Zero-Latency Input）
- キー入力・ポインター移動・直接ドラッグなど 1 セッション中に何度も繰り返す操作には、演出のための遅延やバウンスを入れない。
- アニメーションは空間的な文脈変化（UI の出現・退場・展開）に限って使用する。

### 6. OS ネイティブ機能の尊重とオプトイン原則（Native First & Opt-In）
- 文字変換など OS が既に成熟した体験を提供している領域は独自再実装せず、OS 側の仕組みを素直に活かす。
- 大容量のモデルや外部ランタイムを伴う拡張機能（音声入力など）は **既定で無効（オプトイン）** とし、利用者が明示的に選択するまで一切のダウンロードや常駐を行わない。

---

## 3. 視覚・空間設計の指針

- **文字とアイコンの明瞭性**: VR ヘッドセットの光学系越しでも一目で判読できるよう、情報密度を詰め込みすぎず十分なコントラスト差と余白を確保する。アイコンは解像度に依存しない簡潔な線画・図形で統一し、sRGB 色空間を一貫して保つ。
- **トリガー起点の空間構造**: ポップオーバーや補助シートは、空間の中央に唐突に出現させるのではなく、呼び出し元となるボタンやエッジを起点として連続的に展開させる。
- **ゲーム入力との明確な分離**: オーバーレイ操作中の入力は VR アプリケーション側へ一切漏らさない設計を基本とし、誤爆への不安なく操作できる安心感を優先する。
- **VR と PC ダッシュボードの役割分担**: プレイ中の即時操作・微調整は VR 内で完結させつつ、初期設定・モデル管理・詳細構成のような管理タスクは PC 側の ALVR Dashboard から快適に行えるようにし、PC 側の設定と HMD 側だけで完結する設定は分けて管理する。両方から扱う設定（上限 FPS、通知 ON/OFF など）はホストを正本として同期する。

---

## 4. モーション設計の指針

UI モーション原則（[aiforui.dev/skills](https://aiforui.dev/skills)）を VR 空間へ適用する際の普遍的な方針です。

- **強いイーズアウトで始め、跳ねずに止める**: 出現・退場ともに初動を素早く立ち上げ、バウンスやオーバーシュートなしで静かに静止させる（UI の出現にイーズインは使わない）。
- **短時間・非対称の退場**: トランジションは操作の待ち時間を感じさせない短い時間に収め、閉じる動きは開く動きよりさらに軽快に終わらせる。
- **微小スケールとオリジン固定**: 無（スケール 0）から膨張させるのではなく、実寸に近い状態からトリガー辺を基準にすっと立ち上げる。
- **完全割り込み可能 & Reduced Motion 尊重**: 途中反転してもスナップせず滑らかに引き返し、モーション軽減設定時は即座に無演出へ切り替えられるようにする。

---

## 5. UI リファレンス（テーマの適用例）

以下は上記テーマと方針を適用した現在のオーバーレイ UI の実例です。

| Wrist Watch | Wrist Quick Menu |
| :---: | :---: |
| <img src="images/ui-wrist-watch.png" width="320" alt="Optical Slate Wrist Watch"/> | <img src="images/ui-wrist-menu.png" width="400" alt="Optical Slate Wrist Quick Menu"/> |

<p align="center">
  <img src="images/ui-control-rail.png" width="440" alt="Optical Slate Panel Control Rail"/><br/><br/>
  <img src="images/ui-control-rail-optimize.png" width="440" alt="Panel Control Rail with the optimize-resolution button (shown only when the primary monitor is under-resolved for the panel)"/><br/>
  <sub>解像度不足時のみ表示される「最適化」ボタン（アンバー）</sub><br/><br/>
  <img src="images/ui-panel-inspector.png" width="500" alt="Optical Slate Panel Inspector"/>
</p>

| ALVR Live Telemetry | Global Settings |
| :---: | :---: |
| <img src="images/ui-metrics.png" width="420" alt="ALVR Live Telemetry"/> | <img src="images/ui-settings-general.png" width="420" alt="Overlay Global Settings"/> |

<p align="center">
  <img src="images/ui-keyboard.png" width="700" alt="Compact 75% ANSI Keyboard"/><br/><br/>
  <img src="images/ui-keyboard-jis.png" width="700" alt="Compact 75% JIS Keyboard"/><br/><br/>
  <img src="images/ui-keyboard-full.png" width="820" alt="Full-Size 100% Keyboard"/>
</p>

| Standalone Numpad | Toast Notification |
| :---: | :---: |
| <img src="images/ui-numpad.png" width="220" alt="Standalone Numpad"/> | <img src="images/ui-notification.png" width="420" alt="Toast Notification"/> |
