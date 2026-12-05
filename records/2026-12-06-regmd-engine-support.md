# Reg M-D（`gen9championsvgc2026regmd`）エンジン・語彙拡張対応の実装記録（2026-12-06）

## 1. 概要

Pokémon Champions の VGC 2026 Regulation M-D（`gen9championsvgc2026regmd`）に向けて、Phase D1・D2-a・D2-b の 3 段階で上流 Showdown 更新、レギュレーションダンプ・語彙拡張、`VPQNet` / `QHead` の跨レギュレーション引き継ぎ、および Reg M-D の新規持ち物・特性・技の Rust エンジン実装を完了した（`master` `2fe95e5a`）。

全フェーズ終了時点で `tools/check.py --full` は 10/10 PASS、`cargo test --release` は 110 passed、`pytest` は **3,399 passed / 0 failed / 0 skipped / 0 xfailed** となった。Reg M-D における未実装拒否ゲートは **0 件** である（`ACKNOWLEDGED` に残るのは M-D 非登場の `iceface` のみ）。

---

## 2. Phase D1: Showdown 更新・ダンプ・語彙・モデル語彙拡張（`5c928e9f..85645441`）

### 2.1 Showdown 最新化とレギュレーションダンプ
- `vendor/pokemon-showdown` を `a5df8274e` から `7aa073fb2` へ更新した。
- `packages/sim-bridge/src/regulation.ts` で持ち物・メガシンカ表へ `ruleTable` フィルタを適用し、M-B・M-C に M-D 専用の 12 持ち物や新メガが混入しないようにした。また合法なメガフォルム専用特性（`specialorder`）をダンプへ取り込むようにした。
- `configs/regulations/gen9championsvgc2026regmd.json` を新設し、M-B・M-C・`configs/names/ja.json` を再生成した。
- 語彙は M-C を前方一致のまま追記し（`auraguard` と標準化技 10 種）、M-D の語彙ファイル（`configs/vocab/gen9championsvgc2026regmd.json`）は M-C を `extends` する形で生成した。

### 2.2 上流 Champions 仕様変更への追従
- `typechart` から `trapped` が削除された変更に対し、`rust/src/legal.rs` と `src/pokeuraou/actions.py` にゴーストタイプの拘束無効を直接実装した。
- ドラゴンエナジー（HP 比例威力）、どくぼうそう（攻撃 1.5 倍 → 威力 2 倍）、とっておき、はいすいのじん、ちからずく（だっしゅつボタン・レッドカード・ききかいひ等を抑止しない仕様）、`fnt` フラグを Showdown `7aa073fb2` と一致させた。

### 2.3 `VPQNet`・`QHead` の跨レギュレーション語彙拡張
- `src/pokeuraou/vpq.py`・`src/pokeuraou/qhead.py`・`src/pokeuraou/rustnet.py`・`tools/train_vpq.py` に追記型の語彙拡張ロードを実装した。既存の `value.py` と同様に埋め込み表の末尾をゼロ拡張し、`move_props` を対象レギュレーションのダンプから再構築する。
- `.rnet` のファイル名とヘッダに対象語彙指紋を含め、M-C 用と M-D 用のキャッシュ衝突を防いだ。また推論サーバの Q アーム（`describe_q`）が Value / VPQ アームと同じくヘッダの `source` を返すよう統一した。
- **スモークテスト:** Reg M-C の Gen-3 モデル `s51`・`s52` を Reg M-D（語彙指紋 `31c23c7038859a19`）へ拡張ロードし、GPU パリティ差最大 `2.4e-7`、ヒードラン・ラティオス・レジエレキ入りパーティでの M-SM 自己対戦 2 局（未対応注記 0 件）を確認した。
- **運用上の注意:** M-C 語彙の指紋更新（`93ca5109e98e72ec`）により、旧 M-C 語彙で符号化済みの学習データセットは指紋不一致で拒否されるため、再学習時は再符号化が必要である。

---

## 3. Phase D2-a: 新規持ち物 8 種・重要特性 3 種（`9fdc9005..52e6b531`）

| 対象 | 実装内容（Showdown `7aa073fb2` 準拠） |
|---|---|
| こだわりハチマキ / こだわりメガネ | 物理・特殊の攻撃側 1.5 倍（優先度 1、ボディプレス・イカサマ挙動含む）。技固定は既存の `isChoice` を使用 |
| とつげきチョッキ | 防御側が特防のときのみ 1.5 倍（サイコショック非適用）。Rust `legal.rs` と Python `actions.py` の双方で変化技を候補手から除外 |
| じゃくてんほけん | `onDamagingHit` で弱点被弾時に A/C +2・消費（固定ダメージ・身代わり・瀕死除外、ちからずく貫通）。非保持時は固定ダメージ JSON 参照を短絡化 |
| かえんだま / どくどくだま | 残余処理 order 28 sub 3 で自身へやけど・もうどく付与（状態別免疫・ミストフィールド判定、しんぴのまもり貫通） |
| ビビリだま | いかく反応で S +1・消費（クリアボディ等の防御時発動、−6 上限・身代わり時は不発） |
| ものまねハーブ | 相手の実際の上昇量を記録し、技後・交代・メガシンカ・残余処理 order 29 でコピー（あまのじゃく反転、ものまねハーブ・びんじょう同士の連鎖なし） |
| もらいび | Champions 仕様の永続 1.5 倍（優先度 5、ヒードランのメガシンカ後も維持）。既存 `xfail`（`test_showdown_volatiles_port.py`）を解消しリポジトリ全体で `xfail` 0 件 |
| てんねん | ダメージ・命中双方で相手ランクを無視（ボディプレスの B・イカサマの A 含む、かたやぶり貫通・とくせいガード防御） |
| とくべつちゅうもん | メガシャリタツのメガシンカ時・再登場時に C +1 |

- **検証:** 新規オラクル 42 件（`tests/test_regmd_items_oracle.py`・`tests/test_regmd_abilities_oracle.py`）＋候補手比較を追加。修正前 `85645441` exe で 39 件失敗・対照 6 件通過を確認した。

---

## 4. Phase D2-b: しれいとう・いっちょうあがり等コアギミック（`ff6df8d2..2fe95e5a`）

| 対象 | 実装内容（Showdown `7aa073fb2` 準拠） |
|---|---|
| しれいとう / いっちょうあがり | `rust/src/commander.rs` を新設。合体（5 能力 +2、シャリタツの予定行動キャンセル）、交代・吹き飛ばし・とんぼがえり・だっしゅつボタン不可、Champions 仕様の単体攻撃リダイレクトと範囲技からの除外（ヘイラッシャ単独被弾時は等倍）、ヘイラッシャ撃破時の解除、候補手でのシャリタツ自動 `pass`、いっちょうあがりの姿別ランク上昇（そった A / たれた B / のびた S、シャリタツ生存条件） |
| きずなへんげ | 撃破時 A/C/S +1（1 対戦 1 回、`bondTriggered` を `position.ts` / `position.py` / `position.rs` で保持）。ゲッコウガ-サトシのメガシンカにも対応 |
| きょうえん | 登場時に味方の能力ランクと急所系揮発状態（きあいだめ・ドラゴンエール等）をコピー |
| ダウンロード | 相手場ポケモンの実効防御・特防合計を比較し C +1 または A +1（ワンダールーム対応） |
| アナライズ | 対象がそのターン後半に行動しない場合に威力 `5325/4096` 倍 |
| スロースタート | 登場時 5 ターン A・S 半減（`activeTurns` 連動の残余減算・交代時解除）。`BindCache` の `mon_words` にも稼働フラグを含めてキャッシュ汚染を防止 |
| にぎりつぶす | Showdown の整数式による相手 HP 比例威力を実装 |

- **語彙互換:** `encode.py` の `VOLATILES` は変更せず、Reg M-D の語彙指紋（`31c23c7038859a19`）と `s51+s52` のウォームスタート互換を維持した（`commanding` 等は `volatile_other` に収容）。
- **検証:** 新規オラクル 39 件（`tests/test_regmd_commander_oracle.py`）＋`BindCache` 単体テストを追加。修正前 `52e6b531` exe で 36 件失敗・対照 3 件通過を確認した。

---

## 5. 既存 M-C 挙動への影響と速度計測

- **M-C 規則変化の記録:** Showdown `7aa073fb2` 追従および Phase D2-a/b の規則実装により、M-C 対戦でも以下が Showdown 準拠へ変化する。
  - 技性能（いわなだれ命中 95%・怯み 20% など）、ちからずくの副次解除、もらいび 1.5 倍（`regmc-matchupweb` に 7 体）、てんねん（`pool120` に 2 体）、アナライズ（M-C に 4 種）、くろいきり、単独対象への `allAdjacent` 等倍化。
- **速度計測（`fill-bench`、`C:/tmp/ika471/dump/47116.jsonl`、`--repeats 2`、ABBA×2）:**
  - `Turn` の `will_move` を `u8` ビットマスク化して構造体サイズを `master` と同じ `664 B` へ戻し、`commander` 判定をインライン化＋非 `commander` 盤面で早期リターンした。
  - 結果: `master`（`52e6b531`）`12.89 / 12.78 / 12.83 / 12.73`（平均 `12.81 µs/turn`）対 Phase D2-b（`2fe95e5a`）`13.12 / 13.36 / 13.44 / 13.60`（平均 `13.38 µs/turn`、+0.57 µs/turn）。M-SM 探索全体では約 0.6% 未満の増加であり、Reg M-D 全規則対応のコストとして許容した。
- **既知の制限（次期エンコーダ拡張向け）:** `bind` 特徴量は合体中のシャリタツを攻撃側・防御側として数える（`ENCODING_REVISION` を変えない制約のため現行据え置き）。またヘイラッシャの候補手には合体中シャリタツ向けの味方対象技が残る（Showdown も受理して失敗するため合法手は一致）。
