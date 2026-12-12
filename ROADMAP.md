# ROADMAP.md — 現在地と次手

> **運用ルール（上書き更新専用）:** このファイルはリポジトリ内のタスク管理の正本とする。
> - 完了した項目はここから消し、実験の一次記録は `records/YYYY-MM-DD-<名前>.md` へ残す。
> - 大きな節目で数値や設計が変わったら [docs/current-state.md](docs/current-state.md) を更新し、末尾「最近の節目」の表は直近の主要項目だけに保つ。
> - Notion（Issues `IKA-1`〜`IKA-479`・Documents）は 2026-11-30 時点で凍結し、過去ログの参照専用とする。

最終更新: 2026-12-12（`origin/master` = `2cc198f2`＋本更新）

---

## 1. 今の本番構成

- **既定レギュレーション:** `gen9championsvgc2026regmd`（正本: [configs/shipped.json](configs/shipped.json)）
- **本番モデル:** `value-md4{,-s1}.pt` ＋ `vpq-md4{,-s1}.pt`（`q-mc6.pt` は `sm_root=q` / `d1` フォールバック専用）、`spreadPools: ["regmd-vgcpastes", "regmc-vgcpastes", "regmc-matchupweb", "pool120"]`
- **既定探索:** M-SM ＋ VPQ（`search=sm`, `sm_prior=vp`, `sm_root=vp`, `sm_pipe=2`。実時間時は `sm_async_oracle=True`, `sm_lanes=4`。カウント時計時は決定性保護のため非同期・レーンを自動で無効化）。本番推論は Rust CUDA サーバーのみ。
- **既定選出:** `play_human.py` / `ranked_entry.py` は VPQ 有効時に `M-SM 512`（実測平均 **1.56 秒**）、VPQ 不在時は `d1`（最大 90 秒）へフォールバック
- **既定の型・SP 推定:** CTS 信念は **`v3`**（`cts_belief.DEFAULT_BELIEF`）。真 OTS 非公開 SP（性格公開・SP 非公開）は **`evidence+hp+item`**（`ots_belief.DEFAULT_SP_BELIEF`、2 秒実時間 150 組 AIVAT `+1.39 Elo`・世界数 `-8.4%`・ノードセル `-5.1%` 確認のうえ昇格済み）。技分類フィルタ `+moves` もオプトイン実装済み（500 局で全帯単調改善）。
- **評価・SP 資産（`data/pool/` 配置済み）:** 未見 103 構築 `regmd-eval-unseen103.json`、プレイヤー完全分割 `regmd-sp-eval.json` / `regmd-sp-prior.json`、VGCPastes 実 SP `regmd-vgcpastes.json`（166 構築・138 名）・`regmc-vgcpastes.json`（751 構築・529 名）
- **CI:** GitHub Actions 全通過（`1ad5d246`・`1a2b18f4`）

---

## 2. 進行中（Now）

- **Gen-6 広域プール自己対戦（`4 × 50,000 = 200,000` 局）稼働中:** Limitless 82 大会ベース `regmd-wide-g6-82ev-sp`（4,534 構築・8,000 均等ペア、評価 3 プールとリーク 0）の 8,000 ペア事前選出解決（65 分完了、`max_gap 4.61e-14`）と 96 局スモーク（`selectionSolves = 0`）を経て、本番 20 万局を実行中。

---

## 3. 次にやること（Next・優先度順）

順序の基準は **期待 Elo ÷ 機械時間** とする。

### 優先度 1: Gen-6 広域データ学習（現行構造の継続／スクラッチ長期）と未見 2 秒評価
- **背景:** 12/12 午前の希釈解除比較で ① 同一 120 構築の反復が Value 上限であること、② 過去検証（`IKA-433`）でスクラッチ長期学習が M-C 再初期化 8 epoch を大きく上回ることを確認済み。82 大会・4,534 構築・8,000 ペアの Gen-6 自己対戦が進行中。
- **内容:**
  1. Gen-6 20 万局完了後、`encode_vpq.py` でデータセット化（Gen-6 単独および Gen-3〜6 累積の両面を確認）。
  2. **Rust 変更ゼロで即戦力を出す:** 現行アーキテクチャで ① 前世代 `vpq-md4` 継続学習、② スクラッチ長期学習（16〜20 epoch）を比較し、強い方を **未見 103 構築・2 秒カウント時計＋AIVAT（約 55 分）** で `vpq-md4` と対戦評価する。

### 優先度 2: NN 構造刷新のオフライン A/B 判定（勝者のみ Rust CUDA 移植）
- **背景:** Python 側オプトインで **候補 A（`--trunk-blocks 2`・共有 8 トークン Transformer）** と **候補 B（`--pairwise-relation`・own×foe ペア相互作用＋場 FiLM）** を実装済み（`28ed2ebc`、`rustnet.py` 拒否ガード付き）。本番推論は Rust CUDA のみとする方針。
- **内容:**
  1. Gen-6 広域データ（team-disjoint ホールドアウト）で「スクラッチ現行」対「候補 A」「候補 B」を同一条件でオフライン比較する。
  2. 明確な勝ち基準（team-disjoint Value Δ ≤ `-0.003` または Policy CE Δ ≤ `-0.03`）を超えた 1 案だけを Rust CUDA（`infer.cu` / `infer_gpu.rs` / `rnet.rs`）へ移植し、Torch パリティ `< 1e-4`・`infer-bench` ABBA・4 秒実時間 SPRT で判定する。

### 優先度 3: CTS/OTS 細部仕上げ（S2 偽ゼロ・`+moves` 既定化・UI）
- **内容:**
  1. `ots_belief +moves`（500 局全帯単調改善・サポート損ゼロ）の `DEFAULT_SP_BELIEF` 編入要否を判断する。
  2. CTS 信念の S2 構造化場記録に残る偽ゼロ（11 / 5,566）を解消し、`live_capture` を S2 形式へ対応させる（`kifu` / `match_store` の因果的 S2・CTS `v3` 対応は完了）。
  3. `play_human.py --hidden-sp` のブラウザ UI 表示を確認する。

### 優先度 4: 環境最適化 SP 実戦比較と探索・品質クリーンアップ
- **環境最適化 SP（`tools/optimize_sp.py`）:** `--scorer selection` は実推論サーバーで 3 分 12 秒・選出均衡勝率 `+2.29 pt` を確認済み。次は最適化前後チームの 2 秒カウント時計実戦対戦で Elo 効果を確認する。
- **探索設定の一貫性:** 素 OTS の `oracle=sall`（609 ms 消費）対 `oracle=none` の比較検証、M-SM 未使用定数（`PLAY_DISCOUNT`・`PLAY_MAX_LEVELS`）と初期値 `SM_PRIOR/ROOT="q"` の整理。
- **品質・保守:** Reg M-D 実大会チームでの `tools/diverge_report.py` 再計測、`rust/src/deepen/sm/decide.rs` の LP 失敗診断改善（Gen-5 part1 game 12984 再現確認）、`tools/worktree.py prune-merged` による統合済み worktree 棚卸し、旧 `q-mc6.pt` / `search=deepen` の段階整理。

---

## 4. 検証済み No-Go（繰り返さないこと）

| 項目 | 棄却根拠 |
|---|---|
| 均等累積＋生勝敗 78% のまま深い教師 20 万局を足すだけ（`md5` 現行レシピ） | Gen-5（4,096 sims）が 17.4% に希釈され、実戦は `regmd-eval` 4 秒 `+0.4 Elo`（367 組 H0）・未見 103 構築 2 秒 `+0.8 Elo` とほぼ互角 |
| CTS 控えの型の単純世界追加（`v3+benchu2+bx2` の既定化） | 4 秒実時間 250 組でノードセル `+37.9%`・探索ステップ `-7.9%` となり AIVAT **`-7.0 Elo [-22.8, +8.7]`**（既定 `v3` 維持） |
| NN 幅 1.5 倍・スリム化・安価状態特徴量 60 種 | 幅 1.5 倍は実戦 `−10.5 Elo`。スリム化は 1 ワーカーで速度差なし。安価特徴量 60 種は Value Δlogloss ≈ 0 |
| `sm_skip_done` ＋ `sm_oracle_ms=250` の既定化 | 400 組 4 秒実時間 SPRT で AIVAT `−4.22 Elo`（ステップ `−31.2%`）。既定 OFF を維持 |
| `sm_trees > 1`（ルート並列）の既定化 | 独立木分割により最大深さが低下し浅木バイアスが出る。既定 `1` を維持 |
| `sm_is=on`（OTS / CTS） | OTS `−6.5 Elo`（217 組 H0）、CTS は `leafEvals/s −60%`。既定 OFF を維持 |
| 選出専用 NN の学習 | 教師（`M-SM 512`）自体が 16k 参照のノイズ下限付近で上振れ ~0 Elo |
| 教師の `temp=1.0`・本番幅・`batch=16` | `temp`・本番幅は改善なし。`batch=16` は 5.5 倍遅延（`t8192 b64` の方が高効率） |
| こだわり正証拠・ゴツメ・2 個目メガ石・未存在持ち物 | オフライン検証で悪化または発火頻度が極小 |

---

## 5. 最近の節目（2026-12-04〜12-12）

詳細な条件・全数値は各記録ファイルを参照する。

| 日付 | 節目 | 主な結果 | 記録・主なコミット |
|---|---|---|---|
| 12/04〜12/07 | M-SM＋VPQ 基盤、2 段階 M-SM 選出、`sm_root=vp` 昇格 | M-SM・VPQ・CUDA 推論・2 ネット Policy 平均化を構築。`sm_root=vp` は 4 秒カウント時計 SPRT 270 組 H1 採択（AIVAT **`+3.2 Elo`**・VRAM −144 MB） | [12-04](records/2026-12-04-msm-vpq-foundation.md), [12-05a](records/2026-12-05-msm-selection-deep.md), [12-05b](records/2026-12-05-gen3-vpq-and-step3.md), [12-07](records/2026-12-07-sm-root-vp-sprt.md) (`38b604f4` ほか) |
| 12/06 | Reg M-D 規則・Rust エンジン対応 | Showdown 更新・新持ち物 8 種・しれいとう等の特性と語彙拡張を実装。120 試合差分試験で乖離率 `5.82% → 4.36%` | [2026-12-06-regmd-engine-support.md](records/2026-12-06-regmd-engine-support.md) (`5c928e9f`..`0caf4937`) |
| 12/07 | コード整理（Phase A〜F） | 推論サーバ統合・`shipped.json` schema 2・プロトコル v3・`deepen/`・`smnode/` 分割・内容ハッシュ選出ストアを整備 | [A–D](records/2026-12-07-phases-a-to-d-clean-sheet.md), [E](records/2026-12-07-phase-e-modernization.md), [F](records/2026-12-07-phase-f-structural-cleanup.md) (`c5be0ea2` ほか) |
| 12/06〜12/09 | Reg M-D 評価モデル `md1`〜`md4` 構築と本番昇格 | `md1`（対ゼロショット AIVAT `+30.2`）→ `md2`（`+15.0`）→ `md3`（`+14.2`）→ `md4`（`-1.2` H0・オフライン 8.3〜9.7σ 改善で承認昇格）。現行 768 sim 教師の飽和を確認 | [Gen-1](records/2026-12-06-regmd-gen1-training.md), [Gen-2](records/2026-12-07-regmd-gen2-training.md), [Gen-3](records/2026-12-08-regmd-gen3b-md3-promotion.md), [Gen-4](records/2026-12-09-regmd-gen4-md4-eval.md) (`222eb3b1`, `bc7f316a`) |
| 12/09〜12/11 | M-SM の 1 対戦大幅高速化 | `sm_pipe=2`（ステップ `+27.7%`）・交代待ちパイプライン（OTS `+12%` / CTS `+23.4%`）・CTS 並列パック（10s K=24 `+50.7%`）・`sm_async_oracle + sm_lanes=4`（4 スレッド SPRT 262 組 H1・AIVAT `+1.48 Elo`・ステップ **`+37.9%`**）を既定昇格 | [wave1](records/2026-12-09-rust-msm-cpu-profiling-and-wave1.md), [mt-pack](records/2026-12-10-single-match-mt-profile-and-pack.md), [pipe2](records/2026-12-10-sm-pipe2-sprt-promotion.md), [rep-pipe](records/2026-12-10-replace-resume-pipeline.md), [A-3](records/2026-12-10-stepA3-a1-l4-sprt.md) (`8c5c082f`..`8b5dd3b5`) |
| 12/11 | 3 本柱診断・CTS `v3`（+34.0 Elo）・真 OTS 非公開 SP（+68.0 Elo）・CI 緑化・Git 正本一本化 | CTS `v3` を既定昇格（累計約 `+39 Elo`）、真 OTS `evidence` 対 `neutral` `+68.0 Elo`、対人選出 `M-SM 512`（1.56 秒）、CI 全通過、タスク管理を Git 一本化（`89ffbcc9`） | [3本柱](records/2026-12-11-gamechanger-3pillar-diagnosis.md), [v3/OTS](records/2026-12-11-cts-belief-v3-and-true-ots-sp.md) (`f38d1c1e`..`3ba58d43`) |
| 12/12 | Gen-5 評価・新 SPRT 基準・OTS 既定昇格・SP 最適化検証・NN 候補 A/B・Gen-6 起動・戦略コーチ API | `md5` 互角（`+0.4〜+0.8 Elo`）と 120 構築固定の限界を確認し 2 秒基準＋`promote --allow-aivat` を正式改訂。`evidence+hp+item` を 2 秒実時間確認（`+1.39 Elo`・世界数 `-8.4%`）のうえ `spreadPools`（VGCPastes）と併せ既定昇格。`+moves`・連続技補正・`optimize_sp --scorer selection`（`+2.29 pt`）・Python 側 NN 候補 A/B・戦略コーチ分解 API・`kifu` 因果的 S2 / CTS `v3` 対応を統合。82 大会 4,534 構築・8,000 ペアの Gen-6 事前選出解決完了・20 万局自己対戦を起動 | [夜間評価](records/2026-12-12-gen5-md5-scaling-and-overnight-evals.md), [午前整備](records/2026-12-12-de-dilution-sp-pipeline-and-eval-standard.md), [午後・Gen-6起動](records/2026-12-12-ots-default-sp-optimizer-and-gen6-launch.md), [戦略コーチ・因果S2](records/2026-12-12-studio-coach-api-and-causal-s2.md) (`7d9d9af8`..`2cc198f2`) |
