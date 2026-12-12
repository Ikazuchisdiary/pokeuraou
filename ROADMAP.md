# ROADMAP.md — 現在地と次手

> **運用ルール（上書き更新専用）:** このファイルはリポジトリ内のタスク管理の正本とする。
> - 完了した項目はここから消し、実験の一次記録は `records/YYYY-MM-DD-<名前>.md` へ残す。
> - 大きな節目で数値や設計が変わったら [docs/current-state.md](docs/current-state.md) を更新し、末尾「最近の節目」の表は直近の主要項目だけに保つ。
> - Notion（Issues `IKA-1`〜`IKA-479`・Documents）は 2026-11-30 時点で凍結し、過去ログの参照専用とする。

最終更新: 2026-12-12（`origin/master` = `77208a69`＋本更新）

---

## 1. 今の本番構成

- **既定レギュレーション:** `gen9championsvgc2026regmd`（正本: [configs/shipped.json](configs/shipped.json)）
- **本番モデル:** `value-md4{,-s1}.pt` ＋ `vpq-md4{,-s1}.pt`（`q-mc6.pt` は `sm_root=q` / `d1` フォールバック専用）、`spreadPools: ["regmc-matchupweb", "pool120"]`
- **既定探索:** M-SM ＋ VPQ（`search=sm`, `sm_prior=vp`, `sm_root=vp`, `sm_pipe=2`。実時間時は `sm_async_oracle=True`, `sm_lanes=4`。カウント時計時は決定性保護のため非同期・レーンを自動で無効化）
- **既定選出:** `play_human.py` / `ranked_entry.py` は VPQ 有効時に `M-SM 512`（実測平均 **1.56 秒**）、VPQ 不在時は `d1`（最大 90 秒）へフォールバック
- **既定の型・SP 推定:** CTS 信念は **`v3`**（`cts_belief.DEFAULT_BELIEF`）。真 OTS 非公開 SP（性格公開・SP 非公開）は `ots_belief.py`（`--ots-hidden sp` / `--hidden-sp`）対応済みで、`oracle` 対 `evidence` は AIVAT `-1.5 Elo` と上限回収済み
- **評価・SP 資産（`data/pool/` 配置済み）:** 未見 103 構築 `regmd-eval-unseen103.json`、プレイヤー完全分割 `regmd-sp-eval.json` / `regmd-sp-prior.json`、VGCPastes 実 SP `regmd-vgcpastes.json`（166 構築・138 名）・`regmc-vgcpastes.json`（751 構築・529 名）
- **CI:** GitHub Actions 全通過（`1ad5d246`・`1a2b18f4`）

---

## 2. 進行中（Now）

- なし（夜間〜午前の全工程完了。次はユーザー確認のうえ優先度 1 から着手）

---

## 3. 次にやること（Next・優先度順）

順序の基準は **期待 Elo ÷ 機械時間** とする。

### 優先度 1: 広域構築プール＋3 段ハイブリッド SP による Gen-6 生成と前世代継続学習
- **背景:** 12/12 午前の希釈解除比較で ① 前世代 `md4` からの低 LR 継続学習（4 epoch・26 分）が M-C 再初期化（8 epoch・35 分）に全項目圧勝すること、② 同一 120 構築上の重み付けだけでは Value 天井を超えないことを確認した。広域 Gen-6 用の全ツール（`fetch_vgcpastes`・`refresh_pools`・`augment_pool_sp`・`sample_pairs`・`presolve_selection`・`selfplay --pair-list`・`optimize_sp`）は `master` 統合済み。
- **内容:**
  1. ステージング済みの最新 Limitless 82 大会（3,782 有効シート・2,036 アーキタイプ）を `data/standings/limitless-regmd` へ正式反映し、`tools/refresh_pools.py` で最新 82 大会ベースの広域学習プール（2,000〜4,000 構築・3 段ハイブリッド SP 水増し）と 8,000 ペアのマニフェストを構築する（31 大会キャッシュ版 `regmd-wide-g6-sp` 1,958 構築・8,000 ペアは生成検証済み）。
  2. `tools/presolve_selection.py --pair-list` ＋ `--selection-content-store` で 8,000 ペアを事前解決し、`--pair-list` 付きで **Gen-6 自己対戦** を回す。
  3. 学習は前世代 `md4` からの低 LR 継続学習（または広域データ重み付け）を採用し、**未見 103 構築・2 秒カウント時計＋AIVAT（約 55 分）** で判定する。

### 優先度 2: 実 SP 拡充（VGCPastes 917 構築）と `ots_belief +item`（`+hp+item`）の既定化検討
- **根拠:** 12/12 午前の新形式 500 局（10,894 読み・リークなしプレイヤー分割）オフライン検証で、`evidence+item` は現行 `evidence` に対し `pSP 0.7016 → 0.7267 (+0.0251)`・`spLogLoss 1.2387 → 1.2096`・**探索世界数 `-7.7%`**（`+hp+item` で `pSP 0.7302`・世界数 `-9.6%`）と精度向上と速度向上を両立した。
- **内容:**
  1. `configs/shipped.json` の `spreadPools` へ `regmd-vgcpastes`（166 構築・138 名・新参 45 種族）と `regmc-vgcpastes`（751 構築・529 名）を追加する可否と、`ots_belief` の既定を `evidence+item` / `evidence+hp+item` へ昇格する可否を最終確認する（必要なら VGCPastes M-D 138 名プレイヤー分割での 2 秒確認を実施）。
  2. CTS 信念の S2 構造化場記録に残る偽ゼロ（11 / 5,566）を解消し、`live_capture` / `kifu` を S2 形式へ対応させる。
  3. `play_human.py --hidden-sp` のブラウザ UI 表示を確認する。

### 優先度 3: NN 構造刷新（対面 Attention）と教師目標の質向上
- **背景:** 74.6 万パラメータの独立エンコード＋プーリング構造では `md3` 以降 OTS 4 秒レートが頭打ちになっている。
- **内容:**
  1. 場の 4 体間の相互作用を直接扱う **Attention 構造（旧 `IKA-90`）** を設計し、推論コストとの引き換えを 4 秒実時間 SPRT で検証する。
  2. 勝敗ラベルの乱数運除去（旧 `IKA-195`）や既存局の新 Value 読み直し（旧 `IKA-96`）を設計する。

### 優先度 4: 環境最適化 SP エンジンの実戦検証と探索・品質クリーンアップ
- **環境最適化 SP（`tools/optimize_sp.py`）:** `--scorer selection` で実際の Reg M-D 構築の SP を最適化し、元のテンプレ SP 構築との 2 秒カウント時計対戦で勝率向上を実測する。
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
| 12/12 | Gen-5 `md5` 評価・希釈解除比較・新 SPRT 基準・広域 Gen-6 / SP 最適化基盤・`+item` 検証 | `md5` は実戦互角（`+0.4〜+0.8 Elo`）、前世代継続学習が M-C 再初期化に全項目圧勝、120 構築固定の限界を確認。M-SM 時間勾配（`1s→2s +11.0`, `2s→4s +2.3`）に基づき 2 秒基準と `promote --allow-aivat` を正式改訂。真 OTS 上限回収済み（`-1.5 Elo`）、`+item` で `pSP +0.025`・世界数 `-7.7%`。CTS `bx2` は `-7.0 Elo` で不採用。広域 Gen-6・SP 水増し・SP 最適化基盤を全統合 | [夜間評価](records/2026-12-12-gen5-md5-scaling-and-overnight-evals.md), [午前整備・検証](records/2026-12-12-de-dilution-sp-pipeline-and-eval-standard.md) (`7d9d9af8`..`77208a69`) |
