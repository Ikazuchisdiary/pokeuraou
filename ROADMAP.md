# ROADMAP.md — 現在地と次手

> **運用ルール（上書き更新専用）:** このファイルはリポジトリ内のタスク管理の正本とする。
> - 完了した項目はここから消し、実験の一次記録は `records/YYYY-MM-DD-<名前>.md` へ残す。
> - 大きな節目で数値や設計が変わったら [docs/current-state.md](docs/current-state.md) を更新し、末尾「最近の節目」の表は直近の主要項目だけに保つ。
> - Notion（Issues `IKA-1`〜`IKA-479`・Documents）は 2026-11-30 時点で凍結し、過去ログの参照専用とする。

最終更新: 2026-12-12（`origin/master` = `3ba58d43`）

---

## 1. 今の本番構成

- **既定レギュレーション:** `gen9championsvgc2026regmd`（正本: [configs/shipped.json](configs/shipped.json)）
- **本番モデル:** `value-md4{,-s1}.pt` ＋ `vpq-md4{,-s1}.pt`（`q-mc6.pt` は `sm_root=q` / `d1` フォールバック専用）、`spreadPools: ["regmc-matchupweb", "pool120"]`
- **既定探索:** M-SM ＋ VPQ（`search=sm`, `sm_prior=vp`, `sm_root=vp`, `sm_pipe=2`。実時間時は `sm_async_oracle=True`, `sm_lanes=4`。カウント時計時は決定性保護のため非同期・レーンを自動で無効化）
- **既定選出:** `play_human.py` / `ranked_entry.py` は VPQ 有効時に `M-SM 512`（実測平均 **1.56 秒**）、VPQ 不在時は `d1`（最大 90 秒）へフォールバック
- **既定の型・SP 推定:** CTS 信念は **`v3`**（`cts_belief.DEFAULT_BELIEF`）。真 OTS 非公開 SP（性格公開・SP 非公開）は `ots_belief.py`（`--ots-hidden sp` / `--hidden-sp`）対応済み
- **CI:** 12/11 に `package-lock.json`（`pg` 本体不足）・pytest skip 上限・pipe 固定テストを修正し、GitHub Actions 全通過（`1ad5d246`・`1a2b18f4`）

---

## 2. 進行中（Now）

- **Gen-5（`md5 ×2`）の学習・オフライン評価:**
  - レシピ C（`4,096/512 sims`, `batch 64`, `temp 0.5`, `width 16`, 終盤 `p_full 0.85`）での 20 万局生成（276 分。part1 で LP 異常打ち切り 1 局、part2〜4 は 0 局）と Gen-1〜5（115 万局）の変換（21.7 分、Value 1,413 万行 1.8 GB・Policy 308 万ビュー 累積 62.3 GB＝Gen-4 49.8 GB 比 +12.5 GB で正常・新規特徴量拒否 0 件）が完了。
  - 現在 `C:/tmp/regmd_gen5/train_md5/` で `md5 ×2`（`s112`・`s111`）の学習とオフライン評価（未見 Gen-5 / Gen-4 切り出し＋Rust CUDA 一致確認）を実行中。
  - 根拠: [records/2026-12-11-pillar2a-teacher-depth-ablation.md](records/2026-12-11-pillar2a-teacher-depth-ablation.md)（`2a5e41d3`）。
- **真 OTS 非公開 SP の HP 固定割合尤度（`hp`）と標準基底候補（`basis`）の評価待ち:**
  - 実装・レビュー修正（`71cf64c8`・`cd89e764`・`1a2b18f4`、既定挙動は不変）と、修正後コードでのオフライン再計測（`+hpinfer` で `P(真SP) 0.7244 → 0.7282`）が完了。
  - 残作業: 4 秒実戦 SPRT による既定昇格の可否判定（`md5` 評価後に着手）。
- **CTS 信念の控えの型不確実性（`benchu` / `bx`）の評価待ち:**
  - 実装とレビュー統合が完了（`3ba58d43`、既定挙動は不変）。オフライン 436 局（8,988 読）で `benchu2+bx2` は控えの正解型カバー率 `43.0% → 55.3%`・勝敗に効く要素のカバー率 `67.4% → 78.5%`・場＋控え網羅率 `29.1% → 32.8%`（読み増加 +1〜7 ms）。
  - 残作業: `md5` 評価後に 4 秒実時間 SPRT（`v3+benchu2+bx2` 対 `v3`、対照 `v3+worlds6` 対 `v3`）で評価。

---

## 3. 次にやること（Next・優先度順）

順序の基準は **期待 Elo ÷ 機械時間** とする。

### 優先度 1: Gen-5（`md5 ×2`）のオフライン確認・対戦評価・昇格判断
- **期待値:** **`+5〜+15 Elo`**（OTS・CTS 共通）
- **内容:** 学習中の `md5 ×2` のオフライン評価と CUDA 一致を確認し、4 秒実時間またはカウント時計 AIVAT SPRT（`md5 ×2` 対 `md4 ×2`）で判定する。ユーザー承認後に `tools/promote.py` で昇格する。
- **補足:** 自己対戦ワーカー（16 並列）は CPU 律速で GPU 使用率 54〜66% に留まるため、必要なら単一スレッド経路のホットスポット最適化も検討する。

### 優先度 2: 真 OTS 非公開 SP の残余ギャップ計測と仕上げ
- **期待値:** `evidence` 対 `neutral` は **`+68.0 Elo`** を達成済み。オフラインの `P(真SP)` は `0.696`（`+hpinfer` で `0.7282`）に留まり、未観測 SP 差に伸びしろがある。
- **内容:**
  1. `evidence` 対 `oracle` および `evidence` 対 `prior` の 4 秒 SPRT で残余上限とオンライン尤度の上乗せを確定する。
  2. 実装・オフライン再計測済みの `hp`（固定割合 HP 変化の逆算）と `basis`（標準基底 SP 候補）を 4 秒 SPRT で評価する。
  3. `play_human.py --hidden-sp` のブラウザ UI 表示を確認する（端末表示と `sheets` イベントは秘匿済み）。

### 優先度 3: CTS 信念の残余オラクル上限（残り約 +50 Elo）の回収
- **現状:** `v1 → v2 (+5.1 Elo)` ＋ `v2_old → v3 (+34.0 Elo)` で約 `+39 Elo` を回収した。リーク除外オラクル上限（`+89.5 Elo`）の約半分が残っている。
- **内容:**
  1. **控えポケモンの型不確実性（`benchu2+bx2`）の実戦評価:** 実装済み（`3ba58d43`）。4 秒実時間 SPRT（`v3+benchu2+bx2` 対 `v3`、対照 `v3+worlds6` 対 `v3`）で勝率と計算コストの引き換えを判定する。
  2. **同一時間での世界数・粒子数拡張:** `max_worlds` 4 → 6〜8、`particles` 4 → 8（オフラインでフルセット網羅率 `68.8% → 73.9%`）を 4 秒 SPRT で検証する。
  3. **S2 構造化場記録の仕上げ:** 新形式ログに残る偽ゼロ（11 / 5,566）を解消し、`live_capture` / `kifu` を S2 形式へ対応させる。
  4. **実 SP データの拡充:** 新規大会・レンタル構築の実 SP を `spreadPools` へ追加し、Reg M-D 新規参入種族の無配分落ちを減らす。
  5. **ターン 1 のカバー率改善:** 珍しい持ち物（下限 `1e-6` 落ち 14.3%）への平滑化強化と、構築軸別の事前分布を精緻化する。

### 優先度 4: 長時間思考スケール（16 秒対 4 秒）と Gen-6 教師目標の質向上
- **長い持ち時間で伸びない原因の解消（旧 `IKA-477`・`IKA-478`）:** 16 秒相当対 4 秒相当の `SPRT(0, +10)` が H1 に届いていない。対人戦（1 手 30〜45 秒）の強さに直結するため、原因を切り分けて改善する。
- **Gen-6 向け教師目標の質向上（旧 `IKA-195`・`IKA-92`・`IKA-96`）:** 勝敗ラベルからの乱数運除去、TD 目標に混ぜる探索値の較正、既存 115 万局の新規 Value モデルによる読み直しを設計・検証する。
- **その他の中位候補:** 構築分布のずれ対策（大会構築追加・探索器 `IKA-445`）、鏡の局 1 ターン目の席非対称性調査（`IKA-475`）、SPSA パラメータ調整（`IKA-290`）、評価モデルへの注意機構（`IKA-90`）。

### 優先度 5: Reg M-D 乖離再計測と品質・運用整備
- `tools/diverge_report.py` を Reg M-D の実大会チームで回し、Showdown との乖離内訳を更新する（現在の詳細内訳は Reg M-C 時代の数値のみ）。
- `rust/src/deepen/sm/decide.rs` の LP 失敗診断を改善する（非有限値検査を `solved` より前へ移動し、`root.solves > 1` 時の直前均衡フォールバック・失敗理由ログを追加。Gen-5 part1 の game 12984 で 1 局再現確認）。
- プレイヤー分割実 SP 評価プール（現状 `C:/tmp/ika_ots_cts3/player_split/`）と生成スクリプトを `data/pool/` 等へ恒久配置する。
- 必要なら `tools/time_match.py` の OTS 選出へ `M-SM 512`（1 組 0.8〜1.5 秒）をオプションまたは既定で導入する。
- 統合済みの古い worktree を `uv run python tools/worktree.py prune-merged` で棚卸しする。

---

## 4. 検証済み No-Go（繰り返さないこと）

| 項目 | 棄却根拠 |
|---|---|
| NN 幅 1.5 倍・スリム化・安価状態特徴量 60 種 | 幅 1.5 倍は実戦 `−10.5 Elo`。スリム化は 1 ワーカーで速度差なし。安価特徴量 60 種は Value Δlogloss ≈ 0 |
| `sm_skip_done` ＋ `sm_oracle_ms=250` の既定化 | 400 組 4 秒実時間 SPRT で AIVAT `−4.22 Elo`（ステップ `−31.2%`）。既定 OFF を維持 |
| `sm_trees > 1`（ルート並列）の既定化 | 独立木分割により最大深さが低下し浅木バイアスが出る。既定 `1` を維持 |
| `sm_is=on`（OTS / CTS） | OTS `−6.5 Elo`（217 組 H0）、CTS は `leafEvals/s −60%`。既定 OFF を維持 |
| 選出専用 NN の学習 | 教師（`M-SM 512`）自体が 16k 参照のノイズ下限付近で上振れ ~0 Elo |
| 教師の `temp=1.0`・本番幅・`batch=16` | `temp`・本番幅は改善なし。`batch=16` は 5.5 倍遅延（`t8192 b64` の方が高効率） |
| こだわり正証拠・ゴツメ・2 個目メガ石・未存在持ち物 | オフライン検証で悪化または発火頻度が極小 |

---

## 5. 最近の節目（2026-12-04〜12-11）

詳細な条件・全数値は各記録ファイルを参照する。

| 日付 | 節目 | 主な結果 | 記録・主なコミット |
|---|---|---|---|
| 12/04〜12/07 | M-SM＋VPQ 基盤、2 段階 M-SM 選出、`sm_root=vp` 昇格 | M-SM・VPQ・CUDA 推論・2 ネット Policy 平均化を構築。`sm_root=vp` は 4 秒カウント時計 SPRT 270 組 H1 採択（AIVAT **`+3.2 Elo`**・VRAM −144 MB） | [12-04](records/2026-12-04-msm-vpq-foundation.md), [12-05a](records/2026-12-05-msm-selection-deep.md), [12-05b](records/2026-12-05-gen3-vpq-and-step3.md), [12-07](records/2026-12-07-sm-root-vp-sprt.md) (`38b604f4` ほか) |
| 12/06 | Reg M-D 規則・Rust エンジン対応 | Showdown 更新・新持ち物 8 種・しれいとう等の特性と語彙拡張を実装。120 試合差分試験で乖離率 `5.82% → 4.36%` | [2026-12-06-regmd-engine-support.md](records/2026-12-06-regmd-engine-support.md) (`5c928e9f`..`0caf4937`) |
| 12/07 | コード整理（Phase A〜F） | 推論サーバ統合・`shipped.json` schema 2・プロトコル v3・`deepen/`・`smnode/` 分割・内容ハッシュ選出ストアを整備 | [A–D](records/2026-12-07-phases-a-to-d-clean-sheet.md), [E](records/2026-12-07-phase-e-modernization.md), [F](records/2026-12-07-phase-f-structural-cleanup.md) (`c5be0ea2` ほか) |
| 12/06〜12/09 | Reg M-D 評価モデル `md1`〜`md4` 構築と本番昇格 | `md1`（対ゼロショット AIVAT `+30.2`）→ `md2`（`+15.0`）→ `md3`（`+14.2`）→ `md4`（`-1.2` H0・オフライン 8.3〜9.7σ 改善で承認昇格）。現行 768 sim 教師の飽和を確認 | [Gen-1](records/2026-12-06-regmd-gen1-training.md), [Gen-2](records/2026-12-07-regmd-gen2-training.md), [Gen-3](records/2026-12-08-regmd-gen3b-md3-promotion.md), [Gen-4](records/2026-12-09-regmd-gen4-md4-eval.md) (`222eb3b1`, `bc7f316a`) |
| 12/09〜12/11 | M-SM の 1 対戦大幅高速化 | `sm_pipe=2`（ステップ `+27.7%`）・交代待ちパイプライン（OTS `+12%` / CTS `+23.4%`）・CTS 並列パック（10s K=24 `+50.7%`）・`sm_async_oracle + sm_lanes=4`（4 スレッド SPRT 262 組 H1・AIVAT `+1.48 Elo`・ステップ **`+37.9%`**）を既定昇格 | [wave1](records/2026-12-09-rust-msm-cpu-profiling-and-wave1.md), [mt-pack](records/2026-12-10-single-match-mt-profile-and-pack.md), [pipe2](records/2026-12-10-sm-pipe2-sprt-promotion.md), [rep-pipe](records/2026-12-10-replace-resume-pipeline.md), [A-3](records/2026-12-10-stepA3-a1-l4-sprt.md) (`8c5c082f`..`8b5dd3b5`) |
| 12/11 | 3 本柱の定量診断・選出 `M-SM 512` 化・教師深さ切り分け | CTS 信念オラクル上限 **`+72.7〜+89.5 Elo`** を特定。対人選出を `d1` → `M-SM 512`（**1.56 秒**）へ更新。教師 `768 → 4,096 sims` で中盤最善手一致率 **`41% → 74%`** を確認し Gen-5 レシピ C を確定 | [3本柱](records/2026-12-11-gamechanger-3pillar-diagnosis.md), [柱2-a](records/2026-12-11-pillar2a-teacher-depth-ablation.md) (`f19f2551`, `d73d634a`, `2a5e41d3`) |
| 12/11 | CTS 信念 `v2`→`v3` 昇格と真 OTS 非公開 SP 実装 | CTS `v2`（`+5.10 Elo`）→ `v3`（プレイヤー分割実 SP 215 組 H1・AIVAT **`+33.95 Elo`**、累計約 `+39 Elo`）。真 OTS 非公開 SP `evidence` 対 `neutral` 95 組 H1・AIVAT **`+68.0 Elo`** | [v2](records/2026-12-11-cts-belief-v2-sprt.md), [v3/OTS](records/2026-12-11-cts-belief-v3-and-true-ots-sp.md) (`f0c8089f`..`cae0b8fa`) |
| 12/11 | CI 復旧・HP 固定割合尤度・Git 正本一本化・CTS 控えの型実装 | CI 緑化（`1ad5d246`）、真 OTS `hp`/`basis` 尤度実装・再計測（`+hpinfer` `P(真SP) 0.7282`）、タスク管理 Git 一本化（`89ffbcc9`）、CTS 控えの型 `benchu`/`bx` 実装（`3ba58d43`、既定不変） | `1ad5d246`, `71cf64c8`..`1a2b18f4`, `89ffbcc9`, `3ba58d43` |
