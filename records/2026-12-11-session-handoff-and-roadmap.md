# 2026-12-11 セッション引き継ぎまとめと残余の伸びしろロードマップ

次セッションへ円滑に引き継ぐため、本セッション（`222eb3b1..cae0b8fa`）で完了した全成果・現行本番構成・検証済み No-Go リスト・残余の伸びしろ（優先度順）を整理する。

---

## 1. 現行の本番構成（`origin/master` = `cae0b8fa` 時点）

- **既定レギュレーション:** `gen9championsvgc2026regmd`（`configs/shipped.json`）
- **本番モデル（変更なし）:** `value-md4{,-s1}.pt` ＋ `vpq-md4{,-s1}.pt`（`q-mc6.pt` は `sm_root=q` / `d1` フォールバック専用）、`spreadPools: ["regmc-matchupweb", "pool120"]`
- **既定探索（全ツール統一）:** M-SM ＋ VPQ（`search=sm`, `sm_prior=vp`, `sm_root=vp`, `sm_pipe=2`, 実時間時は `sm_async_oracle=True`, `sm_lanes=4`、カウント時計時は決定性保護のため自動で非同期・レーン無効）
- **既定選出（`play_human.py` / `ranked_entry.py`）:** VPQ 有効時は `M-SM 512`（`stage=sm, sims=512, width=16, rects=8-11, confirm=2, shift=add, fill=off`、実測平均 **1.56 秒**）、VPQ 不在時は `d1`（最大 90 秒）へフォールバック
- **既定 CTS 信念（`cts_belief.DEFAULT_BELIEF`）:** **`v3`**（実登録 SP 事前分布 S0 ＋偽ゼロガード S1 ＋構造化場記録 S2 ＋ターン途中局面再構成 S3 ＋チーム結合事前分布 `joint=0.5` ＋有界否定証拠 5 規則 ＋もちもの重複ルール ＋`marginal_variants=8`）
- **真 OTS 非公開 SP 推定（`ots_belief.py`）:** Pokémon Champions の OTS 仕様（**性格公開・SP のみ非公開**）に合わせた `--ots-hidden sp`（`time_match.py`）・`--hidden-sp`（`play_human.py`）・`analysis.py`・`belief_replay.py --mode ots` を実装済み（`nature+sp` も切替可）
- **Rust release exe:** ワークツリー・メインリポジトリともに `f38d1c1e`（`rust/src/ctslike.rs` 候補別かるわざ）で最新ビルド済み・警告 0

---

## 2. 本セッションの主な成果一覧（`origin/master` 統合済み）

### A. モデル・ツール既定統一と 1 対戦 M-SM 大幅高速化（`222eb3b1..8b5dd3b5`）
- `222eb3b1`: Reg M-D 本番モデルを `md4 ×2` へ昇格（ユーザー承認）
- `bc7f316a`: 全ツールの既定を Reg M-D（`md4 ×2`）＋ M-SM ＋ VPQ へ統一
- `a9c0ba8e` / `3a264c64` / `f6fd2631`: `qfeatures` メモ化・直接 IPC・葉先行送信・マルチスレッドパック（CTS 10 秒 K=24 **+50.7% leaf/s**）・`replaceWait/resumeWait` パイプライン化（OTS +12%、CTS **+23.4%**、完全ビット一致）
- `124446c4`: `sm_pipe=2` を 4 秒実時間 SPRT 通過で既定昇格（ステップ **+27.7%**）
- `7fdd4728` / `06f36330` / `8b5dd3b5`: 非同期ルートオラクル・LP（`sm_async_oracle`）と共有ツリー・マルチレーン（`sm_lanes=4`）を実装し、4 秒実時間 4 スレッド SPRT（262 組 H1 採択・AIVAT `+1.48 Elo`・ステップ **+37.9%**・深さ 8 以上 +214 手）を経て実時間既定へ昇格

### B. 3 本柱の定量診断と選出高速化（`f19f2551`, `d73d634a`, `2a5e41d3`）
- `f19f2551`: 選出（柱 1）・深い教師（柱 2）・CTS 信念（柱 3）を実対局で定量分解し、CTS 対局中信念のオラクル上限 **`+72.7〜+89.5 Elo`** および `regmd-eval` 60 構築の事前分布リークを特定（[2026-12-11-gamechanger-3pillar-diagnosis.md](2026-12-11-gamechanger-3pillar-diagnosis.md)）
- `d73d634a`: **柱 1-a** — `play_human.py` / `ranked_entry.py` の選出追探索を `d1`（90 秒）→ `M-SM 512`（実測 **1.56 秒＝約 58 倍高速**・+1.5 Elo）へ更新
- `2a5e41d3`: **柱 2-a 事前検証** — 現行 768 sim 教師と 4 秒参照（`p32768`）の乖離を縮める主因が探索回数 `768 → 4,096`（中盤最善手一致率 **`41% → 74%`**、価値 RMS `0.108 → 0.059`）であることを特定し、`temp=1.0`・本番幅・`batch=16` を除外して Gen-5 推奨レシピ C を確定（[2026-12-11-pillar2a-teacher-depth-ablation.md](2026-12-11-pillar2a-teacher-depth-ablation.md)）

### C. CTS 信念 `v2 → v3`（累計約 +39 Elo）と真 OTS 非公開 SP（+68.0 Elo）（`f0c8089f..cae0b8fa`）
- `f0c8089f` / `a0a41d08`: **CTS 信念 `v2`**（`--cts-exclude-pool`、`tools/belief_replay.py`、チーム結合事前分布、有界否定証拠 5 規則・偽陽性 0 件、もちもの重複）を実装。リーク除外 600 組で **`+5.10 Elo`**（非劣性 `SPRT(-5, +5)` 466 組 H1 採択）・本番 100 組 `+0.59 Elo` を確認（[2026-12-11-cts-belief-v2-sprt.md](2026-12-11-cts-belief-v2-sprt.md)）
- `f38d1c1e` / `59b7795b` / `b4a2747a`: **共通尤度強化（S0〜S3）＋ CTS 信念 `v3`**。Reg M-D の空 SP 事前分布欠陥（S0）と偽ゼロ 95 件（S1）を解消し、ターン途中局面再構成（S2/S3）で有効観測を +44〜61% 回収。プレイヤー完全分割の実 SP プール（リークなし）での 4 秒 AIVAT SPRT で **`v3` vs `v2_old` = `+33.95 Elo [+12.90, +55.26]`（215 組 H1 採択、較正 α=5.0%/β=4.9%）** を達成し `DEFAULT_BELIEF = "v3"` へ昇格
- `4afbc009` / `cae0b8fa`: **真 OTS 非公開 SP 推定（`ots_belief.py`）**。プレイヤー完全分割実 SP プールでの 4 秒 AIVAT SPRT（`--ots-hidden sp`）で **`evidence` vs `neutral` = `+68.00 Elo [+39.74, +97.19]`（95 組 H1 採択、較正 α=4.1%/β=4.9%）** を達成（[2026-12-11-cts-belief-v3-and-true-ots-sp.md](2026-12-11-cts-belief-v3-and-true-ots-sp.md)）

---

## 3. 検証済みの No-Go（次セッションで繰り返さないこと）

| 項目 | 棄却根拠 |
|---|---|
| NN 幅拡大・スリム化・rev-5 安価特徴量 60 種 | 幅 1.5 倍は実戦 −10.5 Elo、スリム化は 1 ワーカーで速度差なし、安価特徴量 60 種は Δlogloss ~0（`C:/tmp/ika_feat5`） |
| `sm_skip_done` ＋ `sm_oracle_ms=250` 既定化 | 400 組 4 秒 SPRT で AIVAT −4.22 Elo（`sims` −31.2%、既定 OFF 維持） |
| `sm_trees > 1` 既定化 | 独立木分割により最大深さ低下・浅木バイアス（既定 `1` 維持） |
| `sm_is=on`（OTS / CTS） | OTS −6.5 Elo、CTS `leafEvals/s` −60%（既定 OFF 維持） |
| 選出専用 NN | 教師（M-SM 512）自体が参照ノイズ下限の 0.01 以内で上振れ ~0 Elo |
| 教師の `temp=1.0` / 本番幅 / `batch=16` | `temp`・本番幅は改善なし、`batch=16` は 5.5 倍遅延（`t8192 b64` の方が高効率） |
| こだわり正証拠・ゴツメ・2 個目メガ石・未存在持ち物 | オフライン検証で悪化または頻度極小（`C:/tmp/ika_ots_cts3/REPORT.md` §3.3） |

---

## 4. 残余の伸びしろ（優先度・期待 Elo 順）

### 優先度 1: Gen-5（`md5`）深い教師での自己対戦データ生成・学習・SPRT（OTS・CTS 両対応）
- **期待値:** **`+5〜+15 Elo`**（OTS・CTS 共通。葉価値と Policy 先行分布が両方向上）
- **根拠:** 柱 2-a 切り分け検証（`2a5e41d3`）で、レシピ C（`4,096/512 sims`, `batch 64`, `temp 0.5`, `width 16`）が中盤最善手一致率を **`41% → 74%`**、価値 RMS を `0.108 → 0.059` へ改善し、コード変更なしで **521 局/分（20 万局 約 6.4〜7.1 時間）** と確定済み。
- **進め方:**
  1. 20 万局生成（レシピ C。余裕があれば価値重視のレシピ E `8,192/512` 約 10.6 時間も選択肢）
  2. `md5 ×2` 学習（ハッシュ検証分割＋終盤蒸留）→ オフライン評価
  3. 4 秒実時間またはカウント時計 AIVAT SPRT（`md5 ×2` vs `md4 ×2`）→ ユーザー承認後に `tools/promote.py` で昇格
- **補足改善余地:** 自己対戦ワーカー（1 スレッド × 16 並列）は CPU 律速で GPU 使用率 54〜66% に留まっているため、生成スループット自体をさらに詰めるなら単一スレッド経路のホットスポット最適化（GPU バッチ拡充・エンコード削減）も有効。

### 優先度 2: 真 OTS 非公開 SP の残余ギャップ計測とオンライン更新強化（#2 の仕上げ）
- **現状:** `evidence` vs `neutral` は **`+68.0 Elo`** で圧勝したが、真 SP までの残り差（`evidence` vs `oracle`）と、事前分布単体に対するオンライン尤度の上乗せ（`evidence` vs `prior`）は未計測。
- **期待値・意義:**
  - `evidence` vs `oracle` の 4 秒 SPRT で真 OTS の残余上限を確定できる。
  - オフラインでは `prior → evidence` で `P(真SP) 0.656 → 0.696`、`SP LL 1.422 → 1.344` に留まっており、**残り 30% の未観測 SP 差**を詰める余地がある。
- **主な改善レバー:**
  - **HP 実数値・回復量からの直接逆算（未実装）:** 1/16（たべのこし・グラスフィールド・砂嵐・どく・やけど）や 1/4（オボン）・実ダメージ後の表示 % 変化から、相手の HP SP（16n±1 等の境界）を直接絞り込む尤度。Champions は `HP = 種族値 + SP + 75`（SP 1 = 実数値 1）なので判別力が非常に高い。
  - **候補 SP 粒度の拡張:** 現在 4 クラス固定。事前分布に含まれない SP が 18.1% あるため、素早さ帯・耐久帯の補間候補（例：最速・準速・無振り・H252 相当の標準基底）を少数混ぜると下限落ちを防げる。
  - **`play_human --hidden-sp` の Web ボード表示確認:** 端末表示と `sheets` イベントは秘匿済みだが、ブラウザ UI 側の表示確認が未実施。

### 優先度 3: CTS 信念のさらなる強化（残余約 +50 Elo オラクル上限への挑戦）
- **現状:** `v1 → v2 (+5.1)` ＋ `v2_old → v3 (+34.0)` で約 `+39 Elo` を回収済み。オラクル上限（`+89.5 Elo`）の約半分がまだ残っている。
- **残余誤差の主因と打ち手（`C:/tmp/ika_ots_cts3/REPORT.md` §3 ベース）:**
  1. **探索世界数 `max_worlds` 4 → 6〜8・粒子数 `particles` 4 → 8（同一時間 SPRT で検証）:** 正解フルセット網羅率が `68.8% → 73.9%`（IA `87.4% → 90.5%`）に上昇。計算量増との引き換えを 4 秒実時間／カウント時計 SPRT で判定。
  2. **控えポケモンの型不確実性:** 現在、控えは最尤 1 型固定だが、控えの top-1 IA が外れている局面が **27.8%**（ターン 1 では **53.1%**）ある。控えの重要種族（タスキ・スカーフ・トリル要員など）を世界展開に含めるか、交代先期待値に反映する設計。
  3. **S2 新形式ログ（`C:/tmp/ika_cts_v3_split_sprt2/match`）の 11/5,566 偽ゼロ潰し＋`live_capture` / `kifu` の S2 対応:** 実戦取り込み経路（動画・ライブ配信）でもターン途中局面再構成の恩恵をフルに受けられるようにする。
  4. **実 SP データの拡充:** 現在 Reg M-D の SP 事前分布は Match Up Web の 40 名・120 構築（720 体）に依存しており、Reg M-D 新規参入種族（6 種など）が `neutral` 落ちしている。新しい大会・レンタル構築の実 SP データを `spreadPools` に追加するだけで CTS・真 OTS の両方が直接強くなる。
  5. **ターン 1 の技・持ち物カバー率改善:** 珍しい持ち物（下限 `1e-6` 落ちが full で 14.3%）への平滑化強化や、チーム構造（追い風・トリル・天候・寿司などの軸）に応じた事前分布の精緻化。

### 優先度 4: 小〜中規模の品質・整備項目
- **既存テスト 1 件の調査:** `tests/test_selection_sm.py::test_the_tiers_run_on_the_vpq_stand_in`（`sims=8` と `16` が同値になり `a0a41d08` 以前から失敗している既知事象）の原因確認と修正。
- **`time_match.py` OTS の選出改善（任意）:** 現在 OTS 対戦評価は静的葉行列で選出している（A/B 比較は不偏だが絶対強度は対人戦より約 14 Elo 低い）。必要なら `M-SM 512` 選出（1 組 0.8〜1.5 秒）をオプション／既定化。
- **実 SP 評価プールの恒久化:** 今回使ったプレイヤー分割プール（`C:/tmp/ika_ots_cts3/player_split/{eval_pool,prior_pool}.json`、生成スクリプト `make_player_split.py`）は `C:/tmp/` にあるため、今後も継続評価するなら `data/pool/` 配下へ正式配置すると扱いやすい。

---

## 5. 主要スクラッチ・ログ資産の所在（`C:/tmp/`）

| パス | 内容 |
|---|---|
| `C:/tmp/ika_gamechanger/REPORT.md` | 3 本柱定量診断レポート全文 |
| `C:/tmp/ika_gamechanger/p2/gap2/RESULTS.md` | 柱 2-a 教師探索回数・設定切り分け結果（レシピ A/C/E/F/G） |
| `C:/tmp/ika_ots_cts3/REPORT.md` | 真 OTS 非公開 SP ＆ CTS v3 調査レポート全文 |
| `C:/tmp/ika_ots_cts3/player_split/` | プレイヤー完全分割実 SP プール（`eval_pool.json` 19 名 60 構築 / `prior_pool.json` 21 名 60 構築） |
| `C:/tmp/ika_cts_v2_sprt/match/` | CTS `v2` vs `v1` 600 組リーク除外 SPRT ログ |
| `C:/tmp/ika_cts_v3_split_sprt2/match/` | CTS `v3` vs `v2_old` 218 組 H1 採択 SPRT ログ（S2 新形式 `ctslog` 付き） |
| `C:/tmp/ika_ots_sp_ev_vs_neutral/match/` | 真 OTS 非公開 SP `evidence` vs `neutral` 97 組 H1 採択 SPRT ログ（`ctslog` 付き） |
