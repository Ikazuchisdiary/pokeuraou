# 2026-12-12 OTS 既定昇格・SP 最適化実機検証・NN 構造監査と Gen-6 広域自己対戦起動

## 概要

2026-12-12 午後に以下を実施した（本番推論は Rust CUDA サーバーのみを維持）。

1. **OTS 信念 `evidence+hp+item` の実時間 2 秒検証と本番既定昇格**（`5901355c`）
2. **現行 VPQ/Value ネットワーク構造と Rust/CUDA 推論互換の監査、および Python 側オフライン A/B 候補 A/B の実装**（`28ed2ebc`）
3. **技分類（物理・特殊・連続技）による SP フィルタリング強化と `+moves` 500 局検証**（`044413dd`）
4. **`tools/optimize_sp.py --scorer selection` の実推論サーバー検証**
5. **Limitless 82 大会ベースの Gen-6 広域 SP 拡張プール生成（4,534 構築・8,000 ペア）・事前選出解決（65 分完了）・96 局スモーク通過・20 万局自己対戦の起動**（取り込みバグ 2 件の修正 `63eba014` 込み）

---

## 1. OTS 信念 `evidence+hp+item` 実時間 2 秒検証と既定昇格

- **条件:** `regmd-sp-eval`（60 構築・19 名）、`--ots-hidden sp --cts-exclude-pool --spread-pools regmd-sp-prior regmd-vgcpastes`（`regmd-sp-eval` とペースト重複 0）、実時間 2 秒・7 並列（1 スレッド固定）・150 ペア・AIVAT 付き（`seed=97801`、所要 38.0 分、ワーカー失敗 0・フォールバック 0）。
- **結果:**
  - **AIVAT:** **`+1.39 Elo [-14.96, +17.74]`**（分散比 `0.214`、z: `C -1.79 / A0 +1.87 / A1 +0.10`）
  - **生勝敗:** **`+25.52 Elo [-9.86, +61.45]`**（`[25, 89, 36]`）
  - **探索効率（`ev` → `hpitem`）:** 平均世界数 `3.428 → 3.139`（**`-8.4%`**）、平均型数 `9.749 → 9.243`（`-5.2%`）、ノードセル p50 `12,288 → 11,656`（**`-5.1%`**）、同時間シミュレーション数 p50 `9,716 → 10,015`（`+3.1%`）、幅 48+64 手数 `1,130 → 1,203`
- **本番反映（`5901355c`）:**
  - `configs/shipped.json` の Reg M-D `spreadPools` を `["regmd-vgcpastes", "regmc-vgcpastes", "regmc-matchupweb", "pool120"]` へ拡張。
  - `src/pokeuraou/ots_belief.py` の `DEFAULT_SP_BELIEF` を `"evidence+hp+item"` へ昇格（明示指定 `"evidence"` の挙動は維持）。

---

## 2. 現行 VPQ 構造・Rust/CUDA 推論監査とオフライン候補 A/B 実装

- **監査結果:**
  - 現行モデル（`vpq-md4.pt`、746,218 パラメータ）は単純な MLP ではなく、選出 8 トークンを共有 `mon_mlp` で個別エンコードし場・控えを別々に mean+max プーリング、Policy 枝に 4-head Attention を持つ構造。構造上の未接続は「Value ヘッドが Attention 後のトークンを見ていない点」。
  - 過去記録（`IKA-433`）ではトランク Attention 単独より**現行構造のスクラッチ長期学習**（`-0.00509`）が大きく効いており、毎世代 M-C 初期値から 8 epoch 学習する旧慣行自体を見直す余地が大きい。
  - 本番推論は Rust CUDA サーバーのみ（Python Torch サーバーは `IKA-460` で廃止済み）。実バッチは平均 6 局面・10.2 葉と小さくレイテンシ律速のため、トランク増による遅延コストは `2s→4s` 勾配（+2.3 Elo/倍）上で −0.1〜−2 Elo 程度と安いが、Rust CUDA 移植（`infer.cu` / `infer_gpu.rs` / `rnet.rs`）には 2〜4 日を要する。
- **方針と実装（`28ed2ebc`）:**
  - Python 側オプトインフラグで再エンコード不要の 2 候補を実装し、既定フラグ無しの学習が変更前と全 57 テンソル完全一致すること、`rustnet.py` が未移植構造の `.rnet` 出力を拒否することを確認した（37 新規テスト＋関連 203 テスト＋`test_train_vpq_as_a_graph_trains_as_its_eager_loop` PASS）。
  - **現行:** 744,370 パラメータ（Trunk 423,081 / Policy 321,289）
  - **候補 A（`--trunk-blocks 2`、共有 8 トークン pre-LN Transformer）:** 1,054,770 パラメータ（Trunk 836,841 / Policy 217,929）
  - **候補 B（`--pairwise-relation`、敵味方 4×4 ペア相互作用＋場 FiLM）:** 808,594 パラメータ（Trunk 487,305 / Policy 321,289）
  - まず Gen-6 データ（および既存データ）上で「スクラッチ現行構造」対「候補 A」「候補 B」を team-disjoint ホールドアウトで比較し、明確な勝ち基準（Value Δ ≤ `-0.003` または Policy CE Δ ≤ `-0.03`）を満たした 1 案だけを Rust CUDA へ移植する。

---

## 3. 技分類（物理・特殊・連続技）SP フィルタと `+moves` 検証

- **発見と修正（`044413dd`）:**
  - `sp_augment.py` の `offense_profile` が連続技（ダブルウイング 40×2 等）を小技除外していた点を `effective_power` で修正（`sp_optimize.py` にも共有）。
  - `sp_augment.py` Tier 1（実配分ライブラリ）にも不要な攻撃側 SP を除外するフィルタを追加（修正前は Gen-6 プール 27,204 個体中 44 個体＝0.16% で発生）。
  - `ots_belief.py` に公開 4 技から不要な攻撃側 SP 仮説を除外するオプトイン `+moves` を追加。
- **500 局 True-OTS リプレイ（`regmd-sp-eval` 対 `regmd-sp-prior`、10,894 読み）:**

| 信念設定 | `pSP` | `spLogLoss` | `inSupport` | 探索世界数 | 遅延 |
|---|---:|---:|---:|---:|---:|
| `evidence+hp+item`（現行既定） | 0.7302 | 1.2046 | 0.8566 | 1.9055 | 2.98 ms |
| `evidence+hp+item+moves` | **0.7308** (+0.0006) | **1.2041** (-0.0005) | 0.8566 | **1.9012** | 2.99 ms |
| `prior+item` | 0.6952 | 1.2635 | 0.8566 | 2.2445 | 0.21 ms |
| `prior+item+moves` | **0.6960** (+0.0008) | **1.2627** (-0.0008) | 0.8566 | **2.2385** | 0.22 ms |

全ターン帯（t1 / t2-3 / t4+）で単調改善・サポート損失ゼロを確認。

---

## 4. `tools/optimize_sp.py --scorer selection` 実機検証

- **条件:** `regmd-eval-unseen103` の 1 構築（レジエレキ・レジドラゴ・プテラ・リザードン・オオニューラ・リキキリン）を `regmd-limitless` 20 構築サンプルに対して最適化（Rust CUDA サーバー自動起動、`--prefilter-top 4 --rounds 2 --spread-pools regmd-vgcpastes regmc-vgcpastes`）。
- **結果:** 所要 **3 分 12 秒**、2 周収束（49 評価）、選出均衡勝率 **`0.4260 → 0.4490`（`+2.29 pt`）**。特攻型の不要な A 振り（レジエレキ・レジドラゴ）を C/D・C/S 振りへ自動矯正し、リザードンの最速化とオオニューラの S178＋耐久調整を提案。

---

## 5. Gen-6 広域プール構築・事前選出解決・20 万局自己対戦起動

- **取り込みバグ修正（`63eba014`）:** 初回事前選出解決で `sleeptalk`（6 構築）と小文字性格 `"modest"`（1 構築）を検知。`standings.py` の性格名正規化（`reg.natures[nature].name`）と `refresh_pools.py` のオフライン時 `--exclude-moves` 連携を修正し、Reg M-D 全拒否技（`sleeptalk`, `snore`）を除外して再構築した。
- **Gen-6 プール（`regmd-wide-g6-82ev`）:**
  - Limitless 82 大会（3,774 有効シート）から評価 3 プール（`regmd-eval` / `regmd-eval-unseen103` / `regmd-sp-eval`）を完全除外（リーク 0）
  - 学習用実構築 **2,267** / 未見ホールドアウト **252** / SP 拡張 **4,534 構築**（中立 SP 0）/ 均等サンプリング **8,000 ペア**（各構築 3〜4 試合、未カバー 0）
- **8,000 ペア事前選出解決（`tools/presolve_selection.py`）:**
  - `vpq-md4x2` で解決し `value:vpq-md4` タグ＋`data/selection-content` へ保存。所要 **65.0 分**（約 125 ペア/分）、失敗 0、`mirror = 0.50008 ± 0.00029`、`max_gap = 4.61e-14`。
- **96 局スモーク＆20 万局本番起動:**
  - スモーク（96 局）：18 秒、`failed = 0`、`selectionSolves = 0`、`handoffs = 0`、`345.1 局/分`。
  - 本番 `selfplay_md6.py`（`4 × 50,000 = 200,000` 局、4,096/512 sims、`--pair-list`＋`--selection-store`）を起動済み。
