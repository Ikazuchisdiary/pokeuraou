# 2026-12-07 Phase A〜D 統合記録（推論基盤・CTS 推論・M-SM 最適化・1 パス学習基盤）

Reg M-D 第 2 世代（`md2`）の本番採用と並行して実施した、Phase A〜D の設計・実装・独立レビュー・実測結果を一括記録する。全フェーズは独立プレマージレビューと検証（`cargo test --release`・`tools/check.py` 7/7・対象 pytest）を経て `master` へ統合した。

---

## 1. 統合コミット一覧

| フェーズ | 主題 | 実装コミット | レビュー修正コミット |
|---|---|---|---|
| **md2 本番採用** | Reg M-D Gen-2 学習・400 ペア対戦評価・本番登録 | `5747a64f` | `1e72744f` |
| **Phase A-1/A-3** | 2 サーバ統合・Fork-Join 2 ネット CUDA Graph・グラフ共有 | `739ae61b` | `bd9e8c56` |
| **Phase A-2/A-4** | M-SM VP 要求オーバーラップ・`sm_root=vp`・カウント時計修正 | `9632f19b` | `9bbb0211` |
| **Phase B-2A** | Rust 単一基準 CTS 素早さ・ダメージ尤度（`ctslike.rs`） | `13ab3dc6` | `b9dc4a55` |
| **Phase B-2B** | 統一棋譜 `pokeuraou-match-v2`・`/matches` ビューア | `5177fe57` | `78443b54` |
| **Phase C-1** | 単一 Bayesian M-SM ルート（`theirsByWorld`）・K-シート 2 段階選出 | `35752766` | `f5fd5257` |
| **Phase C-2** | 中間交代バッチ化・ノード `Rc` 共有・適応 Stage-2・検討 CTS 統合 | `35f17f38` | `6b0ff061` |
| **Phase D-2** | 過学習対策ワイドプール＋構造摂動・`promote.py` の `vpq`/レギュ別対応 | `e26835ca` | `ec1166e5` |
| **Phase D-1** | 1 パス Rust VPQ 符号化（`.vpqp` mmap）・高速ローダ・`grow_mon_inputs` | `f5d24088` | `e708ccb0` |

---

## 2. フェーズ別の実測結果と要点

### Phase A: 推論サーバ・M-SM 基盤
- **Windows WDDM のサーバ構成:** 2 サーバ構成が 1 サーバを **+13%** 上回った（2,725 vs 2,374 req/s）。`time_match.py` を 3 サーバから 2 サーバへ統合し、同一バックボーンの Value＋VPQ は CUDA Graph を自動共有する。
- **Fork-Join 2 ネット並列:** 128〜1,024 Value 行・4,096 VP 行動以下で自動有効化し、**+10% スループット向上（0-bit 一致）**。
- **M-SM VP オーバーラップ（`smmcts.rs`）:** 1・4 スレッドとも探索木が完全一致したまま、VP 待ち時間を **95 ms → 0.4 ms**、全体実時間を **−4.7%** 短縮。
- **`sm_root=vp`（オプトイン）:** Q モデル読み込みを省略でき、VRAM **−144 MB**・ルート候補手構築 **6.5 ms → 2.0〜2.4 ms**。既定は `sm_root=q` を維持。

### Phase B: ランクマ CTS 推論・統一棋譜 v2
- **Rust 単一基準 CTS 尤度（`rust/src/ctslike.rs`, `ctsLikelihood` RPC）:** 素早さ順・ダメージ幅の尤度を Rust エンジンで直接計算し、Python 側の重複計算を排除。`engine_client.py` の全パイプ境界を `threading.RLock` で保護。
- **統一棋譜 `pokeuraou-match-v2`:** 対人戦・ランクマ入力・対戦評価・ライブ取り込み・過去棋譜エクスポートを単一形式へ統一。`/matches` Web UI で勝率推移グラフ・`ctsBeliefSummary` カード・手動上書きを提供（XSS 対策・POST の `Content-Type` とサイズ上限検査を実施）。

### Phase C: CTS Bayesian M-SM コアと性能最適化
- **単一 Bayesian M-SM ルート（Phase C-1）:** 相手の世界別候補手を `world_key`（技 ID 基準）でユニオン化し、`Root::pair_for(k, i, j)` で各世界固有の `move_index`・交代 `party` を解決。未公開持ち物と内部 `choicelock` を `public_view(HIDE_ITEM)` で秘匿。
- **中間交代バッチ化（Phase C-2, `POKEURAOU_REPLACEMENT_PACK`）:** バッチ内全中間交代を GPU バケット別にパックし、全 8 局面（1・4 スレッド）で **0-bit 一致** を確認。自己交代あり局面（Position 7）で 4 秒読み sims/s **+66%**、30 秒読み **4,133 → 5,870 sims/s（+42%）**、中間交代待ち時間 **10.95 s → 4.14 s（−62%）**。
- **メモリ削減とノード上限:** `Position::share_from` で未変更ポケモンを親と `Rc` 共有し **12.4 → 10.7 KB/node（−14%）**。カウント時計の既定上限は安全域として 400k（約 4.3 GB）を維持し、実時間読みのみ `clamp(seconds × 30k, 400k, 2M)` を送信。
- **K-シート 2 段階 M-SM 選出（`rust/src/selsm.rs`）:** 40 秒予算時の消費時間が **~11.0 s → 39.94〜39.99 s**、評価セル **256 → 652（2.5×）**、2× 深掘りセル **0 → 172〜193**、総シミュレーション **72,605 → 281k〜293k（約 4.0×）**。`tools/ranked_entry.py` では既定 `--cts-sheets 0`（オプトイン）を維持。
- **検討モード統合:** `tools/analyze.py --search sm --sm-prior vp` で CTS 局面を単一 `solve_cts_move` ルートで解析。
- **GPU spin-wait（`POKEURAOU_INFER_SPIN_US`、既定 OFF・上限 10 ms）:** カード側レイテンシ **310 → 238 µs（−23%）**、全体 **−3.7%**（結果一致）。

### Phase D: 1 パス学習基盤・過学習対策プール・昇格統一
- **1 パス Rust VPQ 符号化（`rust/src/encode_policy.rs`, `tools/encode_vpq.py`, `src/pokeuraou/policy_file.py`）:**
  - Reg M-D 実データ 50,000 局（112,298 Policy ビュー・616,356 Value 行）で、旧 2 パス（207.2 s + 66.2 s = **273.4 s**）→ 新 1 パス（`--jobs 16`）**35.0〜36.9 s（7.4〜7.8× 高速化）**。全 27 配列が旧 Python エンコーダと **完全ビット一致**。
  - `.vpqp` mmap ローダ（`tools/train_vpq.py`）により読み込み **1.01 s → 0.00 s**・追加メモリ **+2,512 MB → +4 MB**、同一バッチの損失（`3.6026926041`）と全 574,185 勾配値が一致。
- **`grow_mon_inputs` ゼロ初期化拡張:** `--grow-mon-inputs AT`（位置明示必須のオプトイン）で `mon_mlp.0` をゼロ列拡張し、`mon_at <= _active_feature` 時の `_active_feature` インデックス補正も実装。Value・Policy ロジットとも `<1e-6` 一致。
- **ワイドプール構築＋構造摂動（`tools/wide_pool.py`, `src/pokeuraou/widepool.py`）:**
  - Limitless Reg M-D 31 大会（1,596 エントリ → 1,561 有効シート）から `regmd-eval.json` を完全除外し、**1,072 学習 / 119 検証**（シート単位）または **913 学習 / 103 検証**（6 種族コア単位＋Showdown 検証）を生成、リーク 0 件。
  - 構造摂動（`--perturb`、既定 OFF）は学習側 `FieldPrior` のみを使用し 274/274（Showdown 検証 229/229）すべて合法。
- **統一昇格ツール（`tools/promote.py`, `src/pokeuraou/ckptinfo.py`）:** `--kind vpq`・`--regulation`・`--dry-run` に対応し、torch 不要かつ任意コード非実行の安全なチェックポイント検査器（64 MB 展開上限・循環参照ガード・種別/語彙/レギュ一致検証）を導入。

---

## 3. 未決定事項（ユーザー判断待ち）

以下は本番既定の変更や既存コード削除を伴うため、明示的な承認または SPRT 評価を経てから進める。

1. **`sm_root=vp` と `--cts-sheets 4` の本番既定化:** 対戦評価（4 秒実時間またはカウント時計 SPRT）で強さを確認したうえで切り替えるか判断する。
2. **Reg M-D Gen-3（`md3`）の学習開始:** Phase D の 1 パス符号化＋ワイドプール（1,072 構築＋構造摂動）を用いて Gen-3 自己対戦・学習を開始するか判断する。
3. **旧経路の段階的廃止（Legacy Retirement）:** 現行コードに残る旧経路（`tools/encode_sm_policy.py`・`tools/policy_dataset.py`・`tools/policy_train.py`・旧 `deepen` / `QNet` 系）の削除タイミングを判断する。
