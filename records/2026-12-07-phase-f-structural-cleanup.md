# 2026-12-07 Phase F: エラー規約完全移行・探索コア分割・選択キャッシュ配線

## 概要

Phase E（`f7f93ed8`）で残していた設計課題を 3 つの Wave で完遂した。全 8 コミット（`42cbbf2a..d3bb98e4`）を独立した pre-merge レビューと検証に通し、`master` へ統合した。これをもって大規模リファクタリング専念フェーズを一区切りとし、次期モデル学習・評価へ移行する。

- **変更規模（`f7f93ed8..d3bb98e4`）:** 105 ファイル、+11,380 / −10,539 行（大半は探索 3 巨頭の純粋モジュール移動）
- **探索コアの分割:** `rust/src/deepen.rs`（4,134 行）・`rust/src/smmcts.rs`（2,300 行）・`rust/src/smnode.rs`（3,404 行）の計 9,838 行を責務別サブモジュール 21 ファイルへ分割（ロジック・演算・乱数・テストの行変化ゼロ）
- **Rust 警告数:** 全ターゲット・全 feature・リリースビルドで **0 件** を維持
- **実バグ修正:** `selection_deep.py` の CUDA OOM 握りつぶし（`ServerOutOfMemory` が `EngineFault` に変換されていた問題）、`rust/src/ctslike.rs` の入力不正エラー分類誤り（`protocol` → `invalid`）、`rust/src/` サブディレクトリ化に伴う鮮度検査・来歴ハッシュ・監査スクリプトの走査漏れを解消

---

## Wave 別の実施内容とコミット

### Wave F-1: 統一エラー規約の完全移行・実バグ修正・死蔵整理

| 区分 | コミット | 主な内容 | 検証結果 |
|---|---|---|---|
| **F-1a** | `b38a8876` | プロトコルを `PROTOCOL_VERSION = 3` へ更新し、`rust/src/protocol.rs` の `envelope()` から旧トップレベルエラーキーの重複送信を撤去（`{"err": {"class", "msg", ...}}` のみ送信）。Rust 内部読取 8 箇所を `protocol::error_of` / `refused_cells_of` に統一し、`candidate_exe.rs` 経由の旧バイナリ比較互換のみ維持。`ctslike.rs` の入力不正を `invalid` へ修正。Python 側 9 モジュール（`beliefnode`・`replacenode`・`rootmenus`・`selection`・`selection_deep`・`qhead`・`cts_likelihood` 等）と 3 補助ツール（`diff_turn`・`diverge_report`・`_port_showdown`）を `raise_for_reply` / `refusal_of` へ完全移行し、`selection_deep.py` の `ServerOutOfMemory` 保持バグを修正 | `cargo check` / `build` 0 警告、`cargo test --release` 135/135 PASS、`check.py` 7/7、関連 pytest 276＋75 PASS |
| **F-1b** | `42cbbf2a`, `d6471442` | Phase E-4 以降テスト専用になっていた `priors.Cooccurrence` 系 197 行を撤去し、残るテストを `tests/test_priors_sampling.py` へ整理（攻撃技欠落の例外種族を `skipped <= {"ditto"}` で厳格化）。Oracle テスト群 44 ファイルから死蔵 `assert ... is not None` 80 箇所と壊れた `getattr(node, 'refusal', None)` を整理。`actions.py` の 4 つの 1 要素リスト可変グローバルを `ActionOptions`＋読み取り専用 `ALLY_TARGETS` ビューへ集約 | `check.py` 7/7、編集 44 テストファイル 710/710 ＋追補 65/65 PASS |

### Wave F-2: Rust 探索コア 3 巨頭の構造分割

| 区分 | コミット | 主な内容 | 検証結果 |
|---|---|---|---|
| **F-2b** | `3f58b02c` | `rust/src/smnode.rs`（3,404 行）を `rust/src/smnode/{mod,exp,infoset,tree,util,tests}.rs` の 6 ファイルへ純粋分割。公開 API・`pub(crate)` 境界は完全不変、内部共有は最小限の `pub(super)` のみ | 行マルチセット一致、`cargo check` / `build` 0 警告、`smnode::tests` 22/22 PASS、`check.py` 7/7 |
| **F-2a** | `1b192c10`, `d3bb98e4` | `rust/src/deepen.rs`（4,134 行）＋ `rust/src/smmcts.rs`（2,300 行）を `rust/src/deepen/{mod,solve,tree,resume,childfill,step,oracle,snapshot,tests}.rs` および `rust/src/deepen/sm/{mod,hidden,vp,env,decide,tests}.rs` の 15 ファイル（すべて 860 行以下）へ純粋分割。独立レビューで見つかった `rust/src/` サブディレクトリ走査漏れ 4 箇所（`engine_client.sources_newer_than_binary`・`provenance.py`・`tools/engine_gate_audit.py`・`tests/test_notes_ja.py`）を再帰走査＋相対パスキーへ修正し、`tests/test_devops_tools.py` にサブディレクトリ回帰テストを追加 | 行マルチセット一致、`cargo check` / `build`（worktree＋本体）0 警告、`cargo test --release` 135/135、`check.py` 7/7、関連 pytest 95/95 PASS |

### Wave F-3: 内容ハッシュ選択キャッシュの本番ドライバ配線

| 区分 | コミット | 主な内容 | 検証結果 |
|---|---|---|---|
| **F-3a** | `b3395119`, `c9bf2594` | `selfplay.py`・`generate_queue.py`・`pool_match.py`・`match_queue.py` に共通のオプトインフラグ `--selection-content-store <dir>` を追加。`poolplay.content_store_for_leaf` でモデル別サブディレクトリ（英数字・`-`・`_`＋SHA-256 8 桁）へ自動分離し、2 モデル比較でも衝突しない構成とした。ワーカー起動前に `seed_index_from_content`、完了後に `backfill_content_from_index` を実行する。レビュー指摘を受け、`--resume` 拒否時の種付け抑止・ベストエフォート書き戻しの `Exception` 保護・相対パスの `.resolve()` 統一・slug からのドット除去を適用 | 新規 `tests/test_selection_content_wiring.py`（16 件）含む 94＋223＋46 PASS、`check.py` 7/7 |

---

## Phase E〜F 完了時点の評価と今後の優先事項

Phase E＋F により、データ整合（`shipped.json` v2・`manifest` v1・AIVAT 安全ガード）、IPC・HTTP・CLI 境界（プロトコル v3・`http_server.py`・`agent_config.py`）、探索コアの保守性（`deepen/`・`deepen/sm/`・`smnode/` 分割・Rust 警告 0 件）は継続開発に十分な品質に到達した。

以下は費用対効果の観点から今すぐのリファクタリング対象とせず、次期開発の節目に合わせて対応する。

1. **Reg M-D 第 3 世代（`md3`）の生成・学習・SPRT 昇格**（`--selection-content-store`・1 パス VPQ 符号化・`manifest` v1 を活用）
2. **`sm_root=vp` の 4 秒カウント時計 SPRT 検証**（通過後に `QNet` 既定依存の縮小・退役を判断）
3. **将来マイルストーン向け項目:** `mon` 末尾 move ID の分離（`ENCODING_REVISION 5` / Gen-3 刷新時）、`moves.rs`・`resolve.rs` の必要時分割、`engine_client.py` 等のプロセスグローバル整理
