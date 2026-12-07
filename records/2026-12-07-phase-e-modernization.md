# 2026-12-07 Phase E: コードベース刷新・レガシー資産整理・設計負債解消

## 概要

Phase A〜D と Reg M-D 本番昇格（`md2`、`32d6b029`）の完了を受け、歴史的経緯で蓄積した設計負債・死蔵コード・暗黙フォールバックを 4 つの Wave に分けて一括整理した。すべての Wave で事前設計・実装・独立した pre-merge レビュー・実測検証を通し、全 20 コミット（`142789ab..31a06112`）を `master` へ統合した。

- **変更規模（`32d6b029..31a06112`）:** 156 ファイル、+6,029 / −8,358 行（純減 **−2,329 行**、新規テスト拡充を含めても大幅削減）
- **死蔵コード削減:** Wave 1c（−1,542 行）＋ Wave 4（−5,213 行）で計 **−6,755 行** の未参照コード・実験スクリプトを削除
- **Rust 警告数:** 37 件 → **0 件**（`--all-targets` / `--features encode-dump` / `--features profile,sampler` / `cargo build --release` / `cargo test --release` すべて 0 件）
- **実バグ修正:** M-D 対戦評価時の M-C モデル誤読込、ほぼ同一条件での AIVAT 分散崩壊による誤判定、M-SM＋`vp` カウント時計でのメモリブレーキ漏れ、`node.refusal` のスレッド間競合を解消

---

## Wave 別の実施内容とコミット

### Wave 1: 運用安全・警告ゼロ・死蔵コード削除

| 区分 | コミット | 主な内容 | 検証結果 |
|---|---|---|---|
| **E-1a** | `142789ab`, `95ab8e2a` | `configs/shipped.json` を schema v2（`defaultRegulation`・`gates.{value,q,vpq}`・対称な `regulations[fmt]`・明示的 `inherits.q`）へ移行。未知レギュレーションは `UnknownRegulation` で即拒否し、`DEFAULT_*` 互換定数を廃止。`time_match.py` が M-D で M-C の `value-mc7` を黙って読んでいた不具合を修正し、`promote.py` の書込先を `regulations[fmt]` に一本化 | `check.py` 7/7、関連 pytest 全通過 |
| **E-1b** | `943ff503`, `95ab8e2a` | AIVAT の相対分散フロア（`AIVAT_REL_VAR_FLOOR = 0.05`・`effective_aivat_variance`）とコード強制ガード（`AIVAT_DRIVE_ALLOWED = frozenset({"time_match"})`）を導入。`time_match.py` の `raw` 接続と `match_queue.py` の `default_q(pool_regulation)` を接続 | 異常ログの LLR が −4,328.7 → −2.95 に改善、実戦 4 件はビット一致・較正 5.1% / 5.1%。pytest 245/245 PASS |
| **E-1c** | `5a046879`, `bb4ca8d8` | Rust コンパイラ警告を 37 → 0 件へ解消（`encode-dump` / `profile,sampler` 含む）。死蔵していた学習済み順序付けスタック（`policy.py`・`policy_dataset.py`・`policy_train.py`・`test_policy.py`）、`tools/run_and_report.sh`、未参照 Python シンボル 27 件を削除（−1,542 行）。`parse_mon_at` を `value.py` へ集約 | `cargo test --release` 129/129 PASS、`check.py` 7/7 |

### Wave 2: 境界の型安全化とツール共通化

| 区分 | コミット | 主な内容 | 検証結果 |
|---|---|---|---|
| **E-2a** | `3cda390c`, `f52f233c`, `1aef1dd1`, `e798d75c` | Value・Q・VPQ 共通のチェックポイント `manifest` v1 を導入し、既存ファイルの合成読込と混在アンサンブル検証（`promote.py`）を両立。`ValueNet.active_feature` を公開プロパティ化して `SLF001` を撤去。`--grow-mon-inputs auto` の列名差分多段拡張と `MOVE_ID_FEATURES` 配置検証を追加 | 実モデル 17/17 で既存 `inspect_checkpoint` と完全一致・ロード成功。torch pytest 217/217 ＋ `test_vocab_order.py` 18/18 PASS |
| **E-2b** | `238e00eb`, `cd367fd0` | `deepen.py` の入れ子ラッパー（`WallCost`・`HaltingCost`・`StopCost`・`_is_wall`・`_prices`）を型付き `SearchBudget`（`WallBudget` / `CountedBudget` / `SimBudget` / `EndlessBudget`）へ刷新。M-SM＋`vp` カウント時計のメモリブレーキ漏れも修正 | カウント時計の読み・対局が変更前とビット完全一致。関連 pytest 210/210 PASS |
| **E-2c** | `07e1e9cb`, `7125df2c` | `src/pokeuraou/agent_config.py`（`AgentConfig`・`resolve_agent_paths`・`add_model_args`・`build_served_arms`・`install_agent_menus`）を新設し、`play_human`・`analyze`・`ranked_entry`・`time_match`・`ranked_position_controls` 間のツール直接 import を全廃。`--vpq-model` / `--vpq` を統一し、`tools/agent_drift.py` に常設監査を追加 | `check.py` 7/7（`agent_config` 監査含む）、関連 pytest 47/47 PASS |

### Wave 3: IPC・HTTP・選択キャッシュの近代化

| 区分 | コミット | 主な内容 | 検証結果 |
|---|---|---|---|
| **E-3a** | `482a3c5f`, `31a06112` | `rust/src/protocol.rs` を新設し、`{"kind": "handshake"}`（`PROTOCOL_VERSION = 2`）と統一エラーエンベロープ `{"err": {"class", "msg", ...}}`（6 クラス）を実装。Python 側 `engine_client.raise_for_reply` に集約し、スレッド競合の原因だった `node.refusal` を完全削除。起動クラッシュ・タイムアウト時のプロセス後始末と stderr 報告、`EngineProtocolError` での不要再起動抑止を整備 | `cargo check --release --all-targets` 0 警告、`cargo test --release` 134/134 PASS、新規 `test_engine_protocol.py`（2 スレッド並行拒否分離含む）＋関連 80/80 PASS |
| **E-3b** | `4a6a19a6`, `a4de0acd` | `src/pokeuraou/http_server.py`（上限 64 MB 読取、`hmac.compare_digest` 定数時間トークン検証、XSS エスケープ、構造化 `Router`）を新設し、`liveview.py` と `rankedweb.py` を移行（`GET`・`save-match` 内のサーバ例外は 500 を維持）。`studio_api.py` に公開 `StudioHost` Protocol を定義し、`analysis.Service` の非公開属性参照を解消 | `check.py` 7/7、HTTP / Studio 関連 pytest 98/98 PASS |
| **E-3c** | `3b4f8fd5`, `5b006991` | Rust ワーカー共有の `{lo:03d}-{hi:03d}.json` 互換を保ちつつ、`team_content_hash`・`pair_cache_key` とオプトインの `SolvedSelections(content_store=..., leaf_tag=...)` を追加。`seed_index_from_content` / `backfill_content_from_index`・`leaf_tag` 整合検査・`rowHash` 厳格検証・重複シートでのミラー対称性保持・`BookEntry` の `row_*` / `col_*` エイリアスを実装 | 新規 `test_selection_cache_content_hash.py` 含む selection / pool 関連 135/135 PASS |

### Wave 4: 未参照ワンショットツールの棚卸し・退役

| 区分 | コミット | 主な内容 | 検証結果 |
|---|---|---|---|
| **E-4** | `7ba949d7`, `cd367fd0` | 未参照のワンショットツール 27 本（`tools/` 20 本＋`tools/oneshot/*` 7 本）、`tools/q_drift.py`＋`tests/test_q_drift.py`、`configs/archetypes/wcs2026-regmb.json`、`teams.py` の旧アーキタイプ標本器を削除（−5,213 行）。`docs/tools-inventory.md` に IKA-212 形式の復元用コミット参照表を追記し、`docs/training-pipeline.md` から旧 `q_drift.py` 手順を削除 | 参照漏れ 0 件、関連 pytest 116/116 PASS、`check.py` 7/7 |

---

## 次期課題（Phase F / 今後の運用へ先送りした項目）

今回の範囲外とし、機能開発や次期モデル学習に合わせて段階的に進める項目は以下のとおり。

1. **大ファイル分割:** `rust/src/deepen.rs`（約 4,100 行）・`rust/src/smmcts.rs`（約 2,300 行）のモジュール分割。
2. **レガシーエラーキーの完全撤去:** 現在は `beliefnode.py`・`rootmenus.py`・`selection.py` 等および Rust 内部読取の後方互換のため旧トップレベルキーを並存させている。全読取を `raise_for_reply` へ移行したうえで旧キーを撤去する。
3. **内容ハッシュキャッシュのツール接続と Rust 化:** `pool_match.py`・`selfplay.py`・`generate_queue.py` から `content_store` / `seed_index_from_content` / `backfill_content_from_index` を有効化し、将来的に `rust/src/selection.rs` でも直接参照する。
4. **プロセスグローバル単一インスタンスの縮小:** `engine_client.py`・`actions.py` 等に残るモジュール状態のコンテキスト化。
5. **特徴量エンコーダ・旧モデルの整理:** カテゴリ `mon_ids` の浮動小数配列からの分離、`md3` 学習確認後の `encode_sm_policy.py` 退役、test-only となった `priors.Cooccurrence` の整理、`sm_root=vp` SPRT 検証後の `QNet` 退役判断。
