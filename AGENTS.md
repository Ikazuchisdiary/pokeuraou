# AGENTS.md

Pokémon Champions（VGC 2026 Reg M-C）のダブルバトル検討ソルバ。同時手番・確率的・不完全情報ゲームとして均衡の混合戦略を計算し、Value モデル（価値ネットワーク）と Q モデルは自己対戦で学習する。説明と記録は日本語で書く。

> Claude Code は `CLAUDE.md`（`@AGENTS.md`）経由で、Antigravity はこのファイルを直接読み込む。プロジェクト固有スキルは `.claude/skills/` に置き、`.agents/skills.json` で共有する。

---

## よく使うコマンド

### 初回セットアップ

```bash
# vendor の Showdown・HiGHS（1.12.0、cmake と C++ コンパイラが必要。Windows は rust/README.md 参照）
git submodule update --init
cd vendor/pokemon-showdown && npm ci && node build decl && cd -
npm install && npm run build                       # packages/sim-bridge/dist（オラクル）
cd rust && cargo build --release && cd -           # rust/target/release/pokeuraou-engine.exe
uv sync                                            # Value / Q モデルの学習・対人戦には uv sync --group learn
```

### 日常の検査・テスト・運用ツール

```bash
# CI 同等の高速チェック一括実行（ruff / drift / gate / coverage / LF / 絶対パス / 用語）
uv run python tools/check.py

# フル検査（上記 + cargo test --release + pytest + ci_skip_audit）
uv run python tools/check.py --full

# 個別テスト（既定は -n auto --dist worksteal）
uv run pytest
uv run pytest tests/test_foo.py::test_bar -n 0     # 単体・pdb 実行時は -n 0
uv run pytest -m "not slow"
cd rust && cargo test --release

# 安全な worktree 管理（リンク先実体の誤削除防止）
uv run python tools/worktree.py list
uv run python tools/worktree.py prune-merged       # dry-run（実行は --apply）

# 長時間ジョブの実行・監視（Windows / Linux 両対応）
uv run python tools/run_job.py --out <dir> -- <command...>
```

### 生成物と再ビルドの約束

- **Rust (`rust/`) を変更したら必ず `cargo build --release` で再ビルドする。** exe が無い・ソース（`*.rs`, `*.cu`, `build.rs`, `Cargo.toml`, `Cargo.lock`）より古い場合、テストも本番経路も skip せず `engine_client.EngineUnavailable` で止まる。
- **`packages/sim-bridge/src/` を変更したら `npm run build` で `dist/` を作り直す**（`dist/` は git 管理外）。レギュレーションダンプ（`configs/regulations/*.json`）は `npm run dump-regulation` の生成物でコミット対象。
- **対応ガードや特性表を変更したら `uv run python tools/engine_coverage.py --rust` / `--rust-modelled` で `rust/src/inert.rs`・`modelled.rs` を再生成する。**
- **本番モデルの正本は `configs/shipped.json`。** モデル・プール・SPRT ゲートの既定値はここに集約し、昇格は `tools/promote.py` で行う。

---

## 守るべき不変条件

### 検証の単一基準とアーキテクチャ境界
- **検証の単一基準は Showdown → Rust エンジンの 1 段のみ。** `vendor/pokemon-showdown` に触れるのは `packages/sim-bridge` だけ。1 ターンの解決はすべて `rust/` が担う。
- **Rust エンジンに規則を足すときの検証:** `tests/test_*_oracle.py`（Rust エンジン対 Showdown）を追加し、修正前の exe で落ちることを失敗確認テストとして示す。広域確認は `tools/diff_turn.py` と `tools/diverge_report.py` を使う。
- **未対応規則の扱い:** Rust エンジンは「注記を出して答える」か「`EngineRefused` で拒否して止める」のいずれかを選ぶ。`rust/src/resolve.rs` の `UNHANDLED_MOVE_FIELDS` はダンプに存在するフィールドしか検査しないため、ダンプ漏れによる素通りに注意する。
- **Python (`src/pokeuraou/`) と Rust エンジンの境界はノード単位。** 局面と両サイドの行動リストを渡し、利得行列や決定論的結果を受け取る。

### 決定性・性能・採用判定
- **決定性は検証の道具であり製品制約ではない。** 純粋な高速化・リファクタは「同じシードでビット一致すること」でバグを検知する。浮動小数の加算順や並列化で対局が僅かに変わる高速化は一致しないだけで捨てず、変化の大きさを記録して同一計算コストで判定する。テスト・A/B 評価用にノード時間・固定スレッドの決定的な経路は残し、対人戦・検討では実時間・全コア・非決定並列を使ってよい。
- **本番経路の遅延ゲート:** 生成を遅くする変更は、遅れを上回る強さを対戦評価で示しユーザーが受け入れたときだけ入れる。速度比較は前後交互（ABBA）で同一条件の実時間を測る。規則変更で対局が変わる場合は対戦評価で弱くならないことを確認する。
- **変更種別ごとの評価方針（詳細は `docs/training-pipeline.md` §6）:**
  - **純粋な高速化:** 対戦 SPRT は回さず、カウント時計で一致確認＋同一対局の ABBA 実時間計測を時間スケーリング傾きで Elo 換算する。
  - **追探索の変更:** 同一計算量なら **4 秒カウント時計（14 並列）** を基本とし、深さ 3 以下で効く変更の事前スクリーニングは **1 秒カウント時計** を下限とする（`0.25〜0.5 秒` や固定深さは追探索の採用判定に使わない）。速度と探索内容の両方が変わる変更は 4 秒実時間（7 並列）または再単価付けしたカウント時計で判定する。
  - **途中打ち切り判定（`--adjudicate`）は採用ゲート禁止**（特定候補で −14〜−25 Elo の縮小バイアスが出るため、事前スクリーニング専用）。
  - **AIVAT の段階的運用:** `match_queue.py` / `time_match.py` の実戦では原則 **`--aivat`（シャドウ計測）** を付けて走らせる。`time_match.py` の開発実験では `--sprt-aivat` を使ってよい（2026-12-01 に解禁。time_match の実戦ログ 4 件で、`tools/sprt_replay.py --aivat` の較正 α/β は 3.9〜6.3%、`sprt.json` のペア単位 z 値で |z| > 2 は 16 個中 1 個だった）。`match_queue.py` はまだ解禁しない。比べる 2 つの条件がほぼ同じ実戦 1 件で補正後の分散がつぶれ、30 組で LLR −431、較正 α/β 0% になったためで、この壊れ方に対策を入れ、5 件以上の実戦ログで z 値と α/β 較正（4〜6% 帯）を確認してから解禁する。本番昇格（`tools/promote.py`）は承認があるまで 3 値 SPRT のみを維持する。
  - **データ生成向けの速さと強さの引き換え:** 同一実時間で作ったデータから学んだ Value モデルの強さで判定する。

### ファイル・環境
- **改行コードはすべて LF**（`tests/test_line_endings.py`）。Windows 上の Python `write_text` は CRLF を出すため、`newline="\n"` または `pokeuraou.atomicfile` / bytes で書く。
- **機械固有の絶対パス禁止:** `src/`・`tools/` などにホームディレクトリの絶対パスを書かない（`tests/test_no_machine_specific_paths.py`）。
- **タスク管理・記録の正本は Git 内に一本化する（Notion は 2026-11-30 で凍結）。** 進行中・次手・No-Go は `ROADMAP.md`（上書き更新専用）、実験の一次記録は `records/YYYY-MM-DD-<名前>.md`、テーマ別の現行数値まとめは `docs/current-state.md` に置く。作業完了時は一次記録を残して `ROADMAP.md` を更新し、大きな節目で結論が変わったら `docs/current-state.md` を更新する。
- **`scratchpad/` は当時の調査記録として不変**（lint しない・書き換えない）。`TODO.md`・`GENERATIONS.md`・旧 `records/IKA-*.md` も参照専用。
- **`data/` は git 管理外。** 生成データ・モデル・大会データ（standings）・使用率（priors）を置く。
- **Windows worktree の安全削除:** worktree 内にメインツリーの `data/`・`vendor/` 等へのシンボリックリンク／NTFS ジャンクションがある場合、`git worktree remove` を直接実行するとリンク先の実体まで削除される。削除には必ず `tools/worktree.py remove` / `prune-merged` を使い、リンクのみ先に外してから削除する。
- **実行環境:** Windows（PowerShell / Git Bash。Git Bash の MSYS パス変換に注意）。重い並列ジョブ（1 コア超・30 秒超）を走らせるときは機械資源（8 物理 / 16 論理コア、RAM 94 GB、RTX 5070）の競合を避ける。

---

## マルチエージェント協業（Gemini オーケストレータ ＋ Claude 実装・調査担当）

- **単一情報源:** ルールは本ファイル（Claude は `CLAUDE.md` の `@AGENTS.md` 経由）、手順は `.claude/skills/`（Antigravity は `.agents/skills.json` 経由）を共有する。
- **役割分担（調査・実装は Claude CLI、統括・日本語執筆は Gemini）:**
  - **Gemini（オーケストレータ）:** 方針決定・タスク分割・最終判断に加え、**日本語の文章作成・清書全般**（`README.md`・`ROADMAP.md`・`docs/`・`records/`・ユーザー報告・日本語コミットメッセージ）を担当する。クォータ温存のため、広いコードベース調査やログ分析は Gemini サブエージェントではなく Claude CLI へ委譲する。
  - **Claude CLI（調査・実装担当）:** コードベース調査・ログ/記録の分析・コード実装・テスト・実測・差分レビューを担当し、結果の一次事実（変更点・数値・コマンド・検証ログ）をオーケストレータへ返す。タスクの重さに応じて Sonnet / Opus（middle / high）を使い分ける。日本語ドキュメントや作業記録は直接清書せず、コード内コメントや docstring も英語で簡潔に書いてよい。
- **受け渡しゲート:** 実装担当は完了時に `uv run python tools/check.py`（コード変更時は関連テスト／`--full`）を通し、オーケストレータまたは別エージェントが差分を確認してから `master` へ統合する。

---

## 詳細ドキュメント・スキル（必要時に読む）

作業内容に応じて以下を参照する。常時すべてを読む必要はない。

| 目的 | 参照先 |
|---|---|
| 進行中・次手・No-Go・直近マイルストーン（タスク管理正本） | `ROADMAP.md` |
| モデル・探索・速度・選出・型推定の現行数値まとめ | `docs/current-state.md` |
| 探索・追探索・選出・Rust エンジン・動画/ライブ取り込みの現行仕様 | `docs/architecture.md` |
| 本番モデル管理（`shipped.json`）・自己対戦・学習・SPRT 採用ゲート・昇格 | `docs/training-pipeline.md` |
| `master` 統合前のチェック・コードレビュー手順 | `.claude/skills/pre-merge-review/SKILL.md` |
| 記録（`records/`）・`ROADMAP.md`・標準用語ガイド・読みやすい日本語ルール | `.claude/skills/writing-and-records/SKILL.md` |
| 旧 Notion（`IKA-1`〜`IKA-479`・2026-11-30 凍結）の参照手順 | `.claude/skills/notion-workflow/SKILL.md` |
| 過去記録の検索 | `rg '<語>' records/ TODO.md GENERATIONS.md` |
