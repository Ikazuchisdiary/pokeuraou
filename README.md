# pokeuraou

Pokémon Champions（VGC 2026 Reg M-C）のダブルバトル検討ソルバ。

同時手番・確率的・不完全情報ゲームとして均衡を解き、ポーカーソルバ形式（均衡混合戦略・採用頻度・EV 損・相手の配分事後分布）で出力する。価値関数と Q 網は自己対戦で学習する。

---

## クイックスタート（セットアップ）

```bash
# 1. submodule（Showdown・HiGHS）の取得と Showdown ビルド
git submodule update --init
cd vendor/pokemon-showdown && npm ci && node build decl && cd -

# 2. TypeScript オラクル（packages/sim-bridge）のビルド
npm install && npm run build

# 3. Rust port（解決器・ワーカー・推論サーバ）のビルド
#    ※ cmake と C++ コンパイラが必要（Windows の設定は rust/README.md 参照）
cd rust && cargo build --release && cd -

# 4. Python 環境（価値関数・対人戦・学習を使う場合は --group learn）
uv sync --group learn
```

本番モデルと構築プールを `data/`（git 管理外）に配置する：
- 評価モデル（2 本アンサンブル）: `data/models/value-mc7.pt`・`data/models/value-mc7-s1.pt`
- Q 網: `data/models/q-mc6.pt`
- 構築プール: `data/pool/regmc-matchupweb.json`

---

## AI と対戦する・局面を検討する（`tools/play.py`）

```bash
uv run python tools/play.py                  # 1 手 15 秒。対局画面と検討モードがブラウザで開く
uv run python tools/play.py --seconds 45     # 持ち時間を長くする
uv run python tools/play.py --no-analysis    # 検討モードを立てずに全コアを AI に使う
uv run python tools/play.py -- --human-team 3 --agent-team 17 --human-side 1
```

- **対局画面**（`http://127.0.0.1:8332/`）: 盤面・混合戦略・評価値推移・読み筋・裏の推定を表示しながら対戦する。
- **検討モード**（`http://127.0.0.1:8337/`）: 進行中の局や記録済みの局を、時間を決めずに止めるまで深掘りする。
- **既定の打ち手:** まず幅を広げ、残り時間で port の深掘り（`rust/src/deepen.rs`、`BATCH=8`、ひんし後交代・途中交代 4 段まで読み進め、割引 0.3、深さ上限 16）を行う。選出は 90 秒・全コアで深さ 1 の再評価を行う（`--selection-reading none` で無効化可）。
- **決定的な再現:** 実時間の局は計算速度で手が変わる。同じ種と入力で再現したいときは `--clock count`（ノード時間）を指定する。

### 記録の再生・検討・動画/ライブ取り込み

```bash
# 対局記録の再生・検討
uv run python tools/play.py --replay data/human/live/<時刻>.bin --speed 4
uv run python tools/play.py --analysis-only
uv run python tools/analyze.py --record data/human/games.jsonl

# ライブ映像の取り込み（外部キャプチャツールから /api/* へ送信、試合後に自動分析）
uv run python tools/analyze.py --live

# 録画ファイルからの棋譜抽出
uv run python tools/extract_video.py --help
```

1 手番だけの CLI 解析は `uv run pokeuraou examples/scenario-turn1.json` で実行できる。

---

## アーキテクチャ概要

正しさの鎖は **Showdown → Rust port の 1 段**のみ。`vendor/pokemon-showdown` に触れるのは `packages/sim-bridge` に限定している。

```text
vendor/pokemon-showdown/   固定 submodule（規則の正本）
packages/sim-bridge/       TypeScript（レギュレーションダンプ・局面正規形・決定論オラクル）
rust/                      Rust port（1 ターン解決・ノード評価・HiGHS LP・深掘り・選出・ワーカー・GPU 推論サーバ）
src/pokeuraou/             Python（局面・信念・対人戦進行・検討 UI・Studio API・学習モデル）
tools/                     生成・学習・対戦評価・差分検証・分析スクリプト群
configs/                   レギュレーションダンプ（生成物・コミット対象）・実チーム・語彙・日本語名表
records/                   課題ごとの検証・作業記録（IKA-NNN.md）
```

詳細は以下を参照する：
- 探索・深掘り・選出・port 境界・動画/ライブ取り込み: [docs/architecture.md](docs/architecture.md)
- 自己対戦・符号化・学習レシピ・Q 網・現行本番モデル・対戦評価: [docs/training-pipeline.md](docs/training-pipeline.md)
- Rust 移植の設計・検証記録: [rust/README.md](rust/README.md)

---

## 開発・テスト

```bash
# CI 同等の高速チェック一括実行（ruff / drift / gate / coverage / LF / 絶対パス / 用語）
uv run python tools/check.py

# フル検査（上記 + cargo test --release + pytest + ci_skip_audit）
uv run python tools/check.py --full

# 個別テスト
uv run pytest
uv run pytest tests/test_foo.py::test_bar -n 0
cd rust && cargo test --release

# Showdown オラクルとの広域差分検証
uv run python tools/diff_turn.py --battles 40
uv run python tools/diverge_report.py --seeds 14
```

- Rust ソース（`rust/`）を変更したら `cargo build --release` で再ビルドする（古い exe は `rustnode.PortUnavailable` で停止する）。
- `packages/sim-bridge/src/` を変更したら `npm run build` で `dist/` を作り直す。
- 門や特性表を変更したら `uv run python tools/port_coverage.py --rust` / `--rust-modelled` で生成表を更新する。

---

## ドキュメント・記録の案内

| パス | 内容 |
|---|---|
| [AGENTS.md](AGENTS.md) | 開発・AI エージェント共通のルールと不変条件（`CLAUDE.md` は `@AGENTS.md` を参照） |
| [docs/architecture.md](docs/architecture.md) | 探索・port・選出・取り込みの現行仕様 |
| [docs/training-pipeline.md](docs/training-pipeline.md) | 現行本番モデル・自己対戦・学習・対戦評価パイプライン |
| [GENERATIONS.md](GENERATIONS.md) | 世代ごとの生成・学習・レーティング台帳 |
| [records/README.md](records/README.md) | 課題ごとの作業記録（`records/IKA-NNN.md`）の書き方・検索方法 |
| [docs/research-notes.md](docs/research-notes.md) | 初期設計・実測レポートのアーカイブ（旧 `README.md` から分離） |
| [TODO.md](TODO.md) | 9/24 で凍結済みの初期ログ（参照専用） |
