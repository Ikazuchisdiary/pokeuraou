---
name: pre-merge-review
description: >-
  Run pre-merge checks and lightweight differential code review before merging
  or pushing changes to master in this repository. Use when preparing to land
  changes on master or reviewing a branch diff.
---

# master 統合前チェック・レビュー手順

`master` へ変更を統合（ff / merge / push）する前に実行する標準フロー。

---

## 1. 機械チェックの一括実行（必須）

まず自動チェックを回す。

```bash
# 高速チェック（ruff / drift / gate / coverage / LF / 絶対パス / 用語）
uv run python tools/check.py
```

コード変更（`src/`, `rust/`, `packages/`, `tools/`, `.github/`）を含む場合はフル検査も通す：

```bash
uv run python tools/check.py --full
```

確認ポイント：
- `rust/` を触った場合は事前に `cargo build --release` を済ませる（`pokeuraou-engine`）。
- `packages/sim-bridge/src/` を触った場合は事前に `npm run build` を済ませる。
- 対応ガードや特性表を触った場合は `tools/engine_coverage.py --rust` / `--rust-modelled` を済ませる。
- 作業用の worktree を片付けるときは `git worktree remove` を直接使わず、必ず `uv run python tools/worktree.py remove <path>` を使う。

---

## 2. 変更種別に応じたレビュー

| 変更種別 | レビュー方法 |
|---|---|
| **コード変更**（`src/`, `rust/`, `packages/`, `tools/`, `.github/`） | **別エージェント（またはオーケストレータ）による差分レビューを実施** |
| **ドキュメント・記録のみ**（`*.md`, `records/`, `docs/`, `.claude/skills/`） | 機械チェック（LF・用語チェック）＋セルフレビューで完結 |

### レビュー観点

実装したエージェントとは別のエージェントへ `git diff origin/master...HEAD`（または対象コミット範囲）を渡し、以下の観点で指摘をもらう：

1. **正しさ・境界違反:** Showdown オラクルとの整合、Rust エンジンの対応ガード・注記漏れ、ノード境界違反がないか。
2. **テストと失敗確認:** 規則追加・バグ修正に再現テスト（必要ならオラクルテスト）があるか。
3. **ビルド・生成物:** `inert.rs` / `modelled.rs` / `configs/regulations/*.json` などの再生成漏れがないか。
4. **回帰・性能影響:** 本番経路（生成・対戦評価・対人戦）を意図せず遅くしたり壊したりしていないか。

指摘を修正したら、修正後の差分に対して再度機械チェックと確認を行ってから `master` へ統合する。
