---
name: notion-workflow
description: >-
  Read or update the pokeuraou Notion workspace (Issues database, Documents
  database, and Glossary). Use only when creating, updating, or looking up
  Notion issues or documents for this project.
---

# Notion 運用手順（pokeuraou・2026-11-30 時点で凍結）

> **凍結（参照専用）:** 2026-12-11 にタスク管理と現行まとめの正本を Git リポジトリ（`ROADMAP.md`・`docs/current-state.md`・`records/YYYY-MM-DD-<名前>.md`）へ一本化した。
> 新規の課題起票・ステータス更新・ドキュメント更新は Notion へ行わず、過去の課題（`IKA-1`〜`IKA-479`）や旧まとめを参照するときだけ本スキルを使う。

---

## 1. データベース一覧

| データベース | URL | 役割 |
|---|---|---|
| **Issues** | https://app.notion.com/p/f58fae0e4bf843e5b00c03873f17b328 | 課題管理（「何をするか」）。9/25 に Linear から移行 |
| **Documents** | https://app.notion.com/p/60f5d15faf434348aafc7244996bbe58 | 現行状態のまとめ（「今どうなっているか」。レーティング履歴、探索時間と精度など） |
| **用語集** | https://app.notion.com/p/3e64b8acaa6c8195a66ce7bc42f24256 | プロジェクト用語の定義（リポジトリ側は `.yomiyasu-words/` と `writing-and-records` を基準とする） |

---

## 2. Issues の扱い

- **採番:** `IKA-NNN` は Issues データベースの最大 No + 1 を振る。
- **タイトル:** 40 字以内を目安に「何をするか・何を問うか」だけを書く。経緯・条件・数値は本文に置く。
- **ステータスとページアイコン:** 作成・ステータス変更時に合わせて更新する。
  - Backlog ⚪ / Todo 🔵 / In Progress 🟡 / Done ✅ / Canceled ❌
- **課題リンク:** 報告や Notion 本文で課題に触れるときは `[IKA-NNN](<ページURL>)` のリンクにする。
- **結果の追記:** コメントではなく本文の先頭に追記する（`insert_content`, `position: {type: start}`）。新しい結果が上に来るよう以下の形式を使う：

```markdown
### YYYY-MM-DD HH:MM UTC — 書き手

結果の要約（比較は表、流れは Mermaid 図）

---
```

---

## 3. Documents の扱い

- 実験結果により数値や結論が変わったら該当ドキュメントを更新し、`更新日` を上げて `関連課題` に課題を足す（無ければ新規作成）。
- 他の課題や記録を読まなくても単独で理解できるよう、冒頭に要点、次に「この資料で使う言葉」の表を置き、内部略語や不自然な直訳語を避ける。
