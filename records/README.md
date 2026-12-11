# records/ —— 作業の記録

9/24（IKA-228）以降の作業記録を置く。以前の記録は凍結済みの `TODO.md`（参照専用、編集しない）に残る。

## 置き方

- **標準形式（2026-12 以降）:** `records/YYYY-MM-DD-<名前>.md`。1 つの実験・調査・統合ごとに 1 ファイル作り、測った数値・対照条件・実時間・コミット・結論を残す。
- **過去形式（凍結）:** `records/IKA-NNN.md`（9/24〜11/30 の Notion 連携時代）は参照専用として残す。新規の `IKA-NNN` 採番は行わない。
- **内容と体裁:** 日本語・LF 改行。執筆・清書は原則 Gemini が担当する。標準用語と自動チェックは `.claude/skills/writing-and-records/SKILL.md` と `uv run python tools/check_terms.py` に従う。
- **タスク管理・現行まとめとの分担:** 進行中・次手・No-Go の管理は [ROADMAP.md](../ROADMAP.md)（上書き更新専用）、テーマ別の現行数値まとめは [docs/current-state.md](../docs/current-state.md) とする。ここは「いつ何をして何が分かったか」の一次記録とする。

## 探し方

```bash
rg '<語>' records/ TODO.md GENERATIONS.md
```

新しく測る前に、同じ問いを過去に測っていないかを確認する。
