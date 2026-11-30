# records/ —— 作業の記録

9/24（IKA-228）以降の作業記録を置く。以前の記録は凍結済みの `TODO.md`（参照専用、編集しない）に残る。

## 置き方

- **1 課題 1 ファイル:** `records/IKA-NNN.md`。見出しは `# IKA-NNN: <何をして何が分かったか>`、日付は本文の先頭に書く。続きは末尾に `## M/D — 続き: …` で追記する。
- **課題をまたぐ記録:** `records/YYYY-MM-DD-<名前>.md`（調整・統合記録など）。
- **内容と体裁:** 日本語・LF 改行。執筆・清書は原則 Gemini が担当し、測った数値・対照条件・実時間・派生課題を残す。標準用語と自動チェックは `.claude/skills/writing-and-records/SKILL.md` と `uv run python tools/check_terms.py` に従う。
- **課題管理との分担:** 課題の管理（何をやるか・ステータス）は Notion「Issues」（`.claude/skills/notion-workflow/SKILL.md`）。ここは「やったことと分かったこと」の一次記録とする。

## 探し方

```bash
rg '<語>' records/ TODO.md GENERATIONS.md
```

新しく測る前に、同じ問いを過去に測っていないかを確認する。
