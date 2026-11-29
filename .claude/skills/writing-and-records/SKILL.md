---
name: writing-and-records
description: >-
  Follow repository conventions for Japanese prose, terminology, and work
  records (records/IKA-NNN.md, GENERATIONS.md). Use when writing or editing
  documentation, records, or user-facing reports in this repository.
---

# 記録と日本語執筆ルール

リポジトリ内の説明・作業記録・ユーザー向け報告を書くときに従う基準。

> **担当分担:** 日本語の文章執筆・清書（ドキュメント、`records/`、`GENERATIONS.md`、報告、日本語コミットメッセージ）は原則 **Gemini** が担当する。Claude 実装者は実測値・条件・コマンド・変更要約などの一次事実を返し、直接清書しない。

---

## 1. 記録ファイルの置き方

| ファイル | 役割 |
|---|---|
| `records/IKA-NNN.md` | 1 課題 1 ファイルの作業記録（日本語）。検証した数値・対照条件・機械時間・派生課題を残す |
| `records/YYYY-MM-DD-<名前>.md` | 複数課題をまたぐ調整・統合記録 |
| `GENERATIONS.md` | 世代ごとの生成・学習・レーティング台帳（M-B と M-C は別尺度。M-C 原点は `hp-share/w12/hidden-bench`） |
| `TODO.md` | 9/24 で凍結。参照専用とし編集しない |

過去記録を調べるときは `rg '<語>' records/ TODO.md GENERATIONS.md` を使う。

---

## 2. 用語チェック（自動化）

用語の正本は `.yomiyasu-words/flag.txt` と `.yomiyasu-words/flag-patterns.txt`（Notion「用語集」準拠）。
代表的な言い換え例：
- `控え` → 「裏」
- `完成形` → 「裏の決定化」
- `盤`・`盤上` → 「対戦評価」
- `メニュー` → 「候補集合」
- `充填` → 「行列の評価」
- `出荷` → 「本番」

コードの識別子・フラグ・JSON キーは変えず、古い記録（凍結済み `TODO.md` や既存 `records/` の過去記述）も書き換えない。

新しく書いた文書・差分は以下で機械チェックする：

```bash
uv run python tools/check_terms.py --diff
# または個別ファイル指定
uv run python tools/check_terms.py records/IKA-NNN.md
```

---

## 3. 読みやすい日本語の要点

外部スクリプトのハッシュ検証は不要。以下の要点に沿って簡潔に書く：

1. **主語と操作を明確に書く:** 誰（どのモジュール・手順）が何をどうしたかを 1 文ごとに書く。道具や概念を擬人化しない。
2. **比喩の動詞を直接表現に言い換える:** 「壊れる・倒す・効く・潰す」などの曖昧な比喩を避け、具体的な状態変化や数値変化で書く。
3. **1 文を短く保つ:** 1 文 30〜45 字・読点 0〜2 個を目安にする。「重要なのは〜」のような前置きや修辞の否定対比、絵文字・文末コロン・不要なダッシュや言い換えカッコを省く。
4. **根拠のない情報を足さない:** 実測していない数値・原因・効果を推測で断定しない。推測は推測と明記する。
5. **構造と語彙:** 定着したカタカナ語（フラグ、コピー、ロック等）はそのまま使う。数値の比較は表、流れや依存関係は図（Mermaid）にする。
