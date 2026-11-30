"""Tests for `tools/check_terms.py`."""

from __future__ import annotations

import importlib.util
import io
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module():
    path = ROOT / "tools" / "check_terms.py"
    spec = importlib.util.spec_from_file_location("check_terms", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_loads_repository_rules() -> None:
    mod = _load_module()
    rules = mod.load_rules()
    labels = {r.label for r in rules}
    assert "完成形" in labels
    assert "メニュー" in labels
    assert "深化の柵" in labels
    assert "盤（対戦評価）" in labels


def test_detects_literal_old_terms_and_avoids_overlap() -> None:
    mod = _load_module()
    rules = mod.load_rules()
    hits = mod.check_lines(
        [
            (1, "控え隠蔽の局面で完成形とQ網を使う。"),
            (2, "控え非公開の局面で決定化とQモデルを使う。"),
        ],
        rules,
        "sample.md",
    )
    # Line 1: '控え隠蔽' should not also emit overlapping '隠蔽'; 'Q網' should not emit '網'.
    matched = [(h.line_no, h.matched, h.suggestion) for h in hits]
    assert matched == [
        (1, "控え隠蔽", "控え非公開"),
        (1, "完成形", "決定化"),
        (1, "Q網", "Q モデル（Q ネットワーク）"),
    ]


def test_regex_patterns_respect_context() -> None:
    mod = _load_module()
    rules = mod.load_rules()
    hits = mod.check_lines(
        [
            (1, "盤面と基盤を確認し、網羅規則と控えの2体と探索幅を使う。"),
            (2, "盤で強さを測り、胴体の網を畳む。"),
        ],
        rules,
        "sample.md",
    )
    matched = [(h.line_no, h.matched) for h in hits]
    assert matched == [
        (2, "盤"),
        (2, "畳む"),
        (2, "胴体"),
        (2, "網"),
    ]


def test_ignores_code_blocks_inline_code_and_urls() -> None:
    mod = _load_module()
    rules = mod.load_rules()
    lines = [
        (1, "フラグ `--menu` と `` `a` メニュー `` と [説明](https://example.com/完成形)"),
        (2, "```python"),
        (3, "```nested_info_does_not_close"),
        (4, "# 完成形をメニューで充填する"),
        (5, "```"),
        (6, "https://example.comを開いてメニューを見る"),
    ]
    hits = mod.check_lines(lines, rules, "sample.md")
    assert [(h.line_no, h.matched) for h in hits] == [(6, "メニュー")]


def test_parse_diff_keeps_double_plus_lines_and_line_numbers() -> None:
    mod = _load_module()
    diff = "\n".join(
        [
            "diff --git a/doc.md b/doc.md",
            "--- a/doc.md",
            "+++ b/doc.md",
            "@@ -1,0 +1,3 @@",
            "+1行目",
            "+++frontmatter",
            "+メニュー",
        ]
    )
    added = mod.parse_diff_added_lines(diff)
    assert added == {"doc.md": {1, 2, 3}}


def test_scan_diff_handles_non_ascii_paths_and_untracked(tmp_path: Path) -> None:
    mod = _load_module()
    rules = mod.load_rules()

    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")

    tracked = tmp_path / "記録.md"
    tracked.write_bytes("初期行\n".encode())
    git("add", "記録.md")
    git("commit", "-q", "-m", "init")

    # Modify tracked non-ASCII file and add an untracked non-ASCII file.
    tracked.write_bytes("初期行\n++見出し\nメニューを使う\n".encode())
    untracked = tmp_path / "メモ 1.md"
    untracked.write_bytes("完成形を保存\n".encode())

    hits = mod.scan_diff(rules, base=None, staged=False, root=tmp_path)
    assert [(h.path, h.line_no, h.matched) for h in hits] == [
        ("記録.md", 3, "メニュー"),
        ("メモ 1.md", 1, "完成形"),
    ]


def test_scan_paths_prunes_ignored_dirs(tmp_path: Path) -> None:
    mod = _load_module()
    rules = mod.load_rules()

    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "readme.md").write_bytes("メニュー\n".encode())
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "note.md").write_bytes("充填\n".encode())

    hits = mod.scan_paths(["."], rules, root=tmp_path)
    assert [(h.path, h.matched) for h in hits] == [("docs/note.md", "充填")]


def test_stdin_mode(monkeypatch) -> None:
    mod = _load_module()
    monkeypatch.setattr(sys, "stdin", io.StringIO("決定化のみ\n"))
    assert mod.main(["--stdin"]) == 0
    monkeypatch.setattr(sys, "stdin", io.StringIO("完成形が残る\n"))
    assert mod.main(["--stdin"]) == 1
