"""Check newly written Japanese prose against `.yomiyasu-words/` terminology rules.

Reads `.yomiyasu-words/flag.txt` (literal old term -> preferred term) and
`.yomiyasu-words/flag-patterns.txt` (label -> regex) and reports hits in prose,
ignoring fenced code blocks, inline code spans, and Markdown link targets.

Usage:
    uv run python tools/check_terms.py --diff          # added/modified prose lines in working tree
    uv run python tools/check_terms.py --diff HEAD~1   # added/modified prose lines since ref
    uv run python tools/check_terms.py --staged        # staged prose diff only
    uv run python tools/check_terms.py docs/           # full scan of paths
    uv run python tools/check_terms.py --stdin         # check text from stdin (e.g. Notion draft)
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORDS_DIR = ROOT / ".yomiyasu-words"
FLAG_FILE = WORDS_DIR / "flag.txt"
PATTERNS_FILE = WORDS_DIR / "flag-patterns.txt"

PROSE_SUFFIXES = {".md", ".txt"}

#: Historical/generated paths that keep their original wording.
DEFAULT_EXEMPT_PREFIXES = (
    "TODO.md",
    "GENERATIONS.md",
    "scratchpad/",
    "vendor/",
    ".yomiyasu-words/",
    "docs/tools-inventory.md",
    "docs/wf-summary-0917.txt",
    "docs/ika66-width48-pool.md",
    "docs/research-notes.md",
)

#: Directory names pruned during recursive path scans.
PRUNED_DIRS = frozenset(
    {
        ".git",
        ".jj",
        ".venv",
        ".venv-py312",
        ".pytest_cache",
        ".ruff_cache",
        "__pycache__",
        "node_modules",
        "vendor",
        "scratchpad",
        "data",
        "reports",
        "worktrees",
        "target",
    }
)

_INLINE_CODE_RE = re.compile(r"(?<!\\)(`+)(?!`)(.+?)(?<!`)\1(?!`)")
_MD_LINK_TARGET_RE = re.compile(r"\]\([^)]+\)")
_URL_RE = re.compile(r"https?://[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]+")
_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
_OPEN_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


@dataclass(frozen=True)
class TermRule:
    label: str
    suggestion: str
    pattern: re.Pattern[str]
    priority: int  # longer literal terms first


@dataclass(frozen=True)
class Hit:
    path: str
    line_no: int
    matched: str
    suggestion: str
    line: str


def load_rules(
    flag_file: Path = FLAG_FILE,
    patterns_file: Path = PATTERNS_FILE,
) -> list[TermRule]:
    """Load literal and regex terminology rules from `.yomiyasu-words/`."""
    rules: list[TermRule] = []
    if flag_file.is_file():
        for raw in flag_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            term, sep, preferred = line.partition("\t")
            if not sep or not term:
                continue
            rules.append(
                TermRule(
                    label=term,
                    suggestion=preferred.strip(),
                    pattern=re.compile(re.escape(term)),
                    priority=len(term) + 100,
                )
            )
    if patterns_file.is_file():
        for raw in patterns_file.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            label, sep, regex_src = line.partition("\t")
            if not sep or not regex_src:
                continue
            rules.append(
                TermRule(
                    label=label.strip(),
                    suggestion=label.strip(),
                    pattern=re.compile(regex_src.strip()),
                    priority=10,
                )
            )
    rules.sort(key=lambda r: r.priority, reverse=True)
    return rules


def _mask_non_prose(line: str) -> str:
    """Replace inline code spans, Markdown link targets, and URLs with spaces of equal length."""
    masked = line
    for regex in (_INLINE_CODE_RE, _MD_LINK_TARGET_RE, _URL_RE):
        masked = regex.sub(lambda m: " " * len(m.group(0)), masked)
    return masked


def check_lines(
    lines: list[tuple[int, str]],
    rules: list[TermRule],
    path_label: str,
) -> list[Hit]:
    """Scan `(line_no, text)` pairs and return non-overlapping terminology hits."""
    hits: list[Hit] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line_no, text in lines:
        if not in_fence:
            fence_match = _OPEN_FENCE_RE.match(text)
            if fence_match:
                marker = fence_match.group(1)
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                continue
        else:
            if re.match(rf"^\s*{re.escape(fence_char)}{{{fence_len},}}\s*$", text):
                in_fence = False
            continue

        prose = _mask_non_prose(text)
        covered: list[tuple[int, int]] = []
        for rule in rules:
            for match in rule.pattern.finditer(prose):
                start, end = match.span()
                if any(not (end <= cs or start >= ce) for cs, ce in covered):
                    continue
                covered.append((start, end))
                hits.append(
                    Hit(
                        path=path_label,
                        line_no=line_no,
                        matched=match.group(0),
                        suggestion=rule.suggestion,
                        line=text.strip(),
                    )
                )
    return hits


def is_exempt(rel_posix: str) -> bool:
    return any(
        rel_posix == prefix or rel_posix.startswith(prefix)
        for prefix in DEFAULT_EXEMPT_PREFIXES
    )


def _is_prose_file(rel_posix: str) -> bool:
    return Path(rel_posix).suffix.lower() in PROSE_SUFFIXES and not is_exempt(rel_posix)


def _git(*args: str, cwd: Path = ROOT) -> str:
    proc = subprocess.run(
        ["git", "-c", "core.quotepath=false", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
        timeout=60,
    )
    return proc.stdout


def parse_diff_added_lines(diff_text: str) -> dict[str, set[int]]:
    """Parse `git diff -U0 --src-prefix=a/ --dst-prefix=b/` output into added line numbers."""
    added: dict[str, set[int]] = {}
    current_file: str | None = None
    in_hunk = False
    line_no = 0

    for raw in diff_text.splitlines():
        if raw.startswith("diff --git "):
            current_file = None
            in_hunk = False
            continue
        if not in_hunk:
            if raw.startswith("+++ b/"):
                current_file = raw[6:]
                continue
            if raw.startswith("+++ /dev/null"):
                current_file = None
                continue
            hunk = _HUNK_RE.match(raw)
            if hunk and current_file is not None:
                line_no = int(hunk.group(1))
                in_hunk = True
            continue

        # Inside a hunk: new hunk header or file boundary resets state.
        hunk = _HUNK_RE.match(raw)
        if hunk:
            line_no = int(hunk.group(1))
            continue
        if raw.startswith("+"):
            if current_file is not None:
                added.setdefault(current_file, set()).add(line_no)
            line_no += 1
        elif raw.startswith(" "):
            line_no += 1
        # '-' and '\ No newline at end of file' do not advance the new-file line counter.
    return added


def _diff_added_lines(diff_args: list[str], cwd: Path = ROOT) -> dict[str, set[int]]:
    out = _git(
        "diff",
        "-U0",
        "--no-color",
        "--ignore-submodules=all",
        "--src-prefix=a/",
        "--dst-prefix=b/",
        *diff_args,
        cwd=cwd,
    )
    return parse_diff_added_lines(out)


def _untracked_prose_files(cwd: Path = ROOT) -> list[str]:
    out = _git("ls-files", "--others", "--exclude-standard", cwd=cwd)
    return [line for line in out.splitlines() if line and _is_prose_file(line)]


def scan_file(
    path: Path,
    rules: list[TermRule],
    only_lines: set[int] | None = None,
    root: Path = ROOT,
) -> list[Hit]:
    if not path.is_file():
        return []
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = path.as_posix()
    all_lines = [(i, line) for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)]
    hits = check_lines(all_lines, rules, rel)
    if only_lines is not None:
        hits = [h for h in hits if h.line_no in only_lines]
    return hits


def scan_diff(rules: list[TermRule], base: str | None, staged: bool, root: Path = ROOT) -> list[Hit]:
    hits: list[Hit] = []
    if staged:
        added_map = _diff_added_lines(["--cached"], cwd=root)
        untracked: list[str] = []
    elif base:
        added_map = _diff_added_lines([f"{base}...HEAD"], cwd=root)
        untracked = []
    else:
        # Both staged and unstaged changes against HEAD, plus untracked prose files.
        added_map = _diff_added_lines(["HEAD"], cwd=root)
        untracked = _untracked_prose_files(cwd=root)

    for rel, line_nos in sorted(added_map.items()):
        if not _is_prose_file(rel):
            continue
        hits.extend(scan_file(root / rel, rules, only_lines=line_nos, root=root))

    for rel in sorted(untracked):
        if rel in added_map:
            continue
        hits.extend(scan_file(root / rel, rules, root=root))

    return hits


def scan_paths(paths: list[str], rules: list[TermRule], root: Path = ROOT) -> list[Hit]:
    hits: list[Hit] = []
    for raw in paths:
        p = Path(raw)
        if not p.is_absolute():
            p = root / p
        if p.is_dir():
            for dirpath, dirnames, filenames in os.walk(p):
                dirnames[:] = sorted(d for d in dirnames if d not in PRUNED_DIRS)
                for fname in sorted(filenames):
                    child = Path(dirpath) / fname
                    try:
                        rel = child.resolve().relative_to(root.resolve()).as_posix()
                    except ValueError:
                        rel = child.as_posix()
                    if _is_prose_file(rel):
                        hits.extend(scan_file(child, rules, root=root))
        elif p.is_file():
            hits.extend(scan_file(p, rules, root=root))
    return hits


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Japanese prose against .yomiyasu-words rules.")
    parser.add_argument("paths", nargs="*", help="Files or directories to scan.")
    parser.add_argument(
        "--diff",
        nargs="?",
        const="",
        default=None,
        metavar="BASE",
        help="Check added/modified prose lines (against HEAD + untracked, or BASE...HEAD).",
    )
    parser.add_argument("--staged", action="store_true", help="Check staged prose diff only.")
    parser.add_argument("--stdin", action="store_true", help="Check text read from stdin.")
    args = parser.parse_args(argv)

    rules = load_rules()
    if args.stdin:
        text = sys.stdin.read()
        lines = [(i, line) for i, line in enumerate(text.splitlines(), start=1)]
        hits = check_lines(lines, rules, "<stdin>")
    elif args.staged:
        hits = scan_diff(rules, base=None, staged=True)
    elif args.diff is not None:
        hits = scan_diff(rules, base=args.diff or None, staged=False)
    elif args.paths:
        hits = scan_paths(args.paths, rules)
    else:
        hits = scan_diff(rules, base=None, staged=False)

    for hit in hits:
        print(f"{hit.path}:{hit.line_no}: '{hit.matched}' -> {hit.suggestion} | {hit.line[:90]}")

    if hits:
        print(f"check_terms: {len(hits)} issue(s) found.", file=sys.stderr)
        return 1
    print("check_terms: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
