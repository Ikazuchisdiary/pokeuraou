"""List and remove git worktrees without deleting what their links point at.

A worktree here often holds symlinks or NTFS junctions to the main tree's `data/` or
`vendor/`. `git worktree remove` on Windows can recurse through a junction and delete the
target's contents. So removal here unlinks every link first (the link only, never its
target), checks that none is left, and only then asks git to remove the directory.

    uv run python tools/worktree.py list
    uv run python tools/worktree.py remove .claude/worktrees/agent-x --dry-run
    uv run python tools/worktree.py remove .claude/worktrees/agent-x
    uv run python tools/worktree.py prune-merged            # dry run
    uv run python tools/worktree.py prune-merged --apply

`remove` refuses the main checkout, any path git does not list as a worktree, a worktree
whose HEAD is not merged into the base branch (`--force-unmerged`), and one with
uncommitted changes (`--force-dirty`).
"""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FILE_ATTRIBUTE_DIRECTORY = 0x10
FILE_ATTRIBUTE_REPARSE_POINT = 0x400
DEFAULT_DEPTH = 4


# --------------------------------------------------------------------------- links


def is_link(path: str | os.PathLike[str]) -> bool:
    """True for a symlink, or on Windows any reparse point (junctions included)."""
    if os.path.islink(path):
        return True
    try:
        st = os.lstat(path)
    except OSError:
        return False
    attrs = getattr(st, "st_file_attributes", 0)
    return bool(attrs & FILE_ATTRIBUTE_REPARSE_POINT)


def find_links(root: str | os.PathLike[str], max_depth: int = DEFAULT_DEPTH) -> list[Path]:
    """Every link under root, at most max_depth levels down; never descends into a link.

    `.git` is pruned. Hand-rolled rather than `os.walk`, which may descend into a junction
    (it is not a symlink to `os.walk`).
    """
    found: list[Path] = []
    stack: list[tuple[Path, int]] = [(Path(root), 1)]
    while stack:
        directory, depth = stack.pop()
        try:
            entries = list(os.scandir(directory))
        except OSError:
            continue
        for entry in entries:
            if entry.name == ".git":
                continue
            path = Path(entry.path)
            if is_link(path):
                found.append(path)
                continue
            if depth < max_depth:
                try:
                    if entry.is_dir(follow_symlinks=False):
                        stack.append((path, depth + 1))
                except OSError:
                    continue
    return sorted(found)


def unlink_link(path: str | os.PathLike[str]) -> None:
    """Remove the link itself. Refuses anything that is not a link; never recurses."""
    if not is_link(path):
        raise ValueError(f"not a link, refusing to remove: {path}")
    if os.name == "nt":
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        if attrs & FILE_ATTRIBUTE_DIRECTORY or stat.S_ISDIR(st.st_mode):
            # A junction or directory symlink: rmdir removes the reparse point only.
            os.rmdir(path)
            return
    os.unlink(path)


def unlink_links(root: str | os.PathLike[str], max_depth: int = DEFAULT_DEPTH) -> list[Path]:
    """Unlink every link under root and verify none remain. Returns what was unlinked."""
    links = find_links(root, max_depth)
    for link in links:
        unlink_link(link)
    left = find_links(root, max_depth)
    if left:
        raise RuntimeError(f"links still present after unlinking: {[str(p) for p in left]}")
    return links


# ----------------------------------------------------------------------- worktrees


@dataclass
class Worktree:
    path: Path
    head: str = ""
    branch: str = ""
    main: bool = False
    locked: bool = False
    prunable: bool = False
    extra: dict[str, str] = field(default_factory=dict)


def _git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=check,
    )


def _same(a: str | os.PathLike[str], b: str | os.PathLike[str]) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def worktrees(repo: Path) -> list[Worktree]:
    """`git worktree list --porcelain`, the first entry marked main."""
    out = _git(repo, "worktree", "list", "--porcelain").stdout
    result: list[Worktree] = []
    for block in out.strip().split("\n\n"):
        wt: Worktree | None = None
        for line in block.splitlines():
            key, _, value = line.partition(" ")
            if key == "worktree":
                wt = Worktree(Path(value))
            elif wt is None:
                continue
            elif key == "HEAD":
                wt.head = value
            elif key == "branch":
                wt.branch = value.removeprefix("refs/heads/")
            elif key == "locked":
                wt.locked = True
            elif key == "prunable":
                wt.prunable = True
            else:
                wt.extra[key] = value
        if wt is not None:
            result.append(wt)
    if result:
        result[0].main = True
    return result


def is_merged(repo: Path, wt: Worktree, base: str) -> bool:
    if not wt.head:
        return False
    return _git(repo, "merge-base", "--is-ancestor", wt.head, base, check=False).returncode == 0


def dirty_count(wt: Worktree) -> int:
    """Uncommitted entries, not counting untracked links.

    `.gitignore`'s `data/` does not match a junction or symlink named `data` (git sees a
    file, not a directory), so a linked `data` shows as `?? data`. It holds no work of the
    worktree's and is unlinked before removal, so it is not dirt.
    """
    done = _git(wt.path, "status", "--porcelain", "--ignore-submodules=all", check=False)
    if done.returncode != 0:
        return -1
    count = 0
    for line in done.stdout.splitlines():
        if not line.strip():
            continue
        if line.startswith("?? ") and is_link(wt.path / line[3:].strip().strip('"').rstrip("/")):
            continue
        count += 1
    return count


def find_worktree(repo: Path, path: str | os.PathLike[str]) -> Worktree | None:
    for wt in worktrees(repo):
        if _same(wt.path, path):
            return wt
    return None


def remove(
    repo: Path,
    path: str | os.PathLike[str],
    *,
    base: str = "master",
    force_dirty: bool = False,
    force_unmerged: bool = False,
    dry_run: bool = False,
    max_depth: int = DEFAULT_DEPTH,
) -> int:
    """Remove one worktree safely. Returns a process exit code."""
    wt = find_worktree(repo, path)
    if wt is None:
        print(f"  refused: {path} is not a worktree of {repo}")
        return 2
    if wt.main or _same(wt.path, repo):
        print(f"  refused: {wt.path} is the main checkout")
        return 2
    if not wt.path.exists():
        print(f"  refused: {wt.path} does not exist; use `git worktree prune`")
        return 2
    merged = is_merged(repo, wt, base)
    if not merged and not force_unmerged:
        print(f"  refused: {wt.branch or wt.head[:10]} is not merged into {base} (--force-unmerged)")
        return 1
    dirty = dirty_count(wt)
    if dirty != 0 and not force_dirty:
        what = "status failed" if dirty < 0 else f"{dirty} uncommitted change(s)"
        print(f"  refused: {wt.path} has {what} (--force-dirty)")
        return 1

    links = find_links(wt.path, max_depth)
    for link in links:
        print(f"  {'would unlink' if dry_run else 'unlink'} {link}")
    if dry_run:
        print(f"  would run: git worktree remove --force --force {wt.path}")
        return 0
    for link in links:
        unlink_link(link)
    left = find_links(wt.path, max_depth)
    if left:
        print(f"  refused: links remain after unlinking: {[str(p) for p in left]}")
        return 1
    done = _git(repo, "worktree", "remove", "--force", "--force", str(wt.path), check=False)
    if done.returncode != 0:
        print(f"  git worktree remove failed: {done.stderr.strip()}")
        return 1
    print(f"  removed {wt.path}")
    return 0


# ----------------------------------------------------------------------------- CLI


def cmd_list(repo: Path, base: str, max_depth: int) -> int:
    for wt in worktrees(repo):
        if wt.main:
            continue
        if not wt.path.exists():
            print(f"{wt.path}  [{wt.branch or 'detached'}]  missing (prunable)")
            continue
        merged = "merged" if is_merged(repo, wt, base) else "unmerged"
        dirty = dirty_count(wt)
        flags = " locked" if wt.locked else ""
        print(f"{wt.path}  [{wt.branch or 'detached ' + wt.head[:10]}]  {merged}  dirty={dirty}{flags}")
        for link in find_links(wt.path, max_depth):
            print(f"    link: {link}")
    return 0


def cmd_prune(repo: Path, base: str, apply: bool, max_depth: int) -> int:
    worst = 0
    for wt in worktrees(repo):
        if wt.main or not wt.path.exists():
            continue
        if not is_merged(repo, wt, base) or dirty_count(wt) != 0:
            continue
        print(f"{wt.path}  [{wt.branch or wt.head[:10]}]")
        code = remove(repo, wt.path, base=base, dry_run=not apply, max_depth=max_depth)
        worst = max(worst, code)
    if not apply:
        print("dry run; pass --apply to remove")
    return worst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", type=Path, default=ROOT, help="repository (default: this one)")
    ap.add_argument("--base", default="master", help="branch 'merged' is measured against")
    ap.add_argument("--depth", type=int, default=DEFAULT_DEPTH, help="link scan depth")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    rm = sub.add_parser("remove")
    rm.add_argument("path", type=Path)
    rm.add_argument("--force-dirty", action="store_true")
    rm.add_argument("--force-unmerged", action="store_true")
    rm.add_argument("--dry-run", action="store_true")
    pr = sub.add_parser("prune-merged")
    pr.add_argument("--apply", action="store_true")
    args = ap.parse_args(argv)

    repo = args.repo.resolve()
    if args.cmd == "list":
        return cmd_list(repo, args.base, args.depth)
    if args.cmd == "remove":
        return remove(
            repo,
            args.path.resolve(),
            base=args.base,
            force_dirty=args.force_dirty,
            force_unmerged=args.force_unmerged,
            dry_run=args.dry_run,
            max_depth=args.depth,
        )
    return cmd_prune(repo, args.base, args.apply, args.depth)


if __name__ == "__main__":
    sys.exit(main())
