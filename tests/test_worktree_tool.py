"""tools/worktree.py removes links, never what they point at.

The failure this guards: `git worktree remove` on Windows recursing through an NTFS
junction to the main tree's `data/` and deleting it. Every test here puts a sentinel file
behind a link and checks it survives.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import worktree  # noqa: E402


def _make_dir_link(link: Path, target: Path) -> None:
    """A junction on Windows (no privilege needed), a symlink elsewhere."""
    if os.name == "nt":
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(target)],
            check=True,
            capture_output=True,
        )
    else:
        os.symlink(target, link, target_is_directory=True)


def _target(tmp_path: Path) -> tuple[Path, Path]:
    target = tmp_path / "target"
    (target / "sub").mkdir(parents=True)
    sentinel = target / "sub" / "sentinel.txt"
    sentinel.write_bytes(b"keep me\n")
    return target, sentinel


def test_unlink_removes_the_link_and_spares_the_target(tmp_path: Path) -> None:
    target, sentinel = _target(tmp_path)
    fake = tmp_path / "fake-worktree"
    (fake / "a" / "b").mkdir(parents=True)
    (fake / "a" / "plain.txt").write_bytes(b"x\n")
    top = fake / "data"
    deep = fake / "a" / "b" / "vendor"
    _make_dir_link(top, target)
    _make_dir_link(deep, target)

    assert worktree.is_link(top) and worktree.is_link(deep)
    assert not worktree.is_link(fake / "a")
    assert worktree.find_links(fake) == sorted([top, deep])

    unlinked = worktree.unlink_links(fake)

    assert sorted(unlinked) == sorted([top, deep])
    assert not os.path.lexists(top) and not os.path.lexists(deep)
    assert sentinel.read_bytes() == b"keep me\n"
    assert sorted(p.name for p in target.rglob("*")) == ["sentinel.txt", "sub"]
    assert (fake / "a" / "plain.txt").exists()


def test_scan_does_not_descend_into_a_link(tmp_path: Path) -> None:
    target, _ = _target(tmp_path)
    inner = tmp_path / "other"
    inner.mkdir()
    _make_dir_link(target / "nested-link", inner)  # a link inside the target
    fake = tmp_path / "wt"
    fake.mkdir()
    _make_dir_link(fake / "data", target)
    assert worktree.find_links(fake) == [fake / "data"]


def test_unlink_link_refuses_a_real_directory(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    (real / "f").write_bytes(b"1")
    with pytest.raises(ValueError):
        worktree.unlink_link(real)
    assert (real / "f").exists()


def test_depth_limit(tmp_path: Path) -> None:
    target, _ = _target(tmp_path)
    fake = tmp_path / "wt"
    deep = fake / "1" / "2" / "3" / "4"
    deep.mkdir(parents=True)
    _make_dir_link(deep / "link", target)  # depth 5
    assert worktree.find_links(fake, max_depth=4) == []
    assert worktree.find_links(fake, max_depth=5) == [deep / "link"]


# ------------------------------------------------------------- against a real repo

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="no git on PATH")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    main = tmp_path / "main"
    main.mkdir()
    _git(main, "init", "-q", "-b", "master")
    _git(main, "config", "user.email", "t@example.invalid")
    _git(main, "config", "user.name", "t")
    _git(main, "config", "commit.gpgsign", "false")
    (main / "a.txt").write_bytes(b"a\n")
    # As in this repository: `data/` does not match a link named `data`, so git lists the
    # link as untracked, and the tool must not count it as uncommitted work.
    (main / ".gitignore").write_bytes(b"data/\n")
    _git(main, "add", "a.txt", ".gitignore")
    _git(main, "commit", "-q", "-m", "init")
    return main


@needs_git
def test_remove_merged_worktree_keeps_link_target(repo: Path, tmp_path: Path) -> None:
    target, sentinel = _target(tmp_path)
    wt = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", "-b", "feature", str(wt))
    _make_dir_link(wt / "data", target)

    # Dry run changes nothing.
    assert worktree.remove(repo, wt, dry_run=True) == 0
    assert os.path.lexists(wt / "data") and wt.exists()

    assert worktree.remove(repo, wt) == 0
    assert not wt.exists()
    assert sentinel.read_bytes() == b"keep me\n"
    assert worktree.find_worktree(repo, wt) is None


@needs_git
def test_remove_refusals(repo: Path, tmp_path: Path) -> None:
    assert worktree.remove(repo, repo) == 2  # the main checkout
    assert worktree.remove(repo, tmp_path / "nowhere") == 2  # not a worktree

    wt = tmp_path / "wt"
    _git(repo, "worktree", "add", "-q", "-b", "feature", str(wt))
    (wt / "a.txt").write_bytes(b"changed\n")
    assert worktree.remove(repo, wt) == 1  # dirty
    _git(wt, "commit", "-q", "-am", "unmerged work")
    assert worktree.remove(repo, wt) == 1  # unmerged
    assert wt.exists()
    assert worktree.remove(repo, wt, force_unmerged=True) == 0
    assert not wt.exists()


@needs_git
def test_prune_merged(repo: Path, tmp_path: Path) -> None:
    target, sentinel = _target(tmp_path)
    merged = tmp_path / "merged"
    unmerged = tmp_path / "unmerged"
    _git(repo, "worktree", "add", "-q", "-b", "m", str(merged))
    _git(repo, "worktree", "add", "-q", "-b", "u", str(unmerged))
    _make_dir_link(merged / "data", target)
    (unmerged / "b.txt").write_bytes(b"b\n")
    _git(unmerged, "add", "b.txt")
    _git(unmerged, "commit", "-q", "-m", "b")

    assert worktree.cmd_prune(repo, "master", apply=False, max_depth=4) == 0
    assert merged.exists()
    assert worktree.cmd_prune(repo, "master", apply=True, max_depth=4) == 0
    assert not merged.exists() and unmerged.exists()
    assert sentinel.read_bytes() == b"keep me\n"
