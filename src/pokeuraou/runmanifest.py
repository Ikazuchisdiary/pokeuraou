"""Run manifests: what a generation or match run was started from, as `<out>/run.json`.

A manifest records the time, the git commit (and whether the tree was dirty), the command
line, the pool, the seed, the game count and every model file with its SHA-256. A resumed
run writes its own manifest; `compare_manifests` names what differs from the original, so
`tools/queue_restart.py merge` can refuse to fold games from another configuration.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .atomicfile import json_bytes, write_bytes_atomic

#: The manifest's file name inside a run directory.
MANIFEST = "run.json"

#: Bound at import so tests that monkeypatch `subprocess.Popen` / `subprocess.run` for a
#: driver's servers never see this module's git calls.
_POPEN = subprocess.Popen
_PIPE = subprocess.PIPE
_DEVNULL = subprocess.DEVNULL

ROOT = Path(__file__).resolve().parents[2]

#: Model roles compared between an original run and a resumed one.
MODEL_ROLES = ("value", "baseline", "q")


def file_sha256_or_none(path: str | Path) -> str | None:
    """SHA-256 hex digest of `path`, or None if it is not a readable file."""
    try:
        digest = hashlib.sha256()
        with Path(path).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def _git(root: Path, *args: str, timeout: float = 10.0) -> str | None:
    try:
        process = _POPEN(
            ["git", "-C", str(root), *args],
            stdout=_PIPE, stderr=_DEVNULL, stdin=_DEVNULL,
        )
    except Exception:  # noqa: BLE001 - git missing or unusable: no answer
        return None
    try:
        out, _ = process.communicate(timeout=timeout)
    except Exception:  # noqa: BLE001 - a hung git: no answer
        process.kill()
        process.communicate()
        return None
    if process.returncode != 0 or not isinstance(out, bytes):
        return None
    return out.decode("utf-8", errors="replace")


def git_info(root: Path | None = None) -> dict[str, Any]:
    """{"head": commit SHA or None, "dirty": bool or None (None: git gave no answer)}."""
    root = Path(root) if root is not None else ROOT
    head = _git(root, "rev-parse", "HEAD")
    status = _git(root, "status", "--porcelain", "--ignore-submodules=all")
    return {
        "head": (head.strip() or None) if head is not None else None,
        "dirty": bool(status.strip()) if status is not None else None,
    }


def _model(path: str | Path) -> dict[str, Any]:
    return {"path": str(path), "name": Path(path).name, "sha256": file_sha256_or_none(path)}


def build_manifest(  # noqa: PLR0913 - one keyword per recorded field
    kind: str,
    argv: Sequence[str],
    *,
    pool: str | None = None,
    seed: int | None = None,
    games: int | None = None,
    value_models: Sequence[str | Path] = (),
    baseline_models: Sequence[str | Path] = (),
    q_models: dict[str, str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The manifest of a run starting now."""
    return {
        "kind": kind,
        "createdAt": _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds"),
        "git": git_info(),
        "argv": [str(a) for a in argv],
        "pool": pool,
        "seed": seed,
        "games": games,
        "models": {
            "value": [_model(p) for p in value_models],
            "baseline": [_model(p) for p in baseline_models],
            "q": [{"arm": arm, **_model(p)} for arm, p in sorted((q_models or {}).items())],
        },
        "extra": dict(extra or {}),
    }


def write_manifest(out_dir: Path, manifest: dict[str, Any]) -> Path:
    """Writes `manifest` to `out_dir/run.json` atomically (UTF-8, LF); the path."""
    path = Path(out_dir) / MANIFEST
    write_bytes_atomic(path, json_bytes(manifest))
    return path


def _digests(manifest: dict[str, Any], role: str) -> dict[str, str | None]:
    entries = (manifest.get("models") or {}).get(role) or []
    if role == "q":
        return {str(e.get("arm")): e.get("sha256") for e in entries}
    return {str(i): e.get("sha256") for i, e in enumerate(entries)}


def compare_manifests(base: dict[str, Any], other: dict[str, Any]) -> list[str]:
    """Why `other` (a resumed run) is not the same configuration as `base`; empty if none.

    Compared: pool, seed, and each model's SHA-256 by role (value / baseline by position,
    q by arm, and a Q arm on one side only). A field or digest that is null or absent on
    either side is not compared.
    """
    reasons: list[str] = []
    for key in ("pool", "seed"):
        a, b = base.get(key), other.get(key)
        if a is not None and b is not None and a != b:
            reasons.append(f"{key}: {a!r} != {b!r}")
    for role in MODEL_ROLES:
        a, b = _digests(base, role), _digests(other, role)
        if role != "q" and a and b and len(a) != len(b):
            reasons.append(f"{role} models: {len(a)} != {len(b)} files")
            continue
        for slot in sorted(set(a) & set(b)):
            if a[slot] is not None and b[slot] is not None and a[slot] != b[slot]:
                reasons.append(f"{role} model {slot}: sha256 {a[slot][:12]} != {b[slot][:12]}")
        if role == "q" and "models" in base and "models" in other:
            for slot in sorted(set(a) ^ set(b)):
                side = "original" if slot in a else "resumed"
                reasons.append(f"q arm {slot!r} only in the {side} run")
    return reasons


__all__ = [
    "MANIFEST",
    "build_manifest",
    "compare_manifests",
    "file_sha256_or_none",
    "git_info",
    "write_manifest",
]
