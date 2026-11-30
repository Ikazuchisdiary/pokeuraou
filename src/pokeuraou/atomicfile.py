"""Whole-file writes that a reader never sees half done.

The bytes go to a temporary file beside the target and are moved over it with `os.replace`,
which is atomic on one volume. On Windows the move fails with `PermissionError` while another
process holds the target open (a reader polling `sprt.json`, an editor, an indexer), so it is
retried briefly before giving up.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

#: Attempts and the pause between them for a move Windows refused.
REPLACE_ATTEMPTS = 20
REPLACE_PAUSE = 0.05


def replace_atomic(src: Path | str, dst: Path | str, *, attempts: int = REPLACE_ATTEMPTS,
                   pause: float = REPLACE_PAUSE) -> None:
    """`os.replace(src, dst)`, retried while Windows refuses it with `PermissionError`."""
    for attempt in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(pause)


def write_bytes_atomic(path: Path, data: bytes, *, attempts: int = REPLACE_ATTEMPTS,
                       pause: float = REPLACE_PAUSE) -> None:
    """Writes `data` to `path` via a temporary file and `os.replace`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_bytes(data)
    try:
        replace_atomic(temporary, path, attempts=attempts, pause=pause)
    finally:
        with contextlib.suppress(FileNotFoundError):
            temporary.unlink()


def json_bytes(data: Any, *, indent: int | None = 1) -> bytes:  # noqa: ANN401 - any JSON value
    """`data` as UTF-8 JSON with LF line endings and a final newline."""
    return (json.dumps(data, indent=indent, ensure_ascii=False) + "\n").encode("utf-8")


def write_json_atomic(path: Path, data: Any, *, indent: int | None = 1) -> None:  # noqa: ANN401
    write_bytes_atomic(path, json_bytes(data, indent=indent))


__all__ = ["json_bytes", "replace_atomic", "write_bytes_atomic", "write_json_atomic"]
