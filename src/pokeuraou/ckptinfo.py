"""What a saved model file is, read without torch and without running its pickle's code.

A `.pt` written by `torch.save` is a zip holding ``<name>/data.pkl``. `read_skeleton` reads
that pickle with an unpickler whose every global is an inert stub and whose tensors are
placeholders, so it imports nothing and executes nothing the file names; what comes back
is the top-level dict with its plain values (strings, numbers, nested dicts) intact.

`checkpoint_kind` tells the three shipped kinds apart by the keys their writers set:

* ``vpq``: ``kind == "vpq"`` (`vpq.save_vpq`);
* ``value``: ``weights`` + ``format_id`` + ``vocab_fingerprint`` (`value.save_model`);
* ``q``: ``state`` + ``widths`` + ``vocab_fingerprint`` and no ``kind`` (`tools/q_train.py`).
"""

from __future__ import annotations

import io
import pickle
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

#: Cap on uncompressed `data.pkl` size read from a zip checkpoint (zip-bomb guard).
MAX_PICKLE_BYTES = 64 * 1024 * 1024
_MAX_PLAIN_DEPTH = 64


class CheckpointError(ValueError):
    """The file is not a readable model checkpoint."""


class _Stub:
    """Stands in for any global or tensor; accepts whatever the pickle does to it."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        self._name = ""

    def __call__(self, *args: Any, **kwargs: Any) -> _Stub:  # noqa: ANN401
        return _Stub()

    def __setstate__(self, state: Any) -> None:  # noqa: ANN401
        return None

    def __setitem__(self, key: Any, value: Any) -> None:  # noqa: ANN401
        return None

    def append(self, value: Any) -> None:  # noqa: ANN401
        return None

    def extend(self, values: Any) -> None:  # noqa: ANN401
        return None

    def __repr__(self) -> str:
        return f"<stub {self._name}>"


def _stub_class(name: str) -> type:
    return type(f"Stub_{name.replace('.', '_')}", (_Stub,), {})


class _SkeletonUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:  # noqa: ANN401
        return _stub_class(f"{module}.{name}")

    def persistent_load(self, pid: Any) -> Any:  # noqa: ANN401
        return _Stub()


def read_skeleton(path: str | Path) -> dict[str, Any]:
    """The top-level dict of a torch zip checkpoint, with tensors and objects stubbed."""
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"no such file: {path}")
    if not zipfile.is_zipfile(path):
        raise CheckpointError(f"{path}: not a torch zip checkpoint")
    try:
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
            if not names:
                raise CheckpointError(f"{path}: no data.pkl in the archive")
            target = sorted(names, key=len)[0]
            info = archive.getinfo(target)
            if info.file_size > MAX_PICKLE_BYTES:
                raise CheckpointError(
                    f"{path}: {target} exceeds {MAX_PICKLE_BYTES} bytes ({info.file_size})"
                )
            with archive.open(target) as stream:
                raw = stream.read(MAX_PICKLE_BYTES + 1)
            if len(raw) > MAX_PICKLE_BYTES:
                raise CheckpointError(f"{path}: {target} exceeds {MAX_PICKLE_BYTES} bytes")
    except CheckpointError:
        raise
    except (zipfile.BadZipFile, OSError, EOFError, ValueError, RuntimeError, zlib.error) as error:
        raise CheckpointError(f"{path}: unreadable zip checkpoint ({error!r})") from error
    try:
        blob = _SkeletonUnpickler(io.BytesIO(raw)).load()
    except Exception as error:  # noqa: BLE001 -- any malformed pickle is "not a checkpoint"
        raise CheckpointError(f"{path}: unreadable pickle ({error!r})") from error
    if not isinstance(blob, dict):
        raise CheckpointError(f"{path}: the checkpoint is not a dict")
    return blob


@dataclass(frozen=True)
class CheckpointInfo:
    path: str
    kind: str
    regulation: str | None
    vocab_fingerprint: str | None
    #: The architecture: the config dicts with plain values only.
    config: dict[str, Any] = field(default_factory=dict)


def _plain(value: Any, *, seen: set[int] | None = None, depth: int = 0) -> Any:  # noqa: ANN401
    if depth > _MAX_PLAIN_DEPTH:
        raise CheckpointError("checkpoint config is nested too deeply")
    if isinstance(value, dict):
        obj_id = id(value)
        seen = set() if seen is None else seen
        if obj_id in seen:
            raise CheckpointError("checkpoint config contains a cyclic reference")
        seen.add(obj_id)
        try:
            return {
                str(k): _plain(v, seen=seen, depth=depth + 1)
                for k, v in value.items()
                if not isinstance(v, _Stub)
            }
        finally:
            seen.discard(obj_id)
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        seen = set() if seen is None else seen
        if obj_id in seen:
            raise CheckpointError("checkpoint config contains a cyclic reference")
        seen.add(obj_id)
        try:
            return [
                _plain(v, seen=seen, depth=depth + 1)
                for v in value
                if not isinstance(v, _Stub)
            ]
        finally:
            seen.discard(obj_id)
    return value


def checkpoint_kind(blob: dict[str, Any]) -> str | None:
    """``"vpq"`` | ``"value"`` | ``"q"`` from the writer's keys, or None."""
    if blob.get("kind") == "vpq":
        return "vpq"
    if "kind" in blob:
        return None
    if {"weights", "format_id", "vocab_fingerprint"} <= blob.keys():
        return "value"
    if {"state", "widths", "vocab_fingerprint"} <= blob.keys():
        return "q"
    return None


def inspect_checkpoint(path: str | Path) -> CheckpointInfo:
    blob = read_skeleton(path)
    kind = checkpoint_kind(blob)
    if kind is None:
        keys = sorted(map(str, blob))[:12]
        raise CheckpointError(f"{path}: not a value, q or vpq checkpoint (keys {keys})")
    config: dict[str, Any] = {}
    for key in ("config", "value_config", "widths", "active_feature"):
        if key in blob:
            config[key] = _plain(blob[key])
    regulation = blob.get("regulation") or blob.get("format_id")
    fingerprint = blob.get("vocab_fingerprint")
    return CheckpointInfo(
        path=str(path),
        kind=kind,
        regulation=str(regulation) if isinstance(regulation, str) else None,
        vocab_fingerprint=str(fingerprint) if isinstance(fingerprint, str) else None,
        config=config,
    )


__all__ = ["CheckpointError", "CheckpointInfo", "checkpoint_kind", "inspect_checkpoint", "read_skeleton"]
