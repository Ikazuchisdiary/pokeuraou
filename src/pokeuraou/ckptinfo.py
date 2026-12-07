"""What a saved model file is, read without torch and without running its pickle's code.

A `.pt` written by `torch.save` is a zip holding ``<name>/data.pkl``. `read_skeleton` reads
that pickle with an unpickler whose every global is an inert stub and whose tensors are
placeholders, so it imports nothing and executes nothing the file names; what comes back
is the top-level dict with its plain values (strings, numbers, nested dicts) intact.

`checkpoint_kind` tells the three shipped kinds apart by the keys their writers set:

* ``vpq``: ``kind == "vpq"`` (`vpq.save_vpq`);
* ``value``: ``weights`` + ``format_id`` + ``vocab_fingerprint`` (`value.save_model`);
* ``q``: ``state`` + ``widths`` + ``vocab_fingerprint`` and no ``kind`` (`tools/q_train.py`).

Since Phase E-2a every writer also sets ``blob["manifest"]`` (`build_manifest`, schema 1): the
kind, regulation, vocabulary, encoding revision, the column names each block reads, the full
config and the active-column name, in one shape for all three kinds. `manifest_of` returns it,
or synthesises the same shape from a legacy file's top-level keys (which the writers still set,
for `rust/src/rnet.rs` and older readers).
"""

from __future__ import annotations

import io
import pickle
import zipfile
import zlib
from collections.abc import Sequence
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
    #: `manifest_of` the file (stored, or synthesised for a legacy file).
    manifest: dict[str, Any] = field(default_factory=dict, compare=False)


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


MANIFEST_SCHEMA = 1
KINDS = ("value", "q", "vpq")
#: The blocks whose column names a manifest records, in `Encoder`'s names.
BLOCKS = ("mon", "side", "field")
#: Top-level keys a legacy file keeps its architecture under (`inspect_checkpoint`'s config).
_LEGACY_CONFIG_KEYS = ("config", "value_config", "widths")


def build_manifest(
    *,
    kind: str,
    regulation: str,
    vocab_fingerprint: str,
    vocab_sizes: dict[str, int] | None = None,
    encoding_revision: int | None = None,
    columns: dict[str, Sequence[str]] | None = None,
    config: dict[str, Any],
    active_feature: str | int | None = None,
) -> dict[str, Any]:
    """The schema-1 manifest every checkpoint writer stores as ``blob["manifest"]``.

    `config` holds the architecture dicts under the blob's own key names (``config``,
    ``value_config``, ``widths``), every field written (no default elided). `columns` maps
    each block the net reads to its column names in order; `active_feature` is the name of
    the per-Pokemon column that marks the active Pokemon (an int only when no names are known).
    """
    if kind not in KINDS:
        raise ValueError(f"manifest kind {kind!r} is not one of {KINDS}")
    cols = None
    if columns is not None:
        unknown = sorted(set(columns) - set(BLOCKS))
        if unknown:
            raise ValueError(f"manifest columns name unknown blocks {unknown}")
        cols = {k: [str(n) for n in v] for k, v in columns.items()}
    if isinstance(active_feature, str) and cols is not None and active_feature not in cols.get("mon", []):
        raise ValueError(f"active feature {active_feature!r} is not a per-Pokemon column")
    return {
        "schema": MANIFEST_SCHEMA,
        "kind": kind,
        "regulation": str(regulation),
        "encoding": {
            "vocab_fingerprint": str(vocab_fingerprint),
            "vocab_sizes": None if vocab_sizes is None else {str(k): int(v) for k, v in vocab_sizes.items()},
            "revision": None if encoding_revision is None else int(encoding_revision),
            "columns": cols,
        },
        "config": _plain(dict(config)),
        "active_feature": active_feature,
    }


def encoder_columns(encoder: Any, widths: dict[str, int]) -> dict[str, list[str]] | None:  # noqa: ANN401
    """The column names a net reading `widths` (the leading columns of each block) reads under
    `encoder`, or None when the encoder names fewer columns than a block's width."""
    out: dict[str, list[str]] = {}
    for block in BLOCKS:
        if block not in widths:
            continue
        names = list(getattr(encoder, f"{block}_names"))
        width = int(widths[block])
        if width > len(names):
            return None
        out[block] = names[:width]
    return out


def active_column(columns: dict[str, list[str]] | None, index: int) -> str | int:
    """The manifest's `active_feature`: the column name at `index`, or `index` without names."""
    mon = (columns or {}).get("mon")
    if mon is None or not 0 <= index < len(mon):
        return int(index)
    return mon[index]


def _check_manifest(manifest: Any, blob: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    if not isinstance(manifest, dict):
        raise CheckpointError("the checkpoint's manifest is not a dict")
    schema = manifest.get("schema")
    if type(schema) is not int or schema != MANIFEST_SCHEMA:
        raise CheckpointError(f"manifest schema {schema!r} is not {MANIFEST_SCHEMA}")
    missing = [k for k in ("kind", "regulation", "encoding", "config", "active_feature") if k not in manifest]
    if missing:
        raise CheckpointError(f"the manifest lacks {missing}")
    if manifest["kind"] not in KINDS:
        raise CheckpointError(f"manifest kind {manifest['kind']!r} is not one of {KINDS}")
    legacy = checkpoint_kind(blob)
    if legacy is not None and legacy != manifest["kind"]:
        raise CheckpointError(f"the manifest says {manifest['kind']!r} and the file's keys {legacy!r}")
    encoding = manifest["encoding"]
    if not isinstance(encoding, dict) or "vocab_fingerprint" not in encoding:
        raise CheckpointError("the manifest's encoding lacks vocab_fingerprint")
    if not isinstance(manifest["config"], dict):
        raise CheckpointError("the manifest's config is not a dict")
    out = _plain(manifest)
    out["encoding"] = {"vocab_sizes": None, "revision": None, "columns": None, **out["encoding"]}
    fp = out["encoding"]["vocab_fingerprint"]
    if fp is not None and not isinstance(fp, str):
        raise CheckpointError(f"manifest vocab_fingerprint must be str or None, got {type(fp).__name__}")
    top_fp = blob.get("vocab_fingerprint")
    if isinstance(fp, str) and isinstance(top_fp, str) and fp != top_fp:
        raise CheckpointError(f"manifest vocab_fingerprint {fp!r} disagrees with top-level {top_fp!r}")
    cols = out["encoding"]["columns"]
    if cols is not None:
        if not isinstance(cols, dict):
            raise CheckpointError("manifest encoding.columns must be a dict or None")
        for block, names in cols.items():
            if block not in BLOCKS:
                raise CheckpointError(f"manifest encoding.columns has unknown block {block!r}")
            if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
                raise CheckpointError(f"manifest encoding.columns[{block!r}] must be a list of str")
        top_widths = blob.get("widths")
        if (
            isinstance(top_widths, dict)
            and "mon" in top_widths
            and "mon" in cols
            and isinstance(top_widths["mon"], int)
            and not isinstance(top_widths["mon"], bool)
            and len(cols["mon"]) != top_widths["mon"]
        ):
            raise CheckpointError(
                f"manifest columns['mon'] has {len(cols['mon'])} entries, top-level widths['mon'] is "
                f"{top_widths['mon']}"
            )
    active = out["active_feature"]
    if active is not None:
        if isinstance(active, bool) or not isinstance(active, (int, str)):
            raise CheckpointError(f"manifest active_feature must be str, int or None, got {active!r}")
        if isinstance(active, str):
            mon_cols = (cols or {}).get("mon")
            if mon_cols is None or active not in mon_cols:
                raise CheckpointError(
                    f"manifest active_feature {active!r} is not in encoding.columns['mon']"
                )
    return out


def manifest_of(blob: dict[str, Any]) -> dict[str, Any]:
    """The checkpoint's schema-1 manifest: stored (validated), or synthesised in the same shape
    from a legacy Value / Q / VPQ file's top-level keys. CheckpointError when neither."""
    if "manifest" in blob:
        return _check_manifest(blob["manifest"], blob)
    kind = checkpoint_kind(blob)
    if kind is None:
        keys = sorted(map(str, blob))[:12]
        raise CheckpointError(f"not a value, q or vpq checkpoint (keys {keys})")
    regulation = blob.get("regulation") or blob.get("format_id")
    fingerprint = blob.get("vocab_fingerprint")
    sizes = blob.get("vocab_sizes")
    active = blob.get("active_feature")
    return {
        "schema": MANIFEST_SCHEMA,
        "kind": kind,
        "regulation": regulation if isinstance(regulation, str) else None,
        "encoding": {
            "vocab_fingerprint": fingerprint if isinstance(fingerprint, str) else None,
            "vocab_sizes": _plain(dict(sizes)) if isinstance(sizes, dict) else None,
            "revision": None,
            "columns": None,
        },
        "config": {k: _plain(blob[k]) for k in _LEGACY_CONFIG_KEYS if k in blob},
        "active_feature": (
            active if isinstance(active, (int, str)) and not isinstance(active, bool) else None
        ),
    }


def inspect_checkpoint(path: str | Path) -> CheckpointInfo:
    blob = read_skeleton(path)
    try:
        manifest = manifest_of(blob)
    except CheckpointError as error:
        raise CheckpointError(f"{path}: {error}") from error
    # Keep `info.config` consistent across legacy and schema-1 checkpoints for ensemble architecture
    # checks (`tools/promote.py`): prefer the canonical top-level keys when present, falling back to
    # `manifest["config"]` only for manifest-only files.
    top_config = {k: _plain(blob[k]) for k in (*_LEGACY_CONFIG_KEYS, "active_feature") if k in blob}
    if top_config:
        config = top_config
    else:
        config = dict(manifest["config"])
        if manifest["active_feature"] is not None:
            config["active_feature"] = manifest["active_feature"]
    regulation = manifest["regulation"]
    fingerprint = manifest["encoding"]["vocab_fingerprint"]
    return CheckpointInfo(
        path=str(path),
        kind=manifest["kind"],
        regulation=str(regulation) if isinstance(regulation, str) else None,
        vocab_fingerprint=str(fingerprint) if isinstance(fingerprint, str) else None,
        config=config,
        manifest=manifest,
    )


__all__ = [
    "MANIFEST_SCHEMA",
    "CheckpointError",
    "CheckpointInfo",
    "active_column",
    "build_manifest",
    "checkpoint_kind",
    "encoder_columns",
    "inspect_checkpoint",
    "manifest_of",
    "read_skeleton",
]
