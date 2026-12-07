"""The VPQ policy views as one memory-mappable file (`.vpqp`, Phase D-1).

`tools/encode_sm_policy.py` writes the views of M-SM self-play as a compressed `.npz`: every
member is inflated whole on load. `pokeuraou-engine encode-games --policy-out` (driven by
`tools/encode_vpq.py`) writes the same arrays, value for value and dtype for dtype, into one
uncompressed file that `numpy.memmap` reads without a copy:

* the 8 bytes ``PKVPQPOL``, a little-endian u64 header length, the header (UTF-8 JSON);
* the data, from the header's end rounded up to 64 bytes; each array starts on a 64-byte
  boundary counted from there.

The header holds ``format`` ("pokeuraou-vpq-policy"), ``version``, ``arrays`` (each one's
``name``, ``dtype``, ``shape``, ``offset`` from the data start and ``bytes``) and ``meta``
(``encoding_revision``, ``vocab_fingerprint``, ``format_id``, ``properties``, the counts
`encode_sm_policy.py` puts in its ``meta_json``). Besides the `.npz`'s members it carries
``value_row``: each view's row in the value dataset written in the same pass.

`read` hands back the arrays in the `.npz`'s names (``encoding_revision``,
``vocab_fingerprint``, ``properties`` and ``meta_json`` as 0-d arrays, as `np.load` gives
them), so a reader of either format reads them alike. `write` writes the format from arrays
(conversion of an old `.npz`, and the tests).
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import numpy as np

MAGIC = b"PKVPQPOL"
FORMAT = "pokeuraou-vpq-policy"
VERSION = 1
SUFFIX = ".vpqp"
_ALIGN = 64

#: The `.npz`'s 0-d members, kept in the header's ``meta`` here.
SCALARS = ("encoding_revision", "vocab_fingerprint", "properties")


def _align(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


def is_policy_file(path: str | Path) -> bool:
    """True when `path` starts with the format's magic."""
    try:
        with Path(path).open("rb") as handle:
            return handle.read(len(MAGIC)) == MAGIC
    except OSError:
        return False


def read_header(path: str | Path) -> tuple[dict[str, Any], int]:
    """(the header, the data start's byte offset)."""
    with Path(path).open("rb") as handle:
        prefix = handle.read(16)
        if len(prefix) != 16 or prefix[:8] != MAGIC:
            raise ValueError(f"{path} is not a {FORMAT} file")
        (length,) = struct.unpack("<Q", prefix[8:])
        header = json.loads(handle.read(length).decode("utf-8"))
    if header.get("format") != FORMAT:
        raise ValueError(f"{path}: format {header.get('format')!r}, not {FORMAT}")
    if int(header.get("version", -1)) != VERSION:
        raise ValueError(f"{path}: version {header.get('version')}, this reads {VERSION}")
    return header, _align(16 + length)


#: Expected little-endian dtypes for known policy-file columns.
EXPECTED_DTYPES: dict[str, str] = {
    "species": "<i8",
    "ability": "<i8",
    "item": "<i8",
    "moves": "<i8",
    "mon": "<f4",
    "mask": "<f4",
    "side": "<f4",
    "field": "<f4",
    "acts0": "<i2",
    "acts1": "<i2",
    "feats0": "<f4",
    "feats1": "<f4",
    "n0": "<i4",
    "n1": "<i4",
    "x": "<f8",
    "y": "<f8",
    "r0": "<f8",
    "r1": "<f8",
    "v0": "<f8",
    "v1": "<f8",
    "game_id": "<i8",
    "value_row": "<i8",
    "turn": "<i2",
    "shared": "|b1",
}


def read(path: str | Path, *, mmap: bool = True) -> dict[str, Any]:
    """The arrays of `path` under the `.npz`'s names: read-only memory maps (`mmap`) or
    arrays in memory; the header's ``meta`` as ``meta_json`` (a 0-d str array) and the
    scalars it names as 0-d arrays. On Windows, a mapped file holds an open handle and cannot
    be overwritten in place while the returned memmaps are alive."""
    import os

    target = Path(path)
    file_size = target.stat().st_size
    header, start = read_header(target)
    if start > file_size:
        raise ValueError(f"{path}: header ends at {start} past file size {file_size}")
    out: dict[str, Any] = {}
    spans: list[tuple[int, int, str]] = []
    raw = None if mmap else target.read_bytes()
    for entry in header["arrays"]:
        name = str(entry["name"])
        dtype = np.dtype(entry["dtype"])
        if name in EXPECTED_DTYPES and dtype != np.dtype(EXPECTED_DTYPES[name]):
            want = EXPECTED_DTYPES[name]
            raise ValueError(f"{path}: array {name!r} has dtype {dtype.str}, expected {want}")
        shape = tuple(int(n) for n in entry["shape"])
        if any(n < 0 for n in shape):
            raise ValueError(f"{path}: array {name!r} has negative shape {shape}")
        rel_offset = int(entry["offset"])
        if rel_offset < 0 or rel_offset % _ALIGN != 0:
            raise ValueError(f"{path}: array {name!r} offset {rel_offset} is not {_ALIGN}-byte aligned")
        count = int(np.prod(shape, dtype=np.int64))
        expected_bytes = count * dtype.itemsize
        if "bytes" in entry and int(entry["bytes"]) != expected_bytes:
            raise ValueError(
                f"{path}: array {name!r} bytes {entry['bytes']} != {expected_bytes} "
                f"for shape {shape} {dtype.str}"
            )
        offset = start + rel_offset
        end = offset + expected_bytes
        if end > file_size:
            raise ValueError(f"{path}: array {name!r} [{offset}, {end}) exceeds file size {file_size}")
        if expected_bytes > 0:
            spans.append((offset, end, name))
        if count == 0:
            out[name] = np.zeros(shape, dtype=dtype)
        elif mmap:
            out[name] = np.memmap(target, dtype=dtype, mode="r", offset=offset, shape=shape)
        else:
            assert raw is not None
            out[name] = np.frombuffer(raw, dtype=dtype, count=count, offset=offset).reshape(shape)
    spans.sort()
    for (_s0, e0, n0), (s1, _e1, n1) in zip(spans, spans[1:], strict=False):
        if s1 < e0:
            raise ValueError(f"{path}: arrays {n0!r} and {n1!r} overlap ({e0} > {s1})")
    meta = dict(header["meta"])
    for key in SCALARS:
        if key in meta:
            out[key] = np.asarray(meta[key])
    out["meta_json"] = np.asarray(json.dumps(meta))
    del os
    return out


def write(path: str | Path, arrays: dict[str, np.ndarray], meta: dict[str, Any]) -> None:
    """Write `arrays` (in their order) and `meta` as a policy file, through a temporary name."""
    import os

    listed = []
    offset = 0
    prepared = []
    for name, value in arrays.items():
        array = np.ascontiguousarray(value)
        dtype = array.dtype.newbyteorder("<") if array.dtype.byteorder == ">" else array.dtype
        array = array.astype(dtype, copy=False)
        offset = _align(offset)
        listed.append(
            {
                "name": name,
                "dtype": dtype.str,
                "shape": list(array.shape),
                "offset": offset,
                "bytes": array.nbytes,
            }
        )
        prepared.append((offset, array))
        offset += array.nbytes
    text = json.dumps(
        {"format": FORMAT, "version": VERSION, "arrays": listed, "meta": meta}, separators=(",", ":")
    ).encode("utf-8")
    start = _align(16 + len(text))
    target = Path(path)
    tmp = target.with_name(target.name + ".tmp")
    try:
        with tmp.open("wb") as handle:
            handle.write(MAGIC + struct.pack("<Q", len(text)) + text)
            handle.write(b"\0" * (start - 16 - len(text)))
            at = 0
            for where, array in prepared:
                handle.write(b"\0" * (where - at))
                handle.write(array.tobytes())
                at = where + array.nbytes
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def from_npz(npz: str | Path, out: str | Path) -> None:
    """Convert `encode_sm_policy.py`'s `.npz` to this format (no ``value_row``: it has none)."""
    with np.load(npz, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    meta = json.loads(str(data.pop("meta_json"))) if "meta_json" in data else {}
    meta["encoding_revision"] = int(data.pop("encoding_revision"))
    meta["vocab_fingerprint"] = str(data.pop("vocab_fingerprint"))
    meta["properties"] = bool(data.pop("properties"))
    write(out, data, meta)
