"""The models and pools that ship, read from one file: `configs/shipped.json`.

Every tool that defaults to "the shipped leaf", "the shipped Q" or "the generation pool"
takes it from here, so a promotion (`tools/promote.py`) changes one file instead of a copy
in each tool. Model paths are relative to the repository root (`data/models/...`).

`gates` holds the SPRT each kind of model must pass to be promoted:
`(elo0, elo1, alpha, beta)` for `tools/match_queue.py --gate` and `tools/promote.py`.
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

from .atomicfile import json_bytes, write_bytes_atomic
from .regulation import repo_root

SHIPPED_PATH = repo_root() / "configs" / "shipped.json"

#: The keys a gate must carry, in `gate_params` order.
GATE_KEYS = ("elo0", "elo1", "alpha", "beta")


def load_shipped(path: Path | None = None) -> dict[str, Any]:
    """The shipped registry, checked for the keys every reader relies on."""
    data = json.loads(Path(path or SHIPPED_PATH).read_bytes().decode("utf-8"))
    _check(data)
    return data


def save_shipped(data: dict[str, Any], path: Path | None = None) -> None:
    """Writes the registry atomically, as LF bytes."""
    _check(data)
    write_bytes_atomic(Path(path or SHIPPED_PATH), json_bytes(data, indent=2))


def _check(data: dict[str, Any]) -> None:
    missing = [k for k in ("regulation", "value", "q", "pool", "expandedPool", "gates")
               if k not in data]
    if missing:
        raise ValueError(f"shipped registry lacks {missing}")
    if not isinstance(data["value"], list) or not data["value"]:
        raise ValueError("shipped 'value' must be a non-empty list of model paths")
    if not isinstance(data["q"], str) or not data["q"]:
        raise ValueError("shipped 'q' must be one model path")
    for name, gate in data["gates"].items():
        absent = [k for k in GATE_KEYS if k not in gate]
        if absent:
            raise ValueError(f"gate {name!r} lacks {absent}")
        if not float(gate["elo1"]) > float(gate["elo0"]):
            raise ValueError(f"gate {name!r}: elo1 must exceed elo0")
    regs = data.get("regulations")
    if regs is not None:
        if not isinstance(regs, dict):
            raise ValueError("shipped 'regulations' must be a mapping")
        for fmt, entry in regs.items():
            if not isinstance(entry, dict):
                raise ValueError(f"shipped regulations[{fmt!r}] must be a mapping")
            if "value" in entry and (not isinstance(entry["value"], list) or not entry["value"]):
                raise ValueError(f"shipped regulations[{fmt!r}]['value'] must be a non-empty list")
            if "vpq" in entry and (not isinstance(entry["vpq"], list) or not entry["vpq"]):
                raise ValueError(f"shipped regulations[{fmt!r}]['vpq'] must be a non-empty list")
            if "q" in entry and (not isinstance(entry["q"], str) or not entry["q"]):
                raise ValueError(f"shipped regulations[{fmt!r}]['q'] must be one model path")
            for key in ("pool", "expandedPool"):
                if key in entry and (not isinstance(entry[key], str) or not entry[key]):
                    raise ValueError(f"shipped regulations[{fmt!r}][{key!r}] must be a pool name")
    if "vpq" in data and (not isinstance(data["vpq"], list) or not data["vpq"]):
        raise ValueError("shipped 'vpq' must be a non-empty list of model paths")


#: The model kinds the registry names, and the shape each takes: an ensemble list or one path.
MODEL_KINDS: dict[str, type] = {"value": list, "vpq": list, "q": str}


def known_format_ids(data: dict[str, Any] | None = None) -> list[str]:
    """Every format id the registry or `configs/regulations/` knows, sorted."""
    data = _SHIPPED if data is None else data
    found = {str(data["regulation"]), *(data.get("regulations") or {})}
    found |= {p.stem for p in (repo_root() / "configs" / "regulations").glob("*.json")}
    return sorted(found)


def resolve_format_id(name: str, data: dict[str, Any] | None = None) -> str:
    """A format id from itself or a short alias (`regmd`, `md`, `M-D`, `reg-md`).

    An alias matches the known format ids ending in ``reg<letters>``; an unknown or
    ambiguous name raises `ValueError` rather than guessing."""
    known = known_format_ids(data)
    if name in known:
        return name
    norm = "".join(ch for ch in name.lower() if ch.isalnum())
    if not norm:
        raise ValueError(f"empty regulation name {name!r}")
    tail = norm if norm.startswith("reg") else f"reg{norm}"
    hits = [fid for fid in known if fid == norm or fid.endswith(tail)]
    if len(hits) != 1:
        why = "is ambiguous" if hits else "matches no known regulation"
        raise ValueError(f"regulation {name!r} {why}: {hits or known}")
    return hits[0]


def data_relative(path: str) -> str:
    """A shipped path (`data/models/x.pt`) relative to the data directory (`models/x.pt`),
    for tools that take the data directory as an argument."""
    parts = PurePosixPath(path).parts
    if not parts or parts[0] != "data":
        raise ValueError(f"{path} is not under data/")
    return str(PurePosixPath(*parts[1:]))


_SHIPPED = load_shipped()

REGULATION: str = _SHIPPED["regulation"]
DEFAULT_VALUE: tuple[str, ...] = tuple(_SHIPPED["value"])
DEFAULT_Q: str = _SHIPPED["q"]
DEFAULT_POOL: str = _SHIPPED["pool"]
EXPANDED_POOL: str = _SHIPPED["expandedPool"]
GATES: dict[str, dict[str, float]] = {
    name: {k: float(gate[k]) for k in GATE_KEYS} for name, gate in _SHIPPED["gates"].items()
}


def gate_params(name: str) -> tuple[float, float, float, float]:
    """`(elo0, elo1, alpha, beta)` of the adoption gate `name` (`value` or `q`)."""
    try:
        gate = GATES[name]
    except KeyError:
        raise KeyError(f"no gate {name!r}; known: {sorted(GATES)}") from None
    return gate["elo0"], gate["elo1"], gate["alpha"], gate["beta"]


def for_regulation(format_id: str, path: Path | None = None) -> dict[str, Any]:
    """Shipped models and pools for `format_id` (regulation override merged over defaults)."""
    data = _SHIPPED if path is None else load_shipped(path)
    base: dict[str, Any] = {
        "regulation": format_id,
        "value": list(data["value"]),
        "q": data["q"],
        "pool": data["pool"],
        "expandedPool": data["expandedPool"],
    }
    if "vpq" in data:
        base["vpq"] = list(data["vpq"])
    override = (data.get("regulations") or {}).get(format_id)
    if override:
        base.update(override)
        base["value"] = list(base["value"])
        if "vpq" in base:
            base["vpq"] = list(base["vpq"])
    return base


__all__ = [
    "DEFAULT_POOL",
    "DEFAULT_Q",
    "DEFAULT_VALUE",
    "EXPANDED_POOL",
    "GATES",
    "GATE_KEYS",
    "REGULATION",
    "SHIPPED_PATH",
    "data_relative",
    "for_regulation",
    "gate_params",
    "MODEL_KINDS",
    "known_format_ids",
    "load_shipped",
    "resolve_format_id",
    "save_shipped",
]
