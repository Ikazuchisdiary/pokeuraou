"""The models and pools that ship, read from one file: `configs/shipped.json`.

Every tool that defaults to "the shipped leaf", "the shipped Q" or "the generation pool"
takes it from here, so a promotion (`tools/promote.py`) changes one file instead of a copy
in each tool. Model paths are relative to the repository root (`data/models/...`).

Schema 2: every regulation is one entry under ``regulations[<format id>]`` with the same keys
(``value``, ``q``, ``pool``, ``expandedPool``; optional ``vpq``, ``inherits`` and
``spreadPools``), and
``defaultRegulation`` names the one a tool uses when it has no regulation of its own. There
is no top-level model: a regulation the registry does not list has no shipped models
(`for_regulation` raises) rather than silently taking another regulation's.

``inherits`` records provenance only: ``{"q": "<format id>"}`` says the entry's Q was taken
from that regulation (a vocabulary the entry's extends). The entry still names the file.

``spreadPools`` lists pools read only for their pasted spreads (SP and nature), as a
reference for a regulation whose own pools carry filled-in spreads (`spSource`): the CTS
prior's spreads (`rankedentry.spread_pool_names`).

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

#: The registry schema this module reads and writes.
SCHEMA = 2
#: The keys a gate must carry, in `gate_params` order.
GATE_KEYS = ("elo0", "elo1", "alpha", "beta")
#: The gates every registry carries, one per promotable model kind.
GATE_NAMES = ("value", "q", "vpq")
#: The keys every regulation entry carries, and the optional ones.
ENTRY_KEYS = ("value", "q", "pool", "expandedPool")
OPTIONAL_ENTRY_KEYS = ("vpq", "inherits", "notes", "spreadPools")
#: Schema 1's top-level model keys: refused, so a half-migrated file cannot load.
V1_TOP_LEVEL_KEYS = ("regulation", "value", "q", "vpq", "pool", "expandedPool")
#: Model kinds kept as an ensemble list; `q` is one path.
LIST_KINDS = ("value", "vpq")


def load_shipped(path: Path | None = None) -> dict[str, Any]:
    """The shipped registry, checked for the keys every reader relies on."""
    data = json.loads(Path(path or SHIPPED_PATH).read_bytes().decode("utf-8"))
    _check(data)
    return data


def save_shipped(data: dict[str, Any], path: Path | None = None) -> None:
    """Writes the registry atomically, as LF bytes."""
    _check(data)
    write_bytes_atomic(Path(path or SHIPPED_PATH), json_bytes(data, indent=2))


def _check_entry(fmt: str, entry: Any, regs: dict[str, Any]) -> None:  # noqa: ANN401
    where = f"shipped regulations[{fmt!r}]"
    if not isinstance(entry, dict):
        raise ValueError(f"{where} must be a mapping")
    missing = [k for k in ENTRY_KEYS if k not in entry]
    if missing:
        raise ValueError(f"{where} lacks {missing}")
    unknown = sorted(set(entry) - set(ENTRY_KEYS) - set(OPTIONAL_ENTRY_KEYS))
    if unknown:
        raise ValueError(f"{where} has unknown keys {unknown}")
    for kind in LIST_KINDS:
        if kind in entry and (not isinstance(entry[kind], list) or not entry[kind]
                              or not all(isinstance(p, str) and p for p in entry[kind])):
            raise ValueError(f"{where}[{kind!r}] must be a non-empty list of model paths")
    if not isinstance(entry["q"], str) or not entry["q"]:
        raise ValueError(f"{where}['q'] must be one model path")
    for key in ("pool", "expandedPool"):
        if not isinstance(entry[key], str) or not entry[key]:
            raise ValueError(f"{where}[{key!r}] must be a pool name")
    if "spreadPools" in entry:
        pools = entry["spreadPools"]
        if not isinstance(pools, list) or not all(isinstance(p, str) and p for p in pools):
            raise ValueError(f"{where}['spreadPools'] must be a list of pool names")
    if "inherits" in entry:
        inherits = entry["inherits"]
        if not isinstance(inherits, dict) or not inherits:
            raise ValueError(f"{where}['inherits'] must be a non-empty mapping (or absent)")
        for kind, source in inherits.items():
            if kind not in GATE_NAMES or kind not in entry:
                raise ValueError(f"{where}['inherits'] names {kind!r}, which the entry lacks")
            if not isinstance(source, str) or source == fmt or source not in regs:
                raise ValueError(f"{where}['inherits'][{kind!r}] must name another "
                                 f"regulation of the registry, not {source!r}")


def _check(data: Any) -> None:  # noqa: ANN401
    if not isinstance(data, dict):
        raise ValueError("shipped registry must be a mapping")
    if data.get("schema") != SCHEMA:
        raise ValueError(f"shipped registry schema is {data.get('schema')!r}, not {SCHEMA}")
    missing = [k for k in ("defaultRegulation", "gates", "regulations") if k not in data]
    if missing:
        raise ValueError(f"shipped registry lacks {missing}")
    stray = sorted(set(data) & set(V1_TOP_LEVEL_KEYS))
    if stray:
        raise ValueError(f"shipped registry has schema-1 top-level keys {stray} "
                         "(models live under regulations[<format id>])")
    gates = data["gates"]
    if not isinstance(gates, dict):
        raise ValueError("shipped 'gates' must be a mapping")
    absent = [g for g in GATE_NAMES if g not in gates]
    if absent:
        raise ValueError(f"shipped 'gates' lacks {absent}")
    for name, gate in gates.items():
        if not isinstance(gate, dict):
            raise ValueError(f"gate {name!r} must be a mapping")
        lacking = [k for k in GATE_KEYS if k not in gate]
        if lacking:
            raise ValueError(f"gate {name!r} lacks {lacking}")
        if not float(gate["elo1"]) > float(gate["elo0"]):
            raise ValueError(f"gate {name!r}: elo1 must exceed elo0")
    regs = data["regulations"]
    if not isinstance(regs, dict) or not regs:
        raise ValueError("shipped 'regulations' must be a non-empty mapping")
    for fmt, entry in regs.items():
        _check_entry(fmt, entry, regs)
    if data["defaultRegulation"] not in regs:
        raise ValueError(f"shipped defaultRegulation {data['defaultRegulation']!r} "
                         "is not one of its regulations")


def known_format_ids(data: dict[str, Any] | None = None) -> list[str]:
    """Every format id the registry or `configs/regulations/` knows, sorted."""
    data = _SHIPPED if data is None else data
    found = set(data["regulations"])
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


def _registry(registry: dict[str, Any] | Path | None) -> dict[str, Any]:
    if registry is None:
        return _SHIPPED
    if isinstance(registry, dict):
        return registry
    return load_shipped(Path(registry))


def default_regulation(registry: dict[str, Any] | Path | None = None) -> str:
    """The format id a tool uses when it has no regulation of its own."""
    return str(_registry(registry)["defaultRegulation"])


def has_regulation(format_id: str, registry: dict[str, Any] | Path | None = None) -> bool:
    """Whether the registry ships models for exactly `format_id` (no alias, no fallback)."""
    return format_id in _registry(registry)["regulations"]


class UnknownRegulation(KeyError, ValueError):
    """`for_regulation` was asked for a regulation the registry ships nothing for."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else ""


def for_regulation(format_id: str | None = None,
                   registry: dict[str, Any] | Path | None = None) -> dict[str, Any]:
    """The shipped models and pools of `format_id` (an id or an alias; None: the default).

    A regulation the registry does not list raises `UnknownRegulation` (a `KeyError` and a
    `ValueError`): it never falls back to
    another regulation's models. The result is a fresh copy, safe to change."""
    data = _registry(registry)
    regs = data["regulations"]
    if format_id is None:
        fmt = str(data["defaultRegulation"])
    elif format_id in regs:
        fmt = format_id
    else:
        try:
            fmt = resolve_format_id(format_id, data)
        except ValueError as error:
            raise UnknownRegulation(
                f"no shipped models for regulation {format_id!r}: {error}") from None
        if fmt not in regs:
            raise UnknownRegulation(f"no shipped models for regulation {fmt!r} "
                           f"(configs/shipped.json lists {sorted(regs)})")
    entry = json.loads(json.dumps(regs[fmt]))
    return {"regulation": fmt, **entry}


_SHIPPED = load_shipped()

GATES: dict[str, dict[str, float]] = {
    name: {k: float(gate[k]) for k in GATE_KEYS} for name, gate in _SHIPPED["gates"].items()
}


def gate_params(name: str) -> tuple[float, float, float, float]:
    """`(elo0, elo1, alpha, beta)` of the adoption gate `name` (`value`, `q` or `vpq`)."""
    try:
        gate = GATES[name]
    except KeyError:
        raise KeyError(f"no gate {name!r}; known: {sorted(GATES)}") from None
    return gate["elo0"], gate["elo1"], gate["alpha"], gate["beta"]


__all__ = [
    "ENTRY_KEYS",
    "GATES",
    "GATE_KEYS",
    "GATE_NAMES",
    "LIST_KINDS",
    "SCHEMA",
    "SHIPPED_PATH",
    "UnknownRegulation",
    "data_relative",
    "default_regulation",
    "for_regulation",
    "gate_params",
    "has_regulation",
    "known_format_ids",
    "load_shipped",
    "resolve_format_id",
    "save_shipped",
]
