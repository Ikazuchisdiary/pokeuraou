"""A wide training pool from every real tournament sheet, split so that no team leaks.

`tools/wide_pool.py` reads all of a regulation's cached field sheets (the ~1,000 Limitless
Reg M-D entries) instead of one representative per six-species group, and needs three
things this module holds as pure functions over pool entries (the roster member shape):

**Fingerprints.** A team's *sheet key* is its sorted members as a sheet shows them
(species, ability, item, nature, the set of moves); SP is left out because a sheet carries
none and the pool fills it by rule. `sheet_distance` counts what differs between two teams
of the same six species: one per differing ability, item or nature, plus the moves swapped
per member. Teams of different sixes are never near.

**Dedup and disjointness.** `cluster` joins teams at distance ``<= near`` (single linkage
inside each six-species bucket), so two teams in different clusters are always more than
``near`` apart -- a train / holdout split by cluster is then leak-free at that distance,
which a greedy "first representative" clustering does not guarantee. With
``on="species"`` the unit is the six-species core instead: an excluded or held-out six is
absent from training whatever its sets.

**Structured perturbation.** `perturb_team` changes one member of a real team in one
plausible way, sampled from a `rankedentry.FieldPrior` of the training sheets only: a
nature/spread archetype (`FieldPrior.spread_archetypes`), an item that member's species
holds in the field (Item Clause and the team's mega-stone count kept), or one move swapped
for one its species uses. Abilities never change, and an item or move comes only from the
training sheets, so the engine's per-Pokemon gate (`check_position_supported`: abilities
and items) accepts a variant whenever it accepts the training pool.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .regulation import STAT_IDS, Regulation, to_id

MemberKey = tuple[str, str, str, str, tuple[str, ...]]
DISJOINT_ON = ("sets", "species")
PERTURB_KINDS = ("spread", "item", "move")


# ---------------------------------------------------------------------------------------
# Fingerprints and distance


def member_key(member: dict[str, Any]) -> MemberKey:
    return (
        to_id(str(member["species"])),
        to_id(str(member.get("ability") or "")),
        to_id(str(member.get("item") or "")),
        str(member.get("nature") or ""),
        tuple(sorted(to_id(str(m)) for m in member.get("moves") or ())),
    )


def sheet_key(team: Sequence[dict[str, Any]]) -> tuple[MemberKey, ...]:
    """The team as its sheet shows it, order-free; SP is not part of it."""
    return tuple(sorted(member_key(m) for m in team))


def six_key(team: Sequence[dict[str, Any]]) -> tuple[str, ...]:
    return tuple(sorted(to_id(str(m["species"])) for m in team))


def _digest(value: Any) -> str:  # noqa: ANN401
    blob = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def sheet_fingerprint(team: Sequence[dict[str, Any]]) -> str:
    return _digest([list(k[:4]) + [list(k[4])] for k in sheet_key(team)])


def team_fingerprint(team: Sequence[dict[str, Any]]) -> str:
    """The sheet key with each member's spread: what tells two pool teams apart."""
    rows = sorted(
        [*member_key(m)[:4], list(member_key(m)[4]), [int((m.get("sp") or {}).get(s, 0)) for s in STAT_IDS]]
        for m in team
    )
    return _digest(rows)


def disjoint_key(team: Sequence[dict[str, Any]], on: str) -> str:
    if on == "species":
        return ",".join(six_key(team))
    if on == "sets":
        return sheet_fingerprint(team)
    raise ValueError(f"disjoint on {on!r}; expected one of {DISJOINT_ON}")


def sheet_distance(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]]) -> int | None:
    """Fields that differ between two teams of one six (None for different sixes)."""
    ka = {k[0]: k for k in (member_key(m) for m in a)}
    kb = {k[0]: k for k in (member_key(m) for m in b)}
    if set(ka) != set(kb) or len(ka) != len(a) or len(kb) != len(b):
        return None
    total = 0
    for species, x in ka.items():
        y = kb[species]
        total += int(x[1] != y[1]) + int(x[2] != y[2]) + int(x[3] != y[3])
        mx, my = set(x[4]), set(y[4])
        total += max(len(mx - my), len(my - mx))
    return total


class TeamIndex:
    """Teams by six species, for "is this team within ``near`` of any of them"."""

    def __init__(
        self, teams: Iterable[Sequence[dict[str, Any]]] = (), *, on: str = "sets", near: int = 0
    ) -> None:
        if on not in DISJOINT_ON:
            raise ValueError(f"disjoint on {on!r}; expected one of {DISJOINT_ON}")
        self.on = on
        self.near = near
        self.by_six: dict[tuple[str, ...], list[Sequence[dict[str, Any]]]] = {}
        for team in teams:
            self.add(team)

    def add(self, team: Sequence[dict[str, Any]]) -> None:
        self.by_six.setdefault(six_key(team), []).append(team)

    def __len__(self) -> int:
        return sum(len(v) for v in self.by_six.values())

    def hits(self, team: Sequence[dict[str, Any]]) -> bool:
        found = self.by_six.get(six_key(team))
        if not found:
            return False
        if self.on == "species":
            return True
        for other in found:
            d = sheet_distance(team, other)
            if d is not None and d <= self.near:
                return True
        return False


# ---------------------------------------------------------------------------------------
# Dedup and split


def cluster(teams: Sequence[Sequence[dict[str, Any]]], near: int) -> list[list[int]]:
    """Indices of ``teams`` joined at distance ``<= near`` (single linkage per six).

    Each cluster lists its indices ascending and clusters come in order of their first
    index, so with ``teams`` sorted best first, ``cluster[0]`` is the representative."""
    parent = list(range(len(teams)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    buckets: dict[tuple[str, ...], list[int]] = {}
    for i, team in enumerate(teams):
        buckets.setdefault(six_key(team), []).append(i)
    for members in buckets.values():
        for x, i in enumerate(members):
            for j in members[x + 1 :]:
                d = sheet_distance(teams[i], teams[j])
                if d is not None and d <= near:
                    a, b = find(i), find(j)
                    if a != b:
                        parent[max(a, b)] = min(a, b)
    groups: dict[int, list[int]] = {}
    for i in range(len(teams)):
        groups.setdefault(find(i), []).append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def split_rank(key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:holdout:{key}".encode()).hexdigest()


def holdout_keys(keys: Iterable[str], fraction: float, seed: int) -> set[str]:
    """``round(fraction * n)`` of the distinct keys, chosen by a seeded hash (so the choice
    of a key does not depend on which other keys exist, only the count does)."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"holdout fraction {fraction} outside [0, 1)")
    distinct = sorted(set(keys))
    n = round(fraction * len(distinct))
    return set(sorted(distinct, key=lambda k: split_rank(k, seed))[:n])


def split_key(cluster_teams: Sequence[Sequence[dict[str, Any]]], on: str) -> str:
    """A cluster's unit of the split: its six under ``species``, its first team's sheet
    fingerprint under ``sets`` (clusters are already disjoint there)."""
    return disjoint_key(cluster_teams[0], on)


def check_disjoint(
    train: Sequence[Sequence[dict[str, Any]]],
    others: Sequence[Sequence[dict[str, Any]]],
    *,
    on: str,
    near: int,
) -> dict[str, Any]:
    """How the train teams touch ``others``: shared sheet fingerprints, shared sixes, and
    pairs within ``near`` of each other. All three are 0 for a leak-free split (the shared
    sixes only under ``on="species"``)."""
    index = TeamIndex(others, on="sets", near=near)
    fps = {sheet_fingerprint(t) for t in others}
    sixes = {six_key(t) for t in others}
    exact = sum(1 for t in train if sheet_fingerprint(t) in fps)
    six = sum(1 for t in train if six_key(t) in sixes)
    close = sum(1 for t in train if index.hits(t))
    return {
        "exact": exact,
        "sameSix": six,
        "withinNear": close,
        "leaks": exact + close + (six if on == "species" else 0),
    }


# ---------------------------------------------------------------------------------------
# Perturbation


@dataclass
class PerturbStats:
    teams: int = 0
    tried: int = 0
    produced: int = 0
    attempts: int = 0
    valid: int = 0
    rejected: Counter[str] = field(default_factory=Counter)
    kinds: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict[str, Any]:
        return {
            "teams": self.teams,
            "tried": self.tried,
            "produced": self.produced,
            "attempts": self.attempts,
            "valid": self.valid,
            "validRate": round(self.valid / self.attempts, 4) if self.attempts else None,
            "producedRate": round(self.produced / self.tried, 4) if self.tried else None,
            "rejected": dict(self.rejected),
            "kinds": dict(self.kinds),
        }


def team_rng(seed: int, team_id: str, salt: str = "perturb") -> random.Random:
    digest = hashlib.sha256(f"{seed}:{salt}:{team_id}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _weighted(rng: random.Random, table: dict[Any, float]) -> Any:  # noqa: ANN401
    keys = sorted((k for k, w in table.items() if w > 0), key=str)
    if not keys:
        return None
    return rng.choices(keys, weights=[table[k] for k in keys], k=1)[0]


def _sp_dict(sp: dict[str, int]) -> dict[str, int]:
    return {s: int(sp[s]) for s in STAT_IDS if int(sp.get(s, 0))}


def mega_count(reg: Regulation, team: Sequence[dict[str, Any]]) -> int:
    return sum(
        1 for m in team if reg.mega_target(to_id(str(m["species"])), to_id(str(m.get("item") or "")) or None)
    )


def _change(
    reg: Regulation,
    prior: Any,
    team: list[dict[str, Any]],
    index: int,
    kind: str,  # noqa: ANN401
    rng: random.Random,
    pool_items: set[str],
    excluded_moves: set[str],
    mega_cap: int,
) -> str | None:
    """Changes ``team[index]`` in place by ``kind``; returns what changed, or None."""
    member = team[index]
    species = to_id(str(member["species"]))
    field_members = prior.members.get(species) or ()
    if kind == "item":
        others = {to_id(str(m.get("item") or "")) for i, m in enumerate(team) if i != index}
        current = to_id(str(member.get("item") or ""))
        table = Counter(m.item for m in field_members if m.item)
        options: dict[str, float] = {}
        for item, n in table.items():
            if item == current or item in others or item not in pool_items:
                continue
            trial = [*team[:index], {**member, "item": item}, *team[index + 1 :]]
            if mega_count(reg, trial) > mega_cap:
                continue
            options[item] = float(n)
        pick = _weighted(rng, options)
        if pick is None:
            return None
        member["item"] = pick
        return f"item {current or '-'} -> {pick}"
    if kind == "move":
        current = [to_id(str(m)) for m in member["moves"]]
        table = Counter(mv for m in field_members for mv in m.moves)
        options = {mv: float(n) for mv, n in table.items() if mv not in current and mv not in excluded_moves}
        pick = _weighted(rng, options)
        if pick is None or not current:
            return None
        drop = rng.randrange(len(current))
        old = current[drop]
        moves = list(member["moves"])
        moves[drop] = pick
        member["moves"] = moves
        return f"move {old} -> {pick}"
    if kind == "spread":
        natures = Counter(m.nature for m in field_members)
        if not natures:
            return None
        current_sp = _sp_dict(member.get("sp") or {})
        options_sp: dict[tuple[str, str, tuple[int, ...]], float] = {}
        total = sum(natures.values())
        for nature, n in natures.items():
            for arch in prior.spread_archetypes(species, nature):
                sp = _sp_dict(arch.sp)
                if nature == member.get("nature") and sp == current_sp:
                    continue
                key = (nature, arch.label, tuple(sp.get(s, 0) for s in STAT_IDS))
                options_sp[key] = options_sp.get(key, 0.0) + (n / total) * arch.weight
        pick = _weighted(rng, options_sp)
        if pick is None:
            return None
        nature, label, values = pick
        old = f"{member.get('nature')} {current_sp}"
        member["nature"] = nature
        member["sp"] = _sp_dict(dict(zip(STAT_IDS, values, strict=True)))
        member["spSource"] = f"perturb-{label}"
        return f"spread {old} -> {nature} {member['sp']} ({label})"
    raise ValueError(f"unknown perturbation {kind!r}; expected one of {PERTURB_KINDS}")


def entry_id(team: Sequence[dict[str, Any]], prefix: str) -> str:
    blob = json.dumps(
        [{k: v for k, v in m.items() if k != "spSource"} for m in team], sort_keys=True, ensure_ascii=False
    ).encode("utf-8")
    return prefix + hashlib.sha256(blob).hexdigest()[:15]


def perturb_team(
    entry: dict[str, Any],
    reg: Regulation,
    prior: Any,  # noqa: ANN401 -- rankedentry.FieldPrior (members, spread_archetypes)
    *,
    seed: int,
    kinds: Sequence[str] = PERTURB_KINDS,
    pool_items: set[str],
    excluded_moves: set[str] = frozenset(),
    validate: Any = None,  # noqa: ANN401 -- callable(entry) -> reason | None
    stats: PerturbStats | None = None,
    max_attempts: int = 12,
) -> dict[str, Any] | None:
    """One valid variant of ``entry`` (one member, one change), or None.

    Draws (kind, member) pairs from a generator seeded by ``seed`` and the team id, so the
    variant depends on nothing but those two; each candidate is passed to ``validate``
    (None when it accepts) and the first that passes is returned."""
    stats = stats if stats is not None else PerturbStats()
    for kind in kinds:
        if kind not in PERTURB_KINDS:
            raise ValueError(f"unknown perturbation {kind!r}; expected one of {PERTURB_KINDS}")
    rng = team_rng(seed, str(entry["id"]))
    source_team = entry["team"]
    mega_cap = max(1, mega_count(reg, source_team))
    for _ in range(max_attempts):
        kind = kinds[rng.randrange(len(kinds))]
        index = rng.randrange(len(source_team))
        team = copy.deepcopy(source_team)
        change = _change(reg, prior, team, index, kind, rng, pool_items, set(excluded_moves), mega_cap)
        if change is None:
            stats.rejected[f"no-{kind}-option"] += 1
            continue
        stats.attempts += 1
        variant = copy.deepcopy(entry)
        variant["team"] = team
        variant["id"] = entry_id(team, "p")
        variant["name"] = f"{entry.get('name', entry['id'])} ~{kind} {team[index]['species']}"
        variant["source"] = {
            **(entry.get("source") or {}),
            "perturbed": {
                "from": entry["id"],
                "kind": kind,
                "member": team[index]["species"],
                "change": change,
            },
        }
        reason = validate(variant) if validate is not None else None
        if reason:
            stats.rejected[reason.split(":")[0]] += 1
            continue
        stats.valid += 1
        stats.kinds[kind] += 1
        return variant
    return None


__all__ = [
    "DISJOINT_ON",
    "PERTURB_KINDS",
    "PerturbStats",
    "TeamIndex",
    "check_disjoint",
    "cluster",
    "disjoint_key",
    "entry_id",
    "holdout_keys",
    "mega_count",
    "member_key",
    "perturb_team",
    "sheet_distance",
    "sheet_fingerprint",
    "sheet_key",
    "six_key",
    "split_key",
    "team_fingerprint",
    "team_rng",
]
