"""A 3-tier hybrid SP assignment for pool teams, and the augmentation built on it.

The old IKA-407 rule gave each ``(species, nature)`` the single commonest spread of the
reference pools and fell back to `rankedentry.neutral_spread`. That ignores the item (a
Choice Scarf and an Assault Vest Heatran are not built alike), ignores that a species has
several common spreads, and a species nobody pasted gets one made-up spread. This module
replaces it with three tiers that are kept apart by *tag*, so real-SP evidence and
augmented training pools never mix:

**Tier 1 -- real, item-aware distributions (`RealSpLibrary`).** Every pasted set of the
reference pools is kept as ``(species, item, nature, sp)``. A lookup walks four buckets and
stops at the first with at least ``min_samples`` observations:

1. ``(species, item, nature)``  -> tag ``real:item+nature``
2. ``(species, item)``          -> ``real:item`` (natures with the same plus/minus stats are
   preferred when they alone reach ``min_samples``, else all natures of the item)
3. ``(species, nature)``        -> ``real:nature``
4. ``(species)``                -> ``real:species``

The whole empirical distribution is kept, not its mode, so a team can be drawn several ways
in proportion to how often each spread was played. Sets whose spread a rule filled in
(``spSource``) are no evidence and are skipped, a team two pools share counts once, and by
default the same member repeated by variants of one six-species core counts once too.

**Tier 2 -- role-aware custom spreads (`custom_sp_candidates`).** When the exact bucket is
sparse the module does not collapse to one neutral spread. It builds 3 to 5 distinct,
competitive spreads (each totals the regulation's limit, each stat inside the cap) from the
species' base stats (the mega form's, for a stone), the nature, the moves (physical or
special, Trick Room, Tailwind, Fake Out, setup) and the item. They are blended with what
real data there is as pseudo-observations: the custom set weighs ``min_samples``, the
next real fallback bucket ``min_samples / 2`` (what the exact bucket already holds is not
counted twice), and each real exact observation weighs 1.

**Tier 3 -- controlled perturbation (`perturb_sp`).** A spread moves 1..``delta`` points
between stats. Speed is never added to a no-Speed (Trick Room / Speed-lowering nature)
set, Attack never to a special-only attacker and Sp. Atk never to a physical-only one.

Provenance: every assigned member carries ``spSource`` (``real:*``, ``custom:<role>``,
``perturbed``), which `rankedentry.spread_sets_from_teams` already reads as "not evidence".
A member whose spread was pasted is left as it was (tag ``kept``, no ``spSource``).
The team's ``source.spAssignments`` lists every member's tag and ``source.spAugment`` the
run, so an evaluation that wants real spreads only can drop everything tagged otherwise.
"""

from __future__ import annotations

import copy
import hashlib
import random
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .regulation import STAT_IDS, Regulation, to_id
from .teams import TeamError, roster_from_data

#: Tag of a member whose pasted spread was left alone.
TAG_KEPT = "kept"
TAG_PERTURBED = "perturbed"
TAG_REAL = "real:"
TAG_CUSTOM = "custom:"

#: Tier 1 buckets, in lookup order: (name, tag).
LEVELS = (
    ("item+nature", "real:item+nature"),
    ("item", "real:item"),
    ("nature", "real:nature"),
    ("species", "real:species"),
)

#: Custom roles, as they appear in ``custom:<role>``.
ROLE_FAST_SWEEPER = "fast-sweeper"
ROLE_FAST_BULKY = "fast-bulky"
ROLE_BULKY_OFFENSE = "bulky-offense"
ROLE_MIXED_BULK = "mixed-bulk-offense"
ROLE_TR_OFFENSE = "trickroom-offense"
ROLE_TR_BULK_OFFENSE = "trickroom-bulk-offense"
ROLE_TR_MAX_OFFENSE = "trickroom-max-offense"
ROLE_SUPPORT_BULK = "support-bulk"
ROLE_SUPPORT_SPEED = "support-speed"
ROLE_SUPPORT_DEF = "support-def"
ROLE_SUPPORT_SPD = "support-spd"
ROLE_TR_SUPPORT = "trickroom-support"

#: Moves that name no attacking stat of the user (they read the target's, or fix the
#: damage), or hit too lightly to say what the user invests in.
NO_OFFENSE_STAT_MOVES = frozenset(
    {"foulplay", "bodypress", "seismictoss", "nightshade", "superfang", "naturesmadness",
     "endeavor", "ruination", "fakeout", "ficklebeam"}
)
LIGHT_MOVE_POWER = 40
PROTECT_MOVES = frozenset(
    {"protect", "detect", "spikyshield", "banefulbunker", "kingsshield", "silktrap",
     "burningbulwark", "obstruct", "maxguard"}
)
SUPPORT_MOVES = frozenset(
    {"fakeout", "tailwind", "trickroom", "followme", "ragepowder", "helpinghand", "wideguard",
     "quickguard", "lightscreen", "reflect", "auroraveil", "taunt", "encore", "willowisp",
     "thunderwave", "spore", "sleeppowder", "yawn", "partingshot", "screech", "snarl",
     "icywind", "electroweb", "allyswitch", "coaching", "decorate", "pollenpuff"}
)
SETUP_MOVES = frozenset(
    {"swordsdance", "dragondance", "nastyplot", "quiverdance", "calmmind", "bulkup",
     "shellsmash", "tailglow", "bellydrum", "coil", "workup", "victorydance", "agility",
     "rockpolish", "irondefense", "amnesia", "curse"}
)
SPEED_SETUP_MOVES = frozenset({"dragondance", "shellsmash", "quiverdance", "agility", "rockpolish"})
SPEED_ITEMS = frozenset({"choicescarf"})
SASH_ITEMS = frozenset({"focussash"})
AV_ITEMS = frozenset({"assaultvest"})
BULK_ITEMS = frozenset({"leftovers", "sitrusberry", "rockyhelmet", "shellbell", "eviolite"})
CHOICE_OFFENSE_ITEMS = frozenset({"choicespecs", "choiceband"})
#: The base Speed from which a species is "slow" enough that min-Speed is a build of its own.
SLOW_BASE_SPEED = 55
FAST_BASE_SPEED = 100
#: How many custom spreads one set keeps, at most.
MAX_CUSTOM = 5


# ---------------------------------------------------------------------------------------
# Helpers


def _tuple(sp: Mapping[str, int]) -> tuple[int, ...]:
    return tuple(int(sp.get(stat, 0)) for stat in STAT_IDS)


def sp_dict(values: Sequence[int] | Mapping[str, int]) -> dict[str, int]:
    """The spread as the pool files write it: non-zero stats only, in `STAT_IDS` order."""
    if isinstance(values, Mapping):
        values = _tuple(values)
    return {stat: int(v) for stat, v in zip(STAT_IDS, values, strict=True) if int(v)}


def _valid_spread(reg: Regulation, values: Sequence[int]) -> bool:
    return (
        all(0 <= v <= reg.meta.sp_per_stat_max for v in values)
        and 0 < sum(values) <= reg.meta.sp_limit
    )


def _nature_effect(reg: Regulation, nature: str) -> tuple[str | None, str | None]:
    found = reg.natures.get(nature) or reg.natures.get(to_id(nature))
    return (found.plus, found.minus) if found is not None else (None, None)


def _canonical_nature(reg: Regulation, nature: Any) -> str | None:  # noqa: ANN401
    text = str(nature or "")
    found = reg.natures.get(text) or reg.natures.get(to_id(text))
    return found.name if found is not None else (text or None)


def team_rng(seed: int, team_id: str, salt: str = "sp-augment") -> random.Random:
    digest = hashlib.sha256(f"{seed}:{salt}:{team_id}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


# ---------------------------------------------------------------------------------------
# Tier 1: the real distributions


@dataclass(frozen=True, slots=True)
class Resolution:
    """What `RealSpLibrary.resolve` found for one ``(species, item, nature)``.

    ``exact`` is the ``(species, item, nature)`` bucket (maybe sparse). ``level`` is the
    first bucket with at least ``min_samples`` observations (None when none), ``tag`` its
    tag and ``dist`` its spreads; at the first level ``dist`` is ``exact``."""

    exact: Counter[tuple[int, ...]]
    level: str | None
    tag: str | None
    dist: Counter[tuple[int, ...]]

    @property
    def n(self) -> int:
        return sum(self.dist.values())


@dataclass(slots=True)
class LibraryStats:
    pools: int = 0
    teams_read: int = 0
    teams_duplicate: int = 0
    sets: int = 0
    skipped_rule_filled: int = 0
    skipped_invalid: int = 0
    skipped_variant_repeat: int = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "pools": self.pools,
            "teamsRead": self.teams_read,
            "teamsDuplicate": self.teams_duplicate,
            "sets": self.sets,
            "skippedRuleFilled": self.skipped_rule_filled,
            "skippedInvalid": self.skipped_invalid,
            "skippedVariantRepeat": self.skipped_variant_repeat,
        }


class RealSpLibrary:
    """Every pasted ``(species, item, nature, sp)`` of the reference pools, bucketed."""

    def __init__(self, reg: Regulation, *, min_samples: int = 3, dedup_variants: bool = True) -> None:
        if min_samples < 1:
            raise ValueError("min_samples must be at least 1")
        self.reg = reg
        self.min_samples = min_samples
        self.dedup_variants = dedup_variants
        self.stats = LibraryStats()
        self._by_in: dict[tuple[str, str, str], Counter[tuple[int, ...]]] = {}
        #: (species, item) -> nature -> spreads
        self._by_item: dict[tuple[str, str], dict[str, Counter[tuple[int, ...]]]] = {}
        self._by_nature: dict[tuple[str, str], Counter[tuple[int, ...]]] = {}
        self._by_species: dict[str, Counter[tuple[int, ...]]] = {}
        self._seen_teams: set[tuple[Any, ...]] = set()
        self._seen_members: set[tuple[Any, ...]] = set()

    def __len__(self) -> int:
        return self.stats.sets

    # -- loading -----------------------------------------------------------------------

    def add(self, species: str, item: str | None, nature: str, sp: Sequence[int]) -> bool:
        """One pasted set; False (and nothing kept) when the spread is not valid."""
        values = tuple(int(v) for v in sp)
        if len(values) != len(STAT_IDS) or not _valid_spread(self.reg, values):
            self.stats.skipped_invalid += 1
            return False
        sid, iid = to_id(species), to_id(item or "")
        nat = _canonical_nature(self.reg, nature)
        if not sid or nat is None:
            self.stats.skipped_invalid += 1
            return False
        self._by_in.setdefault((sid, iid, nat), Counter())[values] += 1
        self._by_item.setdefault((sid, iid), {}).setdefault(nat, Counter())[values] += 1
        self._by_nature.setdefault((sid, nat), Counter())[values] += 1
        self._by_species.setdefault(sid, Counter())[values] += 1
        self.stats.sets += 1
        return True

    def add_pool(self, data: Mapping[str, Any]) -> None:
        """Reads a pool file's teams (raw JSON: pools of another regulation are fine)."""
        self.stats.pools += 1
        for entry in data.get("teams") or ():
            self.add_team(entry.get("team") or ())

    def add_team(self, team: Sequence[Mapping[str, Any]]) -> None:
        key = tuple(
            sorted(
                (to_id(str(m.get("species") or "")), to_id(str(m.get("item") or "")),
                 str(m.get("nature") or ""), _tuple(m.get("sp") or {}))
                for m in team
            )
        )
        if key in self._seen_teams:
            self.stats.teams_duplicate += 1
            return
        self._seen_teams.add(key)
        self.stats.teams_read += 1
        core = tuple(sorted(to_id(str(m.get("species") or "")) for m in team))
        for m in team:
            if m.get("spSource"):
                self.stats.skipped_rule_filled += 1
                continue
            species, item = str(m.get("species") or ""), str(m.get("item") or "")
            nature, sp = str(m.get("nature") or ""), _tuple(m.get("sp") or {})
            if self.dedup_variants:
                member_key = (core, to_id(species), to_id(item), nature, sp)
                if member_key in self._seen_members:
                    self.stats.skipped_variant_repeat += 1
                    continue
                self._seen_members.add(member_key)
            self.add(species, item, nature, sp)

    # -- lookup ------------------------------------------------------------------------

    def resolve(self, species: str, item: str | None, nature: str) -> Resolution:
        sid, iid = to_id(species), to_id(item or "")
        nat = _canonical_nature(self.reg, nature) or ""
        exact = self._by_in.get((sid, iid, nat), Counter())
        by_nature = self._by_item.get((sid, iid), {})
        item_all: Counter[tuple[int, ...]] = Counter()
        item_like: Counter[tuple[int, ...]] = Counter()
        effect = _nature_effect(self.reg, nat)
        for other, counter in by_nature.items():
            item_all.update(counter)
            if _nature_effect(self.reg, other) == effect:
                item_like.update(counter)
        # Same-effect natures stand in for the item bucket when they alone are enough.
        item_dist = item_like if sum(item_like.values()) >= self.min_samples else item_all
        levels = (
            exact,
            item_dist,
            self._by_nature.get((sid, nat), Counter()),
            self._by_species.get(sid, Counter()),
        )
        for (name, tag), dist in zip(LEVELS, levels, strict=True):
            if sum(dist.values()) >= self.min_samples:
                return Resolution(exact, name, tag, dist)
        return Resolution(exact, None, None, Counter())

    @classmethod
    def from_pools(
        cls,
        reg: Regulation,
        pools: Iterable[Mapping[str, Any]],
        *,
        min_samples: int = 3,
        dedup_variants: bool = True,
    ) -> RealSpLibrary:
        library = cls(reg, min_samples=min_samples, dedup_variants=dedup_variants)
        for data in pools:
            library.add_pool(data)
        return library


# ---------------------------------------------------------------------------------------
# Tier 2: role-aware custom spreads


@dataclass(frozen=True, slots=True)
class OffenseProfile:
    physical: int
    special: int

    @property
    def known(self) -> bool:
        return self.physical + self.special > 0


def effective_power(move: Any) -> int:  # noqa: ANN401 - a regulation Move
    """A move's base power times its guaranteed hits (``multihit`` is an int, or a
    ``[min, max]`` pair: the minimum counts). Dual Wingbeat is 80 and Scale Shot 50, while a
    single-hit Fake Out stays 40."""
    hits = move.raw.get("multihit") if getattr(move, "raw", None) else None
    if isinstance(hits, (list, tuple)):
        hits = hits[0] if hits else 1
    return int(move.base_power) * (int(hits) if isinstance(hits, int) and hits > 1 else 1)


def offense_profile(reg: Regulation, moves: Iterable[str]) -> OffenseProfile:
    """How many of ``moves`` attack off Attack and off Sp. Atk (light and fixed-damage
    moves, and those reading another stat, do not count; a multi-hit move is weighed by
    `effective_power`)."""
    physical = special = 0
    for raw in moves:
        move = reg.moves.get(to_id(raw))
        if move is None or move.category == "Status" or move.id in NO_OFFENSE_STAT_MOVES:
            continue
        if 0 < effective_power(move) <= LIGHT_MOVE_POWER:
            continue
        if move.category == "Physical":
            physical += 1
        elif move.category == "Special":
            special += 1
    return OffenseProfile(physical, special)


def dead_offense_stats(reg: Regulation, moves: Iterable[str]) -> frozenset[str]:
    """The attacking stats a set's moves never use: Attack for a special-only attacker,
    Sp. Atk for a physical-only one; empty for a mixed or status-only set."""
    prof = offense_profile(reg, moves)
    if prof.physical == 0 and prof.special > 0:
        return frozenset({"atk"})
    if prof.special == 0 and prof.physical > 0:
        return frozenset({"spa"})
    return frozenset()


@dataclass(frozen=True, slots=True)
class CustomCandidate:
    role: str
    sp: dict[str, int]
    weight: float

    @property
    def tag(self) -> str:
        return TAG_CUSTOM + self.role


@dataclass(slots=True)
class _Role:
    """Everything the role rules read about one set."""

    base: dict[str, int]
    plus: str | None
    minus: str | None
    item: str
    moves: frozenset[str]
    off: str | None
    dead: frozenset[str]
    trick: bool
    tailwind: bool
    support_score: int
    speed_setup: bool

    @property
    def no_spe(self) -> bool:
        return self.minus == "spe"


def _role(reg: Regulation, species_id: str, nature: str, item: str | None,
          moves: Sequence[str]) -> _Role:
    item_id = to_id(item or "")
    species = reg.species.get(species_id)
    if species is None:
        raise KeyError(f"Unknown species: {species_id!r}")
    mega = reg.mega_target(species_id, item_id or None)
    shown = reg.species.get(mega or "", species)
    base = dict(zip(STAT_IDS, shown.base_stats, strict=True))
    plus, minus = _nature_effect(reg, nature)
    move_ids = frozenset(to_id(m) for m in moves)
    profile = offense_profile(reg, move_ids)
    if profile.physical > profile.special:
        off: str | None = "atk"
    elif profile.special > profile.physical:
        off = "spa"
    elif profile.known:
        off = plus if plus in ("atk", "spa") else ("atk" if base["atk"] >= base["spa"] else "spa")
    elif not move_ids:
        # No moves given: the nature's stat, else the stronger attacking base stat.
        off = plus if plus in ("atk", "spa") else ("atk" if base["atk"] >= base["spa"] else "spa")
    else:
        off = None
    dead: set[str] = set()
    if profile.known and profile.special == 0:
        dead.add("spa")
    if profile.known and profile.physical == 0:
        dead.add("atk")
    if off is None:
        dead.clear()
    return _Role(
        base=base,
        plus=plus,
        minus=minus,
        item=item_id,
        moves=move_ids,
        off=off,
        dead=frozenset(dead),
        trick="trickroom" in move_ids,
        tailwind="tailwind" in move_ids,
        support_score=len(move_ids & SUPPORT_MOVES),
        speed_setup=bool(move_ids & SPEED_SETUP_MOVES),
    )


def _fill(reg: Regulation, order: Sequence[tuple[str, int]], exclude: Iterable[str] = ()) -> dict[str, int]:
    """A spread from ``order`` (stat, want) in turn, then what is left into HP, Def, SpD,
    Spe and finally the attacking stats; stats in ``exclude`` get nothing."""
    cap, left = reg.meta.sp_per_stat_max, reg.meta.sp_limit
    skip = set(exclude)
    out = dict.fromkeys(STAT_IDS, 0)
    for stat, want in order:
        if stat in skip:
            continue
        give = max(0, min(want, cap - out[stat], left))
        out[stat] += give
        left -= give
    for stat in ("hp", "def", "spd", "spe", "atk", "spa"):
        if left <= 0:
            break
        if stat in skip:
            continue
        give = min(cap - out[stat], left)
        out[stat] += give
        left -= give
    return out


def _weaker_defence(role: _Role) -> str:
    if role.item in AV_ITEMS:
        return "spd"
    return "def" if role.base["def"] <= role.base["spd"] else "spd"


def _offense_roles(reg: Regulation, r: _Role) -> list[tuple[str, dict[str, int], float]]:
    assert r.off is not None  # noqa: S101
    off, out = r.off, []
    skip_always = set(r.dead)
    skip_fast = skip_always | ({"spe"} if r.no_spe else set())
    skip_slow = skip_always | {"spe"}
    weak = _weaker_defence(r)
    speed_item = r.item in SPEED_ITEMS
    sash = r.item in SASH_ITEMS
    av = r.item in AV_ITEMS
    bulk_item = r.item in BULK_ITEMS
    choice = r.item in CHOICE_OFFENSE_ITEMS
    slow = r.base["spe"] <= SLOW_BASE_SPEED and r.plus != "spe"

    if not r.no_spe:
        w = 1.0
        w *= 3.0 if speed_item else 1.0
        w *= 2.5 if sash else 1.0
        w *= 2.5 if r.plus == "spe" else 1.0
        w *= 0.3 if av else 1.0
        w *= 0.6 if bulk_item else 1.0
        w *= 0.15 if r.trick else 1.0
        w *= 0.3 if slow else 1.0
        w *= 1.5 if r.speed_setup else 1.0
        w *= 1.4 if r.base["spe"] >= FAST_BASE_SPEED else 1.0
        out.append((ROLE_FAST_SWEEPER, _fill(reg, [(off, 32), ("spe", 32)], skip_fast), w))
        w = 0.7
        w *= 1.2 if speed_item else 1.0
        w *= 0.2 if r.trick else 1.0
        w *= 0.4 if slow else 1.0
        w *= 0.5 if av else 1.0
        out.append((ROLE_FAST_BULKY, _fill(reg, [(off, 32), ("spe", 22)], skip_fast), w))

    w = 1.0
    w *= 3.0 if av else 1.0
    w *= 2.0 if bulk_item else 1.0
    w *= 0.8 if choice else 1.0
    w *= 0.2 if speed_item else 1.0
    w *= 0.15 if sash else 1.0
    w *= 2.0 if r.no_spe else 1.0
    w *= 1.5 if r.trick else 1.0
    w *= 1.5 if r.plus in ("def", "spd") else 1.0
    out.append((ROLE_BULKY_OFFENSE, _fill(reg, [(off, 32), ("hp", 32), (weak, 2)], skip_slow), w))
    w = 0.5
    w *= 1.5 if av else 1.0
    w *= 0.3 if speed_item or sash else 1.0
    out.append(
        (ROLE_MIXED_BULK, _fill(reg, [(off, 32), ("hp", 16), ("def", 9), ("spd", 9)], skip_slow), w)
    )
    if r.trick or r.no_spe or slow:
        w = 0.2 * (6.0 if r.trick else 1.0) * (5.0 if r.no_spe else 1.0) * (1.5 if slow else 1.0)
        out.append(
            (ROLE_TR_OFFENSE, _fill(reg, [(off, 32), ("hp", 32), (weak, 2)], skip_slow), w)
        )
        out.append(
            (ROLE_TR_BULK_OFFENSE,
             _fill(reg, [(off, 24), ("hp", 24), ("def", 9), ("spd", 9)], skip_slow), w * 0.7)
        )
        out.append(
            (ROLE_TR_MAX_OFFENSE,
             _fill(reg, [(off, 32), ("hp", 20), ("def", 7), ("spd", 7)], skip_slow), w * 0.7)
        )
    return out


def _support_roles(reg: Regulation, r: _Role, *, weight: float) -> list[tuple[str, dict[str, int], float]]:
    skip = {"atk", "spa"} - ({r.off} if r.off else set())
    skip_fast = skip | ({"spe"} if r.no_spe else set())
    skip_slow = skip | {"spe"}
    out = []
    av = r.item in AV_ITEMS
    bulk_item = r.item in BULK_ITEMS or av
    out.append(
        (ROLE_SUPPORT_BULK,
         _fill(reg, [("hp", 32), ("def", 16), ("spd", 16), ("spe", 2)], skip_fast),
         weight * (1.4 if bulk_item else 1.0))
    )
    if not r.no_spe:
        speed_control = r.tailwind or r.item in SPEED_ITEMS or r.plus == "spe"
        out.append(
            (ROLE_SUPPORT_SPEED,
             _fill(reg, [("hp", 20), ("spe", 32), ("def", 7), ("spd", 7)], skip_fast),
             weight * (2.0 if speed_control else 0.3) * (0.4 if r.trick else 1.0))
        )
    out.append(
        (ROLE_SUPPORT_DEF, _fill(reg, [("hp", 32), ("def", 32), ("spd", 2)], skip_fast),
         weight * 0.6 * (1.5 if r.base["def"] > r.base["spd"] else 1.0))
    )
    out.append(
        (ROLE_SUPPORT_SPD, _fill(reg, [("hp", 32), ("spd", 32), ("def", 2)], skip_fast),
         weight * 0.6 * (1.5 if r.base["spd"] > r.base["def"] or av else 1.0))
    )
    out.append(
        (ROLE_TR_SUPPORT, _fill(reg, [("hp", 32), ("def", 17), ("spd", 17)], skip_slow),
         weight * 0.3 * (6.0 if r.trick else 1.0) * (5.0 if r.no_spe else 1.0))
    )
    return out


def custom_sp_candidates(
    reg: Regulation,
    species_id: str,
    nature: str,
    item: str | None = None,
    moves: Sequence[str] = (),
    *,
    limit: int = MAX_CUSTOM,
) -> list[CustomCandidate]:
    """3 to 5 distinct plausible spreads for a set the real data cannot place.

    Each spreads the regulation's whole point total, no stat above the cap. The heaviest
    first; weights sum to 1. A nature that lowers Speed gives no Speed to any of them; a
    physical-only set gets no Sp. Atk and a special-only set no Attack."""
    r = _role(reg, to_id(species_id), nature, item, moves)
    raw: list[tuple[str, dict[str, int], float]] = []
    if r.off is not None:
        raw += _offense_roles(reg, r)
    pure_attacker = r.off is not None and r.support_score == 0
    if r.off is None:
        raw += _support_roles(reg, r, weight=1.0)
    elif not pure_attacker:
        raw += _support_roles(reg, r, weight=0.25 + 0.2 * min(r.support_score, 4))
    merged: dict[tuple[int, ...], list[Any]] = {}
    for role, sp, weight in raw:
        key = _tuple(sp)
        if key in merged:
            merged[key][1] += weight
        else:
            merged[key] = [role, weight, sp]
    ranked = sorted(merged.values(), key=lambda v: (-v[1], v[0]))[: max(1, limit)]
    total = sum(v[1] for v in ranked)
    return [CustomCandidate(role, sp_dict(sp), weight / total) for role, weight, sp in ranked]


# ---------------------------------------------------------------------------------------
# The blend: candidates for one set


@dataclass(frozen=True, slots=True)
class Candidate:
    """One spread a member may take, with its share (shares of one member sum to 1)."""

    sp: tuple[int, ...]
    weight: float
    tag: str
    #: Real observations behind the spread (0 for a custom one).
    n: int = 0

    def as_dict(self) -> dict[str, int]:
        return sp_dict(self.sp)


def _tag_rank(tag: str) -> int:
    return 0 if tag.startswith(TAG_REAL) else 1


def candidate_spreads(
    reg: Regulation,
    library: RealSpLibrary,
    species_id: str,
    nature: str,
    item: str | None = None,
    moves: Sequence[str] = (),
) -> list[Candidate]:
    """Every spread a set may take, in proportion; heaviest first (real before custom on ties).

    With a full ``(species, item, nature)`` bucket these are its real spreads, by
    frequency. Otherwise the real spreads of that bucket (weight 1 each), the next
    real bucket that has enough (``min_samples / 2`` shared out by frequency) and the custom
    spreads (``min_samples`` shared out by role weight) are blended."""
    res = library.resolve(species_id, item, nature)
    dead = dead_offense_stats(reg, moves) if moves else frozenset()
    if dead:
        idx = [STAT_IDS.index(s) for s in dead]

        def alive(sp: tuple[int, ...]) -> bool:
            return all(sp[i] == 0 for i in idx)

        res = Resolution(
            Counter({sp: n for sp, n in res.exact.items() if alive(sp)}), res.level, res.tag,
            Counter({sp: n for sp, n in res.dist.items() if alive(sp)}),
        )
        if res.level == "item+nature" and sum(res.dist.values()) < library.min_samples:
            # Too thin once the dead-stat pastes are gone: blend (exact + custom) below.
            res = Resolution(res.exact, None, None, Counter())
    if res.level == "item+nature":
        total = sum(res.dist.values())
        parts = [
            Candidate(sp, count / total, res.tag or "", count) for sp, count in res.dist.items()
        ]
        return sorted(parts, key=lambda c: (-c.weight, c.sp))
    mass: dict[tuple[int, ...], list[Any]] = {}

    def put(sp: tuple[int, ...], weight: float, tag: str, n: int) -> None:
        if sp in mass:
            cur = mass[sp]
            cur[0] += weight
            if _tag_rank(tag) < _tag_rank(cur[1]) or (_tag_rank(tag) == _tag_rank(cur[1]) and n > cur[2]):
                cur[1], cur[2] = tag, n
        else:
            mass[sp] = [weight, tag, n]

    for sp, count in res.exact.items():
        put(sp, float(count), "real:item+nature", count)
    if res.level is not None:
        rest = res.dist - res.exact
        total = sum(rest.values())
        for sp, count in rest.items():
            put(sp, library.min_samples / 2 * count / total, res.tag or "", count)
    for cand in custom_sp_candidates(reg, species_id, nature, item, moves):
        put(_tuple(cand.sp), library.min_samples * cand.weight, cand.tag, 0)
    total = sum(v[0] for v in mass.values())
    out = [Candidate(sp, v[0] / total, v[1], v[2]) for sp, v in mass.items()]
    return sorted(out, key=lambda c: (-c.weight, _tag_rank(c.tag), c.sp))


def mode_candidate(candidates: Sequence[Candidate]) -> Candidate:
    return min(candidates, key=lambda c: (-c.weight, _tag_rank(c.tag), c.sp))


def sample_candidate(candidates: Sequence[Candidate], rng: random.Random) -> Candidate:
    return rng.choices(list(candidates), weights=[c.weight for c in candidates], k=1)[0]


# ---------------------------------------------------------------------------------------
# Tier 3: perturbation


def frozen_stats(reg: Regulation, nature: str, moves: Sequence[str], sp: Mapping[str, int]) -> frozenset[str]:
    """The stats a perturbation must not give points to for this set: Speed when the set
    has none and wants none (Trick Room or a Speed-lowering nature), Attack for a
    special-only attacker, Sp. Atk for a physical-only one."""
    out: set[str] = set()
    _plus, minus = _nature_effect(reg, nature)
    move_ids = {to_id(m) for m in moves}
    if int(sp.get("spe", 0)) == 0 and (minus == "spe" or "trickroom" in move_ids):
        out.add("spe")
    profile = offense_profile(reg, move_ids)
    if profile.known and profile.special > 0 and profile.physical == 0:
        out.add("atk")
    if profile.known and profile.physical > 0 and profile.special == 0:
        out.add("spa")
    return frozenset(out)


def perturb_sp(
    sp: Mapping[str, int],
    rng: random.Random,
    *,
    delta: int = 3,
    cap: int = 32,
    never_add: Iterable[str] = (),
) -> dict[str, int]:
    """A nearby spread: 1..``delta`` points move from one stat that has some to another.

    The total is unchanged, no stat leaves 0..``cap`` and no stat of ``never_add`` gains
    (`frozen_stats`). Receivers that already hold points are tried first. The input comes
    back as a copy when no move is possible."""
    if delta < 1:
        raise ValueError("delta must be at least 1")
    out = {stat: int(sp.get(stat, 0)) for stat in STAT_IDS}
    frozen = set(never_add)
    amount = rng.randint(1, delta)
    donors = [s for s in STAT_IDS if out[s] > 0]
    rng.shuffle(donors)
    for donor in donors:
        room = [s for s in STAT_IDS if s != donor and s not in frozen and out[s] < cap]
        active = [s for s in room if out[s] > 0]
        for pool in (active, [s for s in room if s not in active]):
            if not pool:
                continue
            receiver = rng.choice(pool)
            moved = min(amount, out[donor], cap - out[receiver])
            if moved < 1:
                continue
            out[donor] -= moved
            out[receiver] += moved
            return out
    return out


# ---------------------------------------------------------------------------------------
# A team and a pool


@dataclass(slots=True)
class AugmentStats:
    teams_in: int = 0
    teams_out: int = 0
    members: int = 0
    tags: Counter[str] = field(default_factory=Counter)
    variants_requested: int = 0
    variants_made: int = 0
    short_teams: int = 0

    @property
    def tiers(self) -> Counter[str]:
        """Counts by tier: ``kept``, ``real``, ``custom``, ``perturbed``."""
        out: Counter[str] = Counter()
        for tag, count in self.tags.items():
            out[tag.split(":", 1)[0]] += count
        return out

    @property
    def custom_roles(self) -> Counter[str]:
        return Counter({t[len(TAG_CUSTOM):]: n for t, n in self.tags.items() if t.startswith(TAG_CUSTOM)})

    def as_dict(self) -> dict[str, Any]:
        return {
            "teamsIn": self.teams_in,
            "teamsOut": self.teams_out,
            "members": self.members,
            "variantsRequested": self.variants_requested,
            "variantsMade": self.variants_made,
            "teamsWithFewerVariants": self.short_teams,
            "tiers": dict(sorted(self.tiers.items())),
            "tags": dict(sorted(self.tags.items())),
            "customRoles": dict(sorted(self.custom_roles.items())),
        }


@dataclass(frozen=True, slots=True)
class Pick:
    sp: tuple[int, ...]
    tag: str
    n: int = 0
    base_tag: str | None = None


def _is_pasted(member: Mapping[str, Any]) -> bool:
    return not member.get("spSource") and bool(member.get("sp"))


def augment_entry(
    entry: Mapping[str, Any],
    reg: Regulation,
    library: RealSpLibrary,
    *,
    variants: int = 1,
    seed: int = 0,
    perturb_rate: float = 0.0,
    perturb_delta: int = 3,
    reassign_real: bool = False,
    mode_first: bool = True,
    stats: AugmentStats | None = None,
) -> list[dict[str, Any]]:
    """Up to ``variants`` copies of a pool team with every member's spread (re)assigned.

    A pasted spread (a member with ``sp`` and no ``spSource``) stays unless
    ``reassign_real``. The first variant takes each member's most likely spread when
    ``mode_first``; the others draw each member in proportion, and a copy whose six spreads
    repeat an earlier copy's is dropped, so fewer than ``variants`` come back when the
    candidates run out. With ``variants == 1`` the team keeps its id; with more, ids are
    ``<id>__sp0``, ``<id>__sp1``, ..."""
    if variants < 1:
        raise ValueError("variants must be at least 1")
    stats = stats if stats is not None else AugmentStats()
    stats.teams_in += 1
    stats.variants_requested += variants
    team_id = str(entry.get("id", ""))
    members = list(entry["team"])
    per_member: list[list[Candidate]] = []
    frozen: list[tuple[str, list[str]]] = []
    for m in members:
        species_id = to_id(str(m["species"]))
        moves = [str(x) for x in m.get("moves") or ()]
        frozen.append((str(m.get("nature") or ""), moves))
        if _is_pasted(m) and not reassign_real:
            per_member.append([Candidate(_tuple(m["sp"]), 1.0, TAG_KEPT, 0)])
        else:
            per_member.append(
                candidate_spreads(reg, library, species_id, str(m["nature"]), m.get("item"), moves)
            )
    rng = team_rng(seed, team_id)
    seen: set[tuple[tuple[int, ...], ...]] = set()
    picks_out: list[list[Pick]] = []
    attempts = 0
    while len(picks_out) < variants and attempts < max(40, 12 * variants):
        first = attempts == 0 and mode_first
        attempts += 1
        picks: list[Pick] = []
        for cands, (nature, moves) in zip(per_member, frozen, strict=True):
            chosen = mode_candidate(cands) if first else sample_candidate(cands, rng)
            pick = Pick(chosen.sp, chosen.tag, chosen.n)
            if perturb_rate > 0 and rng.random() < perturb_rate:
                before = sp_dict(chosen.sp)
                after = perturb_sp(
                    before, rng, delta=perturb_delta, cap=reg.meta.sp_per_stat_max,
                    never_add=frozen_stats(reg, nature, moves, before),
                )
                if after != {s: before.get(s, 0) for s in STAT_IDS}:
                    pick = Pick(_tuple(after), TAG_PERTURBED, chosen.n, chosen.tag)
            picks.append(pick)
        key = tuple(p.sp for p in picks)
        if key in seen:
            continue
        seen.add(key)
        picks_out.append(picks)
    if len(picks_out) < variants:
        stats.short_teams += 1
    out: list[dict[str, Any]] = []
    for index, picks in enumerate(picks_out):
        variant = copy.deepcopy(dict(entry))
        assignments = []
        for member, pick, original in zip(variant["team"], picks, members, strict=True):
            sp = sp_dict(pick.sp)
            if pick.tag == TAG_KEPT:
                member["sp"] = sp
            else:
                member["sp"] = sp
                member["spSource"] = pick.tag
            info: dict[str, Any] = {"species": original["species"], "tag": pick.tag}
            if pick.n:
                info["n"] = pick.n
            if pick.base_tag:
                info["from"] = pick.base_tag
            assignments.append(info)
            stats.tags[pick.tag] += 1
            stats.members += 1
        if variants > 1:
            variant["id"] = f"{team_id}__sp{index}"
            variant["name"] = f"{entry.get('name', team_id)} [sp{index}]"
        variant["source"] = {
            **(entry.get("source") or {}),
            "spAssignments": assignments,
            "spAugment": {
                "tool": "pokeuraou.sp_augment",
                "of": team_id,
                "variant": index,
                "seed": seed,
                "minSamples": library.min_samples,
                "perturbRate": perturb_rate,
                "perturbDelta": perturb_delta,
            },
        }
        out.append(variant)
    stats.teams_out += len(out)
    stats.variants_made += len(out)
    return out


def augment_pool_data(
    data: Mapping[str, Any],
    reg: Regulation,
    library: RealSpLibrary,
    *,
    variants: int = 1,
    seed: int = 0,
    perturb_rate: float = 0.0,
    perturb_delta: int = 3,
    reassign_real: bool = False,
    mode_first: bool = True,
) -> tuple[list[dict[str, Any]], AugmentStats]:
    """Every team of a pool dict augmented (`augment_entry`) and checked as a roster.

    A team that fails `teams.roster_from_data` raises `TeamError` naming it: nothing is
    repaired or dropped."""
    stats = AugmentStats()
    teams_out: list[dict[str, Any]] = []
    for entry in data["teams"]:
        for variant in augment_entry(
            entry, reg, library, variants=variants, seed=seed, perturb_rate=perturb_rate,
            perturb_delta=perturb_delta, reassign_real=reassign_real, mode_first=mode_first,
            stats=stats,
        ):
            try:
                roster_from_data(
                    {**variant, "regulation": reg.meta.format_id},
                    default_id=str(variant["id"]), reg=reg,
                )
            except (TeamError, KeyError, ValueError) as exc:
                raise TeamError(f"team {variant.get('id')}: {exc}") from exc
            teams_out.append(variant)
    ids = [str(t["id"]) for t in teams_out]
    if len(set(ids)) != len(ids):
        raise TeamError("team ids repeat after augmentation")
    return teams_out, stats


__all__ = [
    "LEVELS",
    "TAG_CUSTOM",
    "TAG_KEPT",
    "TAG_PERTURBED",
    "TAG_REAL",
    "AugmentStats",
    "Candidate",
    "CustomCandidate",
    "RealSpLibrary",
    "Resolution",
    "augment_entry",
    "augment_pool_data",
    "candidate_spreads",
    "dead_offense_stats",
    "effective_power",
    "custom_sp_candidates",
    "frozen_stats",
    "mode_candidate",
    "offense_profile",
    "perturb_sp",
    "sample_candidate",
    "sp_dict",
    "team_rng",
]
