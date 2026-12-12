"""A metagame-aware SP optimiser for one team: candidate spreads, then coordinate ascent.

A team's six sets (species, item, ability, nature, four moves) are fixed; only the Stat Point
spread of each member moves. Given a pool of opponent teams (a metagame, optionally weighted)
the optimiser works in two stages, so the expensive scorer sees a handful of spreads per
member instead of the ~10^10 legal ones.

**Stage 1 -- `metagame_sp_candidates`.** Per member, a compact set of distinct, legal
spreads (each totals the regulation's limit, each stat inside the cap):

- *speed-benchmark spreads*: the opposing active Speed stats of the pool (`meta_profile`:
  Choice Scarf, Booster Energy on a Speed-highest set, Tailwind and the weather Speed
  abilities with the team's own setter, each as a probability-weighted scenario) form a
  weighted distribution; for its quantiles (``SPEED_QUANTILES``) and the maximum, the
  *least* Speed SP that outspeeds the target (``target + 1``) is spent, the primary
  attacking stat gets 32 and what is left goes to `allocate_bulk`;
- *bulk-efficiency* (`allocate_bulk`): the leftover split of HP / Def / SpD that maximises the
  weighted harmonic survivability ``1 / (w_phys / (HP*Def) + w_spec / (HP*SpD))`` with the
  metagame's physical-to-special share, Assault Vest's 1.5x SpD, Eviolite's 1.5x on both
  and Intimidate's cut of physical damage taken into account. Exhaustive over the integer
  grid, so it is exact, not a heuristic;
- the member's **original spread** (so the optimiser never ends worse than where it began),
  `sp_augment.custom_sp_candidates` and, when a `RealSpLibrary` is given, the real spreads
  of that ``(species, item, nature)``.

Invariants: a stat the set cannot use gets nothing -- no Speed for a Speed-lowering nature or
Trick Room user (it is a min-Speed build), no Attack for a special-only set, no Sp. Atk for a
physical-only one -- and candidates are cut to ``limit`` with the original always kept.

**Stage 2 -- `optimize_team_sp`.** Deterministic coordinate ascent: slots 0..5 in turn, each
tries every candidate with the others held and keeps the best *strictly* improving one; it
stops after ``rounds`` rounds or at the first round that changes nothing, so the score never
falls. The scorer is a plug (`Scorer`): `BulkSpeedHeuristicScorer` is an analytic proxy
(speed-tier coverage, survivability and damage output against the pool, no GPU, instant) for
smoke tests and ranking; `SelectionValueScorer` is the selection game's equilibrium value
(`selection.solve_selection`, the leaf `tools/team_search.py` uses) averaged over the pool.

Provenance: a changed member carries ``spSource = "optimized:<label>"``, which
`rankedentry.spread_sets_from_teams` reads as "not a real spread" -- so an optimised spread
never enters the human-SP priors. Everything else in the member is left exactly as it was.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from . import sp_augment
from .regulation import STAT_IDS, Regulation, Species, to_id
from .stats import nature_multipliers, stats_from_sp

#: ``spSource`` prefix of a member this module re-spread.
OPT_TAG_PREFIX = "optimized:"
#: Quantiles of the metagame Speed distribution a candidate is built to outspeed.
SPEED_QUANTILES = (0.5, 0.75, 0.9, 0.95)
#: Probability that a conditional Speed boost (Tailwind, a weather Speed ability) is up.
CONDITIONAL_UPTIME = 0.5
#: The same for our own Tailwind in the heuristic scorer.
OWN_TAILWIND_UPTIME = 0.4
SCARF_ITEMS = frozenset({"choicescarf"})
BOOSTER_ABILITIES = frozenset({"protosynthesis", "quarkdrive"})
WEATHER_SPEED_ABILITIES = {"swiftswim": "rain", "chlorophyll": "sun", "sandrush": "sand",
                           "slushrush": "snow"}
WEATHER_SETTER_ABILITIES = {"drizzle": "rain", "drought": "sun", "orichalcumpulse": "sun",
                            "sandstream": "sand", "snowwarning": "snow"}
WEATHER_SETTER_MOVES = {"raindance": "rain", "sunnyday": "sun", "sandstorm": "sand",
                        "snowscape": "snow", "chillyreception": "snow"}
SPREAD_TARGETS = frozenset({"allAdjacentFoes", "allAdjacent"})
#: How hard a damaging hit lands on average (the 85..100% roll's mean).
MEAN_ROLL = 0.925
#: Weights of the heuristic's three terms for a member with and without attacks.
WEIGHTS_ATTACKER = (0.35, 0.35, 0.30)  # speed, bulk, offense
WEIGHTS_SUPPORT = (0.45, 0.55, 0.0)
MAX_REAL_CANDIDATES = 3
SCORE_EPS = 1e-12

_STAT_INDEX = {stat: i for i, stat in enumerate(STAT_IDS)}


# ---------------------------------------------------------------------------------------
# Stats of a member


def effective_species(reg: Regulation, species_id: str, item: str | None) -> Species:
    """The species a member fights as: the mega form when its item is the stone, else itself."""
    sid = to_id(species_id)
    mega = reg.mega_target(sid, to_id(item) if item else None)
    return reg.species[mega] if mega and mega in reg.species else reg.species[sid]


def _sp_row(sp: Mapping[str, int] | Sequence[int]) -> tuple[int, ...]:
    if isinstance(sp, Mapping):
        return tuple(int(sp.get(stat, 0)) for stat in STAT_IDS)
    return tuple(int(v) for v in sp)


def final_stats(reg: Regulation, species: Species, nature: str,
                sp_rows: np.ndarray | Sequence[Sequence[int]]) -> np.ndarray:
    """(N, 6) final stats of ``species`` under ``nature`` for N spreads (Lv 50 formula)."""
    rows = np.asarray(sp_rows, dtype=np.int64).reshape(-1, len(STAT_IDS))
    return stats_from_sp(reg, np.array(species.base_stats, dtype=np.int64), rows,
                         nature_multipliers(reg, [nature]))


def member_stats(reg: Regulation, member: Mapping[str, Any]) -> dict[str, int]:
    """Final Lv 50 stats of one pool member (as the mega form, when its stone is held)."""
    species = effective_species(reg, member["species"], member.get("item"))
    out = final_stats(reg, species, str(member["nature"]), [_sp_row(member.get("sp") or {})])[0]
    return {stat: int(v) for stat, v in zip(STAT_IDS, out, strict=True)}


def _own_speed(stat: int | np.ndarray, item: str) -> int | np.ndarray:
    return stat * 3 // 2 if item in SCARF_ITEMS else stat


# ---------------------------------------------------------------------------------------
# The metagame: what the pool's teams look like to one set


def _damaging(reg: Regulation, move_id: str) -> Any:  # noqa: ANN401 - a Move or None
    """The move when it is a hit that says what the user invests in, else None."""
    move = reg.moves.get(move_id)
    if (move is None or move.category == "Status" or move.id in sp_augment.NO_OFFENSE_STAT_MOVES
            or sp_augment.effective_power(move) <= sp_augment.LIGHT_MOVE_POWER):
        return None
    return move


@dataclass(eq=False)
class MetaProfile:
    """The pool's teams as one set sees them: Speeds, attacks and defences, weighted."""

    reg: Regulation
    teams: int
    members: int
    #: Sorted distinct opposing Speed stats and the cumulative weight up to each (sum 1).
    speeds: np.ndarray
    speed_cum: np.ndarray
    #: Per damaging move of the pool: type index, physical?, base power, attacking stat
    #: (Choice multiplier in), STAB x spread x item multiplier, weight.
    atk_type: np.ndarray
    atk_phys: np.ndarray
    atk_power: np.ndarray
    atk_stat: np.ndarray
    atk_mult: np.ndarray
    atk_weight: np.ndarray
    #: Per pool member: HP, Def, SpD (Vest / Eviolite in), index into `def_types`, weight.
    def_hp: np.ndarray
    def_def: np.ndarray
    def_spd: np.ndarray
    def_type_idx: np.ndarray
    def_weight: np.ndarray
    def_types: list[tuple[str, ...]]
    phys_share: float
    spec_share: float
    intimidate_rate: float
    tailwind_rate: float
    trick_room_rate: float
    scarf_rate: float
    _eff_cache: dict[tuple[str, ...], np.ndarray] = field(default_factory=dict, repr=False)
    _def_eff_cache: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    # -- Speed ---------------------------------------------------------------------------

    def fast_coverage(self, speed: int | float) -> float:
        """Share of the pool's Speed weight a Speed of ``speed`` outspeeds (a tie counts half)."""
        lo = int(np.searchsorted(self.speeds, speed, side="left"))
        hi = int(np.searchsorted(self.speeds, speed, side="right"))
        below = float(self.speed_cum[lo - 1]) if lo > 0 else 0.0
        upto = float(self.speed_cum[hi - 1]) if hi > 0 else 0.0
        return below + 0.5 * (upto - below)

    def slow_coverage(self, speed: int | float) -> float:
        """Share it is outsped by -- what matters under Trick Room (a tie counts half)."""
        return 1.0 - self.fast_coverage(speed)

    def speed_quantile(self, q: float) -> int:
        """The Speed at which the cumulative weight first reaches ``q``."""
        idx = int(np.searchsorted(self.speed_cum, q - 1e-12, side="left"))
        return int(self.speeds[min(idx, len(self.speeds) - 1)])

    # -- type effectiveness ----------------------------------------------------------------

    def effectiveness_against(self, types: tuple[str, ...]) -> np.ndarray:
        """Per attack of the pool, the type multiplier against a defender of ``types``."""
        found = self._eff_cache.get(types)
        if found is None:
            row = np.array([self.reg.type_effectiveness(t, types) for t in self.reg.types])
            found = row[self.atk_type]
            self._eff_cache[types] = found
        return found

    def defence_effectiveness(self, move_type: str) -> np.ndarray:
        """Per pool member, the multiplier a ``move_type`` attack gets against it."""
        found = self._def_eff_cache.get(move_type)
        if found is None:
            row = np.array([self.reg.type_effectiveness(move_type, ts) for ts in self.def_types])
            found = row[self.def_type_idx]
            self._def_eff_cache[move_type] = found
        return found


def _team_flags(reg: Regulation, members: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    moves = {to_id(m) for mem in members for m in mem.get("moves") or ()}
    weathers = {WEATHER_SETTER_ABILITIES[a] for mem in members
                if (a := to_id(str(mem.get("ability") or ""))) in WEATHER_SETTER_ABILITIES}
    weathers |= {WEATHER_SETTER_MOVES[m] for m in moves if m in WEATHER_SETTER_MOVES}
    abilities = {to_id(str(mem.get("ability") or "")) for mem in members}
    return {"tailwind": "tailwind" in moves, "trickroom": "trickroom" in moves,
            "weathers": weathers, "intimidate": "intimidate" in abilities}


def _speed_scenarios(reg: Regulation, member: Mapping[str, Any], stats: np.ndarray,
                     flags: Mapping[str, Any]) -> list[tuple[int, float]]:
    """The member's Speed in each scenario with its probability (they sum to 1)."""
    item = to_id(str(member.get("item") or ""))
    ability = to_id(str(member.get("ability") or ""))
    spe = int(stats[_STAT_INDEX["spe"]])
    spe = int(_own_speed(spe, item))
    if ability in BOOSTER_ABILITIES and item == "boosterenergy" \
            and int(stats[_STAT_INDEX["spe"]]) >= int(stats[1:].max()):
        spe = spe * 3 // 2
    scenarios = [(spe, 1.0)]

    def branch(condition: bool) -> None:
        nonlocal scenarios
        if condition:
            scenarios = [(s, p * (1.0 - CONDITIONAL_UPTIME)) for s, p in scenarios] + [
                (s * 2, p * CONDITIONAL_UPTIME) for s, p in scenarios]

    branch(bool(flags["tailwind"]))
    branch(WEATHER_SPEED_ABILITIES.get(ability) in flags["weathers"])
    return scenarios


def meta_profile(reg: Regulation, teams: Sequence[Mapping[str, Any]],
                 weights: Sequence[float] | None = None) -> MetaProfile:
    """Everything the optimiser needs to know about the pool, read once.

    ``teams`` are pool-file team entries (``{"team": [...]}``); a ``weight`` key on an entry
    is its weight unless ``weights`` is given. A member whose species is not in the
    regulation is skipped. Weights are normalised; every team counts equally by default."""
    if not teams:
        raise ValueError("the metagame pool has no teams")
    raw_w = [float(weights[i]) if weights is not None else float(t.get("weight", 1.0) or 0.0)
             for i, t in enumerate(teams)]
    total_w = sum(raw_w)
    if total_w <= 0:
        raise ValueError("the metagame pool's weights sum to zero")
    type_index = {t: i for i, t in enumerate(reg.types)}

    speed_w: dict[int, float] = {}
    atk_rows: list[tuple[int, bool, int, float, float, float]] = []
    def_rows: list[tuple[float, float, float, tuple[str, ...], float]] = []
    rates = {"intimidate": 0.0, "tailwind": 0.0, "trickroom": 0.0, "scarf": 0.0}
    member_count = 0
    for entry, w_raw in zip(teams, raw_w, strict=True):
        w_team = w_raw / total_w
        members = [m for m in entry.get("team") or () if to_id(str(m.get("species") or "")) in reg.species]
        if not members:
            continue
        flags = _team_flags(reg, members)
        for key in ("intimidate", "tailwind", "trickroom"):
            rates[key] += w_team * bool(flags[key])
        rates["scarf"] += w_team * (
            sum(to_id(str(m.get("item") or "")) in SCARF_ITEMS for m in members) / len(members))
        per_member = w_team / len(members)
        for m in members:
            member_count += 1
            species = effective_species(reg, m["species"], m.get("item"))
            nature = str(m.get("nature") or "")
            if nature not in reg.natures:
                continue
            stats = final_stats(reg, species, nature, [_sp_row(m.get("sp") or {})])[0]
            item = to_id(str(m.get("item") or ""))
            for spe, p in _speed_scenarios(reg, m, stats, flags):
                speed_w[spe] = speed_w.get(spe, 0.0) + per_member * p
            hp, def_, spd = float(stats[0]), float(stats[2]), float(stats[4])
            if item == "eviolite":
                def_, spd = def_ * 1.5, spd * 1.5
            elif item == "assaultvest":
                spd *= 1.5
            def_rows.append((hp, def_, spd, species.types, per_member))
            moves = [mv for mv in (_damaging(reg, to_id(x)) for x in m.get("moves") or ()) if mv]
            for mv in moves:
                phys = mv.category == "Physical"
                a = float(stats[_STAT_INDEX["atk" if phys else "spa"]])
                if (item == "choiceband" and phys) or (item == "choicespecs" and not phys):
                    a *= 1.5
                mult = (1.5 if mv.type in species.types else 1.0) \
                    * (0.75 if mv.target in SPREAD_TARGETS else 1.0) \
                    * (1.3 if item == "lifeorb" else 1.0)
                atk_rows.append((type_index.get(mv.type, 0), phys, int(mv.base_power), a, mult,
                                 per_member / len(moves)))
    if not speed_w or not atk_rows:
        raise ValueError("the metagame pool has no usable members or no damaging moves")

    order = sorted(speed_w)
    speeds = np.array(order, dtype=np.int64)
    cum = np.cumsum([speed_w[s] for s in order])
    cum = cum / cum[-1]
    atk = list(zip(*atk_rows, strict=True))
    atk_weight = np.array(atk[5], dtype=np.float64)
    atk_phys = np.array(atk[1], dtype=bool)
    type_sets = sorted({row[3] for row in def_rows})
    set_index = {t: i for i, t in enumerate(type_sets)}
    phys_w = float(atk_weight[atk_phys].sum())
    spec_w = float(atk_weight[~atk_phys].sum())
    return MetaProfile(
        reg=reg, teams=len(teams), members=member_count, speeds=speeds, speed_cum=cum,
        atk_type=np.array(atk[0], dtype=np.int64), atk_phys=atk_phys,
        atk_power=np.array(atk[2], dtype=np.float64), atk_stat=np.array(atk[3], dtype=np.float64),
        atk_mult=np.array(atk[4], dtype=np.float64), atk_weight=atk_weight,
        def_hp=np.array([r[0] for r in def_rows]), def_def=np.array([r[1] for r in def_rows]),
        def_spd=np.array([r[2] for r in def_rows]),
        def_type_idx=np.array([set_index[r[3]] for r in def_rows], dtype=np.int64),
        def_weight=np.array([r[4] for r in def_rows]), def_types=type_sets,
        phys_share=phys_w / (phys_w + spec_w), spec_share=spec_w / (phys_w + spec_w),
        intimidate_rate=rates["intimidate"], tailwind_rate=rates["tailwind"],
        trick_room_rate=rates["trickroom"], scarf_rate=rates["scarf"],
    )


# ---------------------------------------------------------------------------------------
# Stage 1a: the bulk split


def bulk_weights(profile: MetaProfile) -> tuple[float, float]:
    """(w_phys, w_spec) a defender weighs its Def and SpD by: the pool's physical and special
    share of damaging moves, the physical one cut by the chance of an Intimidate (-1 Atk is
    2/3 of the damage)."""
    phys = profile.phys_share * (1.0 - profile.intimidate_rate / 3.0)
    spec = profile.spec_share
    return phys, spec


def _bulk_multipliers(item: str) -> tuple[float, float]:
    """(Def, SpD) multiplier the held item gives."""
    if item == "eviolite":
        return 1.5, 1.5
    if item == "assaultvest":
        return 1.0, 1.5
    return 1.0, 1.0


def survivability(hp: float, def_: float, spd: float, w_phys: float, w_spec: float,
                  def_mult: float = 1.0, spd_mult: float = 1.0) -> float:
    """Weighted harmonic bulk: the HP the set would need against one unit of mixed damage."""
    denom = w_phys / (hp * def_ * def_mult) + w_spec / (hp * spd * spd_mult)
    return 1.0 / denom if denom > 0 else float("inf")


def allocate_bulk(
    reg: Regulation, species_id: str, nature: str, budget: int, *, item: str | None = None,
    w_phys: float = 0.5, w_spec: float = 0.5, caps: Mapping[str, int] | None = None,
) -> dict[str, int]:
    """The ``(hp, def, spd)`` split of ``budget`` points that maximises `survivability`.

    Exhaustive over the integer grid (at most 33 x 33 splits), so it is exact on the real
    stat formula, floors and nature included. Assault Vest (SpD x1.5) and Eviolite (both
    x1.5) are read from ``item``; an Intimidate cut belongs in ``w_phys`` (`bulk_weights`).
    ``caps`` lowers a stat's room (default the regulation's per-stat cap). Ties go to the
    split with the most HP, then the most Def: HP is worth one stat point per point on
    every nature, and a floor that makes two splits equal makes them equal in every stat."""
    cap = reg.meta.sp_per_stat_max
    room = {s: min(cap, int((caps or {}).get(s, cap))) for s in ("hp", "def", "spd")}
    if budget < 0 or budget > sum(room.values()):
        raise ValueError(f"cannot place {budget} points in HP/Def/SpD with room {room}")
    if w_phys <= 0 and w_spec <= 0:
        w_phys = w_spec = 0.5
    species = effective_species(reg, species_id, item)
    hp_g, def_g = np.meshgrid(np.arange(room["hp"] + 1), np.arange(room["def"] + 1), indexing="ij")
    hp_g, def_g = hp_g.ravel(), def_g.ravel()
    spd_g = budget - hp_g - def_g
    keep = (spd_g >= 0) & (spd_g <= room["spd"])
    hp_g, def_g, spd_g = hp_g[keep], def_g[keep], spd_g[keep]
    rows = np.zeros((hp_g.size, len(STAT_IDS)), dtype=np.int64)
    rows[:, _STAT_INDEX["hp"]], rows[:, _STAT_INDEX["def"]], rows[:, _STAT_INDEX["spd"]] = (
        hp_g, def_g, spd_g)
    stats = final_stats(reg, species, nature, rows).astype(np.float64)
    dm, sm = _bulk_multipliers(to_id(item or ""))
    hp, df, sd = stats[:, 0], stats[:, _STAT_INDEX["def"]] * dm, stats[:, _STAT_INDEX["spd"]] * sm
    denom = w_phys / (hp * df) + w_spec / (hp * sd)
    score = 1.0 / denom
    best = np.flatnonzero(score >= score.max() * (1.0 - 1e-12))
    pick = best[np.lexsort((-def_g[best], -hp_g[best]))[0]]
    return {"hp": int(hp_g[pick]), "def": int(def_g[pick]), "spd": int(spd_g[pick])}


# ---------------------------------------------------------------------------------------
# Stage 1b: candidates for one member


@dataclass(frozen=True, slots=True)
class SpOption:
    """One spread a member may take, and where it came from."""

    sp: tuple[int, ...]
    tag: str

    def as_dict(self) -> dict[str, int]:
        return sp_augment.sp_dict(self.sp)


def _speed_sp_for(reg: Regulation, species: Species, nature: str, item: str, target: int) -> int | None:
    """Least Speed SP whose stat (Scarf in) is above ``target``, else None."""
    rows = np.zeros((reg.meta.sp_per_stat_max + 1, len(STAT_IDS)), dtype=np.int64)
    rows[:, _STAT_INDEX["spe"]] = np.arange(reg.meta.sp_per_stat_max + 1)
    spe = _own_speed(final_stats(reg, species, nature, rows)[:, _STAT_INDEX["spe"]], item)
    above = np.flatnonzero(spe > target)
    return int(above[0]) if above.size else None


def _assemble(reg: Regulation, species_id: str, nature: str, item: str, spe: int,
              offense: Mapping[str, int], w_phys: float, w_spec: float) -> tuple[int, ...] | None:
    """A full spread: Speed and offense as given (trimmed to fit), the rest by `allocate_bulk`."""
    limit, cap = reg.meta.sp_limit, reg.meta.sp_per_stat_max
    spend = {"spe": spe, **offense}
    for stat in list(offense)[::-1] + ["spe"]:  # trim the secondary offense first, Speed last
        over = sum(spend.values()) - (limit - 0)
        if over <= 0:
            break
        spend[stat] = max(0, spend[stat] - over)
    budget = limit - sum(spend.values())
    if budget > 3 * cap:
        return None
    bulk = allocate_bulk(reg, species_id, nature, budget, item=item, w_phys=w_phys, w_spec=w_spec)
    sp = {stat: 0 for stat in STAT_IDS} | spend | bulk
    return tuple(sp[stat] for stat in STAT_IDS)


def _top_up(reg: Regulation, sp: Sequence[int], dead: frozenset[str]) -> tuple[int, ...]:
    """Spends points a real spread left unspent on HP, Def and SpD (a spread under the total
    is never better than the same one with the rest in bulk)."""
    cap, left = reg.meta.sp_per_stat_max, reg.meta.sp_limit - sum(sp)
    out = list(sp)
    for stat in ("hp", "def", "spd"):
        if left <= 0 or stat in dead:
            continue
        give = min(left, cap - out[_STAT_INDEX[stat]])
        out[_STAT_INDEX[stat]] += give
        left -= give
    return tuple(out)


def metagame_sp_candidates(
    reg: Regulation, member: Mapping[str, Any], profile: MetaProfile, *, limit: int = 14,
    library: sp_augment.RealSpLibrary | None = None,
) -> list[SpOption]:
    """The compact, distinct spreads worth scoring for one member, the original first.

    Order of priority when more than ``limit`` exist: the original, then the groups are dealt
    out in turn -- speed-benchmark spreads (by ascending Speed), custom role spreads, real
    spreads, bulk-leaning variants of the benchmarks -- so one family never crowds out the
    rest. Every spread but the original totals the regulation's limit."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    sid = to_id(member["species"])
    nature = str(member["nature"])
    item = to_id(str(member.get("item") or ""))
    moves = [to_id(m) for m in member.get("moves") or ()]
    species = effective_species(reg, sid, item)
    role = sp_augment._role(reg, sid, nature, item or None, moves)  # noqa: SLF001
    cap = reg.meta.sp_per_stat_max
    dead = set(role.dead) | ({"spe"} if (role.no_spe or role.trick) else set())
    w_phys, w_spec = bulk_weights(profile)

    # Speed options: (label, SP). A min-Speed build never buys Speed.
    speed_opts: list[tuple[str, int]] = [("0", 0)]
    if role.no_spe or role.trick:
        speed_opts = [("min", 0)]
    else:
        seen = {0}
        top = int(_own_speed(int(final_stats(reg, species, nature,
                  [[0, 0, 0, 0, 0, cap]])[0][_STAT_INDEX["spe"]]), item))
        for q in SPEED_QUANTILES:
            target = profile.speed_quantile(q)
            sp_needed = _speed_sp_for(reg, species, nature, item, target)
            if sp_needed is not None and sp_needed not in seen:
                seen.add(sp_needed)
                speed_opts.append((f"p{round(q * 100)}", sp_needed))
        if cap not in seen and profile.fast_coverage(top) >= 0.25:
            speed_opts.append(("max", cap))
    speed_opts.sort(key=lambda o: o[1])

    # Offense options.
    plans: list[dict[str, int]] = [{}]
    lean: list[dict[str, int]] = []
    if role.off is not None:
        primary = role.off
        plans = [{primary: cap}]
        lean = [{primary: cap // 2}]
        prof = sp_augment.offense_profile(reg, moves)
        if prof.physical > 0 and prof.special > 0:
            other = "spa" if primary == "atk" else "atk"
            plans.append({primary: cap, other: cap // 2})

    main_group: list[SpOption] = []
    bias_group: list[SpOption] = []
    for label, spe in speed_opts:
        for plan in plans:
            sp = _assemble(reg, sid, nature, item, spe, plan, w_phys, w_spec)
            if sp is not None:
                main_group.append(SpOption(sp, f"speed:{label}" if len(plan) < 2 else f"speed:{label}+mixed"))
        for plan in lean:
            sp = _assemble(reg, sid, nature, item, spe, plan, w_phys, w_spec)
            if sp is not None:
                bias_group.append(SpOption(sp, f"speed:{label}+lean"))
        for tag, (wp, ws) in (("phys-wall", (0.8, 0.2)), ("spec-wall", (0.2, 0.8))):
            sp = _assemble(reg, sid, nature, item, spe, plans[0], wp, ws)
            if sp is not None:
                bias_group.append(SpOption(sp, f"speed:{label}+{tag}"))

    customs = [SpOption(_sp_row(c.sp), c.tag)
               for c in sp_augment.custom_sp_candidates(reg, sid, nature, item or None, moves)]
    reals: list[SpOption] = []
    if library is not None:
        res = library.resolve(sid, item or None, nature)
        for row, _count in res.dist.most_common(MAX_REAL_CANDIDATES):
            if any(row[_STAT_INDEX[s]] for s in dead):
                continue
            reals.append(SpOption(_top_up(reg, row, frozenset(dead)), res.tag or "real"))

    start = SpOption(_sp_row(member.get("sp") or {}), "baseline")
    out: list[SpOption] = [start]
    seen_rows = {start.sp}
    groups = [main_group, customs, reals, bias_group]
    cursor = [0, 0, 0, 0]
    while len(out) < limit and any(c < len(g) for c, g in zip(cursor, groups, strict=True)):
        for k, group in enumerate(groups):
            if len(out) >= limit:
                break
            while cursor[k] < len(group):
                option = group[cursor[k]]
                cursor[k] += 1
                if option.sp not in seen_rows and _legal(reg, option.sp):
                    seen_rows.add(option.sp)
                    out.append(option)
                    break
    return out


def _legal(reg: Regulation, sp: Sequence[int]) -> bool:
    return all(0 <= v <= reg.meta.sp_per_stat_max for v in sp) and sum(sp) <= reg.meta.sp_limit


# ---------------------------------------------------------------------------------------
# Stage 2: scorers


class Scorer(Protocol):
    """Scores a team (a list of pool-file members) against the metagame; higher is better."""

    name: str

    def score(self, team: Sequence[Mapping[str, Any]]) -> float: ...


@dataclass(frozen=True, slots=True)
class MemberEval:
    """The heuristic's reading of one member."""

    species: str
    stats: dict[str, int]
    #: Share of the metagame's Speed weight outsped (the report's "beat %").
    speed_beat: float
    speed: float
    bulk: float
    offense: float
    score: float


class BulkSpeedHeuristicScorer:
    """An analytic, GPU-free proxy: per member, speed-tier coverage, survivability against
    the pool's attacks and damage against the pool's defences, averaged over the team.

    Speed: the share of the pool's Speed weight outsped (``fast``) -- or outsped *by* (a
    Trick Room user or a Speed-lowering nature), a blend by the chance a Trick Room is up for
    everyone else, and our own Tailwind (when the team has it) doubles Speed part of the
    time. Bulk: the mean over the pool's damaging moves of ``1 - damage / HP`` (one hit,
    mean roll, capped at a KO), Assault Vest / Eviolite and the pool's Intimidate rate in.
    Offense: the mean over the pool's members of the best move's ``damage / HP`` (capped).

    It is a proxy: additive over members and blind to selection, abilities and field
    effects beyond the ones named. It exists to rank spreads instantly and to pre-filter for
    the solver, not to be believed to the third decimal."""

    name = "heuristic"

    def __init__(self, reg: Regulation, profile: MetaProfile) -> None:
        self.reg = reg
        self.profile = profile
        self._cache: dict[tuple[Any, ...], MemberEval] = {}

    # -- one member ----------------------------------------------------------------------

    def evaluate_member(self, member: Mapping[str, Any], *, own_tailwind: bool = False) -> MemberEval:
        key = (to_id(member["species"]), to_id(str(member.get("item") or "")),
               str(member["nature"]), _sp_row(member.get("sp") or {}),
               tuple(to_id(m) for m in member.get("moves") or ()), own_tailwind)
        found = self._cache.get(key)
        if found is None:
            found = self._evaluate(member, own_tailwind)
            self._cache[key] = found
        return found

    def _evaluate(self, member: Mapping[str, Any], own_tailwind: bool) -> MemberEval:
        reg, prof = self.reg, self.profile
        item = to_id(str(member.get("item") or ""))
        species = effective_species(reg, member["species"], item)
        nature = str(member["nature"])
        moves = [to_id(m) for m in member.get("moves") or ()]
        stats = final_stats(reg, species, nature, [_sp_row(member.get("sp") or {})])[0]
        named = {s: int(v) for s, v in zip(STAT_IDS, stats, strict=True)}

        # Speed.
        spe = int(_own_speed(named["spe"], item))
        minus = reg.natures[nature].minus
        slow_mode = "trickroom" in moves or minus == "spe"
        beat = prof.fast_coverage(spe)
        if slow_mode:
            speed = prof.slow_coverage(spe)
        else:
            fast = beat
            if own_tailwind:
                fast = (1 - OWN_TAILWIND_UPTIME) * fast + OWN_TAILWIND_UPTIME * prof.fast_coverage(2 * spe)
            room = prof.trick_room_rate * CONDITIONAL_UPTIME
            speed = (1 - room) * fast + room * (1 - fast)

        # Bulk: one hit from each of the pool's damaging moves.
        dm, sm = _bulk_multipliers(item)
        hp = float(named["hp"])
        defence = np.where(prof.atk_phys, named["def"] * dm, named["spd"] * sm)
        intim = np.where(prof.atk_phys, 1.0 - prof.intimidate_rate / 3.0, 1.0)
        eff = prof.effectiveness_against(species.types)
        dmg = ((22.0 * prof.atk_power * prof.atk_stat * intim / defence) / 50.0 + 2.0) \
            * prof.atk_mult * eff * MEAN_ROLL
        bulk = float((prof.atk_weight * (1.0 - np.minimum(1.0, dmg / hp))).sum() / prof.atk_weight.sum())

        # Offense: our best move against each of the pool's members.
        hits = [mv for mv in (_damaging(reg, m) for m in moves) if mv]
        offense = 0.0
        if hits:
            best = np.zeros(prof.def_hp.shape[0])
            for mv in hits:
                phys = mv.category == "Physical"
                a = float(named["atk" if phys else "spa"])
                if (item == "choiceband" and phys) or (item == "choicespecs" and not phys):
                    a *= 1.5
                mult = (1.5 if mv.type in species.types else 1.0) \
                    * (0.75 if mv.target in SPREAD_TARGETS else 1.0) * (1.3 if item == "lifeorb" else 1.0)
                d = prof.def_def if phys else prof.def_spd
                eff_def = prof.defence_effectiveness(mv.type)
                dealt = ((22.0 * mv.base_power * a / d) / 50.0 + 2.0) * mult * eff_def * MEAN_ROLL
                best = np.maximum(best, np.minimum(1.0, dealt / prof.def_hp))
            offense = float((prof.def_weight * best).sum() / prof.def_weight.sum())

        w_speed, w_bulk, w_off = WEIGHTS_ATTACKER if hits else WEIGHTS_SUPPORT
        total = w_speed * speed + w_bulk * bulk + w_off * offense
        return MemberEval(species=species.name, stats=named, speed_beat=beat, speed=float(speed),
                          bulk=bulk, offense=offense, score=float(total))

    # -- a team --------------------------------------------------------------------------

    def breakdown(self, team: Sequence[Mapping[str, Any]]) -> list[MemberEval]:
        tailwind = any("tailwind" in {to_id(m) for m in mem.get("moves") or ()} for mem in team)
        return [self.evaluate_member(mem, own_tailwind=tailwind) for mem in team]

    def score(self, team: Sequence[Mapping[str, Any]]) -> float:
        evals = self.breakdown(team)
        return float(sum(e.score for e in evals) / len(evals))


@dataclass(frozen=True, slots=True)
class OpponentSheet:
    """One metagame team as the selection solver reads it."""

    id: str
    weight: float
    sets: tuple[Any, ...]  # SampledSet


def opponent_sheets(
    reg: Regulation, teams: Sequence[Mapping[str, Any]],
) -> tuple[list[OpponentSheet], list[str]]:
    """The pool's teams that pass the roster checks as sheets, and the ids that did not."""
    from .teams import TeamError, roster_from_data

    out: list[OpponentSheet] = []
    skipped: list[str] = []
    for i, entry in enumerate(teams):
        tid = str(entry.get("id", f"meta{i}"))
        try:
            roster = roster_from_data(entry, default_id=tid, reg=reg)
        except (TeamError, KeyError, ValueError):
            skipped.append(tid)
            continue
        out.append(OpponentSheet(tid, float(entry.get("weight", 1.0) or 0.0), tuple(roster.sets)))
    return out, skipped


def subsample_indices(n: int, m: int, seed: int) -> list[int]:
    """``m`` of ``n`` indices, drawn without replacement from ``seed``, sorted (all of them
    when ``m`` is 0 or at least ``n``). The same seed gives the same sample."""
    if m <= 0 or m >= n:
        return list(range(n))
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(n, size=m, replace=False))


class SelectionValueScorer:
    """The team's mean selection-game value against the pool.

    For each opponent sheet, `selection.solve_selection` solves the 90 x 90 selection game
    (our six against theirs, the leaf ``evaluate`` scoring each turn-1 position) and the
    equilibrium value is the candidate's win probability; the score is their weighted mean.
    ``solve`` is the solver (swap it for a stub in a test). Results are cached per team."""

    name = "selection"

    def __init__(self, reg: Regulation, opponents: Sequence[OpponentSheet],
                 evaluate: Callable[..., Any] | None, *,
                 solve: Callable[..., Any] | None = None) -> None:
        if not opponents:
            raise ValueError("no opponent sheets to solve against")
        self.reg = reg
        self.opponents = list(opponents)
        self.evaluate = evaluate
        self._solve = solve
        self._cache: dict[str, float] = {}
        self.solves = 0

    def score(self, team: Sequence[Mapping[str, Any]]) -> float:
        import json

        from .teams import roster_from_data

        key = json.dumps([[m.get("species"), m.get("item"), m.get("nature"),
                           sorted((m.get("sp") or {}).items()), m.get("moves")] for m in team],
                         sort_keys=True, default=str)
        found = self._cache.get(key)
        if found is not None:
            return found
        ours = roster_from_data({"id": "candidate", "team": list(team)}, default_id="candidate",
                                reg=self.reg).sets
        solve = self._solve
        if solve is None:
            from .selection import solve_selection as solve
        from .selection import SpreadClass

        total = weight = 0.0
        for opp in self.opponents:
            analysis = solve(self.reg, ours,
                             [SpreadClass(weight=1.0, sets=tuple(opp.sets), label="sheet")],
                             self.evaluate)
            total += opp.weight * float(analysis.value)
            weight += opp.weight
            self.solves += 1
        found = total / weight
        self._cache[key] = found
        return found


# ---------------------------------------------------------------------------------------
# Stage 2: coordinate ascent


@dataclass(frozen=True, slots=True)
class SlotChange:
    round: int
    slot: int
    species: str
    before: tuple[int, ...]
    after: tuple[int, ...]
    tag: str
    score_before: float
    score_after: float


@dataclass(slots=True)
class OptimizeResult:
    """What `optimize_team_sp` found: the optimised members and how it got there."""

    members: list[dict[str, Any]]
    baseline_score: float
    score: float
    history: list[SlotChange]
    #: The team's score after each round (the baseline first), non-decreasing.
    round_scores: list[float]
    rounds_run: int
    converged: bool
    evaluations: int

    @property
    def delta(self) -> float:
        return self.score - self.baseline_score

    @property
    def changed_slots(self) -> list[int]:
        return sorted({c.slot for c in self.history})


def _with_sp(team: Sequence[Mapping[str, Any]], slot: int, sp: tuple[int, ...]) -> list[dict[str, Any]]:
    out = [dict(m) for m in team]
    out[slot]["sp"] = sp_augment.sp_dict(sp)
    return out


def _prefiltered(prefilter: Scorer, team: Sequence[Mapping[str, Any]], slot: int,
                 options: Sequence[SpOption], top: int) -> list[SpOption]:
    """The ``top`` options the cheap scorer likes best (ties keep the candidate order)."""
    scored = [(prefilter.score(_with_sp(team, slot, o.sp)), i, o) for i, o in enumerate(options)]
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [o for _s, _i, o in scored[:top]]


def optimize_team_sp(
    members: Sequence[Mapping[str, Any]],
    candidates: Sequence[Sequence[SpOption]],
    scorer: Scorer,
    *,
    rounds: int = 2,
    label: str = "metagame",
    prefilter: Scorer | None = None,
    prefilter_top: int = 0,
) -> OptimizeResult:
    """Coordinate ascent over the six slots' candidate spreads.

    Each round visits slots 0..5; a slot tries every candidate (the others held) and takes
    the best one that scores *strictly* above the current spread, so the score never falls and
    the run is deterministic. It stops after ``rounds`` rounds, or at the first round that
    changes nothing. With ``prefilter`` and ``prefilter_top``, a slot's candidates are ranked
    by the cheap scorer first and only the top ``prefilter_top`` reach ``scorer``.

    The result's members are copies of the input in which only a changed member differs: its
    ``sp`` and ``spSource = "optimized:<label>"``. A member that ends where it began is left
    untouched, tag included."""
    if len(candidates) != len(members):
        raise ValueError("one candidate list per member")
    if rounds < 1:
        raise ValueError("rounds must be at least 1")
    original = [copy.deepcopy(dict(m)) for m in members]
    current = [_sp_row(m.get("sp") or {}) for m in original]
    team = [dict(m) for m in original]
    evaluations = 1
    baseline = float(scorer.score(team))
    best_score = baseline
    history: list[SlotChange] = []
    round_scores = [baseline]
    converged = False
    rounds_run = 0
    for rnd in range(1, rounds + 1):
        rounds_run = rnd
        improved = False
        for slot in range(len(team)):
            options = [o for o in candidates[slot] if o.sp != current[slot]]
            if prefilter is not None and prefilter_top > 0 and len(options) > prefilter_top:
                options = _prefiltered(prefilter, team, slot, options, prefilter_top)
            winner: SpOption | None = None
            winner_score = best_score
            for option in options:
                evaluations += 1
                s = float(scorer.score(_with_sp(team, slot, option.sp)))
                if s > winner_score + SCORE_EPS:
                    winner, winner_score = option, s
            if winner is not None:
                history.append(SlotChange(
                    rnd, slot, str(team[slot].get("species")), current[slot], winner.sp,
                    winner.tag, best_score, winner_score))
                team = _with_sp(team, slot, winner.sp)
                current[slot] = winner.sp
                best_score = winner_score
                improved = True
        round_scores.append(best_score)
        if not improved:
            converged = True
            break
    result_members = copy.deepcopy(original)
    for slot, member in enumerate(result_members):
        if current[slot] != _sp_row(original[slot].get("sp") or {}):
            member["sp"] = sp_augment.sp_dict(current[slot])
            member["spSource"] = f"{OPT_TAG_PREFIX}{label}"
    return OptimizeResult(result_members, baseline, best_score, history, round_scores,
                          rounds_run, converged, evaluations)


# ---------------------------------------------------------------------------------------
# Provenance and reporting


def describe_slots(reg: Regulation, profile: MetaProfile, members: Sequence[Mapping[str, Any]],
                   ) -> list[dict[str, Any]]:
    """Per member: the spread, Lv 50 stats and the share of the metagame's Speed it outspeeds."""
    rows = []
    for mem in members:
        stats = member_stats(reg, mem)
        spe = int(_own_speed(stats["spe"], to_id(str(mem.get("item") or ""))))
        rows.append({
            "species": mem["species"], "sp": sp_augment.sp_dict(_sp_row(mem.get("sp") or {})),
            "stats": stats, "speed": spe,
            "speedBeatPct": round(100.0 * profile.fast_coverage(spe), 1),
        })
    return rows


def spoptimize_record(
    result: OptimizeResult, reg: Regulation, profile: MetaProfile, before: Sequence[Mapping[str, Any]],
    *, label: str, scorer: Scorer, meta: Mapping[str, Any], settings: Mapping[str, Any],
) -> dict[str, Any]:
    """The ``source.spOptimize`` summary an optimised team carries."""
    pre = describe_slots(reg, profile, before)
    post = describe_slots(reg, profile, result.members)
    slots = []
    for i, (b, a) in enumerate(zip(pre, post, strict=True)):
        slots.append({"slot": i, "species": b["species"], "changed": b["sp"] != a["sp"],
                      "before": b, "after": a})
    return {
        "tool": "tools/optimize_sp.py", "label": label, "scorer": scorer.name,
        "baselineScore": round(result.baseline_score, 6), "score": round(result.score, 6),
        "delta": round(result.delta, 6), "roundScores": [round(s, 6) for s in result.round_scores],
        "roundsRun": result.rounds_run, "converged": result.converged,
        "evaluations": result.evaluations, "meta": dict(meta), "settings": dict(settings),
        "slots": slots,
        "changes": [{"round": c.round, "slot": c.slot, "species": c.species,
                     "before": sp_augment.sp_dict(c.before), "after": sp_augment.sp_dict(c.after),
                     "tag": c.tag, "scoreBefore": round(c.score_before, 6),
                     "scoreAfter": round(c.score_after, 6)} for c in result.history],
    }


def _sp_text(sp: Mapping[str, int]) -> str:
    return "/".join(f"{sp.get(s, 0)}" for s in STAT_IDS)


def format_report(record: Mapping[str, Any]) -> str:
    """The human-readable table: per member, old and new spread (hp/atk/def/spa/spd/spe),
    Lv 50 stats, Speed and the share of the metagame it outspeeds."""
    lines = [
        f"scorer {record['scorer']}: {record['baselineScore']:.4f} -> {record['score']:.4f} "
        f"({record['delta']:+.4f}); {record['roundsRun']} round(s), "
        f"{'converged' if record['converged'] else 'round limit'}, {record['evaluations']} evaluations",
        "slot species        SP hp/atk/def/spa/spd/spe        stats hp/atk/def/spa/spd/spe    spe  beat%",
    ]
    for s in record["slots"]:
        for tag, row in (("old", s["before"]), ("new", s["after"])):
            if tag == "new" and not s["changed"]:
                continue
            stats = "/".join(str(row["stats"][k]) for k in STAT_IDS)
            lines.append(f"{s['slot']:>3} {row['species']:<13}{tag} {_sp_text(row['sp']):<31}"
                         f"{stats:<37}{row['speed']:>4} {row['speedBeatPct']:>5.1f}")
        if not s["changed"]:
            lines[-1] += "  (kept)"
    return "\n".join(lines)
