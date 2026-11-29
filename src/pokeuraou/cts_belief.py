"""CTS (Closed Team Sheet) belief engine and multi-world Bayesian solver.

Builds progressive per-turn opponent set beliefs from tournament field data
(`rankedentry.FieldPrior` + `SetBelief.observe`), narrows candidate sets using
every partial observation recorded up to turn ``t`` (revealed moves, items,
abilities, Mega Evolution, and physical-vs-special move hints), and solves a
true Harsanyi Bayesian zero-sum game (`equilibrium.solve_bayesian`) over the
top weighted plausible opponent worlds when active opponent sets are uncertain.
"""

from __future__ import annotations

import functools
import itertools
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from .equilibrium import solve_bayesian
from .position import MoveSlot, Position
from .priors import SampledSet
from .rankedentry import Candidate, FieldPrior, Observation, RankedError, UnknownSpecies, neutral_spread
from .regulation import STAT_IDS, Regulation, to_id
from .selfplay import _set_json
from .stats import nature_multipliers, stats_from_sp
from .teams import Roster


@functools.lru_cache(maxsize=4)
def get_field_prior(format_id: str) -> FieldPrior | None:
    """Load and cache `FieldPrior` (tournament standings + spread pool) for a regulation."""
    from .regulation import load_regulation

    try:
        reg = load_regulation(format_id)
        return FieldPrior.load(reg)
    except Exception:  # noqa: BLE001
        return None


def _base_species(reg: Regulation, sid: str) -> str:
    sp = reg.species.get(sid)
    if sp is not None and sp.is_mega and sp.changes_from:
        return to_id(sp.changes_from)
    return sid


def _mega_stone_for(reg: Regulation, base_sid: str) -> str | None:
    for iid, item in reg.items.items():
        if item.mega_stone and base_sid in {to_id(k) for k in item.mega_stone}:
            return iid
    return None


def extract_turn_observations(
    match: dict[str, Any],
    reg: Regulation,
    up_to_decision_idx: int,
) -> dict[str, dict[str, Any]]:
    """Collect strictly causal opponent observations revealed BEFORE ``up_to_decision_idx``.

    Reads prior turns' timelines (`0 .. up_to_decision_idx - 1`) so turn 1 never
    peeks at moves revealed on turn 3. Also captures start-of-turn Mega / active
    status on ``up_to_decision_idx`` itself.
    """
    obs: dict[str, dict[str, Any]] = {}

    def _entry(raw_sp: str) -> dict[str, Any]:
        sid = _base_species(reg, to_id(raw_sp))
        return obs.setdefault(
            sid,
            {"moves": [], "ability": None, "item": None, "mega": False, "itemConsumed": False},
        )

    decisions = match.get("decisions") or []
    # 1. Events from strictly earlier turns (causal: already happened before this decision)
    for d in decisions[: max(0, up_to_decision_idx)]:
        for node in d.get("timeline") or []:
            side = node.get("side")
            kind = node.get("kind")
            actor = node.get("actor")
            if side == "opponent" and actor:
                ent = _entry(str(actor))
                if kind == "action" and node.get("move"):
                    mv = to_id(str(node["move"]))
                    if mv in reg.moves and mv not in ent["moves"]:
                        ent["moves"].append(mv)
                elif kind == "mega":
                    ent["mega"] = True
            for eff in node.get("effects") or []:
                if eff.get("side") != "opponent" or not eff.get("target"):
                    continue
                ent = _entry(str(eff["target"]))
                ek = eff.get("kind")
                if ek == "ability" and eff.get("ability"):
                    ab = to_id(str(eff["ability"]))
                    if ab in reg.abilities:
                        ent["ability"] = ab
                elif ek == "item" and eff.get("item"):
                    it = to_id(str(eff["item"]))
                    if it in reg.items:
                        ent["item"] = it
                        if eff.get("consumed"):
                            ent["itemConsumed"] = True
                elif ek == "mega-done":
                    ent["mega"] = True

    # 2. Only merge match.observed.opponent when this is a single-turn live snapshot (no timeline)
    if up_to_decision_idx == 0 and len(decisions) == 1 and not any(d.get("timeline") for d in decisions):
        for raw_sp, info in (match.get("observed") or {}).get("opponent", {}).items():
            if not isinstance(info, dict):
                continue
            ent = _entry(raw_sp)
            for mv in info.get("moves") or []:
                mid = to_id(str(mv))
                if mid in reg.moves and mid not in ent["moves"]:
                    ent["moves"].append(mid)
            if info.get("ability"):
                ent["ability"] = to_id(str(info["ability"]))
            if info.get("item"):
                ent["item"] = to_id(str(info["item"]))
            if info.get("mega"):
                ent["mega"] = True

    # 3. Check current turn's own board for already-Mega state
    if 0 <= up_to_decision_idx < len(decisions):
        pos_d = decisions[up_to_decision_idx].get("position") or {}
        sides = pos_d.get("sides") or []
        if len(sides) >= 2:
            for mon in sides[1].get("pokemon") or []:
                if mon.get("isMega"):
                    _entry(str(mon.get("baseSpecies") or mon.get("species") or ""))["mega"] = True

    return obs


@dataclass
class CtsCandidateSet:
    """One plausible full set for an opponent species with posterior probability."""

    index: int
    prob: float
    count: int
    sampled: SampledSet
    source: str  # "tournament" | "pool" | "override" | "fitted"


@dataclass
class SpeciesCtsBelief:
    """Full CTS belief breakdown for one opponent species at a given turn."""

    species: str
    overlap_tier: int
    prior_count: int
    consistent_count: int
    observed_moves: list[str]
    observed_ability: str | None
    observed_item: str | None
    observed_mega: bool
    override_active: bool
    candidates: list[CtsCandidateSet]
    move_probs: list[dict[str, Any]]
    item_probs: list[dict[str, Any]]
    ability_probs: list[dict[str, Any]]

    def to_json(self) -> dict[str, Any]:
        return {
            "species": self.species,
            "overlapTier": self.overlap_tier,
            "priorCount": self.prior_count,
            "consistentCount": self.consistent_count,
            "observedMoves": self.observed_moves,
            "observedAbility": self.observed_ability,
            "observedItem": self.observed_item,
            "observedMega": self.observed_mega,
            "overrideActive": self.override_active,
            "candidates": [
                {
                    "index": c.index,
                    "prob": round(c.prob, 4),
                    "count": c.count,
                    "source": c.source,
                    "ability": c.sampled.ability,
                    "item": c.sampled.item,
                    "nature": c.sampled.nature,
                    "moves": list(c.sampled.moves),
                    "sp": dict(c.sampled.sp),
                }
                for c in self.candidates
            ],
            "moveProbs": self.move_probs,
            "itemProbs": self.item_probs,
            "abilityProbs": self.ability_probs,
        }


def _fit_spread_for_moves(
    reg: Regulation,
    prior: FieldPrior | None,
    species_id: str,
    nature: str,
    moves: Sequence[str],
) -> tuple[str, dict[str, int]]:
    """Choose a matching spread & nature; if observed moves are clearly physical/special, align nature."""
    phys = sum(
        1 for m in moves if (mv := reg.moves.get(m)) is not None and mv.category == "Physical"
    )
    spec = sum(
        1 for m in moves if (mv := reg.moves.get(m)) is not None and mv.category == "Special"
    )
    adj_nature = nature
    nat_obj = reg.natures.get(nature)
    if phys >= 2 and spec == 0 and nat_obj and nat_obj.minus == "atk":
        adj_nature = "Jolly" if nat_obj.plus == "spe" else "Adamant"
    elif spec >= 2 and phys == 0 and nat_obj and nat_obj.minus == "spa":
        adj_nature = "Timid" if nat_obj.plus == "spe" else "Modest"

    if prior is not None:
        sp, _src, _n = prior._spread(species_id, adj_nature)  # noqa: SLF001
        return adj_nature, sp
    return adj_nature, neutral_spread(reg, species_id)


def _candidate_to_sampled(
    reg: Regulation,
    prior: FieldPrior | None,
    species_id: str,
    cand: Candidate,
    obs_moves: Sequence[str],
    obs_ability: str | None,
    obs_item: str | None,
    obs_mega: bool,
) -> SampledSet:
    ability = obs_ability or cand.ability
    if not ability:
        ability = (
            prior._ability_mode(species_id) if prior is not None else None  # noqa: SLF001
        ) or (to_id(reg.species[species_id].abilities[0]) if reg.species[species_id].abilities else "")
    item = obs_item or cand.item
    if obs_mega and (not item or not (reg.items.get(item) and reg.items[item].mega_stone)):
        stone = _mega_stone_for(reg, species_id)
        if stone:
            item = stone

    moves: list[str] = []
    for mv in obs_moves:
        if mv in reg.moves and mv not in moves:
            moves.append(mv)
    for mv in cand.moves:
        if mv in reg.moves and mv not in moves and len(moves) < 4:
            moves.append(mv)
    if not moves:
        moves = ["protect"] if "protect" in reg.moves else [next(iter(reg.moves))]

    nature, sp = _fit_spread_for_moves(reg, prior, species_id, cand.nature or "Serious", moves)
    return SampledSet(
        species=species_id,
        ability=to_id(ability),
        item=item,
        nature=nature,
        sp=sp,
        moves=moves[:4],
    )


def build_species_belief(
    reg: Regulation,
    prior: FieldPrior | None,
    species_id: str,
    foe_six: Sequence[str],
    obs_dict: dict[str, Any] | None = None,
    override: dict[str, Any] | None = None,
    fallback_sheet_mon: dict[str, Any] | None = None,
    max_candidates: int = 3,
) -> SpeciesCtsBelief:
    """Build posterior CTS belief and top-K candidate sets for one opponent species."""
    base_sid = _base_species(reg, to_id(species_id))
    obs_d = obs_dict or {}
    obs_moves = [to_id(str(m)) for m in (obs_d.get("moves") or []) if to_id(str(m)) in reg.moves]
    obs_ability = to_id(str(obs_d["ability"])) if obs_d.get("ability") else None
    obs_item = to_id(str(obs_d["item"])) if obs_d.get("item") else None
    obs_mega = bool(obs_d.get("mega"))
    if obs_mega and not obs_item:
        obs_item = _mega_stone_for(reg, base_sid)

    overlap_tier = 1
    prior_count = 0
    consistent_count = 0
    members: tuple[Any, ...] = ()
    ranked: list[Candidate] = []

    if prior is not None and base_sid in prior.entries:
        try:
            sb = prior.belief(base_sid, [to_id(s) for s in foe_six])
            overlap_tier = sb.overlap
            prior_count = len(sb.members)
            # Filter strictly by observed facts; if composition-tier empties, widen to full species marginal
            obs_obj = Observation(
                moves=frozenset(obs_moves),
                item=obs_item,
                ability=obs_ability,
            )
            narrowed = sb.observe(obs_obj)
            if not narrowed.members and prior_count > 0:
                full_sb = prior.belief(base_sid, None)
                narrowed = full_sb.observe(obs_obj)
                if narrowed.members:
                    overlap_tier = 1
                    prior_count = len(full_sb.members)
            if not narrowed.members and obs_moves:
                # Partial fallback: relax item/ability first, or score by max move overlap
                full_sb = prior.belief(base_sid, None)
                narrowed = full_sb.observe(Observation(moves=frozenset(obs_moves)))
                if not narrowed.members:
                    narrowed = sb
            members = narrowed.members
            consistent_count = len(members)
            ranked = narrowed.candidates()
        except (UnknownSpecies, RankedError):
            members = ()
            ranked = []

    # Marginal posterior probabilities over moves / items / abilities from consistent members
    total_m = max(len(members), 1)
    mv_counter: Counter[str] = Counter()
    it_counter: Counter[str] = Counter()
    ab_counter: Counter[str] = Counter()
    for mem in members:
        for m in mem.moves:
            mv_counter[m] += 1
        if mem.item:
            it_counter[mem.item] += 1
        if mem.ability:
            ab_counter[mem.ability] += 1

    # Build top-K distinct whole-set candidates
    candidates: list[CtsCandidateSet] = []
    if ranked:
        top_ranked = ranked[:max_candidates]
        top_sum = sum(c.count for c in top_ranked) or 1
        for idx, cand in enumerate(top_ranked):
            sampled = _candidate_to_sampled(
                reg, prior, base_sid, cand, obs_moves, obs_ability, obs_item, obs_mega,
            )
            candidates.append(
                CtsCandidateSet(
                    index=idx,
                    prob=cand.count / top_sum,
                    count=cand.count,
                    sampled=sampled,
                    source="tournament" if consistent_count > 0 else "fitted",
                )
            )
    elif fallback_sheet_mon is not None:
        sp_map = {k: int((fallback_sheet_mon.get("sp") or {}).get(k, 0)) for k in STAT_IDS}
        fb_mvs = [to_id(str(m)) for m in (fallback_sheet_mon.get("moves") or [])]
        mvs = list(dict.fromkeys(obs_moves + fb_mvs))
        fb_item = to_id(str(fallback_sheet_mon["item"])) if fallback_sheet_mon.get("item") else None
        sampled = SampledSet(
            species=base_sid,
            ability=obs_ability or to_id(str(fallback_sheet_mon.get("ability") or "")),
            item=obs_item or fb_item,
            nature=str(fallback_sheet_mon.get("nature") or "Serious"),
            sp=sp_map,
            moves=mvs[:4],
        )
        candidates.append(CtsCandidateSet(index=0, prob=1.0, count=0, sampled=sampled, source="pool"))

    # Apply manual user override if present (pins candidateIndex or custom fields at 100% weight!)
    override_active = False
    if override and isinstance(override, dict) and candidates:
        override_active = True
        pick_idx = override.get("candidateIndex")
        base_set = (
            candidates[int(pick_idx)].sampled
            if isinstance(pick_idx, int) and 0 <= pick_idx < len(candidates)
            else candidates[0].sampled
        )
        ov_moves = [to_id(str(m)) for m in (override.get("moves") or []) if to_id(str(m)) in reg.moves]
        ov_item = (
            to_id(str(override["item"]))
            if override.get("item") and to_id(str(override["item"])) in reg.items
            else (None if "item" in override and not override["item"] else base_set.item)
        )
        ov_ab = (
            to_id(str(override["ability"]))
            if override.get("ability") and to_id(str(override["ability"])) in reg.abilities
            else base_set.ability
        )
        ov_nat = (
            str(override["nature"])
            if override.get("nature") and str(override["nature"]) in reg.natures
            else base_set.nature
        )
        pinned_set = SampledSet(
            species=base_sid,
            ability=ov_ab,
            item=ov_item,
            nature=ov_nat,
            sp=dict(base_set.sp),
            moves=(ov_moves[:4] if ov_moves else list(base_set.moves)),
        )
        # Put pinned set first at prob=1.0 while keeping alternatives visible for one-tap switching
        candidates = [
            CtsCandidateSet(index=0, prob=1.0, count=0, sampled=pinned_set, source="override"),
            *[
                CtsCandidateSet(
                    index=i + 1,
                    prob=round(c.prob, 4),
                    count=c.count,
                    sampled=c.sampled,
                    source=c.source,
                )
                for i, c in enumerate(candidates)
            ],
        ]

    # Build clean marginal probability lists (confirmed facts always 1.0 & tagged confirmed=True)
    move_probs: list[dict[str, Any]] = []
    seen_mv: set[str] = set()
    for mv in obs_moves:
        move_probs.append({"id": mv, "prob": 1.0, "confirmed": True})
        seen_mv.add(mv)
    for mv, cnt in mv_counter.most_common(8):
        if mv in seen_mv or mv not in reg.moves:
            continue
        p = round(cnt / total_m, 3)
        if p >= 0.08:
            move_probs.append({"id": mv, "prob": p, "confirmed": False})
            seen_mv.add(mv)
    if not move_probs and candidates:
        for mv in candidates[0].sampled.moves:
            move_probs.append({"id": mv, "prob": 1.0, "confirmed": mv in obs_moves})

    item_probs: list[dict[str, Any]] = []
    if obs_item:
        item_probs.append({"id": obs_item, "prob": 1.0, "confirmed": True})
    else:
        for it, cnt in it_counter.most_common(4):
            p = round(cnt / total_m, 3)
            if p >= 0.08:
                item_probs.append({"id": it, "prob": p, "confirmed": False})

    ability_probs: list[dict[str, Any]] = []
    if obs_ability:
        ability_probs.append({"id": obs_ability, "prob": 1.0, "confirmed": True})
    else:
        for ab, cnt in ab_counter.most_common(3):
            p = round(cnt / total_m, 3)
            if p >= 0.08:
                ability_probs.append({"id": ab, "prob": p, "confirmed": False})

    return SpeciesCtsBelief(
        species=base_sid,
        overlap_tier=overlap_tier,
        prior_count=prior_count,
        consistent_count=consistent_count,
        observed_moves=obs_moves,
        observed_ability=obs_ability,
        observed_item=obs_item,
        observed_mega=obs_mega,
        override_active=override_active,
        candidates=candidates,
        move_probs=move_probs[:6],
        item_probs=item_probs[:4],
        ability_probs=ability_probs[:3],
    )


def build_match_cts_belief(
    match: dict[str, Any],
    reg: Regulation,
    dec_idx: int,
    *,
    prior: FieldPrior | None = None,
) -> dict[str, SpeciesCtsBelief]:
    """Build per-species CTS belief for all 6 opponent species at turn ``dec_idx``."""
    fp = prior if prior is not None else get_field_prior(reg.meta.format_id)
    foe_six = [to_id(s) for s in (match.get("foeSix") or [])]
    obs_map = extract_turn_observations(match, reg, dec_idx)
    overrides = match.get("ctsOverrides") or {}
    sheet_by_sp = {
        to_id(str(m.get("species") or "")): m
        for m in ((match.get("teamSheets") or [{}, {}])[1].get("sheet") or [])
    }

    out: dict[str, SpeciesCtsBelief] = {}
    for sid in foe_six:
        if sid not in reg.species:
            continue
        out[sid] = build_species_belief(
            reg,
            fp,
            sid,
            foe_six,
            obs_dict=obs_map.get(sid),
            override=overrides.get(sid),
            fallback_sheet_mon=sheet_by_sp.get(sid),
        )
    return out


def _apply_set_to_mon(reg: Regulation, mon: Any, sset: SampledSet) -> None:
    """Update an opponent `Pokemon` inside a copied `Position` to match a CTS candidate set."""
    prev_frac = (mon.hp / max(mon.maxhp, 1)) if not mon.fainted else 0.0
    was_hp1 = mon.hp == 1 and not mon.fainted

    sp_entry = reg.species.get(mon.species) or reg.species.get(sset.species)
    base = np.array(
        [getattr(sp_entry.base_stats, k, 80) for k in STAT_IDS] if sp_entry else [80] * 6,
        dtype=np.int64,
    )
    sp_vec = np.array([int(sset.sp.get(k, 0)) for k in STAT_IDS], dtype=np.int64)
    nat_num = nature_multipliers(reg, [sset.nature or "Serious"])[0]
    new_maxhp = int(stats_from_sp(reg, base, sp_vec, nat_num, level=mon.level)[0, 0])

    mon.nature = sset.nature
    mon.sp = dict(sset.sp)
    if not mon.is_mega:
        mon.ability = sset.ability
    if mon.item is not None or not mon.fainted:
        # Preserve consumed-item state (item=None when base_item was already spent)
        if mon.item is None and mon.base_item is not None:
            mon.base_item = sset.item
        else:
            mon.item = sset.item
            mon.base_item = sset.item
    mon.maxhp = new_maxhp
    if mon.fainted:
        mon.hp = 0
    elif was_hp1:
        mon.hp = 1
    else:
        mon.hp = max(1, min(new_maxhp, int(round(prev_frac * new_maxhp))))

    # Preserve PP on already-known moves while swapping unrevealed slots to candidate moves
    old_pp = {m.id: m for m in mon.moves}
    new_moves: list[MoveSlot] = []
    for mv_id in sset.moves[:4]:
        if mv_id in old_pp:
            new_moves.append(old_pp[mv_id])
        else:
            mv_obj = reg.moves.get(mv_id)
            maxpp = int(mv_obj.pp * 8 // 5) if mv_obj else 16
            new_moves.append(MoveSlot(id=mv_id, pp=maxpp, maxpp=maxpp, disabled=False, used=False))
    mon.moves = new_moves


@dataclass
class CtsWorld:
    """One weighted opponent-set world for CTS Bayesian equilibrium."""

    label: str
    weight: float
    diff_tags: list[str]
    position: Position
    foe_roster: Roster


def build_cts_worlds(
    reg: Regulation,
    pos: Position,
    base_foe_roster: Roster,
    beliefs: dict[str, SpeciesCtsBelief],
    *,
    loc: Any = None,
    max_worlds: int = 3,
    certainty_threshold: float = 0.85,
) -> list[CtsWorld]:
    """Enumerate up to ``max_worlds`` plausible opponent worlds over uncertain active sets.

    Each active opponent Pokemon whose top candidate is below ``certainty_threshold``
    (and not manually overridden) contributes up to its top 2 distinct candidate sets.
    Non-branching species use their highest-probability posterior set.
    """
    from .names import localiser

    loc_obj = loc or localiser(reg, "ja")
    active_foe_species = [
        _base_species(reg, mon.base_species)
        for mon in pos.sides[1].active_pokemon()
        if mon is not None and not mon.fainted
    ]

    # Pick branching dimensions (uncertain active opponent Pokemon)
    branch_dims: list[tuple[str, list[CtsCandidateSet]]] = []
    for sid in active_foe_species:
        b = beliefs.get(sid)
        if b is None or b.override_active or len(b.candidates) < 2:
            continue
        if b.candidates[0].prob < certainty_threshold:
            branch_dims.append((sid, b.candidates[:2]))

    if not branch_dims:
        # Single best posterior world (still incorporates narrowed tournament beliefs & overrides!)
        w_pos = pos.copy()
        new_sets: list[SampledSet] = []
        for s in base_foe_roster.sets:
            b = beliefs.get(_base_species(reg, s.species))
            new_sets.append(b.candidates[0].sampled if (b and b.candidates) else s)
        by_sp = {s.species: s for s in new_sets}
        for mon in w_pos.sides[1].pokemon:
            chosen = by_sp.get(_base_species(reg, mon.base_species))
            if chosen is not None:
                _apply_set_to_mon(reg, mon, chosen)
        return [
            CtsWorld(
                label="最有力型",
                weight=1.0,
                diff_tags=[],
                position=w_pos,
                foe_roster=replace(base_foe_roster, sets=tuple(new_sets)),
            )
        ]

    # Cartesian product over uncertain active species, keep top `max_worlds` by joint weight
    combos: list[tuple[float, dict[str, CtsCandidateSet]]] = []
    for prod in itertools.product(*(cands for _, cands in branch_dims)):
        w = 1.0
        mapping: dict[str, CtsCandidateSet] = {}
        for (sid, _), cand in zip(branch_dims, prod, strict=True):
            w *= cand.prob
            mapping[sid] = cand
        combos.append((w, mapping))
    combos.sort(key=lambda x: -x[0])
    combos = combos[:max_worlds]
    w_sum = sum(w for w, _ in combos) or 1.0

    # Identify differentiating features (item / distinguishing moves) to make world labels super readable!
    worlds: list[CtsWorld] = []
    for raw_w, mapping in combos:
        w_pos = pos.copy()
        new_sets = []
        for s in base_foe_roster.sets:
            sid = _base_species(reg, s.species)
            if sid in mapping:
                new_sets.append(mapping[sid].sampled)
            elif (b := beliefs.get(sid)) and b.candidates:
                new_sets.append(b.candidates[0].sampled)
            else:
                new_sets.append(s)
        by_sp = {s.species: s for s in new_sets}
        for mon in w_pos.sides[1].pokemon:
            chosen = by_sp.get(_base_species(reg, mon.base_species))
            if chosen is not None:
                _apply_set_to_mon(reg, mon, chosen)

        # Build concise Japanese diff label for this world
        tags: list[str] = []
        for sid, cand in mapping.items():
            sp_ja = loc_obj.species(sid)
            b = beliefs[sid]
            obs_set = set(b.observed_moves)
            # Highlight item if it varies across candidates, plus first unrevealed distinguishing move
            all_items = {c.sampled.item for c in b.candidates[:2]}
            all_moves_common = set(b.candidates[0].sampled.moves) & set(b.candidates[1].sampled.moves)
            extra_mvs = [m for m in cand.sampled.moves if m not in all_moves_common and m not in obs_set]
            desc_parts: list[str] = []
            if len(all_items) > 1 and cand.sampled.item:
                desc_parts.append(loc_obj.item(cand.sampled.item))
            if extra_mvs:
                desc_parts.append(loc_obj.move(extra_mvs[0]))
            elif cand.sampled.item and not desc_parts:
                desc_parts.append(loc_obj.item(cand.sampled.item))
            desc = "・".join(desc_parts) if desc_parts else f"型#{cand.index + 1}"
            tags.append(f"{sp_ja}({desc})")

        worlds.append(
            CtsWorld(
                label=" / ".join(tags),
                weight=raw_w / w_sum,
                diff_tags=tags,
                position=w_pos,
                foe_roster=replace(base_foe_roster, sets=tuple(new_sets)),
            )
        )
    return worlds


def combine_world_results(
    reg: Regulation,
    base_pos: Position,
    worlds: Sequence[CtsWorld],
    world_results: Sequence[Any],  # Sequence[analysis.Result]
    *,
    played_choice: str | None = None,
    foe_played_choice: str | None = None,
    loc: Any = None,
    top_k: int = 5,
    bench_belief: list[dict[str, Any]] | None = None,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine multiple per-world `analysis.Result` payoff matrices via exact `solve_bayesian`."""
    from .match_store import (
        _choice_label_ja,
        _grade_played_move,
        extract_search_stats,
        format_analysis_summary,
    )
    from .names import localiser

    loc_obj = loc or localiser(reg, "ja")
    if len(worlds) == 1 or any(getattr(r, "payoff", None) is None for r in world_results):
        summary = format_analysis_summary(
            reg,
            worlds[0].position,
            world_results[0],
            played_choice=played_choice,
            foe_played_choice=foe_played_choice,
            loc=loc_obj,
            top_k=top_k,
            bench_belief=bench_belief,
            meta=meta,
        )
        w0_stats = extract_search_stats(world_results[0])
        summary["ctsWorlds"] = [
            {
                "label": worlds[0].label,
                "weight": 1.0,
                "winRate": round(float(world_results[0].value0), 4),
                "depth": w0_stats["depth"],
                "nodes": w0_stats["nodes"],
                "cells": w0_stats["cells"],
                "seconds": w0_stats["seconds"],
            }
        ]
        return summary

    # Intersect `ours` rows common to all worlds (usually identical since side 0's mon/moves are fixed!)
    common_ours = list(world_results[0].ours)
    for r in world_results[1:]:
        r_set = set(r.ours)
        common_ours = [ch for ch in common_ours if ch in r_set]
    if not common_ours:
        return format_analysis_summary(
            reg,
            worlds[0].position,
            world_results[0],
            played_choice=played_choice,
            foe_played_choice=foe_played_choice,
            loc=loc_obj,
            top_k=top_k,
            bench_belief=bench_belief,
            meta=meta,
        )

    mats: list[np.ndarray] = []
    weights = np.asarray([w.weight for w in worlds], dtype=np.float64)
    weights = weights / weights.sum()
    for r in world_results:
        idx_map = {ch: i for i, ch in enumerate(r.ours)}
        row_idx = [idx_map[ch] for ch in common_ours]
        mats.append(np.asarray(r.payoff, dtype=np.float64)[row_idx, :])

    eq = solve_bayesian(mats, weights)
    win_rate = float(eq.value)
    played_norm = played_choice.strip() if played_choice else None
    foe_played_norm = foe_played_choice.strip() if foe_played_choice else None

    ours_rows = sorted(
        [
            (common_ours[i], float(eq.row_strategy[i]), max(0.0, float(eq.row_ev_loss[i])))
            for i in range(len(common_ours))
        ],
        key=lambda item: (-item[1], item[2]),
    )

    played_rank: int | None = None
    played_prob: float | None = None
    played_ev_loss: float | None = None
    played_ev: float | None = None
    for idx, (ch, prob, loss) in enumerate(ours_rows, start=1):
        if played_norm and ch == played_norm:
            played_rank = idx
            played_prob = round(prob, 4)
            played_ev_loss = round(loss, 4)
            played_ev = round(max(0.0, min(1.0, win_rate - loss)), 4)
            break

    top_choices = [
        {
            "choice": ch,
            "label": _choice_label_ja(reg, base_pos, 0, ch, loc_obj),
            "prob": round(prob, 4),
            "isPlayed": bool(played_norm and ch == played_norm),
            "evLoss": round(loss, 4),
            "ev": round(max(0.0, min(1.0, win_rate - loss)), 4),
        }
        for ch, prob, loss in ours_rows[:top_k]
    ]

    # Aggregate opponent responses across worlds weighted by world posterior!
    # Keyed by Japanese label so semantically identical moves across worlds merge cleanly,
    # keeping world 0's choice string for client decoding when available.
    foe_agg: dict[str, dict[str, Any]] = {}
    world_breakdowns: list[dict[str, Any]] = []
    played_row_i = common_ours.index(played_norm) if (played_norm and played_norm in common_ours) else None

    for k, (w, r, mat) in enumerate(zip(worlds, world_results, mats, strict=True)):
        yk = np.asarray(eq.col_strategies[k], dtype=np.float64)
        xk = np.asarray(eq.row_strategy, dtype=np.float64)
        world_wr = float(xk @ mat @ yk)
        played_w_wr = float(mat[played_row_i, :] @ yk) if played_row_i is not None else None
        best_foe_j = int(np.argmax(yk))
        best_foe_ch = r.theirs[best_foe_j]
        best_foe_lbl = _choice_label_ja(reg, w.position, 1, best_foe_ch, loc_obj)
        w_stats = extract_search_stats(r)
        world_breakdowns.append(
            {
                "label": w.label,
                "weight": round(float(weights[k]), 4),
                "winRate": round(world_wr, 4),
                **({"playedWinRate": round(played_w_wr, 4)} if played_w_wr is not None else {}),
                "topFoeChoice": best_foe_ch,
                "topFoeLabel": best_foe_lbl,
                "topFoeProb": round(float(yk[best_foe_j]), 4),
                "depth": w_stats["depth"],
                "nodes": w_stats["nodes"],
                "cells": w_stats["cells"],
                "seconds": w_stats["seconds"],
            }
        )
        for j, ch in enumerate(r.theirs):
            p = float(yk[j])
            if p < 1e-4 and (not foe_played_norm or ch != foe_played_norm):
                continue
            lbl = _choice_label_ja(reg, w.position, 1, ch, loc_obj)
            bucket = foe_agg.setdefault(
                lbl,
                {
                    "choice": ch,
                    "label": lbl,
                    "prob": 0.0,
                    "loss_num": 0.0,
                    "loss_den": 0.0,
                    "isPlayed": False,
                },
            )
            bucket["prob"] += float(weights[k]) * p
            if j < len(eq.col_ev_loss[k]):
                bucket["loss_num"] += float(weights[k]) * float(eq.col_ev_loss[k][j])
                bucket["loss_den"] += float(weights[k])
            if foe_played_norm and ch == foe_played_norm:
                bucket["isPlayed"] = True

    foe_sorted = sorted(foe_agg.values(), key=lambda x: -x["prob"])
    foe_top = [
        {
            "choice": row["choice"],
            "label": row["label"],
            "prob": round(row["prob"], 4),
            "isPlayed": row["isPlayed"],
            **(
                {"evLoss": round(row["loss_num"] / row["loss_den"], 4)}
                if row["loss_den"] > 0
                else {}
            ),
        }
        for row in foe_sorted[:4]
    ]

    # Build matchup matrix against primary world's top columns (weighted average where labels match)
    row_choices = [ch for ch, prob, _ in ours_rows if prob >= 0.005][:top_k] or [
        ch for ch, _, _ in ours_rows[:3]
    ]
    if played_norm and played_norm in common_ours and played_norm not in row_choices:
        row_choices.append(played_norm)

    w0_theirs = world_results[0].theirs
    w0_y = np.asarray(eq.col_strategies[0], dtype=np.float64)
    w0_cols_ranked = sorted(
        [(w0_theirs[j], float(w0_y[j]), j) for j in range(len(w0_theirs))],
        key=lambda x: -x[1],
    )
    col_choices = [ch for ch, prob, _ in w0_cols_ranked if prob >= 0.005][:4] or [
        ch for ch, _, _ in w0_cols_ranked[:3]
    ]
    if foe_played_norm and foe_played_norm in w0_theirs and foe_played_norm not in col_choices:
        col_choices.append(foe_played_norm)
    ours_i = {ch: i for i, ch in enumerate(common_ours)}
    w0_j = {ch: j for j, ch in enumerate(w0_theirs)}
    matchup_matrix = {
        "rows": row_choices,
        "cols": col_choices,
        "values": [
            [
                round(float(mats[0][ours_i[r_ch], w0_j[c_ch]]), 4)
                if r_ch in ours_i and c_ch in w0_j
                else None
                for c_ch in col_choices
            ]
            for r_ch in row_choices
        ],
    }

    per_world_stats = [extract_search_stats(r) for r in world_results]
    guards = [int(s["guard"]) for s in per_world_stats if s.get("guard")]
    clean_meta = {k: v for k, v in (meta or {}).items() if v is not None}
    foe_played_entry = next((r for r in foe_sorted if r["isPlayed"]), None)
    return {
        "winRate": round(win_rate, 4),
        "side": 0,
        "steps": sum(int(s["steps"]) for s in per_world_stats),
        "seconds": round(sum(float(s["seconds"]) for s in per_world_stats), 2),
        "nodes": sum(int(s["nodes"]) for s in per_world_stats),
        "cells": sum(int(s["cells"]) for s in per_world_stats),
        "expanded": sum(int(s["expanded"]) for s in per_world_stats),
        "depth": max((int(s["depth"]) for s in per_world_stats), default=1),
        **({"guard": max(guards)} if guards else {}),
        "guardLines": sum(int(s["guardLines"]) for s in per_world_stats),
        **clean_meta,
        "stop": f"cts-bayesian({len(worlds)}w)",
        "totalChoices": len(common_ours),
        "topChoices": top_choices,
        "foeTopChoices": foe_top,
        "matchupMatrix": matchup_matrix,
        "ctsWorlds": world_breakdowns,
        "playedChoice": played_norm,
        "playedLabel": _choice_label_ja(reg, base_pos, 0, played_norm, loc_obj) if played_norm else None,
        "playedProb": played_prob,
        "playedRank": played_rank,
        "playedEv": played_ev,
        "playedEvLoss": played_ev_loss,
        "playedGrade": _grade_played_move(played_prob, played_ev_loss),
        "foePlayedChoice": foe_played_norm,
        "foePlayedLabel": (
            _choice_label_ja(reg, base_pos, 1, foe_played_norm, loc_obj) if foe_played_norm else None
        ),
        "foePlayedProb": round(foe_played_entry["prob"], 4) if foe_played_entry else None,
        "foePlayedRank": (
            next((i for i, r in enumerate(foe_sorted, start=1) if r["isPlayed"]), None)
            if foe_played_entry
            else None
        ),
        "foePlayedEvLoss": (
            round(foe_played_entry["loss_num"] / foe_played_entry["loss_den"], 4)
            if foe_played_entry and foe_played_entry["loss_den"] > 0
            else None
        ),
        **({"foeBenchBelief": bench_belief} if bench_belief else {}),
    }


def apply_cts_override_to_match(
    match: dict[str, Any],
    reg: Regulation,
    species: str,
    override: dict[str, Any] | None,
) -> dict[str, Any]:
    """Save or clear a user CTS override for ``species`` and refresh match belief & sheet."""
    sid = _base_species(reg, to_id(species))
    overrides = dict(match.get("ctsOverrides") or {})
    if override is None or override.get("reset"):
        overrides.pop(sid, None)
    else:
        overrides[sid] = {k: v for k, v in override.items() if k != "reset"}
    match["ctsOverrides"] = overrides

    # Refresh per-turn CTS belief & update teamSheets[1] to reflect the latest belief/override
    decs = match.get("decisions") or []
    last_beliefs: dict[str, SpeciesCtsBelief] = {}
    for i, d in enumerate(decs):
        b_map = build_match_cts_belief(match, reg, i)
        d["ctsBelief"] = {k: v.to_json() for k, v in b_map.items()}
        last_beliefs = b_map
    if not decs:
        last_beliefs = build_match_cts_belief(match, reg, 0)
    match["ctsBelief"] = {k: v.to_json() for k, v in last_beliefs.items()}

    # Sync teamSheets[1] with updated posterior/override primary sets
    sheets = match.get("teamSheets") or []
    if len(sheets) >= 2 and isinstance(sheets[1], dict):
        new_sheet = []
        for entry in sheets[1].get("sheet") or []:
            e_sid = _base_species(reg, to_id(str(entry.get("species") or "")))
            sb = last_beliefs.get(e_sid)
            if sb and sb.candidates:
                new_sheet.append(_set_json(sb.candidates[0].sampled))
            else:
                new_sheet.append(entry)
        sheets[1]["sheet"] = new_sheet
    return match


__all__ = [
    "CtsCandidateSet",
    "CtsWorld",
    "SpeciesCtsBelief",
    "apply_cts_override_to_match",
    "build_cts_worlds",
    "build_match_cts_belief",
    "build_species_belief",
    "combine_world_results",
    "extract_turn_observations",
    "get_field_prior",
]
