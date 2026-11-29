"""CTS (Closed Team Sheet) belief engine and multi-world Bayesian solver.

Builds progressive per-turn opponent set beliefs from tournament field data
(`rankedentry.FieldPrior` + `SetBelief.observe`), narrows candidate sets using
every partial observation recorded up to turn ``t`` (revealed moves, items,
abilities, Mega Evolution, and physical-vs-special move hints), and solves a
true Harsanyi Bayesian zero-sum game (`equilibrium.solve_bayesian`) over the
top weighted plausible opponent worlds when active opponent sets are uncertain.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from .equilibrium import BayesianEquilibrium, solve_bayesian
from .position import MoveSlot, Position
from .priors import SampledSet
from .rankedentry import Candidate, FieldPrior, Observation, RankedError, UnknownSpecies, neutral_spread
from .regulation import STAT_IDS, Regulation, to_id
from .selfplay import _set_json
from .stats import nature_multipliers, stats_from_sp
from .teams import Roster

#: Loaded field priors by format id. Only successful loads are kept: a missing file is
#: asked again next time (the data may have been fetched since).
_FIELD_PRIORS: dict[str, FieldPrior] = {}


def load_field_prior(format_id: str) -> tuple[FieldPrior | None, str | None]:
    """`FieldPrior` for a regulation and, when there is none, why (for the notes).

    Only a missing data file gives ``(None, reason)``; any other failure (a broken file, a
    bug) is raised rather than read as "no tournament data"."""
    cached = _FIELD_PRIORS.get(format_id)
    if cached is not None:
        return cached, None
    from .regulation import load_regulation

    reg = load_regulation(format_id)
    try:
        prior = FieldPrior.load(reg)
    except FileNotFoundError as exc:
        return None, f"大会データのファイルが無い（{exc.filename or exc}）"
    _FIELD_PRIORS[format_id] = prior
    return prior, None


def get_field_prior(format_id: str) -> FieldPrior | None:
    """`load_field_prior` without the reason."""
    return load_field_prior(format_id)[0]


def _base_species(reg: Regulation, sid: str) -> str:
    sp = reg.species.get(sid)
    if sp is not None and sp.is_mega and sp.changes_from:
        return to_id(sp.changes_from)
    return sid


def _mega_stone_for(reg: Regulation, base_sid: str, mega_form: str | None = None) -> str | None:
    """The stone that turns ``base_sid`` into ``mega_form``.

    Without the form, only a species with a single stone has an answer (Charizard has X
    and Y, and picking the first would be a guess)."""
    stones = [
        (iid, {to_id(k): to_id(v) for k, v in item.mega_stone.items()})
        for iid, item in reg.items.items()
        if item.mega_stone and base_sid in {to_id(k) for k in item.mega_stone}
    ]
    if mega_form:
        form = to_id(mega_form)
        for iid, mapping in stones:
            if mapping.get(base_sid) == form:
                return iid
        return None
    return stones[0][0] if len(stones) == 1 else None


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
        ent = obs.setdefault(
            sid,
            {
                "moves": [],
                "ability": None,
                "item": None,
                "mega": False,
                "megaForm": None,
                "itemConsumed": False,
            },
        )
        # A mega forme's id names the stone (Charizard X or Y): keep it.
        raw_id = to_id(raw_sp)
        if raw_id != sid and raw_id in reg.species and reg.species[raw_id].is_mega:
            ent["mega"] = True
            ent["megaForm"] = raw_id
        return ent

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
                    to = to_id(str(node.get("to") or ""))
                    if to in reg.species and reg.species[to].is_mega:
                        ent["megaForm"] = to
            # An effect seen with no action open (an Intimidate on a switch-in, say) is a
            # top-level element of the timeline: read it as its own effect.
            effects = node.get("effects") if "effects" in node else [node]
            for eff in effects or []:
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
            if info.get("ability") and to_id(str(info["ability"])) in reg.abilities:
                ent["ability"] = to_id(str(info["ability"]))
            if info.get("item") and to_id(str(info["item"])) in reg.items:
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
                    ent = _entry(str(mon.get("baseSpecies") or mon.get("species") or ""))
                    ent["mega"] = True
                    form = to_id(str(mon.get("species") or ""))
                    if form in reg.species and reg.species[form].is_mega:
                        ent["megaForm"] = form

    return obs


def _match_observations(match: dict[str, Any], reg: Regulation) -> dict[str, dict[str, Any]]:
    """Everything the record shows of the opponent by its end (to tell which parts of a
    sheet built from the whole match were seen only later)."""
    decisions = match.get("decisions") or []
    obs = extract_turn_observations(match, reg, len(decisions))
    for raw_sp, info in (match.get("observed") or {}).get("opponent", {}).items():
        if not isinstance(info, dict):
            continue
        sid = _base_species(reg, to_id(raw_sp))
        ent = obs.setdefault(sid, {"moves": [], "ability": None, "item": None, "mega": False})
        for mv in info.get("moves") or []:
            mid = to_id(str(mv))
            if mid in reg.moves and mid not in ent["moves"]:
                ent["moves"].append(mid)
        if info.get("ability"):
            ent["ability"] = ent.get("ability") or to_id(str(info["ability"]))
        if info.get("item"):
            ent["item"] = ent.get("item") or to_id(str(info["item"]))
    return obs


def _sheet_as_of(
    reg: Regulation,
    sheet_mon: dict[str, Any],
    seen_now: dict[str, Any] | None,
    seen_by_end: dict[str, Any] | None,
) -> dict[str, Any]:
    """A sheet entry built from the whole match, cut back to what was known at the turn.

    The moves, item and ability the record shows only after the turn are removed (a mega
    stone too, when the Mega Evolution came later); what is left is either seen by then or
    a filler that no observation produced."""
    now = seen_now or {}
    end = seen_by_end or {}
    known_moves = {to_id(str(m)) for m in now.get("moves") or []}
    later_moves = {to_id(str(m)) for m in end.get("moves") or []} - known_moves
    out = dict(sheet_mon)
    out["moves"] = [m for m in (sheet_mon.get("moves") or []) if to_id(str(m)) not in later_moves]
    for key in ("item", "ability"):
        val = sheet_mon.get(key)
        if val and end.get(key) and to_id(str(val)) == to_id(str(end[key])) and not now.get(key):
            out[key] = None
    item = out.get("item")
    if item and end.get("mega") and not now.get("mega"):
        it = reg.items.get(to_id(str(item)))
        if it is not None and it.mega_stone:
            out["item"] = None
    return out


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
    #: Probability of the consistent sets outside ``candidates`` (the top K only show part).
    other_prob: float = 0.0
    #: An ability seen after Mega Evolution that the base species cannot have (Shadow Tag
    #: on Mega Gengar): shown, but not used to read the sheet's ability.
    observed_mega_ability: str | None = None
    notes: list[str] = field(default_factory=list)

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
            "observedMegaAbility": self.observed_mega_ability,
            "otherProb": round(self.other_prob, 4),
            "notes": list(self.notes),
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
    nature: str | None,
    observed_moves: Sequence[str],
) -> tuple[str, dict[str, int]]:
    """The nature and a matching spread.

    A nature the tournament data gives is kept as it is. Only when there is none is it
    guessed, and then from the moves actually seen (a Body Press with Foul Play is no
    reason to make a Bold set Adamant)."""
    if nature:
        adj_nature = nature
    else:
        phys = sum(
            1 for m in observed_moves
            if (mv := reg.moves.get(m)) is not None and mv.category == "Physical"
        )
        spec = sum(
            1 for m in observed_moves
            if (mv := reg.moves.get(m)) is not None and mv.category == "Special"
        )
        if phys >= 2 and spec == 0:
            adj_nature = "Adamant"
        elif spec >= 2 and phys == 0:
            adj_nature = "Modest"
        else:
            adj_nature = "Serious"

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
    mega_form: str | None = None,
) -> SampledSet:
    # ``obs_ability`` is a base-species ability here (`build_species_belief` keeps a mega
    # forme's apart), so it can go on the sheet.
    ability = obs_ability or cand.ability
    if not ability:
        ability = (
            prior._ability_mode(species_id) if prior is not None else None  # noqa: SLF001
        ) or (to_id(reg.species[species_id].abilities[0]) if reg.species[species_id].abilities else "")
    item = obs_item or cand.item
    if obs_mega and (not item or not (reg.items.get(item) and reg.items[item].mega_stone)):
        stone = _mega_stone_for(reg, species_id, mega_form)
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

    nature, sp = _fit_spread_for_moves(reg, prior, species_id, cand.nature or None, obs_moves)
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
    mega_form = to_id(str(obs_d["megaForm"])) if obs_d.get("megaForm") else None
    notes: list[str] = []
    if obs_mega and not obs_item:
        obs_item = _mega_stone_for(reg, base_sid, mega_form)
    # An ability the base species cannot have was seen after Mega Evolution (Shadow Tag on
    # Mega Gengar): it says nothing of the sheet's ability, so it neither narrows the
    # field's sets nor goes on the sheet.
    obs_mega_ability: str | None = None
    base_abilities = (
        {to_id(a) for a in reg.species[base_sid].abilities} if base_sid in reg.species else set()
    )
    if obs_ability is not None and base_abilities and obs_ability not in base_abilities:
        obs_mega_ability, obs_ability = obs_ability, None
        notes.append(f"メガシンカ後の特性 {obs_mega_ability} は元の特性の推定に使っていない")

    overlap_tier = 1
    prior_count = 0
    consistent_count = 0
    fitted = False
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
                if narrowed.members:
                    notes.append("持ち物・特性の観測と合う型が大会データに無いので、技だけで絞った")
                else:
                    # Nothing in the field fits what was seen: the sets below are the
                    # unnarrowed field's, fitted to the observations, not consistent ones.
                    narrowed = sb
                    fitted = True
                    notes.append("見た技と合う型が大会データに無いので、絞る前の型に観測を当てはめた")
            members = narrowed.members
            consistent_count = 0 if fitted else len(members)
            ranked = narrowed.candidates()
        except (UnknownSpecies, RankedError):
            members = ()
            ranked = []
    elif prior is None:
        notes.append("大会データが無いので、型は対戦の記録のシートから作った")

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
    other_prob = 0.0
    if ranked:
        top_ranked = ranked[:max_candidates]
        # The share of every set the members hold, not of the top K alone: 9, 1, 1 of 100
        # is 0.09 for the first, and the rest is `other_prob`.
        total_count = sum(c.count for c in ranked) or 1
        for idx, cand in enumerate(top_ranked):
            sampled = _candidate_to_sampled(
                reg, prior, base_sid, cand, obs_moves, obs_ability, obs_item, obs_mega, mega_form,
            )
            candidates.append(
                CtsCandidateSet(
                    index=idx,
                    prob=cand.count / total_count,
                    count=cand.count,
                    sampled=sampled,
                    source="fitted" if fitted else "tournament",
                )
            )
        other_prob = max(0.0, 1.0 - sum(c.prob for c in candidates))
    elif fallback_sheet_mon is not None:
        sp_map = {k: int((fallback_sheet_mon.get("sp") or {}).get(k, 0)) for k in STAT_IDS}
        fb_mvs = [
            to_id(str(m)) for m in (fallback_sheet_mon.get("moves") or []) if to_id(str(m)) in reg.moves
        ]
        mvs = list(dict.fromkeys(obs_moves + fb_mvs))
        if not mvs:
            mvs = ["protect"] if "protect" in reg.moves else [next(iter(reg.moves))]
            notes.append("その時点で分かっている技が無いので、技は仮に入れた")
        fb_item = to_id(str(fallback_sheet_mon["item"])) if fallback_sheet_mon.get("item") else None
        fb_ability = to_id(str(fallback_sheet_mon.get("ability") or ""))
        if fb_ability not in base_abilities:
            fb_ability = (
                to_id(reg.species[base_sid].abilities[0])
                if base_sid in reg.species and reg.species[base_sid].abilities
                else fb_ability
            )
        sampled = SampledSet(
            species=base_sid,
            ability=obs_ability or fb_ability,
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
        other_prob=0.0 if override_active else other_prob,
        observed_mega_ability=obs_mega_ability,
        notes=notes,
    )


def build_match_cts_belief(
    match: dict[str, Any],
    reg: Regulation,
    dec_idx: int,
    *,
    prior: FieldPrior | None = None,
) -> dict[str, SpeciesCtsBelief]:
    """Build per-species CTS belief for all 6 opponent species at turn ``dec_idx``.

    Only what was seen before the turn is used. The opponent's sheet in the record is
    built from the whole match, so the parts of it seen only later are cut out
    (`_sheet_as_of`) before it stands in for a species the tournament data lacks."""
    missing: str | None = None
    if prior is not None:
        fp: FieldPrior | None = prior
    else:
        fp, missing = load_field_prior(reg.meta.format_id)
    foe_six = [to_id(s) for s in (match.get("foeSix") or [])]
    obs_map = extract_turn_observations(match, reg, dec_idx)
    obs_end = _match_observations(match, reg)
    overrides = match.get("ctsOverrides") or {}
    sheet_by_sp = {
        _base_species(reg, to_id(str(m.get("species") or ""))): m
        for m in ((match.get("teamSheets") or [{}, {}])[1].get("sheet") or [])
    }

    out: dict[str, SpeciesCtsBelief] = {}
    for sid in foe_six:
        if sid not in reg.species:
            continue
        sheet_mon = sheet_by_sp.get(sid)
        out[sid] = build_species_belief(
            reg,
            fp,
            sid,
            foe_six,
            obs_dict=obs_map.get(sid),
            override=overrides.get(sid),
            fallback_sheet_mon=(
                _sheet_as_of(reg, sheet_mon, obs_map.get(sid), obs_end.get(sid))
                if sheet_mon is not None
                else None
            ),
        )
        if missing:
            out[sid].notes.append(missing)
    return out


def _apply_set_to_mon(reg: Regulation, mon: Any, sset: SampledSet) -> None:
    """Update an opponent `Pokemon` inside a copied `Position` to match a CTS candidate set."""
    prev_frac = (mon.hp / max(mon.maxhp, 1)) if not mon.fainted else 0.0
    was_hp1 = mon.hp == 1 and not mon.fainted

    sp_entry = reg.species.get(mon.species) or reg.species.get(sset.species)
    if sp_entry is None:
        raise KeyError(f"{mon.species} は {reg.meta.format_id} の種族に無い")
    # `Species.base_stats` is a tuple in STAT_IDS order (as `belief` and `kifu_to_record` read it).
    base = np.array(sp_entry.base_stats, dtype=np.int64)
    sp_vec = np.array([[int(sset.sp.get(k, 0)) for k in STAT_IDS]], dtype=np.int64)
    nat_num = nature_multipliers(reg, [sset.nature or "Serious"])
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
            # A slot starts a battle with `Move.start_pp` (the champions mod's PP, IKA-244).
            maxpp = int(mv_obj.start_pp) if mv_obj else 16
            new_moves.append(MoveSlot(id=mv_id, pp=maxpp, maxpp=maxpp, disabled=False, used=False))
    mon.moves = new_moves


def _world_roster(base: Roster, new_sets: Sequence[SampledSet]) -> Roster:
    """``base`` with the world's sets. A status-screen stat belongs to the set it was read
    from, so it is kept only where the set did not change."""
    shown = list(base.shown_stats) + [None] * max(0, len(new_sets) - len(base.shown_stats))
    return replace(
        base,
        sets=list(new_sets),
        shown_stats=[
            shown[i] if i < len(base.sets) and base.sets[i] is s else None
            for i, s in enumerate(new_sets)
        ],
    )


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
                foe_roster=_world_roster(base_foe_roster, new_sets),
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
                foe_roster=_world_roster(base_foe_roster, new_sets),
            )
        )
    return worlds


@dataclass
class WorldGame:
    """The game over every world, solved once (`solve_world_game`).

    Each world is one opponent type, or, when its result carries the matrix of each of
    its own types (its bench completions: ``payoff_classes`` and ``class_weights``), one
    type per (world, completion) with weight ``w_world * w_completion``. The opponent knows
    its type in both; averaging a world's completions first would let it forget its bench
    and overstate our value (`solve_bayesian`). The per-world answers below fold the
    completions back with their weights."""

    rows: list[str]
    weights: np.ndarray
    #: Per world, its payoff over ``rows`` (its completions averaged: for display only).
    world_mats: list[np.ndarray]
    eq: BayesianEquilibrium
    #: Per world: the opponent's mixture, its per-action EV loss and our value there.
    col_strategies: list[np.ndarray]
    col_ev_loss: list[np.ndarray]
    world_values: list[float]
    #: True when every world gave its completions' matrices and they were solved as types.
    flattened: bool
    types: int
    #: Per world, how many of its rows were dropped for not being in every world.
    dropped_rows: list[int]
    #: Per type: (world, row-restricted matrix, weight of the completion within the world).
    _types: list[tuple[int, np.ndarray, float]] = field(default_factory=list, repr=False)

    def played_value(self, world: int, row: int) -> float:
        """Our value in ``world`` for row ``row`` against the opponent's answer there."""
        total = 0.0
        for t, (k, mat, cw) in enumerate(self._types):
            if k == world:
                total += cw * float(mat[row, :] @ np.asarray(self.eq.col_strategies[t]))
        return total


def _completions(result: Any) -> tuple[list[np.ndarray], np.ndarray] | None:
    """A result's per-completion matrices and weights, when it carries them and they
    average to its ``payoff``; None otherwise."""
    mats = getattr(result, "payoff_classes", None)
    cw = getattr(result, "class_weights", None)
    payoff = getattr(result, "payoff", None)
    if not mats or cw is None or payoff is None or len(mats) != len(cw):
        return None
    arrs = [np.asarray(m, dtype=np.float64) for m in mats]
    w = np.asarray(cw, dtype=np.float64).reshape(-1)
    if w.sum() <= 0 or any(a.shape != np.shape(payoff) for a in arrs):
        return None
    w = w / w.sum()
    if not np.allclose(sum(wi * a for wi, a in zip(w, arrs, strict=True)), payoff, atol=1e-6):
        return None
    return arrs, w


def solve_world_game(world_weights: Sequence[float], world_results: Sequence[Any]) -> WorldGame:
    """Solve the worlds as one Bayesian game over the rows every world offers.

    Raises ``ValueError`` when no row is common to every world, or a result has no matrix."""
    if any(getattr(r, "payoff", None) is None for r in world_results):
        raise ValueError("a world's result has no payoff matrix")
    rows = list(world_results[0].ours)
    for r in world_results[1:]:
        r_set = set(r.ours)
        rows = [ch for ch in rows if ch in r_set]
    if not rows:
        raise ValueError("no row is common to every world")
    weights = np.asarray(world_weights, dtype=np.float64)
    weights = weights / weights.sum()

    comps = [_completions(r) for r in world_results]
    flattened = all(c is not None for c in comps)
    world_mats: list[np.ndarray] = []
    types: list[tuple[int, np.ndarray, float]] = []
    type_w: list[float] = []
    dropped: list[int] = []
    for k, r in enumerate(world_results):
        idx_map = {ch: i for i, ch in enumerate(r.ours)}
        row_idx = [idx_map[ch] for ch in rows]
        dropped.append(len(r.ours) - len(rows))
        world_mats.append(np.asarray(r.payoff, dtype=np.float64)[row_idx, :])
        got = comps[k]
        if flattened and got is not None:
            for mat, cw in zip(got[0], got[1], strict=True):
                types.append((k, mat[row_idx, :], float(cw)))
                type_w.append(float(weights[k]) * float(cw))
        else:
            types.append((k, world_mats[k], 1.0))
            type_w.append(float(weights[k]))

    eq = solve_bayesian([m for _k, m, _c in types], np.asarray(type_w, dtype=np.float64))
    x = np.asarray(eq.row_strategy, dtype=np.float64)
    col_strategies: list[np.ndarray] = []
    col_ev_loss: list[np.ndarray] = []
    world_values: list[float] = []
    for k in range(len(world_results)):
        n_cols = world_mats[k].shape[1]
        y = np.zeros(n_cols)
        loss = np.zeros(n_cols)
        val = 0.0
        for t, (owner, mat, cw) in enumerate(types):
            if owner != k:
                continue
            yt = np.asarray(eq.col_strategies[t], dtype=np.float64)
            y += cw * yt
            loss += cw * np.asarray(eq.col_ev_loss[t], dtype=np.float64)
            val += cw * float(x @ mat @ yt)
        col_strategies.append(y)
        col_ev_loss.append(loss)
        world_values.append(val)
    return WorldGame(
        rows=rows, weights=weights, world_mats=world_mats, eq=eq, col_strategies=col_strategies,
        col_ev_loss=col_ev_loss, world_values=world_values, flattened=flattened,
        types=len(types), dropped_rows=dropped, _types=types,
    )


def _world_entry(world: CtsWorld, result: Any, weight: float, stats: dict[str, Any]) -> dict[str, Any]:
    return {
        "label": world.label,
        "weight": round(float(weight), 4),
        "winRate": round(float(result.value0), 4),
        "depth": stats["depth"],
        "nodes": stats["nodes"],
        "cells": stats["cells"],
        "seconds": stats["seconds"],
    }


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
    """Combine multiple per-world `analysis.Result` payoff matrices via exact `solve_bayesian`.

    ``summary["ctsNotes"]`` says how the worlds were combined when it was not the full
    game: one world standing in for the others, rows dropped, or the worlds' completions
    averaged (`WorldGame`). A result may carry ``payoff_classes`` (its completions'
    matrices, same shape and units as ``payoff``) and ``class_weights``; without them a
    world with several completions is solved on its averaged matrix, which reads high."""
    from .match_store import (
        _choice_label_ja,
        _grade_played_move,
        extract_search_stats,
        format_analysis_summary,
    )
    from .names import localiser

    loc_obj = loc or localiser(reg, "ja")
    game: WorldGame | None = None
    fallback_reason: str | None = None
    if len(worlds) > 1:
        try:
            game = solve_world_game([w.weight for w in worlds], world_results)
        except ValueError as exc:
            fallback_reason = str(exc)
    if game is None:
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
        w_total = sum(float(w.weight) for w in worlds) or 1.0
        summary["ctsWorlds"] = [
            _world_entry(
                worlds[0],
                world_results[0],
                1.0 if len(worlds) == 1 else float(worlds[0].weight) / w_total,
                extract_search_stats(world_results[0]),
            )
        ]
        if len(worlds) > 1:
            summary["ctsNotes"] = [
                f"{len(worlds)} 世界をまとめられず、そのうち 1 つ（{worlds[0].label}）で代用した"
                f"（{fallback_reason}）"
            ]
        return summary

    common_ours = game.rows
    mats = game.world_mats
    weights = game.weights
    eq = game.eq
    cts_notes: list[str] = []
    if any(game.dropped_rows):
        cts_notes.append(
            "どの世界にもある手だけで解いた（世界ごとに落とした手の数: "
            + "・".join(str(n) for n in game.dropped_rows)
            + "）"
        )
    if not game.flattened and any(int(getattr(r, "classes", 1) or 1) > 1 for r in world_results):
        cts_notes.append("裏の決定化ごとの行列が無いので、世界ごとに平均した行列で解いた（勝率は高めに出る）")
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

    for k, (w, r) in enumerate(zip(worlds, world_results, strict=True)):
        yk = game.col_strategies[k]
        world_wr = game.world_values[k]
        played_w_wr = game.played_value(k, played_row_i) if played_row_i is not None else None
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
            if j < len(game.col_ev_loss[k]):
                bucket["loss_num"] += float(weights[k]) * float(game.col_ev_loss[k][j])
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
    w0_y = game.col_strategies[0]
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
        "ctsTypes": game.types,
        **({"ctsNotes": cts_notes} if cts_notes else {}),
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

    # The latest belief's primary sets go beside the record's sheet, never over it:
    # `teamSheets[1]` stays what the record was built with, so a later turn's belief cannot
    # leak back into an earlier turn's reading (`build_match_cts_belief` cuts it per turn).
    sheets = match.get("teamSheets") or []
    if len(sheets) >= 2 and isinstance(sheets[1], dict):
        new_sheet = []
        for entry in sheets[1].get("sheet") or []:
            e_sid = _base_species(reg, to_id(str(entry.get("species") or "")))
            sb = last_beliefs.get(e_sid)
            if sb and sb.candidates:
                new_sheet.append(_set_json(reg, sb.candidates[0].sampled))
            else:
                new_sheet.append(entry)
        match["ctsBeliefSheet"] = {"sheet": new_sheet}
    return match


__all__ = [
    "CtsCandidateSet",
    "CtsWorld",
    "SpeciesCtsBelief",
    "WorldGame",
    "apply_cts_override_to_match",
    "build_cts_worlds",
    "build_match_cts_belief",
    "build_species_belief",
    "combine_world_results",
    "extract_turn_observations",
    "get_field_prior",
    "load_field_prior",
    "solve_world_game",
]
