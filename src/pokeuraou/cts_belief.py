"""CTS (Closed Team Sheet) belief engine and multi-world Bayesian solver.

Builds progressive per-turn opponent set beliefs from tournament field data
(`rankedentry.FieldPrior` + `SetBelief.observe`), narrows candidate sets using
every partial observation recorded up to turn ``t`` (revealed moves, items,
abilities, Mega Evolution, and physical-vs-special move hints), and solves a
true Harsanyi Bayesian zero-sum game (`equilibrium.solve_bayesian`) over the
top weighted plausible opponent worlds when active opponent sets are uncertain.

The per-species read is `SetBelief.posterior` (overlap-weighted, species-smoothed, with a
factorised marginal component), so an opponent whose set no field team played still gets a
set carrying everything seen. Observations exclude only what the rules guarantee: a status
move rules out Assault Vest, two different moves in one stay rule out the Choice items.

Phase B-2A adds soft evidence: who moved first and how much a hit took off
(`cts_likelihood`), scored per (item, ability, nature, SP archetype) by the Rust engine and
folded in with a likelihood floor (`rankedentry.joint_posterior`), so the sets, the item and
spread reads and the worlds built from them all carry it. `cts_belief_summary` is the
JSON the screen and the kifu read.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .cts_likelihood import evidence_json
from .equilibrium import BayesianEquilibrium, solve_bayesian
from .position import MoveSlot, Position
from .priors import SampledSet
from .rankedentry import (
    Candidate,
    FieldPrior,
    JointPosterior,
    Observation,
    RankedError,
    Smoothing,
    UnknownSpecies,
    joint_candidates,
    joint_posterior,
    neutral_spread,
)
from .regulation import STAT_IDS, Regulation, to_id
from .selfplay import _set_json
from .stats import nature_multipliers, stats_from_sp
from .teams import Roster

#: Loaded field priors by (format id, spread pools). Only successful loads are kept: a
#: missing file is asked again next time (the data may have been fetched since).
_FIELD_PRIORS: dict[tuple[str, tuple[str, ...] | None], FieldPrior] = {}


def load_field_prior(
    format_id: str, spread_pools: Sequence[str | Path] | None = None,
) -> tuple[FieldPrior | None, str | None]:
    """`FieldPrior` for a regulation and, when there is none, why (for the notes).

    ``spread_pools`` names the pools read for spreads in place of the regulation's
    (`rankedentry.spread_pool_names`; empty: every spread neutral). Only a missing data
    file gives ``(None, reason)``; any other failure (a broken file, a bug) is raised
    rather than read as "no tournament data"."""
    key = (format_id, None if spread_pools is None else tuple(str(p) for p in spread_pools))
    cached = _FIELD_PRIORS.get(key)
    if cached is not None:
        return cached, None
    from .regulation import load_regulation

    reg = load_regulation(format_id)
    try:
        prior = FieldPrior.load(reg, spread_pools=spread_pools)
    except FileNotFoundError as exc:
        return None, f"大会データのファイルが無い（{exc.filename or exc}）"
    _FIELD_PRIORS[key] = prior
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


#: Moves that move or remove a held item: once one fires, any affected opponent's item may be
#: gone, so Assault Vest / Choice deductive counters freeze (never add further counts after loss).
ITEM_MOVING_MOVES = frozenset(
    {"trick", "switcheroo", "knockoff", "thief", "covet", "bestow", "fling", "corrosivegas"}
)
#: Abilities that can steal/remove an opponent's item on contact or hit.
ITEM_MOVING_ABILITIES = frozenset({"pickpocket", "magician"})
#: Moves that are not a choice of the user's (they do not show a Choice lock broken).
UNCHOSEN_MOVES = frozenset({"struggle", "recharge"})
#: Moves that call another move on the same turn: the called move is not chosen separately.
#: Only Sleep Talk guarantees the called move belongs to the user's own moveset.
SELF_CALLING_MOVES = frozenset({"sleeptalk"})
EXTERNAL_CALLING_MOVES = frozenset({"copycat", "mefirst", "metronome", "assist", "naturepower"})


def _source_reveal(reg: Regulation, raw: Any) -> tuple[str, str] | None:  # noqa: ANN401
    """``("item" | "ability", id)`` from a self-sourced ``from`` / ``source`` tag such as
    Showdown's ``[from] item: Flame Orb`` or ``ability: Download``; None when it names neither
    or attributes the effect to another Pokemon via ``[of]``."""
    if not raw:
        return None
    text = str(raw).strip()
    if "[of]" in text.lower():
        return None
    if text.lower().startswith("[from]"):
        text = text[len("[from]"):].strip()
    kind, _sep, name = text.partition(":")
    kind_id = to_id(kind)
    if name and kind_id in ("item", "ability"):
        found = to_id(name)
        table = reg.items if kind_id == "item" else reg.abilities
        return (kind_id, found) if found in table else None
    found = to_id(text)
    if found in reg.items:
        return "item", found
    if found in reg.abilities:
        return "ability", found
    return None


def _new_entry() -> dict[str, Any]:
    return {
        "moves": [],
        "ability": None,
        "item": None,
        "mega": False,
        "megaForm": None,
        "itemConsumed": False,
        "usedStatusMove": False,
        "distinctMovesInStay": 0,
        "excludedItems": [],
        "excludedAbilities": [],
    }


def extract_turn_observations(
    match: dict[str, Any],
    reg: Regulation,
    up_to_decision_idx: int,
) -> dict[str, dict[str, Any]]:
    """Collect strictly causal opponent observations revealed BEFORE ``up_to_decision_idx``.

    Reads prior turns' timelines (`0 .. up_to_decision_idx - 1`) so turn 1 never
    peeks at moves revealed on turn 3. Also captures start-of-turn Mega / active
    status on ``up_to_decision_idx`` itself.

    Besides what was shown, two rule-guaranteed facts are kept per species:
    ``usedStatusMove`` (a Status-category move was selected, outside Magic Room) and
    ``distinctMovesInStay``, the most different moves selected in one stay on the field.
    A stay ends on the species' own switch-in, a switch-out or a faint; any item effect on it,
    any item-moving move (`ITEM_MOVING_MOVES`) and Magic Room also restart the count, so a
    Choice item is ruled out only when the lock had to hold. An effect tagged ``from`` /
    ``source`` with an item or ability (``[from] item: Flame Orb``) reveals that item or
    ability.
    """
    obs: dict[str, dict[str, Any]] = {}
    #: Per species, the different moves selected in the current stay.
    stay: dict[str, set[str]] = {}
    #: Species whose held item may have been removed/swapped/consumed: AV and Choice counters
    #: are frozen for them (prior observations stand, later moves no longer add to exclusions).
    item_uncertain: set[str] = set()
    #: Opponents believed to be on the field right now (for scoping item-disrupting moves).
    on_field: set[str] = set()
    magic_room = False

    def _entry(raw_sp: str) -> dict[str, Any]:
        sid = _base_species(reg, to_id(raw_sp))
        ent = obs.setdefault(sid, _new_entry())
        # A mega forme's id names the stone (Charizard X or Y): keep it.
        raw_id = to_id(raw_sp)
        if raw_id != sid and raw_id in reg.species and reg.species[raw_id].is_mega:
            ent["mega"] = True
            ent["megaForm"] = raw_id
        return ent

    def _end_stay(raw_sp: str) -> None:
        sid = _base_species(reg, to_id(raw_sp))
        stay.pop(sid, None)
        on_field.discard(sid)

    def _freeze_item(raw_sp: str | None = None) -> None:
        if raw_sp:
            sid = _base_species(reg, to_id(raw_sp))
            item_uncertain.add(sid)
            stay.pop(sid, None)
            return
        targets = on_field or set(obs)
        item_uncertain.update(targets)
        for sid in targets:
            stay.pop(sid, None)

    def _reveal(ent: dict[str, Any], kind: str, found: str, consumed: bool = False) -> None:
        if kind == "ability":
            ent["ability"] = found
        else:
            ent["item"] = found
            if consumed:
                ent["itemConsumed"] = True

    def _active_at_start(d: dict[str, Any]) -> set[str] | None:
        """The opponent's active species at the decision's start, when its position says."""
        sides = (d.get("position") or {}).get("sides") or []
        if len(sides) < 2 or "active" not in sides[1]:
            return None
        mons = sides[1].get("pokemon") or []
        out = set()
        for slot in sides[1].get("active") or []:
            if isinstance(slot, int) and 0 <= slot < len(mons):
                mon = mons[slot]
                out.add(_base_species(reg, to_id(str(mon.get("baseSpecies") or mon.get("species") or ""))))
        return out

    decisions = match.get("decisions") or []
    # 1. Events from strictly earlier turns (causal: already happened before this decision)
    for d in decisions[: max(0, up_to_decision_idx)]:
        # A species not on the field at the turn's start has left it, even if the record
        # missed the switch: its stay is over.
        active = _active_at_start(d)
        if active is not None:
            on_field = set(active)
            for sid in [k for k in stay if k not in active]:
                stay.pop(sid)
        #: Same-turn called move state per opponent species: "self" (Sleep Talk) or "external".
        calling: dict[str, str] = {}
        for node in d.get("timeline") or []:
            side = node.get("side")
            kind = node.get("kind")
            actor = node.get("actor")
            if side == "opponent" and actor:
                sid = _base_species(reg, to_id(str(actor)))
                ent = _entry(str(actor))
                if kind == "action" and node.get("move"):
                    on_field.add(sid)
                    mv = to_id(str(node["move"]))
                    called_kind = calling.pop(sid, None)
                    if mv in reg.moves and called_kind != "external" and mv not in ent["moves"]:
                        ent["moves"].append(mv)
                    if mv in SELF_CALLING_MOVES:
                        calling[sid] = "self"
                    elif mv in EXTERNAL_CALLING_MOVES:
                        calling[sid] = "external"
                    chosen = (
                        mv in reg.moves
                        and mv not in UNCHOSEN_MOVES
                        and called_kind is None
                        and not node.get("from")
                    )
                    if chosen and not magic_room and sid not in item_uncertain:
                        here = stay.setdefault(sid, set())
                        here.add(mv)
                        ent["distinctMovesInStay"] = max(ent["distinctMovesInStay"], len(here))
                        if reg.moves[mv].category == "Status":
                            ent["usedStatusMove"] = True
                elif kind == "mega":
                    on_field.add(sid)
                    ent["mega"] = True
                    to = to_id(str(node.get("to") or ""))
                    if to in reg.species and reg.species[to].is_mega:
                        ent["megaForm"] = to
                elif kind == "switch":
                    _end_stay(str(actor))
                    on_field.add(sid)
                    calling.pop(sid, None)
            if kind == "action" and to_id(str(node.get("move") or "")) in ITEM_MOVING_MOVES:
                target_sp = node.get("target") if node.get("targetSide") == "opponent" else None
                _freeze_item(str(target_sp) if target_sp else None)
            # An effect seen with no action open (an Intimidate on a switch-in, say) is a
            # top-level element of the timeline: read it as its own effect.
            effects = node.get("effects") if "effects" in node else [node]
            for eff in effects or []:
                ek = eff.get("kind")
                if ek == "field" and to_id(str(eff.get("effect") or "")) == "magicroom":
                    magic_room = bool(eff.get("active", True))
                    stay.clear()
                    continue
                if ek == "ability" and to_id(str(eff.get("ability") or "")) in ITEM_MOVING_ABILITIES:
                    _freeze_item()
                if eff.get("side") != "opponent" or not eff.get("target"):
                    continue
                tgt_sid = _base_species(reg, to_id(str(eff["target"])))
                ent = _entry(str(eff["target"]))
                if ek in ("switch-out", "faint"):
                    _end_stay(str(eff["target"]))
                    calling.pop(tgt_sid, None)
                else:
                    on_field.add(tgt_sid)
                if ek == "ability" and eff.get("ability"):
                    ab = to_id(str(eff["ability"]))
                    if ab in reg.abilities:
                        ent["ability"] = ab
                elif ek == "item" and eff.get("item"):
                    _freeze_item(str(eff["target"]))
                    it = to_id(str(eff["item"]))
                    if it in reg.items:
                        _reveal(ent, "item", it, bool(eff.get("consumed")))
                elif ek == "mega-done":
                    ent["mega"] = True
                # Self-sourced ``[from] item: Flame Orb`` / ``[from] ability: Download`` only;
                # skip effects attributed to another actor via ``of`` / ``sourceActor``.
                if not any(eff.get(k) for k in ("of", "sourceActor", "fromActor")):
                    for tag in ("from", "source"):
                        got = _source_reveal(reg, eff.get(tag))
                        if got is not None:
                            if got[0] == "item":
                                _freeze_item(str(eff["target"]))
                            _reveal(ent, got[0], got[1], bool(eff.get("consumed")))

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
            if info.get("usedStatusMove"):
                ent["usedStatusMove"] = True
            ent["distinctMovesInStay"] = max(
                ent["distinctMovesInStay"], int(info.get("distinctMovesInStay") or 0)
            )
            for key, table in (("excludedItems", reg.items), ("excludedAbilities", reg.abilities)):
                for raw in info.get(key) or []:
                    found = to_id(str(raw))
                    if found in table and found not in ent[key]:
                        ent[key].append(found)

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
    source: str  # "tournament" | "marginal" | "pool" | "override"
    #: Plausible SP archetypes for this set (`FieldPrior.spread_archetypes`): label, spread,
    #: weight. ``sampled.sp`` is the point estimate; these say how sure it is.
    spreads: list[dict[str, Any]] = field(default_factory=list)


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
    #: Items and abilities the rules exclude (a status move: Assault Vest; two moves in one
    #: stay: the Choice items; and any named outright).
    excluded_items: list[str] = field(default_factory=list)
    excluded_abilities: list[str] = field(default_factory=list)
    #: Phase B-2A: SP archetype labels' probability over every set, the heaviest joint
    #: (item, ability, nature, archetype) reads, and each speed / damage observation applied
    #: (`cts_likelihood.evidence_json`) or skipped as ambiguous.
    sp_probs: list[dict[str, Any]] = field(default_factory=list)
    joint: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    evidence_skipped: list[dict[str, Any]] = field(default_factory=list)
    #: The whole posterior the candidates were cut from (`rankedentry.SetPosterior`, every
    #: set), and each candidate's member set keys (`set_key_of`): what an offline replay
    #: scores and v2's joint worlds read. Not in the JSON.
    posterior: Any = field(default=None, repr=False, compare=False)
    cluster_keys: list[frozenset] = field(default_factory=list, repr=False, compare=False)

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
            "excludedItems": list(self.excluded_items),
            "excludedAbilities": list(self.excluded_abilities),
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
                    "spreads": list(c.spreads),
                }
                for c in self.candidates
            ],
            "moveProbs": self.move_probs,
            "itemProbs": self.item_probs,
            "abilityProbs": self.ability_probs,
            "spProbs": list(self.sp_probs),
            "joint": list(self.joint),
            "evidence": list(self.evidence),
            "evidenceSkipped": list(self.evidence_skipped),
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
    ruled_out_items: Sequence[str] = (),
) -> SampledSet:
    # ``obs_ability`` is a base-species ability here (`build_species_belief` keeps a mega
    # forme's apart), so it can go on the sheet.
    ability = obs_ability or cand.ability
    if not ability:
        ability = (
            prior._ability_mode(species_id) if prior is not None else None  # noqa: SLF001
        ) or (to_id(reg.species[species_id].abilities[0]) if reg.species[species_id].abilities else "")
    item = obs_item or cand.item
    if item is not None and item in ruled_out_items and not obs_item:
        item = None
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


def set_key_of(cand: Candidate) -> tuple[Any, ...]:
    """A whole set's key, as `rankedentry.SetBelief.posterior` and a field member's
    ``_set_key`` write it: (ability, item, nature, sorted moves)."""
    return (cand.ability, cand.item, cand.nature, tuple(cand.moves))


def _cluster_sets(sets: Sequence[Any]) -> list[tuple[Candidate, float, str]]:
    """The posterior's sets grouped into battle-distinct candidates, heaviest first.

    A set joins the heaviest group before it with the same item and ability whose moves
    differ from it by at most one: two Sitrus Berry Incineroar that differ only in the
    fourth move are one candidate (its representative the heaviest set, its probability the
    group's), so the top K span different items instead of one item's move variants. The
    count is the group's field members."""
    return [(cand, prob, source) for cand, prob, source, _keys in _cluster_groups(sets)]


def _cluster_groups(sets: Sequence[Any]) -> list[tuple[Candidate, float, str, frozenset]]:
    """`_cluster_sets` with each group's member set keys (`set_key_of`)."""
    groups: list[list[Any]] = []
    for one in sets:
        cand = one.candidate
        for group in groups:
            rep = group[0].candidate
            if (rep.item, rep.ability, rep.nature) != (cand.item, cand.ability, cand.nature):
                continue
            if len(set(rep.moves) ^ set(cand.moves)) <= 2:
                group.append(one)
                break
        else:
            groups.append([one])
    out = []
    for group in groups:
        rep = group[0]
        prob = sum(g.prob for g in group)
        count = sum(g.candidate.count for g in group)
        source = "tournament" if any(g.source == "field" for g in group) else "marginal"
        keys = frozenset(set_key_of(g.candidate) for g in group)
        out.append((replace(rep.candidate, count=count), prob, source, keys))
    out.sort(key=lambda kv: -kv[1])
    return out


@dataclass
class _SpeciesStage:
    """`build_species_belief`'s first half: what was seen of one species and the posterior
    read from it, before it is cut into candidates (a v2 belief reweights ``posterior`` in
    between, `SeatBelief`)."""

    base_sid: str
    obs_moves: list[str]
    obs_ability: str | None
    obs_item: str | None
    obs_mega: bool
    mega_form: str | None
    obs_mega_ability: str | None
    base_abilities: set[str]
    notes: list[str]
    obs_obj: Observation
    ruled_out_items: list[str]
    overlap_tier: int = 1
    prior_count: int = 0
    consistent_count: int = 0
    posterior: Any = None
    joint: JointPosterior | None = None
    scored: Any = None
    #: The field read succeeded: the candidates are cut from ``posterior``.
    clustered: bool = False
    #: The species' observed `rankedentry.SetBelief` (its ``seen`` rules field members in or out).
    belief: Any = None


def _species_stage(
    reg: Regulation,
    prior: FieldPrior | None,
    species_id: str,
    foe_six: Sequence[str],
    obs_dict: dict[str, Any] | None,
    smoothing: Smoothing | None,
    evidence: Sequence[Any] | None,
    node: Any,  # noqa: ANN401
) -> _SpeciesStage:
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

    obs_obj = Observation(
        moves=frozenset(obs_moves),
        item=obs_item,
        ability=obs_ability,
        used_status_move=bool(obs_d.get("usedStatusMove")),
        distinct_moves_in_stay=int(obs_d.get("distinctMovesInStay") or 0),
        excluded_items=frozenset(
            to_id(str(i)) for i in (obs_d.get("excludedItems") or []) if to_id(str(i)) in reg.items
        ),
        excluded_abilities=frozenset(
            to_id(str(a)) for a in (obs_d.get("excludedAbilities") or [])
            if to_id(str(a)) in reg.abilities
        ),
    )
    stage = _SpeciesStage(
        base_sid=base_sid, obs_moves=obs_moves, obs_ability=obs_ability, obs_item=obs_item,
        obs_mega=obs_mega, mega_form=mega_form, obs_mega_ability=obs_mega_ability,
        base_abilities=base_abilities, notes=notes, obs_obj=obs_obj,
        ruled_out_items=sorted(obs_obj.ruled_out_items(obs_ability)),
    )

    if prior is not None and base_sid in prior.entries:
        try:
            sb = prior.belief(base_sid, [to_id(s) for s in foe_six], smoothing=smoothing)
            stage.overlap_tier = sb.overlap
            stage.prior_count = len(sb.field)
            stage.belief = sb.observe(obs_obj)
            stage.posterior = stage.belief.posterior()
            if evidence and stage.posterior.sets:
                stage.joint, stage.scored = _apply_evidence(
                    reg, prior, base_sid, stage.posterior, evidence, obs_ability, node
                )
                stage.posterior = stage.joint.posterior
            stage.consistent_count = stage.posterior.consistent
            stage.clustered = True
            if stage.posterior.sets and stage.posterior.field_mass <= 0.0:
                notes.append("見たことと合う型が大会データに無いので、各部分の出現率から型を組み立てた")
        except (UnknownSpecies, RankedError):
            stage.clustered = False
    elif prior is None:
        notes.append("大会データが無いので、型は対戦の記録のシートから作った")
    return stage


def build_species_belief(
    reg: Regulation,
    prior: FieldPrior | None,
    species_id: str,
    foe_six: Sequence[str],
    obs_dict: dict[str, Any] | None = None,
    override: dict[str, Any] | None = None,
    fallback_sheet_mon: dict[str, Any] | None = None,
    max_candidates: int = 4,
    smoothing: Smoothing | None = None,
    evidence: Sequence[Any] | None = None,
    evidence_skipped: Sequence[dict[str, Any]] = (),
    node: Any = None,  # noqa: ANN401
) -> SpeciesCtsBelief:
    """Build posterior CTS belief and top-K candidate sets for one opponent species.

    The candidates are `SetBelief.posterior`'s sets (``smoothing`` overrides the prior's):
    field sets consistent with what was seen and, at a small share, sets built from the
    species' marginals that carry every observation; their probabilities and ``other_prob``
    sum to 1.

    ``evidence`` (`cts_likelihood.SpeedObservation` / `DamageObservation`) reweights those
    sets by the Rust engine's likelihoods over (item, ability, nature, SP archetype)
    (`rankedentry.joint_posterior`); each candidate's ``spreads`` then carry the posterior
    archetype weights and its ``sp`` the heaviest archetype. ``node`` is the Rust node to
    ask (default `engine_client.require_node`)."""
    stage = _species_stage(reg, prior, species_id, foe_six, obs_dict, smoothing, evidence, node)
    return _finish_species_belief(
        reg, prior, stage, override=override, fallback_sheet_mon=fallback_sheet_mon,
        max_candidates=max_candidates, evidence=evidence, evidence_skipped=evidence_skipped,
    )


def _finish_species_belief(
    reg: Regulation,
    prior: FieldPrior | None,
    stage: _SpeciesStage,
    *,
    override: dict[str, Any] | None,
    fallback_sheet_mon: dict[str, Any] | None,
    max_candidates: int,
    evidence: Sequence[Any] | None,
    evidence_skipped: Sequence[dict[str, Any]],
) -> SpeciesCtsBelief:
    """`build_species_belief`'s second half: the candidates, the marginal reads and the JSON
    parts, from ``stage``'s posterior."""
    base_sid = stage.base_sid
    obs_moves, obs_ability, obs_item = stage.obs_moves, stage.obs_ability, stage.obs_item
    obs_mega, mega_form, obs_obj = stage.obs_mega, stage.mega_form, stage.obs_obj
    base_abilities, notes = stage.base_abilities, stage.notes
    posterior, joint, scored = stage.posterior, stage.joint, stage.scored
    groups = _cluster_groups(posterior.sets) if stage.clustered else []
    ranked = [(cand, prob, source) for cand, prob, source, _keys in groups]
    # Build top-K distinct whole-set candidates
    candidates: list[CtsCandidateSet] = []
    other_prob = 0.0
    if ranked:
        # The share of every consistent set, not of the top K alone: the rest is `other_prob`.
        for idx, (cand, prob, source) in enumerate(ranked[:max_candidates]):
            cand_ruled_out = sorted(obs_obj.ruled_out_items(obs_ability or cand.ability))
            sampled = _candidate_to_sampled(
                reg, prior, base_sid, cand, obs_moves, obs_ability, obs_item, obs_mega, mega_form,
                ruled_out_items=cand_ruled_out,
            )
            key = (cand.item, cand.ability, cand.nature)
            if joint is not None and key in joint.spreads:
                rows = joint.spreads[key]
                spreads = [
                    {"label": jc.label, "sp": dict(zip(STAT_IDS, jc.sp, strict=True)),
                     "weight": round(w, 4), "count": jc.count, "prior": round(jc.prior, 4)}
                    for jc, w in rows
                ]
                best = joint.best_spread(key)
                if best is not None and _evidence_applied(joint):
                    sampled = replace(sampled, sp=dict(zip(STAT_IDS, best.sp, strict=True)))
            else:
                spreads = (
                    [
                        {"label": a.label, "sp": dict(a.sp), "weight": round(a.weight, 4), "count": a.count}
                        for a in prior.spread_archetypes(base_sid, sampled.nature)
                    ]
                    if prior is not None
                    else []
                )
            candidates.append(
                CtsCandidateSet(
                    index=idx,
                    prob=prob,
                    count=cand.count,
                    sampled=sampled,
                    source=source,
                    spreads=spreads,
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
        fb_ability = to_id(str(fallback_sheet_mon.get("ability") or ""))
        if fb_ability not in base_abilities:
            fb_ability = (
                to_id(reg.species[base_sid].abilities[0])
                if base_sid in reg.species and reg.species[base_sid].abilities
                else fb_ability
            )
        fb_item = to_id(str(fallback_sheet_mon["item"])) if fallback_sheet_mon.get("item") else None
        fb_ruled_out = obs_obj.ruled_out_items(obs_ability or fb_ability)
        if fb_item in fb_ruled_out:
            notes.append(f"持ち物 {fb_item} は見た行動と両立しないので外した")
            fb_item = None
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
                    spreads=c.spreads,
                )
                for i, c in enumerate(candidates)
            ],
        ]

    # Marginal probability lists (confirmed facts always 1.0 & tagged confirmed=True)
    post_moves = posterior.move_probs() if posterior is not None else {}
    post_items = posterior.item_probs() if posterior is not None else {}
    post_abilities = posterior.ability_probs() if posterior is not None else {}
    move_probs: list[dict[str, Any]] = []
    seen_mv: set[str] = set()
    for mv in obs_moves:
        move_probs.append({"id": mv, "prob": 1.0, "confirmed": True})
        seen_mv.add(mv)
    for mv, p in list(post_moves.items())[:8]:
        if mv in seen_mv or mv not in reg.moves:
            continue
        if p >= 0.08:
            move_probs.append({"id": mv, "prob": round(p, 3), "confirmed": False})
            seen_mv.add(mv)
    if not move_probs and candidates:
        for mv in candidates[0].sampled.moves:
            move_probs.append({"id": mv, "prob": 1.0, "confirmed": mv in obs_moves})

    item_probs: list[dict[str, Any]] = []
    if obs_item:
        item_probs.append({"id": obs_item, "prob": 1.0, "confirmed": True})
    else:
        for it, p in list(post_items.items())[:5]:
            if it and p >= 0.08:
                item_probs.append({"id": it, "prob": round(p, 3), "confirmed": False})

    ability_probs: list[dict[str, Any]] = []
    if obs_ability:
        ability_probs.append({"id": obs_ability, "prob": 1.0, "confirmed": True})
    else:
        for ab, p in list(post_abilities.items())[:4]:
            if ab and p >= 0.08:
                ability_probs.append({"id": ab, "prob": round(p, 3), "confirmed": False})

    return SpeciesCtsBelief(
        species=base_sid,
        overlap_tier=stage.overlap_tier,
        prior_count=stage.prior_count,
        consistent_count=stage.consistent_count,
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
        observed_mega_ability=stage.obs_mega_ability,
        notes=notes,
        excluded_items=stage.ruled_out_items,
        excluded_abilities=sorted(obs_obj.excluded_abilities),
        sp_probs=(
            [{"label": k, "prob": round(v, 4)} for k, v in joint.sp_probs().items()]
            if joint is not None else []
        ),
        joint=_joint_json(joint) if joint is not None else [],
        evidence=(
            evidence_json(list(evidence), scored, joint.ranges if joint is not None else ())
            if evidence else []
        ),
        evidence_skipped=list(evidence_skipped),
        posterior=posterior,
        cluster_keys=(
            [] if override_active else [keys for _c, _p, _s, keys in groups[: len(candidates)]]
        ),
    )


def _apply_evidence(
    reg: Regulation,
    prior: FieldPrior,
    base_sid: str,
    posterior: Any,  # noqa: ANN401
    evidence: Sequence[Any],
    obs_ability: str | None,
    node: Any,  # noqa: ANN401
) -> tuple[JointPosterior, Any]:
    """The posterior reweighted by the speed / damage evidence, and the raw scores."""
    from .cts_likelihood import score

    fallback = obs_ability or prior._ability_mode(base_sid) or (  # noqa: SLF001
        to_id(reg.species[base_sid].abilities[0]) if reg.species[base_sid].abilities else None
    )
    cands = joint_candidates(
        posterior, lambda nature: prior.spread_archetypes(base_sid, nature or None), fallback
    )
    scored = score(reg, list(evidence), cands, node)
    return joint_posterior(posterior, cands, scored.raw, scored.eps, scored.noise), scored


def _evidence_applied(joint: JointPosterior) -> bool:
    return any(r is not None and r[1] - r[0] > 1e-9 for r in joint.ranges)


def _joint_json(joint: JointPosterior, top: int = 8) -> list[dict[str, Any]]:
    return [
        {"item": c.item, "ability": c.ability, "nature": c.nature, "spLabel": c.label,
         "sp": dict(zip(STAT_IDS, c.sp, strict=True)), "prob": round(p, 4)}
        for c, p in joint.joint[:top]
    ]


def build_match_cts_belief(
    match: dict[str, Any],
    reg: Regulation,
    dec_idx: int,
    *,
    prior: FieldPrior | None = None,
    evidence: bool = True,
    node: Any = None,  # noqa: ANN401
) -> dict[str, SpeciesCtsBelief]:
    """Build per-species CTS belief for all 6 opponent species at turn ``dec_idx``.

    Only what was seen before the turn is used. The opponent's sheet in the record is
    built from the whole match, so the parts of it seen only later are cut out
    (`_sheet_as_of`) before it stands in for a species the tournament data lacks.
    ``evidence`` reads the earlier turns' orders and hits (`cts_likelihood`) into the sets."""
    missing: str | None = None
    if prior is not None:
        fp: FieldPrior | None = prior
    else:
        fp, missing = load_field_prior(reg.meta.format_id)
    foe_six = [to_id(s) for s in (match.get("foeSix") or [])]
    obs_map = extract_turn_observations(match, reg, dec_idx)
    obs_end = _match_observations(match, reg)
    seen_ev: dict[str, list[Any]] = {}
    skipped_ev: list[dict[str, Any]] = []
    if evidence:
        from .cts_likelihood import extract_match_evidence

        seen_ev, skipped_ev = extract_match_evidence(match, reg, dec_idx)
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
            evidence=seen_ev.get(sid),
            evidence_skipped=[s for s in skipped_ev if s["species"] == sid],
            node=node,
        )
        if missing:
            out[sid].notes.append(missing)
    return out


def build_match_seat_belief(
    match: dict[str, Any],
    reg: Regulation,
    dec_idx: int,
    *,
    belief: str | None = None,
    prior: FieldPrior | None = None,
    particles: int = 4,
    node: Any = None,  # noqa: ANN401
) -> dict[str, SpeciesCtsBelief]:
    """`build_match_cts_belief` read the way a CTS seat reads (`SeatBelief` under ``belief``,
    None: `DEFAULT_BELIEF`): the kifu analysis's read. Only what was seen before ``dec_idx``
    is used; the record's own sheet of a species the field lacks (cut to what was seen by
    then, `_sheet_as_of`) stands in for it, and ``ctsOverrides`` are kept. Without a field
    prior it is `build_match_cts_belief`'s (which says why)."""
    fp = prior if prior is not None else load_field_prior(reg.meta.format_id)[0]
    if fp is None:
        return build_match_cts_belief(match, reg, dec_idx, node=node)
    foe_six = [to_id(s) for s in (match.get("foeSix") or [])]
    six = [sid for sid in foe_six if sid in reg.species]
    record = {**match, "decisions": list((match.get("decisions") or [])[: max(0, dec_idx)])}
    obs_map = extract_turn_observations(match, reg, dec_idx)
    obs_end = _match_observations(match, reg)
    sheet_by_sp = {
        _base_species(reg, to_id(str(m.get("species") or ""))): m
        for m in ((match.get("teamSheets") or [{}, {}])[1].get("sheet") or [])
    }
    sheets = {
        sid: _sheet_as_of(reg, sheet_by_sp[sid], obs_map.get(sid), obs_end.get(sid))
        for sid in six if sid in sheet_by_sp
    }
    from .ctsmatch import blank_set

    seat = SeatBelief(reg, fp, belief_config(belief))
    return seat.read(record, six, {sid: blank_set(reg, sid) for sid in six}, particles=particles,
                     node=node, overrides=match.get("ctsOverrides") or {}, fallback_sheets=sheets)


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


def _branch_dims(
    active: Sequence[str],
    beliefs: dict[str, SpeciesCtsBelief],
    max_worlds: int,
    certainty_threshold: float,
    min_candidate_prob: float,
) -> list[tuple[str, list[CtsCandidateSet]]]:
    """The uncertain active species a world choice branches over, each with its live sets."""
    out: list[tuple[str, list[CtsCandidateSet]]] = []
    for sid in active:
        b = beliefs.get(sid)
        if b is None or b.override_active or len(b.candidates) < 2:
            continue
        if b.candidates[0].prob < certainty_threshold:
            live = [
                c for i, c in enumerate(b.candidates[: max(2, max_worlds)])
                if i < 2 or c.prob >= min_candidate_prob
            ]
            out.append((sid, live))
    return out


def _joint_combos(
    branch_dims: Sequence[tuple[str, list[CtsCandidateSet]]], max_worlds: int
) -> list[tuple[float, dict[str, CtsCandidateSet]]]:
    """The heaviest ``max_worlds`` joint choices over ``branch_dims``, weights summing to 1."""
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
    return [(w / w_sum, mapping) for w, mapping in combos]


def set_combos(
    active: Sequence[str],
    beliefs: dict[str, SpeciesCtsBelief],
    *,
    max_worlds: int = 4,
    certainty_threshold: float = 0.85,
    min_candidate_prob: float = 0.05,
    joint: Any = None,  # noqa: ANN401 - a JointRead
    bench: Sequence[tuple[str, float]] = (),
    bench_dims: int = 0,
    bench_extra: int = 0,
) -> list[tuple[float, dict[str, CtsCandidateSet]]]:
    """`build_cts_worlds`'s choice of worlds without a position: up to ``max_worlds`` (weight,
    species -> set) over the uncertain ``active`` species, heaviest first; the species not
    named take their likeliest set. Nothing uncertain is one empty choice of weight 1.

    ``joint`` (a v2 belief's `JointRead`) weighs each choice by the team-paste mixture
    instead of the product of the species' probabilities.

    ``bench`` (species, P(it stands on the bench)) and ``bench_dims`` > 0: the choice also
    branches over up to ``bench_dims`` uncertain bench species (the same rule as an active
    one's), those whose likeliest set is wrong most often first (P(on the bench) times one
    less its likeliest set's probability). 0 is the bench at its likeliest set, as before.

    With ``bench_extra`` > 0 the bench does not compete with the active Pokemon for the
    ``max_worlds``: those stay the active-only choice, each at its own weight, holding the
    bench sets likeliest with it, and up to ``bench_extra`` more worlds hold the heaviest
    other bench sets with one of them; an active choice's weight is shared among its worlds
    by their joint probabilities (`_bench_extra`)."""
    dims = _branch_dims(active, beliefs, max_worlds, certainty_threshold, min_candidate_prob)
    bench_dims_got: list[tuple[str, list[CtsCandidateSet]]] = []
    if bench_dims > 0 and bench:
        p_in = {sid: p for sid, p in bench if sid not in active and p > 0.0}
        extra = _branch_dims(list(p_in), beliefs, max_worlds, certainty_threshold, min_candidate_prob)
        extra.sort(key=lambda d: -p_in[d[0]] * (1.0 - beliefs[d[0]].candidates[0].prob))
        bench_dims_got = extra[:bench_dims]
    if bench_extra > 0 and bench_dims_got:
        return _bench_extra(dims, bench_dims_got, max_worlds, bench_extra, joint)
    dims = dims + bench_dims_got
    if not dims:
        return [(1.0, {})]
    return _combos(dims, max_worlds, joint)


def _combos(
    dims: Sequence[tuple[str, list[CtsCandidateSet]]], max_worlds: int, joint: Any,  # noqa: ANN401
) -> list[tuple[float, dict[str, CtsCandidateSet]]]:
    """The heaviest ``max_worlds`` choices over ``dims`` (the mixture's where it reads them)."""
    if joint is not None:
        got = joint.combos(dims, max_worlds)
        if got:
            return got
    return _joint_combos(dims, max_worlds)


def _bench_extra(  # noqa: PLR0913
    active_dims: Sequence[tuple[str, list[CtsCandidateSet]]],
    bench_dims: Sequence[tuple[str, list[CtsCandidateSet]]],
    max_worlds: int, extra: int, joint: Any,  # noqa: ANN401
) -> list[tuple[float, dict[str, CtsCandidateSet]]]:
    """`set_combos` with ``bench_extra``: the active-only choices A (as without the bench,
    weights ``w_a``), each with its likeliest bench choice, then the ``extra`` heaviest other
    (active in A, bench) pairs by joint probability. A pair (a, b) weighs
    ``w_a * P(a, b) / sum of P(a, b') over a's kept b'``: the active choices keep their
    weights and the bench is read from the joint within each."""
    act = _combos(active_dims, max_worlds, joint) if active_dims else [(1.0, {})]
    dims = [*active_dims, *bench_dims]
    size = 1
    for _sid, live in dims:
        size *= len(live)
    whole = _combos(dims, size, joint)
    active_sids = [sid for sid, _ in active_dims]

    def key_of(mapping: dict[str, CtsCandidateSet]) -> tuple[int, ...]:
        return tuple(mapping[sid].index for sid in active_sids)

    index = {key_of(m): k for k, (_w, m) in enumerate(act)}
    # Per kept active choice, its pairs heaviest first (`whole` is sorted heaviest first).
    pairs: dict[int, list[tuple[float, dict[str, CtsCandidateSet]]]] = {k: [] for k in range(len(act))}
    for w, mapping in whole:
        k = index.get(key_of(mapping))
        if k is not None:
            pairs[k].append((w, mapping))
    kept = {k: got[:1] for k, got in pairs.items()}
    rest = sorted(((w, k, m) for k, got in pairs.items() for w, m in got[1:] if w > 0.0),
                  key=lambda t: -t[0])
    for w, k, m in rest[:extra]:
        kept[k].append((w, m))
    out: list[tuple[float, dict[str, CtsCandidateSet]]] = []
    for k, (w_a, m_a) in enumerate(act):
        got = kept[k]
        total = sum(w for w, _m in got)
        if not got or total <= 0.0:
            out.append((w_a, m_a))
            continue
        out += [(w_a * w / total, m) for w, m in got]
    out.sort(key=lambda t: -t[0])
    return out


def build_cts_worlds(
    reg: Regulation,
    pos: Position,
    base_foe_roster: Roster,
    beliefs: dict[str, SpeciesCtsBelief],
    *,
    loc: Any = None,
    max_worlds: int = 4,
    certainty_threshold: float = 0.85,
    min_candidate_prob: float = 0.05,
) -> list[CtsWorld]:
    """Enumerate up to ``max_worlds`` plausible opponent worlds over uncertain active sets.

    Each active opponent Pokemon whose top candidate is below ``certainty_threshold``
    (and not manually overridden) branches over its candidates holding at least
    ``min_candidate_prob`` (at most ``max_worlds`` of them, and always its top 2), so one
    uncertain species with four live item/move variants gives four worlds rather than two.
    The joint combinations are kept by weight, top ``max_worlds``, renormalised to 1.
    Non-branching species use their highest-probability posterior set.
    """
    from .names import localiser

    loc_obj = loc or localiser(reg, "ja")
    active_foe_species = [
        _base_species(reg, mon.base_species)
        for mon in pos.sides[1].active_pokemon()
        if mon is not None and not mon.fainted
    ]

    branch_dims = _branch_dims(
        active_foe_species, beliefs, max_worlds, certainty_threshold, min_candidate_prob
    )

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

    combos = _joint_combos(branch_dims, max_worlds)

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
        dims = dict(branch_dims)
        for sid, cand in mapping.items():
            sp_ja = loc_obj.species(sid)
            b = beliefs[sid]
            obs_set = set(b.observed_moves)
            # Highlight item if it varies across candidates, plus first unrevealed distinguishing move
            live = dims[sid]
            all_items = {c.sampled.item for c in live}
            all_moves_common = set.intersection(*(set(c.sampled.moves) for c in live))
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
                weight=raw_w,
                diff_tags=tags,
                position=w_pos,
                foe_roster=_world_roster(base_foe_roster, new_sets),
            )
        )
    return worlds


#: Phase C-1: each side's root menu width a CTS move read ranks per world (`world_menus`).
CTS_MENU_WIDTH = 16


def _default_menus(reg: Regulation, limits: tuple[int, int], leaf: Any) -> Any:  # noqa: ANN401
    """Both sides' menus of a world position: the served VPQ arm's policy ranking
    (`rootmenus.vp_menus`) where one is installed, else the Q's ``q-nocover`` (`selfplay._menus`)."""
    from . import vpq

    try:
        vpq.installed()
        have_vp = True
    except RuntimeError:
        have_vp = False
    if have_vp:
        from .rootmenus import vp_menus

        return lambda pos: vp_menus(reg, pos, (pos, pos), limits)
    from .chance import ChanceConfig
    from .selfplay import _menus

    return lambda pos: _menus(reg, pos, limits, leaf, ChanceConfig.matrix(), True, rank_fill="q-nocover")


def world_menus(
    reg: Regulation,
    worlds: Sequence[CtsWorld],
    me: int,
    limits: tuple[int, int] = (CTS_MENU_WIDTH, CTS_MENU_WIDTH),
    *,
    leaf: Any = None,  # noqa: ANN401 - an inference.RemoteValue
    menus: Any = None,  # noqa: ANN401 - Position -> (side 0's menu, side 1's menu)
) -> tuple[list[Any], list[list[Any]]]:
    """Phase C-1: our one menu and the other side's menu in each world. Each world is ranked on
    its own position (`_default_menus`, or ``menus``), so a world whose Pokemon holds another
    item or other moves offers the other side its own actions (a Choice Scarf world's attacks, a
    Heatranite world's Magma Storm). Our legal pool is the same in every world; our menu is the
    heaviest world's ranking of it (``worlds`` come heaviest first)."""
    if not worlds:
        raise ValueError("no CTS world to read")
    rank = menus if menus is not None else _default_menus(reg, limits, leaf)
    per = [rank(w.position) for w in worlds]
    you = 1 - me
    ours = list(per[0][me])
    other = [list(p[you]) for p in per]
    if not ours or any(not o for o in other):
        raise ValueError("a CTS world has an empty menu")
    return ours, other


def solve_cts_move(  # noqa: PLR0913 - the worlds, the leaf and the read's settings
    reg: Regulation,
    pos: Position,
    worlds: Sequence[CtsWorld],
    me: int,
    leaf: Any,  # noqa: ANN401 - an inference.RemoteValue
    *,
    budget: Any,  # noqa: ANN401 - ChanceConfig
    cells: float = 0,
    cost: Any = None,  # noqa: ANN401 - legacy: a deepen.Cost read with ``cells``
    search_budget: Any = None,  # noqa: ANN401 - deepen.SearchBudget
    sm: dict[str, Any] | None = None,
    limits: tuple[int, int] = (CTS_MENU_WIDTH, CTS_MENU_WIDTH),
    menus: Any = None,  # noqa: ANN401
    progress: Any = None,  # noqa: ANN401
    include_payoff: bool = False,
    levels: int | None = None,
    decided: float | None = None,
) -> Any:  # noqa: ANN401 - humanplay.SolvedMove
    """Phase C-1: side ``me``'s move read by M-SM over the CTS worlds ``worlds`` (from
    `build_cts_worlds`): one Bayesian root whose type k is world k at its weight, playing world
    k's own menu (`world_menus`; the port's ``theirsByWorld``), each world filled and resolved on
    its own position. One world is the plain read of that world. ``search_budget`` (or the
    legacy ``cost``/``cells``) is the budget as `humanplay.solve_move` reads it; ``sm`` M-SM's
    settings (`engine_deepen.sm_settings` keys). The answer is `humanplay.SolvedMove`; its
    ``q_source`` snapshot holds each world's reply on its own menu (``ysByWorld``) and their
    mixture (``otherMarginal``)."""
    from . import humanplay
    from .hidden import Determinization

    ours, other = world_menus(reg, worlds, me, limits, leaf=leaf, menus=menus)
    you = 1 - me
    total = sum(float(w.weight) for w in worlds) or 1.0
    items = [Determinization(position=w.position, species=(), slots=(), weight=float(w.weight) / total,
                             exact=True) for w in worlds]
    spreads = {you: items}
    side0, side1 = (ours, other[0]) if me == 0 else (other[0], ours)
    return humanplay.solve_move(
        reg, worlds[0].position if len(worlds) == 1 else pos, me, side0, side1, spreads, leaf,
        budget=budget, exact=False, cells=cells, cost=cost, search_budget=search_budget,
        search="sm", sm=sm,
        other_by_world=other if len(worlds) > 1 else None, progress=progress,
        include_payoff=include_payoff, levels=levels, decided=decided,
    )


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
    match["ctsBeliefSummary"] = cts_belief_summary(last_beliefs)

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


def cts_belief_summary(
    beliefs: dict[str, SpeciesCtsBelief],
    worlds: Sequence[CtsWorld] = (),
) -> dict[str, Any]:
    """The ``ctsBelief`` summary the screen and the ``pokeuraou-match-v2`` record read.

    Per species: the item, ability and move reads, the SP archetype read, what the rules
    ruled out, the heaviest joint reads and the speed / damage evidence (applied and
    skipped); then the worlds' labels and weights. Plain JSON, keys in a fixed order."""
    species: dict[str, Any] = {}
    for sid in sorted(beliefs):
        b = beliefs[sid]
        applied = [e for e in b.evidence if e.get("applied")]
        species[sid] = {
            "items": list(b.item_probs),
            "abilities": list(b.ability_probs),
            "moves": list(b.move_probs),
            "spArchetypes": list(b.sp_probs),
            "ruledOutItems": list(b.excluded_items),
            "ruledOutAbilities": list(b.excluded_abilities),
            "joint": list(b.joint),
            "evidence": {
                "speed": sum(1 for e in applied if e["kind"] == "speed"),
                "damage": sum(1 for e in applied if e["kind"] == "damage"),
                "skipped": len(b.evidence_skipped) + len(b.evidence) - len(applied),
                "items": list(b.evidence),
                "skippedItems": list(b.evidence_skipped),
            },
        }
    return {
        "schema": "pokeuraou-cts-belief-v1",
        "species": species,
        "worlds": [
            {
                "label": w.label,
                "weight": round(float(w.weight), 4),
                "tags": list(w.diff_tags),
                "sets": {
                    _base_species(w.foe_roster.reg, s.species): {
                        "item": s.item, "ability": s.ability, "nature": s.nature,
                        "sp": dict(s.sp), "moves": list(s.moves),
                    }
                    for s in w.foe_roster.sets
                },
            }
            for w in worlds
        ],
    }




# ----------------------------------------------------------------------------- belief v2


#: The negative-evidence rules a v2 belief can apply (`cts_soft`).
NEGATIVE_RULES = ("entry", "leftovers", "sitrus", "sash", "lifeorb")


@dataclass(frozen=True)
class BeliefConfig:
    """How a CTS seat reads the other side's sets (``cts_belief=`` of a ``--cts`` condition).

    ``v1`` is the per-species product (`build_species_belief`, unchanged). The v2 parts, each
    off in v1 and each its own knob for the ablations:

    - ``joint``: the prior mass of the team-paste component (`JointRead`), field teams sharing
      at least ``joint_min_shared`` of the six weighted ``joint_decay ** (K - k)``;
    - ``negative``: the bounded negative-evidence rules (`cts_soft`), each scaling the sets
      it speaks against by ``negative_floor`` (never zero);
    - ``choice``: the likelihood ratio for a Choice item of each move repeated in one stay
      (`cts_soft`; 1 is off);
    - ``clause``: an item another of the six has shown is scaled by ``negative_floor`` (the
      Item Clause), and a world whose two branching sets share an item is dropped from the
      product part.

    The shared parts, each its own knob so a match can pit them against each other:

    - ``evidence``: how the speed and damage evidence is read (`cts_likelihood`):
      ``legacy`` (as shipped on 2026-12-11, `cts_evidence_legacy`), ``guard`` (the guards
      against false evidence, S1), ``midturn`` (and the mid-turn snapshots, S3) or ``none``;
    - ``spreads``: False reads every set's spread as the neutral one (``nosp``: the prior's
      pool spreads unused, as when the M-D pools held none);
    - ``marginal_variants``: the item variants of the marginal sets (`Smoothing`; None:
      the prior's).

    The worlds a move read is given (`ctsmatch.CtsSeat.set_worlds`), off by default:

    - ``bench``: the most bench species the worlds branch over besides the active ones
      (0: the bench at its likeliest set); ``bench_unseen`` lets a species not yet seen
      (brought or not) be one of them, weighed by its chance of being brought;
      ``bench_extra`` > 0 keeps the active-only worlds and adds that many bench worlds
      (`set_combos`) instead of letting the bench compete for them;
    - ``worlds``: the most worlds of a move read (None: the run's ``--cts-sheets``)."""

    name: str = "v1"
    joint: float = 0.0
    joint_min_shared: int = 2
    joint_decay: float = 0.4
    negative: frozenset[str] = frozenset()
    negative_floor: float = 0.02
    choice: float = 1.0
    clause: bool = False
    evidence: str = "guard"
    spreads: bool = True
    marginal_variants: int | None = None
    bench: int = 0
    bench_unseen: bool = False
    bench_extra: int = 0
    worlds: int | None = None

    @property
    def is_v1(self) -> bool:
        return (self.joint <= 0.0 and not self.negative and self.choice == 1.0
                and not self.clause)


#: v2 as the offline replay chose it (`tools/belief_replay.py`, 520 CTS games, held-out
#: and shipped priors): the paste at prior mass 0.5 (0.35 ties on item and ability, 0.5 reads
#: full sets better), every negative rule (no false positive against the true sheets), the
#: Item Clause, and no Choice factor (its ratio, 2.8 as counted, moved v2's log-loss and
#: Brier score the wrong way by a hair: ``choice2`` is there to try).
V2_JOINT = 0.5
V2_CHOICE = 1.0
V2_NEGATIVE = frozenset(NEGATIVE_RULES)
#: Default CTS belief when a condition leaves ``cts_belief`` unset (promoted after the 600-pair
#: held-out CTS 4 s AIVAT SPRT + 100-pair shipped-prior check, 2026-12-11).
#: Default CTS belief when a condition leaves ``cts_belief`` unset (promoted to ``v3`` after
#: the disjoint-player real-SP 4 s AIVAT SPRT accepted H1 at pair 215, +34.0 Elo [+12.9, +55.3],
#: calibration 5.0%/4.9%, 2026-12-11).
DEFAULT_BELIEF = "v3"
#: The bench species ``bx<N>`` branches over when no ``bench<N>`` names how many.
BENCH_EXTRA_DIMS = 2
#: The evidence readings (`BeliefConfig.evidence`).
EVIDENCE_MODES = ("legacy", "guard", "midturn", "none")
#: v3: v2 with the mid-turn snapshots (S3) and 8 item variants of the marginal sets.
V3_MARGINAL_VARIANTS = 8
#: Named specs: the arms of the S0-S3 matches. ``v2_old`` is v2 as shipped at a0a41d08 (the
#: neutral spreads the empty M-D pools gave, the evidence before the guards); ``v2_s0`` adds
#: the pool spreads (S0) only.
BELIEF_ALIASES = {
    "v2_old": "v2+nosp+ev_legacy",
    "v2_s0": "v2+ev_legacy",
}


def belief_config(spec: str | None) -> BeliefConfig:
    """A ``cts_belief=`` spec: ``v1``, ``v2`` or ``v3`` (or an alias of `BELIEF_ALIASES`),
    then ``+``-joined knobs: ``joint`` (or ``joint0.3``: its prior mass), ``shared3`` (the
    least species a pasted team shares), ``decay0.5``, ``neg`` (every rule) or ``neg_<rule>``
    (one of `NEGATIVE_RULES`), ``floor0.05``, ``choice`` (or ``choice2.5``: its ratio),
    ``clause``, and ``nojoint`` / ``noneg`` / ``nochoice`` / ``noclause`` to turn a part of v2
    off; ``ev_<mode>`` (one of `EVIDENCE_MODES`) or ``noevid``, ``nosp`` / ``sp``, ``mv8``
    (the marginal item variants); ``bench2`` (the seen bench species the worlds may branch
    over), ``benchu2`` (and the unseen ones), ``bx2`` (the bench worlds added beside the
    active ones; alone it branches over `BENCH_EXTRA_DIMS` seen bench species), ``worlds6``
    (the move read's most worlds). None is `DEFAULT_BELIEF` (``v3``).

    v1 and v2 read the evidence with the guards (``ev_guard``) and the prior's spreads; v3
    is v2 with ``ev_midturn`` and ``mv8``."""
    text = (spec or DEFAULT_BELIEF).strip().lower()
    head, plus, rest = text.partition("+")
    if head in BELIEF_ALIASES:
        text = BELIEF_ALIASES[head] + (plus + rest if rest else "")
    tokens = [t for t in text.split("+") if t]
    if not tokens or tokens[0] not in ("v1", "v2", "v3"):
        raise ValueError(f"a CTS belief is v1, v2 or v3 with +knobs, not {spec!r}")
    name = (spec or DEFAULT_BELIEF).strip().lower()
    if tokens[0] in ("v2", "v3"):
        cfg = BeliefConfig(name=name, joint=V2_JOINT, negative=V2_NEGATIVE, choice=V2_CHOICE,
                           clause=True)
        if tokens[0] == "v3":
            cfg = replace(cfg, evidence="midturn", marginal_variants=V3_MARGINAL_VARIANTS)
    else:
        cfg = BeliefConfig(name=name)

    def number(token: str, head: str) -> float:
        try:
            return float(token[len(head):])
        except ValueError:
            raise ValueError(f"{token!r} in CTS belief {spec!r}: {head} takes a number") from None

    for token in tokens[1:]:
        if token == "joint":
            cfg = replace(cfg, joint=cfg.joint or V2_JOINT)
        elif token.startswith("joint"):
            cfg = replace(cfg, joint=number(token, "joint"))
        elif token.startswith("shared"):
            cfg = replace(cfg, joint_min_shared=int(number(token, "shared")))
        elif token.startswith("decay"):
            cfg = replace(cfg, joint_decay=number(token, "decay"))
        elif token == "neg":
            cfg = replace(cfg, negative=frozenset(NEGATIVE_RULES))
        elif token.startswith("neg_"):
            rule = token[4:]
            if rule not in NEGATIVE_RULES:
                raise ValueError(f"{token!r} in CTS belief {spec!r}: rules are {NEGATIVE_RULES}")
            cfg = replace(cfg, negative=cfg.negative | {rule})
        elif token.startswith("floor"):
            cfg = replace(cfg, negative_floor=number(token, "floor"))
        elif token == "choice":
            cfg = replace(cfg, choice=V2_CHOICE if V2_CHOICE != 1.0 else 2.0)
        elif token.startswith("choice"):
            cfg = replace(cfg, choice=number(token, "choice"))
        elif token == "clause":
            cfg = replace(cfg, clause=True)
        elif token == "nojoint":
            cfg = replace(cfg, joint=0.0)
        elif token == "noneg":
            cfg = replace(cfg, negative=frozenset())
        elif token == "nochoice":
            cfg = replace(cfg, choice=1.0)
        elif token == "noclause":
            cfg = replace(cfg, clause=False)
        elif token.startswith("ev_"):
            mode = token[3:]
            if mode not in EVIDENCE_MODES:
                raise ValueError(f"{token!r} in CTS belief {spec!r}: evidence is one of {EVIDENCE_MODES}")
            cfg = replace(cfg, evidence=mode)
        elif token == "noevid":
            cfg = replace(cfg, evidence="none")
        elif token == "nosp":
            cfg = replace(cfg, spreads=False)
        elif token == "sp":
            cfg = replace(cfg, spreads=True)
        elif token.startswith("mv"):
            cfg = replace(cfg, marginal_variants=int(number(token, "mv")))
        elif token.startswith("benchu"):
            cfg = replace(cfg, bench=int(number(token, "benchu")), bench_unseen=True)
        elif token.startswith("bench"):
            cfg = replace(cfg, bench=int(number(token, "bench")), bench_unseen=False)
        elif token.startswith("worlds"):
            cfg = replace(cfg, worlds=int(number(token, "worlds")))
        elif token.startswith("bx"):
            cfg = replace(cfg, bench_extra=int(number(token, "bx")))
        else:
            raise ValueError(f"unknown knob {token!r} in CTS belief {spec!r}")
    if not 0.0 <= cfg.joint < 1.0 or not 0.0 < cfg.negative_floor <= 1.0 or cfg.choice <= 0.0:
        raise ValueError(f"CTS belief {spec!r}: joint is in [0, 1), floor in (0, 1], choice > 0")
    if cfg.joint_min_shared < 2 or not 0.0 < cfg.joint_decay <= 1.0:
        raise ValueError(f"CTS belief {spec!r}: shared is 2 or more, decay in (0, 1]")
    if cfg.marginal_variants is not None and cfg.marginal_variants < 1:
        raise ValueError(f"CTS belief {spec!r}: mv is 1 or more")
    if cfg.bench < 0 or cfg.bench_extra < 0 or (cfg.worlds is not None and cfg.worlds < 1):
        raise ValueError(f"CTS belief {spec!r}: bench and bx are 0 or more, worlds 1 or more")
    if cfg.bench_extra > 0 and cfg.bench == 0:
        cfg = replace(cfg, bench=BENCH_EXTRA_DIMS)
    return cfg


#: `prior_for`'s copies: (id of the prior, spreads, marginal variants) -> (prior, copy).
_PRIOR_VIEWS: dict[tuple[int, bool, int | None], tuple[FieldPrior, FieldPrior]] = {}


def prior_for(prior: FieldPrior, config: BeliefConfig) -> FieldPrior:
    """``prior`` as ``config`` reads it: without its pool spreads (``nosp``: every spread
    neutral) and with its marginal item variants (``mv8``). The same prior when neither
    applies; a copy kept per prior otherwise (the field itself is shared, not copied)."""
    import copy

    mv = config.marginal_variants
    if config.spreads and (mv is None or mv == prior.smoothing.marginal_variants):
        return prior
    key = (id(prior), config.spreads, mv)
    got = _PRIOR_VIEWS.get(key)
    if got is not None and got[0] is prior:
        return got[1]
    view = copy.copy(prior)
    if not config.spreads:
        view.spreads = {}
        view.spread_items = {}
        view.pool_teams = 0
    if mv is not None:
        view.smoothing = replace(prior.smoothing, marginal_variants=mv)
    _PRIOR_VIEWS[key] = (prior, view)
    return view


def apply_factors(posterior: Any, factors: Sequence[Any]) -> Any:  # noqa: ANN401
    """``posterior`` (a `rankedentry.SetPosterior`) with each set scaled by the soft factors
    that match it (`cts_soft.SoftFactor.weight`), renormalised; its ``evidence`` carries the
    factors' mean."""
    if not factors or not posterior.sets:
        return posterior
    scaled = []
    for one in posterior.sets:
        c = one.candidate
        w = 1.0
        for f in factors:
            w *= f.weight(c.item, c.ability)
        scaled.append((one, one.prob * w))
    total = sum(v for _o, v in scaled)
    if total <= 0.0:
        return posterior
    ranked = sorted(scaled, key=lambda kv: -kv[1])
    sets = tuple(replace(one, prob=v / total) for one, v in ranked)
    field_mass = sum(one.prob for one in sets if one.source == "field")
    return replace(posterior, sets=sets, field_mass=field_mass, marginal_mass=1.0 - field_mass,
                   evidence=posterior.evidence * total)


@dataclass(frozen=True)
class PasteIndex:
    """The field teams of one opposing six that share at least ``min_shared`` of it: each
    team's prior weight (``decay ** (K - k)``, normalised) and its member of each shared
    species. Built once per seat (the six is fixed at team preview)."""

    six: tuple[str, ...]
    weights: np.ndarray
    members: tuple[dict[str, Any], ...]

    @classmethod
    def build(cls, prior: FieldPrior, six: Sequence[str], *, min_shared: int, decay: float) -> PasteIndex:
        wanted = frozenset(six)
        weights: list[float] = []
        members: list[dict[str, Any]] = []
        for index, species in enumerate(prior.team_species):
            shared = species & wanted
            if len(shared) < min_shared:
                continue
            team = prior.standings.teams[index]
            got = {m.species: m for m in team.members if m.species in shared}
            weights.append(decay ** (len(wanted) - len(got)))
            members.append(got)
        w = np.asarray(weights, dtype=np.float64)
        if w.size:
            w = w / w.sum()
        return cls(tuple(six), w, tuple(members))


def _member_key(member: Any) -> tuple[Any, ...]:  # noqa: ANN401
    return (member.ability, member.item, member.nature, tuple(sorted(member.moves)))


@dataclass
class JointRead:
    """A v2 belief's team-paste mixture over the opposing six.

    Two components. The product one is v1's: each species' posterior on its own. The paste
    one picks a field team ``t`` (prior ``pi_t``) whose members are the sets of the species it
    shares; the rest are the product's. Given the observations ``O``:
    ``P(O | t) / P(O | product) = prod_{s in t} L_s(m_ts) / Z_s`` (``L_s`` a set's likelihood
    of what species ``s`` showed, ``Z_s`` its evidence under the product, `SetPosterior.evidence`),
    so the paste component's posterior mass is ``a R / (a R + 1 - a)`` with ``R = sum_t pi_t
    r_t`` and its teams weigh ``pi_t r_t / R``. A team any of whose members contradicts what
    was seen weighs 0; with every team at 0 the read is v1's (an unseen paste)."""

    #: The paste component's posterior mass.
    w: float
    #: The paste teams' posterior weights (within the component) and their members' set keys.
    teams: list[tuple[float, dict[str, tuple[Any, ...]]]]
    #: Per species, the product component's posterior over set keys.
    product: dict[str, dict[tuple[Any, ...], float]]
    clause: bool = False
    #: Per species, each candidate's member keys and item (`bind`).
    cluster_keys: dict[str, list[frozenset]] = field(default_factory=dict)
    cluster_items: dict[str, list[str | None]] = field(default_factory=dict)

    def marginal(self, sid: str) -> dict[tuple[Any, ...], float]:
        """Species ``sid``'s set keys under the mixture."""
        prod = self.product.get(sid, {})
        pinned: dict[tuple[Any, ...], float] = {}
        held = 0.0
        for wt, keys in self.teams:
            key = keys.get(sid)
            if key is not None:
                pinned[key] = pinned.get(key, 0.0) + wt
                held += wt
        free = (1.0 - self.w) + self.w * (1.0 - held)
        out = {k: free * p for k, p in prod.items()}
        for key, wt in pinned.items():
            out[key] = out.get(key, 0.0) + self.w * wt
        return out

    def bind(self, beliefs: dict[str, SpeciesCtsBelief]) -> None:
        for sid, b in beliefs.items():
            self.cluster_keys[sid] = list(b.cluster_keys)
            self.cluster_items[sid] = [c.sampled.item for c in b.candidates[: len(b.cluster_keys)]]

    def prob(self, choice: dict[str, frozenset]) -> float:
        """The mixture's probability that each species in ``choice`` holds one of its keys."""
        prod = 1.0
        mass = {}
        for sid, keys in choice.items():
            table = self.product.get(sid, {})
            mass[sid] = sum(table.get(k, 0.0) for k in keys)
            prod *= mass[sid]
        paste = 0.0
        for wt, members in self.teams:
            term = wt
            for sid, keys in choice.items():
                key = members.get(sid)
                term *= mass[sid] if key is None else (1.0 if key in keys else 0.0)
                if term == 0.0:
                    break
            paste += term
        return (1.0 - self.w) * prod + self.w * paste

    def combos(
        self, dims: Sequence[tuple[str, list[CtsCandidateSet]]], max_worlds: int,
    ) -> list[tuple[float, dict[str, CtsCandidateSet]]]:
        """`set_combos`'s worlds over ``dims`` weighed by the mixture (the heaviest
        ``max_worlds``, summing to 1); empty when a species has no bound candidate keys."""
        for sid, live in dims:
            keys = self.cluster_keys.get(sid) or []
            if any(c.index >= len(keys) for c in live):
                return []
        # The teams grouped by the candidate each pins of every branching species (-1: one
        # outside the live candidates, None: the team does not hold the species).
        sids = [sid for sid, _ in dims]
        index_of = {
            sid: {key: c.index for c in live for key in self.cluster_keys[sid][c.index]}
            for sid, live in dims
        }
        groups: dict[tuple[int | None, ...], float] = {}
        for wt, members in self.teams:
            sig = tuple(
                None if members.get(sid) is None else index_of[sid].get(members[sid], -1)
                for sid in sids
            )
            groups[sig] = groups.get(sig, 0.0) + wt
        mass = {
            sid: {c.index: sum(self.product.get(sid, {}).get(k, 0.0)
                               for k in self.cluster_keys[sid][c.index]) for c in live}
            for sid, live in dims
        }
        combos: list[tuple[float, dict[str, CtsCandidateSet]]] = []
        for prod in itertools.product(*(cands for _, cands in dims)):
            mapping = {sid: cand for sid, cand in zip(sids, prod, strict=True)}
            p_prod = 1.0
            for sid, cand in mapping.items():
                p_prod *= mass[sid][cand.index]
            if self.clause:
                items = [self.cluster_items[sid][c.index] for sid, c in mapping.items()]
                items = [i for i in items if i]
                if len(items) != len(set(items)):
                    p_prod = 0.0
            p_paste = 0.0
            for sig, wt in groups.items():
                term = wt
                for sid, pinned, cand in zip(sids, sig, prod, strict=True):
                    term *= mass[sid][cand.index] if pinned is None else float(pinned == cand.index)
                    if term == 0.0:
                        break
                p_paste += term
            combos.append(((1.0 - self.w) * p_prod + self.w * p_paste, mapping))
        combos.sort(key=lambda x: -x[0])
        combos = combos[:max_worlds]
        total = sum(w for w, _ in combos)
        if total <= 0.0:
            return []
        return [(w / total, mapping) for w, mapping in combos]


class SeatBelief:
    """One CTS seat's read of the other side's six under a `BeliefConfig`: v1's per-species
    `build_species_belief` unchanged, or v2's soft factors (`cts_soft`) and team-paste mixture
    (`JointRead`) on the same per-species posteriors."""

    def __init__(self, reg: Regulation, prior: FieldPrior, config: BeliefConfig) -> None:
        self.reg = reg
        #: The prior as the config reads it (`prior_for`: ``nosp``, ``mv8``).
        self.prior = prior_for(prior, config)
        self.config = config
        #: The last read's mixture (v2 with ``joint``), else None.
        self.joint: JointRead | None = None
        #: The last read's soft factors by species (v2), for the replay's audit.
        self.factors: dict[str, list[Any]] = {}
        self._paste: PasteIndex | None = None

    def read(  # noqa: PLR0913 - the record, the six, and what stands in for the field
        self, record: dict[str, Any], six: Sequence[str], fallbacks: dict[str, SampledSet],
        *, particles: int, node: Any = None,  # noqa: ANN401
        overrides: dict[str, dict[str, Any]] | None = None,
        fallback_sheets: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, SpeciesCtsBelief]:
        """Each of ``six``'s `SpeciesCtsBelief` from ``record`` (a seat's record: everything
        before its last decision). ``fallbacks`` stand in for a species the field lacks
        (``fallback_sheets``: a record's own sheet of it, in their place); ``overrides`` are
        the sets given by hand (a kifu's ``ctsOverrides``)."""
        from .cts_likelihood import extract_match_evidence

        reg, prior, cfg = self.reg, self.prior, self.config
        n = len(record["decisions"])
        observed = extract_turn_observations(record, reg, n)
        evidence, skipped = ({}, []) if cfg.evidence == "none" else extract_match_evidence(
            record, reg, n, mode=cfg.evidence)

        overrides = overrides or {}

        def sheet(sid: str) -> dict[str, Any]:
            if fallback_sheets and fallback_sheets.get(sid) is not None:
                return fallback_sheets[sid]
            fb = fallbacks[sid]
            return {"species": sid, "ability": fb.ability, "item": None, "nature": fb.nature,
                    "sp": dict(fb.sp), "moves": []}

        if cfg.is_v1:
            self.joint = None
            return {
                sid: build_species_belief(
                    reg, prior, sid, six, obs_dict=observed.get(sid), override=overrides.get(sid),
                    fallback_sheet_mon=sheet(sid), max_candidates=particles, evidence=evidence.get(sid),
                    evidence_skipped=[s for s in skipped if s["species"] == sid], node=node,
                )
                for sid in six
            }
        from .cts_soft import soft_factors

        stages = {sid: _species_stage(reg, prior, sid, six, observed.get(sid), None,
                                      evidence.get(sid), node) for sid in six}
        self.factors = soft_factors(record, reg, n, cfg, observed, six)
        for sid, stage in stages.items():
            got = self.factors.get(sid)
            if got and stage.clustered and stage.posterior is not None:
                stage.posterior = apply_factors(stage.posterior, got)
        joint = self._joint(six, stages) if cfg.joint > 0.0 else None
        out = {
            sid: _finish_species_belief(
                reg, prior, stage, override=overrides.get(sid), fallback_sheet_mon=sheet(sid),
                max_candidates=particles, evidence=evidence.get(sid),
                evidence_skipped=[s for s in skipped if s["species"] == sid],
            )
            for sid, stage in stages.items()
        }
        if joint is not None:
            joint.bind(out)
        self.joint = joint
        return out

    def _joint(self, six: Sequence[str], stages: dict[str, _SpeciesStage]) -> JointRead | None:
        cfg = self.config
        if self._paste is None or self._paste.six != tuple(six):
            self._paste = PasteIndex.build(self.prior, six, min_shared=cfg.joint_min_shared,
                                           decay=cfg.joint_decay)
        paste = self._paste
        live = {sid: st for sid, st in stages.items()
                if st.clustered and st.posterior is not None and st.posterior.sets}
        product = {sid: {set_key_of(one.candidate): one.prob for one in st.posterior.sets}
                   for sid, st in live.items()}
        if not paste.members:
            return None
        factors = self.factors
        ratio_cache: dict[tuple[str, tuple[Any, ...]], float] = {}

        def ratio(sid: str, member: Any) -> float:  # noqa: ANN401
            key = _member_key(member)
            got = ratio_cache.get((sid, key))
            if got is not None:
                return got
            st = live.get(sid)
            if st is None:
                value = 1.0  # a species with no field read: the product's guess for it
            elif not st.belief.seen.consistent(member):
                value = 0.0
            else:
                like = 1.0
                if st.joint is not None and st.joint.key_like:
                    like = st.joint.key_like.get((member.item, member.ability, member.nature), 0.0)
                for f in factors.get(sid, ()):
                    like *= f.weight(member.item, member.ability)
                z = st.posterior.evidence
                value = like / z if z > 0.0 else 0.0
            ratio_cache[(sid, key)] = value
            return value

        r = np.zeros(len(paste.members))
        for t, members in enumerate(paste.members):
            value = 1.0
            for sid, member in members.items():
                value *= ratio(sid, member)
                if value == 0.0:
                    break
            r[t] = value
        posterior_w = paste.weights * r
        big = float(posterior_w.sum())
        if big <= 0.0:
            return None
        w = cfg.joint * big / (cfg.joint * big + 1.0 - cfg.joint)
        teams = [
            (float(pw / big), {sid: _member_key(m) for sid, m in paste.members[t].items() if sid in live})
            for t, pw in enumerate(posterior_w) if pw > 0.0
        ]
        joint = JointRead(w=w, teams=teams, product=product, clause=cfg.clause)
        for sid, st in live.items():
            mixed = joint.marginal(sid)
            sets = [replace(one, prob=mixed.get(set_key_of(one.candidate), 0.0))
                    for one in st.posterior.sets]
            total = sum(one.prob for one in sets) or 1.0
            sets = sorted((replace(one, prob=one.prob / total) for one in sets), key=lambda s: -s.prob)
            field_mass = sum(one.prob for one in sets if one.source == "field")
            st.posterior = replace(st.posterior, sets=tuple(sets), field_mass=field_mass,
                                   marginal_mass=1.0 - field_mass)
        return joint


__all__ = [
    "NEGATIVE_RULES",
    "BeliefConfig",
    "CtsCandidateSet",
    "CtsWorld",
    "JointRead",
    "PasteIndex",
    "SeatBelief",
    "SpeciesCtsBelief",
    "WorldGame",
    "apply_factors",
    "belief_config",
    "apply_cts_override_to_match",
    "build_cts_worlds",
    "build_match_cts_belief",
    "build_species_belief",
    "combine_world_results",
    "cts_belief_summary",
    "extract_turn_observations",
    "get_field_prior",
    "build_match_seat_belief",
    "load_field_prior",
    "set_combos",
    "solve_world_game",
]
