"""Verify extracted battle kifu & resolve exact single-target choices via the Rust ``port``.

Calls `pokeuraou.engine.turns` / `pokeuraou.engine.turn` on every turn of a
``pokeuraou-match-v2`` (or ``GameRecord``) to:

1. **Resolve exact move targets** (left vs right) by matching Rust-simulated post-turn
   branches against the next turn's observed board state (faints, HP, boosts, types, items).
2. **Verify physical rule consistency** of every turn transition (detecting missed Focus Sash
   consumptions, wrong faints, impossible speed orders, or OCR misreads).
3. **Annotate luck draws** (crits, misses, secondary procs) from `PortBranch.chance`, and
   report CTS damage discrepancies (hints about opponent EVs/items when CTS priors differ
   from observed HP).

A missing or stale port stops the verification (`EngineUnavailable` is raised, as on every
production road). A turn the port declines is counted as ``refused``; a turn whose
branches pause for a mid-turn replacement is resumed (`engine.resume_alternatives`) and
compared at its end, and is ``paused`` only when it could not be resumed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from . import engine
from .actions import MoveAction, SideAction, SlotAction, SwitchAction, side_actions
from .chance import ChanceConfig
from .engine_client import PortBranch, PortPause
from .names import Localiser, localiser
from .position import MoveSlot, Pokemon, Position
from .progress import action_label
from .regulation import Regulation, to_id

DEFAULT_VERIFY_BUDGET = ChanceConfig(
    damage_rolls=16,
    enumerate_crit=True,
    enumerate_accuracy=True,
    enumerate_status_checks=True,
    enumerate_secondary=True,
    enumerate_speed_ties=True,
    max_branches=256,
)

#: At most this many (own, foe) pairs are sent to the port for one turn (8 x 8).
MAX_PAIRS = 64
#: At most this many paused branches are resumed for one turn.
MAX_RESUMES = 48
#: In CTS the opponent's spread is a guess, so HP is compared in bands of this many points
#: before a critical hit is allowed to explain it (`_branch_key`).
CTS_HP_BAND = 15.0

#: The statuses a turn's verification can end in, and that `verify_match` counts.
STATUSES = ("exact", "cts-plausible", "mismatch", "paused", "refused", "skipped")


def _observed_turn_actions(
    timeline: Sequence[dict[str, Any]], side_name: str
) -> tuple[dict[str, str], set[str], set[str]]:
    """Extract ``(species -> move_id, mega_species, fainted_species)`` for one side."""
    used_move: dict[str, str] = {}
    mega_sps: set[str] = set()
    fainted_sps: set[str] = set()
    for node in timeline:
        kind = node.get("kind")
        if kind == "mega" and node.get("side") == side_name and node.get("actor"):
            mega_sps.add(str(node["actor"]))
        elif kind == "action" and node.get("side") == side_name and node.get("actor") and node.get("move"):
            actor = str(node["actor"])
            if actor not in used_move:
                used_move[actor] = str(node["move"])
        for eff in _effects(node):
            if eff.get("kind") == "faint" and eff.get("side") == side_name and eff.get("target"):
                fainted_sps.add(str(eff["target"]))
    return used_move, mega_sps, fainted_sps


def _effects(node: dict[str, Any]) -> list[dict[str, Any]]:
    """A node's effects; an effect seen with no action open is a top-level element of the
    timeline (`match_store.build_turn_timeline`) and is its own effect."""
    if "effects" in node:
        return list(node.get("effects") or [])
    return [node]


def _observed_switches(timeline: Sequence[dict[str, Any]], side_name: str) -> tuple[list[str], set[str]]:
    """``(species switched in by choice, species switched out)`` for one side.

    A switch-in after a faint is a replacement, not a choice of the turn, and is left out."""
    ins: list[str] = []
    outs: set[str] = set()
    for node in timeline:
        if (
            node.get("kind") == "switch"
            and node.get("side") == side_name
            and node.get("actor")
            and node.get("reason") != "faint"
        ):
            ins.append(str(node["actor"]))
        for eff in _effects(node):
            if eff.get("kind") == "switch-out" and eff.get("side") == side_name and eff.get("target"):
                outs.add(str(eff["target"]))
    return ins, outs


def _observed_timeline_hits(
    timeline: Sequence[dict[str, Any]],
) -> tuple[dict[tuple[str, str], list[str]], set[tuple[str, str]]]:
    """Extract per-(side, actor) observed damaged/fainted targets and global fainted set."""
    hits: dict[tuple[str, str], list[str]] = {}
    fainted: set[tuple[str, str]] = set()
    for node in timeline:
        if node.get("kind") == "action" and node.get("side") and node.get("actor"):
            key = (str(node["side"]), str(node["actor"]))
            for eff in node.get("effects") or []:
                ek = eff.get("kind")
                tgt = eff.get("target")
                if ek in ("hp", "faint", "endured", "effectiveness", "protected") and tgt:
                    hits.setdefault(key, []).append(str(tgt))
        for eff in _effects(node):
            if eff.get("kind") == "faint" and eff.get("side") and eff.get("target"):
                fainted.add((str(eff["side"]), str(eff["target"])))
    return hits, fainted


def _target_hint(
    pos: Position, side_idx: int, act: SideAction, hits: dict[tuple[str, str], list[str]]
) -> int:
    """How many of the action's single targets the timeline saw being hit."""
    side_name = "ally" if side_idx == 0 else "opponent"
    actives = pos.sides[side_idx].active_pokemon()
    opp_actives = pos.sides[1 - side_idx].active_pokemon()
    bonus = 0
    for sa in act.slots:
        mon = actives[sa.slot] if sa.slot < len(actives) else None
        if mon is None or not isinstance(sa, MoveAction):
            continue
        tgts = hits.get((side_name, mon.base_species))
        # Showdown target: +1 = opp_left (slot 0), +2 = opp_right (slot 1)
        if tgts and sa.target in (1, 2):
            opp_mon = opp_actives[sa.target - 1] if (sa.target - 1) < len(opp_actives) else None
            if opp_mon is not None and opp_mon.base_species in tgts:
                bonus += 1
    return bonus


def _candidate_actions(
    reg: Regulation,
    pos: Position,
    side_idx: int,
    timeline: Sequence[dict[str, Any]],
) -> tuple[list[SideAction], list[str]]:
    """The legal `SideAction`s that agree with what the timeline shows, and any warnings.

    Per active slot (looked up by the slot action's own ``slot``):

    - a move was seen: that move, every target, Mega Evolution as seen;
    - the Pokemon was seen switching out, or a chosen switch-in has no other source: a
      switch to the species that came in;
    - it fainted without being seen to act: one option stands for all (it never acted);
    - nothing was seen: every option, since a flinch, sleep or a missed caption looks alike.

    The list is ordered by how many targets the timeline saw hit (`_target_hint`).
    """
    side_name = "ally" if side_idx == 0 else "opponent"
    used_move, mega_sps, fainted_sps = _observed_turn_actions(timeline, side_name)
    switch_ins, switch_outs = _observed_switches(timeline, side_name)
    legal = side_actions(reg, pos, side_idx)
    if not legal:
        return [], []
    actives = pos.sides[side_idx].active_pokemon()
    active_species = {m.base_species for m in actives if m is not None}
    chosen_ins = [sp for sp in switch_ins if sp not in active_species]
    warnings: list[str] = []

    def slot_options(slot: int) -> list[SlotAction]:
        out: list[SlotAction] = []
        for act in legal:
            for sa in act.slots:
                if sa.slot == slot and sa not in out:
                    out.append(sa)
        return out

    def predicate(slot: int, relaxed: bool) -> Callable[[SlotAction], bool]:
        mon = actives[slot] if slot < len(actives) else None
        if mon is None:
            return lambda _sa: True
        base = mon.base_species
        obs_mv = used_move.get(base)
        if obs_mv is not None and not relaxed:
            mega = base in mega_sps
            return lambda sa: isinstance(sa, MoveAction) and sa.move_id == obs_mv and bool(sa.mega) == mega
        if obs_mv is not None:
            return lambda _sa: True
        if base in switch_outs and chosen_ins and not relaxed:
            return lambda sa: isinstance(sa, SwitchAction) and sa.species in chosen_ins
        if base in switch_outs and not relaxed:
            return lambda sa: isinstance(sa, SwitchAction)
        if base in fainted_sps and not relaxed:
            options = slot_options(slot)
            pick = next(
                (
                    sa
                    for sa in options
                    if isinstance(sa, MoveAction) and not sa.mega
                ),
                options[0] if options else None,
            )
            return lambda sa: sa == pick
        # Nothing seen of this slot, or a switch-in with no switch-out to place it: all.
        return lambda _sa: True

    def filtered(relaxed: bool) -> list[SideAction]:
        preds = {i: predicate(i, relaxed) for i in range(len(actives))}
        return [
            act
            for act in legal
            if all(preds.get(sa.slot, lambda _sa: True)(sa) for sa in act.slots)
        ]

    cands = filtered(False)
    if not cands:
        warnings.append(
            f"{'味方' if side_idx == 0 else '相手'}の見えた技・交代と合う合法手が無いので、"
            "技と交代の条件を外して照合した（読み取りの誤りの可能性）"
        )
        cands = filtered(True)
    if not cands:
        cands = list(legal)

    hits, _tl_faint = _observed_timeline_hits(timeline)
    order = sorted(range(len(cands)), key=lambda i: (-_target_hint(pos, side_idx, cands[i], hits), i))
    return [cands[i] for i in order], warnings


def _base_of(reg: Regulation, sid: str) -> str:
    sp = reg.species.get(to_id(sid))
    if sp is not None and sp.is_mega and sp.changes_from:
        return to_id(sp.changes_from)
    return to_id(sid)


def _stone_for(reg: Regulation, mon: Pokemon, to: str | None) -> str | None:
    """A Mega stone that turns ``mon`` into ``to`` (any of its stones when ``to`` is None)."""
    stones = [iid for iid, item in reg.items.items()
              if item.mega_stone and mon.base_species in {to_id(k) for k in item.mega_stone}]
    if to:
        for iid in stones:
            if reg.mega_target(mon.species, iid) == to:
                return iid
    return stones[0] if stones else None


def _with_revealed(
    reg: Regulation, pos: Position, timeline: Sequence[dict[str, Any]],
) -> tuple[Position, list[dict[str, Any]]]:
    """A CTS turn's position with what the opponent shows this turn and its guessed set
    lacks: a move it uses (put in a slot it has not used) and a Mega Evolution (its stone).
    The record's position is not changed; the copy is only for checking the turn."""
    used_move, mega_sps, _faint = _observed_turn_actions(timeline, "opponent")
    used = {_base_of(reg, sp): mv for sp, mv in used_move.items()}
    megas = {_base_of(reg, sp) for sp in mega_sps}
    mega_to = {
        _base_of(reg, str(n.get("actor"))): str(n.get("to") or "")
        for n in timeline if n.get("kind") == "mega" and n.get("side") == "opponent" and n.get("actor")
    }
    out: Position | None = None
    revealed: list[dict[str, Any]] = []
    for mon in pos.sides[1].active_pokemon():
        if mon is None or mon.fainted:
            continue
        mv = to_id(used.get(mon.base_species, ""))
        need_move = bool(mv) and mv in reg.moves and mon.move_slot(mv) is None
        held = reg.items.get(mon.item or "")
        need_mega = (mon.base_species in megas and not mon.is_mega
                     and not (held is not None and held.mega_stone))
        if not (need_move or need_mega):
            continue
        if out is None:
            out = pos.copy()
        tgt = next(m for m in out.sides[1].pokemon if m.slot == mon.slot)
        if need_move:
            start_pp = int(reg.moves[mv].start_pp)
            slot = MoveSlot(id=mv, pp=start_pp, maxpp=start_pp, disabled=False, used=False)
            if len(tgt.moves) < 4:
                tgt.moves.append(slot)
            else:
                free = [i for i, ms in enumerate(tgt.moves) if not ms.used]
                tgt.moves[free[-1] if free else len(tgt.moves) - 1] = slot
            revealed.append({"species": mon.base_species, "move": mv})
        if need_mega:
            stone = _stone_for(reg, tgt, mega_to.get(mon.base_species) or None)
            if stone is not None:
                tgt.item = stone
                tgt.base_item = stone
                if tgt.slot not in out.sides[1].mega_capable_slots:
                    out.sides[1].mega_capable_slots.append(tgt.slot)
                revealed.append({"species": mon.base_species, "item": stone})
    return (out if out is not None else pos), revealed


def _same_action_on(reg: Regulation, pos: Position, side_idx: int, action: SideAction) -> bool:
    """Whether ``action``'s choice string means the same moves at ``pos`` (move slots are
    numbered by the set, so a slot filled for checking may hold another move there)."""
    from .engine_deepen import world_key
    from .humanplay import parse_choice

    try:
        there = parse_choice(action.to_choice(), side_actions(reg, pos, side_idx))
    except ValueError:
        return False
    return world_key(there) == world_key(action)


def _trim_pairs(
    own: list[SideAction], foe: list[SideAction], max_pairs: int = MAX_PAIRS
) -> tuple[list[SideAction], list[SideAction], bool]:
    """Cut the longer list until the pairs fit ``max_pairs`` (each list is in hint order)."""
    if len(own) * len(foe) <= max_pairs:
        return own, foe, False
    if len(own) >= len(foe):
        foe = foe[:max_pairs]
        own = own[: max(1, max_pairs // len(foe))]
    else:
        own = own[:max_pairs]
        foe = foe[: max(1, max_pairs // len(own))]
    return own, foe, True


def _mon_by_base(pos: Position, side_idx: int) -> dict[str, Pokemon]:
    return {m.base_species: m for m in pos.sides[side_idx].pokemon}


def _pct(mon: Pokemon) -> int:
    if mon.hp <= 0 or mon.maxhp <= 0:
        return 0
    if mon.hp >= mon.maxhp:
        return 100
    return max(1, min(99, int(round(mon.hp * 100.0 / mon.maxhp))))


@dataclass
class _BranchScore:
    structural_errors: int
    hp_penalty: float
    probability: float
    checks: dict[str, bool]
    hp_diffs: list[dict[str, Any]]
    warnings: list[str]


def _score_branch(
    branch: PortBranch | PortPause,
    *,
    start_pos: Position,
    next_pos: Position | None,
    next_display: dict[str, Any] | None,
    timeline: Sequence[dict[str, Any]],
    outcome: float | None,
    is_last_turn: bool,
    is_ots: bool,
    check_outcome: bool = True,
) -> _BranchScore:
    """Compare a Rust-simulated end-of-turn branch against observed next-turn & timeline facts."""
    bpos = branch.position
    checks = {
        "faints": True,
        "megas": True,
        "boosts": True,
        "items": True,
        "field": True,
        "outcome": True,
    }
    warnings: list[str] = []
    hp_diffs: list[dict[str, Any]] = []
    structural_errors = 0
    hp_penalty = 0.0

    _hits, tl_fainted = _observed_timeline_hits(timeline)

    # 1. Compare every Pokemon active at turn start across faints, megas, items, boosts, types, HP
    for side_idx, side_name in ((0, "ally"), (1, "opponent")):
        b_by = _mon_by_base(bpos, side_idx)
        n_by = _mon_by_base(next_pos, side_idx) if next_pos is not None else {}
        active_bases = [m.base_species for m in start_pos.sides[side_idx].active_pokemon() if m is not None]

        # Mega used flag on side
        if next_pos is not None and bpos.sides[side_idx].mega_used != next_pos.sides[side_idx].mega_used:
            checks["megas"] = False
            structural_errors += 1
            warnings.append(f"{'味方' if side_idx == 0 else '相手'}のメガシンカ状態が一致しません")

        for base in active_bases:
            bmon = b_by.get(base)
            if bmon is None:
                continue
            obs_fainted = (side_name, base) in tl_fainted or (base in n_by and n_by[base].fainted)
            if bmon.fainted != obs_fainted:
                checks["faints"] = False
                structural_errors += 2
                exp_s = "ひんし" if bmon.fainted else "生存"
                obs_s = "ひんし" if obs_fainted else "生存"
                warnings.append(f"{base}: 予想={exp_s} vs 実測={obs_s}")
                continue

            if obs_fainted:
                continue

            nmon = n_by.get(base)
            if nmon is None:
                continue

            # Boosts
            if bmon.boosts != nmon.boosts:
                checks["boosts"] = False
                structural_errors += 1
                warnings.append(f"{base}: ランク変化 予想={bmon.boosts} vs 実測={nmon.boosts}")

            # Mega form
            if bmon.is_mega != nmon.is_mega:
                checks["megas"] = False
                structural_errors += 1

            # Ally item consumption (known exact)
            if side_idx == 0 and bmon.item != nmon.item:
                checks["items"] = False
                structural_errors += 1
                warnings.append(f"{base}: 持ち物 予想={bmon.item} vs 実測={nmon.item}")

            # Types (e.g., Protean — allow if port leaves Protean/Libero type change unmodelled)
            if tuple(bmon.types) != tuple(nmon.types):
                if bmon.ability in ("protean", "libero") and len(nmon.types) == 1:
                    pass
                else:
                    structural_errors += 1
                    warnings.append(f"{base}: タイプ 予想={list(bmon.types)} vs 実測={list(nmon.types)}")

            # HP comparison
            if side_idx == 0:
                diff = bmon.hp - nmon.hp
                if diff != 0:
                    hp_penalty += abs(diff) / max(nmon.maxhp, 1) * 100.0
                    hp_diffs.append(
                        {
                            "side": "ally",
                            "species": base,
                            "expectedHp": bmon.hp,
                            "observedHp": nmon.hp,
                            "maxhp": nmon.maxhp,
                            "diff": diff,
                        }
                    )
            else:
                # Look up opponent % from next turn's clean boardDisplay when available
                obs_pct: int | None = None
                if next_display:
                    for sk in ("opp_left", "opp_right"):
                        slot_d = (next_display.get("slots") or {}).get(sk)
                        if slot_d and slot_d.get("species") == base and slot_d.get("hpPercent") is not None:
                            obs_pct = int(slot_d["hpPercent"])
                if obs_pct is None:
                    obs_pct = _pct(nmon)
                exp_pct = _pct(bmon)
                diff_pct = exp_pct - obs_pct
                # Allow +-2% for bar-width rounding unless exact HP 1 (Sturdy)
                tol = 0 if (nmon.hp == 1 and obs_pct == 1) else 2
                if abs(diff_pct) > tol or (nmon.hp == 1 and bmon.hp != 1):
                    hp_penalty += abs(diff_pct)
                    hp_diffs.append(
                        {
                            "side": "opponent",
                            "species": base,
                            "expectedPct": exp_pct,
                            "observedPct": obs_pct,
                            "diff": diff_pct,
                        }
                    )

    # 2. Side conditions (Tailwind remaining turns, screens)
    if next_pos is not None:
        for side_idx in (0, 1):
            b_tw = next(
                (c.duration for c in bpos.sides[side_idx].side_conditions if c.id == "tailwind"), None
            )
            n_tw = next(
                (c.duration for c in next_pos.sides[side_idx].side_conditions if c.id == "tailwind"), None
            )
            if (b_tw is None) != (n_tw is None):
                checks["field"] = False
                structural_errors += 1
                warnings.append(f"追い風状態が不一致 (予想={b_tw}, 実測={n_tw})")

    # 3. Last-turn match outcome check (`bpos.winner` is "p1" | "p2"). Skipped by the caller
    # when no branch of the turn ends the game: then it tells no branch from another.
    if is_last_turn and outcome is not None and check_outcome:
        want_winner = "p1" if outcome > 0.5 else "p2"
        if not bpos.ended or bpos.winner != want_winner:
            checks["outcome"] = False
            structural_errors += 2
            warnings.append(
                f"決着不一致 (予想 ended={bpos.ended} winner={bpos.winner}, 実測 winner={want_winner})"
            )

    # In OTS, large HP diff (>5%) also indicates a real discrepancy
    if is_ots and hp_penalty > 6.0:
        structural_errors += 1

    return _BranchScore(
        structural_errors=structural_errors,
        hp_penalty=round(hp_penalty, 2),
        probability=float(branch.probability),
        checks=checks,
        hp_diffs=hp_diffs,
        warnings=warnings,
    )


def _format_chances_ja(chances: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in chances:
        parts = raw.split()
        if not parts:
            continue
        kind = parts[0]
        if kind == "crit":
            out.append(f"急所 ({' '.join(parts[1:])})")
        elif kind == "miss":
            out.append(f"技外し ({' '.join(parts[1:])})")
        elif kind in ("secondary", "status", "flinch"):
            out.append(f"追加効果 ({raw})")
    return out


def _crits(chances: Sequence[str]) -> int:
    return sum(1 for raw in chances if raw.split()[:1] == ["crit"])


@dataclass
class _Scored:
    """One compared branch: the pair it came from, where it came from, and its score."""

    pair: int
    #: "branch" (an end-of-turn outcome), "resumed" (the end of a resumed pause) or
    #: "pause" (a pause compared as it stands, when it could not be resumed).
    origin: str
    #: Index of the outcome in the turn's branches (``origin == "branch"``), else -1.
    index: int
    score: _BranchScore
    hint: int
    crits: int = 0
    chances: tuple[str, ...] = ()


def _branch_key(s: _Scored, is_ots: bool) -> tuple[Any, ...]:
    """Order of preference among compared branches.

    Structure first. In OTS the HP is exact and comes next. In CTS the opponent's spread
    is a guess, so HP is compared in bands (`CTS_HP_BAND`) and, within a band, a branch
    without a critical hit is preferred: a crit explains a small HP gap only when nothing
    else does. (The probability threshold this replaced fell under every branch once the
    damage rolls were enumerated.)"""
    sc = s.score
    if is_ots:
        return (sc.structural_errors, sc.hp_penalty, -s.hint, -sc.probability)
    return (
        sc.structural_errors,
        round(sc.hp_penalty / CTS_HP_BAND),
        s.crits,
        sc.hp_penalty,
        -s.hint,
        -sc.probability,
    )


def verify_turn(
    reg: Regulation,
    decisions: Sequence[dict[str, Any]],
    turn_idx: int,
    *,
    outcome: float | None = None,
    is_ots: bool = False,
    loc: Localiser | None = None,
    budget: ChanceConfig = DEFAULT_VERIFY_BUDGET,
    max_pairs: int = MAX_PAIRS,
    max_resumes: int = MAX_RESUMES,
) -> dict[str, Any]:
    """Verify one turn against the Rust ``port`` and resolve exact target choices.

    Raises `engine_client.EngineUnavailable` when there is no port to ask."""
    loc_obj = loc or localiser(reg, "ja")
    dec = decisions[turn_idx]
    record_pos = Position.from_json(dec["position"])
    pos = record_pos
    revealed: list[dict[str, Any]] = []
    if not is_ots:
        # A CTS position holds the sets guessed before the turn: a move first shown this
        # turn is put in a copy so the port can play the turn (`_with_revealed`).
        pos, revealed = _with_revealed(reg, record_pos, dec.get("timeline") or [])
    is_last = turn_idx == len(decisions) - 1
    next_dec = decisions[turn_idx + 1] if not is_last else None
    next_pos = Position.from_json(next_dec["position"]) if next_dec is not None else None
    next_display = next_dec.get("boardDisplay") if next_dec is not None else None
    timeline = dec.get("timeline") or []

    own_cands, own_warn = _candidate_actions(reg, pos, 0, timeline)
    foe_cands, foe_warn = _candidate_actions(reg, pos, 1, timeline)
    if not own_cands or not foe_cands:
        return {"status": "skipped", "warnings": ["合法手候補を取得できませんでした"]}
    own_cands, foe_cands, truncated = _trim_pairs(own_cands, foe_cands, max_pairs)
    notes = own_warn + foe_warn
    if revealed:
        notes.append("このターンに初めて見えた相手の技・持ち物を推定の型に足して照合した")
    if truncated:
        notes.append(f"候補の組が多いので {len(own_cands)}×{len(foe_cands)} 組に絞って照合した")

    hits, _tl_faint = _observed_timeline_hits(timeline)
    asks: list[tuple[Position, list[SideAction]]] = []
    pairs: list[tuple[SideAction, SideAction, int]] = []
    for oa in own_cands:
        ob = _target_hint(pos, 0, oa, hits)
        for fa in foe_cands:
            asks.append((pos, [oa, fa]))
            pairs.append((oa, fa, ob + _target_hint(pos, 1, fa, hits)))

    # `EngineUnavailable` is not caught: without the port nothing here can be checked.
    results = engine.turns(reg, asks, budget, full=True)

    refused = 0
    gathered: list[tuple[int, str, int, PortBranch | PortPause]] = []
    resumes_left = max_resumes
    unresumed = 0
    for p_idx, res in enumerate(results):
        if isinstance(res, engine.EngineRefused):
            refused += 1
            continue
        for b_idx, br in enumerate(res.outcomes or []):
            gathered.append((p_idx, "branch", b_idx, br))
        for pause in res.pauses or []:
            if resumes_left <= 0:
                gathered.append((p_idx, "pause", -1, pause))
                unresumed += 1
                continue
            resumes_left -= 1
            try:
                _chooser, options = engine.resume_alternatives(reg, pause)
            except engine.EngineRefused:
                gathered.append((p_idx, "pause", -1, pause))
                unresumed += 1
                continue
            for _option, rturn in options:
                for rbr in rturn.outcomes or []:
                    gathered.append((p_idx, "resumed", -1, rbr))
                for rpause in rturn.pauses or []:
                    gathered.append((p_idx, "pause", -1, rpause))
                    unresumed += 1

    if not gathered:
        if refused == len(results):
            return {
                "status": "refused",
                "candidatesChecked": len(pairs),
                "refusedPairs": refused,
                "warnings": [*notes, "Rust port がこのターンのすべての候補の組を扱えませんでした"],
            }
        return {
            "status": "mismatch",
            "candidatesChecked": len(pairs),
            "refusedPairs": refused,
            "warnings": [*notes, "Rust port で一致する分岐を生成できませんでした"],
        }

    check_outcome = True
    if is_last and outcome is not None and not any(br.position.ended for _p, _o, _i, br in gathered):
        check_outcome = False
        notes.append("記録の最後のターンで決着する分岐が無いので、勝敗は照合していない")

    scored = [
        _Scored(
            pair=p_idx,
            origin=origin,
            index=b_idx,
            score=_score_branch(
                br,
                start_pos=pos,
                next_pos=next_pos,
                next_display=next_display,
                timeline=timeline,
                outcome=outcome,
                is_last_turn=is_last,
                is_ots=is_ots,
                check_outcome=check_outcome,
            ),
            hint=pairs[p_idx][2],
        )
        for p_idx, origin, b_idx, br in gathered
    ]

    # The draws are asked for again on the few pairs still in the running (the batch has no
    # traces): the same branches in the same order (IKA-345), with the crits named.
    best_struct = min(s.score.structural_errors for s in scored)
    leaders: list[int] = []
    for s in sorted(scored, key=lambda s: _branch_key(s, is_ots)):
        if s.score.structural_errors > best_struct:
            break
        if s.origin == "branch" and s.pair not in leaders:
            leaders.append(s.pair)
        if len(leaders) >= 4:
            break
    for p_idx in leaders:
        oa, fa, _h = pairs[p_idx]
        try:
            detailed = engine.turn(reg, pos, [oa, fa], budget, full=True, events=True)
        except engine.EngineRefused:
            continue
        outs = detailed.outcomes or []
        for s in scored:
            if s.pair == p_idx and s.origin == "branch" and s.index < len(outs):
                s.chances = tuple(outs[s.index].chance)
                s.crits = _crits(s.chances)

    best = min(scored, key=lambda s: _branch_key(s, is_ots))
    oa, fa, _h = pairs[best.pair]
    sc = best.score
    if best.origin == "pause":
        status = "paused"
        notes.append("途中交代の枝を最後まで進められず、交代の手前の局面で照合した")
    elif sc.structural_errors == 0 and not sc.hp_diffs:
        status = "exact"
    elif sc.structural_errors == 0:
        status = "cts-plausible"
    else:
        status = "mismatch"

    return {
        "status": status,
        "ownChoice": oa.to_choice(),
        "foeChoice": fa.to_choice(),
        "ownLabel": str(action_label(reg, oa, pos, 0, loc=loc_obj)),
        "foeLabel": str(action_label(reg, fa, pos, 1, loc=loc_obj)),
        "probability": round(sc.probability, 4),
        "candidatesChecked": len(pairs),
        "refusedPairs": refused,
        "unresumedPauses": unresumed,
        "branchOrigin": best.origin,
        "structuralErrors": sc.structural_errors,
        "checks": sc.checks,
        "hpDiffs": sc.hp_diffs,
        "chances": _format_chances_ja(best.chances),
        "warnings": [*notes, *sc.warnings],
        **({"revealed": revealed} if revealed else {}),
        # Whether ``foeChoice`` means the same moves on the record's own position.
        "foeChoiceOnRecord": (pos is record_pos) or _same_action_on(reg, record_pos, 1, fa),
    }


def verify_match(
    match: dict[str, Any],
    reg: Regulation,
    *,
    loc: Localiser | None = None,
    update_choices: bool = True,
    budget: ChanceConfig = DEFAULT_VERIFY_BUDGET,
) -> dict[str, Any]:
    """Verify every turn of a ``pokeuraou-match-v2`` dict in place and return summary stats.

    With ``update_choices`` a turn's ``ownChosen`` / ``foeChosen`` are replaced by the
    port's resolution only when it matched (``exact`` or ``cts-plausible``); ``foeChosen``
    only when the choice means the same moves on the record's position (a move first shown
    that turn was checked in a slot the record's guessed set fills with another move)."""
    loc_obj = loc or localiser(reg, "ja")
    decs = match.get("decisions") or []
    is_ots = match.get("format") == "ots"
    outcome = match.get("outcome")

    counts = dict.fromkeys(STATUSES, 0)
    for idx, dec in enumerate(decs):
        ver = verify_turn(
            reg,
            decs,
            idx,
            outcome=outcome,
            is_ots=is_ots,
            loc=loc_obj,
            budget=budget,
        )
        dec["verify"] = ver
        st = ver.get("status", "skipped")
        counts[st] = counts.get(st, 0) + 1
        if update_choices and st in ("exact", "cts-plausible"):
            if ver.get("ownChoice"):
                dec["ownChosen"] = ver["ownChoice"]
            if ver.get("foeChoice") and ver.get("foeChoiceOnRecord", True):
                dec["foeChosen"] = ver["foeChoice"]

    verified = counts["exact"] + counts["cts-plausible"]
    if counts["mismatch"] > 0:
        overall = "mismatch"
    elif counts["exact"] == len(decs) and len(decs) > 0:
        overall = "exact"
    elif verified == len(decs) and len(decs) > 0:
        overall = "cts-plausible"
    elif verified > 0:
        # Some turns matched and the rest could not be checked (paused, refused, skipped).
        overall = "partial"
    else:
        overall = "skipped"

    summary = {
        "status": overall,
        "exactTurns": counts["exact"],
        "plausibleTurns": counts["cts-plausible"],
        "mismatchTurns": counts["mismatch"],
        "pausedTurns": counts["paused"],
        "refusedTurns": counts["refused"],
        "skippedTurns": counts["skipped"],
        "totalTurns": len(decs),
    }
    match["verification"] = summary
    return summary


__all__ = [
    "DEFAULT_VERIFY_BUDGET",
    "STATUSES",
    "verify_match",
    "verify_turn",
]
