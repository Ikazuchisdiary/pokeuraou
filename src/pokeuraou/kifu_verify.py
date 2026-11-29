"""Verify extracted battle kifu & resolve exact single-target choices via the Rust ``port``.

Calls `pokeuraou.port.turns` / `pokeuraou.port.turn` on every turn of a
``pokeuraou-match-v2`` (or ``GameRecord``) to:

1. **Resolve exact move targets** (left vs right) by matching Rust-simulated post-turn
   branches against the next turn's observed board state (faints, HP, boosts, types, items).
2. **Verify physical rule consistency** of every turn transition (detecting missed Focus Sash
   consumptions, wrong faints, impossible speed orders, or OCR misreads).
3. **Annotate luck draws** (crits, misses, secondary procs) from `PortBranch.chance`, and
   report CTS damage discrepancies (hints about opponent EVs/items when CTS priors differ
   from observed HP).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from . import port
from .actions import SideAction, side_actions
from .budget import Budget
from .names import Localiser, localiser
from .position import Pokemon, Position
from .progress import action_label
from .regulation import Regulation
from .rustnode import PortBranch, PortUnavailable

DEFAULT_VERIFY_BUDGET = Budget(
    damage_rolls=16,
    enumerate_crit=True,
    enumerate_accuracy=True,
    enumerate_status_checks=True,
    enumerate_secondary=True,
    enumerate_speed_ties=True,
    max_branches=256,
)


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
        for eff in node.get("effects") or []:
            if eff.get("kind") == "faint" and eff.get("side") == side_name and eff.get("target"):
                fainted_sps.add(str(eff["target"]))
    return used_move, mega_sps, fainted_sps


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
        for eff in node.get("effects") or []:
            if eff.get("kind") == "faint" and eff.get("side") and eff.get("target"):
                fainted.add((str(eff["side"]), str(eff["target"])))
    return hits, fainted


def _candidate_actions(
    reg: Regulation,
    pos: Position,
    side_idx: int,
    timeline: Sequence[dict[str, Any]],
    *,
    max_candidates: int = 8,
) -> list[SideAction]:
    """Filter legal `SideAction`s to those matching observed moves & Mega Evolutions."""
    side_name = "ally" if side_idx == 0 else "opponent"
    used_move, mega_sps, _fainted = _observed_turn_actions(timeline, side_name)
    legal = side_actions(reg, pos, side_idx)
    if not legal:
        return []
    actives = pos.sides[side_idx].active_pokemon()

    if not used_move:
        return legal[:max_candidates]

    # Score every legal action by match on observed (move, mega, explicit single-target hit)
    hits, _tl_faint = _observed_timeline_hits(timeline)
    opp_actives = pos.sides[1 - side_idx].active_pokemon()
    scored: list[tuple[int, SideAction]] = []
    for act in legal:
        score = 0
        mismatch = False
        for slot_i, mon in enumerate(actives):
            if mon is None or slot_i >= len(act.slots):
                continue
            obs_mv = used_move.get(mon.base_species)
            sa = act.slots[slot_i]
            if obs_mv is not None:
                if getattr(sa, "move_id", None) == obs_mv:
                    score += 10
                    if bool(getattr(sa, "mega", False)) == (mon.base_species in mega_sps):
                        score += 3
                    tgts = hits.get((side_name, mon.base_species))
                    sa_tgt = getattr(sa, "target", None)
                    if tgts and sa_tgt in (1, 2):
                        opp_mon = opp_actives[sa_tgt - 1] if (sa_tgt - 1) < len(opp_actives) else None
                        if opp_mon is not None and opp_mon.base_species in tgts:
                            score += 5
                else:
                    mismatch = True
        if not mismatch and score > 0:
            scored.append((score, act))

    if not scored:
        # Relax mismatch filter if OCR misread one move
        for act in legal:
            score = 0
            for slot_i, mon in enumerate(actives):
                if mon is None or slot_i >= len(act.slots):
                    continue
                obs_mv = used_move.get(mon.base_species)
                sa = act.slots[slot_i]
                if obs_mv is not None and getattr(sa, "move_id", None) == obs_mv:
                    score += 10
            if score > 0:
                scored.append((score, act))

    if not scored:
        return legal[:max_candidates]

    best = max(s for s, _ in scored)
    tier = [a for s, a in scored if s == best]

    # Deduplicate choices that differ only on an unacted (fainted-before-acting) slot
    acted_slots = [i for i, mon in enumerate(actives) if mon is not None and mon.base_species in used_move]
    dedup: list[SideAction] = []
    seen_sig: set[tuple[Any, ...]] = set()
    for act in tier:
        sig = tuple(
            (
                getattr(act.slots[i], "kind", None),
                getattr(act.slots[i], "move_id", None),
                getattr(act.slots[i], "target", None),
                bool(getattr(act.slots[i], "mega", False)),
            )
            for i in acted_slots
            if i < len(act.slots)
        )
        if sig not in seen_sig:
            seen_sig.add(sig)
            dedup.append(act)
        if len(dedup) >= max_candidates:
            break
    return dedup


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
    branch: PortBranch,
    *,
    start_pos: Position,
    next_pos: Position | None,
    next_display: dict[str, Any] | None,
    timeline: Sequence[dict[str, Any]],
    outcome: float | None,
    is_last_turn: bool,
    is_ots: bool,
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

    # 3. Last-turn match outcome check (`bpos.winner` is "p1" | "p2")
    if is_last_turn and outcome is not None:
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


def verify_turn(
    reg: Regulation,
    decisions: Sequence[dict[str, Any]],
    turn_idx: int,
    *,
    outcome: float | None = None,
    is_ots: bool = False,
    loc: Localiser | None = None,
    budget: Budget = DEFAULT_VERIFY_BUDGET,
) -> dict[str, Any]:
    """Verify one turn against the Rust ``port`` and resolve exact target choices."""
    loc_obj = loc or localiser(reg, "ja")
    dec = decisions[turn_idx]
    pos = Position.from_json(dec["position"])
    is_last = turn_idx == len(decisions) - 1
    next_dec = decisions[turn_idx + 1] if not is_last else None
    next_pos = Position.from_json(next_dec["position"]) if next_dec is not None else None
    next_display = next_dec.get("boardDisplay") if next_dec is not None else None
    timeline = dec.get("timeline") or []

    own_cands = _candidate_actions(reg, pos, 0, timeline)
    foe_cands = _candidate_actions(reg, pos, 1, timeline)
    if not own_cands or not foe_cands:
        return {"status": "skipped", "warnings": ["合法手候補を取得できませんでした"]}

    # Hint-sort candidates using observed timeline targets (speeds up tie-breaking)
    hits, _tl_faint = _observed_timeline_hits(timeline)

    def target_hint_bonus(act: SideAction, side_idx: int) -> int:
        side_name = "ally" if side_idx == 0 else "opponent"
        actives = pos.sides[side_idx].active_pokemon()
        opp_actives = pos.sides[1 - side_idx].active_pokemon()
        bonus = 0
        for slot_i, mon in enumerate(actives):
            if mon is None or slot_i >= len(act.slots):
                continue
            tgts = hits.get((side_name, mon.base_species))
            if not tgts:
                continue
            sa_tgt = getattr(act.slots[slot_i], "target", None)
            # Showdown target: +1 = opp_left (slot 0), +2 = opp_right (slot 1)
            if sa_tgt in (1, 2):
                opp_mon = opp_actives[sa_tgt - 1] if (sa_tgt - 1) < len(opp_actives) else None
                if opp_mon is not None and opp_mon.base_species in tgts:
                    bonus += 1
        return bonus

    asks: list[tuple[Position, list[SideAction]]] = []
    pairs: list[tuple[SideAction, SideAction, int]] = []
    for oa in own_cands:
        ob = target_hint_bonus(oa, 0)
        for fa in foe_cands:
            fb = target_hint_bonus(fa, 1)
            asks.append((pos, [oa, fa]))
            pairs.append((oa, fa, ob + fb))

    try:
        results = port.turns(reg, asks, budget, full=True)
    except (PortUnavailable, port.PortRefused, OSError) as exc:
        return {"status": "skipped", "warnings": [f"Rust port 利用不可: {exc}"]}

    best_key: tuple[int, int, float, int, float] | None = None
    best_pair: tuple[SideAction, SideAction] | None = None
    best_score: _BranchScore | None = None
    best_branch_idx = 0

    for (oa, fa, hint_bonus), res in zip(pairs, results, strict=True):
        if isinstance(res, port.PortRefused) or not res.outcomes:
            continue
        for b_idx, br in enumerate(res.outcomes):
            sc = _score_branch(
                br,
                start_pos=pos,
                next_pos=next_pos,
                next_display=next_display,
                timeline=timeline,
                outcome=outcome,
                is_last_turn=is_last,
                is_ots=is_ots,
            )
            # Prefer exact structural match; in CTS avoid tiny-probability crit branches when
            # a normal branch only differs by modest CTS EV/spread uncertainty.
            cts_hp = round(sc.hp_penalty / 15.0) if (not is_ots and sc.probability < 0.05) else sc.hp_penalty
            low_prob_pen = 1 if (not is_ots and sc.probability < 0.02 and sc.hp_penalty > 0) else 0
            key = (
                sc.structural_errors,
                low_prob_pen,
                cts_hp if not is_ots else sc.hp_penalty,
                -hint_bonus,
                -sc.probability,
            )
            if best_key is None or key < best_key:
                best_key = key
                best_pair = (oa, fa)
                best_score = sc
                best_branch_idx = b_idx

    if best_pair is None or best_score is None:
        return {"status": "mismatch", "warnings": ["Rust port で一致する分岐を生成できませんでした"]}

    oa, fa = best_pair
    chances_ja: list[str] = []
    try:
        detailed = port.turn(reg, pos, [oa, fa], budget, full=True, events=True)
        if detailed.outcomes and best_branch_idx < len(detailed.outcomes):
            chances_ja = _format_chances_ja(detailed.outcomes[best_branch_idx].chance)
    except (PortUnavailable, port.PortRefused, OSError):
        pass

    if best_score.structural_errors == 0 and not best_score.hp_diffs:
        status = "exact"
    elif best_score.structural_errors == 0:
        status = "cts-plausible"
    else:
        status = "mismatch"

    return {
        "status": status,
        "ownChoice": oa.to_choice(),
        "foeChoice": fa.to_choice(),
        "ownLabel": str(action_label(reg, oa, pos, 0, loc=loc_obj)),
        "foeLabel": str(action_label(reg, fa, pos, 1, loc=loc_obj)),
        "probability": round(best_score.probability, 4),
        "candidatesChecked": len(pairs),
        "checks": best_score.checks,
        "hpDiffs": best_score.hp_diffs,
        "chances": chances_ja,
        "warnings": best_score.warnings,
    }


def verify_match(
    match: dict[str, Any],
    reg: Regulation,
    *,
    loc: Localiser | None = None,
    update_choices: bool = True,
    budget: Budget = DEFAULT_VERIFY_BUDGET,
) -> dict[str, Any]:
    """Verify every turn of a ``pokeuraou-match-v2`` dict in place and return summary stats."""
    loc_obj = loc or localiser(reg, "ja")
    decs = match.get("decisions") or []
    is_ots = match.get("format") == "ots"
    outcome = match.get("outcome")

    counts = {"exact": 0, "cts-plausible": 0, "mismatch": 0, "skipped": 0}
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
        if update_choices and ver.get("ownChoice") and ver.get("foeChoice"):
            dec["ownChosen"] = ver["ownChoice"]
            dec["foeChosen"] = ver["foeChoice"]

    if counts["mismatch"] > 0:
        overall = "mismatch"
    elif counts["exact"] == len(decs) and len(decs) > 0:
        overall = "exact"
    elif counts["exact"] + counts["cts-plausible"] == len(decs) and len(decs) > 0:
        overall = "cts-plausible"
    else:
        overall = "skipped"

    summary = {
        "status": overall,
        "exactTurns": counts["exact"],
        "plausibleTurns": counts["cts-plausible"],
        "mismatchTurns": counts["mismatch"],
        "skippedTurns": counts["skipped"],
        "totalTurns": len(decs),
    }
    match["verification"] = summary
    return summary


__all__ = [
    "DEFAULT_VERIFY_BUDGET",
    "verify_match",
    "verify_turn",
]
