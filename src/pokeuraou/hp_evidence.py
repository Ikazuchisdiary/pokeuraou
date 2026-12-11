"""Max-HP evidence from fixed-fraction HP changes under a floored percent display.

The opponent's HP is shown as a floored per cent (`hpdisplay.displayed_percent`). Most
changes to it are random (a hit's roll), but many are an exact fraction of the Pokemon's max
HP: Leftovers, Grassy Terrain, sandstorm and burn take or give 1/16, poison 1/8, Life Orb
1/10, Rocky Helmet 1/6, a Sitrus Berry 1/4. Given a candidate max HP ``M`` such a change moves
the exact HP by a known amount, so the per cent shown after it is a test of ``M``: in Pokemon
Champions ``M = base + SP + 75``, one SP is one HP, so it reads the HP SP directly.

`extract_hp_evidence` reads each opponent species' displayed per cents out of a seat's record
(the same record `cts_likelihood.extract_match_evidence` reads) as a list of `HpStep`:

* ``set``: a per cent shown after a change of unknown size (a hit, a drain, a hazard, a cause
  this module cannot name): the exact HP is taken to be uniform over that per cent's band;
* ``sync``: a per cent that must already hold (the board at a decision's start);
* ``fixed``: a per cent shown after a change of a known fraction (sign, numerator,
  denominator), whose chance under ``M`` is scored.

`hp_step_likelihoods` runs the exact HP of one candidate ``M`` through the steps (a filter over
0..M) and gives each ``fixed`` step's chance of the per cent shown, given everything before it.
A hit's own per cents are the damage evidence's (`cts_likelihood.DamageObservation` scores the
per cent after a hit given the one before it); this module scores only the fixed changes, so
nothing is counted twice. A change is read as fixed only when every cause the public state
allows (the sheet's item and ability, the snapshot's weather, terrain, status and volatiles,
`cts_likelihood._TurnPlan`) gives the same fraction; otherwise it is a ``set``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .hpdisplay import uses_floor_display
from .regulation import Regulation, to_id

#: Berries that restore a fraction of max HP as they are eaten (numerator, denominator).
HEAL_BERRIES = {
    "sitrusberry": (1, 4),
    "figyberry": (1, 3), "wikiberry": (1, 3), "magoberry": (1, 3), "aguavberry": (1, 3),
    "iapapaberry": (1, 3),
}
#: Volatiles whose end-of-turn HP change this module does not model: a change beside one is
#: of unknown size.
UNMODELLED_RESIDUAL_VOLATILES = frozenset({
    "leechseed", "saltcure", "partiallytrapped", "curse", "nightmare", "syrupbomb", "octolock",
})
#: Moves that cost or return the user HP by an amount this module does not model.
SELF_HP_MOVES = frozenset({
    "substitute", "bellydrum", "curse", "mindblown", "steelbeam", "chloroblast", "clangoroussoul",
    "filletaway", "painsplit", "struggle", "shedtail", "explosion", "selfdestruct", "mistyexplosion",
    "finalgambit", "memento", "healingwish", "lunardance",
})
SAND_IMMUNE_TYPES = frozenset({"Rock", "Ground", "Steel"})
SAND_IMMUNE_ABILITIES = frozenset({"sandveil", "sandrush", "sandforce", "overcoat", "magicguard"})
RAIN = frozenset({"raindance", "primordialsea"})
SUN = frozenset({"sunnyday", "desolateland"})
SNOW = frozenset({"snowscape", "snow", "hail"})

Fraction = tuple[int, int, int]  # (sign, numerator, denominator)


@dataclass(frozen=True, slots=True)
class HpStep:
    """One displayed per cent of an opponent species (`hp_evidence` docstring)."""

    kind: str  # "set", "sync" or "fixed"
    pct: int
    turn: int
    fraction: Fraction | None = None
    label: str = ""


def display_table(maxhp: int, *, floor_rule: bool = True) -> np.ndarray:
    """The per cent shown at each exact HP 0..``maxhp`` (`hpdisplay.displayed_percent`)."""
    hp = np.arange(maxhp + 1, dtype=np.int64)
    if floor_rule:
        shown = np.maximum(1, (100 * hp) // maxhp)
    else:
        shown = -((-100 * hp) // maxhp)
        shown = np.where((shown == 100) & (hp < maxhp), 99, shown)
    shown[0] = 0
    return shown


def fraction_amount(maxhp: int, fraction: Fraction) -> int:
    """The signed HP a fraction of ``maxhp`` changes (truncated, at least 1, as Showdown's
    ``damage`` and ``heal`` do)."""
    sign, num, den = fraction
    return sign * max(1, (maxhp * num) // den)


def hp_step_likelihoods(steps: Sequence[HpStep], maxhp: int, *, floor_rule: bool = True) -> list[float]:
    """Each ``fixed`` step's chance (NaN where the HP before it is not known) of showing its
    per cent under max HP ``maxhp``, given the steps before it: the exact HP is a distribution
    over 0..``maxhp``, uniform over a band at a ``set``, conditioned at a ``sync`` (reset to its
    band when the two disagree: a change the record did not carry), shifted by the fraction
    (clamped to 0..``maxhp``) and conditioned at a ``fixed``."""
    shown = display_table(maxhp, floor_rule=floor_rule)
    hp = np.arange(maxhp + 1, dtype=np.int64)
    w: np.ndarray | None = None
    out: list[float] = []

    def band(pct: int) -> np.ndarray | None:
        mask = (shown == pct).astype(np.float64)
        total = mask.sum()
        return mask / total if total > 0 else None

    for st in steps:
        if st.kind == "set":
            w = band(st.pct)
        elif st.kind == "sync":
            if w is None:
                w = band(st.pct)
            else:
                kept = w * (shown == st.pct)
                total = kept.sum()
                w = kept / total if total > 0 else band(st.pct)
        else:
            assert st.fraction is not None
            if w is None:
                out.append(float("nan"))
                w = band(st.pct)
                continue
            moved = np.clip(hp + fraction_amount(maxhp, st.fraction), 0, maxhp)
            shifted = np.bincount(moved, weights=w, minlength=maxhp + 1)
            kept = shifted * (shown == st.pct)
            p = float(kept.sum())
            out.append(p)
            w = kept / p if p > 0 else band(st.pct)
    return out


# ----------------------------------------------------------------------------- the record


def _base(reg: Regulation, raw: Any) -> str:  # noqa: ANN401
    sid = to_id(str(raw or ""))
    sp = reg.species.get(sid)
    if sp is not None and sp.is_mega and sp.changes_from:
        return to_id(sp.changes_from)
    return sid


def _snapshot_mon(reg: Regulation, pos: dict[str, Any] | None, side: int, sid: str) -> dict[str, Any] | None:
    if not pos:
        return None
    for mon in pos["sides"][side].get("pokemon") or []:
        if _base(reg, mon.get("baseSpecies") or mon.get("species")) == sid:
            return mon
    return None


def _types(reg: Regulation, mon: dict[str, Any]) -> set[str]:
    sp = reg.species.get(to_id(str(mon.get("species") or "")))
    return set(sp.types) if sp is not None else set(mon.get("types") or ())


def _volatiles(mon: dict[str, Any]) -> set[str]:
    return {to_id(str(v.get("id") or "")) for v in mon.get("volatiles") or []}


def _grounded(reg: Regulation, mon: dict[str, Any], item: str | None) -> bool:
    return ("Flying" not in _types(reg, mon) and to_id(str(mon.get("ability") or "")) != "levitate"
            and item != "airballoon" and "magnetrise" not in _volatiles(mon))


def residual_fractions(
    reg: Regulation, mon: dict[str, Any], item: str | None, weather: str | None, terrain: str | None,
) -> tuple[set[Fraction], set[Fraction], bool]:
    """The end-of-turn heals and damages a Pokemon may take (fractions), and whether one of
    unknown size is possible too."""
    ability = to_id(str(mon.get("ability") or ""))
    status = to_id(str(mon.get("status") or ""))
    types = _types(reg, mon)
    vols = _volatiles(mon)
    heal: set[Fraction] = set()
    hurt: set[Fraction] = set()
    unknown = bool(vols & UNMODELLED_RESIDUAL_VOLATILES)
    if item == "leftovers" or (item == "blacksludge" and "Poison" in types):
        heal.add((1, 1, 16))
    if terrain == "grassyterrain" and _grounded(reg, mon, item):
        heal.add((1, 1, 16))
    if "aquaring" in vols or "ingrain" in vols:
        heal.add((1, 1, 16))
    if ability == "raindish" and weather in RAIN:
        heal.add((1, 1, 16))
    if ability == "icebody" and weather in SNOW:
        heal.add((1, 1, 16))
    if ability == "dryskin" and weather in RAIN:
        heal.add((1, 1, 8))
    if ability == "poisonheal" and status in ("psn", "tox"):
        heal.add((1, 1, 8))
    if ability == "magicguard":
        return heal, hurt, unknown
    if weather == "sandstorm" and not types & SAND_IMMUNE_TYPES and ability not in SAND_IMMUNE_ABILITIES \
            and item != "safetygoggles":
        hurt.add((-1, 1, 16))
    if status == "brn":
        hurt.add((-1, 1, 32) if ability == "heatproof" else (-1, 1, 16))
    if status == "psn" and ability != "poisonheal":
        hurt.add((-1, 1, 8))
    if status == "tox" and ability != "poisonheal":
        unknown = True  # n/16, the counter is not in the record
    if item == "stickybarb" or (item == "blacksludge" and "Poison" not in types):
        hurt.add((-1, 1, 8))
    if ability in ("solarpower", "dryskin") and weather in SUN:
        hurt.add((-1, 1, 8))
    return heal, hurt, unknown


def extract_hp_evidence(  # noqa: C901, PLR0912, PLR0915
    match: dict[str, Any], reg: Regulation, up_to_decision_idx: int,
) -> dict[str, list[HpStep]]:
    """Per opponent base species, its displayed per cents in the decisions before
    ``up_to_decision_idx`` as `HpStep` (strictly causal, as `cts_likelihood.extract_match_evidence`)."""
    from .cts_likelihood import ITEM_MOVING_MOVES, _board_opp_percents, _turn_plan

    out: dict[str, list[HpStep]] = {}
    last: dict[str, int] = {}
    #: Species whose item may have been moved (Trick, Knock Off, ...): its item is not read.
    moved_items: set[str] = set()

    def add(sid: str, step: HpStep) -> None:
        out.setdefault(sid, []).append(step)
        last[sid] = step.pct

    for t, d in enumerate((match.get("decisions") or [])[: max(0, up_to_decision_idx)]):
        pos = d.get("position")
        timeline = d.get("timeline") or []
        for sid, pct in sorted(_board_opp_percents(reg, d).items()):
            add(sid, HpStep("sync", int(pct), t, label=f"turn {t + 1}: {sid} shown {pct}%"))
        plan = _turn_plan(reg, d) if pos else None
        for i, node in enumerate(timeline):
            kind = node.get("kind")
            side_name = node.get("side")
            actor = _base(reg, node.get("actor")) if node.get("actor") else ""
            move = to_id(str(node.get("move") or "")) if kind == "action" else ""
            effects = [node] if kind != "action" and "effects" not in node else node.get("effects") or []
            snap = plan.before[i] if plan is not None else None
            fld = (snap or {}).get("field") or {}
            weather, terrain = fld.get("weather"), fld.get("terrain")
            field_known = True
            mv = reg.moves.get(move) if move else None
            # An opponent attacker's own HP losses in its action, and their causes in order.
            self_losses: list[int] = []
            causes: list[Fraction | None] = []
            if kind == "action" and side_name == "opponent" and actor:
                seen_pct = last.get(actor)
                for k, e in enumerate(effects):
                    if e.get("kind") == "hp" and e.get("side") == "opponent" and \
                            _base(reg, e.get("target")) == actor and "hpPercent" in e:
                        now = int(e["hpPercent"])
                        berry = _berry_before(effects, k, actor, reg)
                        if seen_pct is not None and now < seen_pct and berry is None:
                            self_losses.append(k)
                        seen_pct = now
                causes = _self_loss_causes(reg, snap, actor, mv, effects, moved_items)
            loss_slot = 0
            for k, e in enumerate(effects):
                ek = e.get("kind")
                if ek == "field" and kind != "action":
                    scope = e.get("scope")
                    if scope == "weather":
                        weather = to_id(str(e.get("effect") or "")) if e.get("active", True) else None
                    elif scope == "terrain":
                        terrain = to_id(str(e.get("effect") or "")) if e.get("active", True) else None
                    elif not scope:
                        field_known = False
                    continue
                if ek != "hp" or e.get("side") != "opponent" or not e.get("target") or "hpPercent" not in e:
                    continue
                sid = _base(reg, e["target"])
                pct = int(e["hpPercent"])
                prev = last.get(sid)
                label = f"turn {t + 1}: {sid} {prev}% -> {pct}%"
                fraction: Fraction | None = None
                berry = _berry_before(effects, k, sid, reg)
                if berry is not None and sid not in moved_items:
                    fraction = (1, *HEAL_BERRIES[berry])
                    label += f" ({berry})"
                elif prev is None or pct == prev:
                    fraction = None
                elif kind == "action":
                    if side_name == "opponent" and sid == actor and k in self_losses:
                        cause = causes[loss_slot] if len(causes) == len(self_losses) else None
                        loss_slot += 1
                        fraction = cause
                        if cause is not None:
                            label += f" (1/{cause[2]} of its own)"
                elif snap is not None and field_known and kind == "residual":
                    mon = _snapshot_mon(reg, snap, 1, sid)
                    if mon is not None:
                        held = to_id(str(mon["item"])) if mon.get("item") else None
                        item = None if sid in moved_items else held
                        heal, hurt, unknown = residual_fractions(reg, mon, item, weather, terrain)
                        options = heal if pct > prev else hurt
                        if not unknown and len(options) == 1:
                            fraction = next(iter(options))
                            label += f" ({'+' if fraction[0] > 0 else '-'}1/{fraction[2]})"
                if fraction is not None:
                    add(sid, HpStep("fixed", pct, t, fraction, label))
                else:
                    add(sid, HpStep("set", pct, t, label=label))
            # Items moved by this action are not read again this game.
            if kind == "action" and move in ITEM_MOVING_MOVES:
                if side_name == "opponent" and actor:
                    moved_items.add(actor)
                if node.get("targetSide") == "opponent" and node.get("target"):
                    moved_items.add(_base(reg, node["target"]))
                elif side_name == "ally" and snap is not None:
                    for mon in snap["sides"][1].get("pokemon") or []:
                        moved_items.add(_base(reg, mon.get("baseSpecies") or mon.get("species")))
            for e in effects:
                stealer = to_id(str(e.get("ability") or "")) in ("pickpocket", "magician")
                if e.get("kind") == "ability" and stealer and snap is not None:
                    for mon in snap["sides"][1].get("pokemon") or []:
                        moved_items.add(_base(reg, mon.get("baseSpecies") or mon.get("species")))
                if e.get("kind") == "faint" and e.get("side") == "opponent" and e.get("target"):
                    add(_base(reg, e["target"]), HpStep("set", 0, t, label=f"turn {t + 1}: fainted"))
    return out


def _berry_before(effects: Sequence[dict[str, Any]], k: int, sid: str, reg: Regulation) -> str | None:
    """The heal berry eaten by ``sid`` just before effect ``k`` (an HP change), if any."""
    for j in range(k - 1, -1, -1):
        e = effects[j]
        if e.get("target") and _base(reg, e["target"]) == sid and e.get("side") == "opponent":
            if e.get("kind") == "item" and e.get("consumed"):
                item = to_id(str(e.get("item") or ""))
                return item if item in HEAL_BERRIES else None
            return None
    return None


def _self_loss_causes(  # noqa: PLR0913
    reg: Regulation, snap: dict[str, Any] | None, actor: str, mv: Any,  # noqa: ANN401
    effects: Sequence[dict[str, Any]], moved_items: set[str],
) -> list[Fraction | None]:
    """The fractions an opponent attacker's own HP losses in one action come to, in order
    (Rocky Helmet 1/6 and Rough Skin / Iron Barbs 1/8 per contact hit on one of ours, then
    Life Orb 1/10), or a list holding None when a loss of unknown size is possible."""
    if snap is None or mv is None:
        return [None]
    mon = _snapshot_mon(reg, snap, 1, actor)
    if mon is None:
        return [None]
    ability = to_id(str(mon.get("ability") or ""))
    item = None if actor in moved_items else (to_id(str(mon["item"])) if mon.get("item") else None)
    if mv.id in SELF_HP_MOVES or mv.raw.get("recoil") or mv.raw.get("hasCrashDamage") \
            or mv.raw.get("mindBlownRecoil") or mv.raw.get("selfdestruct"):
        return [None]
    if ability == "magicguard":
        return []
    out: list[Fraction | None] = []
    if "contact" in mv.flags and ability != "longreach" and item != "protectivepads":
        if mv.raw.get("multihit"):
            return [None]
        hit: list[str] = []
        for e in effects:
            if e.get("kind") == "hp" and e.get("side") == "ally" and e.get("target"):
                sid = _base(reg, e["target"])
                if sid not in hit:
                    hit.append(sid)
        for sid in hit:
            ours = _snapshot_mon(reg, snap, 0, sid)
            if ours is None:
                return [None]
            if to_id(str(ours.get("item") or "")) == "rockyhelmet":
                out.append((-1, 1, 6))
            if to_id(str(ours.get("ability") or "")) in ("roughskin", "ironbarbs"):
                out.append((-1, 1, 8))
    sheer = ability == "sheerforce" and bool(mv.raw.get("secondary") or mv.raw.get("secondaries"))
    if item == "lifeorb" and mv.category != "Status" and not sheer:
        out.append((-1, 1, 10))
    return out


def hp_rows(
    reg: Regulation, steps: Sequence[HpStep], maxhps: Sequence[int],
) -> tuple[np.ndarray, list[HpStep]]:
    """(fixed steps, candidates) chances for candidates of the given max HPs, and the fixed
    steps in order (rows are NaN where the HP before the step was not known)."""
    floor_rule = uses_floor_display(reg)
    fixed = [s for s in steps if s.kind == "fixed"]
    raw = np.full((len(fixed), len(maxhps)), np.nan)
    if not fixed:
        return raw, fixed
    cache: dict[int, list[float]] = {}
    for c, m in enumerate(maxhps):
        got = cache.get(m)
        if got is None:
            got = cache[m] = hp_step_likelihoods(steps, int(m), floor_rule=floor_rule)
        raw[:, c] = got
    return raw, fixed


__all__ = [
    "HEAL_BERRIES",
    "HpStep",
    "display_table",
    "extract_hp_evidence",
    "fraction_amount",
    "hp_rows",
    "hp_step_likelihoods",
    "residual_fractions",
]
