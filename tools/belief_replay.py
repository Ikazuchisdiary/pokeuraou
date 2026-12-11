"""Replay logged CTS games through fresh seats and score their set beliefs against the truth.

A ``time_match --cts --cts-log`` run writes, per game, every call its two seats received
(`ctsmatch.CtsLog`: each observed stretch and each world read) and both true sheets. This tool
feeds those calls to a new `ctsmatch.CtsSeat` per seat under any belief (``--belief v1``,
``v2``, ``v1+joint0.3``, ...; `cts_belief.belief_config`) and any prior, and at every world read
scores what the seat believes about the sets the other side brought:

- per Pokemon: P(true item and ability), P(true full set: item, ability, nature and at least
  3 of the 4 moves), and whether the top candidate is the true one (item + ability, full);
- **the joint world log-loss** over the four brought: ``-ln max(P(all four true), 1e-6)``,
  with P the seat's joint read (v1: the product of the Pokemon's probabilities; v2: the
  team-paste mixture, `cts_belief.JointRead`). The floor keeps a world the read gives no mass
  finite (it costs 13.8 nats, the same in every arm); ``floored`` counts how often it bit;
- the top-4 joint (item, ability) worlds over the four brought (per Pokemon its 3 likeliest
  item + ability, crossed, plus the 24 heaviest pasted teams', scored by the joint read):
  whether the true one is among them and its mass;
- the worlds the search is given (`cts_belief.set_combos` over the active Pokemon, the rest at
  their likeliest set): whether one of them is true for every active Pokemon, and their mass;
- the milliseconds a world read spends on the belief (``beliefs`` and ``set_combos``).

- by role (on the field, on the bench, fainted: the true position) of the Pokemon brought:
  P(true full set), its share of the full-set log-loss, the top-1 rates, how often its
  likeliest set is wrong by a kind that matters around a switch (`_wrong_kinds`: a Mega
  Stone, a Choice item or Focus Sash, an entry ability, a key move of `KEY_MOVES`, the Speed
  stat) and how often one of the worlds holds its true set; ``worldsFullAB`` is a world true
  for every active AND benched Pokemon;
- ``--world-variants``: other world choices (`ctsmatch.CtsSeat.set_worlds` under the knobs
  ``worlds<N>``, ``bench<N>``, ``benchu<N>``, ``bx<N>``) scored on the same reads, and with
  ``--types`` the types each hands the search (`CtsSeat.worlds`) and the distinct ones.

All of it by turn (1, 2-3, 4+). With ``--audit`` every soft factor a v2 rule fires
(`cts_soft`) is checked against the true set: a factor that speaks against the truth is a
false positive. ``--choice-pairs`` counts, for the Choice-lock factor's ratio, how often a
Pokemon in one stay chose the same move on the next turn with and without a Choice item.

Controls: ``--prior oracle`` gives each seat a field made of the other side's true team
(log-loss near 0, top-1 near 100%: the scoring is right); running twice gives the same
numbers (``--check-determinism`` does it on the first games). The workers share one
``PYTHONHASHSEED`` (0 unless set): a set's posterior differs in its last bits between hash
seeds (string-set iteration order in the per-species read, v1's as much as v2's).

    uv run python tools/belief_replay.py --logs C:/tmp/run --prior heldout --belief v1 --belief v2
    uv run python tools/belief_replay.py --logs C:/tmp/run --prior shipped --belief v2 --audit

**``--mode ots``** replays the same logs (a ``--ots-hidden`` run's or a ``--cts`` one's: the
observations are the game's own) through hidden-SP seats (`ots_belief.OtsSeatBelief`, the
sheet open but its SP, ``--ots-hidden nature+sp``: and its natures), one per ``--belief``
(here an ``sp_belief`` spec: ``oracle``, ``evidence``, ``prior``, ``neutral``; all four by
default), and scores at every world read, per Pokemon brought: P(the true SP) and its log-loss
(floor 1e-3), whether the top hypothesis is the true SP (top-1) or among the top 4, P(the
true Speed stat) and whether the top hypothesis has it, the expected relative error of the
two bulks (HP x Def, HP x SpD), and in ``nature+sp`` mode P(the true nature); per pair of
active Pokemon (theirs, ours) P(theirs is faster), on the raw Speed stats (no boosts, field or
status; a tie counts a half), with its Brier score and calibration (ECE of the predicted
order); the worlds the search is given and whether one holds every active Pokemon's true SP;
the milliseconds a read spends on the belief. ``oracle`` is the positive control (log-loss 0,
top-1 100%). An honest run reads its SP prior from players the eval pool does not hold:

    uv run python tools/belief_replay.py --mode ots --logs C:/tmp/ots --pool C:/tmp/split/eval_pool.json \
        --spread-pools C:/tmp/split/prior_pool.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import os
import sys
import time
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou.rankedentry import CHOICE_ITEMS  # noqa: E402

#: The joint log-loss floor: a true world given less than this costs ln(1/FLOOR).
JOINT_FLOOR = 1e-6
#: The per-Pokemon log-loss floor.
MON_FLOOR = 1e-3
TURN_BUCKETS = (("t1", 1, 1), ("t2-3", 2, 3), ("t4+", 4, 10_000))

_STATE: dict[str, Any] = {}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--logs", type=Path, nargs="+", required=True,
                    help="time_match --cts-log run directories (their ctslog-worker*.jsonl) or files")
    ap.add_argument("--prior", default="heldout",
                    help="heldout (the regulation's field less every copy of the pool's teams), "
                    "shipped (the full field), oracle (each seat's field is the other side's true "
                    "team: a positive control) or a --cts-prior path")
    ap.add_argument("--pool", default="regmd-eval", help="the pool the games were drawn from")
    ap.add_argument("--spread-pools", nargs="*", default=None,
                    help="the pools the prior's spreads are read from (names under data/pool, or "
                    "paths), in place of the regulation's; none: every spread neutral")
    ap.add_argument("--belief", action="append", default=None,
                    help="a cts_belief spec (repeatable; default v1); with --mode ots an sp_belief "
                    "spec (default oracle, evidence, prior and neutral)")
    ap.add_argument("--mode", choices=("cts", "ots"), default="cts",
                    help="cts: closed-sheet set beliefs (default); ots: hidden-SP beliefs under an "
                    "open sheet (pokeuraou.ots_belief)")
    ap.add_argument("--ots-hidden", choices=("sp", "nature+sp"), default="sp",
                    help="with --mode ots: what the sheet hides (default sp: the nature shown)")
    ap.add_argument("--games", type=int, default=None, help="replay only the first N games")
    ap.add_argument("--jobs", type=int, default=8, help="processes (default 8)")
    ap.add_argument("--audit", action="store_true", help="check every soft factor against the truth")
    ap.add_argument("--choice-pairs", action="store_true",
                    help="count same-move-next-turn pairs by whether the truth holds a Choice item")
    ap.add_argument("--check-determinism", action="store_true",
                    help="replay the first --games (20) games twice and compare every number")
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="the data directory the prior is read from (default: the checkout's data/)")
    ap.add_argument("--types", action="store_true",
                    help="also build each read's worlds (CtsSeat.worlds) and count its types "
                    "(set worlds x bench completions: what the search is given) and the distinct ones")
    ap.add_argument("--world-variants", nargs="+", default=None,
                    help="world-choice knobs scored on the same reads besides the belief's own "
                    "(each a +joined cts_belief knob set, e.g. worlds6 benchu2 worlds8+benchu2): "
                    "coverage of the true sets by role, against the same belief read")
    ap.add_argument("--out", type=Path, default=None, help="write the summary JSON here")
    ap.add_argument("--rows", type=Path, default=None, help="write every scored read here (JSONL)")
    return ap.parse_args(argv)


# ----------------------------------------------------------------------------- the games


def read_games(paths: Sequence[Path], limit: int | None) -> list[dict[str, Any]]:
    files: list[Path] = []
    for p in paths:
        files += sorted(p.glob("ctslog-worker*.jsonl")) if p.is_dir() else [p]
    games = []
    for f in files:
        for raw in f.read_bytes().splitlines():
            if raw.strip():
                games.append(json.loads(raw))
    games.sort(key=lambda g: (g["pair"], g["game"]))
    return games[:limit] if limit else games


def _setup(prior_spec: str, pool_name: str, spread_pools: Sequence[str] | None = None,
           data_dir: Path | None = None) -> None:
    from pokeuraou import ctsmatch
    from pokeuraou.damage import register_mega_stones
    from pokeuraou.pool import find_pool, load_pool

    pool = load_pool(find_pool(pool_name))
    reg = pool.reg
    register_mega_stones(reg)
    if prior_spec in ("heldout", "oracle"):
        prior, info = ctsmatch.load_prior(reg, pool_file=find_pool(pool_name), exclude=pool.teams,
                                          spread_pools=spread_pools, data_dir=data_dir)
    elif prior_spec == "shipped":
        prior, info = ctsmatch.load_prior(reg, pool_file=find_pool(pool_name), spread_pools=spread_pools,
                                          data_dir=data_dir)
    else:
        prior, info = ctsmatch.load_prior(reg, Path(prior_spec), pool_file=find_pool(pool_name),
                                          spread_pools=spread_pools, data_dir=data_dir)
    _STATE.update(reg=reg, prior=prior, info=info, oracle=prior_spec == "oracle")


def _oracle_prior(base: Any, sheet: Sequence[Any]) -> Any:  # noqa: ANN401
    """A field of one team, the true one, five times (the spreads of ``base``)."""
    from pokeuraou.rankedentry import FieldPrior
    from pokeuraou.standings import Standings, TeamMember, TournamentTeam

    members = tuple(TeamMember(species=s.species, ability=s.ability, item=s.item, nature=s.nature,
                               moves=tuple(sorted(s.moves))) for s in sheet)
    teams = [TournamentTeam(player=f"o{k}", place=k, country="", wins=0, losses=0, made_cut=False,
                            phase_two=False, members=members) for k in range(5)]
    standings = Standings(event="oracle", event_format="M-D", player_count=5, teams=teams)
    spreads = [(sid, nature, sp) for sid, have in base.spreads.items() for nature, sp in have]
    return FieldPrior(base.reg, standings, None, spread_sets=spreads)


# ----------------------------------------------------------------------------- scoring


def _ability(prior: Any, sid: str, ability: str | None) -> str | None:  # noqa: ANN401
    return ability if ability else prior._ability_mode(sid)  # noqa: SLF001


def _ia_match(prior: Any, sid: str, item: str | None, ability: str | None, truth: Any) -> bool:  # noqa: ANN401
    return (item or None) == (truth.item or None) and _ability(prior, sid, ability) == truth.ability


def _full_match(prior: Any, sid: str, key: tuple[Any, ...], truth: Any) -> bool:  # noqa: ANN401
    ability, item, nature, moves = key
    return (_ia_match(prior, sid, item, ability, truth) and nature == truth.nature
            and len(set(moves) & set(truth.moves)) >= 3)


def _key_table(belief: Any) -> dict[tuple[Any, ...], float]:  # noqa: ANN401
    """A species belief's whole posterior as set key -> probability (a set the field lacks:
    its candidates)."""
    from pokeuraou.cts_belief import set_key_of

    if belief.posterior is not None and belief.posterior.sets:
        return {set_key_of(one.candidate): one.prob for one in belief.posterior.sets}
    out: dict[tuple[Any, ...], float] = {}
    for c in belief.candidates:
        s = c.sampled
        key = (s.ability, s.item, s.nature, tuple(sorted(s.moves)))
        out[key] = out.get(key, 0.0) + c.prob
    return out


def _joint_prob(joint: Any, tables: dict[str, dict], wanted: dict[str, Any]) -> float:  # noqa: ANN401
    """P(every species in ``wanted`` holds a set its predicate accepts) under the seat's
    joint read: the product of the species' masses (v1), or the paste mixture (v2)."""
    mass = {sid: sum(p for k, p in tables[sid].items() if ok(k)) for sid, ok in wanted.items()}
    prod = math.prod(mass.values())
    if joint is None:
        return prod
    pmass = {sid: sum(p for k, p in joint.product.get(sid, tables[sid]).items() if ok(k))
             for sid, ok in wanted.items()}
    paste = 0.0
    for wt, members in joint.teams:
        term = wt
        for sid, ok in wanted.items():
            key = members.get(sid)
            term *= pmass[sid] if key is None else float(ok(key))
            if term == 0.0:
                break
        paste += term
    return (1.0 - joint.w) * math.prod(pmass.values()) + joint.w * paste


def _top4(joint: Any, tables: dict[str, dict], truth_ia: dict[str, tuple], prior: Any) -> tuple[bool, float]:  # noqa: ANN401
    """Whether the true joint (item, ability) is among the read's 4 heaviest and its mass."""
    per: dict[str, list[tuple[Any, Any]]] = {}
    for sid, table in tables.items():
        marg: dict[tuple[Any, Any], float] = defaultdict(float)
        for (ability, item, _n, _m), p in table.items():
            marg[(item or None, _ability(prior, sid, ability))] += p
        per[sid] = [k for k, _p in sorted(marg.items(), key=lambda kv: -kv[1])[:3]]
    combos = {tuple(c) for c in itertools.product(*(per[sid] for sid in tables))}
    if joint is not None:
        for _wt, members in sorted(joint.teams, key=lambda t: -t[0])[:24]:
            combo = []
            for sid in tables:
                key = members.get(sid)
                combo.append((key[1] or None, _ability(prior, sid, key[0])) if key is not None
                             else per[sid][0])
            combos.add(tuple(combo))
    sids = list(tables)
    scored = []
    for combo in combos:
        wanted = {sid: (lambda k, ia=ia, sid=sid: ((k[1] or None), _ability(prior, sid, k[0])) == ia)
                  for sid, ia in zip(sids, combo, strict=True)}
        scored.append((_joint_prob(joint, tables, wanted), combo))
    scored.sort(key=lambda kv: -kv[0])
    true_combo = tuple(truth_ia[sid] for sid in sids)
    return any(c == true_combo for _p, c in scored[:4]), sum(p for p, _c in scored[:4])


def _score(  # noqa: PLR0913, PLR0915
    seat: Any, pos: Any, truth: dict[str, Any], brought: list[str], ms: float, combos: Any,  # noqa: ANN401
) -> dict[str, Any]:
    from pokeuraou.hidden import identity

    prior = seat.settings.prior
    beliefs = seat.beliefs()
    joint = seat.joint
    row: dict[str, Any] = {"turn": int(pos.turn), "ms": ms, "mons": {}}
    tables = {sid: _key_table(beliefs[sid]) for sid in brought}
    for sid in brought:
        t = truth[sid]
        table = tables[sid]
        b = beliefs[sid]
        p_ia = sum(p for k, p in table.items() if _ia_match(prior, sid, k[1], k[0], t))
        p_full = sum(p for k, p in table.items() if _full_match(prior, sid, k, t))
        top = b.candidates[0].sampled if b.candidates else None
        marg: dict[tuple[Any, Any], float] = defaultdict(float)
        for k, p in table.items():
            marg[(k[1] or None, _ability(prior, sid, k[0]))] += p
        best, conf = max(marg.items(), key=lambda kv: kv[1]) if marg else ((None, None), 0.0)
        row["mons"][sid] = {
            "pIA": p_ia, "pFull": p_full,
            # Calibration: the likeliest (item, ability)'s probability and whether it is true;
            # P(a Choice item) and whether it holds one.
            "conf": conf, "confHit": best == ((t.item or None), t.ability),
            "pChoice": sum(p for k, p in table.items() if k[1] in CHOICE_ITEMS),
            "isChoice": t.item in CHOICE_ITEMS,
            "top1IA": bool(top and (top.item or None) == (t.item or None) and top.ability == t.ability),
            "top1Full": bool(top and (top.item or None) == (t.item or None) and top.ability == t.ability
                             and top.nature == t.nature and len(set(top.moves) & set(t.moves)) >= 3),
        }
    ia_wanted = {sid: (lambda k, sid=sid: _ia_match(prior, sid, k[1], k[0], truth[sid])) for sid in brought}
    full_wanted = {sid: (lambda k, sid=sid: _full_match(prior, sid, k, truth[sid])) for sid in brought}
    p_joint_ia = _joint_prob(joint, tables, ia_wanted)
    p_joint_full = _joint_prob(joint, tables, full_wanted)
    row["pJointIA"] = p_joint_ia
    row["pJointFull"] = p_joint_full
    truth_ia = {sid: (truth[sid].item or None, truth[sid].ability) for sid in brought}
    row["top4IA"], row["top4Mass"] = _top4(joint, tables, truth_ia, prior)
    # The worlds the search reads: its active Pokemon's sets in each.
    active = [identity(m) for m in pos.sides[seat.opp].active_pokemon() if m is not None and not m.fainted]
    hit_ia = hit_full = 0.0
    covered_ia = covered_full = False
    for weight, mapping in combos:
        ok_ia = ok_full = True
        for sid in active:
            s = mapping[sid].sampled if sid in mapping else (
                beliefs[sid].candidates[0].sampled if beliefs[sid].candidates else None)
            t = truth[sid]
            ia = s is not None and (s.item or None) == (t.item or None) and s.ability == t.ability
            ok_ia &= ia
            ok_full &= ia and s.nature == t.nature and len(set(s.moves) & set(t.moves)) >= 3
        if ok_ia:
            covered_ia, hit_ia = True, hit_ia + weight
        if ok_full:
            covered_full, hit_full = True, hit_full + weight
    row.update(worldsIA=covered_ia, worldsFull=covered_full, worldsMassIA=hit_ia,
               worldsMassFull=hit_full, worlds=len(combos))
    _score_bench(seat, pos, truth, brought, combos, row)
    return row


#: Items whose holder a switch or a Speed / KO decision reads differently: the Choice items,
#: Focus Sash (and every Mega Stone, `_wrong_kinds`).
KEY_ITEMS = CHOICE_ITEMS | frozenset({"focussash"})
#: Moves that change what the other side should do around a switch: speed control, redirection,
#: Fake Out, Wide Guard, pivots and the like.
KEY_MOVES = frozenset({
    "trickroom", "tailwind", "fakeout", "followme", "ragepowder", "wideguard", "quickguard",
    "icywind", "electroweb", "spore", "sleeppowder", "encore", "taunt", "partingshot", "uturn",
    "voltswitch", "perishsong", "helpinghand", "thunderwave", "snarl", "haze", "imprison",
})
#: The kinds of `_wrong_kinds`; ``anyKey`` is any of the first five, ``anyKeyNoSpeed`` any of
#: the first four.
WRONG_KINDS = ("mega", "keyItem", "entryAbility", "keyMove", "speed", "item", "ability", "full")


def _entry_abilities() -> frozenset[str]:
    from pokeuraou import ctsmatch

    return (ctsmatch._ENTRY_ANNOUNCED | frozenset(ctsmatch._ENTRY_WEATHER)  # noqa: SLF001
            | frozenset(ctsmatch._ENTRY_TERRAIN))  # noqa: SLF001


def _wrong_kinds(reg: Any, sid: str, have: Any, truth: Any) -> dict[str, bool]:  # noqa: ANN401
    """How a set ``have`` differs from the true one, by kind (`WRONG_KINDS`): a Mega Stone on
    one side or different stones; a key item (`KEY_ITEMS`) on one side; an entry ability
    (announced, weather or terrain) on one side; a key move (`KEY_MOVES`) one has and the
    other lacks; another Speed stat (nature and SP, base form); any item; any ability; the
    full set (item, ability, nature and 3 of 4 moves, as ``top1Full``)."""
    from pokeuraou.ots_belief import stat_line

    def stone(item: str | None) -> bool:
        one = reg.items.get(item) if item else None
        return bool(one is not None and one.mega_stone)

    hi, ti = have.item or None, truth.item or None
    entry = _entry_abilities()
    speed = (int(stat_line(reg, sid, have.nature, have.sp)[5])
             != int(stat_line(reg, sid, truth.nature, truth.sp)[5])) if sid in reg.species else False
    out = {
        "mega": hi != ti and (stone(hi) or stone(ti)),
        "keyItem": hi != ti and (hi in KEY_ITEMS or ti in KEY_ITEMS),
        "entryAbility": have.ability != truth.ability and (have.ability in entry or truth.ability in entry),
        "keyMove": bool((set(have.moves) ^ set(truth.moves)) & KEY_MOVES),
        "speed": speed,
        "item": hi != ti,
        "ability": have.ability != truth.ability,
        "full": not (hi == ti and have.ability == truth.ability and have.nature == truth.nature
                     and len(set(have.moves) & set(truth.moves)) >= 3),
    }
    out["anyKey"] = any(out[k] for k in WRONG_KINDS[:5])
    out["anyKeyNoSpeed"] = any(out[k] for k in WRONG_KINDS[:4])
    return out


def _score_bench(  # noqa: PLR0913
    seat: Any, pos: Any, truth: dict[str, Any], brought: list[str], combos: Any,  # noqa: ANN401
    row: dict[str, Any],
) -> None:
    """Per Pokemon brought: its role (on the field, on the bench, fainted: the true position),
    how its likeliest set is wrong (`_wrong_kinds`), and whether one of the read's worlds
    holds its true set (``inWorlds``: full; ``inWorldsKey``: no key kind wrong); per read:
    whether one world is true for every active AND every benched Pokemon (``worldsFullAB``)
    and that world's mass, and the bench Pokemon the worlds branch over."""
    from pokeuraou.hidden import identity

    reg = seat.reg
    beliefs = seat.beliefs()
    side = pos.sides[seat.opp]
    active = {identity(m) for m in side.active_pokemon() if m is not None and not m.fainted}
    alive = {identity(m) for m in side.pokemon if not m.fainted}
    for sid in brought:
        mon = row["mons"][sid]
        mon["role"] = "active" if sid in active else "bench" if sid in alive else "fainted"
        top = beliefs[sid].candidates[0].sampled if beliefs[sid].candidates else None
        mon["wrong"] = _wrong_kinds(reg, sid, top, truth[sid]) if top is not None else None
    cover = world_cover(seat, pos, truth, brought, combos)
    for sid, one in cover.pop("mons").items():
        row["mons"][sid].update(one)
    row.update(cover)


def world_cover(  # noqa: PLR0913
    seat: Any, pos: Any, truth: dict[str, Any], brought: list[str], combos: Any,  # noqa: ANN401
) -> dict[str, Any]:
    """What a read's worlds ``combos`` (`ctsmatch.CtsSeat.set_worlds`) hold of the truth: per
    Pokemon brought, whether a world holds its true full set (``inWorlds``), one with no key
    kind wrong (``inWorldsKey``, `_wrong_kinds`) and whether the worlds branch over it; per
    read, whether one world is true for every active Pokemon (``worldsFull``, as `_score`) and
    for every active AND benched one (``worldsFullAB``), those worlds' mass, the number of
    worlds and of bench species branched over."""
    from pokeuraou.hidden import identity

    reg = seat.reg
    beliefs = seat.beliefs()
    side = pos.sides[seat.opp]
    active = {identity(m) for m in side.active_pokemon() if m is not None and not m.fainted}
    alive = {identity(m) for m in side.pokemon if not m.fainted}
    bench = [sid for sid in brought if sid in alive and sid not in active]

    def world_set(mapping: dict[str, Any], sid: str) -> Any:  # noqa: ANN401
        if sid in mapping:
            return mapping[sid].sampled
        return beliefs[sid].candidates[0].sampled if beliefs[sid].candidates else None

    full_ok: dict[tuple[int, str], bool] = {}
    mons: dict[str, Any] = {}
    for sid in brought:
        kinds = []
        for k, (_w, mapping) in enumerate(combos):
            s = world_set(mapping, sid)
            one = _wrong_kinds(reg, sid, s, truth[sid]) if s is not None else None
            full_ok[(k, sid)] = one is not None and not one["full"]
            if one is not None:
                kinds.append(one)
        mons[sid] = {"inWorlds": any(not k["full"] for k in kinds),
                     "inWorldsKey": any(not k["anyKey"] for k in kinds),
                     "inWorldsKeyNoSpeed": any(not k["anyKeyNoSpeed"] for k in kinds),
                     "branched": any(sid in m for _w, m in combos)}
    out: dict[str, Any] = {"worlds": len(combos)}
    for name, group in (("worldsFull", sorted(active)), ("worldsFullAB", [*sorted(active), *bench])):
        hit = [w for k, (w, _m) in enumerate(combos) if all(full_ok[(k, sid)] for sid in group)]
        out[name] = bool(hit)
        out[name.replace("worlds", "worldsMass")] = float(sum(hit))
    out["benchBranched"] = sum(1 for sid in set(seat.six) - active if any(sid in m for _w, m in combos))
    out["mons"] = mons
    return out


def _types(seat: Any, pos: Any, config: Any) -> dict[str, int]:  # noqa: ANN401
    """The types the search would be given (`ctsmatch.CtsSeat.worlds`: set worlds x bench
    completions) and how many distinct positions they are."""
    items = seat.worlds(pos, config=config)
    return {"types": len(items),
            "typesDistinct": len({json.dumps(i.position.to_json(), sort_keys=True) for i in items})}


def replay_game(game: dict[str, Any], belief: str, audit: bool, choice_pairs: bool,  # noqa: PLR0913
                types: bool = False, world_variants: Sequence[str] = ()) -> dict[str, Any]:
    from pokeuraou import cts_belief, ctsmatch
    from pokeuraou.hidden import seen_identities
    from pokeuraou.position import Position
    from pokeuraou.priors import SampledSet

    variants = {name: cts_belief.belief_config(f"{belief}+{name}") for name in world_variants}
    reg = _STATE["reg"]
    log = game["ctsLog"]
    sheets = [[SampledSet(**{**s, "moves": list(s["moves"])}) for s in side] for side in log["sheets"]]
    positions = [Position.from_json(p) for p in log["positions"]]
    rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    for side in (0, 1):
        opp_sheet = sheets[1 - side]
        prior = _oracle_prior(_STATE["prior"], opp_sheet) if _STATE["oracle"] else _STATE["prior"]
        settings = ctsmatch.CtsSettings(prior=prior)
        seat = ctsmatch.CtsSeat(reg, side, opp_sheet, settings, belief=belief)
        truth = {s.species: s for s in opp_sheet}
        brought = [opp_sheet[i].species for i in log["picks"][1 - side]]
        fired: set[tuple] = set()
        for ev in log["events"]:
            pos = positions[ev["pos"]]
            if ev["kind"] == "observe":
                seat.observe(pos, ctsmatch.seen_from_json(ev["seen"]))
                continue
            if ev["side"] != side:
                continue
            seat.seen = seen_identities(pos, seat.opp, seat.seen)
            started = time.perf_counter()
            combos = seat.set_worlds(pos)  # the move read's own choice (`CtsSeat.worlds`)
            ms = (time.perf_counter() - started) * 1000.0
            row = _score(seat, pos, truth, brought, ms, combos)
            if types:
                row.update(_types(seat, pos, None))
            if variants:
                row["variants"] = {}
                for name, cfg in variants.items():
                    started = time.perf_counter()
                    got = seat.set_worlds(pos, cfg)
                    one = world_cover(seat, pos, truth, brought, got)
                    one["ms"] = (time.perf_counter() - started) * 1000.0
                    if types:
                        one.update(_types(seat, pos, cfg))
                    row["variants"][name] = one
            row.update(pair=game["pair"], game=game["game"], side=side,
                       decision=len(seat.record["decisions"]))
            rows.append(row)
            if audit:
                for sid, factors in seat._seat_belief.factors.items():  # noqa: SLF001
                    for f in factors:
                        key = (sid, f.rule, f.decision, f.items, f.abilities)
                        if key in fired:
                            continue
                        fired.add(key)
                        t = truth[sid]
                        audits.append({"rule": f.rule, "species": sid,
                                       "against": sorted(f.items | f.abilities),
                                       "truth": [t.item, t.ability],
                                       "fp": f.speaks_against(t.item, t.ability),
                                       "pair": game["pair"], "game": game["game"], "side": side,
                                       "decision": f.decision})
        if choice_pairs:
            from pokeuraou.cts_soft import soft_factors

            trace: list[tuple] = []
            cfg = cts_belief.belief_config("v1+choice2")
            n = len(seat.record["decisions"])
            observed = cts_belief.extract_turn_observations(seat.record, reg, n)
            soft_factors(seat.record, reg, n, cfg, observed, seat.six, trace=trace)
            for _d, sid, repeated, move in trace:
                item = truth[sid].item
                pairs.append({"species": sid, "repeated": repeated, "choice": item in CHOICE_ITEMS,
                              "item": item, "move": move})
    return {"rows": rows, "audit": audits, "pairs": pairs}


# ----------------------------------------------------------------------------- hidden SP


#: The per-Pokemon SP log-loss floor (as `MON_FLOOR`).
SP_FLOOR = 1e-3


def _stats(reg: Any, species: str, nature: str, sp: Any) -> tuple[int, ...]:  # noqa: ANN401
    from pokeuraou.ots_belief import stat_line

    return tuple(int(v) for v in stat_line(reg, species, nature, sp))


def _bulk(st: Sequence[int]) -> tuple[int, int]:
    return st[0] * st[2], st[0] * st[4]


def _score_ots(  # noqa: PLR0913, PLR0915
    seat: Any, pos: Any, truth: dict[str, Any], brought: list[str], ms: float, combos: Any,  # noqa: ANN401
    mode: str,
) -> dict[str, Any]:
    from pokeuraou.hidden import identity
    from pokeuraou.regulation import STAT_IDS

    reg = seat.reg
    belief = seat._seat_belief  # noqa: SLF001
    rows_of = belief.last_rows
    row: dict[str, Any] = {"turn": int(pos.turn), "ms": ms, "mons": {}, "pairs": []}
    true_sp = {sid: tuple(int(truth[sid].sp.get(k, 0)) for k in STAT_IDS) for sid in brought}
    for sid in brought:
        t = truth[sid]
        rows = rows_of.get(sid) or []
        t_st = _stats(reg, sid, t.nature, t.sp)
        t_bulk = _bulk(t_st)
        p_true = sum(p for h, p in rows if h.nature == t.nature and h.sp == true_sp[sid])
        p_nature = sum(p for h, p in rows if h.nature == t.nature)
        p_speed = bulk_err = 0.0
        p_stat = [0.0] * len(t_st)
        hit = []
        for h, p in rows:
            st = _stats(reg, sid, h.nature, h.sp)
            hit.append((h, st))
            for k, v in enumerate(st):
                if v == t_st[k]:
                    p_stat[k] += p
            if st[5] == t_st[5]:
                p_speed += p
            b = _bulk(st)
            bulk_err += p * 0.5 * (abs(b[0] - t_bulk[0]) / t_bulk[0] + abs(b[1] - t_bulk[1]) / t_bulk[1])
        top = hit[0] if hit else None
        row["mons"][sid] = {
            "pSP": p_true, "pNature": p_nature, "pSpeed": p_speed, "bulkErr": bulk_err,
            "top1": bool(rows and rows[0][0].nature == t.nature and rows[0][0].sp == true_sp[sid]),
            "top4": any(h.nature == t.nature and h.sp == true_sp[sid] for h, _p in rows[:4]),
            "top1Speed": bool(top and top[1][5] == t_st[5]),
            "top1Bulk": bool(top and (top[1][0], top[1][2], top[1][4]) == (t_st[0], t_st[2], t_st[4])),
            "hyps": len(rows),
            # P(the true stat) per stat (`STAT_IDS` order) and whether the true SP is a
            # hypothesis at all (a read cannot reach a truth outside its support).
            "pStat": p_stat,
            "inSupport": any(h.nature == t.nature and h.sp == true_sp[sid] for h, _p in rows),
            "hpFixed": int(getattr(belief, "last_hp", {}).get(sid, 0)),
        }
    # P(theirs faster) on raw Speed stats, per (their active, our active) pair.
    foes = [m for m in pos.sides[seat.opp].active_pokemon() if m is not None and not m.fainted]
    ours = [m for m in pos.sides[seat.side].active_pokemon() if m is not None and not m.fainted]
    for f in foes:
        sid = identity(f)
        if sid not in truth:
            continue
        t = truth[sid]
        form = f.species if f.species in reg.species else sid
        t_spe = _stats(reg, form, t.nature, t.sp)[5]
        rows = rows_of.get(sid) or []
        for m in ours:
            mine = _stats(reg, m.species, m.nature, m.sp)[5]
            p = sum(pp * (1.0 if s > mine else 0.5 if s == mine else 0.0)
                    for s, pp in ((_stats(reg, form, h.nature, h.sp)[5], pp) for h, pp in rows))
            actual = 1.0 if t_spe > mine else 0.5 if t_spe == mine else 0.0
            row["pairs"].append({"p": p, "truth": actual})
    # The worlds the search reads: one with every active Pokemon's true SP?
    active = [identity(m) for m in foes]
    covered, mass = False, 0.0
    for weight, mapping in combos:
        ok = True
        for sid in active:
            b = seat.beliefs()[sid]
            s = mapping[sid].sampled if sid in mapping else (
                b.candidates[0].sampled if b.candidates else None)
            t = truth[sid]
            ok &= s is not None and s.nature == t.nature and all(
                int(s.sp.get(k, 0)) == int(t.sp.get(k, 0)) for k in STAT_IDS)
        if ok:
            covered, mass = True, mass + weight
    row.update(worldsSP=covered, worldsMassSP=mass, worlds=len(combos), mode=mode)
    return row


def replay_game_ots(game: dict[str, Any], belief: str, mode: str) -> dict[str, Any]:
    from pokeuraou import cts_belief, ctsmatch
    from pokeuraou.hidden import identity, seen_identities
    from pokeuraou.position import Position
    from pokeuraou.priors import SampledSet

    reg = _STATE["reg"]
    log = game["ctsLog"]
    sheets = [[SampledSet(**{**s, "moves": list(s["moves"])}) for s in side] for side in log["sheets"]]
    positions = [Position.from_json(p) for p in log["positions"]]
    rows: list[dict[str, Any]] = []
    for side in (0, 1):
        opp_sheet = sheets[1 - side]
        settings = ctsmatch.CtsSettings(prior=_STATE["prior"], ots=mode)
        seat = ctsmatch.CtsSeat(reg, side, opp_sheet, settings, sp_belief=belief)
        truth = {s.species: s for s in opp_sheet}
        brought = [opp_sheet[i].species for i in log["picks"][1 - side]]
        for ev in log["events"]:
            pos = positions[ev["pos"]]
            if ev["kind"] == "observe":
                seat.observe(pos, ctsmatch.seen_from_json(ev["seen"]))
                continue
            if ev["side"] != side:
                continue
            seat.seen = seen_identities(pos, seat.opp, seat.seen)
            started = time.perf_counter()
            beliefs = seat.beliefs()
            active = [identity(m) for m in pos.sides[seat.opp].active_pokemon()
                      if m is not None and not m.fainted]
            combos = cts_belief.set_combos(active, beliefs, max_worlds=settings.sheets, joint=None)
            ms = (time.perf_counter() - started) * 1000.0
            row = _score_ots(seat, pos, truth, brought, ms, combos, mode)
            row.update(pair=game["pair"], game=game["game"], side=side,
                       decision=len(seat.record["decisions"]))
            rows.append(row)
    return {"rows": rows, "audit": [], "pairs": []}


def summarise_ots(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    from pokeuraou.regulation import STAT_IDS

    def agg(sel: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not sel:
            return {"reads": 0}
        mons = [m for r in sel for m in r["mons"].values()]
        pairs = [p for r in sel for p in r["pairs"]]
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
        # Calibration of the predicted order: the confidence in the likelier order and how
        # far it held (a Speed tie in truth is half of either, as in the Brier score).
        cal = [((p["p"] if p["p"] >= 0.5 else 1.0 - p["p"]),
                p["truth"] if p["p"] >= 0.5 else 1.0 - p["truth"]) for p in pairs]
        return {
            "reads": len(sel), "mons": len(mons),
            "pSP": mean([m["pSP"] for m in mons]),
            "spLogLoss": mean([-math.log(max(m["pSP"], SP_FLOOR)) for m in mons]),
            "top1SP": mean([float(m["top1"]) for m in mons]),
            "top4SP": mean([float(m["top4"]) for m in mons]),
            "pSpeed": mean([m["pSpeed"] for m in mons]),
            "top1Speed": mean([float(m["top1Speed"]) for m in mons]),
            "top1Bulk": mean([float(m["top1Bulk"]) for m in mons]),
            "bulkErr": mean([m["bulkErr"] for m in mons]),
            "pNature": mean([m["pNature"] for m in mons]),
            "inSupport": mean([float(m.get("inSupport", True)) for m in mons]),
            **{f"p_{stat}": mean([m["pStat"][k] for m in mons if "pStat" in m])
               for k, stat in enumerate(STAT_IDS)},
            **{f"ll_{stat}": mean([-math.log(max(m["pStat"][k], SP_FLOOR)) for m in mons if "pStat" in m])
               for k, stat in enumerate(STAT_IDS)},
            "fasterPairs": len(pairs),
            "brierFaster": mean([(p["p"] - p["truth"]) ** 2 for p in pairs]),
            "eceFaster": _ece(cal),
            "worldsSP": mean([float(r["worldsSP"]) for r in sel]),
            "worldsMassSP": mean([r["worldsMassSP"] for r in sel]),
            "worlds": mean([r["worlds"] for r in sel]),
            "msMean": mean([r["ms"] for r in sel]),
            "msP90": sorted(r["ms"] for r in sel)[int(0.9 * (len(sel) - 1))],
        }

    out = {"all": agg(rows)}
    for name, lo, hi in TURN_BUCKETS:
        out[name] = agg([r for r in rows if lo <= r["turn"] <= hi])
    return out


def _table_ots(results: Sequence[dict[str, Any]]) -> str:
    cols = ("reads", "pSP", "spLogLoss", "top1SP", "top4SP", "pSpeed", "top1Speed", "top1Bulk",
            "bulkErr", "pNature", "inSupport", "p_hp", "ll_hp", "brierFaster", "eceFaster", "worldsSP",
            "worldsMassSP", "worlds", "msMean")
    lines = ["sp_belief | bucket | " + " | ".join(cols), "|".join(["---"] * (len(cols) + 2))]
    for res in results:
        for bucket in ("all", "t1", "t2-3", "t4+"):
            s = res["summary"][bucket]
            vals = [str(s.get(c)) if c == "reads" else f"{s.get(c, float('nan')):.4f}" for c in cols]
            lines.append(f"{res['belief']} | {bucket} | " + " | ".join(vals))
    return "\n".join(lines)


def _work(args: tuple[Any, ...]) -> dict[str, Any]:
    if args[0] == "ots":
        return replay_game_ots(*args[1:])
    return replay_game(*args[1:])


def _init(prior_spec: str, pool_name: str, spread_pools: Sequence[str] | None = None,
          data_dir: Path | None = None) -> None:
    _setup(prior_spec, pool_name, spread_pools, data_dir)


# ----------------------------------------------------------------------------- the summary


def _ece(pairs: Sequence[tuple[float, float]], bins: int = 10) -> float:
    """The expected calibration error of (confidence, hit) pairs over ``bins`` equal bins
    (a hit is 0..1: a CTS pair's bool, a hidden-SP pair's share of the order that held)."""
    if not pairs:
        return float("nan")
    gap = 0.0
    for k in range(bins):
        lo, hi = k / bins, (k + 1) / bins
        sel = [(c, h) for c, h in pairs if lo <= c < hi or (k == bins - 1 and c >= hi)]
        if sel:
            gap += abs(sum(c for c, _h in sel) - sum(float(h) for _c, h in sel))
    return gap / len(pairs)


def summarise(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def agg(sel: Sequence[dict[str, Any]]) -> dict[str, Any]:
        if not sel:
            return {"reads": 0}
        mons = [m for r in sel for m in r["mons"].values()]
        mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
        ll_ia = [-math.log(max(r["pJointIA"], JOINT_FLOOR)) for r in sel]
        ll_full = [-math.log(max(r["pJointFull"], JOINT_FLOOR)) for r in sel]
        return {
            "reads": len(sel),
            "pIA": mean([m["pIA"] for m in mons]),
            "pFull": mean([m["pFull"] for m in mons]),
            "top1IA": mean([float(m["top1IA"]) for m in mons]),
            "top1Full": mean([float(m["top1Full"]) for m in mons]),
            "monLogLossIA": mean([-math.log(max(m["pIA"], MON_FLOOR)) for m in mons]),
            "eceIA": _ece([(m["conf"], m["confHit"]) for m in mons]),
            "brierChoice": mean([(m["pChoice"] - float(m["isChoice"])) ** 2 for m in mons]),
            "jointLogLossIA": mean(ll_ia),
            "jointLogLossFull": mean(ll_full),
            "flooredIA": mean([float(r["pJointIA"] < JOINT_FLOOR) for r in sel]),
            "pJointIA": mean([r["pJointIA"] for r in sel]),
            "pJointFull": mean([r["pJointFull"] for r in sel]),
            "top4IA": mean([float(r["top4IA"]) for r in sel]),
            "top4Mass": mean([r["top4Mass"] for r in sel]),
            "worldsIA": mean([float(r["worldsIA"]) for r in sel]),
            "worldsMassIA": mean([r["worldsMassIA"] for r in sel]),
            "worldsFull": mean([float(r["worldsFull"]) for r in sel]),
            "worldsMassFull": mean([r["worldsMassFull"] for r in sel]),
            "worlds": mean([r["worlds"] for r in sel]),
            "worldsFullAB": mean([float(r["worldsFullAB"]) for r in sel if "worldsFullAB" in r]),
            "worldsMassFullAB": mean([r["worldsMassFullAB"] for r in sel if "worldsMassFullAB" in r]),
            "benchBranched": mean([r["benchBranched"] for r in sel if "benchBranched" in r]),
            "types": mean([r["types"] for r in sel if "types" in r]),
            "typesDistinct": mean([r["typesDistinct"] for r in sel if "typesDistinct" in r]),
            "msMean": mean([r["ms"] for r in sel]),
            "msP90": sorted(r["ms"] for r in sel)[int(0.9 * (len(sel) - 1))],
            "roles": summarise_roles(sel),
        }

    out = {"all": agg(rows)}
    for name, lo, hi in TURN_BUCKETS:
        out[name] = agg([r for r in rows if lo <= r["turn"] <= hi])
    names = sorted({n for r in rows for n in r.get("variants", {})})
    if names:
        out["variants"] = {}
        for bucket, lo, hi in (("all", 0, 10_000), *TURN_BUCKETS):
            sel = [r for r in rows if lo <= r["turn"] <= hi]
            out["variants"][bucket] = {"(own)": _cover_summary(sel)}
            for n in names:
                out["variants"][bucket][n] = _cover_summary(
                    [{**r["variants"][n], "mons": {sid: {**m, **r["variants"][n]["mons"][sid]}
                                                   for sid, m in r["mons"].items()}} for r in sel])
    return out


#: `world_cover`'s read-level numbers.
COVER_READ = ("worldsFull", "worldsMassFull", "worldsFullAB", "worldsMassFullAB", "worlds",
              "benchBranched", "types", "typesDistinct", "ms")
#: `world_cover`'s per-Pokemon numbers.
COVER_MON = ("inWorlds", "inWorldsKey", "inWorldsKeyNoSpeed", "branched")


def _cover_summary(sel: Sequence[dict[str, Any]]) -> dict[str, Any]:
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    out: dict[str, Any] = {"reads": len(sel)}
    for k in COVER_READ:
        out[k] = mean([float(r[k]) for r in sel if k in r])
    for role in ("active", "bench"):
        mons = [m for r in sel for m in r["mons"].values() if m.get("role") == role]
        out[f"{role}Mons"] = len(mons)
        for k in COVER_MON:
            out[f"{role}_{k}"] = mean([float(m[k]) for m in mons if k in m])
    return out


def _table_variants(results: Sequence[dict[str, Any]]) -> str:
    cols = ("reads", "worlds", "benchBranched", "types", "typesDistinct", "worldsFull", "worldsMassFull",
            "worldsFullAB", "worldsMassFullAB", "active_inWorlds", "bench_inWorlds", "bench_inWorldsKey",
            "bench_inWorldsKeyNoSpeed", "ms")
    lines = ["belief | bucket | variant | " + " | ".join(cols), "|".join(["---"] * (len(cols) + 3))]
    for res in results:
        got = res["summary"].get("variants") or {}
        for bucket, table in got.items():
            for name, s in table.items():
                vals = [str(s.get(c)) if c == "reads" else f"{s.get(c, float('nan')):.4f}" for c in cols]
                lines.append(f"{res['belief']} | {bucket} | {name} | " + " | ".join(vals))
    return "\n".join(lines)


def summarise_roles(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Per role (active, bench, fainted) of the Pokemon brought: how many, P(true full set)
    and its share of the read's total, the top-1 rates, how often a world holds the true set,
    and how often the likeliest set is wrong by each kind (`_wrong_kinds`)."""
    out: dict[str, Any] = {}
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    for role in ("active", "bench", "fainted"):
        mons = [m for r in rows for m in r["mons"].values() if m.get("role") == role]
        wrong = [m["wrong"] for m in mons if m.get("wrong") is not None]
        out[role] = {
            "mons": len(mons),
            "pFull": mean([m["pFull"] for m in mons]),
            "pIA": mean([m["pIA"] for m in mons]),
            "monLogLossFull": mean([-math.log(max(m["pFull"], MON_FLOOR)) for m in mons]),
            "top1IA": mean([float(m["top1IA"]) for m in mons]),
            "top1Full": mean([float(m["top1Full"]) for m in mons]),
            "inWorlds": mean([float(m["inWorlds"]) for m in mons]),
            "inWorldsKey": mean([float(m["inWorldsKey"]) for m in mons]),
            "inWorldsKeyNoSpeed": mean([float(m["inWorldsKeyNoSpeed"]) for m in mons]),
            "branched": mean([float(m["branched"]) for m in mons]),
            **{f"wrong_{k}": mean([float(w[k]) for w in wrong])
               for k in (*WRONG_KINDS, "anyKey", "anyKeyNoSpeed")},
        }
    # The read's full-set log-loss (per Pokemon, summed) split by role.
    total = {role: 0.0 for role in out}
    for r in rows:
        for m in r["mons"].values():
            if m.get("role") in total:
                total[m["role"]] += -math.log(max(m["pFull"], MON_FLOOR))
    whole = sum(total.values()) or 1.0
    for role in out:
        out[role]["lossShare"] = total[role] / whole
    return out


def _table_roles(results: Sequence[dict[str, Any]]) -> str:
    cols = ("mons", "pFull", "top1IA", "top1Full", "lossShare", "inWorlds", "inWorldsKey", "branched",
            "wrong_full", "wrong_anyKey", "wrong_mega", "wrong_keyItem", "wrong_entryAbility",
            "wrong_keyMove", "wrong_speed")
    lines = ["belief | bucket | role | " + " | ".join(cols), "|".join(["---"] * (len(cols) + 3))]
    for res in results:
        for bucket in ("all", "t1", "t2-3", "t4+"):
            roles = res["summary"][bucket].get("roles") or {}
            for role in ("active", "bench"):
                s = roles.get(role) or {}
                vals = [str(s.get(c)) if c == "mons" else f"{s.get(c, float('nan')):.4f}" for c in cols]
                lines.append(f"{res['belief']} | {bucket} | {role} | " + " | ".join(vals))
    return "\n".join(lines)


def summarise_audit(audits: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for a in audits:
        one = out.setdefault(a["rule"], {"fired": 0, "fp": 0, "examples": []})
        one["fired"] += 1
        if a["fp"]:
            one["fp"] += 1
            if len(one["examples"]) < 6:
                one["examples"].append(a)
    for one in out.values():
        one["fpRate"] = one["fp"] / one["fired"] if one["fired"] else 0.0
    return out


def summarise_pairs(pairs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    out = {}
    for choice in (True, False):
        sel = [p for p in pairs if p["choice"] == choice]
        rep = sum(1 for p in sel if p["repeated"])
        out["choice" if choice else "other"] = {"pairs": len(sel), "repeated": rep,
                                                "rate": rep / len(sel) if sel else None}
    o, c = out["other"]["rate"], out["choice"]["rate"]
    out["ratio"] = (c / o) if (o and c) else None
    return out


def run(games: Sequence[dict[str, Any]], belief: str, args: argparse.Namespace) -> dict[str, Any]:
    ots = getattr(args, "mode", "cts") == "ots"
    tasks = ([("ots", g, belief, args.ots_hidden) for g in games] if ots
             else [("cts", g, belief, bool(args.audit), bool(args.choice_pairs),
                    bool(getattr(args, "types", False)), tuple(getattr(args, "world_variants", None) or ()))
                   for g in games])
    started = time.perf_counter()
    data_dir = getattr(args, "data_dir", None)
    if args.jobs <= 1:
        _setup(args.prior, args.pool, args.spread_pools, data_dir)
        results = [_work(t) for t in tasks]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(args.jobs, initializer=_init,
                      initargs=(args.prior, args.pool, args.spread_pools, data_dir)) as pool:
            results = pool.map(_work, tasks, chunksize=1)
    rows = [r for res in results for r in res["rows"]]
    audits = [a for res in results for a in res["audit"]]
    pairs = [p for res in results for p in res["pairs"]]
    out = {"belief": belief, "prior": args.prior, "games": len(games),
           "seconds": round(time.perf_counter() - started, 1),
           "summary": summarise_ots(rows) if ots else summarise(rows)}
    if ots:
        out.update(mode="ots", otsHidden=args.ots_hidden, spreadPools=args.spread_pools)
    if args.audit:
        out["audit"] = summarise_audit(audits)
    if args.choice_pairs:
        out["choicePairs"] = summarise_pairs(pairs)
    out["_rows"] = rows
    return out


def _table(results: Sequence[dict[str, Any]]) -> str:
    cols = ("reads", "pIA", "pFull", "top1IA", "top1Full", "monLogLossIA", "jointLogLossIA",
            "jointLogLossFull", "flooredIA", "eceIA", "brierChoice", "top4IA", "top4Mass", "worldsIA",
            "worldsMassIA", "worldsFull", "worldsFullAB", "worldsMassFullAB", "worlds", "benchBranched",
            "types", "msMean")
    lines = ["belief | bucket | " + " | ".join(cols), "|".join(["---"] * (len(cols) + 2))]
    for res in results:
        for bucket in ("all", "t1", "t2-3", "t4+"):
            s = res["summary"][bucket]
            vals = [str(s.get(c)) if c == "reads" else f"{s.get(c, float('nan')):.4f}" for c in cols]
            lines.append(f"{res['belief']} | {bucket} | " + " | ".join(vals))
    return "\n".join(lines)


def _differences(one: Sequence[Any], two: Sequence[Any]) -> list[tuple[str, Any, Any]]:
    """Where two runs' rows differ (``ms`` aside): (path, first, second)."""
    out: list[tuple[str, Any, Any]] = []

    def walk(x: Any, y: Any, path: str) -> None:  # noqa: ANN401
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y), key=str):
                if k != "ms":
                    walk(x.get(k), y.get(k), f"{path}.{k}")
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for k, (a, b) in enumerate(zip(x, y, strict=True)):
                walk(a, b, f"{path}[{k}]")
        elif x != y and not (isinstance(x, float) and isinstance(y, float)
                             and math.isnan(x) and math.isnan(y)):
            out.append((path, x, y))

    walk(list(one), list(two), "rows")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    # The per-species posterior's last bits follow set iteration order (string hashing; so
    # since before v2): the workers hash alike, so a repeat run is the same to the bit.
    os.environ.setdefault("PYTHONHASHSEED", "0")
    games = read_games(args.logs, args.games)
    if not games:
        raise SystemExit(f"no ctslog lines under {args.logs}")
    if args.mode == "ots":
        from pokeuraou.ots_belief import sp_belief_config

        beliefs = args.belief or ["oracle", "evidence", "prior", "neutral"]
        for spec in beliefs:
            sp_belief_config(spec)  # refuses a spec it cannot read, before a game is replayed
        if args.audit or args.choice_pairs:
            raise SystemExit("--audit / --choice-pairs are --mode cts's")
    else:
        beliefs = args.belief or ["v1"]
    results = []
    if args.check_determinism:
        first = games[: min(len(games), args.games or 20)]
        one = run(first, beliefs[0], args)
        two = run(first, beliefs[0], args)
        differ = _differences(one["_rows"], two["_rows"])
        same = not differ
        print(f"determinism ({len(first)} games, {len(one['_rows'])} reads, {beliefs[0]}): "
              f"{'identical' if same else 'DIFFERENT'}", flush=True)
        for path, x, y in differ[:8]:
            print(f"  {path}: {x!r} != {y!r}")
        if not same:
            return 1
    rows_out = []
    for belief in beliefs:
        res = run(games, belief, args)
        rows_out += [{**r, "belief": belief} for r in res.pop("_rows")]
        results.append(res)
        print(f"{belief}: {res['games']} games in {res['seconds']} s", flush=True)
        if args.audit:
            for rule, a in res["audit"].items():
                print(f"  audit {rule}: fired {a['fired']}, false positives {a['fp']} ({a['fpRate']:.2%})")
        if args.choice_pairs:
            print(f"  choice pairs: {res['choicePairs']}")
    print(_table_ots(results) if args.mode == "ots"
          else "\n\n".join([_table(results), _table_roles(results), _table_variants(results)]))
    if args.out is not None:
        text = json.dumps({"prior": args.prior, "results": results}, indent=1) + "\n"
        args.out.write_bytes(text.encode("utf-8"))
    if args.rows is not None:
        args.rows.write_bytes("".join(json.dumps(r) + "\n" for r in rows_out).encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
