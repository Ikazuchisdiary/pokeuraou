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
                    help="a cts_belief spec (repeatable; default v1)")
    ap.add_argument("--games", type=int, default=None, help="replay only the first N games")
    ap.add_argument("--jobs", type=int, default=8, help="processes (default 8)")
    ap.add_argument("--audit", action="store_true", help="check every soft factor against the truth")
    ap.add_argument("--choice-pairs", action="store_true",
                    help="count same-move-next-turn pairs by whether the truth holds a Choice item")
    ap.add_argument("--check-determinism", action="store_true",
                    help="replay the first --games (20) games twice and compare every number")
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


def _setup(prior_spec: str, pool_name: str, spread_pools: Sequence[str] | None = None) -> None:
    from pokeuraou import ctsmatch
    from pokeuraou.damage import register_mega_stones
    from pokeuraou.pool import find_pool, load_pool

    pool = load_pool(find_pool(pool_name))
    reg = pool.reg
    register_mega_stones(reg)
    if prior_spec in ("heldout", "oracle"):
        prior, info = ctsmatch.load_prior(reg, pool_file=find_pool(pool_name), exclude=pool.teams,
                                          spread_pools=spread_pools)
    elif prior_spec == "shipped":
        prior, info = ctsmatch.load_prior(reg, pool_file=find_pool(pool_name), spread_pools=spread_pools)
    else:
        prior, info = ctsmatch.load_prior(reg, Path(prior_spec), pool_file=find_pool(pool_name),
                                          spread_pools=spread_pools)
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
    return row


def replay_game(game: dict[str, Any], belief: str, audit: bool, choice_pairs: bool) -> dict[str, Any]:
    from pokeuraou import cts_belief, ctsmatch
    from pokeuraou.hidden import identity, seen_identities
    from pokeuraou.position import Position
    from pokeuraou.priors import SampledSet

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
            beliefs = seat.beliefs()
            active = [identity(m) for m in pos.sides[seat.opp].active_pokemon()
                      if m is not None and not m.fainted]
            combos = cts_belief.set_combos(active, beliefs, max_worlds=settings.sheets, joint=seat.joint)
            ms = (time.perf_counter() - started) * 1000.0
            row = _score(seat, pos, truth, brought, ms, combos)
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


def _work(args: tuple[dict[str, Any], str, bool, bool]) -> dict[str, Any]:
    return replay_game(*args)


def _init(prior_spec: str, pool_name: str, spread_pools: Sequence[str] | None = None) -> None:
    _setup(prior_spec, pool_name, spread_pools)


# ----------------------------------------------------------------------------- the summary


def _ece(pairs: Sequence[tuple[float, bool]], bins: int = 10) -> float:
    """The expected calibration error of (confidence, hit) pairs over ``bins`` equal bins."""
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
            "msMean": mean([r["ms"] for r in sel]),
            "msP90": sorted(r["ms"] for r in sel)[int(0.9 * (len(sel) - 1))],
        }

    out = {"all": agg(rows)}
    for name, lo, hi in TURN_BUCKETS:
        out[name] = agg([r for r in rows if lo <= r["turn"] <= hi])
    return out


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
    tasks = [(g, belief, bool(args.audit), bool(args.choice_pairs)) for g in games]
    started = time.perf_counter()
    if args.jobs <= 1:
        _setup(args.prior, args.pool, args.spread_pools)
        results = [_work(t) for t in tasks]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(args.jobs, initializer=_init,
                      initargs=(args.prior, args.pool, args.spread_pools)) as pool:
            results = pool.map(_work, tasks, chunksize=1)
    rows = [r for res in results for r in res["rows"]]
    audits = [a for res in results for a in res["audit"]]
    pairs = [p for res in results for p in res["pairs"]]
    out = {"belief": belief, "prior": args.prior, "games": len(games),
           "seconds": round(time.perf_counter() - started, 1),
           "summary": summarise(rows)}
    if args.audit:
        out["audit"] = summarise_audit(audits)
    if args.choice_pairs:
        out["choicePairs"] = summarise_pairs(pairs)
    out["_rows"] = rows
    return out


def _table(results: Sequence[dict[str, Any]]) -> str:
    cols = ("reads", "pIA", "pFull", "top1IA", "top1Full", "monLogLossIA", "jointLogLossIA",
            "jointLogLossFull", "flooredIA", "eceIA", "brierChoice", "top4IA", "top4Mass", "worldsIA",
            "worldsMassIA", "worldsFull", "msMean")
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
    print(_table(results))
    if args.out is not None:
        text = json.dumps({"prior": args.prior, "results": results}, indent=1) + "\n"
        args.out.write_bytes(text.encode("utf-8"))
    if args.rows is not None:
        args.rows.write_bytes("".join(json.dumps(r) + "\n" for r in rows_out).encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
