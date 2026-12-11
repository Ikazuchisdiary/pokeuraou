"""Audit the CTS speed and damage evidence of logged games against the true sheets.

A ``time_match --cts --cts-log`` run keeps, per game, every stretch both seats observed and
both true sheets. This tool rebuilds each seat's record from them (`ctsmatch.CtsSeat`), reads
the evidence out of it under one or more readings (`cts_likelihood.extract_match_evidence`:
``legacy``, ``guard``, ``midturn``) and scores every observation used against the opposing
Pokemon's true set with the Rust engine. A used observation the true set cannot have
produced (likelihood 0) is **false evidence**: the belief floors it, so it speaks against the
truth. The target is none.

Per reading it reports the observations used per game (speed, damage), every reason an
observation was skipped (per game), the true-set check (ok / zero / unread) and the zero
cases with their turn's timeline, and the milliseconds the extraction took.

The records are built with ``--belief`` (default ``v2+noevid``: its guesses fill in the other
side's Pokemon of the record's positions and nothing of the evidence is read while building,
which is the slow part; the truth is scored on its own set whatever the belief guessed).

    uv run python tools/cts_likelihood_audit.py --logs C:/tmp/run --games 20
    uv run python tools/cts_likelihood_audit.py --logs C:/tmp/run --games 200 \\
        --mode legacy --mode guard --mode midturn --out audit.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

#: Zero cases kept per reading in the output (all are counted).
EXAMPLES = 40

_STATE: dict[str, Any] = {}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--logs", type=Path, nargs="+", required=True,
                    help="time_match --cts-log run directories (their ctslog-worker*.jsonl) or files")
    ap.add_argument("--games", type=int, default=20, help="audit the first N games (default 20)")
    ap.add_argument("--mode", action="append", default=None,
                    help="an evidence reading: legacy, guard or midturn (repeatable; default all three)")
    ap.add_argument("--prior", default="heldout",
                    help="heldout (default), shipped or a --cts-prior path (`tools/belief_replay.py`)")
    ap.add_argument("--pool", default="regmd-eval", help="the pool the games were drawn from")
    ap.add_argument("--belief", default="v2+noevid",
                    help="the belief that builds the records (default v2+noevid)")
    ap.add_argument("--jobs", type=int, default=8, help="processes (default 8)")
    ap.add_argument("--out", type=Path, default=None, help="write the summary JSON here")
    return ap.parse_args(argv)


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


def _setup(prior_spec: str, pool_name: str) -> None:
    from pokeuraou import ctsmatch
    from pokeuraou.damage import register_mega_stones
    from pokeuraou.pool import find_pool, load_pool

    pool = load_pool(find_pool(pool_name))
    reg = pool.reg
    register_mega_stones(reg)
    if prior_spec == "heldout":
        prior, _info = ctsmatch.load_prior(reg, pool_file=find_pool(pool_name), exclude=pool.teams)
    elif prior_spec == "shipped":
        prior, _info = ctsmatch.load_prior(reg, pool_file=find_pool(pool_name))
    else:
        prior, _info = ctsmatch.load_prior(reg, Path(prior_spec), pool_file=find_pool(pool_name))
    _STATE.update(reg=reg, prior=prior, node=None)


def _timeline_rows(decision: dict[str, Any]) -> list[Any]:
    """A turn's timeline, compact: (kind, side, actor, move, [effects])."""
    rows = []
    for n in decision.get("timeline") or []:
        effects = n.get("effects") or ([] if n.get("kind") == "action" else [n])
        rows.append([n.get("kind"), n.get("side"), n.get("actor"), n.get("move"), [
            [e.get("kind"), e.get("side"), e.get("target"),
             e.get("changes") or e.get("ability") or e.get("item") or e.get("status")
             or e.get("hp") or e.get("hpPercent") or e.get("effect")]
            for e in effects]])
    return rows


def audit_game(args: tuple[dict[str, Any], list[str], str]) -> dict[str, Any]:
    """One game's counts per reading (both seats)."""
    import numpy as np

    from pokeuraou import cts_likelihood as cl
    from pokeuraou import ctsmatch
    from pokeuraou.engine_client import require_node
    from pokeuraou.position import Position
    from pokeuraou.priors import SampledSet
    from pokeuraou.rankedentry import JointCandidate
    from pokeuraou.regulation import STAT_IDS

    game, modes, belief = args
    reg, prior = _STATE["reg"], _STATE["prior"]
    if _STATE["node"] is None:
        _STATE["node"] = require_node(reg)
    node = _STATE["node"]
    log = game["ctsLog"]
    sheets = [[SampledSet(**{**s, "moves": list(s["moves"])}) for s in side] for side in log["sheets"]]
    positions = [Position.from_json(p) for p in log["positions"]]
    out: dict[str, Any] = {m: {"used": Counter(), "skips": Counter(), "truth": Counter(),
                               "zeros": [], "unread": [], "ms": 0.0} for m in modes}
    for side in (0, 1):
        opp = sheets[1 - side]
        truth = {s.species: s for s in opp}
        seat = ctsmatch.CtsSeat(reg, side, opp, ctsmatch.CtsSettings(prior=prior), belief=belief, node=node)
        for ev in log["events"]:
            if ev["kind"] == "observe":
                seat.observe(positions[ev["pos"]], ctsmatch.seen_from_json(ev["seen"]))
        record = seat.record
        decisions = record["decisions"]
        for mode in modes:
            acc = out[mode]
            began = time.perf_counter()
            evidence, skipped = cl.extract_match_evidence(record, reg, len(decisions), mode=mode)
            acc["ms"] += (time.perf_counter() - began) * 1000.0
            for s in skipped:
                acc["skips"][f"{s['kind']}|{s['reason']}"] += 1
            for sid, obs in evidence.items():
                acc["used"]["speed"] += sum(1 for o in obs if o.kind == "speed")
                acc["used"]["damage"] += sum(1 for o in obs if o.kind == "damage")
                t = truth.get(sid)
                if t is None or not obs:
                    continue
                cand = JointCandidate(t.item or None, t.ability, t.nature,
                                      tuple(int(t.sp.get(k, 0)) for k in STAT_IDS), "truth", 1.0,
                                      eval_ability=t.ability)
                scored = cl.score(reg, obs, [cand], node=node)
                for k, o in enumerate(obs):
                    v = scored.raw[k, 0]
                    if np.isnan(v):
                        acc["truth"][f"{o.kind}|unread"] += 1
                        acc["unread"].append({
                            "pair": game["pair"], "game": game["game"], "side": side,
                            "label": o.label, "error": scored.errors[k],
                        })
                    elif v <= 0.0:
                        acc["truth"][f"{o.kind}|zero"] += 1
                        acc["zeros"].append({
                            "pair": game["pair"], "game": game["game"], "side": side,
                            "label": o.label, "move": getattr(o, "move", None),
                            "truth": [t.item, t.ability, t.nature, dict(t.sp)],
                            "timeline": _timeline_rows(decisions[o.turn]),
                        })
                    else:
                        acc["truth"][f"{o.kind}|ok"] += 1
    return out


def summarise(per_game: list[dict[str, Any]], modes: list[str]) -> dict[str, Any]:
    n = len(per_game)
    out: dict[str, Any] = {"games": n, "modes": {}}
    for mode in modes:
        used: Counter[str] = Counter()
        skips: Counter[str] = Counter()
        truth: Counter[str] = Counter()
        zeros: list[dict[str, Any]] = []
        unread: list[dict[str, Any]] = []
        ms = 0.0
        for g in per_game:
            acc = g[mode]
            used.update(acc["used"])
            skips.update(acc["skips"])
            truth.update(acc["truth"])
            zeros += acc["zeros"]
            unread += acc["unread"]
            ms += acc["ms"]
        out["modes"][mode] = {
            "usedPerGame": {k: round(v / max(1, n), 2) for k, v in sorted(used.items())},
            "used": dict(sorted(used.items())),
            "falseZero": sum(v for k, v in truth.items() if k.endswith("|zero")),
            "truthCheck": dict(sorted(truth.items())),
            "skipsPerGame": {k: round(v / max(1, n), 2) for k, v in skips.most_common()},
            "extractMsPerGame": round(ms / max(1, n), 2),
            "zeroExamples": zeros[:EXAMPLES],
            "unreadExamples": unread[:EXAMPLES],
        }
    return out


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    modes = args.mode or ["legacy", "guard", "midturn"]
    from pokeuraou.cts_likelihood import EVIDENCE_READINGS

    for m in modes:
        if m not in EVIDENCE_READINGS:
            raise SystemExit(f"--mode {m}: one of {EVIDENCE_READINGS}")
    os.environ.setdefault("PYTHONHASHSEED", "0")
    games = read_games(args.logs, args.games)
    started = time.perf_counter()
    work = [(g, modes, args.belief) for g in games]
    if args.jobs <= 1:
        _setup(args.prior, args.pool)
        per_game = [audit_game(w) for w in work]
    else:
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(args.jobs, initializer=_setup, initargs=(args.prior, args.pool)) as pool:
            per_game = pool.map(audit_game, work, chunksize=1)
    result = summarise(per_game, modes)
    result["seconds"] = round(time.perf_counter() - started, 1)
    text = json.dumps(result, indent=1, ensure_ascii=False) + "\n"
    if args.out is not None:
        args.out.write_bytes(text.encode("utf-8"))
    brief = {m: {k: v for k, v in r.items() if k != "zeroExamples"} for m, r in result["modes"].items()}
    print(json.dumps({"games": result["games"], "seconds": result["seconds"], "modes": brief},
                     indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
