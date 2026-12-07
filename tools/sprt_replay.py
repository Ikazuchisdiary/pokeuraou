"""Would a sequential test have stopped these matches -- when, and saying what?

IKA-89. Every match this project has judged by ran to a fixed count, usually 12,000
games. This replays a sequential probability ratio test (`pokeuraou.sprt`) over the pairs
each match actually played, in game-index order -- the order the queue hands games out and
the order a live test consumes them in -- and reports where it would have stopped, with
which answer, and whether that answer survives the fixed count's own interval.

One realised path is one draw of the stopping time, and a noisy one: the same effect can
stop a run at the 400th pair or the 2,000th. `--bootstrap` redraws the path from the
match's own pair distribution to say what a change of this size costs a sequential test in
general, not only what this run happened to cost. It answers a different question from
the replay, and the two are printed apart.

The reading of the records is `tools/paired_result.py`'s, field for field, so the fixed
count printed here is the number that tool reports -- which is the check that the pairs
are the right pairs.

    uv run python tools/sprt_replay.py data/matches/ika66-b-vs-a data/matches/ika73-d-vs-a
    uv run python tools/sprt_replay.py --bounds 0 10 --bounds 0 15 --bootstrap 1000 \\
        data/matches/ika66-*
    uv run python tools/sprt_replay.py --aivat --bootstrap 1000 --calibrate 1000 data/time/run

``--aivat`` (Phase 2-B) reads each record's AIVAT terms (a ``time_match --aivat`` run, or a
match whose records carry ``aivat``) and replays the normal GSPRT on the corrected pairs
(`sprt.llr_normal_path`, burn-in `sprt.AIVAT_BURN_IN`) beside the trinomial test on the raw
ones. It reports the variance ratios and the pair-clustered bias z-scores
(`sprt.aivat_statistics`); ``--bootstrap`` redraws the raw, the corrected and the recentred
corrected series (the corrected pairs moved to the raw mean: the corrected test's cost at the
raw effect); ``--calibrate`` moves the corrected pairs to the H0 and the H1 mean and counts the
paths that stop the wrong way (IKA-193 §3.3: the registered alpha and beta, 5% each, were 4.1-
5.7% at burn-in 30). Every normal path reads the same pairs' raw scores for the relative
variance floor (`sprt.AIVAT_REL_VAR_FLOOR`; a redraw keeps each pair's raw and corrected score
together); ``--rel-floor 0`` replays the unfloored test.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou import sprt  # noqa: E402


def fixed_count(scores: list[float]) -> tuple[float, float]:
    """The paired estimate `tools/paired_result.py` prints: mean and 1.96 standard errors."""
    n = len(scores)
    mean = sum(scores) / n
    var = sum((s - mean) ** 2 for s in scores) / max(n - 1, 1)
    return mean, 1.96 * math.sqrt(var / n)


def verdict(decision: str | None, lo: float, hi: float, elo0: float, elo1: float) -> str:
    """How the fixed count's interval reads the decision, in Elo.

    The test guards against two mistakes: passing a change worth `elo0` or less, and failing
    one worth `elo1` or more. The fixed count convicts a decision only when its whole
    interval says the mistake was made. Anything short of that is an answer the test was
    allowed to give -- including H0 on a change the interval puts above zero, which is the
    reading to watch: H0 says "not worth elo1", not "worth nothing".
    """
    if decision == "H1":
        if hi <= elo0:
            return f"CONTRADICTED: the fixed count puts it at most {elo0:+g}"
        return "agrees" if lo > elo0 else "allowed (the fixed count cannot exclude elo0)"
    if decision == "H0":
        if lo >= elo1:
            return f"CONTRADICTED: the fixed count puts it at least {elo1:+g}"
        if lo > elo0:
            return (
                f"allowed, but read it as 'not {elo1:+g}': the fixed count says it beats "
                f"{elo0:+g}"
            )
        return "agrees" if hi < elo1 else "allowed (the fixed count cannot exclude elo1)"
    return "undecided at the end of the run: the fixed count is the answer"


def bootstrap(
    counts: np.ndarray,
    elo0: float,
    elo1: float,
    *,
    alpha: float,
    beta: float,
    cap: int,
    runs: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Redraw `runs` paths of at most `cap` pairs from the run's own pair distribution."""
    stops, decisions = sprt.simulate(
        counts / counts.sum(), elo0, elo1, alpha=alpha, beta=beta, cap=cap, runs=runs, rng=rng
    )
    games = 2 * stops
    decided = games[decisions != 0]
    return {
        "h1": float((decisions == 1).mean()),
        "h0": float((decisions == -1).mean()),
        "undecided": float((decisions == 0).mean()),
        "mean_games": float(games.mean()),
        "median_games": float(np.median(decided)) if decided.size else float(2 * cap),
        "p90_games": float(np.percentile(games, 90)),
    }


def corrected_pairs(directory: Path) -> list[sprt.CorrectedPair]:
    """A run's complete corrected pairs in index order: a time match's lines
    (`timematch.corrected_pair_scores`), else a queued match's records
    (`sprt.PairTail` with ``aivat``)."""
    settings = directory / "settings.json"
    if settings.exists() and json.loads(settings.read_bytes()).get("tool") == "time_match":
        from pokeuraou import timematch

        lines = [json.loads(raw) for path in sorted(directory.glob("games-*worker*.jsonl"))
                 for raw in path.read_bytes().splitlines() if raw.strip()]
        pairs, _left = timematch.corrected_pair_scores(lines)
        return [pairs[i] for i in sorted(pairs)]
    tail = sprt.PairTail(directory, aivat=True)
    tail.poll()
    out = []
    for index, _score in tail.complete():
        got = tail.corrected(index)
        assert got is not None
        out.append(got)
    return out


def normal_stops(paths: np.ndarray, elo0: float, elo1: float, *, alpha: float, beta: float,
                 burn: int, raw: np.ndarray | None = None,
                 rel_floor: float = sprt.AIVAT_REL_VAR_FLOOR) -> tuple[np.ndarray, np.ndarray]:
    """Each row's first crossing of the normal GSPRT: (pairs used, +1 H1 / -1 H0 / 0).
    ``raw`` (the rows' raw pair scores) turns on the relative variance floor."""
    lower, upper = sprt.bounds(alpha, beta)
    llr = sprt.llr_normal_path(paths, elo0, elo1, burn, raw, rel_floor=rel_floor)
    crossed = (llr >= upper) | (llr <= lower)
    hit = crossed.any(axis=1)
    first = crossed.argmax(axis=1)
    stops = np.where(hit, first + 1, paths.shape[1])
    at = llr[np.arange(len(llr)), first]
    decisions = np.where(hit, np.where(at >= upper, 1, -1), 0)
    return stops, decisions


def resampled(x: np.ndarray, runs: int, cap: int, rng: np.random.Generator,
              block: int = 250, raw: np.ndarray | None = None,
              ) -> Iterator[tuple[np.ndarray, np.ndarray | None]]:
    """``runs`` paths of ``cap`` pairs drawn with replacement from ``x`` (and the same draws
    of ``raw``), a block of rows at a time (a generator, so a large calibration does not hold
    every path at once)."""
    for start in range(0, runs, block):
        rows = min(block, runs - start)
        draw = rng.integers(len(x), size=(rows, cap))
        yield x[draw], (None if raw is None else raw[draw])


def path_summary(x: np.ndarray, elo0: float, elo1: float, *, alpha: float, beta: float,
                 burn: int, runs: int, cap: int, rng: np.random.Generator,
                 raw: np.ndarray | None = None,
                 rel_floor: float = sprt.AIVAT_REL_VAR_FLOOR) -> dict[str, float]:
    """Redrawn paths of the normal GSPRT on ``x``: how often each answer, and how long."""
    stops_all, decisions_all = [], []
    for paths, raw_paths in resampled(x, runs, cap, rng, raw=raw):
        stops, decisions = normal_stops(paths, elo0, elo1, alpha=alpha, beta=beta, burn=burn,
                                        raw=raw_paths, rel_floor=rel_floor)
        stops_all.append(stops)
        decisions_all.append(decisions)
    stops = np.concatenate(stops_all)
    decisions = np.concatenate(decisions_all)
    decided = stops[decisions != 0]
    return {
        "h1": float((decisions == 1).mean()),
        "h0": float((decisions == -1).mean()),
        "undecided": float((decisions == 0).mean()),
        "median_pairs": float(np.median(decided)) if decided.size else float(cap),
        "mean_pairs": float(stops.mean()),
    }


def calibrate(x: np.ndarray, elo0: float, elo1: float, *, alpha: float, beta: float, burn: int,
              runs: int, cap: int, rng: np.random.Generator, raw: np.ndarray | None = None,
              rel_floor: float = sprt.AIVAT_REL_VAR_FLOOR) -> dict[str, float]:
    """IKA-193 §3.3: the corrected pairs moved to mean s0 (H0 true) and to mean s1 (H1
    true) and redrawn; H1 at s0 is the realised alpha, H0 at s1 the realised beta. The raw
    pairs ride along unshifted (only their variance is read)."""
    out: dict[str, float] = {}
    for label, elo, wrong in (("alpha", elo0, 1), ("beta", elo1, -1)):
        moved = x - x.mean() + sprt.expected_score(elo)
        decisions = np.concatenate([
            normal_stops(paths, elo0, elo1, alpha=alpha, beta=beta, burn=burn, raw=raw_paths,
                         rel_floor=rel_floor)[1]
            for paths, raw_paths in resampled(moved, runs, cap, rng, raw=raw)
        ])
        out[label] = float((decisions == wrong).mean())
        out[f"{label}Undecided"] = float((decisions == 0).mean())
    return out


def aivat_floor_line(stats: dict, rel_floor: float) -> str | None:
    """The relative variance floor's line, or None without a variance."""
    var_raw, var_cor = stats.get("varRaw"), stats.get("varCorrected")
    if var_raw is None or var_cor is None:
        return None
    eff = sprt.effective_aivat_variance(var_cor, var_raw, rel_floor=rel_floor)
    floored = sprt.aivat_variance_floored(var_cor, var_raw, rel_floor=rel_floor)
    stats["relVarFloor"] = rel_floor
    stats["varEff"] = eff
    stats["varFloored"] = floored
    return (f"  relative variance floor {rel_floor:g} x raw: "
            + (f"ENGAGED (corrected {var_cor:.3g} -> {eff:.3g})" if floored else "not engaged"))


def report_aivat(directory: Path, bounds_list: list[tuple[float, float]],
                 args: argparse.Namespace, rng: np.random.Generator) -> dict:
    pairs = corrected_pairs(directory)
    print(f"\n{directory} (AIVAT)")
    stats = sprt.aivat_statistics(pairs)
    n = stats["pairs"]
    if n < 2:
        print(f"  {n} complete corrected pair(s): nothing to replay")
        return stats
    fmt = lambda v: "-" if v is None else f"{v:+.2f}"  # noqa: E731
    print(
        f"  {n} pairs: raw {stats['rawElo']['elo']:+.1f} Elo [{stats['rawElo']['low']:+.1f}, "
        f"{stats['rawElo']['high']:+.1f}], corrected {stats['correctedElo']['elo']:+.1f} Elo "
        f"[{stats['correctedElo']['low']:+.1f}, {stats['correctedElo']['high']:+.1f}]"
    )
    # A ratio is None when the raw pairs have no variance, and 0 when the corrected ones
    # have none (an identical-conditions null on the count clock).
    num = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    ratio = stats["ratio"]
    effective = "-" if ratio is None else "inf" if ratio == 0 else f"{1 / ratio:.2f}"
    print(
        f"  variance ratio {num(ratio)} (pairs for the same interval x{num(ratio)}, "
        f"effective samples x{effective}); chance only {num(stats['ratioC'])}, "
        f"action only {num(stats['ratioA'])}, corr(C, A) "
        + ("-" if stats["corrCA"] is None else f"{stats['corrCA']:+.3f}")
    )
    print(f"  bias z (pair-clustered, side 0's units): C {fmt(stats['zC'])}, C resumed "
          f"{fmt(stats['zCResumed'])}, A0 {fmt(stats['zA0'])}, A1 {fmt(stats['zA1'])}")
    print("  coverage " + ", ".join(f"{k} {v}" for k, v in stats["coverage"].items() if v))
    floored = aivat_floor_line(stats, args.rel_floor)
    if floored:
        print(floored)
    raw = np.asarray([p.raw for p in pairs])
    cor = np.asarray([p.corrected for p in pairs])
    series = {"raw": raw, "corrected": cor, "recentred": cor - cor.mean() + raw.mean()}
    stats["replays"] = []
    for elo0, elo1 in bounds_list:
        label = f"SPRT({elo0:+g}, {elo1:+g})"
        lower, upper = sprt.bounds(args.alpha, args.beta)
        tri = sprt.replay(list(raw), elo0, elo1, alpha=args.alpha, beta=args.beta)
        stop = sprt.first_crossing(
            sprt.llr_normal_path(cor, elo0, elo1, args.burn, raw, rel_floor=args.rel_floor),
            lower, upper)
        print(f"  {label} trinomial on raw: {tri.decision or 'none'} at pair {tri.pairs} "
              f"(LLR {tri.llr:+.2f}); normal on corrected (burn-in {args.burn}): "
              f"{stop.decision or 'none'} at pair {stop.pairs} (LLR {stop.llr:+.2f})")
        row: dict = {"elo0": elo0, "elo1": elo1, "trinomial": tri.__dict__, "normal": stop.__dict__}
        if args.bootstrap:
            row["bootstrap"] = {}
            for name, x in series.items():
                got = path_summary(x, elo0, elo1, alpha=args.alpha, beta=args.beta,
                                   burn=args.burn, runs=args.bootstrap, cap=n, rng=rng,
                                   raw=raw, rel_floor=args.rel_floor)
                row["bootstrap"][name] = got
                print(f"    {name:9s} {args.bootstrap} redrawn paths of {n}: H1 {got['h1']:.1%}, "
                      f"H0 {got['h0']:.1%}, undecided {got['undecided']:.1%}; median stop "
                      f"{got['median_pairs']:.0f} pairs, mean {got['mean_pairs']:.0f}")
        if args.calibrate:
            got = calibrate(cor, elo0, elo1, alpha=args.alpha, beta=args.beta, burn=args.burn,
                            runs=args.calibrate, cap=args.calibrate_cap, rng=rng, raw=raw,
                            rel_floor=args.rel_floor)
            row["calibration"] = got
            print(f"    calibration ({args.calibrate} paths of {args.calibrate_cap}): alpha "
                  f"{got['alpha']:.1%} (undecided {got['alphaUndecided']:.1%}), beta "
                  f"{got['beta']:.1%} (undecided {got['betaUndecided']:.1%}); registered "
                  f"{args.alpha:.0%} / {args.beta:.0%}")
        stats["replays"].append(row)
    return stats


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", type=Path, nargs="+")
    ap.add_argument(
        "--bounds",
        nargs=2,
        type=float,
        action="append",
        metavar=("ELO0", "ELO1"),
        help="hypotheses in logistic Elo for the tested arm; repeatable. Default: the two "
        "IKA-89 registered, (0, +10) and (0, +15).",
    )
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--beta", type=float, default=0.05)
    ap.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="redraw this many paths per match and bound, capped at the match's own pair "
        "count: what a change of this size costs, rather than what this run cost",
    )
    ap.add_argument("--seed", type=int, default=89)
    ap.add_argument("--aivat", action="store_true",
                    help="replay the normal GSPRT on the AIVAT-corrected pairs (the records' "
                    "`aivat` blocks) beside the trinomial test, with the variance ratios and "
                    "bias z-scores")
    ap.add_argument("--burn", type=int, default=sprt.AIVAT_BURN_IN,
                    help="with --aivat: the normal test's burn-in (default: the registered %(default)s)")
    ap.add_argument("--calibrate", type=int, default=0,
                    help="with --aivat: redraw this many paths at the H0 and the H1 mean and "
                    "count the wrong-way stops (realised alpha and beta)")
    ap.add_argument("--rel-floor", type=float, default=sprt.AIVAT_REL_VAR_FLOOR,
                    help="with --aivat: the normal test's variance is at least this share of "
                    "the raw pairs' (default: the registered %(default)s; 0 replays the "
                    "unfloored test)")
    ap.add_argument("--calibrate-cap", type=int, default=5000,
                    help="pairs a calibration path may run (default %(default)s, IKA-193's)")
    ap.add_argument("--json", type=Path, default=None,
                    help="with --aivat: also write the reports to this file")
    args = ap.parse_args(argv)
    if not (0.0 <= args.rel_floor < 1.0):
        ap.error(f"--rel-floor must be in [0, 1), got {args.rel_floor}")
    pairs_of_bounds = [tuple(b) for b in (args.bounds or [(0.0, 10.0), (0.0, 15.0)])]
    rng = np.random.default_rng(args.seed)
    if args.aivat:
        reports = {str(d): report_aivat(d, pairs_of_bounds, args, rng) for d in args.dirs}
        if args.json is not None:
            args.json.write_bytes((json.dumps(reports, indent=1, default=float) + "\n").encode())
        return

    summary: list[tuple[str, int, list[tuple[sprt.Stop, dict[str, float] | None]]]] = []
    for directory in args.dirs:
        tail = sprt.PairTail(directory)
        tail.poll()
        complete = tail.complete()
        print(f"\n{directory}")
        singles = sum(1 for seats in tail.seats.values() if len(seats) == 1)
        print(
            f"  {tail.records} records, {len(complete)} complete pairs"
            + (f", {singles} games waiting for their partner" if singles else "")
            + (f", {tail.unindexed} without a gameIndex (not pairable)" if tail.unindexed else "")
            + (f", {tail.ties} ties" if tail.ties else "")
        )
        if not complete:
            continue
        scores = [score for _index, score in complete]
        mean, half = fixed_count(scores)
        elo, lo, hi = (
            sprt.elo_of(mean),
            sprt.elo_of(max(mean - half, 1e-6)),
            sprt.elo_of(min(mean + half, 1 - 1e-6)),
        )
        split = sum(1 for s in scores if s == 0.5) / len(scores)
        print(
            f"  fixed count ({2 * len(scores)} games): tested arm {mean:.2%} +-{half:.2%} "
            f"paired, Elo {elo:+.1f} [{lo:+.1f}, {hi:+.1f}]; {split:.0%} of pairs split"
        )
        counts = np.bincount([sprt.slot(s) for s in scores], minlength=3).astype(np.float64)
        rows: list[tuple[sprt.Stop, dict[str, float] | None]] = []
        for elo0, elo1 in pairs_of_bounds:
            stop = sprt.replay(scores, elo0, elo1, alpha=args.alpha, beta=args.beta)
            label = f"SPRT({elo0:+g}, {elo1:+g})"
            if stop.decision is None:
                print(f"  {label}  no decision in {stop.pairs} pairs (LLR {stop.llr:+.2f})")
            else:
                print(
                    f"  {label}  {stop.decision} at pair {stop.pairs} = {2 * stop.pairs:,} games "
                    f"({stop.pairs / len(scores):.1%} of the run), LLR {stop.llr:+.2f}"
                )
            print(f"  {'':{len(label)}}  {verdict(stop.decision, lo, hi, elo0, elo1)}")
            boot = None
            if args.bootstrap:
                boot = bootstrap(
                    counts, elo0, elo1, alpha=args.alpha, beta=args.beta,
                    cap=len(scores), runs=args.bootstrap, rng=rng,
                )
                print(
                    f"  {'':{len(label)}}  a change this size, {args.bootstrap} redrawn runs: "
                    f"H1 {boot['h1']:.1%}, H0 {boot['h0']:.1%}, undecided at "
                    f"{2 * len(scores):,} games {boot['undecided']:.1%}; median "
                    f"{boot['median_games']:,.0f} games, 90% within {boot['p90_games']:,.0f}, "
                    f"mean {boot['mean_games']:,.0f}"
                )
            rows.append((stop, boot))
        summary.append((directory.name, 2 * len(scores), rows))

    if len(summary) < 2:
        return
    print("\nsummary, games played against games a registered test would have needed")
    header = f"  {'match':<34} {'fixed':>7}"
    for elo0, elo1 in pairs_of_bounds:
        header += f"   {f'({elo0:+g},{elo1:+g}) replay':>20}"
        if args.bootstrap:
            header += f" {'expected':>9}"
    print(header)
    totals = [0.0] * (1 + 2 * len(pairs_of_bounds))
    for name, games, rows in summary:
        line = f"  {name:<34} {games:>7,}"
        totals[0] += games
        for column, (stop, boot) in enumerate(rows):
            used = 2 * stop.pairs
            totals[1 + 2 * column] += used
            line += f"   {(stop.decision or '--') + f' {used:,}':>20}"
            if boot is not None:
                totals[2 + 2 * column] += boot["mean_games"]
                line += f" {boot['mean_games']:>9,.0f}"
        print(line)
    line = f"  {'total':<34} {totals[0]:>7,.0f}"
    for column in range(len(pairs_of_bounds)):
        used = totals[1 + 2 * column]
        line += f"   {f'{used:,.0f} ({totals[0] / used:.1f}x fewer)':>20}"
        if args.bootstrap:
            expected = totals[2 + 2 * column]
            line += f" {expected:>9,.0f}"
    print(line)


if __name__ == "__main__":
    main()
