"""Writes a pair manifest: K pairs of a wide pool, every team evenly covered.

Generation presolves one selection game per pair of the pool it draws from, and a pool of N
teams has N(N+1)/2 of them (7,260 at 120 teams; 8,002,000 at 4,000). A manifest names K of
them instead. Presolve only those pairs, then run generation over the same list:

    uv run python tools/sample_pairs.py --pool limitless-2000-sp2 --pairs 8000 --seed 1 \\
        --out data/pairs/limitless-2000-sp2-8000-s1.json
    uv run python tools/generate_queue.py ... --pool limitless-2000-sp2 \\
        --selection-content-store data/selection-content -- \\
        --pair-list data/pairs/limitless-2000-sp2-8000-s1.json

(`--pair-list` is `tools/selfplay.py`'s flag, passed through generate_queue's tail.) A presolve
splits the same file by stride, `pair_sample.load_pairs_for_pool(path, pool)[index::count]`.

The pairs are chosen so that every team appears in 2K/N of them, give or take one
(`pokeuraou.pair_sample`); the coverage is printed so a thin spot shows before the presolve.
The manifest records the pool's sha256, so it cannot be used with another pool file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokeuraou.pair_sample import (
    coverage,
    natural_mirror_fraction,
    sample_pairs,
    write_manifest,
)
from pokeuraou.pool import find_pool


def _pool_identity(name: str) -> tuple[str, str, int, Path]:
    """(id, sha256, team count, path) read off the pool file without checking its teams: a wide
    pool's validation takes minutes and the manifest needs only these three."""
    path = find_pool(name)
    raw = path.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    return str(data.get("id", path.stem)), hashlib.sha256(raw).hexdigest(), len(data["teams"]), path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pool", help="a data/pool/<id>.json (or a path): the pool the pairs are of")
    ap.add_argument("--teams", type=int, default=None,
                    help="instead of --pool: the number of teams. The manifest then names no "
                    "pool file, so only its size is checked when it is used")
    ap.add_argument("--pairs", type=int, required=True, metavar="K",
                    help="how many pairs to list (fewer if the pool has no more)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--mirror-fraction", type=float, default=None,
                    help="share of the pairs that are mirrors (a team against itself). Default: "
                    "what a uniform draw over every pair gives, 2/(N+1); 0 for none")
    ap.add_argument("--weights", type=Path, default=None,
                    help="a JSON list of one positive number per team: a team is covered in "
                    "proportion to it. Default: every team alike")
    ap.add_argument("--out", type=Path, default=None,
                    help="the manifest to write. Default: data/pool/<pool>-pairs<K>-s<seed>.json")
    args = ap.parse_args()

    if (args.pool is None) == (args.teams is None):
        ap.error("give exactly one of --pool and --teams")
    path: Path | None = None
    if args.pool is not None:
        pool_id, sha, n, path = _pool_identity(args.pool)
        print(f"pool {pool_id}: {n} teams, sha256 {sha[:12]} ({path.name})", file=sys.stderr)
    else:
        pool_id, sha, n = None, None, args.teams
    weights = None
    if args.weights is not None:
        weights = json.loads(args.weights.read_bytes().decode("utf-8"))
    try:
        pairs = sample_pairs(n, args.pairs, args.seed, mirror_fraction=args.mirror_fraction,
                             weights=weights)
    except ValueError as problem:
        ap.error(str(problem))
    out = args.out or (path.parent / f"{pool_id}-pairs{args.pairs}-s{args.seed}.json"
                       if path is not None else Path(f"pairs-{n}-{args.pairs}-s{args.seed}.json"))
    write_manifest(out, pairs, teams=n, pool_id=pool_id, pool_sha256=sha, seed=args.seed,
                   target=args.pairs, mirror_fraction=args.mirror_fraction)

    stats = coverage(pairs, n)
    total = n * (n + 1) // 2
    fraction = natural_mirror_fraction(n) if args.mirror_fraction is None else args.mirror_fraction
    print(f"wrote {len(pairs)} of {total} pairs -> {out}")
    print(f"  asked {args.pairs}, seed {args.seed}, mirror share {fraction:.4f} "
          f"({stats['mirrors']} mirrors), {stats['unique']} unique")
    print(f"  pairs per team: min {stats['degreeMin']}, median {stats['degreeMedian']}, "
          f"max {stats['degreeMax']}; teams in no pair: {stats['uncovered']}")


if __name__ == "__main__":
    main()
