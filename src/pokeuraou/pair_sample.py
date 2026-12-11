"""A sampled set of pool pairs, for pools too wide to presolve every pair.

Generation draws a game's two teams as one unordered pair of ``n(n+1)/2`` (`pool.draw_pair`)
and solves that pair's selection game once. At 120 teams that is 7,260 pairs (about 65 minutes
of presolve); at 1,000 teams it is 500,500 and at 4,000 it is 8,002,000, so every run was held
to the same 120 teams. A *pair manifest* names ``K`` pairs instead: ``tools/sample_pairs.py``
writes it, a presolve solves only those pairs, and ``tools/selfplay.py --pair-list`` draws its
games from them alone -- so every game meets a pair that is already in the store.

**Balanced coverage.** The pairs are chosen greedily: the team with the fewest listed pairs
(per unit of its weight) is joined to the next-fewest team it is not yet joined to, ties broken
by a seeded draw. Every team therefore appears in ``2K / n`` pairs, give or take one (with
``weights``: in proportion to its weight), instead of a random draw's Poisson spread, which
leaves some teams in no pair at all when ``2K / n`` is about 4. A mirror (a team against
itself) counts as one pair for its team.

**Mirrors.** ``mirror_fraction`` of the K pairs are mirrors (default: the share a uniform draw
over every pair would give, ``2 / (n + 1)``). They go to teams chosen at random (by weight), at
most one each, and those teams start with one pair already counted.

**Deterministic.** The same ``(n, k, seed, mirror_fraction, weights)`` gives the same pairs, in
sorted order, with ``a <= b`` in each.

**The manifest file** is one JSON object (format ``pokeuraou-pair-manifest``) that records the
pool's sha256 and size next to the pairs. A pair is two *positions* in the pool file, so a pool
with another sha256 is another mapping and `check_manifest_for_pool` stops on it.
"""

from __future__ import annotations

import heapq
import json
import math
import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .atomicfile import write_bytes_atomic

FORMAT = "pokeuraou-pair-manifest"
VERSION = 1


class PairManifestError(ValueError):
    """A manifest that cannot be used: malformed, out of range, repeating, or another pool's."""


def natural_mirror_fraction(n: int) -> float:
    """The mirrors' share of a uniform draw over every pair: ``n / (n(n+1)/2) = 2 / (n + 1)``."""
    return 2.0 / (n + 1)


def sample_pairs(
    n: int,
    k: int,
    seed: int,
    *,
    mirror_fraction: float | None = None,
    weights: Sequence[float] | None = None,
) -> list[tuple[int, int]]:
    """Up to ``k`` distinct unordered pairs ``(a, b)``, ``0 <= a <= b < n``, covering every team
    evenly (or in proportion to ``weights``); sorted.

    ``mirror_fraction`` is the share of the ``k`` that are mirrors ``(a, a)`` (default
    `natural_mirror_fraction`; 0 for none). Fewer than ``k`` pairs come back only when the pool
    has no more of the kind asked for: ``n(n-1)/2`` pairs of two teams, and at most ``n`` mirrors.
    """
    if n < 1:
        raise ValueError(f"a pool has at least one team, not {n}")
    if k < 1:
        raise ValueError(f"k must be positive, not {k}")
    fraction = natural_mirror_fraction(n) if mirror_fraction is None else mirror_fraction
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"mirror_fraction is a share in [0, 1], not {fraction}")
    w = _weights(n, weights)
    rng = random.Random(seed)

    mirrors = min(n, k, round(fraction * k))
    # Efraimidis-Spirakis: the m smallest -log(u) / w are a weighted draw without replacement.
    order = sorted(range(n), key=lambda t: (-math.log(1.0 - rng.random()) / w[t], t))
    mirror_teams = sorted(order[:mirrors])

    degree = [0] * n
    for team in mirror_teams:
        degree[team] = 1
    edges = _balanced_edges(n, min(k - mirrors, n * (n - 1) // 2), degree, w, rng)
    return sorted([(t, t) for t in mirror_teams] + edges)


def _weights(n: int, weights: Sequence[float] | None) -> list[float]:
    if weights is None:
        return [1.0] * n
    w = [float(x) for x in weights]
    if len(w) != n:
        raise ValueError(f"{len(w)} weights for {n} teams")
    if not all(math.isfinite(x) and x > 0.0 for x in w):
        raise ValueError("every weight must be positive and finite")
    return w


def _balanced_edges(
    n: int, want: int, degree: list[int], w: list[float], rng: random.Random
) -> list[tuple[int, int]]:
    """``want`` distinct two-team pairs: grown greedily, then rebalanced.

    Growth joins the least-covered team (degree / weight) to the least-covered team it has no
    pair with yet; every team has one live heap entry. That leaves a few teams two short of
    their neighbours when the last teams left are already joined to each other, so
    `_rebalance` moves one pair at a time from an over-covered team to an under-covered one."""
    edges: set[tuple[int, int]] = set()
    if want <= 0:
        return []
    neighbours: list[set[int]] = [set() for _ in range(n)]
    heap = [(degree[t] / w[t], rng.random(), t) for t in range(n)]
    heapq.heapify(heap)
    while len(edges) < want and heap:
        _, _, u = heapq.heappop(heap)
        held: list[tuple[float, float, int]] = []
        partner = None
        while heap:
            item = heapq.heappop(heap)
            if item[2] in neighbours[u]:
                held.append(item)
            else:
                partner = item[2]
                break
        for item in held:
            heapq.heappush(heap, item)
        if partner is None:
            continue  # u is joined to every team still live: it is full
        v = partner
        edges.add((min(u, v), max(u, v)))
        neighbours[u].add(v)
        neighbours[v].add(u)
        degree[u] += 1
        degree[v] += 1
        for t in (u, v):
            heapq.heappush(heap, (degree[t] / w[t], rng.random(), t))
    _rebalance(n, edges, neighbours, degree, w, rng)
    return sorted(edges)


#: How many under-covered teams `_rebalance` tries against one over-covered team.
_REBALANCE_TRIES = 64


def _rebalance(  # noqa: PLR0913 - the graph and its coverage
    n: int,
    edges: set[tuple[int, int]],
    neighbours: list[set[int]],
    degree: list[int],
    w: list[float],
    rng: random.Random,
) -> None:
    """Replaces a pair ``(x, z)`` of the most-covered team ``x`` by ``(y, z)`` of the
    least-covered ``y`` (a ``z`` that ``y`` has no pair with) while that lowers
    ``sum(degree**2 / weight)`` -- so it ends. Pairs and the count of pairs stay as they were."""
    moved = True
    while moved:
        moved = False
        order = sorted(range(n), key=lambda t: (degree[t] / w[t], t))
        hi = n - 1
        while hi > 0:
            x = order[hi]
            for lo in range(min(_REBALANCE_TRIES, hi)):
                y = order[lo]
                if degree[x] / w[x] - degree[y] / w[y] <= (1.0 / w[x] + 1.0 / w[y]) / 2.0:
                    break  # no under-covered team is far enough below x
                candidates = sorted(
                    z for z in neighbours[x] if z != y and z not in neighbours[y]
                )
                if not candidates:
                    continue
                z = candidates[int(rng.random() * len(candidates))]
                edges.discard((min(x, z), max(x, z)))
                edges.add((min(y, z), max(y, z)))
                neighbours[x].discard(z)
                neighbours[z].discard(x)
                neighbours[y].add(z)
                neighbours[z].add(y)
                degree[x] -= 1
                degree[y] += 1
                moved = True
                break
            hi -= 1


def coverage(pairs: Sequence[tuple[int, int]], n: int) -> dict[str, Any]:
    """How the pairs cover ``n`` teams: per-team pair counts (a mirror counts once for its team),
    the mirrors and the repeats."""
    degree = [0] * n
    for a, b in pairs:
        degree[a] += 1
        if a != b:
            degree[b] += 1
    unique = len({(min(a, b), max(a, b)) for a, b in pairs})
    return {
        "teams": n,
        "pairs": len(pairs),
        "unique": unique,
        "mirrors": sum(1 for a, b in pairs if a == b),
        "degreeMin": min(degree) if degree else 0,
        "degreeMedian": statistics.median(degree) if degree else 0,
        "degreeMax": max(degree) if degree else 0,
        "uncovered": sum(1 for d in degree if d == 0),
    }


@dataclass(frozen=True)
class PairManifest:
    """The pairs of a manifest file, as positions in the pool it was written for."""

    pairs: tuple[tuple[int, int], ...]
    teams: int
    pool_id: str | None = None
    pool_sha256: str | None = None
    seed: int | None = None
    target: int | None = None
    mirror_fraction: float | None = None


def write_manifest(
    path: Path | str,
    pairs: Sequence[tuple[int, int]],
    *,
    teams: int,
    pool_id: str | None = None,
    pool_sha256: str | None = None,
    seed: int | None = None,
    target: int | None = None,
    mirror_fraction: float | None = None,
) -> None:
    """Writes the manifest (LF, compact), after the same checks `load_manifest` makes."""
    clean = _validated(pairs, teams, where="the pairs given")
    payload = {
        "format": FORMAT,
        "version": VERSION,
        "pool": pool_id,
        "poolSha256": pool_sha256,
        "teams": teams,
        "seed": seed,
        "target": target,
        "mirrorFraction": mirror_fraction,
        "count": len(clean),
        "mirrors": sum(1 for a, b in clean if a == b),
        "pairs": [[a, b] for a, b in clean],
    }
    write_bytes_atomic(
        Path(path), (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    )


def load_manifest(path: Path | str) -> PairManifest:
    """Reads a manifest and checks it on its own terms (format, count, ranges, repeats)."""
    path = Path(path)
    try:
        data = json.loads(path.read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as problem:
        raise PairManifestError(f"{path}: not a readable JSON file: {problem}") from problem
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise PairManifestError(f"{path}: not a {FORMAT} file (tools/sample_pairs.py writes one)")
    if data.get("version") != VERSION:
        raise PairManifestError(f"{path}: version {data.get('version')!r}, this reads {VERSION}")
    teams = data.get("teams")
    if not isinstance(teams, int) or isinstance(teams, bool) or teams < 1:
        raise PairManifestError(f"{path}: 'teams' must be a positive integer, not {teams!r}")
    raw = data.get("pairs")
    if not isinstance(raw, list):
        raise PairManifestError(f"{path}: 'pairs' must be a list of [a, b]")
    pairs = _validated(raw, teams, where=str(path))
    if data.get("count") != len(pairs):
        raise PairManifestError(f"{path}: count {data.get('count')!r} but {len(pairs)} pairs")
    return PairManifest(
        pairs=tuple(pairs), teams=teams, pool_id=data.get("pool"),
        pool_sha256=data.get("poolSha256"), seed=data.get("seed"), target=data.get("target"),
        mirror_fraction=data.get("mirrorFraction"),
    )


def _validated(pairs: Sequence[Any], teams: int, *, where: str) -> list[tuple[int, int]]:
    """Each pair as ``(lo, hi)``; stops on a non-pair, an index outside ``0..teams-1`` or a repeat
    (a pair and its reverse are one pair)."""
    clean: list[tuple[int, int]] = []
    seen: set[tuple[int, int]] = set()
    if not pairs:
        raise PairManifestError(f"{where}: no pairs")
    for k, pair in enumerate(pairs):
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(
            isinstance(x, int) and not isinstance(x, bool) for x in pair
        ):
            raise PairManifestError(f"{where}: pair {k} is {pair!r}, not [a, b] of integers")
        a, b = pair
        if not (0 <= a < teams and 0 <= b < teams):
            raise PairManifestError(
                f"{where}: pair {k} {[a, b]} has a team outside 0..{teams - 1}"
            )
        key = (min(a, b), max(a, b))
        if key in seen:
            raise PairManifestError(f"{where}: pair {k} {[a, b]} repeats {list(key)}")
        seen.add(key)
        clean.append(key)
    return clean


def check_manifest_for_pool(manifest: PairManifest, pool: Any) -> None:  # noqa: ANN401 - pool.Pool
    """Stops unless the manifest was written for this pool: same size, and the same file when
    the manifest names one (a pair is a position in the file, so another sha256 is another
    mapping even when the size agrees)."""
    n = len(pool.teams)
    if manifest.teams != n:
        raise PairManifestError(
            f"the pair list is for a pool of {manifest.teams} teams, but {pool.id} has {n}"
        )
    if manifest.pool_sha256 is not None and manifest.pool_sha256 != pool.sha256:
        raise PairManifestError(
            f"the pair list was written for pool sha256 {manifest.pool_sha256[:12]}, but "
            f"{pool.id} is {pool.sha256[:12]}: its positions mean other teams. "
            "Write the list again with tools/sample_pairs.py"
        )


def load_pairs_for_pool(path: Path | str, pool: Any) -> list[tuple[int, int]]:  # noqa: ANN401
    """The pairs of the manifest at ``path``, checked against ``pool``."""
    manifest = load_manifest(path)
    check_manifest_for_pool(manifest, pool)
    return list(manifest.pairs)


def shard(pairs: Sequence[tuple[int, int]], index: int, count: int) -> list[tuple[int, int]]:
    """Worker ``index`` of ``count``'s share of the pairs, for a presolve split by stride
    (``pairs[index::count]``, the split a presolve makes of all ``n(n+1)/2`` pairs)."""
    if not 0 <= index < count:
        raise ValueError(f"worker {index} of {count}")
    return list(pairs[index::count])


__all__ = [
    "FORMAT",
    "PairManifest",
    "PairManifestError",
    "check_manifest_for_pool",
    "coverage",
    "load_manifest",
    "load_pairs_for_pool",
    "natural_mirror_fraction",
    "sample_pairs",
    "shard",
    "write_manifest",
]
