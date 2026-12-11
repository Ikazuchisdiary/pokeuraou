"""A sampled set of pool pairs (`pair_sample`, `tools/sample_pairs.py`, `selfplay.py --pair-list`).

Generation presolves one selection game per drawn pair, and a wide pool has millions. What
these tests hold:

- **the pairs cover every team evenly**: at 4,000 teams and 8,000 pairs every team is in 3 or 4
  of them (a random draw leaves teams in none), at any size, with and without mirrors, and the
  weights move the coverage the way they say;
- **the choice is a function of its arguments**: the same seed gives the same pairs, another
  seed gives others, and what comes back is sorted, ``a <= b``, and repeats nothing;
- **K and the mirrors are clamped to what exists** instead of looping or repeating;
- **a manifest says what it is**: it round-trips as LF bytes, and a bad index, a repeat, a wrong
  count or another pool (size or sha256) stops the run that would have used it;
- **`--pair-list` reaches the config**: the pool block and the games' subset are the manifest's,
  a content store seeds only the listed pairs, and the post-run backfill looks only at them;
- **without it nothing changes** (`write_config` does not pass the new argument at all).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from pokeuraou import rustworker
from pokeuraou.damage import register_mega_stones
from pokeuraou.pair_sample import (
    PairManifestError,
    check_manifest_for_pool,
    coverage,
    load_manifest,
    load_pairs_for_pool,
    natural_mirror_fraction,
    sample_pairs,
    shard,
    write_manifest,
)
from pokeuraou.pool import draw_pair, load_pool, unordered_pairs
from pokeuraou.poolplay import (
    SolvedSelections,
    content_store_for_leaf,
)

from ._harness import load_tool
from .test_poolplay import _stub, _variants, _write_pool

LEAF = "value:arm-a"


def _degrees(pairs, n):  # noqa: ANN001, ANN202
    degree = [0] * n
    for a, b in pairs:
        degree[a] += 1
        if a != b:
            degree[b] += 1
    return degree


def _well_formed(pairs, n) -> None:  # noqa: ANN001
    assert pairs == sorted(pairs)
    assert len(set(pairs)) == len(pairs), "a pair repeats"
    assert all(0 <= a <= b < n for a, b in pairs)


# --------------------------------------------------------------------------- the sample


def test_four_thousand_teams_eight_thousand_pairs_cover_every_team_evenly() -> None:
    n, k = 4000, 8000
    pairs = sample_pairs(n, k, seed=1)
    _well_formed(pairs, n)
    assert len(pairs) == k
    stats = coverage(pairs, n)
    # 2K/N = 4 a team, a mirror's one included: nobody is left out, nobody is over by two.
    assert stats["uncovered"] == 0
    assert stats["degreeMax"] - stats["degreeMin"] <= 1
    assert stats["degreeMin"] >= 3 and stats["degreeMax"] <= 4
    assert stats["mirrors"] == round(k * natural_mirror_fraction(n)) == 4
    assert stats["unique"] == k


def test_a_random_draw_would_not_do_the_same() -> None:
    """The control: the balance is the sampler's work and not a property of any draw."""
    n, k = 4000, 8000
    rng = np.random.default_rng(1)
    drawn = {(min(a, b), max(a, b)) for a, b in rng.integers(n, size=(k, 2)).tolist()}
    stats = coverage(sorted(drawn), n)
    assert stats["uncovered"] > 0 or stats["degreeMax"] - stats["degreeMin"] > 1


@pytest.mark.parametrize(("n", "k"), [(10, 30), (7, 20), (65, 500), (200, 1000), (50, 49)])
def test_small_pools_are_balanced_too(n: int, k: int) -> None:
    pairs = sample_pairs(n, k, seed=3)
    _well_formed(pairs, n)
    assert len(pairs) == k
    degree = _degrees(pairs, n)
    assert max(degree) - min(degree) <= 1, degree


def test_a_k_beyond_the_pool_is_clamped_not_repeated() -> None:
    n = 10
    everything = sample_pairs(n, 500, seed=1)
    assert everything == list(unordered_pairs(n))  # 55: all of them, mirrors included
    no_mirror = sample_pairs(n, 500, seed=1, mirror_fraction=0.0)
    assert len(no_mirror) == n * (n - 1) // 2 == 45
    assert all(a != b for a, b in no_mirror)
    only_mirrors = sample_pairs(n, 4, seed=1, mirror_fraction=1.0)
    assert len(only_mirrors) == 4 and all(a == b for a, b in only_mirrors)
    # At most one mirror a team: a K beyond them is filled with the pairs of two teams.
    wide = sample_pairs(n, 500, seed=1, mirror_fraction=1.0)
    assert wide == list(unordered_pairs(n))
    # A single team has only its mirror.
    assert sample_pairs(1, 5, seed=1) == [(0, 0)]
    assert sample_pairs(1, 5, seed=1, mirror_fraction=0.0) == []


def test_the_same_seed_is_the_same_pairs_and_another_seed_is_not() -> None:
    a = sample_pairs(300, 700, seed=11)
    assert sample_pairs(300, 700, seed=11) == a
    assert sample_pairs(300, 700, seed=12) != a
    # Both are balanced: the difference is which pairs, not how well.
    b = sample_pairs(300, 700, seed=12)
    assert max(_degrees(b, 300)) - min(_degrees(b, 300)) <= 1


def test_mirrors_follow_the_fraction_and_sit_on_distinct_teams() -> None:
    n, k = 50, 200
    for fraction, expected in ((0.0, 0), (0.1, 20), (0.25, 50), (None, round(k * 2 / (n + 1)))):
        pairs = sample_pairs(n, k, seed=2, mirror_fraction=fraction)
        mirrors = [a for a, b in pairs if a == b]
        assert len(mirrors) == len(set(mirrors)) == expected
        assert len(pairs) == k
        degree = _degrees(pairs, n)
        assert max(degree) - min(degree) <= 1, (fraction, degree)


def test_weights_move_the_coverage() -> None:
    n, k = 40, 200
    weights = [4.0] + [1.0] * (n - 1)
    pairs = sample_pairs(n, k, seed=5, mirror_fraction=0.0, weights=weights)
    degree = _degrees(pairs, n)
    rest = sorted(degree[1:])
    # About four times the others (the cap is the 39 other teams it can meet).
    assert degree[0] > 3 * rest[len(rest) // 2]
    uniform = _degrees(sample_pairs(n, k, seed=5, mirror_fraction=0.0), n)
    assert degree[0] > max(uniform)
    assert min(degree) >= 1


def test_bad_arguments_stop_the_sample() -> None:
    with pytest.raises(ValueError, match="at least one team"):
        sample_pairs(0, 5, seed=1)
    with pytest.raises(ValueError, match="positive"):
        sample_pairs(5, 0, seed=1)
    with pytest.raises(ValueError, match="mirror_fraction"):
        sample_pairs(5, 5, seed=1, mirror_fraction=1.5)
    with pytest.raises(ValueError, match="3 weights for 5 teams"):
        sample_pairs(5, 5, seed=1, weights=[1, 1, 1])
    with pytest.raises(ValueError, match="positive and finite"):
        sample_pairs(5, 5, seed=1, weights=[1, 1, 0, 1, 1])


def test_shards_partition_the_pairs() -> None:
    pairs = sample_pairs(60, 150, seed=1)
    parts = [shard(pairs, i, 7) for i in range(7)]
    assert sorted(p for part in parts for p in part) == pairs
    assert sum(len(part) for part in parts) == len(pairs)
    with pytest.raises(ValueError, match="worker 7 of 7"):
        shard(pairs, 7, 7)


# --------------------------------------------------------------------------- the manifest


def _write(tmp_path: Path, **overrides) -> Path:  # noqa: ANN003
    """A manifest file as `write_manifest` writes it, with ``overrides`` replacing its fields."""
    pairs = sample_pairs(12, 20, seed=1)
    path = tmp_path / "m.json"
    write_manifest(path, pairs, teams=12, pool_id="p", pool_sha256="a" * 64, seed=1, target=20)
    if overrides:
        data = json.loads(path.read_bytes())
        data.update(overrides)
        path.write_bytes(json.dumps(data).encode("utf-8"))
    return path


def test_a_manifest_round_trips_as_lf_bytes(tmp_path) -> None:  # noqa: ANN001
    pairs = sample_pairs(12, 20, seed=1)
    path = _write(tmp_path)
    raw = path.read_bytes()
    assert b"\r" not in raw and raw.endswith(b"\n")
    manifest = load_manifest(path)
    assert list(manifest.pairs) == pairs
    assert (manifest.teams, manifest.pool_id, manifest.pool_sha256) == (12, "p", "a" * 64)
    assert (manifest.seed, manifest.target) == (1, 20)
    data = json.loads(raw)
    assert data["count"] == 20 == len(data["pairs"])
    assert data["mirrors"] == sum(1 for a, b in pairs if a == b)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"pairs": [[0, 1], [2, 12]], "count": 2}, "outside 0..11"),
        ({"pairs": [[0, 1], [-1, 2]], "count": 2}, "outside 0..11"),
        ({"pairs": [[0, 1], [1, 0]], "count": 2}, "repeats"),
        ({"pairs": [[3, 3], [3, 3]], "count": 2}, "repeats"),
        ({"pairs": [[0, 1], [2]], "count": 2}, "not \\[a, b\\]"),
        ({"pairs": [[0, 1.5]], "count": 1}, "not \\[a, b\\]"),
        ({"pairs": [[0, True]], "count": 1}, "not \\[a, b\\]"),
        ({"pairs": [], "count": 0}, "no pairs"),
        ({"count": 3}, "count 3"),
        ({"teams": 0}, "positive integer"),
        ({"format": "something-else"}, "not a pokeuraou-pair-manifest"),
        ({"version": 2}, "version 2"),
    ],
)
def test_a_bad_manifest_stops_with_its_reason(tmp_path, overrides, message) -> None:  # noqa: ANN001
    with pytest.raises(PairManifestError, match=message):
        load_manifest(_write(tmp_path, **overrides))


def test_a_file_that_is_not_json_stops(tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "x.json"
    path.write_bytes(b"not json")
    with pytest.raises(PairManifestError, match="not a readable JSON"):
        load_manifest(path)
    with pytest.raises(PairManifestError, match="not a readable JSON"):
        load_manifest(tmp_path / "missing.json")


def test_write_checks_what_load_would(tmp_path) -> None:  # noqa: ANN001
    with pytest.raises(PairManifestError, match="outside"):
        write_manifest(tmp_path / "m.json", [(0, 9)], teams=5)
    with pytest.raises(PairManifestError, match="repeats"):
        write_manifest(tmp_path / "m.json", [(0, 1), (1, 0)], teams=5)
    assert not (tmp_path / "m.json").exists()


@pytest.fixture(scope="module")
def pool_path(tmp_path_factory) -> Path:  # noqa: ANN001
    return _write_pool(tmp_path_factory.mktemp("pool") / "p.json", _variants())


@pytest.fixture(scope="module")
def pool(pool_path):  # noqa: ANN001, ANN201
    loaded = load_pool(pool_path)
    register_mega_stones(loaded.reg)
    return loaded


def test_the_manifest_must_be_of_this_pool(pool, tmp_path) -> None:  # noqa: ANN001
    path = tmp_path / "m.json"
    write_manifest(path, [(0, 1), (1, 2)], teams=3, pool_id=pool.id, pool_sha256=pool.sha256)
    assert load_pairs_for_pool(path, pool) == [(0, 1), (1, 2)]
    # Another pool file of the same size: its positions are other teams.
    write_manifest(path, [(0, 1)], teams=3, pool_id=pool.id, pool_sha256="b" * 64)
    with pytest.raises(PairManifestError, match="sha256 bbbbbbbbbbbb"):
        load_pairs_for_pool(path, pool)
    # Another size.
    write_manifest(path, [(0, 1)], teams=4, pool_id=pool.id, pool_sha256=pool.sha256)
    with pytest.raises(PairManifestError, match="4 teams, but test-pool has 3"):
        load_pairs_for_pool(path, pool)
    # A manifest that names no pool file (`--teams`) is held to the size alone.
    write_manifest(path, [(0, 2)], teams=3)
    assert load_pairs_for_pool(path, pool) == [(0, 2)]
    check_manifest_for_pool(load_manifest(path), pool)
    write_manifest(path, [(0, 2)], teams=5)
    with pytest.raises(PairManifestError, match="5 teams"):
        load_pairs_for_pool(path, pool)


# ---------------------------------------------------------------- the pair draw and the seats


def test_a_draw_over_the_listed_pairs_meets_only_them_in_both_seats() -> None:
    """`pool.draw_pair` over the list (what the worker does, `prep.rs`): only listed pairs,
    each in both orientations, a mirror in its one."""
    listed = sample_pairs(20, 30, seed=9)
    seen: set[tuple[int, int]] = set()
    for index in range(4000):
        _k, a, b = draw_pair(np.random.default_rng([7, index]), listed)
        assert (min(a, b), max(a, b)) in listed
        seen.add((a, b))
    for lo, hi in listed:
        assert (lo, hi) in seen and (hi, lo) in seen  # both seat orders, mirrors alike


# ------------------------------------------------------------------------- the tool wiring


def _selfplay_args(pool_path: Path, tmp_path: Path, **changed) -> argparse.Namespace:  # noqa: ANN003
    base = dict(
        pool=str(pool_path), pairs_with=None, pairs_no_mirror=False, limit=12,
        explore_epsilon=0.25, explore_temperature=1.0, rank_fill="q-nocover", seed=1,
        out=tmp_path / "gen" / "games-worker0.jsonl", selection_store=None,
        selection_content_store=None, rust_config=tmp_path / "gen" / "worker-config.json",
    )
    base.update(changed)
    return argparse.Namespace(**base)


def _run_selfplay(monkeypatch, args):  # noqa: ANN001, ANN202
    mod = load_tool("selfplay")
    seen: dict = {}

    def build_config(_args, pool, _evaluate, leaf, _q, pairs, store, vp=None, **more):  # noqa: ANN001, ANN003, ANN202, ARG001, PLR0913
        seen.update(pairs=pairs, store=Path(store), more=more)
        return {"store": str(store), "tag": f"{pool.sha256}|{leaf}", "pool": {"sha256": pool.sha256}}

    def write_config(config, path):  # noqa: ANN001, ANN202
        seen["at_write"] = (
            sorted(p.name for p in seen["store"].glob("*.json")) if seen["store"].is_dir() else []
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(config).encode("utf-8"))

    monkeypatch.setattr(mod, "build_leaf", lambda _args, _reg: (_stub, LEAF))
    monkeypatch.setattr(mod, "_install_q", lambda *_a: {})
    monkeypatch.setattr(rustworker, "unsupported", lambda _args: [])
    monkeypatch.setattr(rustworker, "sm_on", lambda _args: False)
    monkeypatch.setattr(rustworker, "build_config", build_config)
    monkeypatch.setattr(rustworker, "write_config", write_config)
    mod.write_config(args, argparse.ArgumentParser())
    return seen


def test_selfplay_without_the_flag_passes_what_it_always_did(
    pool_path, tmp_path, monkeypatch  # noqa: ANN001
) -> None:
    seen = _run_selfplay(monkeypatch, _selfplay_args(pool_path, tmp_path))
    assert seen["pairs"] is None and seen["more"] == {}
    # And `--pair-list None` is the same as not having the attribute.
    seen = _run_selfplay(monkeypatch, _selfplay_args(pool_path, tmp_path, pair_list=None))
    assert seen["pairs"] is None and seen["more"] == {}


def test_selfplay_pair_list_replaces_the_pool_pairs_and_the_draw(
    pool, pool_path, tmp_path, monkeypatch, capsys  # noqa: ANN001
) -> None:
    listed = [(0, 1), (1, 2), (2, 2)]
    manifest = tmp_path / "m.json"
    write_manifest(manifest, listed, teams=3, pool_id=pool.id, pool_sha256=pool.sha256)
    seen = _run_selfplay(monkeypatch, _selfplay_args(pool_path, tmp_path, pair_list=manifest))
    assert seen["pairs"] == listed
    assert seen["more"] == {"pool_pairs": listed}
    assert "pairs: 3 of 6 (--pair-list m.json: 3)" in capsys.readouterr().err
    # The filters narrow the list, they do not widen it back to the pool.
    seen = _run_selfplay(monkeypatch, _selfplay_args(
        pool_path, tmp_path, pair_list=manifest, pairs_no_mirror=True))
    assert seen["pairs"] == [(0, 1), (1, 2)] and seen["more"] == {"pool_pairs": listed}


def test_selfplay_stops_on_a_manifest_of_another_pool(
    pool, pool_path, tmp_path, monkeypatch, capsys  # noqa: ANN001
) -> None:
    manifest = tmp_path / "m.json"
    write_manifest(manifest, [(0, 1)], teams=3, pool_id="x", pool_sha256="c" * 64)
    with pytest.raises(SystemExit):
        _run_selfplay(monkeypatch, _selfplay_args(pool_path, tmp_path, pair_list=manifest))
    assert "--pair-list" in capsys.readouterr().err
    write_manifest(manifest, [(0, 1)], teams=9)
    with pytest.raises(SystemExit):
        _run_selfplay(monkeypatch, _selfplay_args(pool_path, tmp_path, pair_list=manifest))


def test_the_content_store_seeds_only_the_listed_pairs_and_solves_none(
    pool, pool_path, tmp_path, monkeypatch  # noqa: ANN001
) -> None:
    """The point of the list: presolve K pairs, and generation over them reads every one."""
    listed = [(0, 1), (1, 2)]
    root = tmp_path / "content"
    presolve = SolvedSelections(
        pool.reg, pool.teams, _stub, model=LEAF,
        content_store=content_store_for_leaf(root, LEAF), leaf_tag=LEAF,
    )
    for a, b in listed:  # only these: the third pair of the pool is never solved
        presolve.canonical(a, b)
    assert presolve.solves == 2
    manifest = tmp_path / "m.json"
    write_manifest(manifest, listed, teams=3, pool_id=pool.id, pool_sha256=pool.sha256)

    seen = _run_selfplay(monkeypatch, _selfplay_args(
        pool_path, tmp_path, pair_list=manifest, selection_content_store=root))
    assert seen["at_write"] == ["000-001.json", "001-002.json"]

    def never(_rows):  # noqa: ANN001, ANN202
        raise AssertionError("a listed pair must be read, not solved")

    reader = SolvedSelections(pool.reg, pool.teams, never, store=seen["store"],
                              tag=f"{pool.sha256}|{LEAF}")
    for index in range(200):  # the games' own draw over the list, both seat orders
        _k, a, b = draw_pair(np.random.default_rng([1, index]), seen["pairs"])
        reader.entry(a, b)
    assert reader.solves == 0 and reader.loaded == 2


def test_the_post_run_backfill_looks_only_at_the_drawn_pairs(
    pool, pool_path, tmp_path  # noqa: ANN001
) -> None:
    mod = load_tool("generate_queue")
    run = tmp_path / "gen"
    store, tag = run / "selection-solved", f"{pool.sha256}|{LEAF}"
    worker = SolvedSelections(pool.reg, pool.teams, _stub, store=store, tag=tag)
    for a, b in pool.pairs:  # a store that holds more than the run drew
        worker.canonical(a, b)
    config = run / "worker-config.json"

    def backfill(**more) -> int:  # noqa: ANN003
        config.write_bytes(json.dumps({"store": str(store), "tag": tag,
                                       "pool": {"sha256": pool.sha256}, **more}).encode("utf-8"))
        return mod.backfill_selection_content(config, str(pool_path), tmp_path / "content")

    assert backfill(pairs=[[0, 1], [1, 2]]) == 2
    assert backfill(pairs=None) == len(pool.pairs) - 2  # no list: every pair, as before
    assert backfill(pairs=None) == 0


def test_pool_summary_does_not_build_the_pairs(pool) -> None:  # noqa: ANN001
    assert pool.pair_count == 6 == len(unordered_pairs(3))
    assert "6 pairs of which 3 mirrors (50.00%)" in pool.summary()


# ----------------------------------------------------------------------------- the command


def _run_tool(monkeypatch, *argv: str) -> None:  # noqa: ANN001
    mod = load_tool("sample_pairs")
    monkeypatch.setattr(sys, "argv", ["sample_pairs.py", *argv])
    mod.main()


def test_the_command_writes_the_manifest_and_prints_the_coverage(
    pool, pool_path, tmp_path, monkeypatch, capsys  # noqa: ANN001
) -> None:
    out = tmp_path / "pairs.json"
    _run_tool(monkeypatch, "--pool", str(pool_path), "--pairs", "4", "--seed", "3",
              "--out", str(out))
    printed = capsys.readouterr().out
    assert "wrote 4 of 6 pairs" in printed and "pairs per team: min" in printed
    manifest = load_manifest(out)
    assert list(manifest.pairs) == sample_pairs(3, 4, seed=3)
    assert (manifest.pool_sha256, manifest.pool_id, manifest.teams) == (pool.sha256, pool.id, 3)
    # And the loaded pool accepts it.
    assert load_pairs_for_pool(out, pool) == list(manifest.pairs)


def test_the_command_by_team_count_and_with_weights(tmp_path, monkeypatch, capsys) -> None:  # noqa: ANN001
    out, weights = tmp_path / "m.json", tmp_path / "w.json"
    weights.write_bytes(json.dumps([3.0] + [1.0] * 19).encode("utf-8"))
    _run_tool(monkeypatch, "--teams", "20", "--pairs", "30", "--seed", "1",
              "--mirror-fraction", "0", "--weights", str(weights), "--out", str(out))
    assert "wrote 30 of 210 pairs" in capsys.readouterr().out
    manifest = load_manifest(out)
    assert manifest.pool_sha256 is None and manifest.teams == 20
    assert list(manifest.pairs) == sample_pairs(
        20, 30, seed=1, mirror_fraction=0.0, weights=[3.0] + [1.0] * 19)
    with pytest.raises(SystemExit):
        _run_tool(monkeypatch, "--pairs", "30", "--out", str(out))  # neither pool nor teams
