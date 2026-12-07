"""Phase F-3a: the content-keyed selection store wired into the drivers (`--selection-content-store`).

What these tests hold:

- **one root, one subdirectory per leaf** (`poolplay.content_store_for_leaf`): the name is the
  same every run, safe on Windows (no ``:``, ``/``, ``\\``), and two leaves never share one --
  even two whose slugs agree -- so a board of two different leaves can pass one root;
- **seeding happens before the workers' config is written**: `tools/pool_match.py` fills each
  arm's index store from its own leaf's content store (two leaves under one root, and one
  solver shared by both arms seeded once), `tools/selfplay.py` fills generation's store;
- **backfill after the workers**: the index files the Rust workers wrote (here written by a
  `SolvedSelections` without a content store, the same layout) are copied to the content
  store by `generate_queue.backfill_selection_content` / `match_queue.backfill_selection_content`,
  and a reordered or perturbed pool seeded from it solves only the pairs it has not seen;
- **without the flag nothing changes**: no content store on any solver, no file written before
  the config, and no flag forwarded to the config-writing subprocess.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pokeuraou import rustworker
from pokeuraou.damage import register_mega_stones
from pokeuraou.pool import load_pool
from pokeuraou.poolplay import (
    SolvedSelections,
    backfill_content_store,
    content_store_for_leaf,
    leaf_of_tag,
)
from pokeuraou.regulation import load_regulation
from pokeuraou.stubs import RowStub

from ._harness import load_tool
from .test_poolplay import _stub, _variants, _write_pool

LEAF_A = "value:arm-a"
LEAF_B = "value:arm-b"


def _bench_double(rows):  # noqa: ANN001, ANN202
    strength = (rows.hp * np.where(rows.active, 1, 2)).sum(axis=-1)
    return 1.0 / (1.0 + np.exp(-(strength[:, 0] - strength[:, 1]) / 40.0))


#: A second leaf with another opinion, so the two arms' solves differ.
_other_stub = RowStub(load_regulation("gen9championsvgc2026regmb"), _bench_double)


def _load(path: Path):  # noqa: ANN202
    pool = load_pool(path)
    register_mega_stones(pool.reg)
    return pool


@pytest.fixture(scope="module")
def pool_path(tmp_path_factory) -> Path:  # noqa: ANN001
    return _write_pool(tmp_path_factory.mktemp("pool") / "p.json", _variants())


@pytest.fixture(scope="module")
def pool(pool_path):  # noqa: ANN001, ANN201
    return _load(pool_path)


@pytest.fixture(scope="module")
def solved_root(pool, tmp_path_factory) -> Path:  # noqa: ANN001
    """One root holding both leaves' content stores, every pair of the pool solved."""
    root = tmp_path_factory.mktemp("content")
    for leaf, evaluate in ((LEAF_A, _stub), (LEAF_B, _other_stub)):
        solver = SolvedSelections(
            pool.reg, pool.teams, evaluate, model=leaf,
            content_store=content_store_for_leaf(root, leaf), leaf_tag=leaf,
        )
        for a, b in pool.pairs:
            solver.canonical(a, b)
        assert solver.solves == len(pool.pairs)
    return root


@pytest.fixture
def root(solved_root, tmp_path) -> Path:  # noqa: ANN001
    copied = tmp_path / "content"
    shutil.copytree(solved_root, copied)
    return copied


def _index_files(store: Path) -> list[str]:
    return sorted(p.name for p in store.glob("*.json")) if store.is_dir() else []


def _all_index_names(pool) -> list[str]:  # noqa: ANN001
    return sorted(f"{lo:03d}-{hi:03d}.json" for lo, hi in pool.pairs)


def _never(_rows):  # noqa: ANN001, ANN202
    raise AssertionError("a seeded pair must not be solved")


# ------------------------------------------------------------- one subdirectory per leaf


def test_the_leaf_directory_is_deterministic_safe_and_its_own(tmp_path) -> None:  # noqa: ANN001
    a = content_store_for_leaf(tmp_path, "value:value-md2")
    assert a == content_store_for_leaf(tmp_path, "value:value-md2")
    assert a.parent == tmp_path
    assert a.name.startswith("value-value-md2-")
    assert len(a.name.rsplit("-", 1)[1]) == 8
    for leaf in ("value:a/b", "value:a\\b", 'value:<a>|"b"?*', "value:ensemblex2", ":::"):
        name = content_store_for_leaf(tmp_path, leaf).name
        assert not set(name) & set(':/\\<>|"?* '), name
        assert not name.endswith("."), name
    # Different leaves, different directories -- also when their slugs agree.
    names = {content_store_for_leaf(tmp_path, leaf).name
             for leaf in ("value:a/b", "value:a\\b", "value:a-b", "value:a:b", LEAF_A, LEAF_B)}
    assert len(names) == 6
    with pytest.raises(ValueError, match="leaf_tag"):
        content_store_for_leaf(tmp_path, "")
    assert leaf_of_tag("abc|value:x|y") == "value:x|y"
    assert leaf_of_tag("abc") == ""


def test_two_leaves_under_one_root_never_meet(pool, root) -> None:  # noqa: ANN001
    """The failure the subdirectory removes: one content store for two leaves stops the run."""
    mixed = SolvedSelections(
        pool.reg, pool.teams, _never, model=LEAF_B,
        content_store=content_store_for_leaf(root, LEAF_A), leaf_tag=LEAF_B,
    )
    with pytest.raises(ValueError, match="another leaf"):
        mixed.canonical(0, 1)


# ------------------------------------------------------------------ pool_match.py seeding


def _run_pool_match(monkeypatch, pool_path, tmp_path, *, baseline_name, extra):  # noqa: ANN001, ANN202, PLR0913
    """`pool_match.main` with its servers stood in; what the index stores held when the config
    was written, and the arms."""
    mod = load_tool("pool_match")
    seen: dict = {}

    def leaves(_args, _encoder):  # noqa: ANN001, ANN202
        baseline = _stub if baseline_name == "arm-a" else _other_stub
        return _stub, baseline, "arm-a", baseline_name

    def board_config(_args, _pool, arms, _label, _q, pairs):  # noqa: ANN001, ANN202, PLR0913
        seen["arms"] = arms
        seen["pairs"] = pairs
        return {"arms": [{"store": None if a.solver is None else str(a.solver.store),
                          "tag": None if a.solver is None else a.solver.tag} for a in arms]}

    def write_config(config, path):  # noqa: ANN001, ANN202
        seen["at_write"] = {
            arm.name: _index_files(Path(arm.solver.store)) for arm in seen["arms"]
            if arm.solver is not None
        }
        seen["config"] = config
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(config).encode("utf-8"))

    monkeypatch.setattr(mod, "build_leaves", leaves)
    monkeypatch.setattr(mod, "_install_q", lambda *_a: {})
    monkeypatch.setattr(rustworker, "board_unsupported", lambda _args: [])
    monkeypatch.setattr(rustworker, "board_config", board_config)
    monkeypatch.setattr(rustworker, "write_config", write_config)
    mod.main([
        "--pool", str(pool_path), "--inference", "127.0.0.1:1",
        "--baseline-inference-arm", "baseline", "--rank-leaf", "--baseline-rank-leaf",
        "--games-out", str(tmp_path / "run" / "games-worker0.jsonl"),
        "--rust-config", str(tmp_path / "run" / "worker-config.json"),
        *extra,
    ])
    return seen


def test_pool_match_seeds_two_leaves_from_one_root_before_the_config(
    pool, pool_path, root, tmp_path, monkeypatch  # noqa: ANN001
) -> None:
    seen = _run_pool_match(monkeypatch, pool_path, tmp_path, baseline_name="arm-b",
                           extra=["--selection-content-store", str(root)])
    tested, other = seen["arms"]
    assert tested.solver is not other.solver
    assert tested.solver.content_store == content_store_for_leaf(root, LEAF_A)
    assert other.solver.content_store == content_store_for_leaf(root, LEAF_B)
    assert (tested.solver.leaf_tag, other.solver.leaf_tag) == (LEAF_A, LEAF_B)
    # Every pair was in each arm's store when the config was written.
    assert seen["at_write"] == {"arm-a": _all_index_names(pool), "arm-b": _all_index_names(pool)}
    # And each store reads as its own leaf's solve, with nothing solved.
    for arm, evaluate in ((tested, _stub), (other, _other_stub)):
        reader = SolvedSelections(pool.reg, pool.teams, _never, store=arm.solver.store,
                                  tag=arm.solver.tag)
        fresh = SolvedSelections(pool.reg, pool.teams, evaluate)
        for a, b in pool.pairs:
            got, want = reader.canonical(a, b), fresh.canonical(a, b)
            np.testing.assert_array_equal(got.our_strategy, want.our_strategy)
            assert got.value == want.value
        assert reader.solves == 0 and reader.loaded == len(pool.pairs)


def test_pool_match_seeds_a_shared_solver_once(
    pool, pool_path, root, tmp_path, monkeypatch, capsys  # noqa: ANN001
) -> None:
    seen = _run_pool_match(monkeypatch, pool_path, tmp_path, baseline_name="arm-a",
                           extra=["--selection-content-store", str(root)])
    tested, other = seen["arms"]
    assert tested.solver is other.solver
    assert seen["at_write"]["arm-a"] == _all_index_names(pool)
    assert f"{len(pool.pairs)} pair(s) seeded" in capsys.readouterr().err


def test_pool_match_seeds_only_the_pairs_the_board_draws(
    pool, pool_path, root, tmp_path, monkeypatch  # noqa: ANN001
) -> None:
    seen = _run_pool_match(monkeypatch, pool_path, tmp_path, baseline_name="arm-b",
                           extra=["--selection-content-store", str(root), "--pairs-no-mirror"])
    drawn = sorted(f"{a:03d}-{b:03d}.json" for a, b in pool.pairs if a != b)
    assert seen["at_write"] == {"arm-a": drawn, "arm-b": drawn}


def test_pool_match_without_the_flag_is_unchanged(
    pool_path, tmp_path, monkeypatch, capsys  # noqa: ANN001
) -> None:
    seen = _run_pool_match(monkeypatch, pool_path, tmp_path, baseline_name="arm-b", extra=[])
    for arm in seen["arms"]:
        assert arm.solver.content_store is None and arm.solver.leaf_tag == ""
    assert seen["at_write"] == {"arm-a": [], "arm-b": []}
    assert "content store" not in capsys.readouterr().err


# -------------------------------------------------------------------- selfplay.py seeding


def _selfplay_args(pool_path: Path, tmp_path: Path, root: Path | None) -> argparse.Namespace:
    return argparse.Namespace(
        pool=str(pool_path), pairs_with=None, pairs_no_mirror=False, limit=12,
        explore_epsilon=0.25, explore_temperature=1.0, rank_fill="q-nocover", seed=1,
        out=tmp_path / "gen" / "games-worker0.jsonl", selection_store=None,
        selection_content_store=root, rust_config=tmp_path / "gen" / "worker-config.json",
    )


def _run_selfplay(monkeypatch, args):  # noqa: ANN001, ANN202
    mod = load_tool("selfplay")
    seen: dict = {}

    def build_config(_args, pool, _evaluate, leaf, _q, _pairs, store, vp=None):  # noqa: ANN001, ANN202, ARG001, PLR0913
        seen["store"] = Path(store)
        return {"store": str(store), "tag": f"{pool.sha256}|{leaf}",
                "pool": {"sha256": pool.sha256}}

    def write_config(config, path):  # noqa: ANN001, ANN202
        seen["at_write"] = _index_files(seen["store"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(json.dumps(config).encode("utf-8"))

    monkeypatch.setattr(mod, "build_leaf", lambda _args, _reg: (_stub, LEAF_A))
    monkeypatch.setattr(mod, "_install_q", lambda *_a: {})
    monkeypatch.setattr(rustworker, "unsupported", lambda _args: [])
    monkeypatch.setattr(rustworker, "sm_on", lambda _args: False)
    monkeypatch.setattr(rustworker, "build_config", build_config)
    monkeypatch.setattr(rustworker, "write_config", write_config)
    mod.write_config(args, argparse.ArgumentParser())
    return seen


def test_selfplay_seeds_every_pair_before_the_config(
    pool, pool_path, root, tmp_path, monkeypatch, capsys  # noqa: ANN001
) -> None:
    seen = _run_selfplay(monkeypatch, _selfplay_args(pool_path, tmp_path, root))
    assert seen["store"] == tmp_path / "gen" / "selection-solved"
    assert seen["at_write"] == _all_index_names(pool)
    assert f"{len(pool.pairs)} pair(s) seeded" in capsys.readouterr().err
    reader = SolvedSelections(pool.reg, pool.teams, _never, store=seen["store"],
                              tag=f"{pool.sha256}|{LEAF_A}")
    for a, b in pool.pairs:
        reader.canonical(a, b)
    assert reader.solves == 0


def test_selfplay_without_the_flag_is_unchanged(
    pool_path, tmp_path, monkeypatch, capsys  # noqa: ANN001
) -> None:
    seen = _run_selfplay(monkeypatch, _selfplay_args(pool_path, tmp_path, None))
    assert seen["at_write"] == []
    assert "content store" not in capsys.readouterr().err


# --------------------------------------------------- forwarding to the config subprocess


def test_generate_queue_forwards_the_flag_only_when_given(tmp_path) -> None:  # noqa: ANN001
    mod = load_tool("generate_queue")
    base = dict(seed=1, limit=12, pool="p", hide_bench=True, value="v.pt", q_model=None,
                vp_model=None, sm=False)
    without = mod.config_command(SimpleNamespace(**base, selection_content_store=None),
                                 "h:1", tmp_path, ["--rank-leaf"])
    assert "--selection-content-store" not in without
    given = mod.config_command(SimpleNamespace(**base, selection_content_store=tmp_path / "c"),
                               "h:1", tmp_path, ["--rank-leaf"])
    k = given.index("--selection-content-store")
    assert given[k + 1] == str(tmp_path / "c")
    assert [p for p in given if p not in ("--selection-content-store", str(tmp_path / "c"))] \
        == without


@pytest.mark.parametrize("root_given", [False, True])
def test_match_queue_forwards_the_flag_only_when_given(
    tmp_path, monkeypatch, root_given  # noqa: ANN001
) -> None:
    mod = load_tool("match_queue")
    captured: dict = {}

    def run(flags, **_kw):  # noqa: ANN001, ANN202
        captured["flags"] = flags
        return SimpleNamespace(returncode=1, stdout="stood in")

    monkeypatch.setattr(mod.subprocess, "run", run)
    root = tmp_path / "c" if root_given else None
    args = SimpleNamespace(
        games=2, served=True, q_model_named=[], value=["v.pt"], baseline=["b.pt"],
        q_model=None, pool="p", device="cuda", servers=1, baseline_hp_share=False,
        resume=False, seed=77, hide_bench=True, aivat=False, selection_content_store=root,
    )
    with pytest.raises(SystemExit, match="config was not written"):
        mod._serve_and_run(args, ["--rank-leaf"], tmp_path / "run", {},
                           lambda *_a: ["127.0.0.1:1"], [], None)
    flags = captured["flags"]
    assert flags[flags.index("--rust-config") + 1] == str(tmp_path / "run" / "worker-config.json")
    if root_given:
        assert flags[flags.index("--selection-content-store") + 1] == str(root)
        # Before the tail, so a tail cannot be read as its value.
        assert flags.index("--selection-content-store") < flags.index("--rank-leaf")
    else:
        assert "--selection-content-store" not in flags


# ------------------------------------------------------------------- backfill after a run


def _rust_written(pool, store: Path, tag: str, evaluate, pairs=None) -> None:  # noqa: ANN001
    """What the Rust workers leave: index files only (the same layout, `selection.rs`)."""
    worker = SolvedSelections(pool.reg, pool.teams, evaluate, store=store, tag=tag)
    for a, b in pairs if pairs is not None else pool.pairs:
        worker.canonical(a, b)


def _changed_pool(tmp_path: Path, name: str, *, perturb: bool) -> Path:
    """The test pool reordered (2, 0, 1), its last team's spreads changed when ``perturb``."""
    teams = _variants()
    reordered = [copy.deepcopy(teams[i]) for i in (2, 0, 1)]
    if perturb:
        for member in reordered[2]:
            member["sp"] = {"hp": 32, "spe": 2, "def": 32}
    return _write_pool(tmp_path / f"{name}.json", reordered)


def _reuse(new_pool, root: Path, leaf: str, store: Path, evaluate):  # noqa: ANN001, ANN202
    """Seed ``store`` for ``new_pool`` from ``root``, then meet every pair: (seeded, solver)."""
    tag = f"{new_pool.sha256}|{leaf}"
    seeding = SolvedSelections(new_pool.reg, new_pool.teams, None, store=store, tag=tag,
                               content_store=content_store_for_leaf(root, leaf), leaf_tag=leaf)
    seeded = seeding.seed_index_from_content(new_pool.pairs)
    worker = SolvedSelections(new_pool.reg, new_pool.teams, evaluate, store=store, tag=tag)
    for a, b in new_pool.pairs:
        worker.canonical(a, b)
    return seeded, worker


def test_generate_queue_backfills_and_a_changed_pool_reuses_it(
    pool, pool_path, tmp_path  # noqa: ANN001
) -> None:
    mod = load_tool("generate_queue")
    root = tmp_path / "content"
    run = tmp_path / "gen"
    store, tag = run / "selection-solved", f"{pool.sha256}|{LEAF_A}"
    _rust_written(pool, store, tag, _stub)
    config = run / "worker-config.json"
    config.write_bytes(json.dumps({"store": str(store), "tag": tag,
                                   "pool": {"sha256": pool.sha256}}).encode("utf-8"))
    assert mod.backfill_selection_content(config, str(pool_path), root) == len(pool.pairs)
    assert len(list(content_store_for_leaf(root, LEAF_A).glob("*.json"))) == len(pool.pairs)
    # Again: everything is there already.
    assert mod.backfill_selection_content(config, str(pool_path), root) == 0

    # The same teams reordered: every pair seeded, nothing solved.
    reordered = _load(_changed_pool(tmp_path, "reordered", perturb=False))
    seeded, worker = _reuse(reordered, root, LEAF_A, tmp_path / "s1", _stub)
    assert seeded == len(reordered.pairs) and worker.solves == 0

    # One team perturbed: only its pairs are new.
    perturbed = _load(_changed_pool(tmp_path, "perturbed", perturb=True))
    seeded, worker = _reuse(perturbed, root, LEAF_A, tmp_path / "s2", _stub)
    new = [(a, b) for a, b in perturbed.pairs if 2 in (a, b)]
    assert seeded == len(perturbed.pairs) - len(new)
    assert worker.solves == len(new) and worker.solved_pairs == set(new)
    assert worker.loaded == len(perturbed.pairs) - len(new)


def test_generate_queue_backfill_survives_no_games(pool, pool_path, tmp_path) -> None:  # noqa: ANN001
    mod = load_tool("generate_queue")
    root = tmp_path / "content"
    assert mod.backfill_selection_content(tmp_path / "missing.json", str(pool_path), root) == 0
    config = tmp_path / "worker-config.json"
    config.write_bytes(json.dumps({"store": str(tmp_path / "never-made"),
                                   "tag": f"{pool.sha256}|{LEAF_A}"}).encode("utf-8"))
    assert mod.backfill_selection_content(config, str(pool_path), root) == 0
    config.write_bytes(json.dumps({"pool": {"sha256": pool.sha256}}).encode("utf-8"))
    assert mod.backfill_selection_content(config, str(pool_path), root) == 0
    assert not root.exists()


def test_match_queue_backfills_each_leaf_into_its_own_directory(
    pool, pool_path, tmp_path  # noqa: ANN001
) -> None:
    mod = load_tool("match_queue")
    root = tmp_path / "content"
    run = tmp_path / "board"
    store_a, tag_a = run / "selection-arm-a", f"{pool.sha256}|{LEAF_A}"
    store_b, tag_b = run / "selection-arm-b", f"{pool.sha256}|{LEAF_B}"
    _rust_written(pool, store_a, tag_a, _stub)
    some = [(0, 1), (1, 2)]
    _rust_written(pool, store_b, tag_b, _other_stub, pairs=some)
    config = run / "worker-config.json"
    arms = [
        {"name": "arm-a", "store": str(store_a), "tag": tag_a},
        {"name": "arm-b", "store": str(store_b), "tag": tag_b},
        # The same store twice (one solver, both seats) and an hp-share arm.
        {"name": "arm-a", "store": str(store_a), "tag": tag_a},
        {"name": "hp-share", "store": None, "tag": None},
    ]
    config.write_bytes(json.dumps({"arms": arms, "pool": {"sha256": pool.sha256}})
                       .encode("utf-8"))
    assert mod.backfill_selection_content(config, str(pool_path), root) \
        == len(pool.pairs) + len(some)
    assert len(list(content_store_for_leaf(root, LEAF_A).glob("*.json"))) == len(pool.pairs)
    assert len(list(content_store_for_leaf(root, LEAF_B).glob("*.json"))) == len(some)

    # A reordered pool seeded from the same root: leaf A whole, leaf B only the pairs it held.
    reordered = _load(_changed_pool(tmp_path, "reordered", perturb=False))
    seeded, worker = _reuse(reordered, root, LEAF_A, tmp_path / "sa", _stub)
    assert seeded == len(reordered.pairs) and worker.solves == 0
    seeded, worker = _reuse(reordered, root, LEAF_B, tmp_path / "sb", _other_stub)
    assert seeded == len(some) and worker.solves == len(reordered.pairs) - len(some)
    # What leaf B reads back is its own solve, not leaf A's.
    fresh = SolvedSelections(reordered.reg, reordered.teams, _other_stub)
    for a, b in reordered.pairs:
        np.testing.assert_array_equal(worker.canonical(a, b).our_strategy,
                                      fresh.canonical(a, b).our_strategy)


def test_match_queue_backfill_skips_a_pool_that_changed(pool, pool_path, tmp_path, capsys) -> None:  # noqa: ANN001
    mod = load_tool("match_queue")
    store, tag = tmp_path / "selection-arm-a", f"{pool.sha256}|{LEAF_A}"
    _rust_written(pool, store, tag, _stub, pairs=[(0, 0)])
    config = tmp_path / "worker-config.json"
    config.write_bytes(json.dumps({"arms": [{"store": str(store), "tag": tag}],
                                   "pool": {"sha256": "another"}}).encode("utf-8"))
    assert mod.backfill_selection_content(config, str(pool_path), tmp_path / "c") == 0
    assert "changed since" in capsys.readouterr().err


def test_backfill_content_store_ignores_a_tag_without_a_leaf(pool, tmp_path) -> None:  # noqa: ANN001
    store = tmp_path / "s"
    _rust_written(pool, store, "sha-only", _stub, pairs=[(0, 1)])
    assert backfill_content_store(pool.reg, pool.teams, store, "sha-only", tmp_path / "c",
                                  pool.pairs) == 0
