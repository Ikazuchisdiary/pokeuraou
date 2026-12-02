"""M-SM (Milestone 1A): simultaneous-move MCTS with per-node RM+ below the deepening's root
(`rust/src/smnode.rs`, `rust/src/smmcts.rs`, `engine_deepen.deepen_move(search="sm")`).

On the stand-in leaf and Q (`tests/_exact_standins.py`, the same bits on every machine): an M-SM
read runs end to end on open, hidden-bench, faint and self-switch positions, answers in the
deepening's snapshot schema, reads the same tree to the bit on a fixed seed and batch, lets go
of every position it kept, and leaves ``search="deepen"`` (the default) the read it was."""

from __future__ import annotations

import numpy as np
import pytest

from pokeuraou import engine_deepen, humanplay
from pokeuraou.action_filter import narrow
from pokeuraou.chance import ChanceConfig

from .test_humanplay import pool  # noqa: F401 - the fixture
from .test_portdeepen import (  # noqa: F401 - the fixture
    _hidden_spreads,  # noqa: PLC2701
    _parting_shot_positions,  # noqa: PLC2701
    _positions,  # noqa: PLC2701
    _weak_positions,  # noqa: PLC2701
    served,
)

#: What two reads of one seed must agree on, to the bit.
KEYS = ("cells", "steps", "expanded", "refused", "fills", "nodes", "depth", "value", "x", "ys",
        "prices", "deep", "refusedCells", "replaced", "resumed")
SM_KEYS = ("sims", "leafEvals", "expansions", "cellsMade", "ttHits", "maxDepth", "rootValue", "rootX")


def _sm_read(pool, pos, me, leaf, cells, *, exact=True, spreads=None, sm=None, steps=None,  # noqa: ANN001, ANN202, F811
             **kwargs):  # noqa: ANN003
    """An M-SM read of side ``me`` on counted cells, its answer and its last snapshot."""
    ours = narrow(pool.reg, pos, 0, limit=6).actions
    theirs = narrow(pool.reg, pos, 1, limit=6).actions
    seen = steps if steps is not None else []
    got = humanplay.solve_move(pool.reg, pos, me, list(ours), list(theirs), spreads, leaf,
                               budget=ChanceConfig.matrix(), exact=exact, cells=cells,
                               progress=seen.append, search="sm",
                               sm={"batch": 8, "seed": 3, **(sm or {})}, **kwargs)
    return got, seen[-1].root.port


def _same(a: dict, b: dict) -> dict:
    """The keys on which two snapshots differ (empty: the same read)."""
    out = {k: (a[k], b[k]) for k in KEYS if a.get(k) != b.get(k)}
    out.update({f"sm.{k}": (a["sm"][k], b["sm"][k]) for k in SM_KEYS if a["sm"][k] != b["sm"][k]})
    return out


def test_an_sm_read_goes_below_the_root_and_reads_the_same_tree_twice(pool, served) -> None:  # noqa: ANN001, F811
    """An open read of each side: simulations ran, children were expanded by the Q, the tree
    went below depth 2, the answer is the deepening's schema (the root's LP on its prices), and
    the same seed and batch read the same tree to the bit. The positive control: another seed
    reads another tree."""
    moved = 0
    for pos in _positions(pool, 2, seed=5):
        for me in (0, 1):
            got, snap = _sm_read(pool, pos, me, served, 800)
            _again, twin = _sm_read(pool, pos, me, served, 800)
            assert snap["search"] == "sm"
            sm = snap["sm"]
            assert sm["sims"] > 0 and sm["expansions"] > 0 and sm["leafEvals"] > 0, sm
            assert snap["depth"] >= 3 and snap["expanded"] > 0 and snap["cells"] >= 800, snap["depth"]
            assert len(got.strategy) == len(snap["x"]) and abs(sum(got.strategy) - 1.0) < 1e-9
            assert got.deepened.expanded == snap["expanded"]
            assert _same(snap, twin) == {}, _same(snap, twin)
            _other, seed = _sm_read(pool, pos, me, served, 800, sm={"seed": 4})
            moved += bool(_same(snap, seed))
    assert moved >= 3, "another seed never moved the tree"


def test_an_sm_read_is_oriented_for_either_seat(pool, served) -> None:  # noqa: ANN001, F811
    """The two seats read one open game: side 1's root values are side 0's turned over
    (``flip``), so the two reads' values (side 1's prices are side 0's values negated) agree
    within the reads' noise. A flip done wrong reads side 1's cells as 1 - v and moves its value
    by the game's distance from a half."""
    for pos in _positions(pool, 3, seed=7):
        _zero, zero = _sm_read(pool, pos, 0, served, 1500)
        _one, one = _sm_read(pool, pos, 1, served, 1500)
        assert abs(zero["value"] + one["value"]) < 0.06, (zero["value"], one["value"])


def test_an_sm_read_of_a_hidden_bench_reads_every_completion(pool, served) -> None:  # noqa: ANN001, F811
    """A hidden read (K completions of side 1's bench): the root is the Bayesian game, M-SM picks
    every completion's cells, and the answer's replies are one per completion."""
    pos = _positions(pool, 1, seed=11)[0]
    spreads = _hidden_spreads(pool, pos)
    _got, snap = _sm_read(pool, pos, 0, served, 1500, exact=False, spreads=spreads)
    k = len(spreads[1])
    assert k > 1 and snap["classes"] == k and len(snap["ys"]) == k
    completions = {c[0] for c in snap["deep"]}
    assert len(completions) == k, (completions, k)
    _again, twin = _sm_read(pool, pos, 0, served, 1500, exact=False, spreads=spreads)
    assert _same(snap, twin) == {}


def test_an_sm_read_reads_on_after_a_faint_and_a_self_switch(pool, served) -> None:  # noqa: ANN001, F811
    """The deepening's replacements (IKA-476, IKA-477) on M-SM's cells: a faint's replacement node
    (``replaced``) and a self-switch's mid-turn replacement (``resumed``) are read on, and no
    branch is left owing a replacement."""
    replaced = resumed = owed = 0
    for pos in _weak_positions(pool, 2, seed=41):
        _got, snap = _sm_read(pool, pos, 0, served, 1500)
        replaced += int(snap["replaced"])
        owed += int(snap["owedBranches"])
    for pos in _parting_shot_positions(pool, 2, seed=43):
        _got, snap = _sm_read(pool, pos, 1, served, 1500)
        resumed += int(snap["resumed"])
    assert replaced > 0 and resumed > 0 and owed == 0, (replaced, resumed, owed)


def test_an_sm_read_lets_go_of_what_it_kept(pool, served) -> None:  # noqa: ANN001, F811
    """`smEnd` (the deepening's `deepenEnd`) follows every `smStart`: the port holds no read and
    as many positions after the reads as before. The positive control: a read's root is held
    while the read runs."""
    from pokeuraou import engine as engine_mod

    def counts() -> dict:
        return engine_mod.ask(pool.reg, lambda node: node._exchange({"kind": "deepenCounts"}))  # noqa: SLF001

    positions = _positions(pool, 2, seed=23)
    _sm_read(pool, positions[0], 0, served, 300)
    before = int(counts()["heldPositions"])
    for pos in positions:
        for me in (0, 1):
            _sm_read(pool, pos, me, served, 1000)
    after = counts()
    assert int(after["held"]) == 0 and int(after["heldPositions"]) == before
    seen: list[int] = []
    steps: list = []
    _sm_read(pool, positions[0], 0, served, 300, steps=steps)
    ours = narrow(pool.reg, positions[0], 0, limit=6).actions
    theirs = narrow(pool.reg, positions[0], 1, limit=6).actions
    humanplay.solve_move(pool.reg, positions[0], 0, list(ours), list(theirs), None, served,
                         budget=ChanceConfig.matrix(), exact=True, cells=300, search="sm",
                         progress=lambda step: seen.append(int(counts()["heldPositions"])))
    assert seen and max(seen) > before, (seen, before)
    assert int(counts()["heldPositions"]) == before


def test_a_read_is_run_by_its_own_kind(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """`deepenRun` refuses an M-SM read and `smRun` a deepening's, with a fault, and the read is
    kept (it runs on and is let go)."""
    from pokeuraou import engine as engine_mod

    def ask(msg: dict) -> dict:
        return engine_mod.ask(pool.reg, lambda node: node._exchange(msg))  # noqa: SLF001

    pos = _positions(pool, 1, seed=13)[0]
    ours = narrow(pool.reg, pos, 0, limit=6).actions
    theirs = narrow(pool.reg, pos, 1, limit=6).actions
    original = engine_deepen._run  # noqa: SLF001
    faults: dict[str, dict] = {}
    for kind, other in (("sm", "deepenRun"), ("deepen", "smRun")):

        def run_then_probe(reg, ident, *args, kind=kind, other=other, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
            faults[kind] = ask({"kind": other, "id": ident, "steps": 0})
            return original(reg, ident, *args, **kwargs)

        monkeypatch.setattr(engine_deepen, "_run", run_then_probe)
        got = humanplay.solve_move(pool.reg, pos, 0, list(ours), list(theirs), None, served,
                                   budget=ChanceConfig.matrix(), exact=True, cells=200, search=kind)
        assert got.deepened.expanded > 0, kind
    assert all("fault" in faults[k] for k in ("sm", "deepen")), faults
    assert int(ask({"kind": "deepenCounts"})["held"]) == 0


def test_search_deepen_is_the_read_without_the_setting(pool, served) -> None:  # noqa: ANN001, F811
    """``search="deepen"`` (and None, `engine_deepen.SEARCH`) is the deepening, to the bit."""
    for pos in _positions(pool, 2, seed=29):
        ours = narrow(pool.reg, pos, 0, limit=6).actions
        theirs = narrow(pool.reg, pos, 1, limit=6).actions
        reads = []
        for search in (None, "deepen"):
            steps: list = []
            got = humanplay.solve_move(pool.reg, pos, 0, list(ours), list(theirs), None, served,
                                       budget=ChanceConfig.matrix(), exact=True, cells=800,
                                       levels=4, progress=steps.append, search=search)
            snap = steps[-1].root.port
            assert "sm" not in snap and snap.get("search") is None
            reads.append((got.value, got.strategy.tolist(), snap["prices"], snap["cells"]))
        assert reads[0] == reads[1]


def test_a_condition_names_its_search() -> None:
    from pokeuraou import timematch

    plain = timematch.parse_condition("a:seconds=1")
    assert plain.search is None and "search" not in plain.describe()
    sm = timematch.parse_condition("b:seconds=1,search=sm,sm_batch=32,sm_k0=8")
    assert (sm.search, sm.sm_batch, sm.sm_k0) == ("sm", 32, 8)
    assert "search sm" in sm.describe() and "M-SM batch 32" in sm.describe()
    with pytest.raises(ValueError, match="search"):
        timematch.parse_condition("c:seconds=1,search=mcts")
    with pytest.raises(ValueError, match="sm_batch"):
        timematch.parse_condition("c:seconds=1,sm_batch=0")
    assert engine_deepen.sm_settings() == {"batch": engine_deepen.SM_BATCH, "k0": engine_deepen.SM_K0}
    assert engine_deepen.sm_settings(batch=None, k0=8, seed=3) == {"batch": engine_deepen.SM_BATCH, "k0": 8,
                                                                   "seed": 3}


def test_an_sm_read_on_the_wall_clock_stops_on_time(pool, served) -> None:  # noqa: ANN001, F811
    """On the wall clock (`humanplay.WallCost`) an M-SM read runs slices of wall time and stops
    near its budget."""
    import time

    pos = _positions(pool, 1, seed=31)[0]
    ours = narrow(pool.reg, pos, 0, limit=6).actions
    theirs = narrow(pool.reg, pos, 1, limit=6).actions
    started = time.perf_counter()
    got = humanplay.solve_move(pool.reg, pos, 0, list(ours), list(theirs), None, served,
                               budget=ChanceConfig.matrix(), exact=True, cells=600,
                               cost=humanplay.WallCost(time.perf_counter()), search="sm")
    took = time.perf_counter() - started
    assert got.deepened.steps > 0 and np.isfinite(got.value)
    assert took < 5.0, took
