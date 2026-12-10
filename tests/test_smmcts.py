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
SM_KEYS = ("sims", "leafEvals", "expansions", "cellsMade", "ttHits", "maxDepth", "rootValue", "rootX",
           "anchored", "anchorMean", "anchorAbsMean", "anchorClamped", "waits", "depthHist", "still")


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
    by the game's distance from a half, so at least one position is 0.15 or more from a half
    (a sign error cannot hide near it)."""
    # Near a finished game: side 1's bench fainted, its two on the field at 30% (side 0's value
    # about 0.95). Its seats agree within 0.02 at 6000 cells (0.1 at 1500: the reads' noise).
    lopsided = _positions(pool, 2, seed=17)[1]
    for mon in lopsided.sides[1].pokemon:
        if mon.active_index is None:
            mon.hp, mon.fainted = 0, True
        else:
            mon.hp = max(1, int(mon.maxhp * 0.3))
    far = 0.0
    for pos, cells in [(pos, 1500) for pos in _positions(pool, 3, seed=7)] + [(lopsided, 6000)]:
        _zero, zero = _sm_read(pool, pos, 0, served, cells)
        _one, one = _sm_read(pool, pos, 1, served, cells)
        assert abs(zero["value"] + one["value"]) < 0.06, (zero["value"], one["value"])
        far = max(far, abs(zero["value"] - 0.5))
    assert far >= 0.15, f"every position is within {far:.3f} of a half: a flip error could hide"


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
    assert all(faults[k].get("err", {}).get("class") == "fault" for k in ("sm", "deepen")), faults
    assert not any("fault" in faults[k] for k in ("sm", "deepen")), faults  # protocol 3: no legacy key
    assert int(ask({"kind": "deepenCounts"})["held"]) == 0


def test_the_read_without_the_setting_is_msm_and_deepen_stays_the_deepening(pool, served) -> None:  # noqa: ANN001, F811
    """None (`engine_deepen.SEARCH`) is M-SM, to the bit; ``search="deepen"`` (named, for
    legacy comparisons) is the deepening, which reads no M-SM tree."""
    assert engine_deepen.SEARCH == "sm"
    for pos in _positions(pool, 2, seed=29):
        ours = narrow(pool.reg, pos, 0, limit=6).actions
        theirs = narrow(pool.reg, pos, 1, limit=6).actions
        reads = []
        snaps = {}
        for search in (None, "sm", "deepen"):
            steps: list = []
            got = humanplay.solve_move(pool.reg, pos, 0, list(ours), list(theirs), None, served,
                                       budget=ChanceConfig.matrix(), exact=True, cells=800,
                                       levels=4, progress=steps.append, search=search)
            snaps[search] = snap = steps[-1].root.port
            reads.append((got.value, got.strategy.tolist(), snap["prices"], snap["cells"]))
        assert "sm" in snaps[None] and "sm" in snaps["sm"]
        assert "sm" not in snaps["deepen"] and snaps["deepen"].get("search") is None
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
    assert engine_deepen.sm_settings() == {"batch": engine_deepen.SM_BATCH, "k0": engine_deepen.SM_K0,
                                           "anchorQ": engine_deepen.SM_ANCHOR,
                                           "pipe": engine_deepen.SM_PIPE,
                                           "asyncOracle": engine_deepen.SM_ASYNC_ORACLE,
                                           "lanes": engine_deepen.SM_LANES}
    assert engine_deepen.sm_settings(batch=None, k0=8, seed=3) == {
        "batch": engine_deepen.SM_BATCH, "k0": 8, "anchorQ": True,
        "pipe": engine_deepen.SM_PIPE, "asyncOracle": engine_deepen.SM_ASYNC_ORACLE,
        "lanes": engine_deepen.SM_LANES, "seed": 3}
    assert engine_deepen.sm_settings(anchor=False)["anchorQ"] is False
    off = timematch.parse_condition("d:seconds=1,search=sm,sm_anchor=off")
    assert off.sm_anchor is False and "M-SM anchor off" in off.describe()
    assert timematch.parse_condition("e:seconds=1,sm_anchor=on").sm_anchor is True
    assert timematch.parse_condition("f:seconds=1").sm_anchor is None


def test_a_condition_names_its_vp_temperature() -> None:
    """``vp_temp=T`` reaches `smStart`'s ``sm.vpTemp`` through the agent (Milestone 2A-2)."""
    from pokeuraou import timematch

    plain = timematch.parse_condition("a:seconds=1,search=sm,sm_prior=vp")
    assert plain.vp_temp is None and "vp temperature" not in plain.describe()
    cooled = timematch.parse_condition("b:seconds=1,search=sm,sm_prior=vp,vp_temp=0.5")
    assert cooled.vp_temp == 0.5 and "vp temperature 0.5" in cooled.describe()
    for bad in ("0", "-1", "nan", "inf"):
        with pytest.raises(ValueError, match="vp_temp"):
            timematch.parse_condition(f"c:seconds=1,vp_temp={bad}")
    assert "vpTemp" not in engine_deepen.sm_settings(prior="vp")
    assert engine_deepen.sm_settings(prior="vp", vp_temp=0.5)["vpTemp"] == 0.5
    assert "vpTemp" not in engine_deepen.sm_settings(vp_temp=None)
    with pytest.raises(ValueError, match="vp_temp"):
        engine_deepen.sm_settings(vp_temp=0.0)
    from pokeuraou.regulation import load_regulation

    match = timematch.Match(reg=load_regulation("gen9championsvgc2026regmc"), evaluate=None,
                            leaf_name="x", rank_fill="q-nocover", bench_drop="none", tested=cooled,
                            other=plain, seed=0, max_turns=1)
    assert match.agent(cooled).sm_vp_temp == 0.5 and match.agent(plain).sm_vp_temp is None


def test_the_vp_temperature_reaches_the_port_and_moves_the_tree(pool, vp_served) -> None:  # noqa: ANN001, F811
    """``vp_temp`` is the port's ``vpTemp`` (its echo), and a cooler softmax reads another tree
    than the default 1 (the positive control: the knob is read, not only echoed)."""
    pos = _positions(pool, 1, seed=61)[0]
    _a, warm = _sm_read(pool, pos, 0, vp_served, 600, sm={"prior": "vp"})
    _b, cool = _sm_read(pool, pos, 0, vp_served, 600, sm={"prior": "vp", "vp_temp": 0.25})
    _c, again = _sm_read(pool, pos, 0, vp_served, 600, sm={"prior": "vp", "vp_temp": 0.25})
    assert warm["sm"]["vpTemp"] == 1.0 and cool["sm"]["vpTemp"] == 0.25
    assert _same(cool, again) == {}, "the same temperature reads the same tree"
    assert _same(warm, cool) != {}, "the temperature changed nothing in the tree"


def test_an_sm_read_on_the_wall_clock_stops_on_time(pool, served) -> None:  # noqa: ANN001, F811
    """On the wall clock (`deepen.WallBudget`) an M-SM read runs slices of wall time and stops
    near its budget."""
    import time

    from pokeuraou.deepen import WallBudget

    pos = _positions(pool, 1, seed=31)[0]
    ours = narrow(pool.reg, pos, 0, limit=6).actions
    theirs = narrow(pool.reg, pos, 1, limit=6).actions
    started = time.perf_counter()
    got = humanplay.solve_move(pool.reg, pos, 0, list(ours), list(theirs), None, served,
                               budget=ChanceConfig.matrix(), exact=True,
                               search_budget=WallBudget(ms=600.0, start=time.perf_counter()),
                               search="sm")
    took = time.perf_counter() - started
    assert got.deepened.steps > 0 and np.isfinite(got.value)
    assert took < 5.0, took


def test_the_q_anchor_moves_the_first_play_values_and_can_be_turned_off(pool, served) -> None:  # noqa: ANN001, F811
    """``anchorQ`` (on by default): every expansion's first-play values were shifted to its leaf
    (``anchored`` counts them, the mean shift is off zero on the stand-in Q), and the read with
    it off anchors none and reads another tree."""
    pos = _positions(pool, 1, seed=37)[0]
    _on, on = _sm_read(pool, pos, 0, served, 1000)
    _off, off = _sm_read(pool, pos, 0, served, 1000, sm={"anchor": False})
    assert on["sm"]["anchorQ"] is True and off["sm"]["anchorQ"] is False
    assert on["sm"]["anchored"] == on["sm"]["expansions"] > 0, on["sm"]
    assert on["sm"]["anchorAbsMean"] > 0.0
    assert off["sm"]["anchored"] == 0 and off["sm"]["anchorAbsMean"] == 0.0
    assert _same(on, off), "the anchor changed nothing"


def test_an_sm_read_is_the_same_tree_on_one_thread_and_on_four(pool, served) -> None:  # noqa: ANN001, F811
    """The batch's turns, expansions and leaf encodings on the port's cell pool (Milestone 1C):
    four threads read the same tree as one, to the bit, on open, hidden, faint and self-switch
    positions. The positive controls: the four-thread port ran maps on its pool, with items
    off the asking thread; the one-thread port ran none."""
    from pokeuraou import engine as engine_mod
    from pokeuraou import engine_client

    def parallel() -> dict:
        return engine_mod.ask(pool.reg, lambda node: node.parallel())

    open_ = _positions(pool, 2, seed=47)
    hidden = open_[0]
    cases = [(pos, me, None) for pos in open_ for me in (0, 1)]
    cases += [(pos, 0, None) for pos in _weak_positions(pool, 1, seed=41)]
    cases += [(pos, 1, None) for pos in _parting_shot_positions(pool, 1, seed=43)]
    cases.append((hidden, 0, _hidden_spreads(pool, hidden)))
    # A batch of 48: its leaves (more than `LEAF_PAR_MIN`) are encoded on the pool too.
    sm = {"batch": 48}
    before = engine_client.port_threads()
    reads: dict[int, list] = {}
    counted: dict[int, dict] = {}
    try:
        for threads in (1, 4):
            engine_client.set_port_threads(threads)
            reads[threads] = []
            for pos, me, spreads in cases:
                got, snap = _sm_read(pool, pos, me, served, 1200, exact=spreads is None, spreads=spreads,
                                     sm=sm)
                reads[threads].append((got.strategy.tolist(), got.value, snap))
            counted[threads] = parallel()
    finally:
        engine_client.set_port_threads(before)
    for (s1, v1, one), (s4, v4, four) in zip(reads[1], reads[4], strict=True):
        assert _same(one, four) == {}, _same(one, four)
        assert s1 == s4 and v1 == v4
        assert one["sm"]["threads"] == 1 and four["sm"]["threads"] == 4
        assert one["sm"]["sims"] > 0 and one["sm"]["expansions"] > 0
    assert sum(int(r[2]["replaced"]) for r in reads[1]) > 0
    assert sum(int(r[2]["resumed"]) for r in reads[1]) > 0
    assert counted[4]["threads"] == 4 and counted[4]["maps"] > 0 and counted[4]["offMain"] > 0, counted[4]
    assert counted[1]["maps"] == 0, counted[1]


def test_a_thread_count_is_a_number_or_a_preset(monkeypatch) -> None:  # noqa: ANN001
    """``--threads`` and a condition's ``threads=`` take a count, ``physical`` (the physical
    cores, half the logical ones without psutil) or ``all`` (every logical core)."""
    import builtins
    import os
    import sys

    from pokeuraou import timematch

    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    assert humanplay.thread_count("3") == 3 and humanplay.thread_count(5) == 5
    assert humanplay.thread_count("all") == 16 and humanplay.thread_count(" ALL ") == 16
    fake = type(sys)("psutil")
    fake.cpu_count = lambda logical=True: 16 if logical else 8
    monkeypatch.setitem(sys.modules, "psutil", fake)
    assert humanplay.thread_count("physical") == 8
    fake.cpu_count = lambda logical=True: None
    assert humanplay.thread_count("physical") == 8
    real_import = builtins.__import__

    def no_psutil(name, *args, **kwargs):  # noqa: ANN001, ANN002, ANN003, ANN202
        if name == "psutil":
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_psutil)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert humanplay.physical_cores() == 3
    monkeypatch.setattr(os, "cpu_count", lambda: None)
    assert humanplay.physical_cores() == 1 and humanplay.thread_count("all") == 1
    for bad in ("0", "-2", "many", ""):
        with pytest.raises(ValueError, match="threads"):
            humanplay.thread_count(bad)
    monkeypatch.setattr(os, "cpu_count", lambda: 12)
    assert timematch.parse_condition("a:seconds=1,threads=all").threads == 12
    assert timematch.parse_condition("a:seconds=1,threads=2").threads == 2


@pytest.fixture(scope="module")
def vp_served(pool):  # noqa: ANN001, ANN201, F811
    """The stand-in server with the exact leaf, the exact Q and an exact VPQ arm's policy road
    (Milestone 2A-1), the Q and the VPQ installed."""
    from pokeuraou import qrank, vpq
    from pokeuraou.encode import Encoder
    from pokeuraou.inference import RemoteValue
    from pokeuraou.stubs import serve

    from ._exact_standins import ExactQStub, ExactVPStub, exact_leaf

    encoder = Encoder(pool.reg)
    fingerprint = encoder.vocab.fingerprint()
    server, address = serve({"value": exact_leaf}, arms={"value": ["exact.pt"]},
                            q_models={"qstub": ExactQStub(fingerprint)},
                            vp_models={"vpstub": ExactVPStub(fingerprint)})
    leaf = RemoteValue(address, "value", Encoder(pool.reg))
    q_model = qrank.RemoteQ(address, "qstub", encoder)
    vp_model = vpq.RemoteVP(address, "vpstub", encoder)
    saved_q, saved_vp = dict(qrank._INSTALLED), dict(vpq._INSTALLED)  # noqa: SLF001
    qrank.install(q_model)
    vpq.install(vp_model)
    yield leaf
    qrank._INSTALLED.clear()  # noqa: SLF001
    qrank._INSTALLED.update(saved_q)  # noqa: SLF001
    vpq._INSTALLED.clear()  # noqa: SLF001
    vpq._INSTALLED.update(saved_vp)  # noqa: SLF001
    for model in (q_model, vp_model, leaf):
        model.close()
    server.shutdown()
    server.server_close()


def test_the_vp_prior_reads_the_same_tree_on_one_thread_and_on_four(pool, vp_served) -> None:  # noqa: ANN001, F811
    """Milestone 2A-1: with ``prior="vp"`` an expansion ranks the pools by the VPQ arm's policy
    logits (no Q matrix, no anchoring: the cells start at the node's leaf), and four threads read
    the same tree as one, to the bit, on open, hidden, faint and self-switch positions. The
    positive controls: the vp reads asked the server and anchored nothing, and the Q prior's
    read of the same position is another tree."""
    from pokeuraou import engine_client

    open_ = _positions(pool, 2, seed=53)
    hidden = open_[0]
    cases = [(pos, me, None) for pos in open_ for me in (0, 1)]
    cases += [(pos, 0, None) for pos in _weak_positions(pool, 1, seed=41)]
    cases += [(pos, 1, None) for pos in _parting_shot_positions(pool, 1, seed=43)]
    cases.append((hidden, 0, _hidden_spreads(pool, hidden)))
    sm = {"batch": 48, "prior": "vp"}
    before = engine_client.port_threads()
    reads: dict[int, list] = {}
    try:
        for threads in (1, 4):
            engine_client.set_port_threads(threads)
            reads[threads] = []
            for pos, me, spreads in cases:
                got, snap = _sm_read(pool, pos, me, vp_served, 1200, exact=spreads is None, spreads=spreads,
                                     sm=sm)
                reads[threads].append((got.strategy.tolist(), got.value, snap))
    finally:
        engine_client.set_port_threads(before)
    for (s1, v1, one), (s4, v4, four) in zip(reads[1], reads[4], strict=True):
        assert _same(one, four) == {}, _same(one, four)
        assert s1 == s4 and v1 == v4
        assert one["sm"]["prior"] == "vp" and one["sm"]["vpTemp"] == 1.0
        assert one["sm"]["sims"] > 0 and one["sm"]["expansions"] > 0
        assert one["sm"]["anchored"] == 0 and one["qRequests"] > 0
    _q, by_q = _sm_read(pool, open_[0], 0, vp_served, 1200, sm={"batch": 48})
    assert by_q["sm"]["prior"] == "q" and by_q["sm"]["anchored"] > 0
    assert _same(reads[1][0][2], by_q), "the vp prior read the Q's tree"


def test_the_vp_overlap_reads_the_same_tree_as_the_serial_batch(pool, vp_served) -> None:  # noqa: ANN001, F811
    """A batch's vp expansions started before its turns (``overlap``, the default) read the same
    tree to the bit as the batch that asks after its leaves (``overlap: false``), on one thread
    and on four. The positive controls: the overlapped reads started expansions early and the
    serial ones never did; the VPQ's V of every expanded node was held to its leaf (the stand-in's
    V is the exact leaf, so they agree), and another seed reads another tree."""
    from pokeuraou import engine_client

    cases = [(pos, me) for pos in _positions(pool, 2, seed=71) for me in (0, 1)]
    cases.append((_weak_positions(pool, 1, seed=41)[0], 0))
    before = engine_client.port_threads()
    try:
        for threads in (1, 4):
            engine_client.set_port_threads(threads)
            for pos, me in cases:
                _a, on = _sm_read(pool, pos, me, vp_served, 1200, sm={"batch": 32, "prior": "vp"})
                _b, off = _sm_read(pool, pos, me, vp_served, 1200,
                                   sm={"batch": 32, "prior": "vp", "overlap": False})
                assert _same(on, off) == {}, _same(on, off)
                assert _a.strategy.tolist() == _b.strategy.tolist() and _a.value == _b.value
                assert on["sm"]["overlap"] is True and off["sm"]["overlap"] is False
                assert on["sm"]["overlapped"] > 0 and off["sm"]["overlapped"] == 0
                assert on["sm"]["vpLeafChecked"] == on["sm"]["expansions"] > 0
                assert on["sm"]["vpLeafMaxDiff"] < 1e-6, on["sm"]["vpLeafMaxDiff"]
    finally:
        engine_client.set_port_threads(before)
    pos, me = cases[0]
    _c, seed = _sm_read(pool, pos, me, vp_served, 1200, sm={"batch": 32, "prior": "vp", "seed": 4})
    _d, base = _sm_read(pool, pos, me, vp_served, 1200, sm={"batch": 32, "prior": "vp"})
    assert _same(seed, base), "another seed read the same tree"


def test_the_q_prior_overlaps_nothing(pool, served) -> None:  # noqa: ANN001, F811
    """The Q prior starts no expansion early and checks no V: its reads are the ones before."""
    pos = _positions(pool, 1, seed=73)[0]
    _got, snap = _sm_read(pool, pos, 0, served, 600)
    assert snap["sm"]["overlapped"] == 0 and snap["sm"]["vpLeafChecked"] == 0


def test_the_vp_prior_needs_a_server_and_takes_only_q_or_vp(pool, vp_served) -> None:  # noqa: ANN001, F811
    from pokeuraou import engine_lp

    with pytest.raises(ValueError, match="prior"):
        engine_deepen.sm_settings(prior="pairwise")
    assert "prior" not in engine_deepen.sm_settings()
    pos = _positions(pool, 1, seed=59)[0]
    with pytest.raises(engine_lp.EngineFault, match="vpTemp"):
        _sm_read(pool, pos, 0, vp_served, 200, sm={"prior": "vp", "vpTemp": -1.0})


# ---------------------------------------------------------------------------------------------
# Milestone 3-A: information sets below a hidden root (``info_set``)
# ---------------------------------------------------------------------------------------------

#: What an information-set read's snapshot adds, compared to the bit like `SM_KEYS`.
IS_KEYS = ("isSets", "isMembers", "isSharedNodes", "isMultiTypeVisits", "isSharedExpanded", "isReveals",
           "isRevealedSets", "isFalseMerges", "isMinorityVisits", "isUnmappedCells", "isReplaceNodes")


def _hidden_of(pool, pos, side: int, k: int | None = None) -> dict:  # noqa: ANN001, F811
    """Side ``side``'s bench hidden (its first ``k`` completions, uneven weights renormalised),
    the other side open."""
    import dataclasses

    from pokeuraou.hidden import completions

    comps = completions(pool.reg, pos, side, list(pool.teams[side].sets))[:k]
    raw = np.arange(1, len(comps) + 1, dtype=np.float64)
    raw /= raw.sum()
    comps = [dataclasses.replace(c, weight=float(w)) for c, w in zip(comps, raw, strict=True)]
    return {side: comps, 1 - side: humanplay.open_spreads(pos)[1 - side]}


def _is_cases(pool) -> list:  # noqa: ANN001, F811
    """Hidden reads of either seat (the other side's bench hidden), at K = 3 and K = 6."""
    pos = _positions(pool, 2, seed=67)
    return [(pos[0], 0, 3), (pos[0], 0, None), (pos[1], 1, 3), (pos[1], 1, None)]


def test_information_sets_share_nodes_below_a_hidden_root(pool, vp_served) -> None:  # noqa: ANN001, F811
    """On hidden benches (K = 3 and 6, either seat, the Q and the vp priors) the read with
    information sets is on (``isOn``), puts the completions' nodes of one public state in one set
    (``isSharedNodes`` > 0, more than one member a set on average), meets reveals (a hidden
    Pokemon sent in) and no set holds members that show different Pokemon (``isFalseMerges``).
    The positive control: the same read with them off makes no set, and reads another tree."""
    for prior, leaf in (("q", vp_served), ("vp", vp_served)):
        for pos, me, k in _is_cases(pool):
            spreads = _hidden_of(pool, pos, 1 - me, k)
            kn = len(spreads[1 - me])
            assert kn == (k or 6), kn
            sm = {"prior": prior} if prior == "vp" else {}
            _on, on = _sm_read(pool, pos, me, leaf, 1500, exact=False, spreads=spreads,
                               sm={**sm, "info_set": True})
            _off, off = _sm_read(pool, pos, me, leaf, 1500, exact=False, spreads=spreads, sm=sm)
            s = on["sm"]
            assert s["infoSet"] is True and s["isOn"] is True, s
            assert s["isSharedNodes"] > 0 and s["isAvgTypesPerNode"] > 1.0, s
            assert s["isMembers"] == s["nodes"] - 1, s
            assert s["isFalseMerges"] == 0, s
            assert off["sm"]["infoSet"] is False and off["sm"]["isSets"] == 0
            assert _same(on, off), "the information sets changed nothing"


def test_information_sets_separate_a_revealed_pokemon(pool, served) -> None:  # noqa: ANN001, F811
    """A hidden Pokemon sent in shows its species: the completions that put another one there are
    another public state. On every read some sets hold a member that has seen a hidden Pokemon
    (``isRevealedSets``), none holds two members showing different ones (``isFalseMerges``), and
    a set after a reveal holds fewer completions than one before any (the reveal names the
    species, and only the completions that put it there stay together). The root's cells two
    completions resolved mostly reach a shared set (an action that reveals nothing is one public
    state for them)."""
    for pos, me, k in _is_cases(pool):
        spreads = _hidden_of(pool, pos, 1 - me, k)
        _got, snap = _sm_read(pool, pos, me, served, 3000, exact=False, spreads=spreads,
                              sm={"info_set": True})
        s = snap["sm"]
        assert s["isFalseMerges"] == 0, s
        assert s["isReveals"] > 0 and s["isRevealedSets"] > 0, s
        assert s["isRevealedTypesPerNode"] < s["isHiddenTypesPerNode"], s
        assert s["isRootCellsShared"] >= 0.6 * s["isRootCellsMultiType"] > 0, s


def test_information_sets_on_an_open_root_read_the_same_tree(pool, served) -> None:  # noqa: ANN001, F811
    """K = 1 (an open position): ``info_set`` on reads the tree it reads off, to the bit, on either
    seat (no set is made)."""
    for pos in _positions(pool, 2, seed=71):
        for me in (0, 1):
            got_off, off = _sm_read(pool, pos, me, served, 800)
            got_on, on = _sm_read(pool, pos, me, served, 800, sm={"info_set": True})
            assert on["sm"]["infoSet"] is True and on["sm"]["isOn"] is False and on["sm"]["isSets"] == 0
            assert _same(off, on) == {}, _same(off, on)
            assert got_off.strategy.tolist() == got_on.strategy.tolist() and got_off.value == got_on.value


def test_information_sets_read_the_same_tree_on_one_thread_and_on_four(pool, vp_served) -> None:  # noqa: ANN001, F811
    """With ``info_set`` on, four threads read the same tree as one, to the bit, on hidden
    benches of either seat with the Q and the vp priors; and the port holds as many positions
    after the reads as before."""
    from pokeuraou import engine as engine_mod
    from pokeuraou import engine_client

    def counts() -> dict:
        return engine_mod.ask(pool.reg, lambda node: node._exchange({"kind": "deepenCounts"}))  # noqa: SLF001

    cases = [(pos, me, _hidden_of(pool, pos, 1 - me, k)) for pos, me, k in _is_cases(pool)]
    before = engine_client.port_threads()
    reads: dict[int, list] = {}
    held = None
    try:
        for threads in (1, 4):
            engine_client.set_port_threads(threads)
            reads[threads] = []
            for prior, leaf in (("q", vp_served), ("vp", vp_served)):
                for pos, me, spreads in cases:
                    sm = {"batch": 48, "info_set": True, **({"prior": "vp"} if prior == "vp" else {})}
                    got, snap = _sm_read(pool, pos, me, leaf, 1200, exact=False, spreads=spreads, sm=sm)
                    reads[threads].append((got.strategy.tolist(), got.value, snap))
                    if held is None:
                        held = int(counts()["heldPositions"])
    finally:
        engine_client.set_port_threads(before)
    for (s1, v1, one), (s4, v4, four) in zip(reads[1], reads[4], strict=True):
        assert _same(one, four) == {}, _same(one, four)
        assert {k: one["sm"][k] for k in IS_KEYS} == {k: four["sm"][k] for k in IS_KEYS}
        assert s1 == s4 and v1 == v4
        assert one["sm"]["isSharedNodes"] > 0
        assert one["sm"]["threads"] == 1 and four["sm"]["threads"] == 4
    after = counts()
    assert int(after["held"]) == 0 and int(after["heldPositions"]) == held, (after, held)


def test_a_condition_names_its_information_sets() -> None:
    """``sm_is=on|off`` reaches the agent and `smStart`'s ``sm.infoSet`` (Milestone 3-A); written
    only when on."""
    from pokeuraou import timematch

    plain = timematch.parse_condition("a:seconds=1,search=sm")
    assert plain.sm_info_set is None and "information sets" not in plain.describe()
    on = timematch.parse_condition("b:seconds=1,search=sm,sm_is=on")
    off = timematch.parse_condition("c:seconds=1,search=sm,sm_is=off")
    assert on.sm_info_set is True and "M-SM information sets on" in on.describe()
    assert off.sm_info_set is False and "M-SM information sets off" in off.describe()
    with pytest.raises(ValueError, match="switch"):
        timematch.parse_condition("d:seconds=1,sm_is=maybe")
    assert "infoSet" not in engine_deepen.sm_settings()
    assert "infoSet" not in engine_deepen.sm_settings(info_set=False)
    assert engine_deepen.sm_settings(info_set=True)["infoSet"] is True
    from pokeuraou.regulation import load_regulation

    match = timematch.Match(reg=load_regulation("gen9championsvgc2026regmc"), evaluate=None,
                            leaf_name="x", rank_fill="q-nocover", bench_drop="none", tested=on,
                            other=plain, seed=0, max_turns=1)
    assert match.agent(on).sm_info_set is True and match.agent(plain).sm_info_set is None


def test_mid_turn_replacements_scored_together_read_the_same_tree(pool, monkeypatch) -> None:  # noqa: ANN001, F811
    """Phase C-2: a batch's mid-turn replacements (Parting Shot's pauses) are scored together, in
    requests packed by graph bucket (`deepen::score_resume`). With `POKEURAOU_REPLACEMENT_PACK=0`
    each pause is its own request, as before. On a per-row stand-in leaf the read is the same tree
    to the bit, on one thread and on four; the control that the packing ran: fewer requests, the
    same rows."""
    from pokeuraou import engine_client, qrank
    from pokeuraou.encode import Encoder
    from pokeuraou.inference import RemoteValue
    from pokeuraou.stubs import serve

    from ._exact_standins import ExactQStub, exact_leaf

    encoder = Encoder(pool.reg)
    asked: list[int] = []

    def counted(arrays: dict, rows: int) -> np.ndarray:
        asked.append(rows)
        return exact_leaf(arrays, rows)

    server, address = serve({"value": counted}, arms={"value": ["exact.pt"]},
                            q_models={"qstub": ExactQStub(encoder.vocab.fingerprint())})
    leaf = RemoteValue(address, "value", Encoder(pool.reg))
    q = qrank.RemoteQ(address, "qstub", encoder)
    saved = dict(qrank._INSTALLED)  # noqa: SLF001
    qrank.install(q)
    positions = _parting_shot_positions(pool, 2, seed=43)
    try:
        reads: dict[tuple[str, int], list] = {}
        for pack in ("1", "0"):
            monkeypatch.setenv("POKEURAOU_REPLACEMENT_PACK", pack)
            for threads in (1, 4):
                humanplay.use_threads(threads)
                engine_client.reset()
                before = len(asked)
                snaps = [_sm_read(pool, pos, 1, leaf, 1500)[1] for pos in positions]
                reads[pack, threads] = [snaps, asked[before:]]
    finally:
        humanplay.use_threads(1)
        engine_client.reset()
        qrank._INSTALLED.clear()  # noqa: SLF001
        qrank._INSTALLED.update(saved)  # noqa: SLF001
        q.close()
        leaf.close()
        server.shutdown()
        server.server_close()
    assert sum(int(s["resumed"]) for s in reads["1", 1][0]) > 0, "no mid-turn replacement was read"
    for key, (snaps, _rows) in reads.items():
        for a, b in zip(reads["0", 1][0], snaps, strict=True):
            assert _same(a, b) == {}, key
    packed, alone = reads["1", 1][1], reads["0", 1][1]
    assert sum(packed) == sum(alone)
    # The packing of the pauses themselves (`resumeRequests`; the switch packs IKA-473's
    # replacement jobs too).
    resumed = {key: sum(int(s["sm"]["resumeRequests"]) for s in snaps)
               for key, (snaps, _rows) in reads.items()}
    assert 0 < resumed["1", 1] < resumed["0", 1], resumed


def test_a_condition_names_its_pipe() -> None:
    """``sm_pipe=1|2`` reaches the agent and `smStart`'s ``sm.pipe``, written only when 2 (the
    port's default, one batch at a time, is the setting left out)."""
    from pokeuraou import timematch

    plain = timematch.parse_condition("a:seconds=1,search=sm")
    assert plain.sm_pipe is None and "pipe" not in plain.describe()
    assert "sm_pipe" not in plain.to_json()
    piped = timematch.parse_condition("b:seconds=1,search=sm,sm_pipe=2")
    assert piped.sm_pipe == 2 and "M-SM pipe 2" in piped.describe()
    assert piped.to_json()["sm_pipe"] == 2
    assert timematch.parse_condition("c:seconds=1,sm_pipe=1").sm_pipe == 1
    for bad in ("0", "3", "x", "1.5", "-1"):
        with pytest.raises(ValueError, match="sm_pipe"):
            timematch.parse_condition(f"d:seconds=1,sm_pipe={bad}")
    assert engine_deepen.sm_settings()["pipe"] == engine_deepen.SM_PIPE
    assert "pipe" not in engine_deepen.sm_settings(pipe=1)
    assert engine_deepen.sm_settings(pipe=2)["pipe"] == 2
    for bad in (0, 3):
        with pytest.raises(ValueError, match="pipe"):
            engine_deepen.sm_settings(pipe=bad)
    from pokeuraou.regulation import load_regulation

    match = timematch.Match(reg=load_regulation("gen9championsvgc2026regmc"), evaluate=None,
                            leaf_name="x", rank_fill="q-nocover", bench_drop="none", tested=piped,
                            other=plain, seed=0, max_turns=1)
    assert match.agent(piped).sm_pipe == 2 and match.agent(plain).sm_pipe is None


def test_a_pipelined_read_is_one_tree_a_seed_and_lands_everything(pool, vp_served) -> None:  # noqa: ANN001, F811
    """``pipe: 2`` (a batch's leaves and vp expansions with the server, on a second connection,
    while the next batch is selected and its turns resolved) reads one tree a seed: twice the
    same, and the same on one thread and on four, on open, faint, self-switch and hidden
    positions, for either prior. ``pipe: 1`` is the read without the setting, to the bit. The
    positive controls: the pipelined reads read another tree than one batch at a time, and with
    the vp prior every expanded node's V was still held to its leaf (each expansion read the
    reply its own batch sent)."""
    from pokeuraou import engine_client

    open_ = _positions(pool, 2, seed=83)
    cases = [(pos, me, None) for pos in open_ for me in (0, 1)]
    cases += [(pos, 0, None) for pos in _weak_positions(pool, 1, seed=41)]
    cases += [(pos, 1, None) for pos in _parting_shot_positions(pool, 1, seed=43)]
    cases.append((open_[0], 0, _hidden_spreads(pool, open_[0])))
    before = engine_client.port_threads()
    reads: dict[int, list] = {}
    differs = 0
    try:
        for threads in (1, 4):
            engine_client.set_port_threads(threads)
            reads[threads] = []
            for prior in ("vp", "q"):
                for pos, me, spreads in cases:
                    def read(**more):  # noqa: ANN003, ANN202
                        return _sm_read(pool, pos, me, vp_served, 1200, exact=spreads is None,  # noqa: B023
                                        spreads=spreads, sm={"batch": 16, "prior": prior, **more})  # noqa: B023
                    got1, one = read(pipe=1)
                    assert "pipe" not in one["sm"]
                    got2, two = read()
                    _g, two_named = read(pipe=2)
                    assert _same(two, two_named) == {}, _same(two, two_named)
                    _h, again = read(pipe=2)
                    assert _same(two, again) == {}, _same(two, again)
                    assert got2.strategy.tolist() == _h.strategy.tolist() and got2.value == _h.value
                    assert two["sm"]["pipe"] == 2 and two["sm"]["sims"] > 0
                    assert two["sm"]["expansions"] > 0 and two["sm"]["leafEvals"] > 0
                    assert 0 <= two["sm"]["pipeWaits"] <= two["sm"]["still"]
                    if prior == "vp":
                        assert two["sm"]["vpLeafChecked"] == two["sm"]["expansions"]
                        assert two["sm"]["vpLeafMaxDiff"] < 1e-6, two["sm"]["vpLeafMaxDiff"]
                    differs += _same(one, two) != {}
                    assert np.isfinite(got1.value) and np.isfinite(got2.value)
                    reads[threads].append((got2.strategy.tolist(), got2.value, two))
    finally:
        engine_client.set_port_threads(before)
    for (s1, v1, one), (s4, v4, four) in zip(reads[1], reads[4], strict=True):
        assert _same(one, four) == {}, _same(one, four)
        assert s1 == s4 and v1 == v4
    assert differs > 0, "every pipelined read was the one-at-a-time read: nothing overlapped"


def test_a_condition_names_its_oracle_clock_and_skip_done() -> None:
    """``sm_oracle_free_ms`` / ``sm_oracle_ms`` / ``sm_skip_done`` reach the agent and
    `smStart`'s ``sm`` (``oracleFreeMs``, ``oracleMs``, ``skipDone``), each written only when
    named, so a condition without them reads and records as before."""
    from pokeuraou import timematch
    from pokeuraou.regulation import load_regulation

    plain = timematch.parse_condition("a:seconds=1,search=sm")
    assert (plain.sm_oracle_free_ms, plain.sm_oracle_ms, plain.sm_skip_done) == (None, None, None)
    assert "M-SM oracle" not in plain.describe() and "skip done" not in plain.describe()
    assert not {"sm_oracle_free_ms", "sm_oracle_ms", "sm_skip_done"} & set(plain.to_json())
    named = timematch.parse_condition(
        "b:seconds=1,search=sm,sm_oracle_free_ms=500,sm_oracle_ms=250,sm_skip_done=on")
    assert (named.sm_oracle_free_ms, named.sm_oracle_ms, named.sm_skip_done) == (500.0, 250.0, True)
    assert "M-SM oracle free 500 ms" in named.describe() and "skip done on" in named.describe()
    assert named.to_json()["sm_oracle_ms"] == 250.0 and named.to_json()["sm_skip_done"] is True
    for bad in ("sm_oracle_ms=-1", "sm_oracle_ms=nan", "sm_oracle_free_ms=x", "sm_skip_done=2"):
        with pytest.raises(ValueError):
            timematch.parse_condition(f"c:seconds=1,{bad}")
    match = timematch.Match(reg=load_regulation("gen9championsvgc2026regmc"), evaluate=None,
                            leaf_name="x", rank_fill="q-nocover", bench_drop="none", tested=named,
                            other=plain, seed=0, max_turns=1)
    agent = match.agent(named)
    assert (agent.sm_oracle_free_ms, agent.sm_oracle_ms, agent.sm_skip_done) == (500.0, 250.0, True)
    off = match.agent(plain)
    assert (off.sm_oracle_free_ms, off.sm_oracle_ms, off.sm_skip_done) == (None, None, None)

    base = engine_deepen.sm_settings()
    assert not {"oracleMs", "oracleFreeMs", "skipDone"} & set(base)
    on = engine_deepen.sm_settings(oracle_free_ms=500, oracle_ms=250, skip_done=True)
    assert (on["oracleFreeMs"], on["oracleMs"], on["skipDone"]) == (500.0, 250.0, True)
    assert "oracleFreeMs" not in engine_deepen.sm_settings(oracle_ms=100)
    assert "skipDone" not in engine_deepen.sm_settings(skip_done=False)
    with pytest.raises(ValueError, match="needs oracle_ms"):
        engine_deepen.sm_settings(oracle_free_ms=500)
    with pytest.raises(ValueError, match="oracle_ms"):
        engine_deepen.sm_settings(oracle_ms=-5)


def test_the_oracle_clock_is_a_wall_reads_and_skip_done_reads_one_tree_a_seed(pool, vp_served) -> None:  # noqa: ANN001, F811, PLR0914
    """A read on counted cells drops the oracle's clock (`deepen_move`): the same tree, to the
    bit, as without it, and the port echoes none of it. A wall read keeps it (the port echoes it
    back). ``skip_done`` reads one tree a seed, passes children over on hidden, faint and
    self-switch positions (the positive control: ``skips`` counts it and it moves some tree),
    and left off is the read without it, to the bit."""
    from pokeuraou.deepen import WallBudget

    open_ = _positions(pool, 2, seed=83)
    cases = [(pos, me, None) for pos in open_ for me in (0, 1)]
    cases += [(pos, 0, None) for pos in _weak_positions(pool, 1, seed=41)]
    cases += [(pos, me, None) for pos in _endgame_positions(pool, 2, seed=47) for me in (0, 1)]
    cases += [(pos, 1, None) for pos in _parting_shot_positions(pool, 1, seed=43)]
    cases.append((open_[0], 0, _hidden_spreads(pool, open_[0])))
    skipped = moved = gained = 0
    for pos, me, spreads in cases:
        def read(**more):  # noqa: ANN003, ANN202
            return _sm_read(pool, pos, me, vp_served, 1500, exact=spreads is None,  # noqa: B023
                            spreads=spreads, sm={"batch": 8, "prior": "vp", **more})  # noqa: B023
        _g, base = read()
        _c, clocked = read(oracle_free_ms=0, oracle_ms=1)
        assert _same(base, clocked) == {}, _same(base, clocked)
        assert "oracleMs" not in clocked["sm"] and "skipDone" not in base["sm"]
        _o, off = read(skip_done=False)
        assert _same(base, off) == {}, _same(base, off)
        g1, one = read(skip_done=True)
        g2, two = read(skip_done=True)
        assert _same(one, two) == {}, _same(one, two)
        assert g1.strategy.tolist() == g2.strategy.tolist() and g1.value == g2.value
        # Counted a chance choice at a time: a descent may pass children over at several.
        assert one["sm"]["skipDone"] is True and one["sm"]["skips"] >= 0
        skipped += one["sm"]["skips"] > 0
        moved += _same(base, one) != {}
        gained += one["sm"]["leafEvals"] > base["sm"]["leafEvals"]
    assert skipped > 0, "skip_done never passed a child over"
    assert moved > 0, "skip_done never moved a tree"
    assert gained > 0, "skip_done never evaluated more leaves on the same cells"
    pos = open_[0]
    ours = narrow(pool.reg, pos, 0, limit=6).actions
    theirs = narrow(pool.reg, pos, 1, limit=6).actions
    seen: list = []
    humanplay.solve_move(pool.reg, pos, 0, list(ours), list(theirs), None, vp_served,
                         budget=ChanceConfig.matrix(), exact=True,
                         search_budget=WallBudget(ms=300.0), progress=seen.append, search="sm",
                         sm={"batch": 8, "prior": "vp", "oracle_free_ms": 100, "oracle_ms": 50})
    wall = seen[-1].root.port["sm"]
    assert (wall["oracleFreeMs"], wall["oracleMs"]) == (100.0, 50.0), wall
    # No swap oracle on this read (no ``outside``): the clock is kept but never asked.
    assert wall["oracleRuns"] == 0


def _endgame_positions(pool, count: int, seed: int) -> list:  # noqa: ANN001, F811
    """`_weak_positions` with both benches fainted: most turns end the game (an endgame)."""
    out = []
    for pos in _weak_positions(pool, count, seed=seed):
        for side in pos.sides:
            for mon in side.pokemon:
                if mon.active_index is None:
                    mon.hp = 0
                    mon.fainted = True
        out.append(pos)
    return out


def test_a_condition_names_its_trees() -> None:
    """``sm_trees=W`` reaches the agent and `smStart`'s ``sm.trees``, written only when more than
    1 (a run's settings from before it read the same); 0, 17 and non-numbers are refused."""
    from pokeuraou import timematch
    from pokeuraou.regulation import load_regulation

    plain = timematch.parse_condition("a:seconds=1,search=sm")
    assert plain.sm_trees is None and "trees" not in plain.describe()
    assert "sm_trees" not in plain.to_json()
    named = timematch.parse_condition("b:seconds=1,search=sm,sm_trees=4")
    assert named.sm_trees == 4 and "M-SM trees 4" in named.describe()
    assert named.to_json()["sm_trees"] == 4
    for bad in ("0", "17", "x", "-1", "2.5"):
        with pytest.raises(ValueError, match="sm_trees"):
            timematch.parse_condition(f"c:seconds=1,sm_trees={bad}")
    match = timematch.Match(reg=load_regulation("gen9championsvgc2026regmc"), evaluate=None,
                            leaf_name="x", rank_fill="q-nocover", bench_drop="none", tested=named,
                            other=plain, seed=0, max_turns=1)
    assert match.agent(named).sm_trees == 4 and match.agent(plain).sm_trees is None
    assert "trees" not in engine_deepen.sm_settings()
    assert "trees" not in engine_deepen.sm_settings(trees=1)
    assert engine_deepen.sm_settings(trees=4)["trees"] == 4
    for wrong in (0, 17, 2.0, True):
        with pytest.raises(ValueError, match="trees"):
            engine_deepen.sm_settings(trees=wrong)


def test_root_parallel_trees_read_one_tree_a_seed_and_follow_the_oracle(pool, vp_served) -> None:  # noqa: ANN001, F811, PLR0914
    """``trees: 4`` (root-parallel M-SM, `rust/src/deepen/sm/rootpar.rs`) on counted cells reads
    the same trees twice, to the bit, and the same on one thread and on four, on open, faint,
    self-switch and hidden positions, with and without the swap oracle; ``trees: 1`` is the read
    without the setting, to the bit. Every tree's root keeps the read's menus through the
    oracle's widenings (``treeDims``). The positive controls: four trees read another tree than
    one, and the oracle widened some root."""
    from pokeuraou import engine_client
    from pokeuraou.actions import side_actions

    open_ = _positions(pool, 2, seed=83)
    cases = [(pos, me, None, None) for pos in open_ for me in (0, 1)]
    cases += [(pos, 0, None, None) for pos in _weak_positions(pool, 1, seed=41)]
    cases += [(pos, 1, None, None) for pos in _parting_shot_positions(pool, 1, seed=43)]
    cases.append((open_[0], 0, _hidden_spreads(pool, open_[0]), None))
    wide = [(side_actions(pool.reg, pos, 0), side_actions(pool.reg, pos, 1)) for pos in open_]
    cases += [(pos, me, None, outside) for pos, outside in zip(open_, wide, strict=True) for me in (0, 1)]
    before = engine_client.port_threads()
    reads: dict[int, list] = {}
    widened = moved = 0
    try:
        for threads in (1, 4):
            engine_client.set_port_threads(threads)
            reads[threads] = []
            for pos, me, spreads, outside in cases:
                def read(**more):  # noqa: ANN003, ANN202
                    return _sm_read(pool, pos, me, vp_served, 1500, exact=spreads is None,  # noqa: B023
                                    spreads=spreads, outside=outside,  # noqa: B023
                                    sm={"batch": 8, "prior": "vp", **more})
                _b, base = read()
                _n, named = read(trees=1)
                assert _same(base, named) == {}, _same(base, named)
                assert "trees" not in base["sm"]
                g1, one = read(trees=4)
                g2, two = read(trees=4)
                assert _same(one, two) == {}, _same(one, two)
                assert g1.strategy.tolist() == g2.strategy.tolist() and g1.value == g2.value
                sm = one["sm"]
                assert sm["trees"] == 4 and sm["sims"] > 0 and sm["leafEvals"] > 0, sm
                assert sm["vpLeafChecked"] == sm["expansions"] and sm["vpLeafMaxDiff"] < 1e-6
                dims = [len(one["own"]), len(one["other"])]
                assert all(d == [dims, dims] for d in sm["treeDims"]), (dims, sm["treeDims"])
                assert one["cells"] >= 1500 and np.isfinite(g1.value)
                widened += one["widened"] > 0
                moved += _same(base, one) != {}
                reads[threads].append((g1.strategy.tolist(), g1.value, one))
    finally:
        engine_client.set_port_threads(before)
    for (s1, v1, one), (s4, v4, four) in zip(reads[1], reads[4], strict=True):
        assert _same(one, four) == {}, _same(one, four)
        assert s1 == s4 and v1 == v4
    assert widened > 0, "the oracle never widened a root-parallel read"
    assert moved > 0, "four trees always read the one tree's read"


def test_root_parallel_trees_on_the_wall_clock_stop_on_time(pool, vp_served) -> None:  # noqa: ANN001, F811
    """A wall read of four trees runs its rounds and stops on its budget (a slice ends with every
    tree's batch landed and the merged root solved); the trees' counts are summed."""
    import time

    from pokeuraou.actions import side_actions
    from pokeuraou.deepen import WallBudget

    pos = _positions(pool, 1, seed=83)[0]
    ours = narrow(pool.reg, pos, 0, limit=6).actions
    theirs = narrow(pool.reg, pos, 1, limit=6).actions
    outside = (side_actions(pool.reg, pos, 0), side_actions(pool.reg, pos, 1))
    seen: list = []
    began = time.perf_counter()
    got = humanplay.solve_move(pool.reg, pos, 0, list(ours), list(theirs), None, vp_served,
                               budget=ChanceConfig.matrix(), exact=True, outside=outside,
                               search_budget=WallBudget(ms=600.0), progress=seen.append,
                               search="sm", sm={"batch": 8, "prior": "vp", "trees": 4})
    took = time.perf_counter() - began
    snap = seen[-1].root.port
    sm = snap["sm"]
    assert sm["trees"] == 4 and sm["rounds"] > 0 and sm["sims"] > 0, sm
    assert len(sm["treeStops"]) == 4
    assert abs(sum(got.strategy) - 1.0) < 1e-9
    assert took < 10.0, took


def test_a_condition_names_its_async_oracle() -> None:
    """``sm_async_oracle=on|off`` reaches the agent, `smStart`'s ``sm.asyncOracle`` (written only
    when on) and the tools' ``--sm-async-oracle``; anything else is refused."""
    import argparse

    from pokeuraou import agent_config, timematch
    from pokeuraou.regulation import load_regulation

    plain = timematch.parse_condition("a:seconds=1,search=sm")
    assert plain.sm_async_oracle is None and "async oracle" not in plain.describe()
    assert "sm_async_oracle" not in plain.to_json()
    named = timematch.parse_condition("b:seconds=1,search=sm,sm_async_oracle=on")
    assert named.sm_async_oracle is True and "M-SM async oracle on" in named.describe()
    assert named.to_json()["sm_async_oracle"] is True
    assert timematch.parse_condition("c:seconds=1,sm_async_oracle=off").sm_async_oracle is False
    with pytest.raises(ValueError, match="on or off"):
        timematch.parse_condition("d:seconds=1,sm_async_oracle=2")
    match = timematch.Match(reg=load_regulation("gen9championsvgc2026regmc"), evaluate=None,
                            leaf_name="x", rank_fill="q-nocover", bench_drop="none", tested=named,
                            other=plain, seed=0, max_turns=1)
    assert match.agent(named).sm_async_oracle is True and match.agent(plain).sm_async_oracle is None
    assert engine_deepen.sm_settings()["asyncOracle"] is engine_deepen.SM_ASYNC_ORACLE
    assert "asyncOracle" not in engine_deepen.sm_settings(async_oracle=False)
    assert engine_deepen.sm_settings(async_oracle=True)["asyncOracle"] is True
    assert engine_deepen.sm_settings(async_oracle="wait")["asyncOracle"] == "wait"
    for wrong in (1, "on", 2.0):
        with pytest.raises(ValueError, match="async_oracle"):
            engine_deepen.sm_settings(async_oracle=wrong)
    parser = argparse.ArgumentParser()
    agent_config.add_search_args(parser)
    assert parser.parse_args([]).sm_async_oracle is None
    assert parser.parse_args(["--sm-async-oracle", "on"]).sm_async_oracle is True
    assert parser.parse_args(["--sm-async-oracle", "off"]).sm_async_oracle is False
    with pytest.raises(SystemExit):
        parser.parse_args(["--sm-async-oracle", "yes"])
    config = agent_config.AgentConfig(regulation="r", value_paths=(), q_path=None, search="sm",
                                      sm_async_oracle=True)
    assert config.analysis_sm() == {"async_oracle": True}
    assert "async oracle" in config.describe_search()


def test_a_condition_names_its_lanes_vloss_and_skip_floors() -> None:
    """``sm_lanes``, ``sm_vloss``, ``sm_skip_live`` and ``sm_skip_still`` reach the agent and
    `smStart`'s ``sm`` (``lanes``, ``vloss``, ``skipDoneMinLive``, ``skipDoneMinStill``, written
    only when on) and the tools' ``--sm-lanes`` / ``--sm-vloss``; out of range is refused, and
    lanes with several trees too."""
    from pokeuraou import agent_config, timematch
    from pokeuraou.regulation import load_regulation

    plain = timematch.parse_condition("a:seconds=1,search=sm")
    assert (plain.sm_lanes, plain.sm_vloss, plain.sm_skip_live, plain.sm_skip_still) == (None,) * 4
    assert not {"sm_lanes", "sm_vloss", "sm_skip_live", "sm_skip_still"} & set(plain.to_json())
    named = timematch.parse_condition("b:seconds=1,search=sm,sm_lanes=3,sm_vloss=1,"
                                      "sm_skip_done=on,sm_skip_live=0.25,sm_skip_still=0.5")
    assert (named.sm_lanes, named.sm_vloss, named.sm_skip_live, named.sm_skip_still) == (3, 1.0, 0.25, 0.5)
    assert "M-SM lanes 3" in named.describe() and "M-SM vloss 1" in named.describe()
    assert named.to_json()["sm_lanes"] == 3 and named.to_json()["sm_skip_still"] == 0.5
    for wrong in ("sm_lanes=9", "sm_lanes=x", "sm_vloss=-1", "sm_skip_live=1.5", "sm_skip_still=-0.1"):
        with pytest.raises(ValueError):
            timematch.parse_condition(f"c:seconds=1,{wrong}")
    match = timematch.Match(reg=load_regulation("gen9championsvgc2026regmc"), evaluate=None,
                            leaf_name="x", rank_fill="q-nocover", bench_drop="none", tested=named,
                            other=plain, seed=0, max_turns=1)
    agent = match.agent(named)
    assert (agent.sm_lanes, agent.sm_vloss, agent.sm_skip_live, agent.sm_skip_still) == (3, 1.0, 0.25, 0.5)
    assert match.agent(plain).sm_lanes is None
    plain_sm = engine_deepen.sm_settings()
    assert plain_sm["lanes"] == engine_deepen.SM_LANES
    assert not {"vloss", "skipDoneMinLive", "skipDoneMinStill"} & set(plain_sm)
    assert "lanes" not in engine_deepen.sm_settings(lanes=0)
    assert engine_deepen.sm_settings(lanes=engine_deepen.SM_LANES, vloss=0.0,
                                     skip_min_live=0.0, skip_min_still=0.0) == plain_sm
    assert "lanes" not in engine_deepen.sm_settings(trees=4)
    on = engine_deepen.sm_settings(lanes=3, vloss=1, skip_min_live=0.25, skip_min_still=0.5)
    assert (on["lanes"], on["vloss"], on["skipDoneMinLive"], on["skipDoneMinStill"]) == (3, 1.0, 0.25, 0.5)
    for wrong in ({"lanes": 9}, {"lanes": True}, {"lanes": 1.0}, {"vloss": -1.0},
                  {"vloss": float("nan")}, {"skip_min_live": 2.0}, {"skip_min_still": -0.5},
                  {"lanes": 2, "trees": 4}):
        with pytest.raises(ValueError):
            engine_deepen.sm_settings(**wrong)
    config = agent_config.AgentConfig(regulation="r", value_paths=(), q_path=None, search="sm",
                                      sm_lanes=3, sm_vloss=1.0)
    assert config.analysis_sm() == {"lanes": 3, "vloss": 1.0}
    assert "3 lanes" in config.describe_search() and "vloss 1" in config.describe_search()


def test_lanes_on_counted_work_read_one_tree_every_run(pool, vp_served) -> None:  # noqa: ANN001, F811
    """On counted cells, a read on 3 lanes (with and without damping) is the same tree to the bit
    on a second run, and naming lanes 0, vloss 0 and the skip floors at 0 is the default read to
    the bit. The positive controls: the lanes sent batches, and they read another tree than one
    tree on one thread."""
    from pokeuraou.actions import side_actions

    moved = batches = 0
    for pos in _positions(pool, 2, seed=83):
        for me in (0, 1):
            outside = (side_actions(pool.reg, pos, 0), side_actions(pool.reg, pos, 1))

            def read(**extra):  # noqa: ANN003, ANN202
                return _sm_read(pool, pos, me, vp_served, 1500, outside=outside,  # noqa: B023
                                sm={"batch": 8, "prior": "vp", "pipe": 2, **extra})
            g0, base = read()
            _g, zeros = read(lanes=0, vloss=0.0, skip_min_live=0.0, skip_min_still=0.0)
            assert _same(base, zeros) == {}, _same(base, zeros)
            for extra in ({"lanes": 3}, {"lanes": 3, "vloss": 1.0}):
                g1, first = read(**extra)
                g2, again = read(**extra)
                assert _same(first, again) == {}, (extra, _same(first, again))
                assert g1.strategy.tolist() == g2.strategy.tolist()
                assert first["sm"]["lanes"] == 3 and first["sm"]["laneBatches"] > 0, first["sm"]
                batches += first["sm"]["laneBatches"]
                moved += bool(_same(base, first))
    assert batches > 0, "the lanes sent no batch"
    assert moved > 0, "the lanes never read another tree than one thread's"


def test_the_async_oracle_on_counted_work_reads_the_oracles_own_tree(pool, vp_served) -> None:  # noqa: ANN001, F811
    """On counted cells (`deepen_move`): ``async_oracle=True`` is dropped (the port echoes none of
    it), the same tree to the bit as without it; ``"wait"`` runs the swap oracle on the helper
    thread and waits for each job, the same tree to the bit as the oracle on the read's thread,
    for one tree and four, one batch at a time and two. The positive controls: the helper
    answered jobs and some of them widened the root."""
    from pokeuraou.actions import side_actions

    open_ = _positions(pool, 2, seed=83)
    cases = [(pos, me, (side_actions(pool.reg, pos, 0), side_actions(pool.reg, pos, 1)))
             for pos in open_ for me in (0, 1)]
    runs = widened = 0
    for pos, me, outside in cases:
        for more in ({"pipe": 1}, {"pipe": 2}, {"pipe": 2, "trees": 4}):
            def read(**extra):  # noqa: ANN003, ANN202
                return _sm_read(pool, pos, me, vp_served, 1500, outside=outside,  # noqa: B023
                                sm={"batch": 8, "prior": "vp", **more, **extra})  # noqa: B023
            g0, base = read()
            g1, dropped = read(async_oracle=True)
            assert _same(base, dropped) == {}, _same(base, dropped)
            assert "asyncOracle" not in dropped["sm"]
            g2, waited = read(async_oracle="wait")
            assert _same(base, waited) == {}, _same(base, waited)
            assert (waited["widened"], waited["swapped"], waited["probed"]) == (
                base["widened"], base["swapped"], base["probed"])
            assert g0.strategy.tolist() == g1.strategy.tolist() == g2.strategy.tolist()
            sm = waited["sm"]
            assert sm["asyncOracle"] == "wait" and sm["asyncOracleStale"] == 0, sm
            assert sm["asyncOracleSwapKept"] == 0 and not sm["asyncOracleBusy"]
            runs += sm["asyncOracleRuns"]
            widened += sm["asyncOracleWidened"]
            assert sm["asyncOracleWidened"] == waited["widened"]
    assert runs > 0, "the helper never answered a job"
    assert widened > 0, "the helper never widened a root"


def test_the_async_oracle_on_the_wall_clock_widens_without_waiting(pool, vp_served) -> None:  # noqa: ANN001, F811
    """A wall read with ``async_oracle=True`` (two batches in flight; one tree and four) sends
    its jobs, installs their answers between batches and stops on time; the trees keep the
    read's menus through its widenings and every expanded node's leaf is checked. The positive
    controls: jobs were answered and some widened a root."""
    import time

    from pokeuraou.actions import side_actions
    from pokeuraou.deepen import WallBudget

    runs = widened = 0
    for pos in _positions(pool, 2, seed=83):
        ours = narrow(pool.reg, pos, 0, limit=6).actions
        theirs = narrow(pool.reg, pos, 1, limit=6).actions
        outside = (side_actions(pool.reg, pos, 0), side_actions(pool.reg, pos, 1))
        for more in ({}, {"trees": 4}):
            seen: list = []
            began = time.perf_counter()
            got = humanplay.solve_move(
                pool.reg, pos, 0, list(ours), list(theirs), None, vp_served,
                budget=ChanceConfig.matrix(), exact=True, outside=outside,
                search_budget=WallBudget(ms=800.0), progress=seen.append, search="sm",
                sm={"batch": 8, "prior": "vp", "pipe": 2, "async_oracle": True, **more})
            took = time.perf_counter() - began
            snap = seen[-1].root.port
            sm = snap["sm"]
            assert sm["asyncOracle"] is True and sm["sims"] > 0, sm
            assert sm["vpLeafChecked"] == sm["expansions"] and sm["vpLeafMaxDiff"] < 1e-6
            assert sm["asyncOracleStale"] == 0
            if "treeDims" in sm:
                dims = [len(snap["own"]), len(snap["other"])]
                assert all(d == [dims, dims] for d in sm["treeDims"]), (dims, sm["treeDims"])
            assert abs(sum(got.strategy) - 1.0) < 1e-9 and np.isfinite(got.value)
            assert took < 10.0, took
            runs += sm["asyncOracleRuns"]
            widened += sm["asyncOracleWidened"]
    assert runs > 0, "no job was answered"
    assert widened > 0, "no job widened a root"
