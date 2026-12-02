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
    assert engine_deepen.sm_settings() == {"batch": engine_deepen.SM_BATCH, "k0": engine_deepen.SM_K0,
                                           "anchorQ": engine_deepen.SM_ANCHOR}
    assert engine_deepen.sm_settings(batch=None, k0=8, seed=3) == {"batch": engine_deepen.SM_BATCH, "k0": 8,
                                                                   "anchorQ": True, "seed": 3}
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


def test_the_vp_prior_needs_a_server_and_takes_only_q_or_vp(pool, vp_served) -> None:  # noqa: ANN001, F811
    from pokeuraou import engine_lp

    with pytest.raises(ValueError, match="prior"):
        engine_deepen.sm_settings(prior="pairwise")
    assert "prior" not in engine_deepen.sm_settings()
    pos = _positions(pool, 1, seed=59)[0]
    with pytest.raises(engine_lp.EngineFault, match="vpTemp"):
        _sm_read(pool, pos, 0, vp_served, 200, sm={"prior": "vp", "vpTemp": -1.0})
