"""IKA-464: the port's deepening (`engine_deepen`, `rust/src/deepen.rs`).

A move read on counted cells in the port: the root is the depth-1 node the port already
answers, the read spends its budget, the answer moves off the depth-1 answer, the same
budget reads the same answer twice, and the swap oracle adds actions from outside the menu.
The leaf and the Q are stand-ins on the test server (no GPU), built so their numbers are the
same bits on every machine (`tests/_exact_standins.py`): a read's steps follow every last bit
of them, and CI on Linux took other steps with stand-ins read through ``sin`` and BLAS."""

from __future__ import annotations

import numpy as np
import pytest

from pokeuraou import engine_deepen, humanplay, qrank
from pokeuraou.action_filter import narrow
from pokeuraou.chance import ChanceConfig
from pokeuraou.encode import Encoder
from pokeuraou.selfplay import position_from_sets

from ._exact_standins import ExactQStub, exact_leaf
from .test_humanplay import pool  # noqa: F401 - the fixture


@pytest.fixture(autouse=True)
def _one_cell_a_step(monkeypatch) -> None:  # noqa: ANN001
    """The reads here are the deepening's of one cell a step (``batch`` 1), whose trees the
    frozen answers of Python's deepening hold; a test of the batch names its own."""
    monkeypatch.setattr(engine_deepen, "BATCH", 1)


@pytest.fixture(autouse=True)
def _the_deepening(monkeypatch) -> None:  # noqa: ANN001
    """The reads here are the best-first deepening's (``search="deepen"``), kept for explicit
    comparisons since M-SM became the default search (`engine_deepen.SEARCH`); a read of M-SM
    names it (``search="sm"``)."""
    monkeypatch.setattr(engine_deepen, "SEARCH", "deepen")


@pytest.fixture
def served(pool):  # noqa: ANN001, ANN201, F811
    from pokeuraou.inference import RemoteValue
    from pokeuraou.stubs import serve

    encoder = Encoder(pool.reg)
    stub = ExactQStub(encoder.vocab.fingerprint())
    server, address = serve({"value": exact_leaf}, arms={"value": ["exact.pt"]},
                            q_models={"qstub": stub})
    leaf = RemoteValue(address, "value", Encoder(pool.reg))
    model = qrank.RemoteQ(address, "qstub", encoder)
    saved = dict(qrank._INSTALLED)  # noqa: SLF001
    qrank.install(model)
    yield leaf
    qrank._INSTALLED.clear()  # noqa: SLF001
    qrank._INSTALLED.update(saved)  # noqa: SLF001
    model.close()
    leaf.close()
    server.shutdown()
    server.server_close()


def _positions(pool, count: int, seed: int = 5) -> list:  # noqa: ANN001, F811
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        four = [list(pool.teams[s].sets)[:4] for s in (0, 1)]
        pos = position_from_sets(pool.reg, four[0], four[1], rng=rng)
        for side in pos.sides:
            for mon in side.pokemon:
                if mon.active_index is not None:
                    mon.hp = max(1, int(mon.maxhp * rng.uniform(0.3, 1.0)))
        out.append(pos)
    return out


def _read(pool, pos, me, leaf, cells, **kwargs):  # noqa: ANN001, ANN003, ANN202, F811
    ours = narrow(pool.reg, pos, 0, limit=6).actions
    theirs = narrow(pool.reg, pos, 1, limit=6).actions
    return humanplay.solve_move(pool.reg, pos, me, list(ours), list(theirs), None, leaf,
                                budget=ChanceConfig.matrix(), exact=True, cells=cells,
                                **kwargs)


def test_the_port_reads_a_move_deeper_on_counted_cells(pool, served) -> None:  # noqa: ANN001, F811
    reads = engine_deepen.COUNTS["reads"]
    moved = 0
    for pos in _positions(pool, 3):
        for me in (0, 1):
            depth1 = _read(pool, pos, me, served, 0)
            deep = _read(pool, pos, me, served, 400, levels=4)
            again = _read(pool, pos, me, served, 400, levels=4)
            report = deep.deepened
            assert report.cells >= 400 and report.expanded > 0 and report.depth >= 2
            assert report.child_passes > 0
            np.testing.assert_array_equal(deep.strategy, again.strategy)
            assert deep.value == again.value
            moved += abs(deep.value - depth1.value) > 1e-6
    assert engine_deepen.COUNTS["reads"] == reads + 12
    assert moved >= 3, "the deepened value never left the depth-1 value"


def _last_snapshot(pool, pos, me, served, cells, **kwargs) -> tuple:  # noqa: ANN001, ANN003, F811
    """A read's answer and the port's last snapshot (the ``done`` report's)."""
    steps: list = []
    got = _read(pool, pos, me, served, cells, levels=4, progress=steps.append, **kwargs)
    return got, steps[-1].root.port


def test_a_batch_reads_the_same_tree_on_one_thread_and_on_several(pool, served) -> None:  # noqa: ANN001, F811
    """IKA-467: a step of ``batch`` K refines the K best cells and solves the root once. The
    read is the same at any thread count: at K = 8 on 1 thread and on 3 threads, the same
    cells, steps, root solves, value, mixture and prices to the bit. The positive controls: the
    3-thread reads filled children on the cell threads (``parallelFills``; none on 1 thread), a
    step refined more than one cell and the root was solved once a step, not once a cell, while
    at K = 1 it is solved once a refined cell (and once at the start). The comparison can fail:
    before the stand-in leaf took its calls one at a time (`standin.served_from`), two cell
    threads' rows met in its one block and the 3-thread reads took other values."""
    keys = ("cells", "steps", "expanded", "refused", "fills", "nodes", "depth", "rootSolves",
            "value", "x", "prices", "deep", "levelSum", "rootSum")
    reads: dict[int, list] = {}
    parallel: dict[int, int] = {}
    try:
        for threads in (1, 3):
            humanplay.use_threads(threads)
            reads[threads] = []
            parallel[threads] = 0
            for pos in _positions(pool, 2, seed=29):
                for me in (0, 1):
                    _got, snap = _last_snapshot(pool, pos, me, served, 3000, batch=8)
                    reads[threads].append({k: snap[k] for k in keys})
                    parallel[threads] += int(snap["parallelFills"])
                    assert snap["batch"] == 8
                    assert snap["expanded"] > snap["steps"] >= 2, "no step refined two cells"
                    assert snap["rootSolves"] <= snap["steps"] + 1
    finally:
        humanplay.use_threads(1)
    assert parallel[1] == 0 and parallel[3] > 0, parallel
    for k, (one, three) in enumerate(zip(reads[1], reads[3], strict=True)):
        assert one == three, (k, {key: (one[key], three[key]) for key in keys
                                  if one[key] != three[key] and key != "prices"})
    pos = _positions(pool, 1, seed=29)[0]
    _got, one = _last_snapshot(pool, pos, 0, served, 3000, batch=1)
    assert one["batch"] == 1 and one["expanded"] > 0
    assert one["rootSolves"] == one["expanded"] + 1


def test_a_batch_on_counted_cells_stops_near_its_budget(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """IKA-467: on a budget of counted cells a step adopts its picked cells until the budget is
    spent, so a read of 8 cells a step passes its budget by one refined cell at most (its turn
    and its children: 1 + BRANCHES x CHILD_WIDTH^2 cells), as a read of one cell a step does.
    The positive control: steps were cut (``cutSteps``), and they are what keeps the bound: a
    whole last step of 8 refined cells passes it. ``REPLACE`` is off: with it on, a refined
    cell's children are not ``BRANCHES`` at most (a replacement splits a branch, IKA-477), so
    one cell's cells have no fixed bound; the budget's stopping is the same either way."""
    monkeypatch.setattr(engine_deepen, "REPLACE", False)
    budget = 3000
    one_cell = 1 + engine_deepen.BRANCHES * engine_deepen.CHILD_WIDTH ** 2
    over: dict[int, list] = {1: [], 8: []}
    cut = 0
    for seed in (31, 37):
        for pos in _positions(pool, 2, seed=seed):
            for batch in (1, 8):
                _got, snap = _last_snapshot(pool, pos, 0, served, budget, batch=batch)
                over[batch].append(snap["cells"] - budget)
                if batch == 8:
                    assert snap["steps"] >= 2 and snap["expanded"] > snap["steps"]
                    cut += int(snap["cutSteps"])
    assert cut > 0, "no step was stopped by the budget"
    assert all(0 <= v <= one_cell for v in over[1] + over[8]), over


def test_a_priced_batch_caps_its_first_step_too(pool, served) -> None:  # noqa: ANN001, F811
    """IKA-467: on a priced budget Python caps a step's cells at what the budget left pays for
    (`deepenRun`'s ``batch``), the first step included, where no cell has been refined yet to
    read the price of one from: a budget of about two refinements reads fewer than 8 cells in
    its first step. The control: the same read on counted cells (no prices, no cap from Python)
    takes 8 in its first step."""
    from pokeuraou.deepen import COSTS

    cost = COSTS["local", 1]
    budget = int(30.0 / cost.cell)
    pos = _positions(pool, 1, seed=17)[0]
    priced: list = []
    _move(pool, pos, served, budget, cost, progress=priced.append, batch=8)
    first = next(s for s in priced if s.kind == "refine")
    assert 0 < first.refines < 8, first.refines
    counted: list = []
    _move(pool, pos, served, 3000, None, progress=counted.append, batch=8)
    assert next(s for s in counted if s.kind == "refine").root.port["steps"] >= 1
    first_counted = next(s for s in counted if s.kind == "refine")
    assert first_counted.refines >= 8, first_counted.refines


def test_the_swap_oracle_brings_in_actions_from_outside(pool, served) -> None:  # noqa: ANN001, F811
    from pokeuraou.actions import side_actions

    widened = 0
    for pos in _positions(pool, 3, seed=9):
        outside = (side_actions(pool.reg, pos, 0), side_actions(pool.reg, pos, 1))
        for me in (0, 1):
            got = _read(pool, pos, me, served, 300, levels=4, outside=outside)
            assert got.deepened.oracle and got.deepened.probed > 0
            widened += got.deepened.widened
    assert widened > 0, "the oracle never added an action"


def _python_deepening() -> dict:
    """Python's deepening's answers on these positions, frozen at 887df85 before IKA-464 removed
    it (`tests/fixtures/ika464-python-deepening.json`; its children by the Q's 8, ``c8``)."""
    import json
    from pathlib import Path

    path = Path(__file__).parent / "fixtures" / "ika464-python-deepening.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_port_s_tree_is_the_python_deepening_with_the_q_s_children(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """The port's read is `deepen.py`'s with the children by the Q's 8 (``c8``): the same steps,
    the same depth, the same value and the same mixture as Python's deepening gave on the same
    reads before IKA-464 removed it (the frozen answers). Without the oracle, so the steps are
    the deepening's alone; at both seats, on mixed answers. Python's deepening read a child that
    owes a replacement with the fainted slot empty, so this read does too (``REPLACE`` off)."""
    monkeypatch.setattr(engine_deepen, "REPLACE", False)
    want = {(r["position"], r["me"]): r for r in _python_deepening()["tree"]}
    mixed = 0
    for p, pos in enumerate(_positions(pool, 4, seed=11)):
        for me in (0, 1):
            port = _read(pool, pos, me, served, 600, levels=4)
            python = want[p, me]
            assert port.deepened.expanded == python["expanded"] > 0, (p, me)
            assert port.deepened.depth == python["depth"]
            assert port.value == pytest.approx(python["value"], abs=1e-9)
            np.testing.assert_allclose(port.strategy, python["strategy"], atol=1e-7)
            mixed += float(np.max(port.strategy)) < 1 - 1e-6
    assert len(want) == 8 and mixed >= 1, "no mixed answer"


def _weak_positions(pool, count: int, seed: int) -> list:  # noqa: ANN001, F811
    """`_positions` with every Pokemon on the field at 5 to 30% of its HP: most turns faint one."""
    rng = np.random.default_rng(seed)
    out = []
    for pos in _positions(pool, count, seed=seed):
        for side in pos.sides:
            for mon in side.pokemon:
                if mon.active_index is not None:
                    mon.hp = max(1, int(mon.maxhp * rng.uniform(0.05, 0.3)))
        out.append(pos)
    return out


def test_a_child_is_read_after_its_replacement(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """IKA-476: a refined cell's branch that owes a replacement (a faint at the end of the turn)
    is read after the replacement node, so no child below the root keeps a fainted slot empty.
    The positive control is the read before IKA-476 (``REPLACE`` off) on the same positions:
    its children owe replacements (``owedBranches``) and none was replaced. With it on, every
    such branch was replaced (``replaced``) and none is left owing one (a replacement that
    fainted again on entering would owe one; these positions have no hazards)."""
    owed = {}
    replaced = {}
    for flag in (False, True):
        monkeypatch.setattr(engine_deepen, "REPLACE", flag)
        owed[flag] = replaced[flag] = 0
        for pos in _weak_positions(pool, 2, seed=41):
            for me in (0, 1):
                _got, snap = _last_snapshot(pool, pos, me, served, 1500)
                assert snap["liveBranches"] > 0
                owed[flag] += int(snap["owedBranches"])
                replaced[flag] += int(snap["replaced"])
    assert owed[False] > 0 and replaced[False] == 0, (owed, replaced)
    assert owed[True] == 0 and replaced[True] > 0, (owed, replaced)


def _parting_shot_positions(pool, count: int, seed: int) -> list:  # noqa: ANN001, F811
    """Positions where side 1 leads Incineroar, whose Parting Shot pauses the turn for a
    mid-turn replacement (a self-switch)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(count):
        ours = list(pool.teams[0].sets)[:4]
        sets = list(pool.teams[0].sets)  # Charizard, Venusaur, Garchomp, Sylveon, Toxapex, Incineroar
        four = [sets[5], sets[4], sets[2], sets[3]]
        out.append(position_from_sets(pool.reg, ours, four, rng=rng))
    return out


def test_a_mid_turn_replacement_is_read_on(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """IKA-477: a refined cell whose turn pauses for a mid-turn replacement (Parting Shot) is
    read on with the option the owing side's leaf values best (``resumed``), as the depth-1
    fill folds it. The positive control is the read before (``REPLACE`` off) on the same
    positions: it refuses such cells and reads none on."""
    resumed = {}
    refused = {}
    for flag in (False, True):
        monkeypatch.setattr(engine_deepen, "REPLACE", flag)
        resumed[flag] = refused[flag] = 0
        for pos in _parting_shot_positions(pool, 2, seed=43):
            for me in (0, 1):
                _got, snap = _last_snapshot(pool, pos, me, served, 1500)
                resumed[flag] += int(snap["resumed"])
                refused[flag] += int(snap["refused"])
    assert resumed[False] == 0 and refused[False] > 0, (resumed, refused)
    assert resumed[True] > 0 and refused[True] < refused[False], (resumed, refused)


def test_a_read_widened_mid_way_keeps_its_tree(pool, served) -> None:  # noqa: ANN001, F811
    """IKA-354's `grow` on the port's road (the analysis mode widens the root while it reads):
    the actions asked for join the root once, the read goes on, and the report counts them."""
    from pokeuraou.actions import side_actions

    pos = _positions(pool, 1, seed=13)[0]
    ours = list(narrow(pool.reg, pos, 0, limit=4).actions)
    theirs = list(narrow(pool.reg, pos, 1, limit=4).actions)
    extra = [a for a in side_actions(pool.reg, pos, 0) if a not in ours][:2]
    asked: list[float] = []

    def grow(spent: float):  # noqa: ANN202
        asked.append(spent)
        return (extra, []) if len(asked) == 2 else None

    got = humanplay.solve_move(pool.reg, pos, 0, ours, theirs, None, served, budget=ChanceConfig.matrix(),
                               exact=True, cells=3000, levels=4, grow=grow)
    assert len(asked) >= 2 and got.deepened.grown == len(extra) == 2
    assert got.deepened.grown_cells == 2 * len(theirs)
    assert len(got.ours) == len(ours) + 2 and got.deepened.expanded > 0
    plain = humanplay.solve_move(pool.reg, pos, 0, ours, theirs, None, served,
                                 budget=ChanceConfig.matrix(), exact=True, cells=3000, levels=4)
    assert plain.deepened.grown == 0 and len(plain.ours) == len(ours)


def _move(pool, pos, served, cells, cost, **kwargs):  # noqa: ANN001, ANN003, ANN202, F811
    ours = list(narrow(pool.reg, pos, 0, limit=6).actions)
    theirs = list(narrow(pool.reg, pos, 1, limit=6).actions)
    return humanplay.solve_move(pool.reg, pos, 0, ours, theirs, None, served,
                                budget=ChanceConfig.matrix(), exact=True, cells=cells, cost=cost,
                                levels=4, **kwargs)


def test_a_priced_budget_is_read_as_the_python_deepening_reads_it(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """A count clock's budget priced by `deepen.COSTS` (a person's count-clock game, the tests'
    agents): the port reads the cost's units before every step, the levels and the root's cells
    at each refinement included, as `deepen.py` read them (``c8``, the frozen answers). After
    every step the two reads share, the cells and the reading of the budget are the same to the
    bit and the root's value is the same to rounding; only the last step passes the budget.

    The frozen answers also hold, for each of Python's steps, the priorities of the cell it
    refined and of the best cell after it. Two cells can tie to the last bit (position 1, step
    19: two cells of level 1 at 233.47166917005143, both refinements of 193 cells), and which
    of the two each side takes is the last bit of a sum in Rust or in numpy. So the two reads
    may part, at any step, only where Python's best two were tied there (within a relative
    1e-12: position 0's step 11 ties to 2.2e-13); the step is not fixed. A read that parts at a
    step with no tie, or that reads the budget otherwise, fails here. The steps compared are at
    least those before each position's first tie, which no choice between tied cells can part.
    As in the frozen tree's test, ``REPLACE`` is off: Python's deepening did not replace."""
    from pokeuraou.deepen import COSTS, Cost

    monkeypatch.setattr(engine_deepen, "REPLACE", False)

    def tied(first: float, second: float | None) -> bool:
        return second is not None and abs(first - second) <= 1e-12 * max(abs(first), abs(second))

    cost = COSTS["local", 1]
    assert cost.level and cost.root, "the prices this test is about"
    budget = int(400.0 / cost.cell)  # 400 ms of priced work, in cells
    want = {r["position"]: r for r in _python_deepening()["priced"]}
    compared = 0
    untied = 0
    for p, pos in enumerate(_positions(pool, 3, seed=17)):
        python = want[p]["steps"]
        untied += next((k for k, s in enumerate(python) if tied(s[3], s[4])), len(python))
        steps: list = []
        port = _move(pool, pos, served, budget, cost, progress=steps.append)
        got = [(s.cells, s.spent, s.root.equilibrium.value) for s in steps if s.kind == "refine"]
        spent = [v for _cells, v, _value in got]
        assert spent and spent[-1] >= budget and all(v < budget for v in spent[:-1])
        same = 0
        while same < min(len(got), len(python)):
            cells, units, value = got[same]
            if cells != python[same][0] or abs(value - python[same][2]) > 1e-9:
                break
            assert units == python[same][1], (p, same)
            same += 1
        compared += same
        if same == len(got) == len(python):
            assert port.deepened.expanded == want[p]["expanded"] > 0, p
            continue
        # Parted at step `same + 1`: only where Python's best two cells were tied.
        assert same < len(python), (p, same, "the port read on past Python's last step")
        assert same < len(got), (p, same, "the port stopped before Python's last step")
        first, second = python[same][3], python[same][4]
        assert tied(first, second), (p, same + 1, first, second)
    assert untied == 4 + 18 + 12, untied  # the frozen answers' first ties: steps 5, 19 and 13
    assert compared >= untied, (compared, untied)
    # The control that the port reads the level and root prices at all: a hundred times
    # dearer, the same budget buys fewer steps.
    dear = Cost(fill=cost.fill, refine=cost.refine, cell=cost.cell, level=cost.level * 100,
                root=cost.root * 100)
    pos = _positions(pool, 1, seed=17)[0]
    priced = _move(pool, pos, served, budget, cost)
    dearer = _move(pool, pos, served, budget, dear)
    assert 0 < dearer.deepened.expanded < priced.deepened.expanded


def test_a_read_is_let_go_however_it_ends(pool, served) -> None:  # noqa: ANN001, F811
    """`deepenEnd` follows every `deepenStart`: after a read, and after a progress callback that
    raised mid-read or at the read's first report (``start``, before any slice), the port holds
    no read (`deepenCounts.held`)."""
    from pokeuraou import engine as engine_mod

    def counts() -> dict:
        return engine_mod.ask(pool.reg, lambda node: node._exchange({"kind": "deepenCounts"}))  # noqa: SLF001

    pos = _positions(pool, 1, seed=19)[0]
    _read(pool, pos, 0, served, 300, levels=4)
    assert int(counts()["held"]) == 0

    for kind in ("refine", "start"):
        started = int(counts()["started"])

        def boom(step, kind=kind) -> None:  # noqa: ANN001
            if step.kind == kind:
                raise RuntimeError("the page went away")

        with pytest.raises(RuntimeError, match="went away"):
            _read(pool, pos, 0, served, 300, levels=4, progress=boom)
        after = counts()
        assert int(after["started"]) == started + 1, kind
        assert int(after["held"]) == 0, f"a read raised at {kind!r} was held"


def test_the_iterative_reading_goes_a_level_deeper_as_its_budget_grows(pool, served) -> None:  # noqa: ANN001, F811
    """IKA-477: the iterative reading (``iterative``, a level's share) opens the root's cells
    first and goes one level deeper once a level is spent, so a larger budget reaches a deeper
    level (``iterLevels``) and never a shallower one. The positive control: without it the read
    reports no level (``iterLevels`` is None)."""
    levels = {}
    for cells in (600, 4000):
        reached = []
        for pos in _positions(pool, 2, seed=47):
            _got, snap = _last_snapshot(pool, pos, 0, served, cells, iterative=0.1, discount=None)
            reached.append(int(snap["iterLevels"]))
        levels[cells] = reached
    assert all(a <= b for a, b in zip(levels[600], levels[4000], strict=True)), levels
    assert sum(levels[4000]) > sum(levels[600]), levels
    _got, plain = _last_snapshot(pool, _positions(pool, 1, seed=47)[0], 0, served, 600)
    assert plain["iterLevels"] is None


def test_a_read_lets_go_of_the_positions_it_kept(pool, served) -> None:  # noqa: ANN001, F811
    """IKA-477: a read keeps its root's and its children's positions in the port's store by
    number only while it needs them, so the store holds as many positions after the reads as
    before. Nothing sends `forget` in a person's game, the analysis mode or the time match, and
    a read that kept every child's position grew each port by gigabytes over a long match. The
    positive control is the count while a read is held: its root is kept until `deepenEnd`."""
    from pokeuraou import engine as engine_mod

    def held() -> int:
        got = engine_mod.ask(pool.reg, lambda node: node._exchange({"kind": "deepenCounts"}))  # noqa: SLF001
        return int(got["heldPositions"])

    positions = _positions(pool, 2, seed=23)
    _read(pool, positions[0], 0, served, 300, levels=4)
    before = held()
    for pos in positions:
        for me in (0, 1):
            got = _read(pool, pos, me, served, 1500, levels=4)
            assert got.deepened.expanded > 0
    assert held() == before

    seen: list[int] = []
    _read(pool, positions[0], 0, served, 300, levels=4, progress=lambda step: seen.append(held()))
    assert seen and max(seen) > before, (seen, before)
    assert held() == before


def test_the_lines_are_walked_now_and_then_and_at_the_end(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """The port walks its tree for the lines (the guard's count) at most every
    `LINES_EVERY_MS`; a read whose last slice did not walk asks for one walk at the end, so
    the report's lines are the tree's as it ended: the same lines as a read that walked at
    every slice."""
    pos = _positions(pool, 1, seed=23)[0]

    def read(every: float) -> tuple:
        monkeypatch.setattr(engine_deepen, "LINES_EVERY_MS", every)
        fresh: list = []
        walks = engine_deepen.COUNTS["walks"]
        got = _read(pool, pos, 0, served, 600, levels=2,
                    progress=lambda s: fresh.append(s.root.port.get("linesFresh")))
        return got.deepened, fresh, engine_deepen.COUNTS["walks"] - walks

    seldom, fresh, walks = read(1e9)
    always, fresh_always, walks_always = read(0.0)
    # The positive control: slices answered the last walk's lines, and the end walked once.
    assert False in fresh and walks == 1
    assert all(f is not False for f in fresh_always) and walks_always == 0
    assert seldom.lines == always.lines and sum(seldom.lines) > 0
    assert seldom.expanded == always.expanded and seldom.cells == always.cells


def test_the_default_batch_is_eight(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """IKA-467: the user's choice of 11/28. The autouse fixture sets 1 for the other tests, so
    this one undoes it, starts a read that names no ``batch`` and checks the ``batch`` the port
    reports back in its snapshot, the one its request carried: 8. (The undo lifts the
    deepening's pin too, so the read names it.)"""
    monkeypatch.undo()
    assert engine_deepen.BATCH == 8
    pos = _positions(pool, 1, seed=29)[0]
    _got, snap = _last_snapshot(pool, pos, 0, served, 3000, search="deepen")
    assert snap["batch"] == 8


def test_solve_move_payoff_and_ev_loss_both_sides(pool, served) -> None:  # noqa: ANN001, F811
    """`include_payoff` is off by default (zero extra work on play/timed paths), and when on,
    both depth-1 (`belief_solve`: ``1 - p.T``) and deepened (`engine_deepen`: ``1 + p``) paths
    orient `payoff` in `me`'s [0, 1] units and agree on both sides."""
    pos = _positions(pool, 1, seed=11)[0]

    # Default (include_payoff=False): no payoff / ev_loss computed on either path
    for cells in (0, 60):
        plain = _read(pool, pos, 0, served, cells, levels=2)
        assert plain.payoff is None
        assert plain.ev_loss is None
        assert plain.foe_ev_loss is None

    # Depth-1 (belief_solve) vs engine_deepen at depth guard 1 (root matrix only): both sides must agree
    d1_0 = _read(pool, pos, 0, served, 0, include_payoff=True)
    d1_1 = _read(pool, pos, 1, served, 0, include_payoff=True)
    pd_0 = _read(pool, pos, 0, served, 1, levels=1, include_payoff=True)
    pd_1 = _read(pool, pos, 1, served, 1, levels=1, include_payoff=True)

    for res, me in ((d1_0, 0), (d1_1, 1), (pd_0, 0), (pd_1, 1)):
        assert res.payoff is not None
        assert res.ev_loss is not None
        assert res.foe_ev_loss is not None
        assert np.all(res.payoff >= -1e-6) and np.all(res.payoff <= 1.0 + 1e-6)
        side_val = res.value if me == 0 else 1.0 - res.value
        expected = float(res.strategy @ res.payoff @ np.asarray(res.model, dtype=np.float64))
        assert expected == pytest.approx(side_val, abs=1e-4)
        ev_loss_arr = np.asarray(res.ev_loss, dtype=np.float64)
        assert np.all(ev_loss_arr >= -1e-9)
        support = res.strategy > 1e-3
        assert np.all(ev_loss_arr[support] < 1e-3)

    # Zero-sum complement across sides on both paths, and unrefined cells match across paths
    assert np.allclose(d1_0.payoff + d1_1.payoff.T, 1.0, atol=1e-5)
    assert np.allclose(pd_0.payoff + pd_1.payoff.T, 1.0, atol=1e-5)
    total_cells = d1_0.payoff.size
    match_0 = int(np.sum(np.isclose(d1_0.payoff, pd_0.payoff, atol=1e-5)))
    match_1 = int(np.sum(np.isclose(d1_1.payoff, pd_1.payoff, atol=1e-5)))
    assert match_0 >= total_cells - pd_0.deepened.expanded
    assert match_1 >= total_cells - pd_1.deepened.expanded

    # Actual deepening on side 1 also stays in [0, 1] and matches side 1's equilibrium value
    deep_1 = _read(pool, pos, 1, served, 120, levels=2, include_payoff=True)
    assert deep_1.payoff is not None
    assert np.all(deep_1.payoff >= -1e-6) and np.all(deep_1.payoff <= 1.0 + 1e-6)
    expected_1 = float(deep_1.strategy @ deep_1.payoff @ np.asarray(deep_1.model, dtype=np.float64))
    assert expected_1 == pytest.approx(1.0 - deep_1.value, abs=1e-4)


def test_belief_solve_computes_no_payoff_unless_asked(pool, served) -> None:  # noqa: ANN001, F811
    """`search.belief_solve` leaves ``ev_loss``, ``col_ev_loss`` and ``payoff`` None by default
    (the play and match paths read none of them) and fills them with ``want_payoff``. The
    positive control: before ``want_payoff`` it filled them on every call."""
    from pokeuraou.search import belief_solve

    pos = _positions(pool, 1, seed=11)[0]
    ours = list(narrow(pool.reg, pos, 0, limit=6).actions)
    theirs = list(narrow(pool.reg, pos, 1, limit=6).actions)
    spreads = humanplay.open_spreads(pos)
    leaves = {0: served, 1: served}
    plain = belief_solve(pool.reg, pos, ours, theirs, spreads, leaves, budget=ChanceConfig.matrix())
    for side in (0, 1):
        assert plain[side].ev_loss is None
        assert plain[side].col_ev_loss is None
        assert plain[side].payoff is None
    asked = belief_solve(pool.reg, pos, ours, theirs, spreads, leaves, budget=ChanceConfig.matrix(),
                         want_payoff=True)
    for side in (0, 1):
        assert asked[side].ev_loss is not None
        assert asked[side].col_ev_loss is not None
        assert asked[side].payoff is not None
        np.testing.assert_array_equal(asked[side].strategy, plain[side].strategy)


def _hidden_spreads(pool, pos) -> dict:  # noqa: ANN001, F811
    """Side 1's bench hidden: one completion per pair of unseen sheet members, with uneven
    weights (so a plain mean would not pass for the weighted one); side 0 open."""
    import dataclasses

    from pokeuraou.hidden import completions

    comps = completions(pool.reg, pos, 1, list(pool.teams[1].sets))
    raw = np.arange(1, len(comps) + 1, dtype=np.float64)
    raw /= raw.sum()
    comps = [dataclasses.replace(c, weight=float(w)) for c, w in zip(comps, raw, strict=True)]
    return {0: humanplay.open_spreads(pos)[0], 1: comps}


def test_solve_move_payoff_is_the_weighted_sum_over_hidden_completions(pool, served) -> None:  # noqa: ANN001, F811
    """A hidden read (``exact`` False, K > 1 completions of side 1's bench): side 0's ``payoff``
    is the completions' matrices summed with their weights, and ``foe_ev_loss`` is the weighted
    sum of each completion's column loss under the read's own mixture, on the depth-1 path
    (`belief_solve`) and on the port's deepening at depth guard 1 (nothing refined)."""
    import dataclasses

    pos = _positions(pool, 1, seed=11)[0]
    ours = list(narrow(pool.reg, pos, 0, limit=6).actions)
    theirs = list(narrow(pool.reg, pos, 1, limit=6).actions)
    spreads = _hidden_spreads(pool, pos)
    comps = spreads[1]
    assert len(comps) > 1
    weights = np.asarray([c.weight for c in comps], dtype=np.float64)

    def read(spr: dict, cells: int, **kwargs) -> humanplay.SolvedMove:  # noqa: ANN003
        return humanplay.solve_move(pool.reg, pos, 0, ours, theirs, spr, served,
                                    budget=ChanceConfig.matrix(), exact=False, cells=cells,
                                    include_payoff=True, **kwargs)

    # Each completion alone (weight 1): its own matrix in side 0's [0, 1] units.
    singles = []
    for c in comps:
        alone = read({0: spreads[0], 1: [dataclasses.replace(c, weight=1.0)]}, 0)
        assert alone.payoff is not None
        singles.append(np.asarray(alone.payoff, dtype=np.float64))
    expected = sum(w * p for w, p in zip(weights, singles, strict=True))

    d1 = read(spreads, 0)
    pd = read(spreads, 1, levels=1)
    for res in (d1, pd):
        assert res.payoff is not None and res.ev_loss is not None and res.foe_ev_loss is not None
        assert res.payoff.shape == expected.shape
        assert np.all(res.payoff >= -1e-6) and np.all(res.payoff <= 1.0 + 1e-6)
        ev_loss = np.asarray(res.ev_loss, dtype=np.float64)
        assert np.all(ev_loss >= -1e-9)
        assert np.all(ev_loss[res.strategy > 1e-3] < 1e-3)
        assert len(res.foe_ev_loss) == expected.shape[1]
        assert min(res.foe_ev_loss) >= -1e-9
    # Depth 1: the column loss under d1's own mixture, completion by completion, weighted.
    x = np.asarray(d1.strategy, dtype=np.float64)
    foe = sum(w * ((x @ p) - (x @ p).min()) for w, p in zip(weights, singles, strict=True))
    np.testing.assert_allclose(d1.foe_ev_loss, foe, atol=1e-6)
    np.testing.assert_allclose(d1.payoff, expected, atol=1e-6)
    unrefined = int(np.sum(np.isclose(pd.payoff, expected, atol=1e-5)))
    assert unrefined >= expected.size - pd.deepened.expanded
    # The weights are uneven, so the plain mean is a different matrix (the check can fail).
    assert not np.allclose(np.mean(singles, axis=0), expected, atol=1e-6)


def _decided_position(pool, seed: int):  # noqa: ANN001, ANN202, F811
    """Side 1 down to one Pokemon on the board, at 1 HP, poisoned and holding nothing. For the
    seeds the test reads (5 and 6) every turn ends the game in side 0's favour, so every cell of
    the root is worth 1; the test checks that on the depth-1 prices before it reads."""
    pos = _positions(pool, 1, seed=seed)[0]
    side = pos.sides[1]
    last = next(m for m in side.pokemon if m.active_index is not None)
    for mon in side.pokemon:
        if mon is last:
            mon.hp, mon.status, mon.item = 1, "psn", None
        else:
            mon.hp, mon.fainted = 0, True
    return pos


def _prices(snap: dict) -> np.ndarray:
    import base64

    return np.frombuffer(base64.b64decode(snap["prices"]), dtype="<f8")


def test_a_decided_root_is_read_no_further(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """A root whose equilibrium plays only cells with d(1 - d) under `engine_deepen.DECIDED` is
    decided: the read stops before its first refinement (`decided` in the snapshot) and answers
    the depth-1 game. A threshold above every cell's d(1 - d) (0.26) stops any read at once, with
    the swap oracle too; the positive control is the same read with the stop off (0), which
    refines cells (the exe before the stop refined 12 here). A read that widens its root as it
    goes (``grow``) does not stop."""
    from pokeuraou.actions import side_actions

    pos = _positions(pool, 1, seed=31)[0]
    outside = (side_actions(pool.reg, pos, 0), side_actions(pool.reg, pos, 1))
    monkeypatch.setattr(engine_deepen, "DECIDED", 0.26)
    stopped, snap = _last_snapshot(pool, pos, 0, served, 3000)
    assert snap["expanded"] == 0, "a read past a decided root"
    assert snap["decided"] is True
    _wide, wide = _last_snapshot(pool, pos, 0, served, 30000, outside=outside)
    assert wide["widened"] > 0 and wide["expanded"] == 0 and wide["decided"] is True
    _grown, grown = _last_snapshot(pool, pos, 0, served, 3000, grow=lambda spent: None)
    assert grown["decided"] is False and grown["expanded"] > 0
    monkeypatch.setattr(engine_deepen, "DECIDED", 0.0)
    _plain_read, plain = _last_snapshot(pool, pos, 0, served, 3000)
    assert plain["decided"] is False and plain["expanded"] > 0
    depth1 = _read(pool, pos, 0, served, 0)
    np.testing.assert_allclose(stopped.strategy, depth1.strategy, atol=1e-9)
    monkeypatch.setattr(engine_deepen, "DECIDED", 1e-6)
    for seed in (5, 6):
        steps: list = []
        got = _read(pool, _decided_position(pool, seed), 0, served, 3000, levels=4, progress=steps.append)
        first, last = steps[0].root.port, steps[-1].root.port
        np.testing.assert_array_equal(_prices(first), 1.0)
        assert last["decided"] is True and last["expanded"] == 0, seed
        assert got.value == pytest.approx(1.0)
        np.testing.assert_array_equal(np.asarray(first["x"]), np.asarray(last["x"]))


@pytest.mark.parametrize("me", [0, 1])
def test_the_decided_stop_leaves_an_undecided_read_as_it_was(pool, served, monkeypatch, me) -> None:  # noqa: ANN001, F811
    """On positions no cell of which is decided (the stand-in leaf is in [0.05, 0.95]), the read
    with the stop (`engine_deepen.DECIDED`, 1e-6) is the read without it, to the bit, for either
    side (side 1's prices are side 0's negated: a wrong sign would stop every side-1 read)."""
    for pos in _positions(pool, 2, seed=37):
        monkeypatch.setattr(engine_deepen, "DECIDED", 1e-6)
        on, snap_on = _last_snapshot(pool, pos, me, served, 1500)
        monkeypatch.setattr(engine_deepen, "DECIDED", 0.0)
        off, snap_off = _last_snapshot(pool, pos, me, served, 1500)
        assert snap_on["decided"] is False and snap_on["expanded"] > 0
        np.testing.assert_array_equal(on.strategy, off.strategy)
        assert on.value == off.value and snap_on["expanded"] == snap_off["expanded"]
        assert snap_on["cells"] == snap_off["cells"]


def test_a_move_names_its_own_decided_threshold(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """`solve_move`'s ``decided`` (a time match's per-condition knob) replaces
    `engine_deepen.DECIDED` for that read: 0.26 stops the read at once where the module's value
    (0) would not, and 0 lets it refine where the module's value (0.26) would stop it."""
    pos = _positions(pool, 1, seed=31)[0]
    monkeypatch.setattr(engine_deepen, "DECIDED", 0.0)
    _stopped, snap = _last_snapshot(pool, pos, 0, served, 3000, decided=0.26)
    assert snap["expanded"] == 0 and snap["decided"] is True
    monkeypatch.setattr(engine_deepen, "DECIDED", 0.26)
    _read_on, plain = _last_snapshot(pool, pos, 0, served, 3000, decided=0.0)
    assert plain["expanded"] > 0 and plain["decided"] is False


# ----------------------------------------------------------------------------- H2's child oracle

_ORACLE_KEYS = ("cells", "steps", "expanded", "refused", "fills", "nodes", "depth", "rootSolves",
                "value", "x", "ys", "prices", "deep", "levelSum", "rootSum", "own", "other")


def test_a_child_oracle_off_or_no_wider_than_the_child_is_the_read_without_it(pool, served) -> None:  # noqa: ANN001, F811
    """H2: ``child_oracle`` None is the read before it, to the bit, and so is an oracle whose
    base and pool are both `CHILD_WIDTH` (the same menus, no candidate: each child is filled
    in one request, as before). Only the snapshot's ``childOracle`` names it, with nothing done.
    The comparison can fail: an oracle of base 7 reads another tree (the positive control)."""
    same = engine_deepen.ChildOracle(engine_deepen.CHILD_WIDTH, engine_deepen.CHILD_WIDTH, 1)
    narrower = engine_deepen.ChildOracle(engine_deepen.CHILD_WIDTH - 1, engine_deepen.CHILD_WIDTH, 1)
    moved = 0
    for pos in _positions(pool, 2, seed=29):
        for me in (0, 1):
            _a, plain = _last_snapshot(pool, pos, me, served, 2000, batch=4)
            _b, off = _last_snapshot(pool, pos, me, served, 2000, batch=4, child_oracle=None)
            _c, wide = _last_snapshot(pool, pos, me, served, 2000, batch=4, child_oracle=same)
            _d, other = _last_snapshot(pool, pos, me, served, 2000, batch=4, child_oracle=narrower)
            assert "childOracle" not in plain and "childOracle" not in off
            assert wide["childOracle"]["nodes"] == 0 and wide["childOracle"]["added"] == 0
            for key in _ORACLE_KEYS:
                assert plain[key] == off[key] == wide[key], key
            assert other["childOracle"]["nodes"] > 0
            moved += any(plain[key] != other[key] for key in ("cells", "prices", "deep"))
    assert moved > 0, "an oracle of another base read the same trees"


def _capture_children(monkeypatch, store: list, base: int) -> None:  # noqa: ANN001
    """Before each read ends: its refined root cells' children (`deepenRun`'s ``dump``) and,
    for each, two fills without the oracle (``fill``): its menus as the read left them, and the
    first ``base`` of each (the menus the oracle started from)."""
    from pokeuraou.engine_client import RustNode

    original = RustNode._exchange  # noqa: SLF001

    def exchange(self, request):  # noqa: ANN001, ANN202
        if isinstance(request, dict) and request.get("kind") == "deepenEnd":
            run = {"kind": "deepenRun", "id": request["id"], "steps": 0, "walk": False}
            last = original(self, run)
            dumped = original(self, {**run, "dump": last["deep"]})
            nodes = [b["node"] for cell in dumped["dump"] for b in cell["branches"] or []
                     if "node" in b]
            asks = [{"position": n["position"], "rows": n["rows"], "cols": n["cols"]} for n in nodes]
            asks += [{"position": n["position"], "rows": n["rows"][:base], "cols": n["cols"][:base]}
                     for n in nodes]
            filled = original(self, {**run, "fill": asks})["fill"]
            store.append((nodes, filled[:len(nodes)], filled[len(nodes):], last))
        return original(self, request)

    monkeypatch.setattr(RustNode, "_exchange", exchange)


def test_a_malformed_fill_check_is_a_fault_and_keeps_the_read(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """``deepenRun``'s ``fill`` (a test and debug hook) answers a malformed ask with a fault
    instead of a panic, which would lose the read: a position without two sides, and a held
    number the port does not hold. The read is still there to end (``ended``), and a good ask
    beside them is filled (the positive control)."""
    from pokeuraou.engine_client import RustNode

    original = RustNode._exchange  # noqa: SLF001
    seen: list = []

    def exchange(self, request):  # noqa: ANN001, ANN202
        if isinstance(request, dict) and request.get("kind") == "deepenEnd":
            run = {"kind": "deepenRun", "id": request["id"], "steps": 0, "walk": False}
            node = original(self, {**run, "dump": original(self, run)["deep"][:1]})["dump"][0]
            good = next(b["node"] for b in node["branches"] if "node" in b)
            asks = [{"position": {"sides": []}, "rows": good["rows"], "cols": good["cols"]},
                    {"position": {"held": 987654321}, "rows": good["rows"], "cols": good["cols"]},
                    {"position": good["position"], "rows": good["rows"], "cols": good["cols"]}]
            seen.append(original(self, {**run, "fill": asks})["fill"])
            seen.append(good["payoff"])
            ended = original(self, request)
            seen.append(ended)
            return ended
        return original(self, request)

    monkeypatch.setattr(RustNode, "_exchange", exchange)
    pos = _positions(pool, 1, seed=41)[0]
    _read(pool, pos, 0, served, 1500, levels=1, batch=4)
    fills, payoff, ended = seen
    assert "fault" in fills[0] and "two sides" in fills[0]["fault"], fills[0]
    assert "fault" in fills[1], fills[1]
    assert fills[2].get("payoff") == payoff, fills[2]
    assert ended == {"ended": True}


def test_a_child_the_oracle_grew_is_its_menus_filled_at_once(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """H2: a child the oracle grew (from 3 a side, out of the Q's 8) holds the matrix one fill of
    its final menus gives, to the bit, and the value of that matrix's game: its cells, asked in
    pieces (the base, the probes, the added row and column), are each the cell a whole fill
    gives. On 1 thread (each child filled as it is adopted) and on 3 (on the cell threads). The
    positive control: some grown child's value is not its base's, so the rows and columns
    ranked past the base by the Q moved it."""
    oracle = engine_deepen.ChildOracle(3, 8, 2)
    store: list = []
    _capture_children(monkeypatch, store, oracle.base)
    try:
        for threads in (1, 3):
            humanplay.use_threads(threads)
            for pos in _positions(pool, 2, seed=41):
                _read(pool, pos, 0, served, 1500, levels=1, batch=4, child_oracle=oracle)
    finally:
        humanplay.use_threads(1)
    grown = moved = 0
    for nodes, whole, base, last in store:
        assert last["childOracle"]["nodes"] > 0
        for node, fill, start in zip(nodes, whole, base, strict=True):
            assert not node["refined"], "a level-1 child was refined under levels=1"
            assert fill["payoff"] == node["payoff"]
            assert fill["value"] == node["value"]
            if len(node["rows"]) > oracle.base or len(node["cols"]) > oracle.base:
                grown += 1
                moved += abs(start["value"] - node["value"]) > oracle.tol
    assert grown > 0, "the oracle grew no child"
    assert moved > 0, "no grown child's value left its base's"


def test_the_child_oracle_adds_what_the_base_missed(pool, served) -> None:  # noqa: ANN001, F811
    """H2's positive control on a read: an oracle from 2 a side over the Q's 8 adds rows or
    columns (and probes for them, counted among the read's cells), and the read's root is not
    the one a child of 2 a side alone gives (``2:2:1``: the same base, no candidate)."""
    added = probed = moved = 0
    for pos in _positions(pool, 2, seed=43):
        _a, alone = _last_snapshot(pool, pos, 0, served, 2000, batch=4,
                                   child_oracle=engine_deepen.ChildOracle(2, 2, 1))
        _b, grown = _last_snapshot(pool, pos, 0, served, 2000, batch=4,
                                   child_oracle=engine_deepen.ChildOracle(2, 8, 1))
        assert alone["childOracle"]["added"] == 0 and alone["childOracle"]["probeCells"] == 0
        added += grown["childOracle"]["added"]
        probed += grown["childOracle"]["probeCells"]
        moved += alone["prices"] != grown["prices"] or alone["value"] != grown["value"]
        assert grown["cells"] >= 2000
    assert added > 0 and probed > 0 and moved > 0, (added, probed, moved)


def test_a_child_is_one_fill_however_many_rectangles_its_oracle_asks(pool, served) -> None:  # noqa: ANN001, F811
    """H2: the read's ``fills`` (what a `deepen.Cost` prices at ``fill``, about 5 ms each) is one
    a child, with the oracle as without it: a step sends every child's rectangles of a stage in
    one request, so a rectangle is no crossing; the probes are paid for in ``cells``. With no
    root oracle and no cache, every fill is an adopted child (``nodes``). The positive control:
    the oracle's children asked more rectangles than one each (``childOracle.rects``)."""
    for pos in _positions(pool, 2, seed=43):
        _a, plain = _last_snapshot(pool, pos, 0, served, 2000, batch=4)
        _b, grown = _last_snapshot(pool, pos, 0, served, 2000, batch=4,
                                   child_oracle=engine_deepen.ChildOracle(2, 8, 1))
        assert plain["fills"] == plain["nodes"] > 0, (plain["fills"], plain["nodes"])
        assert grown["fills"] == grown["nodes"] > 0, (grown["fills"], grown["nodes"])
        assert grown["childOracle"]["rects"] > grown["fills"], grown["childOracle"]


def test_a_read_turns_its_child_oracle_and_cache_off_whatever_the_defaults(
        pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """H2 and H5: `solve_move`'s ``child_oracle=False`` and ``child_cache=False`` (a condition's
    ``coracle=off`` and ``ccache=off``) turn them off for that read where
    `engine_deepen.CHILD_ORACLE` and `engine_deepen.CHILD_CACHE` are on, as ``decided=0`` does
    `DECIDED`: the read is the one with the defaults off, to the bit. The positive control: left
    out, the read takes the defaults (both named in its snapshot, the oracle at work)."""
    pos = _positions(pool, 1, seed=5)[0]
    _a, before = _last_snapshot(pool, pos, 0, served, 2000, batch=4)
    monkeypatch.setattr(engine_deepen, "CHILD_ORACLE", engine_deepen.ChildOracle(2, 8, 1))
    monkeypatch.setattr(engine_deepen, "CHILD_CACHE", True)
    _b, default = _last_snapshot(pool, pos, 0, served, 2000, batch=4)
    _c, off = _last_snapshot(pool, pos, 0, served, 2000, batch=4, child_oracle=False,
                             child_cache=False)
    assert default["childOracle"]["nodes"] > 0 and "childCache" in default
    assert "childOracle" not in off and "childCache" not in off
    assert ({k: v for k, v in off.items() if k not in _TIME_KEYS}
            == {k: v for k, v in before.items() if k not in _TIME_KEYS})


def _pivot_position(pool):  # noqa: ANN001, ANN202, F811
    """A position with Incineroar (Parting Shot) leading side 1: its turns pause mid-turn for
    the switch, so a child's cells are folded from a tree (`RectLeaves::matrix`'s ``folds``)."""
    rng = np.random.default_rng(3)
    sets = list(pool.teams[1].sets)
    pivot = next(s for s in sets if s.species.lower() == "incineroar")
    assert "partingshot" in pivot.moves
    four = [list(pool.teams[0].sets)[:4], [pivot] + [s for s in sets if s is not pivot][:3]]
    return position_from_sets(pool.reg, four[0], four[1], rng=rng)


def test_a_folded_child_cell_is_the_cell_a_whole_fill_gives(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """A child's rectangles, scored in one request and read back by `RectLeaves::matrix`, give
    the matrix the ``beliefNode`` road (`beliefFold`'s, ``deepenRun``'s ``fill``) gives, to the
    bit, where cells are folded from a paused turn's tree (Parting Shot), and not only summed
    over spans. Without the oracle (one rectangle a child, so each folded cell counted is in a
    compared matrix) and with it, on 1 thread and on 3. The positive control: folded cells were
    read (``foldedCells``)."""
    pos = _pivot_position(pool)
    store: list = []
    _capture_children(monkeypatch, store, 3)
    reads = []
    try:
        for threads in (1, 3):
            humanplay.use_threads(threads)
            for oracle in (None, engine_deepen.ChildOracle(3, 8, 1)):
                for me in (0, 1):
                    _read(pool, pos, me, served, 1500, levels=1, batch=4, child_oracle=oracle)
                    reads.append((oracle, store[-1]))
    finally:
        humanplay.use_threads(1)
    compared = 0
    for oracle, (nodes, whole, _base, last) in reads:
        if oracle is None:
            assert last["foldedCells"] > 0, "no child cell was folded; the check would be vacuous"
        for node, fill in zip(nodes, whole, strict=True):
            assert not node["refined"], "a level-1 child was refined under levels=1"
            assert fill["payoff"] == node["payoff"] and fill["value"] == node["value"]
            compared += 1
    assert compared > 0


# ----------------------------------------------------------------------------- H5's child cache

_TIME_KEYS = {"elapsedMs", "phaseUs", "waitUs", "id", "stopped", "linesFresh", "parallelFills"}


def test_a_read_without_the_child_cache_is_the_read_before_it(pool, served) -> None:  # noqa: ANN001, F811
    """H5: ``child_cache`` False (and None, `CHILD_CACHE`'s off) is the read without it, to the bit,
    and its snapshot says nothing of a cache. The positive control: the cache on names what it
    did, every child a miss or a hit, and a read that meets a child twice (seed 5's second
    position) charged it once and saved the copy's cells."""
    assert engine_deepen.CHILD_CACHE is False
    pos = _positions(pool, 2, seed=5)[1]
    for oracle in (None, engine_deepen.ChildOracle(3, 8, 1)):
        _a, plain = _last_snapshot(pool, pos, 0, served, 3000, batch=8, child_oracle=oracle)
        _b, off = _last_snapshot(pool, pos, 0, served, 3000, batch=8, child_oracle=oracle,
                                 child_cache=False)
        _c, on = _last_snapshot(pool, pos, 0, served, 3000, batch=8, child_oracle=oracle,
                                child_cache=True)
        assert "childCache" not in plain and "childCache" not in off
        assert ({k: v for k, v in plain.items() if k not in _TIME_KEYS}
                == {k: v for k, v in off.items() if k not in _TIME_KEYS})
        cache = on["childCache"]
        assert cache["hits"] > 0 and cache["savedCells"] > 0, cache
        # No child here is refused: each one adopted is a node, a hit or a miss.
        assert on["refused"] == 0 and cache["hits"] + cache["misses"] == on["nodes"], cache


def test_a_cached_child_is_its_position_filled_afresh(pool, served, monkeypatch) -> None:  # noqa: ANN001, F811
    """H5: under the child cache, every child of a position the read met before is the first
    one's copy: the same menus, matrix and equilibrium, to the bit; each is the matrix one fill of
    its menus gives (`deepenRun`'s ``fill``, the ``beliefNode`` road) and its value; and a
    position the read without the cache also made a child of has the same child there. On 1 and
    3 threads, which read the same tree. The positive control: the read met a position twice."""
    import json

    oracle = engine_deepen.ChildOracle(3, 8, 1)
    pos = _positions(pool, 2, seed=5)[1]
    store: list = []
    _capture_children(monkeypatch, store, oracle.base)
    snaps = {}
    try:
        for threads in (1, 3):
            humanplay.use_threads(threads)
            for cache in (True, False):
                _read(pool, pos, 0, served, 1500, levels=1, batch=8, child_oracle=oracle,
                      child_cache=cache)
                snaps[threads, cache] = store[-1]
    finally:
        humanplay.use_threads(1)
    one, three = snaps[1, True][3], snaps[3, True][3]
    assert ({k: v for k, v in one.items() if k not in _TIME_KEYS}
            == {k: v for k, v in three.items() if k not in _TIME_KEYS})
    assert one["childCache"]["hits"] > 0, one["childCache"]
    met: dict[str, dict] = {}
    twice = 0
    for nodes, whole, _base, _last in (snaps[1, True], snaps[3, True]):
        for node, fill in zip(nodes, whole, strict=True):
            assert not node["refined"], "a level-1 child was refined under levels=1"
            assert fill["payoff"] == node["payoff"] and fill["value"] == node["value"]
            key = json.dumps(node["position"], sort_keys=True)
            mine = {k: node[k] for k in ("rows", "cols", "payoff", "value", "x", "y")}
            if key in met:
                assert met[key] == mine
            met[key] = mine
        keys = [json.dumps(n["position"], sort_keys=True) for n in nodes]
        twice += len(keys) - len(set(keys))
    assert twice > 0, "no position was met twice"
    shared = 0
    for node in snaps[1, False][0]:
        key = json.dumps(node["position"], sort_keys=True)
        if key in met:
            shared += 1
            assert met[key] == {k: node[k] for k in ("rows", "cols", "payoff", "value", "x", "y")}
    assert shared > 0
