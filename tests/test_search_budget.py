"""Phase E-2b: the typed search budget (`deepen.SearchBudget`).

What has to hold, each against the failure it prevents:

- **each budget sends its own wire keys** (a fake port): a `WallBudget` slices of ``ms`` and
  caps M-SM's tree by its seconds; a raw `CountedBudget` hands the port ``cells``, a priced one
  steps once a slice (the deepening with a ``batch`` cap); a `SimBudget` hands ``sims`` (M-SM
  only); an `EndlessBudget` slices wall time until its stop fires, or one step a slice when
  ``stepped``, or stops at ``cap_ms``. No budget sends another's key.
- **stop and gate are read**: a stop ends the read at its next reading, a gate holds it past
  its budget; the legacy ``(cost, cells)`` pair sends what its `CountedBudget` sends.
- **bad budgets are refused** when built: negative, NaN or infinite amounts, a bare
  `SmPrices`, a gate on raw cells, a non-callable stop.
- **the count clock is the same read, typed or legacy** (the real port): value, strategy,
  model, report and counts to the bit, the deepening and M-SM; another budget reads another
  answer (the control that the comparison can fail).
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import numpy as np
import pytest

from pokeuraou import deepen, engine, engine_deepen, humanplay
from pokeuraou.action_filter import narrow
from pokeuraou.actions import MoveAction, PassAction, SideAction
from pokeuraou.chance import ChanceConfig
from pokeuraou.deepen import (
    ENDLESS,
    CountedBudget,
    EndlessBudget,
    SimBudget,
    WallBudget,
)

from .test_humanplay import pool  # noqa: F401 - the fixture
from .test_portdeepen import _positions, served  # noqa: F401 - the fixtures


def _move(move_id: str, index: int, target: int | None = 1) -> SideAction:
    return SideAction(
        slots=(MoveAction(slot=0, move_index=index, move_id=move_id, target=target), PassAction(slot=1))
    )


OURS = [_move("closecombat", 1), _move("protect", 2, None)]
THEIRS = [_move("earthpower", 1), _move("protect", 2, None)]
LOCAL = deepen.COSTS["local", 1]


# ------------------------------------------------------------------------------ a fake port


class FakePort:
    """A port whose step adds 10 cells (one refinement, one fill) and 4 simulations; a run
    takes ``steps`` steps, else steps to its ``cells`` / ``sims`` cap, else one (a slice of
    ``ms``). ``stop_after`` runs sets ``event``."""

    def __init__(self, event: threading.Event | None = None, stop_after: int = 0) -> None:
        self.sent: list[dict[str, Any]] = []
        self.counts = {"cells": 0, "refines": 0, "fills": 0, "sims": 0, "steps": 0}
        self.event = event
        self.stop_after = stop_after
        self.runs = 0

    def snap(self) -> dict[str, Any]:
        c = self.counts
        return {
            "own": engine_deepen._codes(OURS), "other": engine_deepen._codes(THEIRS),  # noqa: SLF001
            "x": [0.5, 0.5], "ys": [[0.5, 0.5]], "value": 0.5, "classes": 1,
            "cells": c["cells"], "refines": c["refines"], "fills": c["fills"], "probed": 0,
            "levelSum": c["refines"], "rootSum": 4 * c["refines"], "exhausted": False,
            "lines": [0, 0, 0, 0], "linesFresh": True, "expanded": c["refines"], "depth": 2,
            "refused": 0, "widened": 0, "swapped": 0, "grown": 0, "grownCells": 0, "guarded": 0,
            "childPasses": 0, "childRanked": 0, "batch": 1, "steps": c["steps"],
            "unmodelled": [], "leafRequests": c["fills"],
            "sm": {"sims": c["sims"], "batches": c["steps"], "leafEvals": c["sims"], "turns": c["sims"],
                   "expansions": c["steps"]},
        }

    def _step(self) -> None:
        for key, add in (("cells", 10), ("refines", 1), ("fills", 1), ("sims", 4), ("steps", 1)):
            self.counts[key] += add

    def _exchange(self, request: dict[str, Any]) -> dict[str, Any]:
        self.sent.append(request)
        kind = request["kind"]
        if kind in ("deepenStart", "smStart"):
            return {**self.snap(), "id": 7}
        if kind == "deepenEnd":
            return {}
        self.runs += 1
        # A read that slices without end is a fault here, not a hang.
        assert self.runs < 20_000, "the read never stopped"
        if "steps" in request:
            taken = 0
            while taken < int(request["steps"]) and not self._capped(request):
                self._step()
                taken += 1
        elif "cells" in request or "sims" in request:
            while not self._capped(request):
                self._step()
        else:
            time.sleep(min(float(request.get("ms", 0.0)), 2.0) / 1000.0)
            self._step()
        if self.event is not None and self.stop_after and self.runs >= self.stop_after:
            self.event.set()
        return {**self.snap(), "id": 7}

    def _capped(self, request: dict[str, Any]) -> bool:
        return ("cells" in request and self.counts["cells"] >= int(request["cells"])) or (
            "sims" in request and self.counts["sims"] >= int(request["sims"]))


@pytest.fixture
def port(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """`deepen_move` on the fake port: no leaf, no encoder, no Q."""
    from pokeuraou import beliefnode, encode

    holder: dict[str, FakePort] = {"port": FakePort()}
    monkeypatch.setattr(engine, "ask", lambda reg, fn: fn(holder["port"]))
    monkeypatch.setattr(beliefnode, "served_leaf", lambda leaf, why: type("S", (), {"encoder": None})())
    monkeypatch.setattr(beliefnode, "_encoder_for", lambda reg: None)
    monkeypatch.setattr(beliefnode, "node_request", lambda *a, **k: ({"kind": "beliefNode"}, [], []))
    monkeypatch.setattr(encode, "rules_of", lambda _served: None)
    monkeypatch.setattr(engine_deepen, "_q_server", lambda reg, vp=False: {})
    return holder


def _read(holder: dict[str, FakePort], search: str = "deepen", fake: FakePort | None = None,
          **kwargs: Any) -> tuple[engine_deepen.Answer, FakePort]:  # noqa: ANN401
    holder["port"] = fake or FakePort()
    item = type("Item", (), {"weight": 1.0, "exact": True, "slots": ()})()
    got = engine_deepen.deepen_move(None, None, 0, list(OURS), list(THEIRS), [item], None,
                                    budget=None, search=search, **kwargs)
    return got, holder["port"]


def _runs(fake: FakePort) -> list[dict[str, Any]]:
    return [r for r in fake.sent if r["kind"] in ("deepenRun", "smRun")]


def _start(fake: FakePort) -> dict[str, Any]:
    return next(r for r in fake.sent if r["kind"] in ("deepenStart", "smStart"))


BUDGET_KEYS = {"ms", "cells", "sims", "batch"}


def _keys(run: dict[str, Any]) -> set[str]:
    return BUDGET_KEYS & set(run)


# ------------------------------------------------------------------------------ the wire


@pytest.mark.parametrize("search", ["deepen", "sm"])
def test_a_wall_budget_slices_milliseconds_and_caps_the_tree_by_its_seconds(port, search) -> None:  # noqa: ANN001
    got, fake = _read(port, search, search_budget=WallBudget(ms=40.0, start=time.perf_counter()))
    runs = _runs(fake)
    assert runs and all(_keys(r) == {"ms"} for r in runs), runs[:3]
    assert all(engine_deepen.SLICE_MIN_MS <= r["ms"] <= engine_deepen.SLICE_MS for r in runs)
    assert got.deepened.budget == 40 and got.deepened.stop == "budget"
    if search == "sm":
        assert _start(fake)["sm"]["maxNodes"] == engine_deepen.sm_max_nodes(0.04)
    # A start before the read's own start is read: a budget spent before the read is no read.
    _late, spent = _read(port, search, search_budget=WallBudget(ms=40.0, start=time.perf_counter() - 1.0))
    assert _runs(spent) == []


@pytest.mark.parametrize("search", ["deepen", "sm"])
def test_raw_counted_cells_go_to_the_port_and_leave_the_tree_cap_alone(port, search) -> None:  # noqa: ANN001
    got, fake = _read(port, search, search_budget=CountedBudget(cells=50))
    runs = _runs(fake)
    assert runs and all(_keys(r) == {"cells"} and r["cells"] == 50 for r in runs)
    assert got.deepened.cells >= 50 and got.deepened.budget == 50
    if search == "sm":
        assert "maxNodes" not in _start(fake)["sm"]


def test_priced_counted_work_steps_once_a_slice(port) -> None:  # noqa: ANN001
    cells = 400.0
    got, fake = _read(port, "deepen", search_budget=CountedBudget(cells=cells, prices=LOCAL))
    runs = _runs(fake)
    assert runs and all(r["steps"] == 1 and _keys(r) == {"batch"} for r in runs)
    # The first step is capped at one priced child's refinement and the root's cells.
    first = LOCAL.ms(1, 1, 1 + engine_deepen.CHILD_WIDTH ** 2) + LOCAL.root * 4
    assert runs[0]["batch"] == max(1, math.ceil(cells / (first / LOCAL.cell)))
    assert got.deepened.stop == "budget"
    _sm, smfake = _read(port, "sm", search_budget=CountedBudget(cells=cells, prices=LOCAL))
    assert all(r["steps"] == 1 and _keys(r) == set() for r in _runs(smfake))
    assert "maxNodes" not in _start(smfake)["sm"]


def test_a_sim_budget_sends_simulations_to_m_sm_only(port) -> None:  # noqa: ANN001
    got, fake = _read(port, "sm", search_budget=SimBudget(sims=12))
    runs = _runs(fake)
    assert runs and all(_keys(r) == {"sims"} and r["sims"] == 12 for r in runs)
    assert fake.counts["sims"] >= 12 and got.deepened.budget == 12
    assert "maxNodes" not in _start(fake)["sm"]
    with pytest.raises(ValueError, match="search='sm'"):
        _read(port, "deepen", search_budget=SimBudget(sims=12))


@pytest.mark.parametrize("search", ["deepen", "sm"])
def test_an_endless_budget_reads_until_its_stop(port, search) -> None:  # noqa: ANN001
    stop = threading.Event()
    got, fake = _read(port, search, fake=FakePort(stop, stop_after=3),
                      search_budget=EndlessBudget(stop=stop.is_set))
    runs = _runs(fake)
    assert len(runs) == 3 and all(_keys(r) == {"ms"} for r in runs)
    assert got.deepened.budget == ENDLESS and got.deepened.stop == "budget"
    if search == "sm":
        assert _start(fake)["sm"]["maxNodes"] == engine_deepen.SM_MAX_NODES
    # Stepped: one step a slice, uncapped, and the port's own tree cap.
    stop = threading.Event()
    _got, fake = _read(port, search, fake=FakePort(stop, stop_after=5),
                       search_budget=EndlessBudget(stop=stop.is_set, stepped=True))
    runs = _runs(fake)
    assert len(runs) == 5 and all(r["steps"] == 1 and _keys(r) == set() for r in runs)
    assert fake.counts["steps"] == 5
    if search == "sm":
        assert "maxNodes" not in _start(fake)["sm"]
    # Capped: it stops at its cap with no stop set, its tree capped by the cap's seconds.
    got, fake = _read(port, search, search_budget=EndlessBudget(stop=lambda: False, cap_ms=30.0))
    assert _runs(fake) and got.deepened.budget == 30 and got.deepened.stop == "budget"
    if search == "sm":
        assert _start(fake)["sm"]["maxNodes"] == engine_deepen.sm_max_nodes(0.03)


def test_the_legacy_pair_sends_what_its_counted_budget_sends(port) -> None:  # noqa: ANN001
    for cost in (None, LOCAL):
        _a, legacy = _read(port, "deepen", cells=300, cost=cost)
        _b, typed = _read(port, "deepen", search_budget=CountedBudget(cells=300, prices=cost))
        assert legacy.sent == typed.sent
    with pytest.raises(ValueError, match="not both"):
        _read(port, "deepen", cells=300, search_budget=CountedBudget(cells=300))
    with pytest.raises(ValueError, match="needs a budget"):
        _read(port, "deepen")
    with pytest.raises(TypeError, match="SearchBudget"):
        _read(port, "deepen", search_budget=LOCAL)
    with pytest.raises(TypeError, match="legacy cost"):
        _read(port, "deepen", cells=300, cost=object())


# ------------------------------------------------------------------------------ stop and gate


@pytest.mark.parametrize("clock", ["wall", "count"])
def test_a_stop_ends_the_read_and_the_halt_says_it_did(port, clock) -> None:  # noqa: ANN001
    brake = humanplay.MemoryBrake()
    begun: list[bool] = []
    brake.on_begin = lambda: begun.append(True)
    halt = humanplay.Halt(brake)
    assert begun == [True], "a MemoryBrake hears the move start"
    sb = (WallBudget(ms=60_000.0, stop=halt) if clock == "wall"
          else CountedBudget(cells=10**6, prices=LOCAL, stop=halt))
    got, fake = _read(port, "deepen", fake=FakePort(brake, stop_after=2), search_budget=sb)
    assert len(_runs(fake)) == 2 and halt.stopped and got.deepened.stop == "budget"
    # The control: unset, the brake reads nothing and the same counted read runs to its budget.
    free = humanplay.Halt(threading.Event())
    _got, fake = _read(port, "deepen", search_budget=CountedBudget(cells=200, prices=LOCAL, stop=free))
    _bare, bare = _read(port, "deepen", search_budget=CountedBudget(cells=200, prices=LOCAL))
    assert not free.stopped and fake.sent == bare.sent


def test_a_gate_holds_the_read_past_its_budget_until_ready(port) -> None:  # noqa: ANN001
    cells = 200.0
    _plain, bare = _read(port, "deepen", search_budget=CountedBudget(cells=cells, prices=LOCAL))
    gate = humanplay.PonderGate(cells, 10 * cells, None, replay=True, stop_at=None)
    tally = humanplay.Tally(gate)
    _held, held = _read(port, "deepen", search_budget=CountedBudget(cells=cells, prices=LOCAL, gate=tally))
    # No stop point: held past the budget to the cap.
    assert gate.held and gate.capped and held.counts["steps"] > bare.counts["steps"]
    assert tally.last >= 10 * cells


# ------------------------------------------------------------------------------ validation


@pytest.mark.parametrize("bad", [-1.0, float("nan"), float("inf"), -float("inf")])
def test_bad_amounts_are_refused(bad: float) -> None:
    with pytest.raises(ValueError, match="finite and >= 0"):
        WallBudget(ms=bad)
    with pytest.raises(ValueError, match="finite and >= 0"):
        CountedBudget(cells=bad)
    with pytest.raises(ValueError, match="finite and >= 0"):
        EndlessBudget(stop=lambda: False, cap_ms=bad)


def test_bad_budgets_are_refused() -> None:
    with pytest.raises(TypeError):
        WallBudget(ms=True)
    with pytest.raises(TypeError):
        CountedBudget(cells="100")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Cost.sm"):
        CountedBudget(cells=100, prices=deepen.SM_LOCAL_1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="priced units"):
        CountedBudget(cells=100, gate=humanplay.Tally())
    with pytest.raises(TypeError, match="callable"):
        WallBudget(ms=10.0, stop=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="callable"):
        EndlessBudget(stop=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        WallBudget(ms=10.0, start=float("nan"))
    for sims in (-1, 1.5, True):
        with pytest.raises(ValueError, match="sims"):
            SimBudget(sims=sims)  # type: ignore[arg-type]
    # The legal edges.
    assert CountedBudget(cells=0).cells == 0 and SimBudget(sims=0).sims == 0


def test_the_helpers_name_the_clock_and_its_seconds() -> None:
    stop = threading.Event().is_set
    assert deepen.is_wall_budget(WallBudget(ms=1.0)) and deepen.is_wall_budget(EndlessBudget(stop=stop))
    assert not deepen.is_wall_budget(CountedBudget(cells=1)) and not deepen.is_wall_budget(SimBudget(sims=1))
    assert deepen.budget_seconds(WallBudget(ms=1500.0)) == 1.5
    assert deepen.budget_seconds(EndlessBudget(stop=stop, cap_ms=250.0)) == 0.25
    assert deepen.budget_seconds(EndlessBudget(stop=stop)) is None
    assert deepen.budget_seconds(CountedBudget(cells=10, prices=LOCAL)) is None
    assert deepen.budget_seconds(SimBudget(sims=10)) is None
    assert deepen.from_legacy(LOCAL, 30) == CountedBudget(cells=30, prices=LOCAL)
    assert deepen.from_legacy(None, 30) == CountedBudget(cells=30)


# ------------------------------------------------------------------------------ the real port


def _same_read(pool, leaf, pos, me: int, sb: CountedBudget, **kwargs: Any) -> list[dict[str, Any]]:  # noqa: ANN001, F811
    """The read on the legacy pair and on the typed budget, each as its comparable parts."""
    ours = list(narrow(pool.reg, pos, 0, limit=6).actions)
    theirs = list(narrow(pool.reg, pos, 1, limit=6).actions)
    out = []
    for budget_kw in ({"cells": sb.cells, "cost": sb.prices}, {"search_budget": sb}):
        got = humanplay.solve_move(pool.reg, pos, me, ours, theirs, None, leaf,
                                   budget=ChanceConfig.matrix(), exact=True, levels=4,
                                   **budget_kw, **kwargs)
        snap = got.q_source[1]
        out.append({
            "value": float(got.value), "strategy": got.strategy.tolist(), "model": list(got.model),
            "ours": [a.to_choice() for a in got.ours], "theirs": [a.to_choice() for a in got.theirs],
            "deepened": got.deepened.to_json(),
            "counts": {k: snap.get(k) for k in ("cells", "fills", "refines", "steps", "expanded",
                                                "depth", "levelSum", "rootSum")},
            "sm": {k: (snap.get("sm") or {}).get(k) for k in ("sims", "batches", "leafEvals",
                                                              "expansions", "nodes")},
        })
    return out


@pytest.mark.parametrize("search", ["deepen", "sm"])
def test_the_count_clock_reads_the_same_typed_or_legacy(pool, served, search) -> None:  # noqa: ANN001, F811
    pos = _positions(pool, 1, seed=11)[0]
    reads = {}
    for sb in (CountedBudget(cells=3000, prices=LOCAL), CountedBudget(cells=1500)):
        legacy, typed = _same_read(pool, served, pos, 0, sb, search=search)
        assert typed == legacy, sb
        assert typed["deepened"]["steps"] > 0, "the read never stepped: nothing was compared"
        assert np.isfinite(typed["value"])
        reads[sb.prices is None] = typed
    # The control: another budget reads another answer, so the comparison can fail.
    other, _ = _same_read(pool, served, pos, 0, CountedBudget(cells=600, prices=LOCAL), search=search)
    assert other != reads[False]
    assert other["counts"]["cells"] < reads[False]["counts"]["cells"]
