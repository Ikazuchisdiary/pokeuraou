"""Phase S1: a selection cell read by M-SM on the VPQ arm (`selection_deep`'s ``stage=sm``).

What these hold:

- **the spec**: ``stage=sm`` and its keys are read and refused as written; its width is 16 unless
  named; the keys of an M-SM read are refused without ``stage=sm``; the default reading (``d1``)
  and its label are what they were, to the character;
- **the memo never mixes two reads**: a cell read at depth 1, by M-SM, and by M-SM at another
  ``sims`` or seed are three names (`Reading.cell_key`), and the same reading again is a hit;
- **a condition names an M-SM selection** (`timematch.parse_condition`);
- **the read itself**, on the tests' own inference server (a leaf of HP share, the exact VPQ
  stand-in, no GPU) with no Q installed: each value is a probability, the read ran (its
  simulations and depth), the same seed reads the same values to the bit and another seed
  another tree, a 1 x 1 root reads, and `solve_selection_deep` reads the selection game with it
  (on `SerialReader`, in one request or one cell at a time under a deadline);
- **Step 3's estimated finish** (``eta=on``): the key is read and refused as written and the
  labels without it are what they were; on a fake clock whose cells cost their sims, a tier's
  core that would not finish is shrunk to the widest one that does, a tier whose narrowest core
  would not finish is not begun, a widening stage is shrunk the same way, and with time to spare
  the reading is the one without it. Each against the control without it, which spends the
  rest of the budget on the read the deadline drops.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pokeuraou import qrank, selection_deep, vpq
from pokeuraou.encode import Encoder
from pokeuraou.inference import RemoteValue
from pokeuraou.selection import SpreadClass, solve_selection
from pokeuraou.selection_deep import Reading, parse_reading, read_cells_sm, solve_selection_deep
from pokeuraou.teams import all_selections
from pokeuraou.timematch import parse_condition

from ._exact_standins import ExactVPStub
from ._served import serve
from .test_poolplay import _variants, _write_pool
from .test_rust_worker import _leaf_model, _loaded

#: Small reads: what is tested is the path, not the search's strength.
SMALL = "stage=sm;width=4;sims=16;sm_batch=4;sm_k0=2;seed=5"


# ------------------------------------------------------------------------ the spec


def test_the_default_reading_and_its_label_are_what_they_were() -> None:
    assert Reading().stage == "d1"
    assert Reading().label == "rects=8-11,confirm=2,shift=add,width=64"
    assert parse_reading("default") == Reading() == parse_reading("stage=d1")
    assert parse_reading("stage=L6@0,rects=8,confirm=2").label == "rects=8,confirm=2,shift=add,width=64"
    assert Reading().cell_key == (64,)


def test_an_sm_reading_is_written_and_refused_as_written() -> None:
    got = parse_reading("stage=sm;rects=8;confirm=2;shift=add")
    assert (got.stage, got.width, got.sims, got.sm_batch, got.sm_k0, got.vp_temp, got.seed) == (
        "sm", 16, 512, 64, 6, 0.5, 0)
    assert got.label == ("rects=8,confirm=2,shift=add,width=16,stage=sm,sims=512,sm_batch=64,"
                         "sm_k0=6,vp_temp=0.5,seed=0")
    named = parse_reading("sims=1024,stage=sm,width=20,sm_batch=32,sm_k0=4,vp_temp=1,seed=9")
    assert (named.width, named.sims, named.sm_batch, named.sm_k0, named.vp_temp, named.seed) == (
        20, 1024, 32, 4, 1.0, 9)
    # the label reads back as the reading (the fill and the ridge are not in it)
    assert parse_reading(named.label) == named
    for bad in ("stage=sm2", "sims=256", "stage=d1,sims=256", "vp_temp=0.5", "seed=1",
                "stage=sm,sims=0", "stage=sm,sm_batch=0", "stage=sm,sm_k0=0", "stage=sm,vp_temp=0",
                "stage=sm,vp_temp=-1", "stage=sm,seed=-1", "stage=sm,width=0", "stage=sm,sims=x"):
        with pytest.raises(ValueError):
            parse_reading(bad)


def test_a_condition_names_an_sm_selection() -> None:
    got = parse_condition("x:seconds=1,selection=stage=sm;sims=256;rects=8;confirm=1;shift=add")
    assert got.selection == "stage=sm;sims=256;rects=8;confirm=1;shift=add"
    assert parse_reading(got.selection).sims == 256 and "selection read" in got.describe()
    with pytest.raises(ValueError):
        parse_condition("x:seconds=1,selection=stage=sm;sims=0")


class CountingReader:
    """Answers every cell with 0.5 plus the reading's sims in millionths; keeps what it read."""

    workers = 1

    def __init__(self) -> None:
        self.asked: list[tuple[str, tuple[int, int]]] = []

    def read(self, reading, our, their, selections, cells, deadline=None):  # noqa: ANN001, ANN201
        self.asked += [(reading.stage, c) for c in cells]
        return {c: 0.5 + reading.sims * 1e-6 for c in cells}


def test_the_memo_never_mixes_a_depth_one_and_an_sm_read() -> None:
    sels = all_selections(6, 4)
    cells = [(0, 0), (0, 1), (2, 3)]
    memo: dict = {}
    inner = CountingReader()

    def read(spec: str) -> dict:
        return selection_deep.MemoReader(inner, memo, tag="leaf").read(
            parse_reading(spec), (), (), sels, cells)

    read("rects=8")
    assert len(inner.asked) == 3
    sm = read("stage=sm;width=64")  # the depth-1 width, still another read
    assert len(inner.asked) == 6 and sm[(0, 0)] == 0.5 + 512e-6
    read("stage=sm;width=64;sims=256")
    read("stage=sm;width=64;seed=1")
    read("stage=sm;width=64;vp_temp=1")
    assert len(inner.asked) == 15
    # the control: the same readings again are all hits
    for spec in ("rects=8", "stage=sm;width=64", "stage=sm;width=64;sims=256"):
        again = selection_deep.MemoReader(inner, memo, tag="leaf")
        got = again.read(parse_reading(spec), (), (), sels, cells)
        assert again.hits == 3 and again.cells == 0 and len(got) == 3
    assert len(inner.asked) == 15


# ------------------------------------------------------------------------ the read


@pytest.fixture(scope="module")
def pool(tmp_path_factory):  # noqa: ANN001, ANN201
    return _loaded(_write_pool(tmp_path_factory.mktemp("pool") / "p.json", _variants()))


@pytest.fixture(scope="module")
def served(pool):  # noqa: ANN001, ANN201
    """The leaf and the VPQ arm on the stand-in server, the arm installed; no Q anywhere."""
    encoder = Encoder(pool.reg)
    server, address = serve({"value": _leaf_model(encoder)}, arms={"value": ["stub.pt"]},
                            vp_models={"vpq": ExactVPStub(encoder.vocab.fingerprint())})
    leaf = RemoteValue(address, "value", encoder)
    vp = vpq.RemoteVP(address, "vpq", encoder)
    saved_vp, saved_q = dict(vpq._INSTALLED), dict(qrank._INSTALLED)  # noqa: SLF001
    vpq._INSTALLED.clear()  # noqa: SLF001
    qrank._INSTALLED.clear()  # noqa: SLF001
    vpq.install(vp)
    yield leaf
    vpq._INSTALLED.clear()  # noqa: SLF001
    vpq._INSTALLED.update(saved_vp)  # noqa: SLF001
    qrank._INSTALLED.update(saved_q)  # noqa: SLF001
    leaf.close()
    vp.close()
    server.shutdown()
    server.server_close()


def _cells(pool, picks):  # noqa: ANN001, ANN202
    sels = all_selections(6, 4)
    ours, theirs = pool.teams[0].sets, pool.teams[1 % len(pool.teams)].sets
    return [([ours[k] for k in sels[i]], [theirs[k] for k in sels[j]], (i, j)) for i, j in picks]


PICKS = [(0, 0), (0, 5), (7, 3)]


def test_a_cell_is_read_by_m_sm_with_no_q(pool, served) -> None:  # noqa: ANN001
    assert not qrank._INSTALLED  # noqa: SLF001 - the read asks no Q
    reading = parse_reading(SMALL)
    got = read_cells_sm(pool.reg, _cells(pool, PICKS), served, reading)
    assert len(got) == len(PICKS)
    for value, info in got:
        assert 0.0 <= value <= 1.0
        assert info["branches"] == len(info["reads"]) >= 1
        for branch in info["reads"]:
            assert (branch["m"], branch["n"]) == (4, 4)
            assert branch["read"]["sims"] >= reading.sims, branch
            assert branch["read"]["maxDepth"] >= 1 and branch["read"]["leafEvals"] > 0
    # the same seed reads the same tree: the same values, to the bit
    again = read_cells_sm(pool.reg, _cells(pool, PICKS), served, reading)
    assert [v for v, _ in again] == [v for v, _ in got]
    # one cell alone is the cell read in the batch (its seed is its (i, j)'s)
    alone = read_cells_sm(pool.reg, _cells(pool, PICKS[2:]), served, reading)
    assert alone[0][0] == got[2][0]
    # the control: another seed is another tree (some cell's value moves)
    reseeded = parse_reading(SMALL.replace("seed=5", "seed=6"))
    other = read_cells_sm(pool.reg, _cells(pool, PICKS), served, reseeded)
    assert [v for v, _ in other] != [v for v, _ in got]


def test_a_one_by_one_root_reads(pool, served) -> None:  # noqa: ANN001
    got = read_cells_sm(pool.reg, _cells(pool, PICKS[:1]), served, parse_reading(SMALL + ";width=1"))
    value, info = got[0]
    assert 0.0 <= value <= 1.0
    assert all((b["m"], b["n"]) == (1, 1) for b in info["reads"])


def test_the_selection_game_is_read_by_m_sm(pool, served) -> None:  # noqa: ANN001
    reg = pool.reg
    ours, theirs = pool.teams[0].sets, pool.teams[1 % len(pool.teams)].sets
    base = solve_selection(reg, ours, [SpreadClass(weight=1.0, sets=tuple(theirs), label="sheet")], served)
    reading = parse_reading(SMALL + ";rects=2;confirm=1;fill=off")
    reader = selection_deep.SerialReader(reg, served)
    analysis, report = solve_selection_deep(reg, ours, theirs, served, reader, reading, base=base)
    assert report.cells > 0 and reader.cells == report.cells and len(reader.infos) == report.cells
    assert report.completed != "leaf" and all(0.0 <= v <= 1.0 for v in report.read.values())
    assert "stage=sm" in report.reading
    x = np.asarray(analysis.equilibrium.row_strategy)
    assert abs(float(x.sum()) - 1.0) < 1e-9
    # one cell at a time (a deadline far off) reads the same cells to the same values
    one = selection_deep.SerialReader(reg, served)
    _a, again = solve_selection_deep(reg, ours, theirs, served, one, reading, base=base,
                                     deadline=float("inf"))
    shared = set(again.read) & set(report.read)
    assert shared and all(again.read[c] == report.read[c] for c in shared)


# ------------------------------------------------------------------------ Phase S3: the spec


def test_the_anytime_keys_are_written_and_refused_as_written() -> None:
    # the defaults keep every label as it was
    assert parse_reading("rects=8-11,confirm=2,shift=add").label == Reading().label
    assert (Reading().step, Reading().max_rect, Reading().refine_sims, Reading().refine_rect) == (
        8, 90, (), 16)
    assert parse_reading("step=8,max_rect=90") == Reading()
    got = parse_reading("rects=2,step=2,max_rect=6")
    assert (got.step, got.max_rect, got.stage) == (2, 6, "d1")
    assert got.label == "rects=2,confirm=2,shift=add,width=64,step=2,max_rect=6"
    assert parse_reading(got.label) == got
    tiers = parse_reading("stage=sm,sims=512-1024-2048,refine_rect=12,rects=8-11-16,step=2,max_rect=20")
    assert (tiers.sims, tiers.refine_sims, tiers.refine_rect) == (512, (1024, 2048), 12)
    assert tiers.label == ("rects=8-11-16,confirm=2,shift=add,width=16,stage=sm,sims=512-1024-2048,"
                           "sm_batch=64,sm_k0=6,vp_temp=0.5,seed=0,refine_rect=12,step=2,max_rect=20")
    assert parse_reading(tiers.label) == tiers
    # a tier's reading is the reading at that sims alone, and its cells are named by it
    assert tiers.tier(1024) == replace(tiers, sims=1024, refine_sims=())
    assert tiers.tier(1024).cell_key != tiers.cell_key == tiers.tier(512).cell_key
    # one tier: the reading of S1, to the field
    assert parse_reading("stage=sm,sims=16-32").refine_sims == (32,)
    assert parse_reading("stage=sm,sims=16") == replace(parse_reading("stage=sm"), sims=16)
    for bad in ("step=0", "max_rect=0", "max_rect=91", "step=x", "sims=16-32", "stage=d1,sims=16-32",
                "refine_rect=8", "stage=sm,sims=32-16", "stage=sm,sims=16-16", "stage=sm,sims=0-16",
                "stage=sm,sims=16-", "stage=sm,refine_rect=0"):
        with pytest.raises(ValueError):
            parse_reading(bad)


def test_the_play_defaults_are_m_sm_512_with_a_depth_one_fallback() -> None:
    """Pillar 1-a: a person's default reads each cell by M-SM (512 sims, width 16, the 8 then 11
    rectangle, no widening) where a VPQ arm is served, and at depth 1 without one."""
    from pokeuraou import humanplay

    sm = parse_reading(humanplay.PLAY_SELECTION_READING_SM)
    assert humanplay.PLAY_SELECTION_READING == humanplay.PLAY_SELECTION_READING_SM
    assert (sm.stage, sm.sims, sm.width, sm.rects, sm.confirm, sm.shift, sm.fill, sm.refine_sims) == (
        "sm", 512, 16, (8, 11), 2, "add", False, ())
    assert humanplay.PLAY_SELECTION_READING_D1 == "rects=8-11,confirm=2,shift=add"
    assert parse_reading(humanplay.PLAY_SELECTION_READING_D1) == Reading()
    pick = humanplay.play_selection_reading
    assert pick(vpq=True) == pick("default", vpq=True) == humanplay.PLAY_SELECTION_READING_SM
    assert pick(vpq=False) == pick("default", vpq=False) == humanplay.PLAY_SELECTION_READING_D1
    # named readings are kept whatever is served
    for served in (True, False):
        assert pick("d1", vpq=served) == humanplay.PLAY_SELECTION_READING_D1
        assert pick("sm", vpq=served) == humanplay.PLAY_SELECTION_READING_SM
        assert pick("stage=sm;sims=64", vpq=served) == "stage=sm;sims=64"


def test_the_condition_defaults_are_untouched() -> None:
    """A time match condition's ``selection=default`` is still the depth-1 reading."""
    assert parse_reading("default") == Reading() and Reading().stage == "d1"
    got = parse_condition("x:seconds=1,selection=stage=sm;sims=8-16;step=2;max_rect=6")
    assert parse_reading(got.selection).refine_sims == (16,)
    got = parse_condition("x:seconds=1,selection=stage=sm;sims=8-16;step=2;max_rect=6")
    assert parse_reading(got.selection).refine_sims == (16,)


# ------------------------------------------------------------------------ Phase S3: the loop


class FakeClock:
    """`time` for `selection_deep`: a clock that only a reader moves (a cell a second)."""

    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now


def _value(i: int, j: int, sims: int) -> float:
    """A cell's read: its own number, a little higher at a deeper tier."""
    return float(np.clip(0.5 + 0.3 * np.sin(1.7 * i + 0.9 * j) + 1e-4 * sims, 0.0, 1.0))


class ClockReader:
    """Reads a cell a second on ``clock`` and stops at the deadline as a real reader does;
    keeps every call's (sims, cells)."""

    workers = 1

    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.calls: list[tuple[int, list[tuple[int, int]]]] = []

    def read(self, reading, our, their, selections, cells, deadline=None):  # noqa: ANN001, ANN201
        self.calls.append((reading.sims, list(cells)))
        out = {}
        for i, j in cells:
            if deadline is not None and self.clock.now >= deadline:
                break
            self.clock.now += 1.0
            out[(i, j)] = _value(i, j, reading.sims)
        return out


@pytest.fixture
def clock(monkeypatch):  # noqa: ANN001, ANN201
    fake = FakeClock()
    monkeypatch.setattr(selection_deep, "time", fake)
    return fake


def _base(reg):  # noqa: ANN001, ANN202
    """A selection analysis of a synthetic 90 x 90 leaf (no server)."""
    from pokeuraou import engine_lp
    from pokeuraou.selection import SelectionAnalysis

    sels = tuple(all_selections(6, 4))
    n = len(sels)
    leaf = np.array([[0.5 + 0.25 * np.sin(1.7 * i + 0.9 * j + 0.3) for j in range(n)] for i in range(n)])
    eq = engine_lp.solve_bayesian_many(reg, [([leaf], np.ones(1))])[0]
    return SelectionAnalysis(reg=reg, our_six=(), their_six=(), ours=sels, theirs=sels, matrices=(leaf,),
                             classes=(SpreadClass(weight=1.0, sets=(), label="sheet"),), equilibrium=eq)


def _deep(reg, reader, spec, deadline):  # noqa: ANN001, ANN202
    return solve_selection_deep(reg, (), (), None, reader, parse_reading(spec), base=_base(reg),
                                deadline=deadline)


def test_the_default_widening_is_the_old_schedule(pool, clock) -> None:  # noqa: ANN001, ARG001
    reader = ClockReader(clock)
    _a, report = _deep(pool.reg, reader, "rects=8-11,confirm=0", float("inf"))
    sides = [int(s["step"].split("rect ")[1].rstrip(")")) for s in report.steps]
    # by 8 from the last named side, capped at 90: what `+ 8` read before S3
    assert sides == [8, 11, 19, 27, 35, 43, 51, 59, 67, 75, 83, 90]
    assert report.cells == 90 * 90 and not report.read_sims
    assert all("sims" not in s for s in report.steps)


def test_widening_by_step_stops_at_max_rect_and_at_the_deadline(pool, clock) -> None:  # noqa: ANN001
    reader = ClockReader(clock)
    _a, report = _deep(pool.reg, reader, "rects=2,step=2,max_rect=6,confirm=0", float("inf"))
    assert [s["step"] for s in report.steps] == ["stage 1 (rect 2)", "stage 2 (rect 4)", "stage 3 (rect 6)"]
    assert report.completed == "stage 3 (rect 6)"
    # each stage reads the cells of its rectangle not read yet (it follows the answer, so it
    # need not hold the last one)
    assert [len(c) for _s, c in reader.calls] == [
        b["cells"] - a for a, b in zip([0] + [s["cells"] for s in report.steps], report.steps, strict=False)]
    assert all(len(c) <= side * side for (_s, c), side in zip(reader.calls, (2, 4, 6), strict=True))
    full = report.steps
    # the clock runs out half way into stage 3: stage 2 is the answer, as it was read
    clock.now = 0.0
    cut = ClockReader(clock)
    deadline = float((full[1]["cells"] + full[2]["cells"]) // 2)
    assert full[1]["cells"] < deadline < full[2]["cells"]
    analysis, report = _deep(pool.reg, cut, "rects=2,step=2,max_rect=6,confirm=0", deadline)
    assert report.completed == "stage 2 (rect 4)"
    assert [(s["step"], s["cells"]) for s in report.steps] == [(s["step"], s["cells"]) for s in full[:2]]
    assert clock.now == deadline
    # the control: without fill the named stages only, however far the deadline
    clock.now = 0.0
    _a, named = _deep(pool.reg, ClockReader(clock), "rects=2,step=2,max_rect=6,confirm=0,fill=off",
                      float("inf"))
    assert [s["step"] for s in named.steps] == ["stage 1 (rect 2)"]
    assert analysis.matrices[0].shape == (90, 90)


TIERED = "stage=sm,sims=8-16,width=4,rects=2,step=2,max_rect=4,refine_rect=2,confirm={confirm}"


def test_a_higher_tier_reads_the_core_again_and_its_confirms_upgrade(pool, clock) -> None:  # noqa: ANN001
    reader = ClockReader(clock)
    _a, report = _deep(pool.reg, reader, TIERED.format(confirm=2), float("inf"))
    labels = [s["step"] for s in report.steps]
    assert "refine sims=16 (rect 2)" in labels
    at = labels.index("refine sims=16 (rect 2)")
    assert all(not s["step"].startswith("refine") for s in report.steps[:at])
    assert [s["sims"] for s in report.steps] == [8] * at + [16] * (len(labels) - at)
    # the tier's first call reads the 2 x 2 core, every cell of it read before at 8
    core = next(c for s, c in reader.calls if s == 16)
    assert len(core) == 4 and all(report.read_sims[c] == 16 for c in core)
    deep = [c for c, s in report.read_sims.items() if s == 16]
    # each deeper cell's price is its deeper read, the rest their first tier's
    assert all(report.read[c] == _value(*c, 16) for c in deep)
    assert all(report.read[c] == _value(*c, 8) for c, s in report.read_sims.items() if s == 8)
    # a confirmation read at 16 the support and best replies the core did not hold, some of
    # which were read at 8 before (an upgrade), and never a cell twice at one tier
    confirms = [c for s, c in reader.calls if s == 16][1:]
    assert "refine sims=16 confirm 1" in labels
    upgraded = {c for cells in confirms for c in cells}
    assert upgraded and not upgraded & set(core)
    assert any(c in {cc for s, cs in reader.calls if s == 8 for cc in cs} for c in upgraded)
    for tier in (8, 16):
        seen = [c for s, cs in reader.calls if s == tier for c in cs]
        assert len(seen) == len(set(seen))
    # the control: one tier reads no refine at all
    clock.now = 0.0
    _a, flat = _deep(pool.reg, ClockReader(clock), TIERED.format(confirm=2).replace("8-16", "8"),
                     float("inf"))
    assert not any(s["step"].startswith("refine") for s in flat.steps) and not flat.read_sims


def test_a_tier_cut_by_the_deadline_is_dropped_whole(pool, clock) -> None:  # noqa: ANN001
    spec = TIERED.format(confirm=0)
    full = ClockReader(clock)
    _a, whole = _deep(pool.reg, full, spec, float("inf"))
    widen = sum(len(c) for s, c in full.calls if s == 8)
    assert whole.completed == "refine sims=16 (rect 2)"
    # the clock ends two cells into the tier's four: the tier is dropped, the widening stands
    clock.now = 0.0
    cut = ClockReader(clock)
    analysis, report = _deep(pool.reg, cut, spec, widen + 2.0)
    assert [len(c) for s, c in cut.calls if s == 16] == [4] and clock.now == widen + 2.0
    assert report.completed == "stage 2 (rect 4)"
    assert not any(s["step"].startswith("refine") for s in report.steps)
    assert set(report.read_sims.values()) == {8}
    assert all(report.read[c] == _value(*c, 8) for c in report.read)
    # the answer is stage 2's, priced by its own reads
    prices = selection_deep.prices(_base(pool.reg).matrices[0], report.read, "add", 2.0)
    assert np.array_equal(analysis.matrices[0], prices)


def test_the_memo_names_each_tier_apart() -> None:
    sels = all_selections(6, 4)
    memo: dict = {}
    inner = CountingReader()
    reading = parse_reading("stage=sm,sims=8-16")
    got8 = selection_deep.MemoReader(inner, memo).read(reading.tier(8), (), (), sels, [(0, 0), (1, 1)])
    got16 = selection_deep.MemoReader(inner, memo).read(reading.tier(16), (), (), sels, [(0, 0)])
    assert len(inner.asked) == 3 and got8[(0, 0)] != got16[(0, 0)] == 0.5 + 16e-6
    # the reading named with its tiers is its first tier's cells: a hit
    again = selection_deep.MemoReader(inner, memo)
    assert again.read(reading, (), (), sels, [(0, 0), (1, 1)]) == got8 and again.hits == 2


def test_the_tiers_run_on_the_vpq_stand_in(pool, served) -> None:  # noqa: ANN001
    reg = pool.reg
    ours, theirs = pool.teams[0].sets, pool.teams[1 % len(pool.teams)].sets
    base = solve_selection(reg, ours, [SpreadClass(weight=1.0, sets=tuple(theirs), label="sheet")], served)
    # The tiers are 16 and 256, not 8 and 16: with the default lanes (`SM_LANES=4`) a read's
    # first batches overrun a budget this small (8 sims run 15, 16 run 31) and expand no
    # child, so the root is still the bare leaf matrix and both tiers read the same value.
    # 256 sims is a tier whose tree is clearly deeper than that (at 64 the deep cells here still read alike).
    spec = "stage=sm;width=4;sims=16-256;sm_batch=4;sm_k0=2;seed=5;rects=2;confirm=1;fill=off;refine_rect=2"
    reading = parse_reading(spec)
    reader = selection_deep.SerialReader(reg, served)
    _a, report = solve_selection_deep(reg, ours, theirs, served, reader, reading, base=base)
    assert report.completed.startswith("refine sims=256")
    deep = sorted(c for c, s in report.read_sims.items() if s == 256)
    assert len(deep) >= 4
    # each deeper cell holds the tier's own read of it (the same seed: the same tree)
    alone = read_cells_sm(reg, [([ours[k] for k in base.ours[i]], [theirs[k] for k in base.ours[j]], (i, j))
                                for i, j in deep], served, reading.tier(256))
    assert [v for v, _ in alone] == [report.read[c] for c in deep]
    # the control: the first tier read them otherwise (a deeper tree moves some cell)
    shallow = read_cells_sm(reg, [([ours[k] for k in base.ours[i]], [theirs[k] for k in base.ours[j]],
                                   (i, j)) for i, j in deep], served, reading.tier(16))
    assert [v for v, _ in shallow] != [v for v, _ in alone]
    # a deeper cell was read twice, unless the tier was the first to read it
    assert len(report.read) < reader.cells <= len(report.read) + len(deep)


# ------------------------------------------------------------------------ Step 3: eta=on


def test_the_eta_key_is_written_and_refused_as_written() -> None:
    assert Reading().eta is False
    plain = parse_reading("stage=sm,sims=512-1024,refine_rect=20")
    assert parse_reading("stage=sm,sims=512-1024,refine_rect=20,eta=off") == plain
    assert ",eta" not in plain.label and parse_reading("rects=8-11,eta=off") == Reading()
    on = parse_reading("stage=sm,sims=512-1024,refine_rect=20,eta=on")
    assert on.eta is True and on == replace(plain, eta=True)
    assert on.label == plain.label + ",eta=on" and parse_reading(on.label) == on
    # a cell's read does not depend on it: the memo's names are the same
    assert on.cell_key == plain.cell_key and on.tier(1024).cell_key == plain.tier(1024).cell_key
    got = parse_condition("x:seconds=1,selection=stage=sm;sims=8-16;eta=on")
    assert parse_reading(got.selection).eta is True
    for bad in ("eta=on", "stage=d1,eta=on", "rects=8,eta=on", "stage=sm,eta=yes", "stage=sm,eta="):
        with pytest.raises(ValueError):
            parse_reading(bad)


class SimsReader(ClockReader):
    """`ClockReader` whose cell costs its sims / 8 seconds (a tier of 16 sims: 2 s a cell)."""

    def read(self, reading, our, their, selections, cells, deadline=None):  # noqa: ANN001, ANN201
        self.calls.append((reading.sims, list(cells)))
        out = {}
        for i, j in cells:
            if deadline is not None and self.clock.now >= deadline:
                break
            self.clock.now += reading.sims / 8.0
            out[(i, j)] = _value(i, j, reading.sims)
        return out


#: Widening to 12 at 8 sims (1 s a cell), then a 12 x 12 core at 16 sims (2 s a cell: 288 s).
ETA = "stage=sm,sims=8-16,width=4,rects=8,step=4,max_rect=12,refine_rect=12,confirm=0"


def _eta_runs(pool, clock, spec, deadline):  # noqa: ANN001, ANN202
    """(report without eta, its reader, report with eta=on, its reader, clock at each end)."""
    clock.now = 0.0
    off_reader = SimsReader(clock)
    _a, off = _deep(pool.reg, off_reader, spec, deadline)
    off_end = clock.now
    clock.now = 0.0
    on_reader = SimsReader(clock)
    _a, on = _deep(pool.reg, on_reader, spec + ",eta=on", deadline)
    return off, off_reader, off_end, on, on_reader, clock.now


def test_eta_shrinks_a_tiers_core_to_what_the_time_left_holds(pool, clock) -> None:  # noqa: ANN001
    _a, full = _deep(pool.reg, SimsReader(clock), ETA, float("inf"))
    widened = next(s for s in full.steps if s["step"] == "stage 2 (rect 12)")
    assert full.completed == "refine sims=16 (rect 12)"
    at = widened["seconds"]  # the widening's end: a second for each cell it read
    low = min(12, max(*widened["support"], selection_deep.ETA_MIN_RECT))
    assert low < 12, widened["support"]

    def cost(side: int) -> float:  # the estimate: every core cell unread at 16, 2 s each, +15%
        return side * side * 2.0 * selection_deep.ETA_MARGIN

    # the time left after the widening holds the narrowest core and not one row more
    deadline = at + (cost(low) + cost(low + 1)) / 2
    off, off_reader, off_end, on, on_reader, on_end = _eta_runs(pool, clock, ETA, deadline)
    # the control: the whole core is begun, cut at the deadline and dropped
    assert [len(c) for s, c in off_reader.calls if s == 16] == [144]
    assert off.completed == "stage 2 (rect 12)" and deadline <= off_end < deadline + 2.0 and not off.eta
    # eta: the core shrunk to `low`, read whole, committed, done before the deadline
    assert [len(c) for s, c in on_reader.calls if s == 16] == [low * low]
    assert on.completed == f"refine sims=16 (rect {low})"
    assert on_end == at + low * low * 2.0 < deadline
    assert sum(1 for s in on.read_sims.values() if s == 16) == low * low
    assert [(e["phase"], e["sims"], e["wanted"], e["side"], e["action"]) for e in on.eta] == [
        ("refine", 16, 12, low, "shrink")]
    # the widening was the same in both
    assert [s for s in on.steps if not s["step"].startswith("refine")] == off.steps


def test_eta_begins_no_tier_whose_narrowest_core_cannot_finish(pool, clock) -> None:  # noqa: ANN001
    _a, full = _deep(pool.reg, SimsReader(clock), ETA, float("inf"))
    widened = next(s for s in full.steps if s["step"] == "stage 2 (rect 12)")
    low = min(12, max(*widened["support"], selection_deep.ETA_MIN_RECT))
    at = widened["seconds"]
    deadline = at + 0.9 * low * low * 2.0  # not even `low` x `low` at 16 sims
    off, off_reader, off_end, on, on_reader, on_end = _eta_runs(pool, clock, ETA, deadline)
    assert [len(c) for s, c in off_reader.calls if s == 16] == [144] and deadline <= off_end < deadline + 2.0
    # eta: no read at 16 at all; the reading ends with the widening, the rest of the time unspent
    assert not [c for s, c in on_reader.calls if s == 16]
    assert on.completed == off.completed == "stage 2 (rect 12)" and on_end == at
    assert on.steps == off.steps and on.read == off.read
    assert [(e["phase"], e["sims"], e["side"], e["action"]) for e in on.eta] == [("refine", 16, None, "stop")]
    assert on.eta[0]["estimate"] > on.eta[0]["left"] == round(deadline - at, 2)


def test_eta_shrinks_a_widening_stage(pool, clock) -> None:  # noqa: ANN001
    spec = "stage=sm,sims=8,width=4,rects=8,step=8,max_rect=24,confirm=0"
    _a, full = _deep(pool.reg, SimsReader(clock), spec, float("inf"))
    assert [s["step"] for s in full.steps] == ["stage 1 (rect 8)", "stage 2 (rect 16)", "stage 3 (rect 24)"]
    at16 = full.steps[1]["seconds"]
    third = full.steps[2]["cells"] - full.steps[1]["cells"]  # 1 s a cell at 8 sims
    # (the answer moves between stages, so a wider rectangle holds few cells already read)
    deadline = at16 + 0.8 * third * selection_deep.ETA_MARGIN
    off, _r, off_end, on, on_reader, on_end = _eta_runs(pool, clock, spec, deadline)
    assert off.completed == "stage 2 (rect 16)" and deadline <= off_end < deadline + 1.0
    shrunk = on.eta[0]
    assert (shrunk["phase"], shrunk["wanted"], shrunk["action"]) == ("widen", 24, "shrink")
    side = shrunk["side"]
    assert 16 < side < 24 and on.completed == f"stage 3 (rect {side})"
    assert len(on_reader.calls) == 3 and len(on_reader.calls[2][1]) == shrunk["cells"]
    assert shrunk["estimate"] <= shrunk["left"]
    # the next wider stage would not finish either: the widening stops, inside the deadline
    assert on.eta[-1]["phase"] == "widen" and on.eta[-1]["action"] == "stop"
    assert on_end <= deadline and on.steps[:2] == off.steps[:2]


def test_eta_with_time_to_spare_is_the_reading_without_it(pool, clock) -> None:  # noqa: ANN001
    off, off_reader, off_end, on, on_reader, on_end = _eta_runs(pool, clock, ETA, 1e9)
    assert on.steps == off.steps and on.read == off.read and on.read_sims == off.read_sims
    assert on_reader.calls == off_reader.calls and on_end == off_end and not on.eta
    assert on.completed == "refine sims=16 (rect 12)"
    # and without a deadline eta has nothing to read against
    clock.now = 0.0
    _a, none = _deep(pool.reg, SimsReader(clock), ETA + ",eta=on", None)
    assert none.steps[:1] == off.steps[:1] and not none.eta


def test_eta_ignores_memo_hits_when_estimating_rate(pool, clock) -> None:  # noqa: ANN001
    _a, full = _deep(pool.reg, SimsReader(clock), ETA, float("inf"))
    widened = next(s for s in full.steps if s["step"] == "stage 2 (rect 12)")
    stage1_cells = full.steps[0]["cells"]
    stage2_only = widened["cells"] - stage1_cells  # 1 s a cell at 8 sims
    low = min(12, max(*widened["support"], selection_deep.ETA_MIN_RECT))
    assert low < 12

    # warm the memo with stage 1 only: stage 1 hits in 0 s, stage 2 misses at 1 s a cell
    memo: dict = {}
    clock.now = 0.0
    _deep(pool.reg, selection_deep.MemoReader(SimsReader(clock), memo),
          "stage=sm,sims=8,width=4,rects=8,confirm=0,fill=off", float("inf"))
    assert len(memo) == stage1_cells

    def cost(side: int) -> float:
        return side * side * 2.0 * selection_deep.ETA_MARGIN

    deadline = stage2_only + (cost(low) + cost(low + 1)) / 2
    clock.now = 0.0
    inner = SimsReader(clock)
    memo_reader = selection_deep.MemoReader(inner, memo)
    _a, on = _deep(pool.reg, memo_reader, ETA + ",eta=on", deadline)
    # stage 1 was served from the memo without polluting the rate, so stage 2 alone taught
    # the true 2 s/cell rate at 16 sims and shrunk the core to `low` (instead of overshooting)
    assert memo_reader.hits == stage1_cells
    assert [len(c) for s, c in inner.calls if s == 16] == [low * low]
    assert on.completed == f"refine sims=16 (rect {low})"
    assert clock.now == stage2_only + low * low * 2.0 < deadline
    assert [(e["phase"], e["sims"], e["wanted"], e["side"], e["action"]) for e in on.eta] == [
        ("refine", 16, 12, low, "shrink")]


# ------------------------------------------------------------------------ Phase S3: the pool


class _Stop(Exception):  # noqa: N818
    pass


def test_a_pool_reader_never_reads_the_other_leaf(monkeypatch, pool) -> None:  # noqa: ANN001
    from pokeuraou import humanplay, timematch
    from pokeuraou.hidden import DEFAULT_BENCH_DROP

    class Pool:
        def release(self) -> None:
            return None

    shared = Pool()
    monkeypatch.setattr(selection_deep, "READER", shared)

    def run(other_evaluate):  # noqa: ANN001, ANN202
        readers = []
        monkeypatch.setattr(humanplay, "solve_entry",
                            lambda reg, teams, evaluate, model, **kw: readers.append(  # noqa: ARG005
                                (evaluate, kw["reader"].reader)))

        def play(*args, **kw):  # noqa: ANN002, ANN003, ANN202, ARG001
            raise _Stop

        monkeypatch.setattr(humanplay, "play", play)
        cond = [timematch.Condition(name=n, seconds=1.0, threads=1, clock="count", selection="rects=8")
                for n in ("A", "B")]
        match = timematch.Match(
            reg=pool.reg, evaluate="leaf-A", leaf_name="A-name", rank_fill="refs2",
            bench_drop=DEFAULT_BENCH_DROP, tested=cond[0], other=cond[1], seed=3, max_turns=3,
            rank_by_leaf=False, other_evaluate=other_evaluate,
            other_leaf_name=None if other_evaluate is None else "B-name")
        with pytest.raises(_Stop):
            timematch.play_pair(match, 0, (pool.teams[0], pool.teams[1 % len(pool.teams)]))
        return readers

    # one leaf: both conditions' cells on the pool (one solve, the shared reading)
    assert run(None) == [("leaf-A", shared)]
    # the other's own leaf: refused, never read on the tested leaf's workers
    with pytest.raises(ValueError, match="own leaf"):
        run("leaf-B")
    # the control: no pool, each leaf reads in the process on its own leaf
    monkeypatch.setattr(selection_deep, "READER", None)
    got = run("leaf-B")
    assert [e for e, _ in got] == ["leaf-A", "leaf-B"]
    assert [r.leaf for _, r in got] == ["leaf-A", "leaf-B"]


def test_time_match_refuses_a_pool_for_the_other_leaf(tmp_path) -> None:  # noqa: ANN001
    from ._harness import load_tool

    time_match = load_tool("time_match")

    def conditions(*extra: str):  # noqa: ANN202
        return time_match.conditions(time_match.parse_args([
            "--arm", "a:seconds=1,selection=rects=8", "--out", str(tmp_path), "--pairs", "1", *extra]))

    other = ["--arm", "b:seconds=1,selection=rects=8"]
    with pytest.raises(SystemExit, match="selection-pool"):
        conditions(*other, "--selection-pool", "--other-value", "x.pt")
    # the controls: no other leaf, no pool, or no selection for the other condition
    assert conditions(*other, "--selection-pool")[1].selection == "rects=8"
    assert conditions(*other, "--other-value", "x.pt")[1].selection == "rects=8"
    bare = conditions("--arm", "b:seconds=1", "--selection-pool", "--other-value", "x.pt")
    assert bare[1].selection is None
    with pytest.raises(SystemExit, match="vpq-model"):
        conditions("--arm", "b:seconds=1,selection=stage=sm;sims=64;rects=8")
    assert conditions("--arm", "b:seconds=1,selection=stage=sm;sims=64;rects=8",
                      "--vpq-model", "v.pt")[1].selection == "stage=sm;sims=64;rects=8"


def test_play_human_reads_an_sm_selection_only_with_a_vpq_model(tmp_path) -> None:  # noqa: ANN001
    from types import SimpleNamespace

    from pokeuraou import humanplay

    from ._harness import load_tool

    tool = load_tool("play_human")
    spec = "stage=sm,sims=512-1024,width=16,rects=8-11-16,step=2,max_rect=20,confirm=2,shift=add"

    def args(**kw):  # noqa: ANN003, ANN202
        return SimpleNamespace(**{"selection_reading": None, "selection_seconds": None, "clock": "wall",
                                  "vpq_model": None, **kw})

    assert tool.resolve_selection(args(selection_reading=spec, vpq_model=tmp_path / "v.pt"), "leaf") == (
        spec, humanplay.PLAY_SELECTION_SECONDS)
    with pytest.raises(SystemExit, match="vpq-model"):
        tool.resolve_selection(args(selection_reading=spec), "leaf")
    # Pillar 1-a: the default is M-SM 512 with a VPQ arm, the depth-1 reading without one
    vpq_file = tmp_path / "v.pt"
    seconds = humanplay.PLAY_SELECTION_SECONDS
    assert tool.resolve_selection(args(vpq_model=vpq_file), "leaf") == (
        humanplay.PLAY_SELECTION_READING_SM, seconds)
    assert tool.resolve_selection(args(selection_reading="default", vpq_model=vpq_file), "leaf") == (
        humanplay.PLAY_SELECTION_READING_SM, seconds)
    assert tool.resolve_selection(args(), "leaf") == (humanplay.PLAY_SELECTION_READING_D1, seconds)
    # explicit overrides win over the VPQ arm being there
    assert tool.resolve_selection(args(selection_reading="d1", vpq_model=vpq_file), "leaf") == (
        humanplay.PLAY_SELECTION_READING_D1, seconds)
    assert tool.resolve_selection(args(selection_reading="sm", vpq_model=vpq_file), "leaf") == (
        humanplay.PLAY_SELECTION_READING_SM, seconds)
    assert tool.resolve_selection(args(selection_reading="none", vpq_model=vpq_file), "leaf") == (None, None)
    assert tool.resolve_selection(args(vpq_model=vpq_file, clock="count"), "leaf") == (None, None)
    assert tool.resolve_selection(args(vpq_model=vpq_file), None) == (None, None)
    with pytest.raises(SystemExit, match="vpq-model"):
        tool.resolve_selection(args(selection_reading="sm"), "leaf")


def test_ranked_entry_reads_m_sm_with_a_vpq_and_depth_one_without() -> None:
    from pokeuraou import humanplay

    from ._harness import load_tool

    tool = load_tool("ranked_entry")
    assert tool.resolve_reading(None, vpq=True) == humanplay.PLAY_SELECTION_READING_SM
    assert tool.resolve_reading("default", vpq=True) == humanplay.PLAY_SELECTION_READING_SM
    assert tool.resolve_reading(None, vpq=False) == humanplay.PLAY_SELECTION_READING_D1
    assert tool.resolve_reading("d1", vpq=True) == humanplay.PLAY_SELECTION_READING_D1
    assert tool.resolve_reading("none", vpq=True) is None
    assert tool.resolve_reading("none", vpq=False) is None
    with pytest.raises(SystemExit, match="vpq-model"):
        tool.resolve_reading("sm", vpq=False)
    with pytest.raises(ValueError):
        tool.resolve_reading("shift=bad", vpq=True)
