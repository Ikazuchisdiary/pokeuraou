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
  (on `SerialReader`, in one request or one cell at a time under a deadline).
"""

from __future__ import annotations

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
