"""Endgame search-value distillation: `value.alive_counts`, `value.blend_search_targets` and
`tools/train_vpq.py`'s flags for them.

``foeSearchValue`` is side 0's win probability, as ``searchValue`` and the outcome are (the port
writes side 1's own answer negated back, `playgame.rs`), so the two seats' mean takes no flip.
Without the new flags the tool's run is the run it was, to the bit.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="value function needs the optional learn group")

from pokeuraou import vpq  # noqa: E402
from pokeuraou.value import (  # noqa: E402
    Dataset,
    _batch_loss,
    alive_counts,
    blend_search_targets,
    endgame_row_weights,
    load_dataset,
    save_dataset,
)

from .test_vpq import _positions, _shard, _small_run, _tool, cuda, encoder  # noqa: E402, F401

#: Unfainted Pokemon of (side 0, side 1): 4v4, 3v2, 2v2, 1v1, 4v0.
ALIVE = ((4, 4), (3, 2), (2, 2), (1, 1), (4, 0))


def _fainted_positions(reg, count: int):
    positions = _positions(reg, count, seed=17)
    for k, pos in enumerate(positions):
        for side, alive in zip(pos.sides, ALIVE[k % len(ALIVE)], strict=True):
            for mon in side.pokemon[alive:]:
                mon.hp = 0
                mon.fainted = True
    return positions


def _dataset(reg, encoder, rows: int) -> Dataset:  # noqa: F811
    """Games of five rows (one of each `ALIVE`), full searches on every other row, the foe's
    value missing on every third."""
    rng = np.random.default_rng(19)
    game = np.repeat(np.arange(rows // 5), 5).astype(np.int32)
    foe = rng.uniform(0.0, 1.0, rows).astype(np.float32)
    foe[::3] = np.nan
    return Dataset(
        encoded=encoder.encode_positions(_fainted_positions(reg, rows)),
        outcome=rng.integers(0, 2, rows // 5).astype(np.float32)[game],
        game=game,
        turn=np.tile(np.arange(1, 6), rows // 5).astype(np.int32),
        search_value=rng.uniform(0.0, 1.0, rows).astype(np.float32),
        hp_share=np.full(rows, 0.5, np.float32),
        kind=np.zeros(rows, np.int32),
        foe=np.zeros(rows, np.int32),
        foe_names=("x",),
        foe_search_value=foe,
        full_search=np.arange(rows) % 2 == 0,
    )


def test_alive_counts_counts_the_unfainted_of_both_sides(reg, encoder, tmp_path: Path) -> None:  # noqa: F811
    dataset = _dataset(reg, encoder, 10)
    want = np.array([a + b for a, b in ALIVE] * 2)
    got = alive_counts(dataset)
    assert got.dtype == np.int8
    assert np.array_equal(got, want), got
    # The per-Pokemon `fainted` column says the same, and a chunk boundary changes nothing.
    e = dataset.encoded
    flag = e.mon[..., encoder.mon_names.index("fainted")]
    assert np.array_equal(((e.mask > 0) & (flag == 0)).sum((1, 2)), want)
    assert np.array_equal(alive_counts(dataset, chunk=3), want)
    # A packed file (`load_dataset`'s default) reads the same.
    path = tmp_path / "tiny.npz"
    save_dataset(path, dataset, {})
    assert np.array_equal(alive_counts(load_dataset(path)), want)


def _blend(**kwargs):
    columns = {
        "outcome": np.array([1, 1, 1, 0, 0], np.float32),
        "search_value": np.array([0.8, 0.8, 0.8, 0.3, 0.3], np.float32),
        "foe_search_value": np.array([0.6, np.nan, 7.0, 0.1, -2e-13], np.float32),
        "full_search": np.array([True, True, True, True, False]),
        "alive": np.array([8, 5, 4, 2, 2], np.int8),
    }
    columns |= {k: kwargs.pop(k) for k in list(kwargs) if k in columns}
    return blend_search_targets(**columns, **kwargs)


def test_the_two_seats_are_averaged_in_side_zeros_units() -> None:
    got = _blend(search_weight=1.0, full_only=False, sym_search=True)
    # No flip: 0.8 and 0.6 average to 0.7. NaN and a value outside [0, 1] fall back to
    # side 0's; the solver's -2e-13 is a 0.
    np.testing.assert_allclose(got.target, [0.7, 0.8, 0.8, 0.2, 0.15], atol=1e-6)
    assert got.both_seats.tolist() == [True, False, False, True, True]
    off = _blend(search_weight=1.0, full_only=False, sym_search=False)
    np.testing.assert_allclose(off.target, [0.8, 0.8, 0.8, 0.3, 0.3], atol=1e-6)
    assert not off.both_seats.any()
    absent = _blend(
        search_weight=1.0, full_only=False, sym_search=True, foe_search_value=np.zeros(0, np.float32)
    )
    assert np.array_equal(absent.target, off.target)


def test_the_endgame_weight_replaces_the_search_weight_on_endgame_rows() -> None:
    kwargs = {"search_weight": 0.2, "endgame_search_weight": 0.8, "sym_search": False}
    full = _blend(full_only=True, **kwargs)
    # Rows 2 and 3 are endgame full searches; row 4 is an endgame fast one, kept as the outcome.
    np.testing.assert_allclose(
        full.target, [0.8 + 0.2 * 0.8, 0.8 + 0.2 * 0.8, 0.2 + 0.8 * 0.8, 0.8 * 0.3, 0.0], atol=1e-6
    )
    assert full.endgame.tolist() == [False, False, True, True, True]
    assert full.searched.tolist() == [True, True, True, True, False]
    assert full.weight is None
    every = _blend(full_only=False, **kwargs)
    np.testing.assert_allclose(every.target[4], 0.8 * 0.3, atol=1e-6)
    assert np.array_equal(every.target[:4], full.target[:4])
    # The threshold moves the line, and 0 turns the mix off on endgame rows alone.
    low = _blend(full_only=True, endgame_max_alive=2, **kwargs)
    assert low.endgame.tolist() == [False, False, False, True, True]
    only = _blend(full_only=True, sym_search=False, search_weight=0.0, endgame_search_weight=1.0)
    np.testing.assert_allclose(only.target, [1.0, 1.0, 0.8, 0.3, 0.0], atol=1e-6)


def test_the_endgame_loss_weight_is_a_weighted_mean_and_one_is_no_weight() -> None:
    alive = np.array([8, 5, 4, 2], np.int8)
    assert endgame_row_weights(alive, 4, 1.0) is None
    assert endgame_row_weights(alive, 4, 3.0).tolist() == [1.0, 1.0, 3.0, 3.0]
    with pytest.raises(ValueError, match="above 0"):
        endgame_row_weights(alive, 4, 0.0)
    logit = torch.tensor([0.3, -1.0, 2.0, 0.5])
    target = torch.tensor([1.0, 0.0, 0.25, 0.75])
    each = torch.nn.functional.binary_cross_entropy_with_logits(logit, target, reduction="none")
    weight = torch.from_numpy(endgame_row_weights(alive, 4, 3.0))
    loss = _batch_loss(lambda _b: logit, {}, target, weight, None, {}, 0.0, {})
    assert torch.allclose(loss, (each[0] + each[1] + 3 * each[2] + 3 * each[3]) / 8)
    # Only the ratio matters, so the loss keeps a mean's scale.
    assert torch.allclose(loss, _batch_loss(lambda _b: logit, {}, target, 7 * weight, None, {}, 0.0, {}))


@pytest.mark.parametrize(
    ("argv", "why"),
    [
        (["--data", "d", "--endgame-search-weight", "1.5"], "in [0, 1]"),
        (["--data", "d", "--target-file", "t", "--endgame-search-weight", "0.5"], "--target-file"),
        (["--endgame-search-weight", "0.5"], "needs --data"),
        (["--endgame-loss-weight", "2"], "needs --data"),
        (["--data", "d", "--endgame-loss-weight", "0"], "above 0"),
        (["--data", "d", "--endgame-max-alive", "-1"], "at least 0"),
    ],
)
def test_the_flags_that_cannot_hold_stop_the_parse(argv, why, capsys) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        _tool().parse(["--policy-data", "b", "--out", "o", *argv])
    assert why in capsys.readouterr().err


def _weights(path: Path) -> dict[str, np.ndarray]:
    return {k: v.numpy() for k, v in vpq.load_vpq(path, "cpu").state_dict().items()}


def _same(a: dict, b: dict) -> bool:
    return all(np.array_equal(a[k], b[k]) for k in a)


def test_train_vpq_with_the_endgame_flags(reg, encoder, tmp_path: Path, capsys) -> None:  # noqa: F811
    tool = _tool()
    shards = _shard(reg, encoder, tmp_path / "shards")
    data = tmp_path / "data.npz"
    save_dataset(data, _dataset(reg, encoder, 40), {})

    def run(name: str, *extra: str) -> dict[str, np.ndarray]:
        out = tmp_path / f"{name}.pt"
        _small_run(tool, shards, data, out, "--search-value-weight", "0.35", "--aux-weight", "5", *extra)
        return _weights(out)

    plain = run("plain")
    assert "endgame" not in capsys.readouterr().out
    defaults = run(
        "defaults", "--search-value-sym", "--endgame-max-alive", "4", "--endgame-loss-weight", "1.0"
    )
    assert _same(plain, defaults)
    capsys.readouterr()

    both = run("both", "--endgame-search-weight", "0.9", "--endgame-loss-weight", "2.5")
    said = capsys.readouterr().out
    assert "endgame (alive <= 4):" in said
    assert "endgame search weight 0.9:" in said
    assert "the two seats' mean (sym on)" in said
    assert not _same(plain, both)
    meta = vpq.load_vpq(tmp_path / "both.pt", "cpu").meta["args"]
    assert (meta["endgame_search_weight"], meta["endgame_loss_weight"]) == (0.9, 2.5)
    assert (meta["endgame_max_alive"], meta["search_value_sym"]) == (4, True)
    # Each flag reaches the training on its own.
    assert not _same(plain, run("loss", "--endgame-loss-weight", "2.5"))
    assert not _same(plain, run("target", "--endgame-search-weight", "0.9"))
    assert not _same(plain, run("seat0", "--no-search-value-sym"))


@cuda
def test_the_endgame_loss_weight_reaches_the_cuda_graph(reg, encoder, tmp_path: Path) -> None:  # noqa: F811
    tool = _tool()
    shards = _shard(reg, encoder, tmp_path / "shards")
    data = tmp_path / "data.npz"
    save_dataset(data, _dataset(reg, encoder, 200), {})

    def run(name: str, *extra: str) -> list[dict]:
        out = tmp_path / f"{name}.pt"
        return _small_run(tool, shards, data, out, "--device", "cuda", "--batch", "16", *extra)["history"]

    flags = ("--endgame-search-weight", "0.9", "--endgame-loss-weight", "8")
    graph = run("graph", *flags)
    eager = run("eager", "--no-cuda-graph", *flags)
    assert sum(h["graphReplays"] for h in graph) > 0
    for a, b in zip(eager, graph, strict=True):
        assert abs(a["trainValue"] - b["trainValue"]) < 2e-4, (a, b)
    # The control: the same graph without the loss weight trains on another loss.
    unweighted = run("unweighted", "--endgame-search-weight", "0.9")
    assert max(abs(a["trainValue"] - b["trainValue"]) for a, b in zip(graph, unweighted, strict=True)) > 2e-3
