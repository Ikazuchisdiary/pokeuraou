"""`tools/train_vpq.py`'s game windowing and weighting: `--min-game`, `--game-weight` and
`--search-value-weight-range`.

Without the flags the run is the run it was, to the bit; with them the held-out games stay those of
the unflagged run (the split is made first, on every game) and only training changes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="value function needs the optional learn group")

from pokeuraou import vpq  # noqa: E402
from pokeuraou.value import blend_search_targets, save_dataset  # noqa: E402

from .test_endgame_distill import _dataset, _same, _weights  # noqa: E402
from .test_vpq import _shard, _small_run, _tool, encoder  # noqa: E402, F401

tool = _tool()
GameRange = tool.GameRange


# ---- parsing


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("10:20:4.0", (10, 20, 4.0)),
        ("949999::4.0", (949999, None, 4.0)),
        (":150000:0", (None, 150000, 0.0)),
        ("::2", (None, None, 2.0)),
        (" 3 : 5 : 0.5", (3, 5, 0.5)),
    ],
)
def test_game_ranges_parse_with_open_ends(text, want) -> None:  # noqa: ANN001
    assert tuple(tool.parse_game_range(text)) == want


@pytest.mark.parametrize(
    "text",
    ["", "1:2", "1:2:3:4", "a:2:1", "1:b:1", "1:2:x", "5:5:1", "6:5:1", "1:2:-1", "1:2:nan", "1:2:inf"],
)
def test_bad_game_ranges_are_rejected(text) -> None:  # noqa: ANN001
    with pytest.raises(ValueError, match="START|VALUE|below END"):
        tool.parse_game_range(text)


def test_a_search_weight_range_is_a_probability() -> None:
    assert tool.parse_game_range("1:2:1.0", hi=1.0).value == 1.0
    with pytest.raises(ValueError, match="outside"):
        tool.parse_game_range("1:2:1.5", hi=1.0)


@pytest.mark.parametrize(
    ("argv", "why"),
    [
        (["--game-weight", "1:2"], "want START:END:VALUE"),
        (["--game-weight", "1:2:-3"], "outside"),
        (["--data", "d", "--search-value-weight-range", "1:2:1.5"], "outside"),
        (["--search-value-weight-range", "1:2:0.5"], "needs --data"),
        (["--data", "d", "--target-file", "t", "--search-value-weight-range", "1:2:0.5"], "--target-file"),
        (["--min-game", "-1"], "at least 0"),
    ],
)
def test_the_flags_that_cannot_hold_stop_the_parse(argv, why, capsys) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        tool.parse(["--policy-data", "b", "--out", "o", *argv])
    assert why in capsys.readouterr().err


def test_the_flags_default_to_nothing() -> None:
    args = tool.parse(["--policy-data", "b", "--out", "o"])
    assert (args.min_game, args.game_weight, args.search_value_weight_range) == (None, None, None)
    args = tool.parse(
        ["--policy-data", "b", "--out", "o", "--data", "d", "--game-weight", "2::3", "--game-weight", ":2:0"]
        + ["--search-value-weight-range", "5::0.75", "--min-game", "4"]
    )
    assert args.game_weight == [GameRange(2, None, 3.0), GameRange(None, 2, 0.0)]
    assert args.search_value_weight_range == [GameRange(5, None, 0.75)]
    assert args.min_game == 4


# ---- rows and weights

GAME = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5])


def test_range_values_take_the_last_range_that_holds_a_game() -> None:
    got = tool.range_values(GAME, [GameRange(2, None, 4.0), GameRange(4, 5, 0.0)], 1.0)
    assert got.tolist() == [1, 1, 1, 1, 4, 4, 4, 4, 0, 0, 4, 4]


def test_min_game_drops_training_rows_only() -> None:
    train = np.array([0, 1, 4, 5, 8, 9])
    kept, weight = tool.training_rows(GAME, train, 2, [], "rows")
    assert kept.tolist() == [4, 5, 8, 9]
    assert weight is None
    # Without either flag's work to do, every row stays.
    same, none = tool.training_rows(GAME, train, 0, [], "rows")
    assert same.tolist() == train.tolist() and none is None


def test_game_weights_are_scaled_to_mean_one_over_the_training_rows(capsys) -> None:
    train = np.array([0, 1, 2, 3, 8, 9, 10, 11])  # games 0, 1, 4, 5
    kept, weight = tool.training_rows(GAME, train, None, [GameRange(4, None, 3.0)], "views")
    assert kept.tolist() == train.tolist()
    # Four rows of weight 1 and four of 3: mean 2 over the rows trained on.
    np.testing.assert_allclose(weight[train], [0.5] * 4 + [1.5] * 4)
    assert abs(float(weight[train].mean()) - 1.0) < 1e-6
    assert weight.dtype == np.float32
    said = capsys.readouterr().out
    assert "mean 1.000 min 0.500 max 1.500" in said
    assert "4 of 8 train views in range" in said


def test_a_zero_weight_leaves_training_and_min_game_composes(capsys) -> None:
    train = np.arange(12)
    ranges = [GameRange(None, 3, 0.0), GameRange(5, None, 2.0)]
    kept, weight = tool.training_rows(GAME, train, 1, ranges, "rows")
    # --min-game drops game 0; weight 0 drops games 1 and 2; games 3 and 4 weigh 1, game 5 weighs 2.
    assert kept.tolist() == [6, 7, 8, 9, 10, 11]
    np.testing.assert_allclose(weight[kept], np.array([1, 1, 1, 1, 2, 2]) / (8 / 6))
    assert weight[kept].mean() == pytest.approx(1.0)
    assert "--game-weight 0: rows train 10 -> 6" in capsys.readouterr().out


def test_equal_weights_keep_the_loss_unweighted() -> None:
    kept, weight = tool.training_rows(GAME, np.arange(12), None, [GameRange(None, None, 2.5)], "rows")
    assert weight is None and len(kept) == 12
    kept, weight = tool.training_rows(GAME, np.arange(12), None, [GameRange(99, None, 4.0)], "rows")
    assert weight is None and len(kept) == 12


def test_a_window_that_leaves_nothing_stops_the_run() -> None:
    with pytest.raises(SystemExit, match="no training rows"):
        tool.training_rows(GAME, np.arange(12), None, [GameRange(None, None, 0.0)], "rows")


# ---- the policy loss


class _Stub:
    def __init__(self, l0, l1) -> None:  # noqa: ANN001
        self.l0, self.l1 = l0, l1

    def forward_vp(self, *_args):  # noqa: ANN002, ANN202
        return None, self.l0, self.l1


def _policy_batch(views: int = 4, n: int = 3, seed: int = 0) -> tuple[_Stub, dict]:
    g = torch.Generator().manual_seed(seed)
    stub = _Stub(torch.randn(views, n, generator=g), torch.randn(views, n, generator=g))
    pb: dict = {"batch": None, "acts0": None, "acts1": None, "feats0": None, "feats1": None}
    for side in (0, 1):
        pb[f"valid{side}"] = torch.ones(views, n, dtype=torch.bool)
        pb[f"strat{side}"] = torch.softmax(torch.randn(views, n, generator=g), -1)
        pb[f"regret{side}"] = torch.rand(views, n, generator=g)
    return stub, pb


def test_the_policy_loss_is_a_weighted_mean() -> None:
    stub, pb = _policy_batch()
    plain, *_ = tool.policy_loss(stub, pb, 0.5, 100.0)
    # No weight key, ones, and any common scale: the same loss.
    ones, *_ = tool.policy_loss(stub, pb | {"weight": torch.ones(4)}, 0.5, 100.0)
    scaled, *_ = tool.policy_loss(stub, pb | {"weight": torch.full((4,), 7.0)}, 0.5, 100.0)
    assert torch.allclose(plain, ones) and torch.allclose(plain, scaled)

    weight = torch.tensor([1.0, 3.0, 0.5, 2.0])
    got, *_ = tool.policy_loss(stub, pb | {"weight": weight}, 0.5, 100.0)
    each = []
    for side, logits in ((0, stub.l0), (1, stub.l1)):
        wanted = tool.dense_target(pb[f"strat{side}"], pb[f"regret{side}"], pb[f"valid{side}"], 0.5, 100.0)
        each.append(-(wanted * torch.log_softmax(logits, -1)).sum(-1))
    want = sum((e * weight).sum() / weight.sum() for e in each) / 2
    assert torch.allclose(got, want)
    assert not torch.allclose(got, plain)


def test_a_zero_weight_view_is_the_view_left_out() -> None:
    stub, pb = _policy_batch()
    weight = torch.tensor([1.0, 0.0, 2.0, 1.0])
    got, *_ = tool.policy_loss(stub, pb | {"weight": weight}, 0.5, 100.0)
    keep = torch.tensor([0, 2, 3])
    sub = {k: (v[keep] if isinstance(v, torch.Tensor) else v) for k, v in pb.items()}
    sub_stub = _Stub(stub.l0[keep], stub.l1[keep])
    want, *_ = tool.policy_loss(sub_stub, sub | {"weight": weight[keep]}, 0.5, 100.0)
    assert torch.allclose(got, want)


def test_policy_arrays_carry_the_weight_only_when_given() -> None:
    class Views:
        encoded = {name: np.arange(6).reshape(6, 1) for name in tool.ENCODED}

    index = np.array([4, 1])
    # `policy_arrays` needs the view's actions too; the weight is the only thing under test, so
    # intercept before them with a views object that has one action per view.
    n = 6
    views = Views()
    views.counts = (np.ones(n, np.int64), np.ones(n, np.int64))
    views.starts = (np.arange(n + 1), np.arange(n + 1))
    flat_a = np.zeros((n, 2, 7), np.int64)
    views.acts0 = tool.Ragged(flat_a, views.starts[0])
    views.acts1 = tool.Ragged(flat_a, views.starts[1])
    views.feats0 = views.feats1 = None
    flat = np.ones(n)
    targets = {
        "x": tool.Ragged(flat, views.starts[0]),
        "y": tool.Ragged(flat, views.starts[1]),
        "r0": tool.Ragged(flat, views.starts[0]),
        "r1": tool.Ragged(flat, views.starts[1]),
    }
    without = tool.policy_arrays(views, targets, index, False)
    assert "weight" not in without
    weight = np.arange(n, dtype=np.float64) * 0.5
    got = tool.policy_arrays(views, targets, index, False, weight)
    assert got["weight"].dtype == np.float32 and got["weight"].tolist() == [2.0, 0.5]
    assert all(np.array_equal(without[k], got[k]) for k in without if k != "batch")


# ---- the search value's weight per game


def _blend(**kwargs):
    return blend_search_targets(
        outcome=np.array([1, 1, 1, 0], np.float32),
        search_value=np.array([0.8, 0.8, 0.8, 0.3], np.float32),
        foe_search_value=np.zeros(0, np.float32),
        full_search=np.ones(4, bool),
        alive=np.array([8, 8, 2, 8], np.int8),
        full_only=True,
        sym_search=False,
        **kwargs,
    )


def test_a_range_replaces_the_search_weight_and_the_endgame_weight_replaces_both() -> None:
    game = np.array([0, 1, 2, 3])
    ranges = [GameRange(None, 2, 0.35), GameRange(2, None, 0.75)]
    per_row = tool.range_values(game, ranges, 0.1)
    assert per_row.tolist() == [0.35, 0.35, 0.75, 0.75]
    # Rows 0, 1: the older range's 0.35; row 3: the newer range's 0.75; row 2 is endgame.
    got = _blend(search_weight=0.1, row_search_weight=per_row)
    np.testing.assert_allclose(
        got.target,
        [0.65 + 0.35 * 0.8, 0.65 + 0.35 * 0.8, 0.25 + 0.75 * 0.8, 0.75 * 0.3],
        atol=1e-6,
    )
    both = _blend(search_weight=0.1, row_search_weight=per_row, endgame_search_weight=0.9)
    np.testing.assert_allclose(both.target[[0, 1, 3]], got.target[[0, 1, 3]], atol=1e-6)
    np.testing.assert_allclose(both.target[2], 0.1 + 0.9 * 0.8, atol=1e-6)
    # Unmatched games keep --search-value-weight, and no per-row weight is the scalar run.
    default = tool.range_values(game, [GameRange(9, None, 0.75)], 0.1)
    unmatched = _blend(search_weight=0.1, row_search_weight=default)
    assert np.array_equal(unmatched.target, _blend(search_weight=0.1).target)
    with pytest.raises(ValueError, match="row_search_weight"):
        _blend(search_weight=0.1, row_search_weight=np.array([0.5, 2.0, 0.5, 0.5]))


# ---- the whole tool


def test_train_vpq_without_the_flags_is_unchanged_and_each_flag_reaches_training(  # noqa: PLR0915
    reg, encoder, tmp_path: Path, capsys  # noqa: ANN001, F811
) -> None:
    shards = _shard(reg, encoder, tmp_path / "shards")
    data = tmp_path / "data.npz"
    save_dataset(data, _dataset(reg, encoder, 40), {})

    def run(name: str, *extra: str) -> dict[str, np.ndarray]:
        out = tmp_path / f"{name}.pt"
        _small_run(tool, shards, data, out, "--search-value-weight", "0.35", *extra)
        return _weights(out)

    plain = run("plain")
    said = capsys.readouterr().out
    assert "--min-game" not in said and "--game-weight" not in said and "precedence" not in said

    # Flags that change nothing: a window that holds every game, one weight for all, and the
    # search weight's own value, give the run's bits back.
    inert = run(
        "inert",
        "--min-game", "0",
        "--game-weight", "::2.5",
        "--search-value-weight-range", "::0.35",
    )
    assert _same(plain, inert)
    said = capsys.readouterr().out
    assert "the loss stays unweighted" in said and "search weight precedence" in said

    # Each flag reaches the weights on its own.
    assert not _same(plain, run("window", "--min-game", "1"))
    assert "--min-game 1:" in capsys.readouterr().out
    assert not _same(plain, run("weighted", "--game-weight", "4::4.0"))
    said = capsys.readouterr().out
    assert "game weights (views)" in said and "game weights (rows)" in said
    assert not _same(plain, run("dropped", "--game-weight", "4::0"))
    assert not _same(plain, run("range", "--search-value-weight-range", "4::0.9"))
    said = capsys.readouterr().out
    assert "--search-value-weight-range [4,inf) -> 0.9:" in said
    assert "--endgame-search-weight (endgame rows) > the last --search-value-weight-range" in said

    # The settings are recorded for the file.
    meta = vpq.load_vpq(tmp_path / "range.pt", "cpu").meta["args"]
    assert meta["search_value_weight_range"] == [[4, None, 0.9]]
    assert meta["min_game"] is None and meta["game_weight"] is None
