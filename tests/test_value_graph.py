"""The value net's training step as a CUDA graph (`value_graph`) trains as the eager loop does.

- `FlatLayout` gathers a batch into one byte buffer and reads it back, on any device, as the
  tensors `Dataset.tensors` gives -- bit for bit, for packed columns in every form (bits,
  uint8 and uint16 codes, float32) and for a plain dataset -- and the per-row extras as
  `torch.from_numpy(array[index])` gives them.
- `eligible` refuses a CPU device, `--swap-slots` and fewer rows than a batch; on the CPU
  `train(cuda_graph=True)` is the eager loop to the bit.
- On a card, the graph run matches the eager run epoch by epoch (training and validation
  loss) and in its final predictions, within float32 rounding, over several epochs whose
  last batch is partial (and left out by both), for the plain loss, `aux_weight` with
  `aux_targets`, a fitted target from outside with row weights, `keep="last"` with EMA,
  and attention. The control: a learning rate 1% off misses by more than the tolerance,
  so the tolerance can see a schedule error.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="value function needs the optional learn group")

from pokeuraou import value_graph  # noqa: E402
from pokeuraou.encode import MOVE_ID_FEATURES, Encoded, Encoder  # noqa: E402
from pokeuraou.packed import BIN, F32, U8, U16, PackedFloat  # noqa: E402
from pokeuraou.regulation import load_regulation  # noqa: E402
from pokeuraou.value import (  # noqa: E402
    Dataset,
    ValueConfig,
    aux_target_arrays,
    build,
    final_material_targets,
    load_dataset,
    parse_aux_targets,
    predict,
    save_dataset,
    split_for,
    train,
)

MC = "gen9championsvgc2026regmc"
CPU = torch.device("cpu")
NAMES = ("species", "ability", "item", "moves", "mon", "mask", "side", "field")
cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graphs need a card (value training)"
)


def _synthetic(rows: int = 9000, seed: int = 0) -> Dataset:
    """Arrays of the encoder's shapes whose float columns land in every packed form."""
    rng = np.random.default_rng(seed)
    mon = np.zeros((rows, 2, 4, 6), np.float32)
    mon[..., 0] = rng.integers(0, 2, mon.shape[:-1])  # BIN
    mon[..., 1] = rng.integers(0, 40, mon.shape[:-1]) / 7.0  # U8
    mon[..., 2] = rng.integers(0, 3000, mon.shape[:-1]) / 11.0  # U16
    mon[..., 3] = rng.normal(size=mon.shape[:-1])  # F32: 72,000 distinct values
    mon[..., 4] = -0.0  # stays apart from 0.0 in the tables
    mon[..., 5] = rng.integers(0, 2, mon.shape[:-1])
    encoded = Encoded(
        species=rng.integers(0, 300, (rows, 2, 4)).astype(np.int16),
        ability=rng.integers(0, 120, (rows, 2, 4)).astype(np.int8),
        item=rng.integers(0, 90, (rows, 2, 4)).astype(np.int64),
        moves=rng.integers(0, 70000, (rows, 2, 4, 4)).astype(np.int32),
        mon=PackedFloat.from_array(mon),
        mask=PackedFloat.from_array(rng.integers(0, 2, (rows, 2, 4)).astype(np.float32)),
        side=PackedFloat.from_array(rng.integers(0, 600, (rows, 2, 5)).astype(np.float32)),
        # a plain float32 array beside the packed ones
        field=rng.normal(size=(rows, 3)).astype(np.float32),
        unknown_volatiles={},
    )
    return Dataset(
        encoded=encoded,
        outcome=rng.integers(0, 2, rows).astype(np.float32),
        game=np.arange(rows, dtype=np.int32) // 5,
        turn=np.ones(rows, np.int16),
        search_value=rng.random(rows).astype(np.float32),
    )


def test_the_flat_batch_is_the_tensors_bit_for_bit() -> None:
    dataset = _synthetic()
    forms = {f for f in (BIN, U8, U16, F32) if len(dataset.encoded.mon.cols[f])}
    assert forms == {BIN, U8, U16, F32}, forms
    rng = np.random.default_rng(1)
    extras = {
        "fitted": rng.random(len(dataset)).astype(np.float32),
        "head:x": rng.normal(size=(len(dataset), 2, 4)).astype(np.float32),
        "weight": rng.random(len(dataset)).astype(np.float64),
    }
    layout = value_graph.FlatLayout(dataset, 257, extras)
    for seed in range(3):
        index = np.random.default_rng(seed).choice(len(dataset), 257, replace=False)
        buffer = np.zeros(layout.nbytes, np.uint8)
        layout.fill(buffer, index)
        batch, rows = layout.unpack(torch.from_numpy(buffer))
        want = dataset.tensors(index, CPU)
        assert list(batch) == list(NAMES)
        for name in NAMES:
            assert batch[name].dtype == want[name].dtype, name
            assert batch[name].shape == want[name].shape, name
            # bits, so -0.0 against 0.0 and NaN payloads count
            if batch[name].is_floating_point():
                assert torch.equal(batch[name].view(torch.int32), want[name].view(torch.int32)), name
            else:
                assert torch.equal(batch[name], want[name]), name
        for key, array in extras.items():
            assert torch.equal(rows[key], torch.from_numpy(array[index])), key


def test_a_plain_dataset_gives_the_same_flat_batch() -> None:
    packed = _synthetic(rows=600)
    e = packed.encoded
    plain = Dataset(
        encoded=Encoded(
            **{k: np.asarray(getattr(e, k)) for k in NAMES}, unknown_volatiles={}
        ),
        outcome=packed.outcome,
        game=packed.game,
        turn=packed.turn,
        search_value=packed.search_value,
    )
    layout = value_graph.FlatLayout(plain, 64, {})
    index = np.arange(600)[::-9][:64]
    buffer = np.zeros(layout.nbytes, np.uint8)
    layout.fill(buffer, index)
    batch, _ = layout.unpack(torch.from_numpy(buffer))
    want = packed.tensors(index, CPU)
    for name in NAMES:
        assert torch.equal(batch[name], want[name]), name


def test_a_flat_batch_refuses_another_size_and_short_extras() -> None:
    dataset = _synthetic(rows=200)
    layout = value_graph.FlatLayout(dataset, 32, {})
    with pytest.raises(ValueError):
        layout.fill(np.zeros(layout.nbytes, np.uint8), np.arange(31))
    with pytest.raises(ValueError):
        value_graph.FlatLayout(dataset, 32, {"fitted": np.zeros(199, np.float32)})


def test_eligible_names_why_not() -> None:
    gpu = torch.device("cuda")
    assert value_graph.eligible(CPU, swap_slots=None, rows=100, batch_size=10)
    assert value_graph.eligible(gpu, swap_slots=object(), rows=100, batch_size=10)
    assert value_graph.eligible(gpu, swap_slots=None, rows=9, batch_size=10)
    assert value_graph.eligible(gpu, swap_slots=None, rows=10, batch_size=10) is None


# ---------------------------------------------------------------------------
# Training on the encoder's shapes
# ---------------------------------------------------------------------------

GAMES = 40
TURNS = 5


def mc_dataset(encoder: Encoder, seed: int = 477) -> Dataset:
    """40 games of 5 decisions in M-C's encoding (revision 4, with the state and bind
    columns), random but well formed: ids in the vocabulary, a game keeps its Pokemon, the
    move-id columns hold move ids. No engine is needed to make it."""
    sizes, widths = encoder.vocab.sizes, encoder.widths
    rng = np.random.default_rng(seed)
    rows = GAMES * TURNS

    def per_game(high: int, shape: tuple[int, ...]) -> np.ndarray:
        return np.repeat(rng.integers(1, high, (GAMES, *shape)), TURNS, axis=0)

    mon = rng.random((rows, 2, 4, widths["mon"])).astype(np.float32)
    mon[..., encoder.mon_names.index("is_active")] = [1.0, 1.0, 0.0, 0.0]
    mon[..., encoder.mon_names.index("fainted")] = rng.random((rows, 2, 4)) < 0.2
    for column in MOVE_ID_FEATURES:
        mon[..., encoder.mon_names.index(column)] = rng.integers(0, sizes["move"], (rows, 2, 4))
    encoded = Encoded(
        species=per_game(sizes["species"], (2, 4)),
        ability=per_game(sizes["ability"], (2, 4)),
        item=per_game(sizes["item"], (2, 4)),
        moves=per_game(sizes["move"], (2, 4, 4)),
        mon=mon,
        mask=(rng.random((rows, 2, 4)) < 0.9).astype(np.float32),
        side=rng.random((rows, 2, widths["side"])).astype(np.float32),
        field=rng.random((rows, widths["field"])).astype(np.float32),
        unknown_volatiles={},
    )
    return Dataset(
        encoded=encoded,
        outcome=np.repeat(rng.integers(0, 2, GAMES), TURNS).astype(np.float32),
        game=np.repeat(np.arange(GAMES), TURNS).astype(np.int32),
        turn=np.tile(np.arange(1, TURNS + 1), GAMES).astype(np.int16),
        search_value=rng.random(rows).astype(np.float32),
        hp_share=np.full(rows, 0.5, np.float32),
        kind=np.zeros(rows, np.int8),
        foe=np.zeros(rows, np.int32),
        foe_names=("roster",),
    )


@pytest.fixture(scope="module")
def mc(tmp_path_factory):  # noqa: ANN001, ANN201
    """`mc_dataset`, saved and read back packed, as training reads a file."""
    encoder = Encoder(load_regulation(MC))
    path = tmp_path_factory.mktemp("graph") / "mc-encoded.npz"
    save_dataset(path, mc_dataset(encoder), {"format_id": MC})
    return encoder, load_dataset(path, packed=True, cache=False)


def _fit(encoder: Encoder, dataset: Dataset, graph: bool, **kw):  # noqa: ANN003, ANN202
    """(history, final weights' validation logits) of one run on the card."""
    extra = dict(kw.pop("extra", {}))
    config = ValueConfig(
        epochs=kw.pop("epochs", 3), batch_size=16, lr=kw.pop("lr", 2e-3), seed=7, split_seed=0,
        **kw,
    )
    if config.aux_weight > 0:
        extra["aux_target"] = final_material_targets(dataset)
    if config.aux_targets:
        names = [name for name, _ in parse_aux_targets(config.aux_targets)]
        extra["aux_targets"] = aux_target_arrays(dataset, names, encoder, {})
    device = torch.device("cuda")
    torch.manual_seed(config.seed)
    net = build(encoder, config).to(device)
    history, best = train(
        net, dataset, config, device=device, holdout=0.25, cuda_graph=graph, **extra
    )
    net.load_state_dict(best)
    _, val_idx = split_for(dataset, 0.25, config)
    return history, predict(net, dataset, val_idx, device=device)


CASES = {
    "plain": {},
    "aux": {
        "state_inputs": True,
        "bind_inputs": True,
        "aux_weight": 5.0,
        "aux_targets": "search:1,ahead2:5,mon_end:1",
    },
    "target-file": {"extra": {"target": "soft", "row_weight": "weights"}},
    "last-ema": {"keep": "last", "average": "ema", "attention": True},
}


def _resolve(case: dict, dataset: Dataset) -> dict:
    case = dict(case)
    if "extra" in case:
        rng = np.random.default_rng(3)
        made = {
            "soft": (0.7 * rng.random(len(dataset)) + 0.3 * dataset.outcome).astype(np.float32),
            "weights": rng.uniform(0.5, 2.0, len(dataset)).astype(np.float32),
        }
        case["extra"] = {k: made[v] for k, v in case["extra"].items()}
    return case


@cuda
@pytest.mark.parametrize("name", list(CASES))
def test_the_graph_trains_as_the_eager_loop(mc, name) -> None:  # noqa: ANN001
    encoder, dataset = mc
    case = _resolve(CASES[name], dataset)
    train_rows = len(split_for(dataset, 0.25, ValueConfig(seed=7, split_seed=0))[0])
    assert train_rows % 16, "the last batch should be partial, and left out by both"
    eager, eager_logit = _fit(encoder, dataset, False, **case)
    graph, graph_logit = _fit(encoder, dataset, True, **case)
    assert [r.graph_replays for r in eager] == [0] * len(eager)
    steps = train_rows // 16
    assert sum(r.graph_replays for r in graph) == len(graph) * steps - value_graph.WARMUP_STEPS
    assert len(eager) == len(graph)
    for a, b in zip(eager, graph, strict=True):
        assert abs(a.train_loss - b.train_loss) < 2e-4, (name, a, b)
        assert abs(a.val_loss - b.val_loss) < 2e-4, (name, a, b)
    assert np.abs(eager_logit - graph_logit).max() < 2e-3, name


@cuda
def test_the_tolerance_sees_a_one_percent_learning_rate(mc) -> None:  # noqa: ANN001
    """The control: the tolerance above can see a schedule 1% off, so agreement within it
    is not agreement by default."""
    encoder, dataset = mc
    eager, eager_logit = _fit(encoder, dataset, False)
    graph, graph_logit = _fit(encoder, dataset, True, lr=2.02e-3)
    gap = max(abs(a.val_loss - b.val_loss) for a, b in zip(eager, graph, strict=True))
    assert gap > 2e-4 or np.abs(eager_logit - graph_logit).max() > 2e-3


def test_on_the_cpu_the_flag_is_the_eager_loop(mc) -> None:  # noqa: ANN001
    encoder, dataset = mc
    out = []
    for flag in (False, True):
        config = ValueConfig(epochs=2, batch_size=16, seed=7, split_seed=0)
        torch.manual_seed(config.seed)
        net = build(encoder, config)
        history, best = train(net, dataset, config, device=CPU, holdout=0.25, cuda_graph=flag)
        out.append((history, best))
    (h0, w0), (h1, w1) = out
    assert [r.graph_replays for r in h1] == [0, 0]
    assert [(r.train_loss, r.val_loss) for r in h0] == [(r.train_loss, r.val_loss) for r in h1]
    assert all(torch.equal(w0[k], w1[k]) for k in w0)
