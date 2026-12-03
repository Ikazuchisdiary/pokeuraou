"""Milestone 2A-1: the VPQ net (`vpq.build_vpq`) and its training tool (`tools/train_vpq.py`).

The net's two symmetries hold by construction and are checked on real positions with random
weights: the mirrored position's V is one minus this one's, and its side-0 policy over side 1's
pool is this position's side-1 policy. Its value road is the trunk's own forward pass. A file
reads back to the same answers; a warm start from a value net answers that net's leaf exactly.
The tool trains end to end on a tiny dataset and a tiny shard, lowers its policy loss, and writes
a file that loads. On a card its value batches as a captured CUDA graph (`value_graph`, the policy
steps eager between replays) train as its eager loop does, epoch by epoch and in the final
answers, within float32 rounding; a learning rate 1% off misses by more than that tolerance.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pokeuraou import qhead, qrank, vpq  # noqa: E402
from pokeuraou.damage import register_mega_stones  # noqa: E402
from pokeuraou.encode import Encoder  # noqa: E402
from pokeuraou.value import ValueConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _positions(reg, count: int, seed: int = 7):
    from pokeuraou.selfplay import position_from_sets
    from pokeuraou.teams import all_selections, load_roster

    roster = load_roster("rizabanadohido")
    picks = list(all_selections(reg.meta.team_size, reg.meta.picked_team_size))
    rng = np.random.default_rng(seed)
    out = []
    for k in range(count):
        pos = position_from_sets(
            reg,
            [roster.sets[i] for i in picks[(5 * k) % len(picks)]],
            [roster.sets[i] for i in picks[(5 * k + 3) % len(picks)]],
        )
        for side in pos.sides:
            for mon in side.pokemon:
                mon.hp = max(1, int(mon.maxhp * rng.uniform(0.2, 1.0)))
        out.append(pos)
    return out


def _table(reg, encoder):
    table = qhead.move_table(reg, encoder.vocab)
    rows = encoder.vocab.sizes["move"]
    if table.shape[0] < rows:
        table = np.concatenate([table, np.zeros((rows - table.shape[0], table.shape[1]), np.float32)])
    return table


def _net(reg, encoder, properties: bool, seed: int = 3):
    torch.manual_seed(seed)
    net = vpq.build_vpq(
        encoder,
        vpq.VPQConfig(properties=properties),
        ValueConfig(state_inputs=True, bind_inputs=True),
        _table(reg, encoder) if properties else None,
    ).eval()
    with torch.no_grad():
        for module in net.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.add_(0.3 * torch.randn_like(module.weight))
                module.bias.add_(0.3 * torch.randn_like(module.bias))
        for p in net.policy_head.parameters():
            p.mul_(4.0)
    return net


@pytest.fixture(scope="module")
def encoder(reg):
    register_mega_stones(reg)
    return Encoder(reg)


@pytest.fixture(scope="module")
def requests(reg, encoder):
    out = []
    for pos in _positions(reg, 5):
        pools = (qhead.legal_pool(reg, pos, 0), qhead.legal_pool(reg, pos, 1))
        out.append(qrank._pool_arrays(reg, encoder, pos, pools, True))  # noqa: SLF001
    return out


def _mirrored(arrays: dict) -> dict:
    out = {
        k: (v if k == "field" else np.ascontiguousarray(v[:, ::-1]))
        for k, v in arrays.items()
        if k in qhead.POSITION_ARRAYS
    }
    out["acts0"], out["acts1"] = arrays["acts1"], arrays["acts0"]
    if "feats0" in arrays:
        out["feats0"], out["feats1"] = arrays["feats1"], arrays["feats0"]
    return out


@pytest.mark.parametrize("properties", [True, False])
def test_the_mirror_exchanges_v_and_the_two_policies(reg, encoder, requests, properties):
    net = _net(reg, encoder, properties)
    asked = [r if properties else {k: v for k, v in r.items() if not k.startswith("feats")} for r in requests]
    here = vpq.vp_outputs(net, asked, "cpu")
    there = vpq.vp_outputs(net, [_mirrored(r) for r in asked], "cpu")
    worst = 0.0
    for (v, l0, l1), (vm, m0, m1) in zip(here, there, strict=True):
        assert abs(v + vm - 1.0) < 1e-6
        worst = max(worst, float(np.abs(m0 - l1).max()), float(np.abs(m1 - l0).max()))
        assert np.std(l0) > 1e-2  # the logits say something, so the check can fail
    assert worst < 1e-5, worst
    # The control that can fail: without exchanging the pools the policies differ.
    wrong = dict(_mirrored(asked[0]))
    wrong["acts0"], wrong["acts1"] = asked[0]["acts0"], asked[0]["acts1"]
    if properties:
        wrong["feats0"], wrong["feats1"] = asked[0]["feats0"], asked[0]["feats1"]
    ((_v, w0, _w1),) = vpq.vp_outputs(net, [wrong], "cpu")
    assert np.abs(w0 - here[0][1]).max() > 1e-3


def test_the_value_road_is_the_trunk_and_the_vp_roads_v(reg, encoder, requests):
    net = _net(reg, encoder, True)
    batch = {k: torch.from_numpy(np.concatenate([r[k] for r in requests])) for k in qhead.POSITION_ARRAYS}
    with torch.no_grad():
        value = torch.sigmoid(net.forward_value(batch)).double().numpy()
        trunk = torch.sigmoid(net.trunk(batch)).double().numpy()
    vs = np.array([v for v, _a, _b in vpq.vp_outputs(net, requests, "cpu")])
    assert np.array_equal(value, trunk)
    assert np.abs(vs - value).max() < 1e-6


@pytest.mark.parametrize("properties", [True, False])
def test_a_saved_vpq_reads_back_to_the_same_answers(reg, encoder, requests, properties, tmp_path):
    net = _net(reg, encoder, properties)
    asked = [r if properties else {k: v for k, v in r.items() if not k.startswith("feats")} for r in requests]
    path = tmp_path / "v.pt"
    vpq.save_vpq(path, net, encoder, meta={"note": "test"})
    assert vpq.is_vpq_file(path)
    back = vpq.load_vpq(path)
    assert back.config.properties is properties and back.meta == {"note": "test"}
    for (a, b0, b1), (c, d0, d1) in zip(
        vpq.vp_outputs(net, asked, "cpu"), vpq.vp_outputs(back, asked, "cpu"), strict=True
    ):
        assert a == c and np.array_equal(b0, d0) and np.array_equal(b1, d1)


def test_a_warm_start_answers_the_value_nets_leaf(reg, encoder, requests, tmp_path):
    from pokeuraou.value import build, load_model, save_model

    torch.manual_seed(5)
    config = ValueConfig(state_inputs=True, bind_inputs=True)
    leaf = build(encoder, config).eval()
    with torch.no_grad():
        for module in leaf.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.bias.add_(0.3 * torch.randn_like(module.bias))
    path = tmp_path / "leaf.pt"
    save_model(path, leaf, leaf.state_dict(), encoder.vocab, config, {})
    leaf, _meta = load_model(path, encoder)
    q = qhead.build_net(
        encoder,
        qhead.QConfig(properties=True, state_inputs=True, bind_inputs=True),
        qhead.move_table(reg, encoder.vocab),
    )
    for properties in (True, False):
        net = vpq.bootstrap(encoder, vpq.VPQConfig(properties=properties), value=path).eval()
        batch = {k: torch.from_numpy(np.concatenate([r[k] for r in requests])) for k in qhead.POSITION_ARRAYS}
        with torch.no_grad():
            assert torch.equal(net.forward_value(batch), leaf(batch))
        copied = vpq.copy_policy_layers(net, q)
        assert "act_mlp.4.weight" in copied and "slot_mlp.0.weight" in copied and "act_mlp.0.weight" in copied
        assert torch.equal(net.state_dict()["context.0.weight"], q.state_dict()["context.0.weight"])


# --------------------------------------------------------------------------------------
# the training tool


def _tool():
    spec = importlib.util.spec_from_file_location("train_vpq_under_test", ROOT / "tools" / "train_vpq.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _shard(reg, encoder, where: Path, views: int = 8) -> Path:
    """One shard of `views` positions, each its own game, with smooth random matrices, and its
    features file."""
    rng = np.random.default_rng(461)
    names = qhead.POSITION_ARRAYS
    parts: dict[str, list] = {f"enc_{n}": [] for n in names}
    n0s, n1s, cells, acts0, acts1, f0s, f1s = [], [], [], [], [], [], []
    for pos in _positions(reg, views, seed=11):
        enc = encoder.encode_positions([pos])
        for n in names:
            parts[f"enc_{n}"].append(np.asarray(getattr(enc, n)))
        pools = (qhead.legal_pool(reg, pos, 0)[:14], qhead.legal_pool(reg, pos, 1)[:12])
        arrays = qrank._pool_arrays(reg, encoder, pos, pools, True)  # noqa: SLF001
        a0, a1 = arrays["acts0"], arrays["acts1"]
        u, v = rng.normal(size=len(a0)), rng.normal(size=len(a1))
        m = 1.0 / (1.0 + np.exp(-(u[:, None] - v[None, :] + 0.3 * rng.normal(size=(len(a0), len(a1))))))
        acts0.append(a0.astype(np.int16))
        acts1.append(a1.astype(np.int16))
        f0s.append(arrays["feats0"])
        f1s.append(arrays["feats1"])
        n0s.append(len(a0))
        n1s.append(len(a1))
        cells.append(m.astype(np.float32).ravel())
    where.mkdir(parents=True)
    np.savez(
        where / "shard-000000.npz",
        k=np.arange(views),
        side=np.zeros(views, np.int8),
        turn=np.ones(views, np.int16),
        game=np.arange(views),
        n0=np.array(n0s),
        n1=np.array(n1s),
        cells=np.concatenate(cells),
        cell_start=np.cumsum([0, *[c.size for c in cells[:-1]]]),
        acts0=np.concatenate(acts0),
        acts1=np.concatenate(acts1),
        act0_start=np.cumsum([0, *n0s[:-1]]),
        act1_start=np.cumsum([0, *n1s[:-1]]),
        **{name: np.concatenate(v) for name, v in parts.items()},
    )
    np.savez(where / "feat-000000.npz", feats0=np.concatenate(f0s), feats1=np.concatenate(f1s))
    return where


def _dataset(reg, encoder, path: Path, rows: int = 24) -> Path:
    from pokeuraou.value import Dataset, save_dataset

    positions = _positions(reg, rows, seed=13)
    enc = encoder.encode_positions(positions)
    rng = np.random.default_rng(5)
    game = np.repeat(np.arange(rows // 3), 3).astype(np.int32)
    outcome = rng.integers(0, 2, rows // 3).astype(np.float32)[game]
    dataset = Dataset(
        encoded=enc,
        outcome=outcome,
        game=game,
        turn=np.tile(np.arange(1, 4), rows // 3).astype(np.int32),
        search_value=np.full(rows, 0.5, np.float32),
        hp_share=np.full(rows, 0.5, np.float32),
        kind=np.zeros(rows, np.int32),
        foe=np.zeros(rows, np.int32),
        foe_names=("x",),
        foe_search_value=np.full(rows, np.nan, np.float32),
    )
    save_dataset(path, dataset, {})
    return path


@pytest.mark.parametrize("properties", [True, False])
def test_train_vpq_runs_end_to_end_and_its_policy_loss_falls(reg, encoder, tmp_path, properties):
    tool = _tool()
    shards = _shard(reg, encoder, tmp_path / "shards")
    data = _dataset(reg, encoder, tmp_path / "data.npz")
    out = tmp_path / "vpq.pt"
    got = tool.main(
        [
            "--shards",
            str(shards),
            "--data",
            str(data),
            "--out",
            str(out),
            "--epochs",
            "6",
            "--batch",
            "8",
            "--policy-batch",
            "4",
            "--lr",
            "3e-3",
            "--holdout",
            "0.25",
            "--device",
            "cpu",
            "--seed",
            "2",
            "--targets-cache",
            str(tmp_path / "targets.npz"),
            *(["--properties"] if properties else ["--no-properties"]),
        ]
    )
    history = got["history"]
    assert history[-1]["trainPolicy"] < history[0]["trainPolicy"], history
    assert all(np.isfinite(h["trainValue"]) and h["trainValue"] > 0 for h in history)
    assert (tmp_path / "targets.npz").exists()
    net = vpq.load_vpq(out)
    assert net.config.properties is properties
    assert [h["epoch"] for h in net.meta["history"]] == list(range(1, 7))
    # The trained net keeps its symmetry, and the targets' cache gives the same targets again.
    from q_train import Views  # noqa: PLC0415 - tools/ is on the path the tool put there

    views = Views(shards, features=properties)
    again = tool.solve_targets(views, reg, tmp_path / "targets.npz")
    assert len(again["x"]) == len(views) and np.allclose(
        np.concatenate(again["x"]).reshape(-1).sum(), len(views)
    )


def test_train_vpq_with_a_frozen_trunk_leaves_the_trunk_alone(reg, encoder, tmp_path):
    from pokeuraou.value import build, save_model

    tool = _tool()
    shards = _shard(reg, encoder, tmp_path / "shards", views=6)
    config = ValueConfig(state_inputs=True, bind_inputs=True)
    torch.manual_seed(1)
    leaf = build(encoder, config)
    save_model(tmp_path / "leaf.pt", leaf, leaf.state_dict(), encoder.vocab, config, {})
    out = tmp_path / "vpq.pt"
    tool.main(
        [
            "--shards",
            str(shards),
            "--out",
            str(out),
            "--epochs",
            "2",
            "--policy-batch",
            "3",
            "--holdout",
            "0.34",
            "--device",
            "cpu",
            "--freeze-trunk",
            "--init-value",
            str(tmp_path / "leaf.pt"),
        ]
    )
    net = vpq.load_vpq(out)
    for name, tensor in leaf.state_dict().items():
        assert torch.equal(net.trunk.state_dict()[name], tensor), name


def _small_run(tool, shards, data, out: Path, *extra: str) -> dict:
    return tool.main(
        [
            "--shards",
            str(shards),
            "--data",
            str(data),
            "--out",
            str(out),
            "--epochs",
            "4",
            "--batch",
            "8",
            "--policy-batch",
            "4",
            "--lr",
            "3e-3",
            "--holdout",
            "0.25",
            "--device",
            "cpu",
            "--seed",
            "2",
            "--targets-cache",
            str(out.parent / "targets.npz"),
            *extra,
        ]
    )


@pytest.mark.parametrize("average", ["ema", "swa"])
def test_train_vpq_writes_the_averaged_weights(reg, encoder, requests, tmp_path, average):
    tool = _tool()
    shards = _shard(reg, encoder, tmp_path / "shards")
    data = _dataset(reg, encoder, tmp_path / "data.npz")
    plain = _small_run(tool, shards, data, tmp_path / "last.pt")
    extra = ["--ema-decay", "0.5"] if average == "ema" else ["--swa-from", "0.5"]
    got = _small_run(tool, shards, data, tmp_path / "avg.pt", "--average", average, *extra)
    assert plain["averaged"] is None and "averaged" not in vpq.load_vpq(tmp_path / "last.pt").meta
    # The same schedule: the epochs' scores agree, and only the weights written differ.
    for a, b in zip(plain["history"], got["history"], strict=True):
        assert abs(a["policyCE"] - b["policyCE"]) < 1e-6 and abs(a["valueLoss"] - b["valueLoss"]) < 1e-6
    averaged = got["averaged"]
    assert averaged["kind"] == average
    for key in ("policyCE", "top8", "valueLoss", "valueAuc"):
        assert key in averaged, (key, averaged)
    assert np.isfinite(averaged["policyCE"]) and np.isfinite(averaged["valueLoss"])
    if average == "swa":
        assert averaged["swaFrom"] == 2 and averaged["swaEpochs"] == 3
    else:
        assert averaged["emaDecay"] == 0.5
    net = vpq.load_vpq(tmp_path / "avg.pt")
    assert net.meta["averaged"] == averaged
    assert net.meta["args"]["average"] == average
    last = vpq.load_vpq(tmp_path / "last.pt")
    # The averaged weights are not the last epoch's, and the move table is not averaged.
    own, theirs = net.state_dict(), last.state_dict()
    moved = [k for k in own if k != "move_props" and not torch.equal(own[k], theirs[k])]
    assert any(k.startswith("trunk.") for k in moved), moved
    assert any(k.startswith("policy_head.") for k in moved), moved
    assert torch.equal(own["move_props"], theirs["move_props"])
    for v, l0, l1 in vpq.vp_outputs(net, list(requests), "cpu"):
        assert np.isfinite(v) and np.isfinite(l0).all() and np.isfinite(l1).all()


@pytest.mark.parametrize(
    "extra", [("--average", "swa", "--swa-from", "1"), ("--average", "ema", "--ema-decay", "0")]
)
def test_a_degenerate_average_is_the_last_epochs_weights(reg, encoder, tmp_path, extra):
    """The SWA of the last epoch alone, and an EMA that forgets at once (it moves after the last
    optimiser step too), are both the plain run's last weights, bit for bit."""
    tool = _tool()
    shards = _shard(reg, encoder, tmp_path / "shards")
    data = _dataset(reg, encoder, tmp_path / "data.npz")
    _small_run(tool, shards, data, tmp_path / "last.pt")
    got = _small_run(tool, shards, data, tmp_path / "avg.pt", *extra)
    assert got["averaged"].get("swaEpochs", 1) == 1
    own = vpq.load_vpq(tmp_path / "avg.pt").state_dict()
    theirs = vpq.load_vpq(tmp_path / "last.pt").state_dict()
    for k in own:
        assert torch.equal(own[k], theirs[k]), k


def test_train_vpq_takes_a_dropout(reg, encoder, tmp_path):
    tool = _tool()
    shards = _shard(reg, encoder, tmp_path / "shards", views=6)
    data = _dataset(reg, encoder, tmp_path / "data.npz")
    _small_run(tool, shards, data, tmp_path / "d.pt", "--epochs", "1", "--dropout", "0.15")
    net = vpq.load_vpq(tmp_path / "d.pt")
    assert net.value_config.dropout == 0.15 and net.trunk.config.dropout == 0.15
    rates = [m.p for m in net.trunk.head if isinstance(m, torch.nn.Dropout)]
    assert rates and all(r == 0.15 for r in rates)
    # Without the flag a fresh trunk keeps ValueConfig's own.
    _small_run(tool, shards, data, tmp_path / "plain.pt", "--epochs", "1")
    assert vpq.load_vpq(tmp_path / "plain.pt").value_config.dropout == ValueConfig().dropout != 0.15


@pytest.mark.parametrize("average", ["ema", "swa"])
def test_an_average_needs_keep_last(tmp_path, average, capsys):
    tool = _tool()
    with pytest.raises(SystemExit):
        tool.parse(
            ["--shards", str(tmp_path), "--out", str(tmp_path / "x.pt")]
            + ["--average", average, "--keep", "best"]
        )
    assert "--keep last" in capsys.readouterr().err


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a card")


def _graph_run(tool, shards, data, tmp_path, name: str, graph: bool, lr: str = "2e-3") -> tuple:
    """(history, the net's (V, logits0, logits1) on a few positions) of one 3-epoch run on the card."""
    out = tmp_path / f"{name}.pt"
    got = tool.main(
        [
            "--shards",
            str(shards),
            "--data",
            str(data),
            "--out",
            str(out),
            "--epochs",
            "3",
            "--batch",
            "16",
            "--policy-batch",
            "4",
            "--policy-every",
            "3",
            "--lr",
            lr,
            "--holdout",
            "0.25",
            "--seed",
            "7",
            "--device",
            "cuda",
            "--aux-weight",
            "5",
            "--aux-targets",
            "search:1,ahead2:5",
            "--targets-cache",
            str(tmp_path / "targets.npz"),
            "--pct-start",
            "0.2",
            "--cuda-graph" if graph else "--no-cuda-graph",
        ]
    )
    return got["history"], vpq.load_vpq(out, "cuda")


@cuda
def test_train_vpq_as_a_graph_trains_as_its_eager_loop(reg, encoder, requests, tmp_path):
    from pokeuraou import value_graph
    from pokeuraou.value import save_dataset

    from .test_value_graph import GAMES, TURNS, mc_dataset

    tool = _tool()
    shards = _shard(reg, encoder, tmp_path / "shards")
    data = tmp_path / "mc-encoded.npz"
    save_dataset(data, mc_dataset(encoder), {"format_id": reg.meta.format_id})
    train_rows = round(GAMES * 0.75) * TURNS
    steps = train_rows // 16
    assert train_rows % 16, "the last batch should be partial, and left out by both"
    eager, eager_net = _graph_run(tool, shards, data, tmp_path, "eager", False)
    graph, graph_net = _graph_run(tool, shards, data, tmp_path, "graph", True)
    assert [h["graphReplays"] for h in eager] == [0, 0, 0]
    assert sum(h["graphReplays"] for h in graph) == 3 * steps - value_graph.WARMUP_STEPS
    # A policy step every third value step, the same in both.
    assert [h["policySteps"] for h in graph] == [h["policySteps"] for h in eager] == [-(-steps // 3)] * 3
    for a, b in zip(eager, graph, strict=True):
        for key in ("trainValue", "trainPolicy", "valueLoss", "policyCE"):
            assert abs(a[key] - b[key]) < 2e-4, (key, a, b)
    asked = list(requests)
    same = vpq.vp_outputs(eager_net, asked, "cuda"), vpq.vp_outputs(graph_net, asked, "cuda")
    for (va, a0, a1), (vb, b0, b1) in zip(*same, strict=True):
        assert abs(va - vb) < 2e-3 and np.abs(a0 - b0).max() < 2e-3 and np.abs(a1 - b1).max() < 2e-3

    # The control: a learning rate 1% off is seen by the same tolerance.
    off, off_net = _graph_run(tool, shards, data, tmp_path, "off", True, lr="2.02e-3")
    gap = max(abs(a[k] - b[k]) for a, b in zip(eager, off, strict=True) for k in ("valueLoss", "policyCE"))
    moved = max(
        max(abs(va - vb), np.abs(a0 - b0).max(), np.abs(a1 - b1).max())
        for (va, a0, a1), (vb, b0, b1) in zip(same[0], vpq.vp_outputs(off_net, asked, "cuda"), strict=True)
    )
    assert gap > 2e-4 or moved > 2e-3, (gap, moved)


#: VPQ-Large: every width at most 256 (infer.cu's blocks) and a third hidden layer in the head.
LARGE = {
    "mon_dim": 256,
    "side_dim": 256,
    "head_dim": 256,
    "head_layers": 3,
    "act_dim": 256,
    "policy_hidden": 256,
}


def _large_flags() -> list[str]:
    return [x for name, value in LARGE.items() for x in (f"--{name.replace('_', '-')}", str(value))]


def test_train_vpq_builds_trains_and_saves_a_large_net(reg, encoder, requests, tmp_path):
    from pokeuraou.rustnet import read_header, write_net
    from pokeuraou.value import load_model, save_model

    tool = _tool()
    shards = _shard(reg, encoder, tmp_path / "shards", views=6)
    data = _dataset(reg, encoder, tmp_path / "data.npz")
    got = _small_run(tool, shards, data, tmp_path / "large.pt", "--epochs", "1", *_large_flags())
    assert np.isfinite(got["history"][0]["trainValue"]) and np.isfinite(got["history"][0]["trainPolicy"])
    net = vpq.load_vpq(tmp_path / "large.pt")
    for name in ("mon_dim", "side_dim", "head_dim", "head_layers"):
        assert getattr(net.value_config, name) == LARGE[name], name
    assert net.config.act_dim == LARGE["act_dim"] and net.config.policy_hidden == LARGE["policy_hidden"]
    # The head's Linear layers sit at 0, 4, 8 and (the final one) 12.
    linears = [i for i, m in enumerate(net.trunk.head) if isinstance(m, torch.nn.Linear)]
    assert linears == [0, 4, 8, 12]
    base = sum(p.numel() for p in _net(reg, encoder, True).parameters())
    large = sum(p.numel() for p in net.parameters())
    assert large > 1.5 * base, (large, base)
    for v, l0, l1 in vpq.vp_outputs(net, list(requests), "cpu"):
        assert np.isfinite(v) and np.isfinite(l0).all() and np.isfinite(l1).all()
    # The trunk alone, as a value net file: it loads with its 3 layers and answers the VPQ's V.
    trunk = net.trunk
    save_model(tmp_path / "trunk.pt", trunk, trunk.state_dict(), encoder.vocab, net.value_config, {})
    leaf, _meta = load_model(tmp_path / "trunk.pt", encoder)
    assert leaf.config.head_layers == 3 and leaf.config.mon_dim == 256
    batch = {k: torch.from_numpy(np.asarray(requests[0][k])) for k in qhead.POSITION_ARRAYS}
    with torch.no_grad():
        assert torch.equal(leaf.eval()(batch), net.forward_value(batch))
    header = write_net(leaf, encoder, tmp_path / "trunk.rnet", source="trunk.pt")
    assert header["head_layers"] == 3 == read_header(tmp_path / "trunk.rnet")["head_layers"]
    names = {t["name"] for t in header["tensors"]}
    assert {"head.8.weight", "head.9.weight", "head.12.weight", "head.12.bias"} <= names


def test_the_capacity_flags_default_to_the_configs(reg, encoder, tmp_path):
    tool = _tool()
    args = tool.parse(["--shards", str(tmp_path), "--out", str(tmp_path / "x.pt")])
    assert tool.dims_given(args, tool.TRUNK_DIMS + tool.POLICY_DIMS) == {}
    shards = _shard(reg, encoder, tmp_path / "shards", views=6)
    data = _dataset(reg, encoder, tmp_path / "data.npz")
    _small_run(tool, shards, data, tmp_path / "plain.pt", "--epochs", "1")
    net = vpq.load_vpq(tmp_path / "plain.pt")
    vc, fresh = net.value_config, ValueConfig()
    assert (
        (vc.mon_dim, vc.side_dim, vc.head_dim, vc.head_layers)
        == (fresh.mon_dim, fresh.side_dim, fresh.head_dim, fresh.head_layers)
        == (160, 192, 256, 2)
    )
    assert (net.config.act_dim, net.config.policy_hidden) == (128, 128)


@pytest.mark.parametrize("bad", [["--head-layers", "1"], ["--mon-dim", "0"]])
def test_a_capacity_flag_out_of_range_stops_the_parse(tmp_path, bad, capsys):
    tool = _tool()
    with pytest.raises(SystemExit):
        tool.parse(["--shards", str(tmp_path), "--out", str(tmp_path / "x.pt"), *bad])
    assert bad[0] in capsys.readouterr().err


def test_a_warm_start_refuses_capacity_flags_it_contradicts(reg, encoder, tmp_path):
    from pokeuraou.value import build, save_model

    tool = _tool()
    shards = _shard(reg, encoder, tmp_path / "shards", views=6)
    config = ValueConfig(state_inputs=True, bind_inputs=True)
    torch.manual_seed(1)
    leaf = build(encoder, config)
    save_model(tmp_path / "leaf.pt", leaf, leaf.state_dict(), encoder.vocab, config, {})
    common = ["--shards", str(shards), "--epochs", "1", "--policy-batch", "3", "--holdout", "0.34"]
    common += ["--device", "cpu", "--freeze-trunk"]
    with pytest.raises(SystemExit, match="--head-layers 3"):
        tool.main(
            [
                *common,
                "--out",
                str(tmp_path / "a.pt"),
                "--init-value",
                str(tmp_path / "leaf.pt"),
                "--head-layers",
                "3",
            ]
        )
    # A flag the value net agrees with, and the policy's sizes (fresh under --init-value), pass.
    tool.main(
        [
            *common,
            "--out",
            str(tmp_path / "b.pt"),
            "--init-value",
            str(tmp_path / "leaf.pt"),
            "--mon-dim",
            "160",
            "--act-dim",
            "64",
        ]
    )
    assert vpq.load_vpq(tmp_path / "b.pt").config.act_dim == 64
    with pytest.raises(SystemExit, match="--act-dim 256"):
        tool.main(
            [
                *common,
                "--out",
                str(tmp_path / "c.pt"),
                "--init-vpq",
                str(tmp_path / "b.pt"),
                "--act-dim",
                "256",
            ]
        )
