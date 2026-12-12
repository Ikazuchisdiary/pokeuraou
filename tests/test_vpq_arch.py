"""Offline-only trunk experiments: Candidate A (`ValueConfig.trunk_blocks`, a pre-LN Transformer
trunk over the eight Pokemon tokens) and Candidate B (`ValueConfig.pairwise_relation`, a field
FiLM and a pairwise own x foe relation layer), in the value net and the VPQ.

Checked on real positions with random weights, beside the baseline: the side swap negates the
value logit exactly (to float32 rounding) and swaps the token rows and the two policies, with
partly empty sides; a slot whose mask is 0 changes nothing whatever its features; every new
parameter gets a gradient on the first step from scratch; files round-trip and a default net's
file carries none of the new keys; `rustnet` refuses both; and `tools/train_vpq.py` trains each
from scratch, the run without the flags being the run with them at their defaults, bit for bit.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pokeuraou import qhead, qrank, rustnet, vpq  # noqa: E402
from pokeuraou.damage import register_mega_stones  # noqa: E402
from pokeuraou.encode import Encoder  # noqa: E402
from pokeuraou.value import EXPERIMENTAL_DEFAULTS, ValueConfig, build, load_model, save_model  # noqa: E402

from .test_vpq import _dataset, _positions, _shard, _small_run, _tool  # noqa: E402

BASE = {"state_inputs": True, "bind_inputs": True}
ARCHS = {
    "baseline": {},
    "A": {"trunk_blocks": 2},
    "B": {"pairwise_relation": True},
    "AB": {"trunk_blocks": 1, "pairwise_relation": True, "pairwise_dim": 32},
}
#: The new modules' parameter names (value net) per architecture.
NEW = ("trunk_blocks.", "field_film.", "pairwise.")


@pytest.fixture(scope="module")
def encoder(reg):  # noqa: ANN001
    register_mega_stones(reg)
    return Encoder(reg)


def _value_config(arch: str) -> ValueConfig:
    return ValueConfig(**BASE, **ARCHS[arch])


def _shake(net) -> None:  # noqa: ANN001
    """Random LayerNorm affines and visible new layers, so the checks can fail."""
    with torch.no_grad():
        for module in net.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.add_(0.3 * torch.randn_like(module.weight))
                module.bias.add_(0.3 * torch.randn_like(module.bias))
        for name, p in net.named_parameters():
            if any(k in name for k in NEW):
                p.add_(0.2 * torch.randn_like(p))


def _value_net(encoder, arch: str, seed: int = 3):  # noqa: ANN001
    torch.manual_seed(seed)
    net = build(encoder, _value_config(arch)).eval()
    _shake(net)
    return net


def _vpq_net(encoder, arch: str, seed: int = 3, attend: bool | None = None):  # noqa: ANN001
    torch.manual_seed(seed)
    vc = _value_config(arch)
    if attend is None:
        attend = vc.trunk_blocks == 0
    net = vpq.build_vpq(encoder, vpq.VPQConfig(properties=False, attend=attend), vc).eval()
    _shake(net)
    with torch.no_grad():
        for p in net.policy_head.parameters():
            p.mul_(4.0)
    return net


@pytest.fixture(scope="module")
def plain_requests(reg, encoder):  # noqa: ANN001
    out = []
    for pos in _positions(reg, 5):
        pools = (qhead.legal_pool(reg, pos, 0), qhead.legal_pool(reg, pos, 1))
        out.append(qrank._pool_arrays(reg, encoder, pos, pools, False))  # noqa: SLF001
    return out


#: Per request: the slots whose mask is 0, per side (2 vs 3, 4 vs 4, 3 vs 2, 4 vs 3, 2 vs 2).
ABSENT = [((2, 3), (3,)), ((), ()), ((3,), (2, 3)), ((), (2,)), ((2, 3), (2, 3))]


def _refers(acts: np.ndarray, own: tuple, foe: tuple) -> np.ndarray:
    """Which actions (N, 2, 7) read one of the absent rows of their own side or of the foe's."""
    actor, tkind, trow, switch = acts[..., 1], acts[..., 4], acts[..., 5], acts[..., 6]
    hit = np.isin(actor, own) | np.isin(switch, own)
    hit |= (tkind == qhead.TARGET_ALLY) & np.isin(trow, own)
    hit |= (tkind == qhead.TARGET_FOE) & np.isin(trow, foe)
    return hit.any(axis=1)


@pytest.fixture(scope="module")
def masked_requests(plain_requests):  # noqa: ANN001
    """The requests with some slots absent, and the actions that read them dropped."""
    out = []
    for r, (gone0, gone1) in zip(plain_requests, ABSENT, strict=True):
        one = {k: v.copy() for k, v in r.items()}
        one["mask"][0, 0, list(gone0)] = 0.0
        one["mask"][0, 1, list(gone1)] = 0.0
        one["acts0"] = one["acts0"][~_refers(one["acts0"], gone0, gone1)]
        one["acts1"] = one["acts1"][~_refers(one["acts1"], gone1, gone0)]
        assert len(one["acts0"]) and len(one["acts1"])
        out.append(one)
    return out


def _batch(requests) -> dict:  # noqa: ANN001
    return {k: torch.from_numpy(np.concatenate([r[k] for r in requests])) for k in qhead.POSITION_ARRAYS}


def _swapped(batch: dict) -> dict:
    return {k: (v if k == "field" else v.flip(1)) for k, v in batch.items()}


def _mirrored(arrays: dict) -> dict:
    out = {
        k: (v if k == "field" else np.ascontiguousarray(v[:, ::-1]))
        for k, v in arrays.items()
        if k in qhead.POSITION_ARRAYS
    }
    out["acts0"], out["acts1"] = arrays["acts1"], arrays["acts0"]
    return out


# --------------------------------------------------------------------------------------
# symmetry


@pytest.mark.parametrize("arch", list(ARCHS))
def test_the_side_swap_negates_the_value_and_swaps_the_tokens(encoder, masked_requests, arch):
    net = _value_net(encoder, arch)
    batch = _batch(masked_requests)
    with torch.no_grad():
        v = net(batch)
        vs = net(_swapped(batch))
        _sides, mon = net._sides_and_mons(batch)  # noqa: SLF001
        _sides_s, mon_s = net._sides_and_mons(_swapped(batch))  # noqa: SLF001
    assert float(v.abs().max()) > 1e-2  # the logits say something, so the check can fail
    assert float((v + vs).abs().max()) < 1e-5
    present = batch["mask"].unsqueeze(-1)
    # The present tokens swap with the sides (absent ones are never read), to float32
    # rounding relative to the tokens' size.
    scale = max(1.0, float(mon.abs().max()))
    assert float(((mon_s.flip(1) - mon) * present).abs().max()) < 1e-5 * scale
    if arch != "baseline":
        # The control that can fail: the new layers move the answer.
        quiet = _value_net(encoder, arch)
        with torch.no_grad():
            for name, p in quiet.named_parameters():
                if name.endswith(
                    ("attn.out.weight", "ffn_out.weight", "pairwise.out.weight", "field_film.proj.weight")
                ):
                    p.zero_()
            assert float((quiet(batch) - v).abs().max()) > 1e-3


@pytest.mark.parametrize("arch", ["baseline", "A", "B", "AB"])
def test_the_mirror_swaps_the_two_policies(encoder, masked_requests, arch):
    net = _vpq_net(encoder, arch)
    assert net.config.attend is (arch in ("baseline", "B"))
    here = vpq.vp_outputs(net, masked_requests, "cpu")
    there = vpq.vp_outputs(net, [_mirrored(r) for r in masked_requests], "cpu")
    worst = 0.0
    for (v, l0, l1), (vm, m0, m1) in zip(here, there, strict=True):
        assert abs(v + vm - 1.0) < 1e-6
        worst = max(worst, float(np.abs(m0 - l1).max()), float(np.abs(m1 - l0).max()))
        assert np.std(l0) > 1e-2
    assert worst < 1e-5, worst


# --------------------------------------------------------------------------------------
# masks


def _scrambled(requests) -> list[dict]:  # noqa: ANN001
    """Each request with every absent slot's ids and numbers replaced by another Pokemon's
    (the next request's, at the mirrored side and slot), so every id stays a valid one."""
    out = []
    for n, r in enumerate(requests):
        donor = requests[(n + 1) % len(requests)]
        one = {k: v.copy() for k, v in r.items()}
        gone = one["mask"][0] == 0  # (2, M)
        for name in ("species", "ability", "item", "moves", "mon"):
            one[name][0][gone] = donor[name][0][::-1, ::-1][gone]
        assert any(not np.array_equal(one[k], r[k]) for k in ("species", "mon")) or not gone.any()
        out.append(one)
    return out


@pytest.mark.parametrize("arch", list(ARCHS))
def test_an_absent_slot_changes_nothing(encoder, masked_requests, arch):
    net = _vpq_net(encoder, arch)
    scrambled = _scrambled(masked_requests)
    for (a, b0, b1), (c, d0, d1) in zip(
        vpq.vp_outputs(net, masked_requests, "cpu"), vpq.vp_outputs(net, scrambled, "cpu"), strict=True
    ):
        assert abs(a - c) < 1e-6 and np.abs(b0 - d0).max() < 1e-6 and np.abs(b1 - d1).max() < 1e-6
    # The control that can fail: the same scramble on present slots moves the answers.
    present = [{**r, "mask": np.ones_like(r["mask"])} for r in masked_requests]
    moved = [{**s, "mask": np.ones_like(s["mask"])} for s in scrambled]
    got = vpq.vp_outputs(net, present, "cpu")
    other = vpq.vp_outputs(net, moved, "cpu")
    assert max(abs(x[0] - y[0]) for x, y in zip(got, other, strict=True)) > 1e-4


# --------------------------------------------------------------------------------------
# sizes and gradients


def _count(module) -> int:  # noqa: ANN001
    return sum(p.numel() for p in module.parameters())


def test_the_parameter_counts(encoder):
    d, f, p = 160, 320, 64
    field = build(encoder, _value_config("baseline")).in_widths["field"]
    block = (2 * d) + (d * 3 * d + 3 * d) + (2 * d) + (d * d + d) + (2 * d) + (d * f + f) + (f * d + d)
    film = field * 2 * d + 2 * d
    pair = (2 * d) + (3 * d * p + p) + (p * p + p) + (2 * p * d + d)
    value = {arch: _count(build(encoder, _value_config(arch))) for arch in ("baseline", "A", "B")}
    assert value["A"] - value["baseline"] == 2 * block
    assert value["B"] - value["baseline"] == film + pair
    nets = {
        arch: vpq.build_vpq(encoder, vpq.VPQConfig(properties=False, attend=arch != "A"), _value_config(arch))
        for arch in ("baseline", "A", "B")
    }
    counts = {arch: _count(net) for arch, net in nets.items()}
    attend = (4 * d * d + 4 * d) + 2 * d  # nn.MultiheadAttention (in + out projections) + its norm
    assert counts["A"] - counts["baseline"] == 2 * block - attend
    assert counts["B"] - counts["baseline"] == film + pair
    print(f"value params {value}; vpq params (no properties) {counts}")


@pytest.mark.parametrize("arch", ["A", "B", "AB"])
def test_one_step_from_scratch_moves_every_new_parameter(encoder, masked_requests, arch):
    torch.manual_seed(0)
    vc = _value_config(arch)
    net = vpq.build_vpq(encoder, vpq.VPQConfig(properties=False, attend=vc.trunk_blocks == 0), vc).train()
    batch = _batch(masked_requests)
    n0 = max(len(r["acts0"]) for r in masked_requests)
    n1 = max(len(r["acts1"]) for r in masked_requests)
    acts0 = torch.from_numpy(vpq._padded(masked_requests, "acts0", np.int64))  # noqa: SLF001
    acts1 = torch.from_numpy(vpq._padded(masked_requests, "acts1", np.int64))  # noqa: SLF001
    assert acts0.shape[1] == n0 and acts1.shape[1] == n1
    v, p0, p1 = net.forward_vp(batch, acts0, acts1)
    target = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])
    loss = torch.nn.functional.binary_cross_entropy_with_logits(v, target)
    loss = (
        loss
        + torch.logsumexp(p0, -1).mean()
        - p0[:, 0].mean()
        + torch.logsumexp(p1, -1).mean()
        - p1[:, 0].mean()
    )
    loss.backward()
    new = {n: p for n, p in net.named_parameters() if any(f"trunk.{k}" in n for k in NEW)}
    assert new
    dead = [n for n, p in new.items() if p.grad is None or float(p.grad.abs().max()) == 0.0]
    assert not dead, dead
    before = {n: p.detach().clone() for n, p in new.items()}
    torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.0).step()
    still = [n for n, p in new.items() if torch.equal(p, before[n])]
    assert not still, still


# --------------------------------------------------------------------------------------
# files


@pytest.mark.parametrize("arch", list(ARCHS))
def test_a_vpq_file_reads_back_and_a_legacy_one_loads(encoder, masked_requests, arch, tmp_path):
    net = _vpq_net(encoder, arch)
    path = tmp_path / "v.pt"
    vpq.save_vpq(path, net, encoder)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    stored = blob["value_config"]
    for key, value in ARCHS[arch].items():
        assert stored[key] == value
    if arch == "baseline":
        # A file from before the fields existed (no such keys) loads as the same net.
        for key in EXPERIMENTAL_DEFAULTS:
            del blob["value_config"][key]
        torch.save(blob, tmp_path / "legacy.pt")
        legacy = vpq.load_vpq(tmp_path / "legacy.pt", encoder=encoder)
        for (a, b0, b1), (c, d0, d1) in zip(
            vpq.vp_outputs(net, masked_requests, "cpu"),
            vpq.vp_outputs(legacy, masked_requests, "cpu"),
            strict=True,
        ):
            assert a == c and np.array_equal(b0, d0) and np.array_equal(b1, d1)
    back = vpq.load_vpq(path, encoder=encoder)
    assert back.config.attend is net.config.attend
    for (a, b0, b1), (c, d0, d1) in zip(
        vpq.vp_outputs(net, masked_requests, "cpu"), vpq.vp_outputs(back, masked_requests, "cpu"), strict=True
    ):
        assert a == c and np.array_equal(b0, d0) and np.array_equal(b1, d1)


@pytest.mark.parametrize("arch", list(ARCHS))
def test_a_value_file_reads_back(encoder, masked_requests, arch, tmp_path):
    net = _value_net(encoder, arch)
    config = _value_config(arch)
    path = tmp_path / "leaf.pt"
    save_model(path, net, net.state_dict(), encoder.vocab, config, {})
    blob = torch.load(path, map_location="cpu", weights_only=False)
    assert set(ARCHS[arch]) <= set(blob["config"])
    if arch == "baseline":
        assert not {
            "trunk_blocks",
            "trunk_heads",
            "trunk_ffn_mult",
            "pairwise_relation",
            "pairwise_dim",
        } & set(blob["config"])
    back, _meta = load_model(path, encoder)
    batch = _batch(masked_requests)
    with torch.no_grad():
        assert torch.equal(back(batch), net(batch))


def test_a_legacy_config_without_the_keys_loads_as_the_baseline(encoder):
    legacy = {
        k: v for k, v in vars_of(ValueConfig(**BASE)).items() if not k.startswith(("trunk_", "pairwise_"))
    }
    config = ValueConfig(**legacy)
    assert config.trunk_blocks == 0 and config.pairwise_relation is False
    names = {n for n, _p in build(encoder, config).named_parameters()}
    assert not any(n.startswith(NEW) for n in names)


def vars_of(config: ValueConfig) -> dict:
    from dataclasses import asdict

    return asdict(config)


@pytest.mark.parametrize("arch", ["A", "B"])
def test_rustnet_refuses_the_offline_only_trunks(reg, encoder, arch, tmp_path):
    value = _value_net(encoder, arch)
    with pytest.raises(ValueError, match="offline-only"):
        rustnet.write_net(value, encoder, tmp_path / "v.rnet", source="v.pt")
    for attend in (True, False):
        net = _vpq_net(encoder, arch, attend=attend)
        with pytest.raises(ValueError, match="offline-only"):
            rustnet.write_vpq(net, encoder, tmp_path / "p.rnet", source="p.pt")
    assert not (tmp_path / "v.rnet").exists() and not (tmp_path / "p.rnet").exists()


# --------------------------------------------------------------------------------------
# the training tool


@pytest.fixture(scope="module")
def tiny(reg, encoder, tmp_path_factory):  # noqa: ANN001
    where = tmp_path_factory.mktemp("arch")
    return _shard(reg, encoder, where / "shards"), _dataset(reg, encoder, where / "data.npz")


def _weights(path) -> dict:  # noqa: ANN001
    return torch.load(path, map_location="cpu", weights_only=False)["state"]


def test_train_vpq_without_the_flags_is_the_run_at_their_defaults(tiny, tmp_path):
    tool = _tool()
    shards, data = tiny
    _small_run(tool, shards, data, tmp_path / "plain.pt")
    _small_run(
        tool,
        shards,
        data,
        tmp_path / "flags.pt",
        "--trunk-blocks",
        "0",
        "--trunk-heads",
        "4",
        "--trunk-ffn-mult",
        "2.0",
        "--pairwise-dim",
        "64",
        "--policy-attend",
    )
    plain, flags = _weights(tmp_path / "plain.pt"), _weights(tmp_path / "flags.pt")
    assert plain.keys() == flags.keys()
    for name, tensor in plain.items():
        assert torch.equal(tensor, flags[name]), name
    blob = torch.load(tmp_path / "plain.pt", map_location="cpu", weights_only=False)
    assert blob["value_config"]["trunk_blocks"] == 0 and blob["value_config"]["pairwise_relation"] is False
    assert blob["config"]["attend"] is True


@pytest.mark.parametrize(
    ("extra", "blocks", "pairwise", "attend"),
    [
        (("--trunk-blocks", "2"), 2, False, False),
        (("--trunk-blocks", "1", "--policy-attend"), 1, False, True),
        (("--pairwise-relation", "--pairwise-dim", "16"), 0, True, True),
    ],
)
def test_train_vpq_trains_each_candidate_from_scratch(tiny, tmp_path, extra, blocks, pairwise, attend):
    tool = _tool()
    shards, data = tiny
    out = tmp_path / "cand.pt"
    got = _small_run(tool, shards, data, out, *extra)
    history = got["history"]
    assert all(np.isfinite(h["trainValue"]) and np.isfinite(h["trainPolicy"]) for h in history)
    net = vpq.load_vpq(out)
    assert net.value_config.trunk_blocks == blocks
    assert net.value_config.pairwise_relation is pairwise
    assert net.config.attend is attend
    assert hasattr(net, "attend") is attend
    names = [n for n in net.state_dict() if any(f"trunk.{k}" in n for k in NEW)]
    assert names


def test_train_vpq_refuses_a_candidate_flag_a_warm_start_contradicts(tiny, tmp_path):
    tool = _tool()
    shards, data = tiny
    _small_run(tool, shards, data, tmp_path / "plain.pt")
    with pytest.raises(SystemExit, match="trunk-blocks"):
        _small_run(
            tool,
            shards,
            data,
            tmp_path / "warm.pt",
            "--init-vpq",
            str(tmp_path / "plain.pt"),
            "--trunk-blocks",
            "2",
        )


@pytest.mark.parametrize(
    "bad",
    [
        ["--trunk-blocks", "-1"],
        ["--trunk-heads", "0"],
        ["--trunk-heads", "7"],
        ["--trunk-ffn-mult", "0"],
        ["--pairwise-dim", "0"],
    ],
)
def test_a_candidate_flag_out_of_range_stops_the_parse(tmp_path, bad, capsys):
    tool = _tool()
    with pytest.raises(SystemExit):
        tool.parse(["--shards", str(tmp_path), "--out", str(tmp_path / "x.pt"), *bad])
    assert "error" in capsys.readouterr().err
