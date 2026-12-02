"""Milestone 2A-1: a served VPQ arm answers what torch's `vpq.VPQNet` answers.

A `pokeuraou-engine inference-server` is started with `--vpq-arm`s on VPQ nets of random
weights (`rustnet.write_vpq`), with and without properties, and an ensemble arm of two. Each arm
is asked both ways: as a value arm (`RemoteValue`, the leaf's own road and graphs) and as a
policy arm (`vpq.RemoteVP`, op ``vp_batch``: each position's V and both pools' logits in one
pass). Both are held to torch (`vpq.vp_outputs`, `VPQNet.forward_value`) on the card in float32,
on real positions of the roster and on the same positions fuzzed array by array. Controls: the
other net's answers are far from this one's, and the graph road gives the eager road's bits.

Needs a CUDA card and CUDA 12's DLLs (the `.venv`'s torch has them), so it skips without a
card, with the reason `tools/ci_skip_audit.py` counts as `cuda`.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pokeuraou import engine_client, qhead, qrank, vpq  # noqa: E402
from pokeuraou.damage import register_mega_stones  # noqa: E402
from pokeuraou.encode import Encoded, Encoder  # noqa: E402
from pokeuraou.inference import ARRAYS, RemoteValue  # noqa: E402
from pokeuraou.regulation import regulation_dir  # noqa: E402
from pokeuraou.rustnet import write_vpq  # noqa: E402
from pokeuraou.value import ValueConfig  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graphs need a card (the Rust inference server)"
)

FORMAT_ID = "gen9championsvgc2026regmc"
#: float32 on the card against float32 in torch: the products' order differs, nothing else.
TOLERANCE = 1e-4


def _positions(regulation, count: int):
    from pokeuraou.selfplay import position_from_sets
    from pokeuraou.teams import all_selections, load_roster

    roster = load_roster("rizabanadohido")
    picks = list(all_selections(regulation.meta.team_size, regulation.meta.picked_team_size))
    rng = np.random.default_rng(461)
    out = []
    for index in range(count):
        ours = [roster.sets[i] for i in picks[(7 * index) % len(picks)]]
        theirs = [roster.sets[i] for i in picks[(7 * index + 3) % len(picks)]]
        pos = position_from_sets(regulation, ours, theirs)
        for side in pos.sides:
            for mon in side.pokemon:
                mon.hp = max(1, int(mon.maxhp * rng.uniform(0.2, 1.0)))
        out.append(pos)
    return out


def _net(encoder, reg, properties: bool, seed: int):
    torch.manual_seed(seed)
    table = qhead.move_table(reg, encoder.vocab) if properties else None
    if table is not None and table.shape[0] < encoder.vocab.sizes["move"]:
        table = np.concatenate(
            [table, np.zeros((encoder.vocab.sizes["move"] - table.shape[0], table.shape[1]), np.float32)]
        )
    net = vpq.build_vpq(
        encoder, vpq.VPQConfig(properties=properties), ValueConfig(state_inputs=True, bind_inputs=True), table
    ).eval()
    with torch.no_grad():
        # Layer norms start as the identity and the attention's biases at zero: move them, or a
        # kernel that ignored one would still agree with torch.
        for module in net.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.add_(0.3 * torch.randn_like(module.weight))
                module.bias.add_(0.3 * torch.randn_like(module.bias))
        params = dict(net.named_parameters())
        for name in ("attend.in_proj_bias", "attend.out_proj.bias", "policy_head.2.bias"):
            params[name].add_(0.2 * torch.randn_like(params[name]))
    net.vocab_fingerprint = encoder.vocab.fingerprint()
    return net


class VpServer:
    def __init__(
        self, vpq_arms: dict[str, list[Path]], tmp_path: Path, env: dict[str, str] | None = None
    ) -> None:
        exe = engine_client.binary_path()
        assert exe.exists(), f"{exe} is not built: cd rust && cargo build --release"
        dlls = Path(torch.__file__).parent / "lib"
        command = [
            str(exe),
            "inference-server",
            "--regulation",
            str(regulation_dir() / f"{FORMAT_ID}.json"),
            "--dll-dir",
            str(dlls),
            "--slots",
            "2",
            "--report-every",
            "0",
        ]
        for name, files in vpq_arms.items():
            command += ["--vpq-arm", name, *map(str, files)]
        self.log_path = tmp_path / "server.log"
        self.log = self.log_path.open("w")
        self.process = subprocess.Popen(  # noqa: S603
            command,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            env={**os.environ, **(env or {})},
        )
        self.address = self.process.stdout.readline().strip()
        assert self.address, f"the server did not start; see {self.log_path}"

    def close(self) -> None:
        self.process.terminate()
        self.process.wait(timeout=20)
        self.log.close()


@pytest.fixture(scope="module")
def encoder(reg):
    register_mega_stones(reg)
    return Encoder(reg)


@pytest.fixture(scope="module")
def served(reg, encoder, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rust-vpq")
    nets = {
        "vp": _net(encoder, reg, True, 21),
        "vpn": _net(encoder, reg, False, 22),
        "vp2": _net(encoder, reg, True, 23),
    }
    files = {}
    for name, net in nets.items():
        files[name] = tmp / f"{name}.rnet"
        write_vpq(net, encoder, files[name], source=f"{name}.pt", sha256=name * 8)
    arms = {name: [path] for name, path in files.items()}
    arms["pair"] = [files["vp"], files["vp2"]]
    server = VpServer(arms, tmp)
    yield server, nets, files
    server.close()


@pytest.fixture(scope="module")
def asks(reg, encoder):
    """(position, arrays with features, arrays without) of 16 roster positions."""
    out = []
    for pos in _positions(reg, 16):
        pools = (qhead.legal_pool(reg, pos, 0), qhead.legal_pool(reg, pos, 1))
        out.append((pos, qrank._pool_arrays(reg, encoder, pos, pools, True)))  # noqa: SLF001
    return out


def _arrays_for(arrays: dict, properties: bool) -> dict:
    return arrays if properties else {k: v for k, v in arrays.items() if not k.startswith("feats")}


def _torch_vp(net, arrays: list[dict]) -> list:
    device = torch.device("cuda")
    try:
        return vpq.vp_outputs(net.to(device), arrays, device)
    finally:
        net.cpu()


def _compare(got: list, want: list) -> tuple[float, float, int]:
    """(max, mean |rust - torch| over every V and logit, count)."""
    diffs = []
    for (v, l0, l1), (wv, w0, w1) in zip(got, want, strict=True):
        assert l0.shape == w0.shape and l1.shape == w1.shape
        diffs += [abs(v - wv), *np.abs(l0 - w0), *np.abs(l1 - w1)]
    d = np.asarray(diffs)
    return float(d.max()), float(d.mean()), len(d)


@pytest.mark.parametrize("arm,properties", [("vp", True), ("vpn", False)])
@pytest.mark.parametrize("batch", [1, 16])
def test_a_vp_batch_answers_what_torch_answers(served, encoder, asks, arm, properties, batch):
    server, nets, _ = served
    arrays = [_arrays_for(a, properties) for _pos, a in asks]
    with contextlib.closing(vpq.RemoteVP(server.address, arm, encoder)) as remote:
        assert remote.properties is properties
        got = []
        for lo in range(0, len(arrays), batch):
            got += remote.outputs(arrays[lo : lo + batch])
    want = _torch_vp(nets[arm], arrays)
    worst, mean, count = _compare(got, want)
    spread = float(np.std(np.concatenate([w[1] for w in want])))
    print(
        f"vp {arm} batch {batch}: max |rust - torch| {worst:.3e}, mean {mean:.3e} over {count} numbers "
        f"(logits' sd {spread:.3f})"
    )
    assert spread > 1e-2
    assert worst < TOLERANCE, worst


@pytest.mark.parametrize("arm", ["vp", "vpn"])
def test_the_value_road_of_a_vpq_arm_is_the_trunk(served, encoder, asks, arm):
    """`score` on a VPQ arm is its trunk's value net, and agrees with the vp road's V."""
    server, nets, _ = served
    encoded = encoder.encode_positions([pos for pos, _ in asks])
    with contextlib.closing(RemoteValue(server.address, arm, encoder)) as leaf:
        got = leaf.from_encoded(encoded)
    device = torch.device("cuda")
    net = nets[arm].to(device)
    try:
        with torch.no_grad():
            batch = {name: torch.from_numpy(np.asarray(getattr(encoded, name))).to(device) for name in ARRAYS}
            want = torch.sigmoid(net.forward_value(batch)).double().cpu().numpy()
    finally:
        net.cpu()
    worst = float(np.abs(got - want).max())
    with contextlib.closing(vpq.RemoteVP(server.address, arm, encoder)) as remote:
        vs = np.array([v for v, _l0, _l1 in remote.outputs([_arrays_for(a, arm == "vp") for _p, a in asks])])
    print(f"value road {arm}: max |rust - torch| {worst:.3e}; |score - vp V| {np.abs(got - vs).max():.3e}")
    assert worst < TOLERANCE
    assert np.abs(got - vs).max() < TOLERANCE


def _fuzzed(asks, net, encoder, seed: int) -> list[dict]:
    from .test_rust_inference_server import _fuzz

    out = []
    for index, (_pos, arrays) in enumerate(asks[:8]):
        encoded = Encoded(**{name: arrays[name] for name in ARRAYS}, unknown_volatiles={})
        fuzzed = _fuzz(encoded, net.trunk, encoder, rows=1, seed=seed + index)
        out.append({**arrays, **{name: np.ascontiguousarray(getattr(fuzzed, name)) for name in ARRAYS}})
    return out


@pytest.mark.parametrize("arm,properties", [("vp", True), ("vpn", False)])
def test_a_vp_batch_on_fuzzed_positions(served, encoder, asks, arm, properties):
    server, nets, _ = served
    arrays = [_arrays_for(a, properties) for a in _fuzzed(asks, nets[arm], encoder, 70)]
    with contextlib.closing(vpq.RemoteVP(server.address, arm, encoder)) as remote:
        got = remote.outputs(arrays)
    worst, mean, count = _compare(got, _torch_vp(nets[arm], arrays))
    print(f"vp fuzzed {arm}: max |rust - torch| {worst:.3e}, mean {mean:.3e} over {count} numbers")
    assert worst < TOLERANCE, worst


def test_an_ensemble_arm_averages_v_and_reads_the_first_policy(served, encoder, asks):
    server, nets, _ = served
    arrays = [a for _p, a in asks[:6]]
    with contextlib.closing(vpq.RemoteVP(server.address, "pair", encoder)) as remote:
        got = remote.outputs(arrays)
    first, second = _torch_vp(nets["vp"], arrays), _torch_vp(nets["vp2"], arrays)

    def logit(p: float) -> float:
        return float(np.log(p / (1 - p)))

    for (v, l0, l1), (v1, w0, w1), (v2, _x0, _x1) in zip(got, first, second, strict=True):
        mean = 1.0 / (1.0 + np.exp(-0.5 * (logit(v1) + logit(v2))))
        assert abs(v - mean) < TOLERANCE, (v, mean)
        assert np.abs(l0 - w0).max() < TOLERANCE and np.abs(l1 - w1).max() < TOLERANCE


def test_the_comparison_can_fail(served, encoder, asks):
    """The other net's answers are far from this arm's, and the arm named vp2 is that net."""
    server, nets, _ = served
    arrays = [a for _p, a in asks[:4]]
    with contextlib.closing(vpq.RemoteVP(server.address, "vp", encoder)) as remote:
        got = remote.outputs(arrays)
    other = _torch_vp(nets["vp2"], arrays)
    assert _compare(got, other)[0] > 1e-2
    with contextlib.closing(vpq.RemoteVP(server.address, "vp2", encoder)) as remote:
        assert _compare(remote.outputs(arrays), other)[0] < TOLERANCE


def test_the_graph_road_gives_the_eager_roads_bits(served, encoder, asks, tmp_path):
    """`POKEURAOU_VP_GRAPHS=0` runs the same kernels at the same bucket shapes without graphs."""
    _server, _nets, files = served
    eager = VpServer({"vp": [files["vp"]]}, tmp_path, env={"POKEURAOU_VP_GRAPHS": "0"})
    try:
        arrays = [a for _p, a in asks]
        with contextlib.closing(vpq.RemoteVP(eager.address, "vp", encoder)) as remote:
            slow = remote.outputs(arrays[:5]) + remote.outputs(arrays[5:])
    finally:
        eager.close()
    with contextlib.closing(vpq.RemoteVP(_server.address, "vp", encoder)) as remote:
        fast = remote.outputs(arrays[:5]) + remote.outputs(arrays[5:])
        stats = remote._ask({"op": "vp_stats"})  # noqa: SLF001
    assert stats["graphs"] is True and stats["captured"] > 0, stats
    for (a, b0, b1), (c, d0, d1) in zip(fast, slow, strict=True):
        assert a == c and np.array_equal(b0, d0) and np.array_equal(b1, d1)


def test_describe_vp_and_a_missing_arm(served, encoder):
    server, _nets, _ = served
    host, _, port = server.address.rpartition(":")

    def ask(request: dict) -> dict:
        with socket.create_connection((host, int(port))) as sock:
            file = sock.makefile("rwb")
            file.write((json.dumps(request) + "\n").encode())
            file.flush()
            return json.loads(file.readline())

    about = ask({"op": "describe_vp", "model": "pair"})
    assert about["ok"] and about["files"] == ["vp.pt", "vp2.pt"] and about["members"] == 2
    assert about["fingerprint"] == encoder.vocab.fingerprint() and about["properties"] is True
    assert ask({"op": "describe_vp", "model": "vpn"})["properties"] is False
    missing = ask({"op": "vp_batch", "model": "nope", "shm": "x", "items": []})
    assert missing["ok"] is False and "no VPQ arm" in missing["error"]
    assert "vp" in ask({"op": "ping"})["models"]
