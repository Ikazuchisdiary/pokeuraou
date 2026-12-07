"""Milestone 2A-1: a served VPQ arm answers what torch's `vpq.VPQNet` answers.

A `pokeuraou-engine inference-server` is started with `--vpq-arm`s on VPQ nets of random
weights (`rustnet.write_vpq`), with and without properties, and an ensemble arm of two (V and
every policy logit the members' mean). Each arm
is asked both ways: as a value arm (`RemoteValue`, the leaf's own road and graphs) and as a
policy arm (`vpq.RemoteVP`, op ``vp_batch``: each position's V and both pools' logits in one
pass). Both are held to torch (`vpq.vp_outputs`, `VPQNet.forward_value`) on the card in float32,
on real positions of the roster and on the same positions fuzzed array by array. Controls: the
other net's answers are far from this one's, and the graph road gives the eager road's bits.

VPQ-Large (every width 256, a value head of 3 hidden layers) is held to torch the same way, on
its vp road, its value road, an ensemble of two and its trunk alone saved as a value net and
served as a value arm. Controls: the same file with a header that says 2 layers answers far
from torch (the third layer is read), and a 2-layer file whose header has no ``head_layers``
(written before the field) gives the bits of the one that says 2.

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
#: VPQ-Large's sizes (VPQ-Base is VPQConfig's and ValueConfig's defaults).
LARGE = {
    "mon_dim": 256,
    "side_dim": 256,
    "head_dim": 256,
    "head_layers": 3,
    "act_dim": 256,
    "policy_hidden": 256,
}
POLICY_DIMS = ("act_dim", "policy_hidden")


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


def _net(encoder, reg, properties: bool, seed: int, large: bool = False):
    torch.manual_seed(seed)
    table = qhead.move_table(reg, encoder.vocab) if properties else None
    if table is not None and table.shape[0] < encoder.vocab.sizes["move"]:
        table = np.concatenate(
            [table, np.zeros((encoder.vocab.sizes["move"] - table.shape[0], table.shape[1]), np.float32)]
        )
    sizes = LARGE if large else {}
    config = vpq.VPQConfig(properties=properties, **{k: sizes[k] for k in sizes if k in POLICY_DIMS})
    trunk = ValueConfig(
        state_inputs=True, bind_inputs=True, **{k: sizes[k] for k in sizes if k not in POLICY_DIMS}
    )
    net = vpq.build_vpq(encoder, config, trunk, table).eval()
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
        self,
        vpq_arms: dict[str, list[Path]],
        tmp_path: Path,
        env: dict[str, str] | None = None,
        arms: dict[str, list[Path]] | None = None,
        regulation: str = FORMAT_ID,
    ) -> None:
        exe = engine_client.binary_path()
        assert exe.exists(), f"{exe} is not built: cd rust && cargo build --release"
        dlls = Path(torch.__file__).parent / "lib"
        command = [
            str(exe),
            "inference-server",
            "--regulation",
            str(regulation_dir() / f"{regulation}.json"),
            "--dll-dir",
            str(dlls),
            "--slots",
            "2",
            "--report-every",
            "0",
        ]
        for name, files in vpq_arms.items():
            command += ["--vpq-arm", name, *map(str, files)]
        for name, files in (arms or {}).items():
            command += ["--arm", name, *map(str, files)]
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


def _logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def _ensemble_gaps(got: list, first: list, second: list) -> tuple[float, float, float]:
    """(max |rust - torch's ensemble| over V and logits, max |logits - first's|, max |first's
    logits - second's|): the ensemble is the sigmoid of the mean value logit and the mean of the
    members' policy logits."""
    worst = from_first = members_apart = 0.0
    for (v, l0, l1), (v1, a0, a1), (v2, b0, b1) in zip(got, first, second, strict=True):
        mean = 1.0 / (1.0 + np.exp(-0.5 * (_logit(v1) + _logit(v2))))
        p0, p1 = 0.5 * (a0 + b0), 0.5 * (a1 + b1)
        worst = max(worst, abs(v - mean), float(np.abs(l0 - p0).max()), float(np.abs(l1 - p1).max()))
        from_first = max(from_first, float(np.abs(l0 - a0).max()), float(np.abs(l1 - a1).max()))
        members_apart = max(members_apart, float(np.abs(a0 - b0).max()), float(np.abs(a1 - b1).max()))
    return worst, from_first, members_apart


def test_an_ensemble_arm_averages_v_and_the_policy(served, encoder, asks):
    """V is the sigmoid of the members' mean value logit, each logit the members' mean logit.
    Control: the members' logits lie far apart, so the first member's alone would fail."""
    server, nets, _ = served
    arrays = [a for _p, a in asks[:6]]
    with contextlib.closing(vpq.RemoteVP(server.address, "pair", encoder)) as remote:
        got = remote.outputs(arrays)
    first, second = _torch_vp(nets["vp"], arrays), _torch_vp(nets["vp2"], arrays)
    worst, from_first, apart = _ensemble_gaps(got, first, second)
    print(f"vp ensemble of 2: max |rust - torch mean| {worst:.3e}; |rust - first| {from_first:.3e}; "
          f"members apart {apart:.3e}")
    assert worst < TOLERANCE, worst
    assert apart > 1e-1 and from_first > 1e-2, (apart, from_first)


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


def _ask(address: str, request: dict) -> dict:
    host, _, port = address.rpartition(":")
    with socket.create_connection((host, int(port))) as sock:
        file = sock.makefile("rwb")
        file.write((json.dumps(request) + "\n").encode())
        file.flush()
        return json.loads(file.readline())


def _rows_of(encoded: Encoded, rows: int) -> Encoded:
    """`rows` rows of an encoded batch, its rows repeated in order."""
    reps = -(-rows // len(encoded.species))
    return Encoded(
        **{
            name: np.ascontiguousarray(np.concatenate([getattr(encoded, name)] * reps)[:rows])
            for name in ARRAYS
        },
        unknown_volatiles={},
    )


#: Value batches across the fork-join rule (`infer_gpu::ForkJoin`): under 128 rows the auto road
#: runs a 2-net arm's members one after another, from 128 to 1,024 at once, past it one after
#: another again, and 4,100 is cut at the 4,096-row graph.
FORK_ROWS = (1, 16, 64, 130, 300, 1024, 1100, 4100)


def test_fork_join_gives_the_serial_roads_bits(served, encoder, asks, tmp_path):
    """IKA-FJ: an ensemble's members at once (`POKEURAOU_FORK_JOIN=1`, and the default `auto`)
    give the bits of the members one after another (`0`, the road before fork-join), on the value
    road at every bucket class and on the VP road. Control: the arm's first member alone is far
    from the pair, so a road that dropped a member would show."""
    server, _nets, files = served
    encoded = encoder.encode_positions([pos for pos, _ in asks])
    arrays = [a for _p, a in asks]

    def answers(address: str) -> tuple[list[np.ndarray], list]:
        with contextlib.closing(RemoteValue(address, "pair", encoder)) as leaf:
            values = [leaf.from_encoded(_rows_of(encoded, rows)) for rows in FORK_ROWS]
        with contextlib.closing(vpq.RemoteVP(address, "pair", encoder)) as remote:
            vp = remote.outputs(arrays[:1]) + remote.outputs(arrays) + remote.outputs(arrays[3:9])
        return values, vp

    roads = {}
    for mode in ("0", "1"):
        (tmp_path / mode).mkdir()
        other = VpServer(
            {"pair": [files["vp"], files["vp2"]]}, tmp_path / mode, env={"POKEURAOU_FORK_JOIN": mode}
        )
        try:
            roads[mode] = answers(other.address)
            assert _ask(other.address, {"op": "stats"})["forkJoin"] == ("off" if mode == "0" else "on")
        finally:
            other.close()
    roads["auto"] = answers(server.address)
    assert _ask(server.address, {"op": "stats"})["forkJoin"] == "auto"
    serial_values, serial_vp = roads["0"]
    for mode in ("1", "auto"):
        values, vp = roads[mode]
        for rows, got, want in zip(FORK_ROWS, values, serial_values, strict=True):
            same = np.array_equal(got.view(np.uint64), want.view(np.uint64))
            assert got.shape == (rows,) and same, (mode, rows)
        for (a, b0, b1), (c, d0, d1) in zip(vp, serial_vp, strict=True):
            assert np.float64(a).view(np.uint64) == np.float64(c).view(np.uint64), mode
            assert np.array_equal(
                np.asarray(b0, np.float64).view(np.uint64), np.asarray(d0, np.float64).view(np.uint64)
            ), mode
            assert np.array_equal(
                np.asarray(b1, np.float64).view(np.uint64), np.asarray(d1, np.float64).view(np.uint64)
            ), mode
    with contextlib.closing(RemoteValue(server.address, "vp", encoder)) as leaf:
        alone = leaf.from_encoded(_rows_of(encoded, 300))
    assert np.abs(alone - serial_values[FORK_ROWS.index(300)]).max() > 1e-3


def _trunk_rnet(net, encoder, tmp: Path, name: str) -> Path:
    """A VPQ net's trunk saved as a value net and exported as one (what a `-value.pt` is)."""
    from pokeuraou.rustnet import write_net
    from pokeuraou.value import load_model, save_model

    trunk = net.trunk
    save_model(tmp / f"{name}.pt", trunk, trunk.state_dict(), encoder.vocab, net.value_config, {})
    leaf, _meta = load_model(tmp / f"{name}.pt", encoder)
    write_net(leaf.eval(), encoder, tmp / f"{name}.rnet", source=f"{name}.pt")
    return tmp / f"{name}.rnet"


def test_a_value_arm_of_a_vpq_arms_trunks_rides_its_graphs(served, encoder, asks, tmp_path):
    """IKA-FJ: a value arm whose files are a VPQ arm's trunks bit for bit (in order) is scored on
    that arm's graphs: `describe` names its own files and says whose graphs it rides, and it
    answers the VPQ arm's value road bit for bit. Controls: another net's trunk, and the pair's
    trunks in the other order, get roads of their own."""
    _server, nets, files = served
    one = _trunk_rnet(nets["vp"], encoder, tmp_path, "vp-value")
    two = _trunk_rnet(nets["vp2"], encoder, tmp_path, "vp2-value")
    other = _trunk_rnet(nets["vpn"], encoder, tmp_path, "vpn-value")
    server = VpServer(
        {"vp": [files["vp"]], "pair": [files["vp"], files["vp2"]]},
        tmp_path,
        arms={"value": [one], "pvalue": [one, two], "swapped": [two, one], "other": [other]},
    )
    try:
        about = _ask(server.address, {"op": "describe"})
        assert about["shared"] == {"value": "vp", "pvalue": "pair"}, about
        assert about["arms"]["value"] == ["vp-value.pt"]
        assert about["arms"]["pvalue"] == ["vp-value.pt", "vp2-value.pt"]
        # vp, pair, swapped and other: four roads for six value arms.
        assert _ask(server.address, {"op": "stats"})["roads"] == 4
        encoded = encoder.encode_positions([pos for pos, _ in asks])
        got = {}
        for arm in ("vp", "value", "pair", "pvalue", "swapped", "other"):
            with contextlib.closing(RemoteValue(server.address, arm, encoder)) as leaf:
                got[arm] = leaf.from_encoded(_rows_of(encoded, 200))
        assert np.array_equal(got["value"], got["vp"]) and np.array_equal(got["pvalue"], got["pair"])
        assert np.abs(got["other"] - got["vp"]).max() > 1e-3
        # Two members in either order: the same mean within float32, its own graphs all the same.
        assert np.abs(got["swapped"] - got["pair"]).max() < TOLERANCE
        stats = _ask(server.address, {"op": "stats"})
        assert stats["arms"]["value"]["requests"] == 1 and stats["arms"]["value"]["rows"] == 200
        assert stats["arms"]["vp"]["requests"] == 1 and stats["requests"] == 6
    finally:
        server.close()


def test_the_pools_take_their_own_sizes(served, tmp_path):
    """IKA-FJ: --vp-slots and --q-slots size the VP and Q pools apart from --slots; out of range
    stops the server."""
    from pokeuraou.regulation import regulation_dir

    _server, _nets, files = served
    exe = engine_client.binary_path()
    dlls = Path(torch.__file__).parent / "lib"
    base = [str(exe), "inference-server", "--regulation", str(regulation_dir() / f"{FORMAT_ID}.json"),
            "--dll-dir", str(dlls), "--report-every", "0",
            "--vpq-arm", "pair", str(files["vp"]), str(files["vp2"])]
    process = subprocess.Popen([*base, "--slots", "3", "--vp-slots", "2"],  # noqa: S603
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        address = process.stdout.readline().strip()
        stats = _ask(address, {"op": "stats"})
        assert (stats["slots"], stats["vpSlots"], stats["qSlots"]) == (3, 2, 0), stats
    finally:
        process.terminate()
        process.wait(timeout=20)
    refused = subprocess.run(  # noqa: S603
        [*base, "--slots", "17"], capture_output=True, text=True, timeout=120, check=False
    )
    assert refused.returncode == 2 and "--slots takes 1 to 16" in refused.stderr


# ---------------------------------------------------------------------------------------
# VPQ-Large: a value head of 3 hidden layers


def _patched_header(path: Path, out: Path, old: bytes, new: bytes) -> Path:
    """`path` with `old` replaced by `new` (of the same length) in its header, once."""
    blob = path.read_bytes()
    assert len(old) == len(new) and blob.count(old) == 1, old
    out.write_bytes(blob.replace(old, new))
    return out


@pytest.fixture(scope="module")
def large_served(reg, encoder, tmp_path_factory):
    from pokeuraou.rustnet import read_header, write_net
    from pokeuraou.value import load_model, save_model

    tmp = tmp_path_factory.mktemp("rust-vpq-large")
    nets = {
        "large": _net(encoder, reg, True, 31, large=True),
        "large2": _net(encoder, reg, True, 32, large=True),
    }
    files = {}
    for name, net in nets.items():
        files[name] = tmp / f"{name}.rnet"
        write_vpq(net, encoder, files[name], source=f"{name}.pt", sha256=name * 8)
    assert read_header(files["large"])["head_layers"] == 3
    # The trunk alone, through the value net's own file and reader, as a value arm.
    trunk = nets["large"].trunk
    save_model(tmp / "trunk.pt", trunk, trunk.state_dict(), encoder.vocab, nets["large"].value_config, {})
    leaf, _meta = load_model(tmp / "trunk.pt", encoder)
    leaf.eval()
    assert leaf.config.head_layers == 3
    write_net(leaf, encoder, tmp / "trunk.rnet", source="trunk.pt")
    # Controls: the large file told it has 2 layers; a 2-layer file with and without the field.
    files["told2"] = _patched_header(
        files["large"], tmp / "told2.rnet", b'"head_layers": 3', b'"head_layers": 2'
    )
    base = _net(encoder, reg, True, 21)
    write_vpq(base, encoder, tmp / "base.rnet", source="base.pt", sha256="b" * 8)
    files["base"] = tmp / "base.rnet"
    blank = b" " * len(b'"head_layers": 2, ')
    files["old"] = _patched_header(files["base"], tmp / "old.rnet", b'"head_layers": 2, ', blank)
    assert "head_layers" not in read_header(files["old"])
    arms = {name: [files[name]] for name in ("large", "large2", "told2", "base", "old")}
    arms["lpair"] = [files["large"], files["large2"]]
    server = VpServer(arms, tmp, arms={"trunk": [tmp / "trunk.rnet"]})
    yield server, {**nets, "trunk": leaf, "base": base}, files
    server.close()


@pytest.mark.parametrize("batch", [1, 16])
def test_a_large_vp_batch_answers_what_torch_answers(large_served, encoder, asks, batch):
    server, nets, _ = large_served
    arrays = [a for _pos, a in asks]
    with contextlib.closing(vpq.RemoteVP(server.address, "large", encoder)) as remote:
        got = []
        for lo in range(0, len(arrays), batch):
            got += remote.outputs(arrays[lo : lo + batch])
    want = _torch_vp(nets["large"], arrays)
    worst, mean, count = _compare(got, want)
    spread = float(np.std([w[0] for w in want]))
    print(f"vp large batch {batch}: max |rust - torch| {worst:.3e}, mean {mean:.3e} over {count} numbers")
    assert spread > 1e-3, spread
    assert worst < TOLERANCE, worst


def test_a_large_vp_batch_on_fuzzed_positions(large_served, encoder, asks):
    server, nets, _ = large_served
    arrays = _fuzzed(asks, nets["large"], encoder, 90)
    with contextlib.closing(vpq.RemoteVP(server.address, "large", encoder)) as remote:
        got = remote.outputs(arrays)
    worst, mean, count = _compare(got, _torch_vp(nets["large"], arrays))
    print(f"vp large fuzzed: max |rust - torch| {worst:.3e}, mean {mean:.3e} over {count} numbers")
    assert worst < TOLERANCE, worst


@pytest.mark.parametrize("rows", [1, 16])
def test_the_large_value_roads_are_the_trunk(large_served, encoder, asks, rows):
    """`score` on the VPQ arm and on the trunk's own value arm are torch's trunk, at 1 and 16 rows."""
    server, nets, _ = large_served
    encoded = encoder.encode_positions([pos for pos, _ in asks][:rows])
    device = torch.device("cuda")
    leaf = nets["trunk"].to(device)
    try:
        with torch.no_grad():
            batch = {name: torch.from_numpy(np.asarray(getattr(encoded, name))).to(device) for name in ARRAYS}
            want = torch.sigmoid(leaf(batch)).double().cpu().numpy()
    finally:
        leaf.cpu()
    for arm in ("large", "trunk"):
        with contextlib.closing(RemoteValue(server.address, arm, encoder)) as remote:
            got = remote.from_encoded(encoded)
        worst = float(np.abs(got - want).max())
        print(f"value road {arm} rows {rows}: max |rust - torch| {worst:.3e}")
        assert got.shape == (rows,) and worst < TOLERANCE, (arm, worst)
    assert rows == 1 or want.std() > 1e-3


def test_a_large_ensemble_averages_v_and_the_policy(large_served, encoder, asks):
    server, nets, _ = large_served
    arrays = [a for _p, a in asks]
    with contextlib.closing(vpq.RemoteVP(server.address, "lpair", encoder)) as remote:
        got = remote.outputs(arrays)
    first, second = _torch_vp(nets["large"], arrays), _torch_vp(nets["large2"], arrays)
    worst, from_first, apart = _ensemble_gaps(got, first, second)
    print(f"vp large ensemble of 2: max |rust - torch mean| {worst:.3e}; |rust - first| {from_first:.3e}; "
          f"members apart {apart:.3e}")
    assert worst < TOLERANCE, worst
    assert apart > 1e-1 and from_first > 1e-2, (apart, from_first)


def test_the_third_head_layer_is_read(large_served, encoder, asks):
    """The large file told it has 2 layers answers V far from torch (and the policy as before)."""
    server, nets, _ = large_served
    arrays = [a for _p, a in asks]
    want = _torch_vp(nets["large"], arrays)
    with contextlib.closing(vpq.RemoteVP(server.address, "told2", encoder)) as remote:
        got = remote.outputs(arrays)
    v_gap = max(abs(v - w[0]) for (v, _l0, _l1), w in zip(got, want, strict=True))
    policy_gap = max(float(np.abs(l0 - w[1]).max()) for (_v, l0, _l1), w in zip(got, want, strict=True))
    print(f"told 2 layers: max |V - torch V| {v_gap:.3e}; policy {policy_gap:.3e}")
    assert v_gap > 1e-2 and policy_gap < TOLERANCE


def test_a_header_without_head_layers_reads_as_two(large_served, encoder, asks):
    """A 2-layer file from before the field gives the bits of the same net's file with it."""
    server, nets, _ = large_served
    arrays = [a for _p, a in asks]
    answers = {}
    for arm in ("base", "old"):
        with contextlib.closing(vpq.RemoteVP(server.address, arm, encoder)) as remote:
            answers[arm] = remote.outputs(arrays)
    for (a, b0, b1), (c, d0, d1) in zip(answers["base"], answers["old"], strict=True):
        assert a == c and np.array_equal(b0, d0) and np.array_equal(b1, d1)
    assert _compare(answers["base"], _torch_vp(nets["base"], arrays))[0] < TOLERANCE


def test_a_head_of_one_layer_stops_the_server(large_served, tmp_path):
    _server, _nets, files = large_served
    one = _patched_header(files["large"], tmp_path / "one.rnet", b'"head_layers": 3', b'"head_layers": 1')
    exe = engine_client.binary_path()
    dlls = Path(torch.__file__).parent / "lib"
    command = [
        str(exe),
        "inference-server",
        "--regulation",
        str(regulation_dir() / f"{FORMAT_ID}.json"),
        "--dll-dir",
        str(dlls),
        "--slots",
        "1",
        "--report-every",
        "0",
        "--vpq-arm",
        "one",
        str(one),
    ]
    done = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)  # noqa: S603
    assert done.returncode != 0 and done.stdout.strip() == "", (done.returncode, done.stdout)
    assert "head_layers 1" in done.stderr, done.stderr[-2000:]


def test_an_mc_vpq_grown_onto_md_is_served_as_torch_answers(reg, encoder, tmp_path):
    """An M-C file loaded for Reg M-D (`vpq.load_vpq(encoder=...)`: grown tables, M-D's move
    properties) and exported for it (`rustnet.ensure_exported_vpq`) is served by an M-D server
    as torch answers it, on M-D roster positions and on one with Heatran (an M-D-only id, a
    zero row) in it. Control: the M-D-only id moves the answer."""
    from pokeuraou.regulation import load_regulation
    from pokeuraou.rustnet import ensure_exported_vpq

    md = load_regulation("gen9championsvgc2026regmd")
    register_mega_stones(md)
    md_encoder = Encoder(md)
    vpq.save_vpq(tmp_path / "mc.pt", _net(encoder, reg, True, 31), encoder)
    grown = vpq.load_vpq(tmp_path / "mc.pt", encoder=md_encoder)
    rnet = ensure_exported_vpq(tmp_path / "mc.pt", tmp_path / "rnet", md_encoder)
    arrays = []
    for pos in _positions(md, 8):
        pools = (qhead.legal_pool(md, pos, 0), qhead.legal_pool(md, pos, 1))
        arrays.append(qrank._pool_arrays(md, md_encoder, pos, pools, True))  # noqa: SLF001
    edited = {k: v.copy() for k, v in arrays[0].items()}
    edited["species"][0, 0, 0] = md_encoder.vocab.species["heatran"]
    arrays.append(edited)
    server = VpServer({"vp": [rnet]}, tmp_path, regulation="gen9championsvgc2026regmd")
    try:
        with contextlib.closing(vpq.RemoteVP(server.address, "vp", md_encoder)) as remote:
            got = remote.outputs(arrays)
    finally:
        server.close()
    want = _torch_vp(grown, arrays)
    worst, mean, count = _compare(got, want)
    print(f"M-C grown onto M-D: max |rust - torch| {worst:.3e}, mean {mean:.3e} over {count} numbers")
    assert worst < TOLERANCE, worst
    assert abs(want[-1][0] - want[0][0]) > 1e-6, "the M-D-only id changed nothing"
