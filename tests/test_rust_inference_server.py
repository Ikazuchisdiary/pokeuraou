"""IKA-461: the Rust inference server answers what torch answers, to within float32 noise.

A server of `pokeuraou-engine inference-server` is started on nets with random weights
(`rustnet.write_net`), and a request goes to it the way `RemoteValue` sends one. Every kernel
has its own check against torch through the op `stages`, which hands back the first net's
activations after each step; the end-to-end checks ask through `RemoteValue.from_encoded`.

The inputs are real encoded positions that are then fuzzed array by array -- absent Pokemon,
empty move slots, random ids, random numeric columns -- so a kernel's reading of a mask or a
padding id is exercised, which starting positions alone never do. A control: the same request
against torch nets with other weights must differ, so the comparison can fail.

Needs a CUDA card and CUDA 12's DLLs (the `.venv`'s torch has them), so it skips without a
card, with the reason `tools/ci_skip_audit.py` counts as `cuda`.
"""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import sys
import threading
from multiprocessing import shared_memory
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pokeuraou import engine_client  # noqa: E402
from pokeuraou.damage import register_mega_stones  # noqa: E402
from pokeuraou.encode import Encoded, Encoder  # noqa: E402
from pokeuraou.inference import ARRAYS, RemoteValue, _plan  # noqa: E402
from pokeuraou.regulation import regulation_dir  # noqa: E402
from pokeuraou.rustnet import write_net  # noqa: E402
from pokeuraou.value import BatchedValue, ValueConfig, _masked_max, _masked_mean, build  # noqa: E402

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA graphs need a card (the Rust inference server)"
)

FORMAT_ID = "gen9championsvgc2026regmc"
CONFIGS = {
    "base": ValueConfig(),
    "state": ValueConfig(state_inputs=True),
    "bind": ValueConfig(state_inputs=True, bind_inputs=True),
}


def _positions(regulation, count: int):
    from pokeuraou.selfplay import position_from_sets
    from pokeuraou.teams import all_selections, load_roster

    roster = load_roster("rizabanadohido")
    picks = list(all_selections(regulation.meta.team_size, regulation.meta.picked_team_size))
    out = []
    for index in range(count):
        ours = [roster.sets[i] for i in picks[index % len(picks)]]
        theirs = [roster.sets[i] for i in picks[(index + 3) % len(picks)]]
        out.append(position_from_sets(regulation, ours, theirs))
    return out


def _net(encoder, config: ValueConfig, seed: int):
    torch.manual_seed(seed)
    net = build(encoder, config).eval()
    with torch.no_grad():
        # Layer norms start as the identity; move them so a wrong gamma or beta shows.
        for module in net.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.add_(0.3 * torch.randn_like(module.weight))
                module.bias.add_(0.3 * torch.randn_like(module.bias))
    return net


def _fuzz(encoded: Encoded, net, encoder, rows: int, seed: int) -> Encoded:
    """`rows` rows made from the positions' encoding, then changed array by array."""
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(encoded.species), rows)
    arrays = {name: np.ascontiguousarray(getattr(encoded, name)[pick]) for name in ARRAYS}
    sizes = encoder.vocab.sizes
    m = arrays["species"].shape[-1]
    for name in ("species", "ability", "item"):
        arrays[name] = rng.integers(0, sizes[name], arrays[name].shape).astype(arrays[name].dtype)
    moves = rng.integers(0, sizes["move"], arrays["moves"].shape)
    moves[rng.random(moves.shape) < 0.25] = 0
    arrays["moves"] = moves.astype(arrays["moves"].dtype)
    arrays["mask"] = (rng.random((rows, 2, m)) < 0.8).astype(np.float32)
    mon = arrays["mon"].astype(np.float32) + 0.5 * rng.standard_normal(arrays["mon"].shape).astype(np.float32)
    mon[..., net._active_feature] = (rng.random((rows, 2, m)) < 0.4).astype(np.float32)  # noqa: SLF001
    if net._move_ids:  # noqa: SLF001
        ids = rng.integers(0, sizes["move"], (rows, 2, m, net._move_ids))  # noqa: SLF001
        ids[rng.random(ids.shape) < 0.3] = 0
        lo = net.in_widths["mon"] - net._move_ids  # noqa: SLF001
        if net._bind:  # noqa: SLF001
            lo = encoder.state_widths["mon"] - net._move_ids  # noqa: SLF001
        mon[..., lo : lo + net._move_ids] = ids  # noqa: SLF001
    arrays["mon"] = mon
    for name in ("side", "field"):
        noise = 0.5 * rng.standard_normal(arrays[name].shape).astype(np.float32)
        arrays[name] = arrays[name].astype(np.float32) + noise
    return Encoded(**arrays, unknown_volatiles={})


class RustServer:
    def __init__(
        self,
        arms: dict[str, list[Path]],
        tmp_path: Path,
        slots: int = 2,
        q_arms: dict[str, Path] | None = None,
        hp_arms: tuple[str, ...] = (),
        env: dict[str, str] | None = None,
    ) -> None:
        exe = engine_client.binary_path()
        assert exe.exists(), f"{exe} is not built: cd rust && cargo build --release"
        dlls = Path(torch.__file__).parent / "lib"
        command = [
            str(exe), "inference-server", "--regulation", str(regulation_dir() / f"{FORMAT_ID}.json"),
            "--dll-dir", str(dlls), "--slots", str(slots), "--report-every", "0",
        ]
        for name, files in arms.items():
            command += ["--arm", name, *map(str, files)]
        for name, file in (q_arms or {}).items():
            command += ["--q-arm", name, str(file)]
        for name in hp_arms:
            command += ["--hp-share-arm", name]
        self.log = (tmp_path / "server.log").open("w")
        self.process = subprocess.Popen(  # noqa: S603
            command, stdout=subprocess.PIPE, stderr=self.log, text=True,
            env={**os.environ, **(env or {})},
        )
        self.address = self.process.stdout.readline().strip()
        assert self.address, f"the server did not start; see {tmp_path / 'server.log'}"

    def close(self) -> None:
        self.process.terminate()
        self.process.wait(timeout=20)
        self.log.close()


def _write(net, encoder, path: Path, name: str) -> Path:
    write_net(net, encoder, path, source=name)
    return path


@pytest.fixture(scope="module")
def encoder(reg):
    register_mega_stones(reg)
    return Encoder(reg)


@pytest.fixture(scope="module")
def base_encoded(reg, encoder):
    return encoder.encode_positions(_positions(reg, 40))


@pytest.fixture(scope="module")
def served(encoder, tmp_path_factory):
    """One server, an arm per config, an ensemble arm of two nets, and a control arm."""
    tmp = tmp_path_factory.mktemp("rust-server")
    nets = {name: _net(encoder, config, seed=11 + i) for i, (name, config) in enumerate(CONFIGS.items())}
    other = _net(encoder, CONFIGS["bind"], seed=99)
    files = {name: _write(net, encoder, tmp / f"{name}.rnet", f"{name}.pt") for name, net in nets.items()}
    files["bind2"] = _write(other, encoder, tmp / "bind2.rnet", "bind2.pt")
    arms = {name: [path] for name, path in files.items()}
    arms["pair"] = [files["bind"], files["bind2"]]
    server = RustServer(arms, tmp)
    yield server, {**nets, "bind2": other}
    server.close()


def _ask(address: str, request: dict) -> dict:
    host, _, port = address.rpartition(":")
    with socket.create_connection((host, int(port))) as sock:
        file = sock.makefile("rwb")
        file.write((json.dumps(request) + "\n").encode())
        file.flush()
        return json.loads(file.readline())


def _batch(encoded: Encoded) -> dict:
    return {name: torch.from_numpy(np.asarray(getattr(encoded, name))) for name in ARRAYS}


def _stages_from_server(address: str, arm: str, encoded: Encoded) -> dict[str, np.ndarray]:
    layout, used = _plan(encoded)
    rows = len(encoded.species)
    result_offset = (used + 63) & ~63
    stage_offset = result_offset + rows * 8
    capacity = 64 << 20
    block = shared_memory.SharedMemory(create=True, size=stage_offset + capacity)
    try:
        for item in layout:
            array = np.ascontiguousarray(getattr(encoded, item["name"]))
            target = np.frombuffer(block.buf, dtype=array.dtype, count=array.size, offset=item["offset"])
            target[:] = array.reshape(-1)
            del target
        reply = _ask(address, {
            "op": "stages", "model": arm, "shm": block.name, "rows": rows, "layout": layout,
            "result_offset": result_offset, "stage_offset": stage_offset, "stage_bytes": capacity,
        })
        assert reply["ok"], reply
        out = {}
        for stage in reply["stages"]:
            values = np.frombuffer(
                block.buf, dtype=np.float32, count=stage["count"], offset=stage["offset"]
            ).copy()
            out[stage["name"]] = values.reshape(-1, stage["width"])
        return out
    finally:
        block.close()
        block.unlink()


def _torch_stages(net, batch: dict) -> dict[str, np.ndarray]:
    with torch.no_grad():
        features, _ = net.mon_inputs(batch)
        mon = net.mon_mlp(features)
        present = batch["mask"].unsqueeze(-1)
        is_active = batch["mon"][..., net._active_feature].unsqueeze(-1)  # noqa: SLF001
        active, bench = present * is_active, present * (1.0 - is_active)
        pooled = torch.cat(
            [_masked_mean(mon, active), _masked_max(mon, active), _masked_mean(mon, bench),
             _masked_max(mon, bench), net.columns(batch, "side")], dim=-1)
        sides = net.side_mlp(pooled)
        ours, theirs = sides[:, 0], sides[:, 1]
        field = net.columns(batch, "field")
        head_in = torch.cat([torch.cat([ours, theirs, field], -1), torch.cat([theirs, ours, field], -1)], 0)
        head = net.head[:-1](head_in)
        probability = torch.sigmoid(net(batch))
    flat = lambda t: t.reshape(-1, t.shape[-1]).numpy()  # noqa: E731
    return {
        "features": flat(features), "mon": flat(mon), "pooled": flat(pooled), "sides": flat(sides),
        "head_in": flat(head_in), "head": flat(head), "probability": probability.numpy()[:, None],
    }


#: The largest difference per stage the test allows (absolute; the stages are O(1) after a
#: layer norm). The measured values are in records/IKA-461.md.
TOLERANCE = {
    "features": 0.0, "mon": 2e-5, "pooled": 2e-5, "sides": 2e-5, "head_in": 2e-5, "head": 5e-5,
    "probability": 2e-6,
}


@pytest.mark.parametrize("config", list(CONFIGS))
def test_every_kernel_matches_torch_on_fuzzed_rows(served, encoder, base_encoded, config):
    server, nets = served
    net = nets[config]
    encoded = _fuzz(base_encoded, net, encoder, rows=300, seed=5)
    got = _stages_from_server(server.address, config, encoded)
    want = _torch_stages(net, _batch(encoded))
    assert set(got) == set(want)
    worst = {}
    for name in want:
        assert got[name].shape == want[name].shape, name
        worst[name] = float(np.abs(got[name] - want[name]).max())
    print(f"{config}: max |rust - torch| per stage {worst}")
    for name, limit in TOLERANCE.items():
        assert worst[name] <= limit, f"{config} {name}: {worst[name]:.3e} > {limit:.1e} ({worst})"
    # The stages are not all zeros or all equal: a comparison of two blank arrays passes.
    for name in ("features", "pooled", "head"):
        assert np.abs(want[name]).max() > 0.1 and want[name].std() > 0.05, name


def test_the_comparison_can_fail(served, encoder, base_encoded):
    """The same rows against torch nets with other weights: the probability must differ."""
    server, nets = served
    encoded = _fuzz(base_encoded, nets["bind"], encoder, rows=300, seed=5)
    got = _stages_from_server(server.address, "bind", encoded)["probability"]
    other = _torch_stages(nets["bind2"], _batch(encoded))["probability"]
    assert np.abs(got - other).max() > 1e-2


def _remote(address: str, arm: str, encoder, encoded: Encoded) -> np.ndarray:
    with RemoteValue(address, arm, encoder, buffer_bytes=128 << 20) as remote:
        return remote.from_encoded(encoded)


@pytest.mark.parametrize("rows", [1, 7, 64, 65, 600, 1025, 4096, 5000])
def test_remote_value_matches_the_torch_leaf_at_every_size(served, encoder, base_encoded, rows):
    server, nets = served
    net = nets["bind"]
    encoded = _fuzz(base_encoded, net, encoder, rows=rows, seed=rows)
    got = _remote(server.address, "bind", encoder, encoded)
    device = torch.device("cuda")
    want = BatchedValue(net.to(device), encoder, device=device).from_encoded(encoded)
    net.cpu()
    assert got.shape == want.shape == (rows,)
    assert got.dtype == np.float64
    assert np.abs(got - want).max() < 5e-6, f"{np.abs(got - want).max():.3e}"
    assert rows == 1 or got.std() > 0.01


def test_an_ensemble_arm_averages_the_logits(served, encoder, base_encoded):
    server, nets = served
    encoded = _fuzz(base_encoded, nets["bind"], encoder, rows=700, seed=3)
    got = _remote(server.address, "pair", encoder, encoded)
    device = torch.device("cuda")
    pair = BatchedValue([nets["bind"].to(device), nets["bind2"].to(device)], encoder, device=device)
    want = pair.from_encoded(encoded)
    nets["bind"].cpu()
    nets["bind2"].cpu()
    assert np.abs(got - want).max() < 5e-6, f"{np.abs(got - want).max():.3e}"
    single = _remote(server.address, "bind", encoder, encoded)
    assert np.abs(got - single).max() > 1e-3  # the second net matters


def test_several_workers_at_once_get_what_they_get_alone(served, encoder, base_encoded):
    server, nets = served
    sets = [_fuzz(base_encoded, nets["bind"], encoder, rows=300 + 37 * i, seed=100 + i) for i in range(6)]
    alone = [_remote(server.address, "bind", encoder, e) for e in sets]
    got: dict[int, list[np.ndarray]] = {}

    def work(i: int) -> None:
        with RemoteValue(server.address, "bind", encoder, buffer_bytes=64 << 20) as remote:
            got[i] = [remote.from_encoded(sets[i]) for _ in range(8)]

    threads = [threading.Thread(target=work, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    for i in range(6):
        for answer in got[i]:
            # Rows are padded to a bucket, so an answer may move in the last place with the
            # batch; the same request twice is the same answer.
            assert np.abs(answer - alone[i]).max() < 1e-6
            assert np.array_equal(answer, got[i][0])


def test_ping_describe_and_errors(served, encoder):
    server, _ = served
    models = _ask(server.address, {"op": "ping"})["models"]
    assert sorted(models) == ["base", "bind", "bind2", "pair", "state"]
    arms = _ask(server.address, {"op": "describe"})["arms"]
    assert arms["pair"] == ["bind.pt", "bind2.pt"]
    reply = _ask(server.address, {
        "op": "score", "model": "nope", "shm": "x", "rows": 1, "layout": [], "result_offset": 0,
    })
    assert not reply["ok"] and "nope" in reply["error"]
    assert not _ask(server.address, {"op": "frobnicate"})["ok"]
    # A Q request with no Q server to pass it to is refused by name, not dropped.
    reply = _ask(server.address, {"op": "q", "model": "q"})
    assert not reply["ok"] and "Q" in reply["error"]


def test_the_server_prints_the_library_versions(served):
    server, _ = served
    log = Path(server.log.name).read_text()
    assert "NVRTC 12." in log and "cuBLAS 12." in log, log
    assert sys.platform  # the line is for the record


# ---------------------------------------------------------------------------------------
# The Q arm (IKA-461 stage 4)


def _q_net(encoder, reg, seed: int):
    from pokeuraou import qhead

    torch.manual_seed(seed)
    config = qhead.QConfig(properties=True, attend=True, state_inputs=True, bind_inputs=True)
    net = qhead.build_net(encoder, config, qhead.move_table(reg, encoder.vocab)).eval()
    params = dict(net.named_parameters())
    with torch.no_grad():
        for module in net.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.weight.add_(0.3 * torch.randn_like(module.weight))
                module.bias.add_(0.3 * torch.randn_like(module.bias))
        # The properties branch and the attention's output start at zero (an identity): move
        # them, or a kernel that ignored either would still agree with torch.
        for name in ("mon_props.weight", "mon_props.bias", "attend.out_proj.weight", "attend.out_proj.bias"):
            params[name].add_(0.2 * torch.randn_like(params[name]))
    net.vocab_fingerprint = encoder.vocab.fingerprint()
    return net


@pytest.fixture(scope="module")
def q_served(reg, encoder, tmp_path_factory):
    from pokeuraou.rustnet import write_q

    tmp = tmp_path_factory.mktemp("rust-q")
    value = _write(_net(encoder, CONFIGS["bind"], seed=11), encoder, tmp / "v.rnet", "v.pt")
    net = _q_net(encoder, reg, seed=5)
    other = _q_net(encoder, reg, seed=6)
    write_q(net, encoder, tmp / "q.rnet", source="q-test.pt", sha256="abc")
    write_q(other, encoder, tmp / "q2.rnet", source="q2-test.pt", sha256="def")
    server = RustServer({"value": [value]}, tmp, q_arms={"q": tmp / "q.rnet", "q2": tmp / "q2.rnet"})
    yield server, net, other
    server.close()


def _asks(reg, encoder, count: int):
    """(position, pools, arrays) of the roster's positions, the arrays as `RemoteQ` lays them."""
    from pokeuraou import qhead, qrank

    out = []
    for pos in _positions(reg, count):
        pools = (qhead.legal_pool(reg, pos, 0), qhead.legal_pool(reg, pos, 1))
        arrays = qrank._pool_arrays(reg, encoder, pos, pools, True)  # noqa: SLF001
        out.append((pos, pools, arrays))
    return out


def _torch_q(net, arrays) -> np.ndarray:
    from pokeuraou import qhead

    device = torch.device("cuda")
    try:
        return qhead.q_matrix(net.to(device), arrays, device)
    finally:
        net.cpu()


def test_a_q_arm_answers_the_matrix_torch_answers(reg, encoder, q_served):
    from pokeuraou import qrank

    server, net, _ = q_served
    asks = _asks(reg, encoder, 12)
    pairs = [(pos, pools) for pos, pools, _ in asks]
    with contextlib.closing(qrank.RemoteQ(server.address, "q", encoder)) as remote:
        got = remote.matrices(reg, pairs[:1]) + remote.matrices(reg, pairs[1:])
        batched = remote.batched(reg, pairs)
    worst, sizes = 0.0, []
    for (_pos, _pools, arrays), one, many in zip(asks, got, batched, strict=True):
        want = _torch_q(net, arrays)
        assert one.shape == want.shape == many.shape
        worst = max(worst, float(np.abs(one - want).max()), float(np.abs(many - want).max()))
        sizes.append(want.shape)
        assert want.std() > 1e-3
    print(f"Q: max |rust - torch| {worst:.3e} over {len(asks)} positions, pools {sizes[:4]}...")
    assert worst < 5e-6, worst


def test_the_q_comparison_can_fail(reg, encoder, q_served):
    """The other Q's matrix is far from this one's, and the arm named q2 is the other net."""
    from pokeuraou import qrank

    server, net, other = q_served
    pos, pools, arrays = _asks(reg, encoder, 1)[0]
    with contextlib.closing(qrank.RemoteQ(server.address, "q", encoder)) as remote:
        got = remote.matrix(reg, pos, pools)
    assert np.abs(got - _torch_q(other, arrays)).max() > 1e-2
    with contextlib.closing(qrank.RemoteQ(server.address, "q2", encoder)) as remote:
        assert np.abs(remote.matrix(reg, pos, pools) - _torch_q(other, arrays)).max() < 5e-6


def test_a_q_arm_on_fuzzed_positions(reg, encoder, q_served):
    from pokeuraou.qrank import _plan_named

    server, net, _ = q_served
    worst = 0.0
    for index, (_pos, _pools, arrays) in enumerate(_asks(reg, encoder, 6)):
        encoded = Encoded(**{name: arrays[name] for name in ARRAYS}, unknown_volatiles={})
        fuzzed = _fuzz(encoded, net.trunk, encoder, rows=1, seed=40 + index)
        arrays = {**arrays, **{name: np.ascontiguousarray(getattr(fuzzed, name)) for name in ARRAYS}}
        want = _torch_q(net, arrays)
        layout, used = _plan_named(arrays)
        result_offset = (used + 63) & ~63
        block = shared_memory.SharedMemory(create=True, size=result_offset + want.size * 8 + 64)
        try:
            for item in layout:
                array = np.ascontiguousarray(arrays[item["name"]])
                view = np.frombuffer(block.buf, dtype=array.dtype, count=array.size, offset=item["offset"])
                view[:] = array.reshape(-1)
                del view
            reply = _ask(server.address, {
                "op": "q", "model": "q", "shm": block.name, "layout": layout,
                "shape": list(want.shape), "result_offset": result_offset,
            })
            assert reply["ok"], reply
            view = np.frombuffer(block.buf, dtype=np.float64, count=want.size, offset=result_offset)
            got = view.copy()
            del view
        finally:
            block.close()
            block.unlink()
        worst = max(worst, float(np.abs(got.reshape(want.shape) - want).max()))
    print(f"Q fuzzed: max |rust - torch| {worst:.3e}")
    assert worst < 5e-6, worst


def test_start_server_is_the_rust_server(encoder, tmp_path):
    """IKA-461, IKA-460: the only server `inference.start_server` starts is the Rust one."""
    from pokeuraou.inference import start_server
    from pokeuraou.value import save_model

    net = _net(encoder, CONFIGS["bind"], seed=3)
    pt = tmp_path / "v.pt"
    save_model(pt, net, net.state_dict(), encoder.vocab, CONFIGS["bind"], {})
    process, address = start_server(
        {"value": [pt]}, regulation=FORMAT_ID, log=tmp_path / "log" / "s.log",
    )
    try:
        assert "inference-server" in " ".join(str(a) for a in process.args)
        assert _ask(address, {"op": "ping"})["models"] == ["value"]
    finally:
        process.terminate()


def test_the_q_graphs_answer_what_the_eager_road_answers(reg, encoder, tmp_path):
    """IKA-473: with POKEURAOU_Q_GRAPHS=check the server runs every Q request on the graphs and
    on the eager road and compares the cells bit for bit; none differs, and graphs were captured."""
    from pokeuraou import qrank
    from pokeuraou.rustnet import write_q

    value = _write(_net(encoder, CONFIGS["bind"], seed=11), encoder, tmp_path / "v.rnet", "v.pt")
    write_q(_q_net(encoder, reg, seed=5), encoder, tmp_path / "q.rnet", source="q-test.pt", sha256="abc")
    server = RustServer(
        {"value": [value]}, tmp_path, q_arms={"q": tmp_path / "q.rnet"}, env={"POKEURAOU_Q_GRAPHS": "check"}
    )
    try:
        pairs = [(pos, pools) for pos, pools, _ in _asks(reg, encoder, 12)]
        with contextlib.closing(qrank.RemoteQ(server.address, "q", encoder)) as remote:
            remote.matrices(reg, pairs[:1])
            remote.matrices(reg, pairs[1:])
            remote.batched(reg, pairs)
            remote.matrices(reg, pairs[:3])
        stats = _ask(server.address, {"op": "q_stats"})
    finally:
        server.close()
    assert stats["mode"] == "Check"
    assert stats["checked"] > 0 and stats["captured"] > 0, stats
    assert stats["differ"] == 0 and stats["fallbacks"] == 0 and stats["captureFailed"] == 0, stats


def test_an_unknown_q_graphs_value_stops_the_server(encoder, tmp_path):
    value = _write(_net(encoder, CONFIGS["bind"], seed=11), encoder, tmp_path / "v.rnet", "v.pt")
    with pytest.raises(AssertionError, match="did not start"):
        RustServer({"value": [value]}, tmp_path, env={"POKEURAOU_Q_GRAPHS": "yes"})
    assert "POKEURAOU_Q_GRAPHS" in (tmp_path / "server.log").read_text(encoding="utf-8")


def test_describe_q_and_a_missing_q_arm(q_served, encoder, reg, tmp_path):
    from pokeuraou import humanplay, qhead, rustnet

    server, _, _ = q_served
    about = _ask(server.address, {"op": "describe_q", "model": "q"})
    assert about["ok"] and about["files"] == ["q-test.pt"] and about["properties"] is True
    assert about["sha256"] == ["abc"]
    missing = _ask(server.address, {"op": "describe_q", "model": "nope"})
    assert not missing["ok"] and "nope" in missing["error"]

    # Roundtrip through `ensure_exported_q` (which names the cache `<stem>.<fingerprint>.rnet`),
    # `server_command`, and `humanplay.served_q`, which matches `Path(f).stem == Path(q_path).stem`.
    q_pt = tmp_path / "q-roundtrip.pt"
    net = _q_net(encoder, reg, seed=13)
    torch.save(
        {
            "state": net.state_dict(),
            "config": qhead.config_dict(net.config),
            "vocab_fingerprint": encoder.vocab.fingerprint(),
            "vocab_sizes": encoder.vocab.sizes,
            "regulation": encoder.vocab.format_id,
            "move_table": qhead.padded_move_table(encoder),
        },
        q_pt,
    )
    exported = rustnet.ensure_exported_q(q_pt, tmp_path / "rnet", encoder=encoder)
    assert exported.name == f"q-roundtrip.{encoder.vocab.fingerprint()}.rnet"
    cmd = rustnet.server_command(reg.meta.format_id, {}, {"q": q_pt}, tmp_path,
                                 hp_arms=("hp-share",))
    assert str(exported) in cmd
    srv = RustServer({}, tmp_path, hp_arms=("hp-share",), q_arms={"q": exported})
    try:
        remote = humanplay.served_q(srv.address, q_pt, encoder, arm="q")
        try:
            assert remote.describe() == ["q-roundtrip.pt"]
        finally:
            remote.close()
    finally:
        srv.close()


# ------------------------------------------------------------------ the hp-share arm


@pytest.fixture(scope="module")
def hp_served(tmp_path_factory):
    """A server of one hp-share arm and no net (IKA-460 step 4)."""
    server = RustServer({}, tmp_path_factory.mktemp("rust-hp"), hp_arms=("hp-share",))
    yield server
    server.close()


def _hp_share(server, encoder, encoded: Encoded) -> np.ndarray:
    with RemoteValue(server.address, "hp-share", encoder, buffer_bytes=32 << 20) as remote:
        return remote.from_encoded(encoded)


def test_the_hp_share_arm_is_the_python_hp_share(reg, encoder, hp_served):
    """The arm reads `payoff.HP_SHARE` off the encoding: the same numbers as the objective's own
    on real positions (some with damage and a faint), and as the numpy stand-in that the tests
    serve on fuzzed rows (random HP, max HP and fainted flags)."""
    from pokeuraou.payoff import HP_SHARE

    from ._served import hp_share_model

    positions = _positions(reg, 40)
    for index, pos in enumerate(positions):
        for side in (0, 1):
            mons = pos.sides[side].pokemon
            for k in range(min(index % 4, len(mons))):
                mons[k].hp = max(0, mons[k].maxhp * (k + 1) // 5)
                mons[k].fainted = mons[k].hp == 0
    encoded = encoder.encode_positions(positions)
    got = _hp_share(hp_served, encoder, encoded)
    assert np.array_equal(got, hp_share_model(encoder)(encoded))
    assert np.abs(got - np.array([HP_SHARE.batch([p])[0] for p in positions])).max() < 1e-12
    # A control that can fail: the damaged positions are not all at 1/2.
    assert len(set(np.round(got, 6).tolist())) > 3
    net = _net(encoder, CONFIGS["bind"], seed=3)
    fuzzed = _fuzz(encoded, net, encoder, rows=300, seed=5)
    assert np.array_equal(_hp_share(hp_served, encoder, fuzzed), hp_share_model(encoder)(fuzzed))


def test_the_hp_share_arm_is_named_by_ping_and_describe(hp_served):
    assert _ask(hp_served.address, {"op": "ping"})["models"] == ["hp-share"]
    assert _ask(hp_served.address, {"op": "describe"})["arms"] == {"hp-share": ["hp-share"]}


def test_f16_products_stay_near_fp32_and_are_not_fp32(reg, encoder, base_encoded, tmp_path):
    """POKEURAOU_GEMM_ARMS gives one arm f16 products (cublasGemmEx, float32 buffers) and leaves
    the other on fp32; POKEURAOU_GEMM_Q does the same for the Q arms. The f16 answers are close
    to torch's and are not the fp32 answers bit for bit (the mode reached the products)."""
    from pokeuraou import qrank
    from pokeuraou.rustnet import write_q

    net = _net(encoder, CONFIGS["bind"], seed=11)
    value = _write(net, encoder, tmp_path / "v.rnet", "v.pt")
    q_net = _q_net(encoder, reg, seed=5)
    write_q(q_net, encoder, tmp_path / "q.rnet", source="q-test.pt", sha256="abc")
    server = RustServer(
        {"exact": [value], "half": [value]}, tmp_path, q_arms={"q": tmp_path / "q.rnet"},
        env={"POKEURAOU_GEMM_ARMS": "half:f16", "POKEURAOU_GEMM_Q": "f16"},
    )
    try:
        encoded = _fuzz(base_encoded, net, encoder, rows=600, seed=3)
        exact = _remote(server.address, "exact", encoder, encoded)
        half = _remote(server.address, "half", encoder, encoded)
        asks = _asks(reg, encoder, 4)
        with contextlib.closing(qrank.RemoteQ(server.address, "q", encoder)) as remote:
            q_half = remote.matrices(reg, [(pos, pools) for pos, pools, _ in asks])
    finally:
        server.close()
    device = torch.device("cuda")
    want = BatchedValue(net.to(device), encoder, device=device).from_encoded(encoded)
    net.cpu()
    assert np.abs(exact - want).max() < 5e-6
    gap = np.abs(half - exact)
    print(f"value: f16 against fp32 max {gap.max():.3e}, mean {gap.mean():.3e}")
    assert 0 < gap.max() < 5e-3, gap.max()
    q_gap = max(
        float(np.abs(got - _torch_q(q_net, arrays)).max())
        for got, (_, _, arrays) in zip(q_half, asks, strict=True)
    )
    print(f"Q: f16 against torch max {q_gap:.3e}")
    # fp32 Q answers torch to within 5e-6 (test_a_q_arm_answers_the_matrix_torch_answers): a gap
    # above twice that shows the mode reached the Q products.
    assert 1e-5 < q_gap < 5e-3, q_gap
    log = (tmp_path / "server.log").read_text(encoding="utf-8")
    assert "arm half: v.pt; products F16" in log and "arm exact: v.pt\n" in log


@pytest.mark.parametrize(
    ("env", "named"),
    [
        ({"POKEURAOU_GEMM": "half"}, "POKEURAOU_GEMM"),
        ({"POKEURAOU_GEMM": "skip"}, "POKEURAOU_GEMM"),
        ({"POKEURAOU_GEMM_Q": "fp8"}, "POKEURAOU_GEMM_Q"),
        ({"POKEURAOU_GEMM_ARMS": "value=f16"}, "POKEURAOU_GEMM_ARMS"),
        ({"POKEURAOU_GEMM_ARMS": "other:f16"}, "POKEURAOU_GEMM_ARMS"),
    ],
)
def test_an_unknown_gemm_setting_stops_the_server(encoder, tmp_path, env, named):
    value = _write(_net(encoder, CONFIGS["bind"], seed=11), encoder, tmp_path / "v.rnet", "v.pt")
    with pytest.raises(AssertionError, match="did not start"):
        RustServer({"value": [value]}, tmp_path, env=env)
    assert named in (tmp_path / "server.log").read_text(encoding="utf-8")
