"""Phase D-1: one read of the M-SM records writes the value rows and the policy views.

`tools/encode_vpq.py` (``pokeuraou-engine encode-games --policy-out``) against the two encoders
it replaces, on the tiny M-SM games `test_sm_policy_pipeline` plays:

- the policy file (`pokeuraou.policy_file`, memory-mapped) holds `encode_sm_policy.py`'s members
  with the same dtypes, shapes and bytes, under each of its flags, and its counts; ``value_row``
  points at the view's own row of the value dataset;
- the value dataset holds `encode_dataset.py`'s arrays, bit for bit; with one ``--dir`` it is the
  directory's shard, which `encode_dataset.py` then reads as current;
- `train_vpq.PolicyData` reads both formats alike; a batch gathered from flat arrays is the
  per-view loop's, and a VPQ's policy loss and gradients on it are the same bits; a short
  `train_vpq.py` run on the `.vpqp` writes the history the `.npz` run writes.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="this module needs the optional learn group")

from pokeuraou import engine_client, policy_file, vpq  # noqa: E402
from pokeuraou.encode import Encoder  # noqa: E402
from pokeuraou.value import ValueConfig, load_dataset  # noqa: E402
from tests._harness import load_tool  # noqa: E402

from .test_sm_policy_pipeline import games  # noqa: E402, F401
from .test_sm_selfplay import pool, served  # noqa: E402, F401

encode_dataset = load_tool("encode_dataset")
encode_sm_policy = load_tool("encode_sm_policy")
encode_vpq = load_tool("encode_vpq")
train_vpq = load_tool("train_vpq")

VALUE_COLUMNS = (
    "outcome",
    "game",
    "turn",
    "search_value",
    "hp_share",
    "kind",
    "foe",
    "foe_search_value",
    "full_search",
)
FLAGS = {
    "properties": [],
    "no-properties": ["--no-properties"],
    "full-legal": ["--full-legal"],
    "full-legal-no-properties": ["--full-legal", "--unsearched-regret", "0.25", "--no-properties"],
}


def _args(**overrides: object) -> argparse.Namespace:
    args = argparse.Namespace(
        kinds=None, limit=0, force=True, regulation=None, chunk=4096, engine="rust", jobs=1
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _old_policy(directory: Path, played, out: Path, flags: list[str]) -> Path:  # noqa: ANN001
    regulation = played.reg.meta.format_id
    encode_sm_policy.main(["--dir", str(directory), "--out", str(out), "--regulation", regulation, *flags])
    return out


def _new(directory: Path, played, tmp: Path, flags: list[str], *, value: bool = True) -> dict:  # noqa: ANN001
    regulation = played.reg.meta.format_id
    argv = ["--dir", str(directory), "--out-policy", str(tmp / "new.vpqp"), "--regulation", regulation]
    if value:
        argv += ["--out-value", str(tmp / "new.npz")]
    return encode_vpq.main([*argv, "--jobs", "2", *flags])


@pytest.fixture(scope="module")
def old_value(games, tmp_path_factory) -> Path:  # noqa: ANN001, F811
    encode_dataset.encode_dir(games, _args())
    out = tmp_path_factory.mktemp("oldvalue") / "old.npz"
    out.write_bytes(encode_dataset.shard_path(games).read_bytes())
    return out


@pytest.mark.parametrize("name", list(FLAGS))
def test_one_pass_writes_both_encoders_bytes(games, pool, old_value, tmp_path, name) -> None:  # noqa: ANN001, F811
    flags = FLAGS[name]
    old_path = _old_policy(games, pool, tmp_path / "old.npz", flags)
    got = _new(games, pool, tmp_path, flags)
    with np.load(old_path, allow_pickle=False) as z:
        old = {k: z[k] for k in z.files}
    new = policy_file.read(got["out_policy"])
    assert isinstance(new["mon"], np.memmap)
    assert set(new) == set(old) | {"value_row"}
    for key, want in old.items():
        if key == "meta_json":
            continue
        have = np.asarray(new[key])
        assert have.dtype == want.dtype and have.shape == want.shape, key
        assert have.tobytes() == want.tobytes(), key
    old_meta, new_meta = json.loads(str(old["meta_json"])), json.loads(str(new["meta_json"]))
    for key in (
        "format_id",
        "games",
        "fullSearchMoves",
        "views",
        "shared",
        "featuresRefused",
        "unknown_volatiles",
        "fullLegal",
        "unsearchedRegret",
    ):
        assert new_meta[key] == old_meta[key], key
    assert new_meta["views"] > 0
    # The value rows: encode_dataset.py's, bit for bit.
    a, b = load_dataset(old_value, cache=False), load_dataset(Path(got["out_value"]), cache=False)
    for key in ("species", "ability", "item", "moves", "mon", "mask", "side", "field"):
        assert np.array_equal(np.asarray(getattr(a.encoded, key)), np.asarray(getattr(b.encoded, key))), key
    for key in VALUE_COLUMNS:
        x, y = np.asarray(getattr(a, key)), np.asarray(getattr(b, key))
        assert x.dtype == y.dtype and x.tobytes() == y.tobytes(), key
    assert a.foe_names == b.foe_names and a.encoded.unknown_volatiles == b.encoded.unknown_volatiles
    # Each view's value row is its own decision: the same encoding, a full search, its game.
    row = np.asarray(new["value_row"])
    for key in ("species", "mon", "side", "field"):
        assert np.array_equal(np.asarray(getattr(b.encoded, key))[row], np.asarray(new[key])), key
    assert np.asarray(b.full_search)[row].all()
    assert np.array_equal(np.asarray(b.game)[row], np.asarray(new["game_id"]))


def test_one_dir_writes_the_shard_encode_dataset_reads(games, pool, tmp_path, capsys) -> None:  # noqa: ANN001, F811
    got = _new(games, pool, tmp_path, [], value=False)
    assert Path(got["out_value"]) == encode_dataset.shard_path(games)
    capsys.readouterr()
    _dataset, have = encode_dataset.encode_dir(
        games, _args(force=False, regulation=pool.reg.meta.format_id), load=False
    )
    assert "shard is current" in capsys.readouterr().out
    assert have["games"] == got["games"]


def test_the_policy_file_reads_back_and_converts(games, pool, tmp_path) -> None:  # noqa: ANN001, F811
    old_path = _old_policy(games, pool, tmp_path / "old.npz", ["--full-legal"])
    converted = tmp_path / "converted.vpqp"
    policy_file.from_npz(old_path, converted)
    assert policy_file.is_policy_file(converted) and not policy_file.is_policy_file(old_path)
    with np.load(old_path, allow_pickle=False) as z:
        old = {k: z[k] for k in z.files}
    for mmap in (True, False):
        back = policy_file.read(converted, mmap=mmap)
        for key, want in old.items():
            if key != "meta_json":
                assert np.asarray(back[key]).tobytes() == want.tobytes() and back[key].dtype == want.dtype, (
                    key
                )
    header, start = policy_file.read_header(converted)
    assert start % 64 == 0 and all(int(a["offset"]) % 64 == 0 for a in header["arrays"])
    bad = tmp_path / "bad.vpqp"
    bad.write_bytes(converted.read_bytes().replace(b'"version":1', b'"version":9', 1))
    with pytest.raises(ValueError, match="version"):
        policy_file.read(bad)


def test_the_port_refuses_a_kind_filter_with_policy_out(tmp_path) -> None:
    from pokeuraou.regulation import load_regulation

    engine_client.require_current_binary()
    reg = load_regulation("gen9championsvgc2026regmc").source
    done = subprocess.run(
        [
            str(engine_client.binary_path()),
            "encode-games",
            str(reg),
            "--policy-out",
            str(tmp_path / "x"),
            "--kind",
            "selfplay",
            "--",
            str(tmp_path / "none.jsonl"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 2 and "--kind" in done.stderr


# --------------------------------------------------------------------------------------
# train_vpq.py reads the file


@pytest.fixture(scope="module")
def both(games, pool, tmp_path_factory) -> dict[str, Path]:  # noqa: ANN001, F811
    tmp = tmp_path_factory.mktemp("both")
    _old_policy(games, pool, tmp / "old.npz", ["--full-legal"])
    _new(games, pool, tmp, ["--full-legal"])
    return {"npz": tmp / "old.npz", "vpqp": tmp / "new.vpqp", "value": tmp / "new.npz"}


def _as_lists(views, targets) -> tuple:  # noqa: ANN001
    """`views` as `q_train.Views` holds them (lists per view), for the per-view loop."""
    plain = SimpleNamespace(
        encoded=views.encoded,
        acts0=list(views.acts0),
        acts1=list(views.acts1),
        feats0=None if views.feats0 is None else list(views.feats0),
        feats1=None if views.feats1 is None else list(views.feats1),
    )
    return plain, {k: (list(v) if isinstance(v, train_vpq.Ragged) else v) for k, v in targets.items()}


def test_policy_data_reads_both_formats_alike(pool, both) -> None:  # noqa: ANN001, F811
    encoder = Encoder(pool.reg)
    old = train_vpq.PolicyData(both["npz"], encoder, features=True)
    new = train_vpq.PolicyData(both["vpqp"], encoder, features=True)
    assert new.mapped and not old.mapped and len(old) == len(new) > 0
    for key in train_vpq.ENCODED:
        assert np.array_equal(old.encoded[key], new.encoded[key]), key
    for key in ("game", "turn", "shared"):
        assert np.array_equal(old.meta[key], new.meta[key]), key
    for v in range(len(old)):
        for a, b in (
            (old.acts0, new.acts0),
            (old.acts1, new.acts1),
            (old.feats0, new.feats0),
            (old.feats1, new.feats1),
        ):
            assert np.array_equal(a[v], b[v])
        for key in ("x", "y", "r0", "r1"):
            assert np.array_equal(old.targets[key][v], new.targets[key][v])
    assert np.array_equal(old.split(0.5, 0)[0], new.split(0.5, 0)[0])


@pytest.mark.parametrize("properties", [True, False])
def test_a_batch_is_the_loops_and_its_gradients_the_same(pool, both, properties) -> None:  # noqa: ANN001, F811
    encoder = Encoder(pool.reg)
    old = train_vpq.PolicyData(both["npz"], encoder, features=properties)
    new = train_vpq.PolicyData(both["vpqp"], encoder, features=properties)
    index = np.arange(len(new))[::-1][: max(2, len(new) - 1)].copy()
    loop = train_vpq.policy_arrays(*_as_lists(old, old.targets), index, properties)
    fast = train_vpq.policy_arrays(new, new.targets, index, properties)
    for key, want in loop.items():
        if key == "batch":
            for name, array in want.items():
                assert array.dtype == fast["batch"][name].dtype and np.array_equal(
                    array, fast["batch"][name]
                ), name
        elif want is None:
            assert fast[key] is None
        else:
            assert want.dtype == fast[key].dtype and np.array_equal(want, fast[key]), key
    # The same loss and gradients from either file's batch.
    from pokeuraou import qhead

    table = qhead.padded_move_table(encoder) if properties else None
    grads = []
    for views in (old, new):
        torch.manual_seed(1)
        net = vpq.build_vpq(
            encoder,
            vpq.VPQConfig(properties=properties, dropout=0.0),
            ValueConfig(state_inputs=True, bind_inputs=True, dropout=0.0),
            table,
        )
        pb = train_vpq.policy_batch(views, views.targets, index, properties, "cpu")
        loss, _l0, _l1 = train_vpq.policy_loss(net, pb, 0.5, 100.0)
        loss.backward()
        grads.append(
            (
                float(loss.detach()),
                {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None},
            )
        )
    assert grads[0][0] == grads[1][0] and np.isfinite(grads[0][0])
    assert grads[0][1].keys() == grads[1][1].keys() and grads[0][1]
    for key, g in grads[0][1].items():
        assert torch.equal(g, grads[1][1][key]), key


def test_prefetch_hands_back_the_batch_asked_for(pool, both) -> None:  # noqa: ANN001, F811
    encoder = Encoder(pool.reg)
    views = train_vpq.PolicyData(both["vpqp"], encoder, features=True)
    batches = [np.array([0, 1]), np.array([1]), np.array([0])]
    prefetch = train_vpq.Prefetch(views, views.targets, True)
    try:
        for k in range(5):
            got = prefetch.take(batches[k % 3], batches[(k + 1) % 3])
            want = train_vpq.policy_arrays(views, views.targets, batches[k % 3], True)
            assert all(
                np.array_equal(got[key], want[key])
                for key in want
                if key != "batch" and want[key] is not None
            )
        # A batch not prefetched is made on the spot.
        assert np.array_equal(
            prefetch.take(np.array([1, 0]), None)["acts0"],
            train_vpq.policy_arrays(views, views.targets, np.array([1, 0]), True)["acts0"],
        )
    finally:
        prefetch.close()


def test_train_vpq_on_the_mapped_file_is_the_npz_run(pool, both, tmp_path) -> None:  # noqa: ANN001, F811
    runs = {}
    for kind in ("npz", "vpqp"):
        got = train_vpq.main(
            [
                "--policy-data",
                str(both[kind]),
                "--data",
                str(both["value"]),
                "--out",
                str(tmp_path / f"{kind}.pt"),
                "--regulation",
                pool.reg.meta.format_id,
                "--epochs",
                "2",
                "--batch",
                "4",
                "--policy-batch",
                "4",
                "--holdout",
                "0.5",
                "--device",
                "cpu",
                "--no-cuda-graph",
                "--seed",
                "3",
            ]
        )
        runs[kind] = got["history"]
    keys = ("trainValue", "trainPolicy", "policySteps", "policyCE", "top8", "valueLoss")
    for a, b in zip(runs["npz"], runs["vpqp"], strict=True):
        assert all(a[k] == b[k] for k in keys), (a, b)


def test_policy_file_read_validates_schema_bounds_and_overlaps(tmp_path) -> None:  # noqa: ANN001
    """SF5: policy_file.read rejects mismatched dtypes, truncated data, and overlapping spans."""
    import json
    import struct

    def _write_raw(p, header_dict: dict, body: bytes) -> None:  # noqa: ANN001
        text = json.dumps(header_dict).encode("utf-8")
        start = policy_file._align(16 + len(text))  # noqa: SLF001
        p.write_bytes(
            policy_file.MAGIC + struct.pack("<Q", len(text)) + text + b"\0" * (start - 16 - len(text)) + body
        )

    # Wrong dtype for known column acts0 (expects <i2).
    bad_dtype = tmp_path / "bad_dtype.vpqp"
    _write_raw(
        bad_dtype,
        {
            "format": policy_file.FORMAT,
            "version": policy_file.VERSION,
            "arrays": [{"name": "acts0", "dtype": "<f8", "shape": [2], "offset": 0, "bytes": 16}],
            "meta": {},
        },
        b"\0" * 16,
    )
    with pytest.raises(ValueError, match="dtype"):
        policy_file.read(bad_dtype, mmap=False)

    # Truncated file (OOB end).
    trunc = tmp_path / "trunc.vpqp"
    _write_raw(
        trunc,
        {
            "format": policy_file.FORMAT,
            "version": policy_file.VERSION,
            "arrays": [{"name": "n0", "dtype": "<i4", "shape": [4], "offset": 0, "bytes": 16}],
            "meta": {},
        },
        b"\0" * 8,
    )
    with pytest.raises(ValueError, match="exceeds file size"):
        policy_file.read(trunc, mmap=False)

    # Overlapping arrays.
    overlap = tmp_path / "overlap.vpqp"
    _write_raw(
        overlap,
        {
            "format": policy_file.FORMAT,
            "version": policy_file.VERSION,
            "arrays": [
                {"name": "n0", "dtype": "<i4", "shape": [32], "offset": 0, "bytes": 128},
                {"name": "n1", "dtype": "<i4", "shape": [16], "offset": 64, "bytes": 64},
            ],
            "meta": {},
        },
        b"\0" * 128,
    )
    with pytest.raises(ValueError, match="overlap"):
        policy_file.read(overlap, mmap=False)


def test_policy_data_refuses_zero_views(pool, tmp_path) -> None:  # noqa: ANN001, F811
    """SF4: PolicyData rejects an empty 0-view policy file cleanly."""
    from pokeuraou.encode import ENCODING_REVISION

    encoder = Encoder(pool.reg)
    empty = tmp_path / "empty.vpqp"
    policy_file.write(
        empty,
        {
            "game_id": np.zeros(0, dtype=np.int64),
            "n0": np.zeros(0, dtype=np.int32),
            "n1": np.zeros(0, dtype=np.int32),
        },
        {
            "encoding_revision": ENCODING_REVISION,
            "vocab_fingerprint": encoder.vocab.fingerprint(),
            "properties": False,
        },
    )
    with pytest.raises(ValueError, match="0 policy views"):
        train_vpq.PolicyData(empty, encoder, features=False)
