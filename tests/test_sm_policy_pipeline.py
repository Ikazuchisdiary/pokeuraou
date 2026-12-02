"""Milestone 2B-2: M-SM self-play records train a VPQ directly (`--policy-data`).

Two tiny M-SM games (`test_sm_selfplay`'s worker on the exact VPQ stand-in, ``fullSims`` 8,
``fastSims`` 4, ``pFull`` 0.5) go through the whole road, on the CPU:

- `tools/encode_dataset.py` writes ``full_search`` as the records' ``fullSearch`` (False on
  replacements), the same bytes from the port (``--engine rust``) as from the Python loop, and
  no ``full_search`` member at all for games that do not record it (a legacy pool's shard is
  the bytes it was);
- `concat_datasets`, `save_dataset` / `load_dataset` and the streamed join (`write_joined`)
  pad a legacy shard's rows with False beside an M-SM shard's;
- `tools/encode_sm_policy.py` writes one view per full search with a target, its menus as
  `qhead.encode_actions` codes, strategies that sum to 1, regrets >= 0, game ids that split
  without overlap, and with ``--properties`` the port's `qfeatures` bit for bit;
- `tools/train_vpq.py --policy-data` trains (eager on the CPU, an EMA, with and without
  properties) with the value mixed toward the search value on full-search rows only, and the
  file loads; ``--shards`` with ``--policy-data`` is refused.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch", reason="the dataset and the VPQ need the optional learn group")

from pokeuraou import vpq  # noqa: E402
from pokeuraou.actions import side_actions  # noqa: E402
from pokeuraou.encode import Encoder  # noqa: E402
from pokeuraou.position import Position  # noqa: E402
from pokeuraou.qhead import encode_actions, port_features  # noqa: E402
from pokeuraou.value import concat_datasets, load_dataset, save_dataset  # noqa: E402
from tests._harness import load_tool  # noqa: E402
from tests.test_encode_games_port import _differing, _members  # noqa: E402

from .test_sm_selfplay import _config, _play, pool, served  # noqa: E402, F401

encode_dataset = load_tool("encode_dataset")
encode_sm_policy = load_tool("encode_sm_policy")
train_vpq = load_tool("train_vpq")


def _args(**overrides: object) -> argparse.Namespace:
    args = argparse.Namespace(
        kinds=None, limit=0, force=True, regulation=None, chunk=4096, engine="rust", jobs=1
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def _records(directory: Path) -> list[dict]:
    """The finished games in the order `encode_dataset.py` reads them."""
    out = []
    for path in sorted(directory.glob("*.jsonl")):
        for line in path.read_bytes().decode("utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if record.get("outcome") is not None:
                    out.append(record)
    return out


@pytest.fixture(scope="module")
def games(pool, served, tmp_path_factory) -> Path:  # noqa: ANN001, F811
    tmp = tmp_path_factory.mktemp("smgames")
    config, _built = _config(pool, served, tmp)
    directory = tmp / "games"
    directory.mkdir()
    _play(config, served, directory / "games-worker0.jsonl")
    assert _records(directory), "no game finished"
    return directory


@pytest.fixture(scope="module")
def legacy(games, tmp_path_factory) -> Path:  # noqa: ANN001
    """The same games without the M-SM keys: what a pool before M-SM self-play records."""
    directory = tmp_path_factory.mktemp("legacy") / "games"
    directory.mkdir()
    lines = []
    for record in _records(games):
        for decision in record["decisions"]:
            decision.pop("fullSearch", None)
            decision.pop("policyTarget", None)
        lines.append(json.dumps(record, ensure_ascii=False) + "\n")
    (directory / "games-worker0.jsonl").write_bytes("".join(lines).encode("utf-8"))
    return directory


@pytest.fixture(scope="module")
def shard(games, tmp_path_factory) -> Path:  # noqa: ANN001
    """The M-SM games' shard, from the port, kept for the later tests."""
    encode_dataset.encode_dir(games, _args())
    out = tmp_path_factory.mktemp("shard") / "sm.npz"
    out.write_bytes(encode_dataset.shard_path(games).read_bytes())
    return out


def _full_moves(records: list[dict]) -> list[tuple[int, dict]]:
    return [
        (g, d)
        for g, r in enumerate(records)
        for d in r["decisions"]
        if d["kind"] == "move" and d.get("fullSearch") and "policyTarget" in d
    ]


# --------------------------------------------------------------------------------------
# 1. encode_dataset: full_search, both engines


def test_both_engines_write_full_search_as_recorded(games: Path, tmp_path: Path) -> None:
    records = _records(games)
    wanted = np.array([bool(d.get("fullSearch", False)) for r in records for d in r["decisions"]])
    assert wanted.any() and not wanted.all(), "the playout cap drew both kinds of turn"
    written = {}
    for engine in ("python", "rust"):
        dataset, _meta = encode_dataset.encode_dir(games, _args(engine=engine))
        assert dataset.full_search.dtype == np.bool_
        assert np.array_equal(dataset.full_search, wanted), engine
        assert not dataset.full_search[dataset.kind == 1].any(), "a replacement is never a full search"
        shard = encode_dataset.shard_path(games)
        written[engine] = _members(shard)
        shard.rename(tmp_path / f"{engine}.npz")
    assert "full_search" in written["rust"]
    assert _differing(written["python"], written["rust"]) == []


def test_a_pool_without_full_search_writes_no_column(legacy: Path, tmp_path: Path) -> None:
    written = {}
    for engine in ("python", "rust"):
        dataset, _meta = encode_dataset.encode_dir(legacy, _args(engine=engine))
        assert len(dataset.full_search) == 0
        shard = encode_dataset.shard_path(legacy)
        written[engine] = _members(shard)
        shard.rename(tmp_path / f"{engine}.npz")
    assert "full_search" not in written["rust"]
    assert _differing(written["python"], written["rust"]) == []


def test_a_cached_shard_without_the_column_is_stale_for_m_sm_games(games: Path) -> None:
    encode_dataset.encode_dir(games, _args())
    cache = encode_dataset.shard_path(games)
    assert not encode_dataset._lacks_full_search(cache, games, encode_dataset.sources_of(games))  # noqa: SLF001
    with np.load(cache, allow_pickle=False) as data:
        members = {k: data[k] for k in data.files if k != "full_search"}
    np.savez_compressed(cache, **members)
    assert encode_dataset._lacks_full_search(cache, games, encode_dataset.sources_of(games))  # noqa: SLF001
    dataset, _meta = encode_dataset.encode_dir(games, _args(force=False))
    assert len(dataset.full_search) == len(dataset)
    cache.unlink()


# --------------------------------------------------------------------------------------
# 2. joining a legacy shard with an M-SM one


def test_a_legacy_shard_joins_an_m_sm_shard_as_false(legacy: Path, shard: Path, tmp_path: Path) -> None:
    encode_dataset.encode_dir(legacy, _args())
    old = tmp_path / "legacy.npz"
    old.write_bytes(encode_dataset.shard_path(legacy).read_bytes())
    a, b = load_dataset(old, cache=False), load_dataset(shard, cache=False)
    assert len(a.full_search) == 0 and len(b.full_search) == len(b)
    joined = concat_datasets([a, b])
    assert len(joined.full_search) == len(a) + len(b)
    assert not joined.full_search[: len(a)].any()
    assert np.array_equal(joined.full_search[len(a) :], b.full_search)
    assert len(concat_datasets([a, a]).full_search) == 0
    # Written and read back; and the streamed join writes the in-memory join's members.
    memory = tmp_path / "memory.npz"
    save_dataset(memory, joined, meta={})
    assert np.array_equal(load_dataset(memory, cache=False).full_search, joined.full_search)
    streamed = tmp_path / "streamed.npz"
    encode_dataset.write_joined(streamed, encode_dataset.join_small([old, shard]), {})
    assert _differing(_members(memory), _members(streamed)) == []
    legacy_only = tmp_path / "legacy-only.npz"
    encode_dataset.write_joined(legacy_only, encode_dataset.join_small([old, old]), {})
    assert "full_search" not in _members(legacy_only)


# --------------------------------------------------------------------------------------
# 3. encode_sm_policy


@pytest.fixture(scope="module")
def policy(games, pool, tmp_path_factory) -> dict[bool, Path]:  # noqa: ANN001, F811
    tmp = tmp_path_factory.mktemp("policy")
    out = {}
    for properties in (True, False):
        path = tmp / f"policy-{properties}.npz"
        encode_sm_policy.main(
            [
                "--dir",
                str(games),
                "--out",
                str(path),
                "--regulation",
                pool.reg.meta.format_id,
                "--properties" if properties else "--no-properties",
            ]
        )
        out[properties] = path
    return out


@pytest.mark.parametrize("properties", [True, False])
def test_the_policy_views_are_the_full_searches_targets(games, pool, policy, properties) -> None:  # noqa: ANN001, F811
    records = _records(games)
    full = _full_moves(records)
    encoder = Encoder(pool.reg)
    with np.load(policy[properties], allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    n = len(full)
    assert n > 0 and len(data["game_id"]) == n
    assert data["n0"].sum() == len(data["acts0"]) == len(data["x"]) == len(data["r0"])
    assert data["n1"].sum() == len(data["acts1"]) == len(data["y"]) == len(data["r1"])
    assert data["acts0"].shape[1:] == (2, 7) and data["acts1"].shape[1:] == (2, 7)
    assert bool(data["properties"]) is properties
    assert int(data["encoding_revision"]) == encode_sm_policy.ENCODING_REVISION
    assert str(data["vocab_fingerprint"]) == encoder.vocab.fingerprint()
    assert ("feats0" in data) is properties and ("feats1" in data) is properties
    s0 = np.concatenate([[0], np.cumsum(data["n0"])])
    s1 = np.concatenate([[0], np.cumsum(data["n1"])])
    for v, (game, decision) in enumerate(full):
        target = decision["policyTarget"]
        assert int(data["game_id"][v]) == game
        assert bool(data["shared"][v]) == bool(target["shared"])
        x, y = data["x"][s0[v] : s0[v + 1]], data["y"][s1[v] : s1[v + 1]]
        assert abs(x.sum() - 1.0) < 1e-9 and abs(y.sum() - 1.0) < 1e-9
        assert (data["r0"][s0[v] : s0[v + 1]] >= 0).all() and (data["r1"][s1[v] : s1[v + 1]] >= 0).all()
        assert data["v0"][v] == target["side0"]["value"] and data["v1"][v] == target["side1"]["value"]
        pos = Position.from_json(decision["position"])
        menus = []
        for side, start in ((0, s0), (1, s1)):
            legal = {a.to_choice(): a for a in side_actions(pool.reg, pos, side)}
            menu = [legal[c] for c in target[f"side{side}"]["choices"]]
            menus.append(menu)
            codes = encode_actions(encoder.vocab, pos, side, menu)
            assert np.array_equal(data[f"acts{side}"][start[v] : start[v + 1]], codes)
        encoded = encoder.encode_positions([pos])
        for name in train_vpq.ENCODED:
            assert np.array_equal(data[name][v], getattr(encoded, name)[0]), name
        if properties and v < 6:
            got = port_features(pool.reg, pos, (menus[0], menus[1]))
            assert got is not None
            assert np.array_equal(data["feats0"][s0[v] : s0[v + 1]], got[0])
            assert np.array_equal(data["feats1"][s1[v] : s1[v + 1]], got[1])
    # The split is by game: no game on both sides.
    views = train_vpq.PolicyData(policy[properties], encoder, features=properties)
    train, held = views.split(0.5, 0)
    assert len(train) and len(held) and len(train) + len(held) == n
    assert not set(views.meta["game"][train].tolist()) & set(views.meta["game"][held].tolist())


def test_policy_data_refuses_a_mismatched_file(pool, policy, tmp_path) -> None:  # noqa: ANN001, F811
    encoder = Encoder(pool.reg)
    with pytest.raises(SystemExit, match="no action features"):
        train_vpq.PolicyData(policy[False], encoder, features=True)
    # --no-properties ignores features that are there.
    assert train_vpq.PolicyData(policy[True], encoder, features=False).feats0 is None
    with np.load(policy[False], allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    data["vocab_fingerprint"] = np.asarray("not-this-vocabulary")
    other = tmp_path / "other.npz"
    np.savez(other, **data)
    with pytest.raises(SystemExit, match="vocabulary"):
        train_vpq.PolicyData(other, encoder, features=False)
    data["vocab_fingerprint"] = np.asarray(encoder.vocab.fingerprint())
    data["encoding_revision"] = np.asarray(-1)
    np.savez(other, **data)
    with pytest.raises(SystemExit, match="revision"):
        train_vpq.PolicyData(other, encoder, features=False)


# --------------------------------------------------------------------------------------
# 4. train_vpq --policy-data


def test_the_search_value_target_mixes_full_search_rows_only(shard: Path) -> None:
    dataset = load_dataset(shard, cache=False)
    full = dataset.full_search
    assert full.any() and not full.all()
    fitted, mixed, which = train_vpq.search_value_target(dataset, 0.5, True)
    assert mixed == int(full.sum()) and which == "full-search rows"
    own = dataset.search_value.astype(np.float64)
    foe = dataset.foe_search_value.astype(np.float64)
    v_s = np.where(np.isfinite(foe), 0.5 * (own + foe), own)
    want = np.where(full, 0.5 * dataset.outcome + 0.5 * v_s, dataset.outcome).astype(np.float32)
    assert np.array_equal(fitted, want)
    assert np.array_equal(fitted[~full], dataset.outcome[~full])
    every, count, _which = train_vpq.search_value_target(dataset, 0.5, False)
    assert count == len(dataset) and not np.array_equal(every, fitted)
    assert np.array_equal(train_vpq.search_value_target(dataset, 0.0, True)[0], dataset.outcome)


@pytest.mark.parametrize("properties", [True, False])
def test_train_vpq_trains_on_policy_data(pool, policy, shard, tmp_path, properties) -> None:  # noqa: ANN001, F811
    out = tmp_path / "vpq.pt"
    got = train_vpq.main(
        [
            "--policy-data",
            str(policy[properties]),
            "--data",
            str(shard),
            "--out",
            str(out),
            "--regulation",
            pool.reg.meta.format_id,
            "--search-value-weight",
            "0.5",
            "--average",
            "ema",
            "--keep",
            "last",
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
            "--properties" if properties else "--no-properties",
        ]
    )
    history = got["history"]
    assert len(history) == 2
    for h in history:
        assert np.isfinite(h["trainValue"]) and np.isfinite(h["trainPolicy"]) and h["policySteps"] > 0
        assert np.isfinite(h["policyCE"]) and np.isfinite(h["valueLoss"])
    assert got["averaged"]["kind"] == "ema" and np.isfinite(got["averaged"]["policyCE"])
    net = vpq.load_vpq(out)
    assert net.config.properties is properties
    assert net.meta["args"]["policy_data"] == str(policy[properties])


def test_train_vpq_takes_one_policy_source(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    out = str(tmp_path / "x.pt")
    for argv, why in (
        (["--shards", "a", "--policy-data", "b", "--out", out], "exactly one of --shards and --policy-data"),
        (["--out", out], "exactly one of --shards and --policy-data"),
        (
            ["--policy-data", "b", "--data", "d", "--target-file", "t", "--search-value-weight", "0.5",
             "--out", out],
            "--target-file",
        ),
        (["--policy-data", "b", "--search-value-weight", "0.5", "--out", out], "needs --data"),
        (["--policy-data", "b", "--data", "d", "--search-value-weight", "1.5", "--out", out], "in [0, 1]"),
    ):
        with pytest.raises(SystemExit):
            train_vpq.parse(argv)
        err = capsys.readouterr().err
        assert why in err, (why, err)
