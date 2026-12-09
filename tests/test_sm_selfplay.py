"""Milestone 2B-1: M-SM self-play in the generation worker (`pokeuraou-engine selfplay-worker`).

With ``--sm`` each move node is an M-SM read per side (`rust/src/playgame.rs`' `decide_sm`, in the
worker's own process): the menus and the priors are the VPQ arm's, the budget KataGo's playout cap
(a turn is a full search with probability ``pFull``, drawn from the keyed stream
``default_rng([seed, game, 6, turn])``, else a fast one), and a full search's turn records each
side's root menu, equilibrium strategy, losses and value (``policyTarget``). On the tests' own
inference server (a leaf of HP share, the exact VPQ stand-in, no GPU) these tests hold:

- **the records**: every move decision says ``fullSearch``; ``policyTarget`` is there exactly on a
  full search's turn; each side's strategy is the one it played (``ownPolicy`` / ``foePolicy``),
  sums to 1, its losses are >= 0 and 0 on its support, its value the decision's values; every
  choice is a legal action of the decision's position that `qhead.encode_actions` encodes;
- **the playout cap is the keyed stream's**: a turn's ``fullSearch`` is numpy's
  ``default_rng([seed, game, 6, turn]).random() < pFull`` (a turn with one action a side is never
  searched), with information sets off and on;
- **a seed is a set of games**: the same seed writes the same records; another seed other games;
- **a config without ``--sm`` is the one before it** (no ``sm``, a Q, no ``fullSearch`` written);
- the records read through `tools/encode_dataset.py` (with the learn group's torch).

The open game is gone (IKA-460: every game hides the bench), so "open" here is the turn where
neither side has a bench left unseen: one read of side 0 answers both sides (``shared``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from pokeuraou import rustworker, vpq
from pokeuraou.actions import side_actions
from pokeuraou.encode import Encoder
from pokeuraou.inference import RemoteValue
from pokeuraou.position import Position
from pokeuraou.qhead import encode_actions

from ._exact_standins import ExactVPStub
from ._served import serve
from .test_poolplay import _variants, _write_pool
from .test_rust_worker import LEAF, _leaf_model, _loaded

GAMES = 2
SEED = 4581
#: Small reads: the shape of the records is what is tested, not the search's strength.
SM = {"sm": True, "sm_full_sims": 8, "sm_fast_sims": 4, "sm_p_full": 0.5, "sm_batch": 4,
      "sm_vp_temp": 0.5, "sm_is": "off", "sm_is_align": 4, "sm_record_policy": True}


@pytest.fixture(scope="module")
def pool(tmp_path_factory):  # noqa: ANN001, ANN201
    return _loaded(_write_pool(tmp_path_factory.mktemp("pool") / "p.json", _variants()))


@pytest.fixture(scope="module")
def served(pool):  # noqa: ANN001, ANN201
    encoder = Encoder(pool.reg)
    server, address = serve({"value": _leaf_model(encoder)}, arms={"value": ["stub.pt"]},
                            vp_models={"vpq": ExactVPStub(encoder.vocab.fingerprint())})
    yield address
    server.shutdown()
    server.server_close()


def _args(address: str, **changed) -> Namespace:  # noqa: ANN003
    base = dict(inference=address, rank_leaf=False, rank_fill="refs1", seed=SEED, max_turns=40,
                explore_epsilon=0.25, explore_temperature=0.5, limit=4, **SM)
    base.update(changed)
    return Namespace(**base)


def _config(pool, address: str, tmp: Path, **changed) -> tuple[Path, dict]:  # noqa: ANN001, ANN003
    encoder = Encoder(pool.reg)
    leaf = RemoteValue(address, "value", encoder)
    vp = vpq.RemoteVP(address, "vpq", encoder)
    try:
        config = rustworker.build_config(_args(address, **changed), pool, leaf, LEAF, {}, None,
                                         tmp / "store", vp=vp)
    finally:
        leaf.close()
        vp.close()
    path = tmp / "worker-config.json"
    rustworker.write_config(config, path)
    return path, config


def _play(config: Path, address: str, out: Path, *, first: int = 0, games: int = GAMES) -> str:
    done = subprocess.run(  # noqa: S603
        rustworker.command(config, address, out, first_game=first, games=games),
        capture_output=True, text=True, timeout=900, check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "handoffs 0" in done.stderr, done.stderr
    return done.stdout + done.stderr


def _rows(out: Path) -> list[dict]:
    rows = [json.loads(line) for line in out.read_bytes().decode("utf-8").splitlines() if line]
    return sorted(rows, key=lambda r: r["gameIndex"])


def _moves(rows: list[dict]) -> list[tuple[dict, dict]]:
    return [(row, d) for row in rows for d in row["decisions"] if d["kind"] == "move"]


def _expected_full(seed: int, game: int, turn: int, p_full: float) -> bool:
    """`KeyedRng::pcap_draw`: numpy's ``default_rng([seed, game, 6, turn])``'s first draw."""
    return bool(np.random.default_rng([seed, game, 6, max(turn, 0)]).random() < p_full)


def _check_side(reg, encoder, decision: dict, side: int, target: dict) -> None:  # noqa: ANN001
    menu = decision["ownActions"] if side == 0 else decision["foeActions"]
    played = decision["ownPolicy"] if side == 0 else decision["foePolicy"]
    assert target["choices"] == menu
    strategy = np.asarray(target["strategy"], dtype=np.float64)
    regret = np.asarray(target["regret"], dtype=np.float64)
    assert strategy.shape == regret.shape == (len(menu),)
    assert abs(strategy.sum() - 1.0) < 1e-9, strategy
    assert (strategy >= -1e-12).all() and (regret >= 0.0).all(), (strategy, regret)
    assert (regret[strategy > 1e-6] < 1e-6).all(), (strategy, regret)
    assert np.array_equal(strategy, np.asarray(played, dtype=np.float64)), "not the played strategy"
    assert 0.0 <= target["value"] <= 1.0
    pos = Position.from_json(decision["position"])
    legal = {a.to_choice(): a for a in side_actions(reg, pos, side)}
    assert all(c in legal for c in menu), [c for c in menu if c not in legal]
    codes = encode_actions(encoder.vocab, pos, side, [legal[c] for c in menu])
    assert codes.shape == (len(menu), 2, 7)
    assert (codes[:, 0, 0] >= 0).all(), "every action's first slot is encoded"


@pytest.mark.parametrize("info_set", ["off", "on"])
def test_sm_games_record_the_playout_cap_and_full_search_targets(pool, served, tmp_path, info_set) -> None:  # noqa: ANN001
    config, built = _config(pool, served, tmp_path, sm_is=info_set)
    node = built["node"]
    assert built["q"] is None and "qServer" not in node
    assert node["sm"]["prior"] == "vp" and node["sm"]["fullSims"] == 8 and node["sm"]["fastSims"] == 4
    assert node["sm"].get("infoSet", False) == (info_set == "on")
    log = _play(config, served, tmp_path / "g.jsonl")
    assert "  sm: " in log and "full searches" in log, log
    rows = _rows(tmp_path / "g.jsonl")
    assert rows, "no game finished"
    encoder = Encoder(pool.reg)
    fulls = fasts = shared = 0
    for row, decision in _moves(rows):
        assert row["sm"]["fullSims"] == 8 and row["sm"]["vpModel"] == ["vpq-exact-stub"]
        full = decision["fullSearch"]
        trivial = len(decision["ownActions"]) == 1 and len(decision["foeActions"]) == 1
        expected = not trivial and _expected_full(SEED, row["gameIndex"], decision["turn"], 0.5)
        assert full == expected, (row["gameIndex"], decision["turn"], full)
        assert ("policyTarget" in decision) == full
        if not full:
            fasts += 1
            continue
        fulls += 1
        target = decision["policyTarget"]
        shared += bool(target["shared"])
        _check_side(pool.reg, encoder, decision, 0, target["side0"])
        _check_side(pool.reg, encoder, decision, 1, target["side1"])
        assert decision["searchValue"] == target["side0"]["value"]
        assert abs(decision["foeSearchValue"] - (1.0 - target["side1"]["value"])) < 1e-12
    for row in rows:
        for decision in row["decisions"]:
            if decision["kind"] != "move":
                assert "fullSearch" not in decision and "policyTarget" not in decision
    assert fulls > 0 and fasts > 0, (fulls, fasts)
    print(f"info sets {info_set}: {fulls} full, {fasts} fast, {shared} shared")


def test_a_seed_is_the_same_sm_games_and_another_seed_other_games(pool, served, tmp_path) -> None:  # noqa: ANN001
    def strip(rows: list[dict]) -> list[dict]:
        return [{k: v for k, v in r.items() if k != "searchSeconds"} for r in rows]

    runs = {}
    for name, seed in (("a", SEED), ("b", SEED), ("other", SEED + 1)):
        directory = tmp_path / name
        config, _built = _config(pool, served, directory, seed=seed)
        _play(config, served, directory / "g.jsonl")
        runs[name] = strip(_rows(directory / "g.jsonl"))
    assert runs["a"] == runs["b"]
    cap = [[d["fullSearch"] for d in r["decisions"] if d["kind"] == "move"] for r in runs["a"]]
    other = [[d["fullSearch"] for d in r["decisions"] if d["kind"] == "move"] for r in runs["other"]]
    assert runs["a"] != runs["other"] and cap != other


def test_a_config_without_sm_is_the_one_before_it(pool, served, tmp_path) -> None:  # noqa: ANN001
    """Without ``--sm`` the flags write no ``sm`` and need the Q (`build_config` stops without
    one installed, as before), and `sm_argv` hands nothing on."""
    args = _args(served, sm=False)
    assert rustworker.sm_argv(args) == []
    assert rustworker.unsupported(_args(served, sm=False)) != []  # no --rank-leaf: refused, as before
    assert rustworker.unsupported(_args(served)) == []
    encoder = Encoder(pool.reg)
    leaf = RemoteValue(served, "value", encoder)
    try:
        with pytest.raises(RuntimeError, match="needs a Q"):
            rustworker.build_config(_args(served, sm=False, rank_leaf=True, rank_fill="q-nocover"),
                                    pool, leaf, LEAF, {}, None, tmp_path / "store")
    finally:
        leaf.close()
    parsed = argparse.ArgumentParser()
    rustworker.add_sm_flags(parsed)
    flags = parsed.parse_args([])
    assert not flags.sm and flags.sm_record_policy and rustworker.sm_argv(flags) == []
    on = parsed.parse_args(["--sm", "--no-sm-record-policy", "--sm-is", "on"])
    assert parsed.parse_args(rustworker.sm_argv(on)) == on


def _alive(decision: dict) -> int:
    return sum(not mon["fainted"] for side in decision["position"]["sides"] for mon in side["pokemon"])


def test_the_endgame_flags_parse_validate_and_are_handed_on_only_when_set() -> None:
    parser = argparse.ArgumentParser()
    rustworker.add_sm_flags(parser)
    unset = parser.parse_args(["--sm"])
    assert (unset.sm_endgame_p_full, unset.sm_endgame_max_alive) == (None, 4)
    assert not [a for a in rustworker.sm_argv(unset) if "endgame" in a]
    # The count alone changes nothing: without a probability there is no endgame rule.
    alone = parser.parse_args(["--sm", "--sm-endgame-max-alive", "6"])
    assert rustworker.sm_argv(alone) == rustworker.sm_argv(unset)
    on = parser.parse_args(["--sm", "--sm-endgame-p-full", "1.0", "--sm-endgame-max-alive", "3"])
    assert (on.sm_endgame_p_full, on.sm_endgame_max_alive) == (1.0, 3)
    assert parser.parse_args(rustworker.sm_argv(on)) == on
    zero = parser.parse_args(["--sm", "--sm-endgame-p-full", "0"])
    assert "--sm-endgame-p-full" in rustworker.sm_argv(zero), "0 is set, not unset"
    for bad in (["--sm-endgame-p-full", "1.5"], ["--sm-endgame-p-full", "-0.1"],
                ["--sm-endgame-p-full", "nan"], ["--sm-endgame-max-alive", "0"]):
        with pytest.raises(SystemExit):
            parser.parse_args(["--sm", *bad])


def test_generation_hands_the_endgame_flags_to_its_workers_and_stays_in_step(tmp_path) -> None:  # noqa: ANN001
    from tests._harness import load_tool

    generate_queue = load_tool("generate_queue")
    parser = argparse.ArgumentParser()
    rustworker.add_sm_flags(parser)

    def command(*flags: str) -> list[str]:
        args = parser.parse_args(["--sm", *flags])
        vars(args).update(seed=1, limit=4, pool="p", hide_bench=True, value=None, q_model=None,
                          vp_model="v.pt")
        return generate_queue.config_command(args, "h:1", tmp_path, [])

    assert not [a for a in command() if "endgame" in a]
    argv = command("--sm-endgame-p-full", "0.75")
    assert argv[argv.index("--sm-endgame-p-full") + 1] == "0.75"
    assert argv[argv.index("--sm-endgame-max-alive") + 1] == "4"
    assert load_tool("agent_drift").worker_drift() == []


def test_the_endgame_keys_are_in_the_config_and_records_only_when_set(pool, served, tmp_path) -> None:  # noqa: ANN001
    keys = {"endgamePFull", "endgameMaxAlive"}
    _path, plain = _config(pool, served, tmp_path / "plain")
    _path, unset = _config(pool, served, tmp_path / "unset", sm_endgame_p_full=None,
                           sm_endgame_max_alive=4)
    _path, on = _config(pool, served, tmp_path / "on", sm_endgame_p_full=1.0, sm_endgame_max_alive=6)
    for built in (plain, unset):
        assert not keys & set(built["node"]["sm"])
        assert not keys & set(dict(built["record"])["sm"])
    assert dict(unset["record"])["sm"] == dict(plain["record"])["sm"]
    assert list(unset["node"]["sm"]) == list(plain["node"]["sm"])
    for held in (on["node"]["sm"], dict(on["record"])["sm"]):
        assert (held["endgamePFull"], held["endgameMaxAlive"]) == (1.0, 6)
    assert {k: v for k, v in on["node"]["sm"].items() if k not in keys | {"vpServer"}} == {
        k: v for k, v in plain["node"]["sm"].items() if k != "vpServer"}
    for bad in ({"sm_endgame_p_full": 1.5}, {"sm_endgame_p_full": 1.0, "sm_endgame_max_alive": 0}):
        with pytest.raises(SystemExit, match="--sm-endgame"):
            _config(pool, served, tmp_path / "bad", **bad)


def test_an_endgame_turn_takes_the_endgame_p_full(pool, served, tmp_path) -> None:  # noqa: ANN001
    """``pFull`` 0 and ``endgamePFull`` 1: the full searches are exactly the turns at or under
    ``endgameMaxAlive`` alive (but the turns with nothing to choose)."""
    config, _built = _config(pool, served, tmp_path, sm_p_full=0.0, sm_endgame_p_full=1.0,
                             sm_endgame_max_alive=6)
    _play(config, served, tmp_path / "g.jsonl")
    fulls = fasts = 0
    for row, decision in _moves(_rows(tmp_path / "g.jsonl")):
        assert row["sm"]["endgamePFull"] == 1.0 and row["sm"]["endgameMaxAlive"] == 6
        trivial = len(decision["ownActions"]) == 1 and len(decision["foeActions"]) == 1
        assert decision["fullSearch"] == (_alive(decision) <= 6 and not trivial), _alive(decision)
        assert ("policyTarget" in decision) == decision["fullSearch"]
        fulls += decision["fullSearch"]
        fasts += not decision["fullSearch"]
    assert fulls > 0 and fasts > 0, (fulls, fasts)


def test_sm_records_read_through_encode_dataset(pool, served, tmp_path) -> None:  # noqa: ANN001
    pytest.importorskip("torch", reason="the dataset needs the optional learn group")
    from tests._harness import load_tool

    encode_dataset = load_tool("encode_dataset")
    config, _built = _config(pool, served, tmp_path)
    directory = tmp_path / "games"
    directory.mkdir()
    _play(config, served, directory / "games-worker0.jsonl")
    rows = _rows(directory / "games-worker0.jsonl")
    args = argparse.Namespace(kinds=None, limit=0, force=True, regulation=None, chunk=4096,
                              engine="rust", jobs=1)
    dataset, _meta = encode_dataset.encode_dir(directory, args)
    assert len(dataset) == sum(len(r["decisions"]) for r in rows)
