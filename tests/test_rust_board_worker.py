"""IKA-458 stage 3.7: the board's worker is `pokeuraou-engine pool-match-worker`.

The board's Python loop (`tools/pool_match.py`'s, over `poolplay.pool_match_game`) was removed,
so these tests hold the Rust board worker by itself, on the tests' own inference server (two
leaves, hp-share and a Q of stand-ins, no GPU):

- **the records pair up**: for a board of two leaves and a board against hp-share, both seats of
  every game, the provenance naming the tested arm's side, each arm's leaf, width and selection
  in whichever side it sits, the same pair in both seats; every move node is solved per side
  (the positive control that the side's own node was played);
- **the null**: identical arms play the same game in both seats, and another seed other games;
- **the records cannot drift from their templates unseen**: every key of the generation worker's
  and the board worker's record templates is either a key the Rust worker fills per game (its
  `PER_GAME`, read from the source) or one this test names as the same for every game. A key
  `GameRecord.to_json` gains is neither, and this test fails until someone says which it is (a
  per-game key copied from the template would be the same in every record); an arm with
  generation's leaf and Q gets generation's node, budget and turn cap;
- **a flag the Rust board worker does not play stops the config** (`rustworker.board_unsupported`);
- **each arm plays its own settings, read off the games**: its Q (`--q-arm-named`: the tested
  side's turn-1 menu is the one of a board with one Q, the other side's moves), its store (each
  side's pick is in the support of its arm's solve), its executable (`--rust-binary`: the worker
  sends it the arm's nodes), its width (the widest menu of each side) and its leaf (the side of
  the inverted leaf loses every game). Each was shown to fail with the two arms' setting swapped
  in the config (records/IKA-458.md section 19).

Until stage 3.7 this file compared the Rust board's records with the Python board's key for key
(records/IKA-458.md sections 17.3 and 18).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest

from pokeuraou import rustworker
from pokeuraou.encode import Encoder
from pokeuraou.regulation import repo_root

from ._served import hp_share_model, model_of, serve
from .test_q_rank import _ServedStub
from .test_rust_worker import _leaf_model, pool  # noqa: F401 - the module's pool fixture

ROOT = repo_root()
GAMES = 3  # per seat

#: The template keys that are the same in every game of a run (the rest are `PER_GAME`).
STATIC_GENERATION = {
    "searchObjective", "searchLimit", "targetIsRealOutcome", "engine", "selectionSource",
    "information", "ranking", "rankView", "rankFill", "qModel", "qModelSha256",
}
STATIC_BOARD = STATIC_GENERATION - {"qModel", "qModelSha256"} | {
    "ownSelectionPolicy", "foeSelectionPolicy", "ownSelectionMixture", "foeSelectionMixture",
    "selectionValue", "provenance", "seatIndex", "qModel", "qModelSha256", "rustBinary",
}


def _per_game(source: str, name: str = "PER_GAME") -> set[str]:
    text = (ROOT / "rust" / "src" / source).read_bytes().decode("utf-8")
    block = re.search(rf"const {name}: &\[&str\] = &\[(.*?)\];", text, re.S)
    assert block, f"{source} has no {name}"
    return set(re.findall(r'"(\w+)"', block.group(1)))


@pytest.fixture(scope="module")
def served(pool):  # noqa: ANN001, ANN201, F811
    encoder = Encoder(pool.reg)
    base = _leaf_model(encoder)

    def other(arrays: dict, rows: int) -> np.ndarray:
        """Another leaf: the same order of positions, other values."""
        return 0.25 + 0.5 * base(arrays, rows)

    server, address = serve(
        {"value": base, "baseline": other, "hp-share": model_of(hp_share_model(encoder))},
        arms={"value": ["stub.pt"], "baseline": ["other.pt"], "hp-share": ["hp-share"]},
        q_models={"q": _ServedStub(encoder.vocab.fingerprint())},
    )
    yield address
    server.shutdown()
    server.server_close()


def _flags(pool_path: Path, address: str, tmp: Path, kind: str, games: int = GAMES) -> list[str]:
    flags = [
        "--pool", str(pool_path), "--inference", address, "--inference-arm", "value", "--q-arm", "q",
        "--hide-bench", "--limit", "4", "--baseline-limit", "3", "--rank-leaf", "--baseline-rank-leaf",
        "--seed", "4581", "--games", str(games), "--max-turns", "40",
        "--selection-store", str(tmp / "store-value"),
    ]
    if kind == "hp":
        return [*flags, "--baseline-hp-share"]
    if kind == "swapped":
        # The tested arm plays the inverted leaf, the other arm the plain one (IKA-470's control).
        flags[flags.index("--inference-arm") + 1] = "baseline"
        flags[flags.index("--selection-store") + 1] = str(tmp / "store-baseline")
        return [*flags, "--baseline-inference-arm", "value",
                "--baseline-selection-store", str(tmp / "store-value")]
    if kind == "same":
        flags[flags.index("--baseline-limit") + 1] = "4"
        return [*flags, "--baseline-inference-arm", "value"]
    return [*flags, "--baseline-inference-arm", "baseline",
            "--baseline-selection-store", str(tmp / "store-baseline")]


def _records(path: Path) -> dict[tuple[int, int], dict]:
    rows = [json.loads(line) for line in path.read_bytes().decode("utf-8").splitlines() if line]
    return {(r["gameIndex"], r["seatIndex"]): r for r in rows}


def _rust_board(flags: list[str], tmp: Path, address: str,
                games: int = GAMES) -> tuple[dict, dict, str]:
    config = tmp / "worker-config.json"
    made = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "tools" / "pool_match.py"), *flags,
         "--games-out", str(tmp / "rust.jsonl"), "--rust-config", str(config)],
        capture_output=True, text=True, timeout=300, check=False, cwd=str(ROOT),
    )
    assert made.returncode == 0, made.stderr
    out = tmp / "rust.jsonl"
    done = subprocess.run(  # noqa: S603
        rustworker.board_command(config, address, out, tmp / "summary.jsonl",
                                 first_index=0, indices=2 * games),
        capture_output=True, text=True, timeout=900, check=False,
    )
    assert done.returncode == 0, done.stderr
    assert "handoffs 0" in done.stderr, done.stderr
    return _records(out), json.loads(config.read_bytes()), done.stderr


@pytest.mark.parametrize("kind", ["leaves", "hp"])
def test_the_board_s_records_pair_up_with_each_side_s_own_node(pool, served, tmp_path, kind) -> None:  # noqa: ANN001, F811
    flags = _flags(Path(pool.path), served, tmp_path, kind)
    rust, config, stderr = _rust_board(flags, tmp_path, served)
    assert sorted(rust) == [(g, s) for g in range(GAMES) for s in (0, 1)]
    # The positive control: each side's own node (two leaves, or a leaf against hp-share).
    assert re.search(r"move nodes (\d+) \(\1 with each side's own node\)", stderr), stderr
    other = "hp-share" if kind == "hp" else "other"
    # `tools/profile_stages.py` reads this worker's last line from its log; the control is a line
    # that is not the worker's.
    from ._harness import load_tool

    profile = load_tool("profile_stages")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "worker0.log").write_bytes(stderr.encode("utf-8"))
    found = profile.rust_workers(tmp_path)
    assert found["workers"] == 1 and found["moves"] > 0 and found["moves"] == found["split"], found
    (tmp_path / "logs" / "worker0.log").write_bytes(stderr.replace("pool-match worker", "w").encode())
    assert profile.rust_workers(tmp_path) == {}
    if kind == "hp":
        assert config["arms"][1]["store"] is None
    for (game, which), record in rust.items():
        source = record["provenance"]
        assert source["kind"] == "pool-match"
        assert source["seat"] == f"stub@w4 = side {which}"
        assert source["leaves"][which] == "stub" and source["leaves"][1 - which] == other
        assert source["books"][which] == "solved"
        assert source["books"][1 - which] == ("uniform" if kind == "hp" else "solved")
        assert source["information"] == ["hidden-bench", "hidden-bench"]
        assert record["searchLimit"][which] == 4 and record["searchLimit"][1 - which] == 3
        # The two seats of a game are the same pair, the arms swapped.
        assert record["pool"]["teams"] == rust[(game, 1 - which)]["pool"]["teams"]


def test_identical_arms_play_the_same_game_in_both_seats(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    """The null: one leaf, one Q and one width on both arms. A game's two seats are then the same
    game (a record is side 0's), so a pair scores exactly 0.5 -- and the control, another seed,
    is other games."""
    flags = _flags(Path(pool.path), served, tmp_path, "same")
    rust, _, _ = _rust_board(flags, tmp_path, served)
    drop = ("searchSeconds", "seatIndex", "provenance")
    for game in range(GAMES):
        a, b = ({k: v for k, v in rust[(game, s)].items() if k not in drop} for s in (0, 1))
        assert a == b
    other = _flags(Path(pool.path), served, tmp_path / "o", "same")
    other[other.index("--seed") + 1] = "4582"
    moved, _, _ = _rust_board(other, tmp_path / "o", served)
    assert any(moved[(g, 0)]["decisions"] != rust[(g, 0)]["decisions"] for g in range(GAMES))


def test_the_records_keys_are_per_game_or_named_static(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    from pokeuraou import qrank
    from pokeuraou.inference import RemoteValue

    encoder = Encoder(pool.reg)
    leaf = RemoteValue(served, "value", encoder)
    q = qrank.RemoteQ(served, "q", encoder)
    qrank.install(q)
    try:
        args = Namespace(
            inference=served, rank_leaf=True, rank_fill="q-nocover", seed=1, max_turns=40,
            explore_epsilon=0.25, explore_temperature=0.5, limit=4,
        )
        generation = rustworker.build_config(
            args, pool, leaf, "value:stub", qrank.record_fields({"": q}), None, tmp_path / "s",
        )
    finally:
        qrank._INSTALLED.pop("", None)  # noqa: SLF001
        leaf.close()
        q.close()
    keys = [k for k, _ in generation["record"]]
    per_game = _per_game("worker.rs")
    assert per_game <= set(keys)
    assert set(keys) - per_game == STATIC_GENERATION, (
        "a record key is neither filled per game by worker.rs nor named static here"
    )
    flags = _flags(Path(pool.path), served, tmp_path / "b", "leaves")
    _, board, _ = _rust_board(flags, tmp_path / "b", served)
    # The board plays generation's agent: an arm of the same leaf and Q gets generation's node (the
    # servers, blocks and widths are the worker's to fill), its budgets and its turn cap.
    same = {k: v for k, v in generation["node"].items() if k not in ("server", "qServer", "widths")}
    assert board["arms"][0]["node"] == same
    assert board["exactBudget"] == generation["exactBudget"]
    assert board["maxTurns"] == generation["maxTurns"]
    per_game = _per_game("match_worker.rs")
    optional = _per_game("match_worker.rs", "PER_GAME_OPTIONAL")
    assert optional == {"aivat"}
    _, with_aivat = _config([*flags, "--aivat"], _mkdir(tmp_path / "ba"))
    for template in [*board["records"], *with_aivat["records"]]:
        keys = {k for k, _ in template}
        assert per_game <= keys
        assert keys - per_game - optional <= STATIC_BOARD, keys - per_game - optional - STATIC_BOARD
    # Without --aivat the template has no optional key; with it, `aivat` is the last key.
    assert all(not ({k for k, _ in t} & optional) for t in board["records"])
    assert all(t[-1][0] == "aivat" for t in with_aivat["records"])


def test_a_board_flag_the_rust_worker_does_not_play_is_named() -> None:
    base = dict(
        inference="h:1", rank_fill="q-nocover", baseline_rank_fill="q-nocover", rank_leaf=True,
        baseline_rank_leaf=True,
    )
    assert rustworker.board_unsupported(Namespace(**base)) == []
    assert rustworker.board_unsupported(Namespace(**{**base, "baseline_rank_fill": "refs2"})) == [
        "--baseline-rank-fill refs2 (only a q-nocover fill)"
    ]
    assert rustworker.board_unsupported(Namespace(**{**base, "inference": None})) == [
        "a leaf not on an inference server (--inference)"
    ]
    assert rustworker.board_unsupported(Namespace(**{**base, "rank_leaf": False})) == [
        "the damage ranking (no --rank-leaf)"
    ]


# ------------------------------------------- each arm's own Q, store, executable, leaf and width


class _Counted:
    """A server leaf that counts the rows it scored."""

    def __init__(self, model) -> None:  # noqa: ANN001
        self.model = model
        self.rows = 0

    def __call__(self, arrays: dict, rows: int) -> np.ndarray:
        self.rows += rows
        return self.model(arrays, rows)


class _AltQ(_ServedStub):
    """Another made-up Q: ranks the same actions in another order than `_ServedStub`."""

    def __init__(self, fingerprint: str) -> None:
        super().__init__(fingerprint)
        self.files = ["alt-q.pt"]

    def __call__(self, arrays):  # noqa: ANN001, ANN204
        self.calls += 1
        a0 = arrays["acts0"].reshape(len(arrays["acts0"]), -1).astype(np.float64).sum(1)
        a1 = arrays["acts1"].reshape(len(arrays["acts1"]), -1).astype(np.float64).sum(1)
        return 0.5 + 0.4 * np.cos(0.91 * a0[:, None] + 0.29 * a1[None, :])


@pytest.fixture(scope="module")
def split(pool):  # noqa: ANN001, ANN201, F811
    """Two leaves, each counted: the tested arm's, and the other arm's that reads every position
    the other way round (one minus it), so the side that plays it plays to lose and its selection
    equilibrium differs. And two Qs (`q`, `alt`)."""
    encoder = Encoder(pool.reg)
    base = _leaf_model(encoder)

    def other(arrays: dict, rows: int) -> np.ndarray:
        return 1.0 - base(arrays, rows)

    leaves = {"value": _Counted(base), "baseline": _Counted(other)}
    qs = {"q": _ServedStub(encoder.vocab.fingerprint()), "alt": _AltQ(encoder.vocab.fingerprint())}
    server, address = serve(leaves, arms={"value": ["stub.pt"], "baseline": ["other.pt"]},
                            q_models=qs)
    yield address, leaves, qs
    server.shutdown()
    server.server_close()


def _first_moves(records: dict) -> dict:
    """Per (game, seat): the first move decision's menus, (side 0's, side 1's)."""
    out = {}
    for key, record in records.items():
        first = next(d for d in record["decisions"] if d["kind"] == "move")
        out[key] = (first["ownActions"], first["foeActions"])
    return out


def test_each_arm_ranks_by_its_own_q(pool, split, tmp_path) -> None:  # noqa: ANN001, F811
    """The other arm ranks by `alt` (`--baseline-rank-fill q-nocover.alt`), the tested arm by `q`.
    Against the same board with `q` on both arms, the tested side's turn-1 menu is the same and the
    other side's moves. Swapped Qs would move the tested side's menu instead (the control)."""
    address, _, qs = split
    flags = _flags(Path(pool.path), address, tmp_path / "s", "leaves")
    both_q, _, _ = _rust_board(flags, tmp_path / "s", address)
    before = qs["alt"].calls
    flags = _flags(Path(pool.path), address, tmp_path / "a", "leaves") + [
        "--baseline-rank-fill", "q-nocover.alt", "--q-arm-named", "alt", "alt"]
    with_alt, config, _ = _rust_board(flags, tmp_path / "a", address)
    assert qs["alt"].calls > before
    same, other = _first_moves(both_q), _first_moves(with_alt)
    moved = 0
    for (game, which), menus in other.items():
        assert menus[which] == same[(game, which)][which], (game, which)
        moved += menus[1 - which] != same[(game, which)][1 - which]
    assert moved > 0, "the other arm's Q never moved its menu: the comparison could not fail"
    assert [config["qServers"][arm["q"]]["model"] for arm in config["arms"]] == ["q", "alt"]


def test_each_arm_draws_and_believes_from_its_own_store(pool, split, tmp_path) -> None:  # noqa: ANN001, F811
    """Each arm's store holds its own leaf's solves (the tag), and each side's pick is in the
    support of its arm's solve (the board plays the equilibrium). Read against the other arm's
    store, some pick is outside its support (the control)."""
    from pokeuraou.poolplay import SolvedSelections

    address, _, _ = split
    flags = _flags(Path(pool.path), address, tmp_path, "leaves")
    records, _, _ = _rust_board(flags, tmp_path, address)
    stores = {}
    for arm, name in (("value", "stub"), ("baseline", "other")):
        tag = f"{pool.sha256}|value:{name}"
        files = sorted((tmp_path / f"store-{arm}").glob("*.json"))
        assert files and all(json.loads(f.read_bytes())["tag"] == tag for f in files), arm
        stores[arm] = SolvedSelections(pool.reg, pool.teams, None, store=tmp_path / f"store-{arm}",
                                       tag=tag)
    ids = [t.id for t in pool.teams]
    mismatched = 0
    for (_, which), record in records.items():
        a, b = (ids.index(t) for t in record["pool"]["teams"])
        side_arms = ("value", "baseline") if which == 0 else ("baseline", "value")
        mine = stores[side_arms[0]].entry(a, b)
        theirs = stores[side_arms[1]].entry(a, b)
        own = mine.selections.index(tuple(record["ownPick"]))
        foe = theirs.selections.index(tuple(record["foePick"]))
        # The board plays the equilibrium (epsilon 0): each pick is in its own arm's support.
        assert mine.our_strategy[own] > 0, (which, "side 0")
        assert theirs.their_strategies[0][foe] > 0, (which, "side 1")
        mismatched += theirs.our_strategy[own] == 0 or mine.their_strategies[0][foe] == 0
    assert mismatched > 0, "every pick is in both arms' supports: the comparison could not fail"


def test_an_arm_on_another_executable_asks_it(pool, split, tmp_path) -> None:  # noqa: ANN001, F811
    """`--rust-binary` (a copy of this build): the worker starts it and sends the tested arm's
    move nodes to it; the record names it on the tested side only. Without the flag nothing is
    sent there (the control)."""
    import shutil

    from pokeuraou.engine_client import binary_path

    address, _, _ = split
    copy = tmp_path / "arm-exe" / binary_path().name
    copy.parent.mkdir()
    shutil.copy2(binary_path(), copy)
    flags = _flags(Path(pool.path), address, tmp_path / "x", "leaves") + ["--rust-binary", str(copy)]
    records, config, stderr = _rust_board(flags, tmp_path / "x", address)
    asked = re.search(r"requests to other executables (\d+)", stderr)
    assert asked and int(asked.group(1)) > 0, stderr
    for (_, which), record in records.items():
        assert record["rustBinary"][which] is not None and record["rustBinary"][1 - which] is None
    assert config["arms"][0]["binary"] == str(copy.resolve()) and config["arms"][1]["binary"] is None
    _, _, plain = _rust_board(_flags(Path(pool.path), address, tmp_path / "p", "leaves"),
                              tmp_path / "p", address)
    assert re.search(r"requests to other executables 0\b", plain), plain


WIN_GAMES = 12  # per seat


def _tested_wins(records: dict) -> int:
    """Seat-games the tested arm won: the pool's side 0 is the tested arm in seat 0."""
    return sum((r["outcome"] > 0.5) == (which == 0) for (_, which), r in records.items())


def test_the_inverted_leaf_loses_most_games(pool, split, tmp_path) -> None:  # noqa: ANN001, F811
    """The side of the inverted leaf plays to lose, so the tested arm wins most of its games; with
    the leaves swapped it loses most of them (the control: the count can fall). Before IKA-470 the
    tested arm won all 6 of 6 seat-games; the port's HiGHS ends on other vertices than scipy's did,
    which changed one game's course (5 of 6), so the test plays `WIN_GAMES` games a seat and holds
    the share (with the old exe 22 of 24 and 3 of 24 swapped, with the new one 19 and 3; the
    bounds are 70% and 30%). No game of the tested arm is a draw here: a lost game has outcome 0.0."""
    address, _, _ = split
    total = 2 * WIN_GAMES
    plain, _, _ = _rust_board(
        _flags(Path(pool.path), address, tmp_path / "plain", "leaves", WIN_GAMES),
        tmp_path / "plain", address, WIN_GAMES)
    swapped, _, _ = _rust_board(
        _flags(Path(pool.path), address, tmp_path / "swapped", "swapped", WIN_GAMES),
        tmp_path / "swapped", address, WIN_GAMES)
    assert len(plain) == total and len(swapped) == total
    assert all(r["outcome"] in (0.0, 1.0) for r in [*plain.values(), *swapped.values()]), "a draw"
    won, won_swapped = _tested_wins(plain), _tested_wins(swapped)
    print(f"tested arm won {won} of {total}; with the leaves swapped {won_swapped} of {total}")
    assert won >= 0.7 * total, f"the tested arm won {won} of {total}"
    assert won_swapped <= 0.3 * total, f"with the leaves swapped it won {won_swapped} of {total}"


def test_each_side_plays_its_arm_s_leaf_and_width(pool, split, tmp_path) -> None:  # noqa: ANN001, F811
    """Read off the games and the server, not the config: the tested side's menus reach width 4
    and never more, the other side's 3; both leaves were asked, and the side of the inverted leaf
    lost most games (`test_the_inverted_leaf_loses_most_games`). A board of one leaf asks the
    second leaf nothing (the control of the count). Arms whose widths or leaves were swapped
    fail (records/IKA-458.md section 19)."""
    address, leaves, _ = split
    before = leaves["baseline"].rows
    records, _, _ = _rust_board(_flags(Path(pool.path), address, tmp_path / "w", "leaves"),
                                tmp_path / "w", address)
    assert leaves["baseline"].rows > before and leaves["value"].rows > 0
    widest = {0: 0, 1: 0}  # by arm: 0 tested, 1 other
    for (_, which), record in records.items():
        for d in record["decisions"]:
            if d["kind"] != "move":
                continue
            for side, menu in ((0, d["ownActions"]), (1, d["foeActions"])):
                arm = 0 if side == which else 1
                widest[arm] = max(widest[arm], len(menu))
    assert widest == {0: 4, 1: 3}
    before = leaves["baseline"].rows
    _rust_board(_flags(Path(pool.path), address, tmp_path / "o", "same"), tmp_path / "o", address)
    assert leaves["baseline"].rows == before


# ------------------------------------------- compact records and one solve per unseen pair


def _config(flags: list[str], tmp: Path) -> tuple[Path, dict]:
    """`tools/pool_match.py`'s worker config for `flags`, without playing."""
    config = tmp / "worker-config.json"
    made = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "tools" / "pool_match.py"), *flags,
         "--games-out", str(tmp / "rust.jsonl"), "--rust-config", str(config)],
        capture_output=True, text=True, timeout=300, check=False, cwd=str(ROOT),
    )
    assert made.returncode == 0, made.stderr
    return config, json.loads(config.read_bytes())


def _worker(config: Path, address: str, out: Path, first: int, count: int, *,
            compact: bool = False) -> subprocess.Popen:
    return subprocess.Popen(  # noqa: S603
        rustworker.board_command(config, address, out, out.with_suffix(".summary"),
                                 first_index=first, indices=count, compact=compact),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )


def _selection_counts(stderr: str) -> tuple[int, int, int, int]:
    """(solved here, read, reused, waited) from a board worker's last line."""
    found = re.search(r"selection: (\d+) solved here \([\d.]+s\), (\d+) read, (\d+) reused, "
                      r"(\d+) waited", stderr)
    assert found, stderr
    return tuple(int(g) for g in found.groups())  # type: ignore[return-value]


def _without_clock(record: dict) -> dict:
    return {k: v for k, v in record.items() if k != "searchSeconds"}


def test_compact_records_drop_only_the_decisions_positions(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    """`--compact`: every key of the record is there and the same, each decision without its
    position; `sprt.PairTail` and `tools/sprt_replay.py` read the same pairs from both."""
    from pokeuraou import sprt

    config, _ = _config(_flags(Path(pool.path), served, tmp_path, "leaves"), tmp_path)
    runs = {}
    for compact in (False, True):
        folder = tmp_path / ("compact" if compact else "full")
        folder.mkdir()
        worker = _worker(config, served, folder / "games-worker0.jsonl", 0, 2 * GAMES, compact=compact)
        _, stderr = worker.communicate(timeout=900)
        assert worker.returncode == 0, stderr
        runs[compact] = folder
    full = _records(runs[False] / "games-worker0.jsonl")
    small = _records(runs[True] / "games-worker0.jsonl")
    assert sorted(full) == sorted(small) == [(g, s) for g in range(GAMES) for s in (0, 1)]
    for key, record in full.items():
        assert all("position" in d for d in record["decisions"]), "the control: full records hold it"
        stripped = _without_clock(record)
        stripped["decisions"] = [{k: v for k, v in d.items() if k != "position"}
                                 for d in record["decisions"]]
        assert _without_clock(small[key]) == stripped, key
    sizes = {c: (runs[c] / "games-worker0.jsonl").stat().st_size for c in runs}
    print(f"records: full {sizes[False]} bytes, compact {sizes[True]} bytes")
    assert sizes[True] < sizes[False]
    tails = {}
    for compact, folder in runs.items():
        tail = sprt.PairTail(folder)
        assert tail.poll() == 2 * GAMES
        tails[compact] = tail.complete()
    assert tails[True] == tails[False] and len(tails[True]) == GAMES
    replays = []
    for folder in runs.values():
        done = subprocess.run(  # noqa: S603
            [sys.executable, str(ROOT / "tools" / "sprt_replay.py"), str(folder)],
            capture_output=True, text=True, timeout=300, check=False, cwd=str(ROOT),
        )
        assert done.returncode == 0, done.stderr
        replays.append(done.stdout.replace(str(folder), "<dir>").replace(folder.name, "<dir>"))
    assert replays[0] == replays[1] and replays[0].strip()


def test_two_workers_meeting_an_unseen_pair_solve_it_once(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    """The two seats of a game handed to two workers at once: one solves each arm's selection,
    the other reads it, and both play the games one worker would have played."""
    alone, _ = _config(_flags(Path(pool.path), served, tmp_path / "alone", "leaves"), tmp_path / "alone")
    worker = _worker(alone, served, tmp_path / "alone" / "games.jsonl", 0, 2)
    _, stderr = worker.communicate(timeout=900)
    assert worker.returncode == 0, stderr
    assert _selection_counts(stderr)[0] == 2, "the control: one worker solves both arms' pair"
    reference = _records(tmp_path / "alone" / "games.jsonl")

    config, _ = _config(_flags(Path(pool.path), served, tmp_path / "both", "leaves"), tmp_path / "both")
    workers = [_worker(config, served, tmp_path / "both" / f"games{k}.jsonl", k, 1) for k in (0, 1)]
    counts = []
    for worker in workers:
        _, stderr = worker.communicate(timeout=900)
        assert worker.returncode == 0, stderr
        counts.append(_selection_counts(stderr))
    print(f"two workers: (solved, read, reused, waited) {counts}")
    assert sum(c[0] for c in counts) == 2, f"a pair was solved twice: {counts}"
    assert not list((tmp_path / "both").glob("store-*/*.lock")), "a lock was left behind"
    together = {**_records(tmp_path / "both" / "games0.jsonl"),
                **_records(tmp_path / "both" / "games1.jsonl")}
    assert sorted(together) == sorted(reference) == [(0, 0), (0, 1)]
    for key in reference:
        for field in ("ownPick", "foePick", "outcome", "decisions", "pool"):
            assert together[key][field] == reference[key][field], (key, field)


def _lock_every_pair(config: dict, holder: int) -> list[Path]:
    locks = []
    for arm in config["arms"]:
        store = Path(arm["store"])
        store.mkdir(parents=True, exist_ok=True)
        for a, b in config["pool"]["pairs"]:
            lock = store / f"{min(a, b):03}-{max(a, b):03}.json.lock"
            lock.write_bytes(str(holder).encode())
            locks.append(lock)
    return locks


def test_a_pair_locked_by_a_live_process_is_waited_for(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    """A lock whose holder runs (this test) holds the worker off the solve until it goes."""
    import os
    import time

    config, values = _config(_flags(Path(pool.path), served, tmp_path, "leaves"), tmp_path)
    locks = _lock_every_pair(values, os.getpid())
    worker = _worker(config, served, tmp_path / "games.jsonl", 0, 1)
    time.sleep(3.0)
    assert worker.poll() is None, "the worker finished past a live lock"
    assert not list(tmp_path.glob("store-*/*.json")), "a pair was solved under another's lock"
    for lock in locks:
        lock.unlink()
    _, stderr = worker.communicate(timeout=900)
    assert worker.returncode == 0, stderr
    assert _selection_counts(stderr)[0] == 2


def test_a_lock_left_by_a_dead_process_is_taken_over(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    gone = subprocess.Popen([sys.executable, "-c", "pass"])  # noqa: S603
    gone.wait(timeout=60)
    config, values = _config(_flags(Path(pool.path), served, tmp_path, "leaves"), tmp_path)
    _lock_every_pair(values, gone.pid)
    worker = _worker(config, served, tmp_path / "games.jsonl", 0, 1)
    _, stderr = worker.communicate(timeout=900)
    assert worker.returncode == 0, stderr
    assert _selection_counts(stderr)[0] == 2
    assert len(_records(tmp_path / "games.jsonl")) == 1


# ------------------------------------------------------------- --keyed-rng (common random numbers)


def _keyed_draws(records: dict, seed: int) -> tuple[int, int]:
    """(reproduced, not) over every move's and replacement's two policy draws: the chosen action
    is numpy's `choice` from `default_rng([seed, game, 2, turn, side])` for a move and
    `[seed, game, 4, turn, k, side]` for the k-th replacement phase met at a turn
    (`playgame.rs`'s `KeyedRng`)."""
    ok = bad = 0
    for (game, _seat), record in records.items():
        met: dict[int, int] = {}
        for d in record["decisions"]:
            if d.get("kind") not in ("move", "replacement"):
                continue
            turn = int(d["turn"])
            if d["kind"] == "move":
                keys = [[seed, game, 2, turn, side] for side in (0, 1)]
            else:
                k = met.get(turn, 0)
                met[turn] = k + 1
                keys = [[seed, game, 4, turn, k, side] for side in (0, 1)]
            for side, (actions, policy, chosen) in enumerate((
                (d["ownActions"], d["ownPolicy"], d["ownChosen"]),
                (d["foeActions"], d["foePolicy"], d["foeChosen"]),
            )):
                p = np.asarray(policy, dtype=np.float64)
                at = int(np.random.default_rng(keys[side]).choice(len(p), p=p / p.sum()))
                ok, bad = (ok + 1, bad) if actions[at] == chosen else (ok, bad + 1)
    return ok, bad


def test_keyed_rng_draws_each_turn_from_its_own_stream(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    """`--keyed-rng`: every policy draw of both seats is the first `random()` of the stream named
    by (seed, game, turn, side), so the two seats of a game draw turn t alike whatever they drew
    before; the same seed plays the same games. The control: the one generator's draws (no
    flag, and no `keyedRng` in the config) are not those."""
    keyed_flags = [*_flags(Path(pool.path), served, tmp_path / "k", "leaves"), "--keyed-rng"]
    keyed, config, stderr = _rust_board(keyed_flags, _mkdir(tmp_path / "k"), served)
    assert config["keyedRng"] is True and "rng keyed" in stderr, stderr
    ok, bad = _keyed_draws(keyed, 4581)
    assert ok > 0 and bad == 0, (ok, bad)
    again, _, _ = _rust_board(keyed_flags, _mkdir(tmp_path / "k2"), served)
    for key, record in keyed.items():
        assert _without_clock(again[key]) == _without_clock(record), key

    plain, config, stderr = _rust_board(_flags(Path(pool.path), served, tmp_path / "p", "leaves"),
                                        _mkdir(tmp_path / "p"), served)
    assert "keyedRng" not in config and "rng sequential" in stderr, stderr
    assert _keyed_draws(plain, 4581)[1] > 0


def _mkdir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


# ------------------------------------------------------------- --aivat (Phase 2-B Part 2)


def _without(record: dict, *keys: str) -> dict:
    return {k: v for k, v in record.items() if k not in keys}


def _as_games_file(folder: Path) -> Path:
    """The board's records where `sprt.PairTail` looks for a match's games."""
    (folder / "games-worker0.jsonl").write_bytes((folder / "rust.jsonl").read_bytes())
    return folder


def test_aivat_plays_the_same_games_and_ends_each_record_with_its_terms(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    """`--aivat`: every record is the record without it, `aivat` and the clock aside, and ends
    with the game's terms after `provenance` (where `sprt.aivat_of_line` reads them). The
    control: game i's record against game i + 1's differs, so the comparison can fail."""
    from pokeuraou import sprt

    flags = _flags(Path(pool.path), served, tmp_path / "off", "leaves")
    off, config_off, _ = _rust_board(flags, _mkdir(tmp_path / "off"), served)
    on, config_on, stderr = _rust_board([*_flags(Path(pool.path), served, tmp_path / "on", "leaves"),
                                         "--aivat"], _mkdir(tmp_path / "on"), served)
    assert "aivat" not in config_off and all(k != "aivat" for t in config_off["records"] for k, _ in t)
    assert config_on["aivat"] == {"samples": rustworker.AIVAT_SAMPLES, "chance": "mc"}
    assert "AIVAT: reference leaf other" in stderr and f"aivat: {2 * GAMES} games" in stderr, stderr
    assert sorted(on) == sorted(off)
    statuses: dict[str, int] = {}
    for key, record in on.items():
        assert list(record)[-1] == "aivat"
        block = record["aivat"]
        assert block["evaluator"] == "other" and block["samples"] == rustworker.AIVAT_SAMPLES
        assert abs(block["A"] - block["A0"] - block["A1"]) < 1e-9 and block["CR"] == 0.0
        for k, v in block["status"].items():
            statuses[k] = statuses.get(k, 0) + v
        assert _without(record, "aivat", "searchSeconds") == _without(off[key], "searchSeconds"), key
        assert sprt.aivat_of_line(json.dumps(record).encode()) == block
    games = sorted({g for g, _ in on})
    assert any(_without(on[(games[i], 0)], "aivat", "searchSeconds")
               != _without(off[(games[i + 1], 0)], "searchSeconds") for i in range(len(games) - 1))
    moves = sum(1 for r in on.values() for d in r["decisions"] if d["kind"] == "move")
    chance = sum(statuses.get(k, 0) for k in ("mc", "exact", "paused", "empty"))
    action = sum(statuses.get(k, 0) for k in ("corrected", "pure", "uncovered", "undrawn", "forced"))
    print(f"aivat statuses over {moves} move decisions: {statuses}")
    assert chance == moves and action == moves, (statuses, moves)
    assert statuses.get("mc", 0) > 0 and statuses.get("corrected", 0) > 0
    assert statuses.get("undrawn", 0) == 0
    assert any(abs(r["aivat"]["C"]) > 0 for r in on.values())
    assert any(abs(r["aivat"]["A"]) > 0 for r in on.values())


def test_aivat_corrects_a_null_pair_to_one_half(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    """Identical arms: a game's two seats are the same game with the same terms (one reference,
    one sample stream keyed by the game index), so every corrected pair is 1/2 to rounding. The
    control: arms that differ give corrected pairs away from 1/2."""
    from pokeuraou import sprt

    same, _, _ = _rust_board([*_flags(Path(pool.path), served, tmp_path / "s", "same"), "--aivat"],
                             _mkdir(tmp_path / "s"), served)
    tail = sprt.PairTail(_as_games_file(tmp_path / "s"), aivat=True)
    tail.poll()
    pairs = [tail.corrected(g) for g in range(GAMES)]
    assert all(p is not None for p in pairs)
    assert max(abs(p.corrected - 0.5) for p in pairs) < 1e-9, [p.corrected for p in pairs]
    for g in range(GAMES):
        clock = ("seconds", "waitUs")
        assert _without(same[(g, 0)]["aivat"], *clock) == _without(same[(g, 1)]["aivat"], *clock)
    _rust_board([*_flags(Path(pool.path), served, tmp_path / "d", "leaves"), "--aivat"],
                _mkdir(tmp_path / "d"), served)
    tail = sprt.PairTail(_as_games_file(tmp_path / "d"), aivat=True)
    tail.poll()
    assert max(abs(tail.corrected(g).corrected - 0.5) for g in range(GAMES)) > 1e-3


def test_aivat_compact_records_replay(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    """`--aivat` with `--compact`: `sprt.PairTail(aivat=True)` reads the same corrected pairs from
    the compact and the full records, and `tools/sprt_replay.py --aivat` reports on both alike."""
    from pokeuraou import sprt

    config, values = _config([*_flags(Path(pool.path), served, tmp_path, "leaves"), "--aivat",
                              "--aivat-samples", "4"], tmp_path)
    assert values["aivat"]["samples"] == 4
    got = {}
    replays = []
    for compact in (False, True):
        folder = _mkdir(tmp_path / ("compact" if compact else "full"))
        worker = _worker(config, served, folder / "games-worker0.jsonl", 0, 2 * GAMES, compact=compact)
        _, stderr = worker.communicate(timeout=900)
        assert worker.returncode == 0, stderr
        tail = sprt.PairTail(folder, aivat=True)
        assert tail.poll() == 2 * GAMES
        got[compact] = [(p.raw, p.corrected) for p in (tail.corrected(g) for g in range(GAMES))]
        done = subprocess.run(  # noqa: S603
            [sys.executable, str(ROOT / "tools" / "sprt_replay.py"), "--aivat", str(folder)],
            capture_output=True, text=True, timeout=300, check=False, cwd=str(ROOT),
        )
        assert done.returncode == 0, done.stderr
        replays.append(done.stdout.replace(str(folder), "<dir>").replace(folder.name, "<dir>"))
    assert got[True] == got[False]
    assert replays[0] == replays[1] and "corrected" in replays[0].lower(), replays[0]


def test_aivat_flags_are_aivat_s(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    for extra in (["--aivat-samples", "4"], ["--aivat-chance", "exact"], ["--aivat", "--aivat-samples", "0"]):
        made = subprocess.run(  # noqa: S603
            [sys.executable, str(ROOT / "tools" / "pool_match.py"),
             *_flags(Path(pool.path), served, tmp_path, "leaves"), *extra,
             "--rust-config", str(tmp_path / "c.json")],
            capture_output=True, text=True, timeout=300, check=False, cwd=str(ROOT),
        )
        assert made.returncode != 0 and "aivat" in made.stderr, (extra, made.stderr)
