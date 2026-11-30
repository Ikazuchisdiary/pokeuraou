"""A sequential test that survives a stopped match, and the match driver that resumes it.

`StopWhenDecided` writes `sprt.json` as the run goes (atomically, LF), and a resumed run
replays the pairs already on disk before it polls the new queue. The replay must leave the
test exactly where an uninterrupted run would have been: same counts, same LLR trail, same
decision at the same pair. `tools/match_queue.py --resume` queues only the seat-games with no
record, after cutting torn last lines; `--gate` takes the SPRT from `configs/shipped.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pokeuraou import shipped, sprt

from ._harness import load_tool


def _line(game: int, seat: int, won: bool) -> bytes:
    """A record in `write_game`'s layout: outcome first, provenance and the index last."""
    outcome = float(won) if seat == 0 else float(not won)
    return (json.dumps({
        "outcome": outcome, "decisions": [],
        "provenance": {"seat": f"arm = side {seat}"},
        "gameIndex": game, "seatIndex": seat,
    }) + "\n").encode()


def _wins(game: int, seat: int, percent: int) -> bool:
    return (game * 2654435761 + seat * 40503) % 100 < percent


def _write_games(directory: Path, games: range, *, percent: int, files: int = 3) -> None:
    handles = [(directory / f"games-worker{w}.jsonl").open("ab") for w in range(files)]
    try:
        for game in games:
            for seat in (0, 1):
                handles[(2 * game + seat) % files].write(_line(game, seat, _wins(game, seat, percent)))
    finally:
        for handle in handles:
            handle.close()


class _Queue:
    def __init__(self, resolved: set[int]) -> None:
        self._resolved = resolved

    def resolved(self) -> set[int]:
        return set(self._resolved)


# ------------------------------------------------------------------ StopWhenDecided


def test_the_record_follows_the_run_as_lf(tmp_path: Path) -> None:
    record = tmp_path / "sprt.json"
    monitor = sprt.StopWhenDecided(tmp_path, sprt.Sprt(0, 10), record=record)
    monitor.save()
    _write_games(tmp_path, range(5), percent=50)
    assert monitor(_Queue(set(range(10)))) is None
    raw = record.read_bytes()
    assert b"\r\n" not in raw and raw.endswith(b"\n")
    state = json.loads(raw)
    assert state["pairs"] == 5 and state["decision"] is None and len(state["llrTrail"]) == 5
    assert sorted(p.name for p in tmp_path.iterdir() if p.name.startswith(".")) == []
    # A poll that consumed nothing leaves the file alone.
    record.write_bytes(b"sentinel\n")
    assert monitor(_Queue(set(range(10)))) is None
    assert record.read_bytes() == b"sentinel\n"


def _uninterrupted(directory: Path, games: int) -> sprt.StopWhenDecided:
    monitor = sprt.StopWhenDecided(directory, sprt.Sprt(0, 10))
    monitor(_Queue(set(range(2 * games))))
    return monitor


@pytest.mark.parametrize("percent", [50, 75])
def test_a_resumed_test_is_where_the_uninterrupted_one_is(tmp_path: Path, percent: int) -> None:
    games = 400
    _write_games(tmp_path, range(games), percent=percent)
    whole = _uninterrupted(tmp_path, games)

    record = tmp_path / "sprt.json"
    resumed = sprt.StopWhenDecided(tmp_path, sprt.Sprt(0, 10), record=record)
    # The first run left games 0-129 resolved except game 57's second seat, and game 130
    # half done: those seats are resolved by the resumed queue only.
    on_disk = {i for i in range(2 * 131) if i != 2 * 130 + 1 and i != 2 * 57 + 1}
    first = resumed.consume_existing(on_disk)
    assert first is not None or resumed.next_game == 57, (
        "replay ran past a game with a seat unresolved")
    if first is None:
        assert json.loads(record.read_bytes())["pairs"] == 57
        resumed(_Queue({i for i in range(2 * games) if i not in on_disk}))
    for key in ("decision", "pairs", "counts", "llr", "llrTrail", "skippedGames"):
        assert resumed.state()[key] == whole.state()[key], key
    if percent == 75:
        assert whole.state()["decision"] == "H1", "positive control: the run must decide"


def test_a_replay_that_decides_says_so(tmp_path: Path) -> None:
    _write_games(tmp_path, range(400), percent=90)
    monitor = sprt.StopWhenDecided(tmp_path, sprt.Sprt(0, 10), record=tmp_path / "sprt.json")
    reason = monitor.consume_existing(set(range(800)))
    assert reason is not None and "accepted H1" in reason
    state = json.loads((tmp_path / "sprt.json").read_bytes())
    assert state["decision"] == "H1" and state["stoppedEarly"]
    assert monitor(_Queue(set(range(800)))) is None, "a decided test consumed more"


def test_a_resume_must_register_the_same_test(tmp_path: Path) -> None:
    first = sprt.StopWhenDecided(tmp_path, sprt.Sprt(0, 10))
    existing = first.state()
    sprt.StopWhenDecided(tmp_path, sprt.Sprt(0, 10)).load_existing(existing)
    for other in (sprt.Sprt(0, 5), sprt.Sprt(-1, 10), sprt.Sprt(0, 10, alpha=0.1),
                  sprt.Sprt(0, 10, beta=0.1)):
        with pytest.raises(ValueError, match="registered another test"):
            sprt.StopWhenDecided(tmp_path, other).load_existing(existing)


# ------------------------------------------------------------------ match_queue helpers


def test_the_line_counter_reads_only_what_was_appended(tmp_path: Path) -> None:
    match_queue = load_tool("match_queue")
    games = tmp_path / "games-worker0.jsonl"
    games.write_bytes(b'{"a": 1}\n\n{"a": 2}\n')
    counter = match_queue.LineCounter(tmp_path)
    assert counter() == 2
    with games.open("ab") as handle:
        handle.write(b'{"a": 3')
    assert counter() == 2, "a half-written line was counted"
    with games.open("ab") as handle:
        handle.write(b'}\n{"a": 4}\n')
    (tmp_path / "games-worker1.jsonl").write_bytes(b'{"b": 1}\n')
    assert counter() == 5
    # Incremental: what was counted is not read again.
    assert counter._offsets[games] == games.stat().st_size
    games.write_bytes(b"x" * games.stat().st_size)  # same size, no new lines
    assert counter() == 5


def test_torn_last_lines_are_cut_and_kept(tmp_path: Path) -> None:
    match_queue = load_tool("match_queue")
    whole = tmp_path / "games-worker0.jsonl"
    whole.write_bytes(_line(0, 0, True) + _line(0, 1, True))
    torn = tmp_path / "games-worker1.jsonl"
    good = _line(1, 0, True)
    torn.write_bytes(good + b'{"outcome": 1.0, "decis')
    only_torn = tmp_path / "games-worker2.jsonl"
    only_torn.write_bytes(b'{"outcome"')
    repaired = dict(match_queue.repair_torn_lines(tmp_path))
    assert repaired == {torn: len(b'{"outcome": 1.0, "decis'), only_torn: len(b'{"outcome"')}
    assert torn.read_bytes() == good
    assert (tmp_path / "games-worker1.jsonl.torn").read_bytes() == b'{"outcome": 1.0, "decis'
    assert only_torn.read_bytes() == b""
    assert not (tmp_path / "games-worker0.jsonl.torn").exists()
    assert match_queue.completed_seats(tmp_path) == {0, 1, 2}


# ------------------------------------------------------------------ match_queue main


@pytest.fixture
def pool_file(tmp_path: Path) -> str:
    from .test_poolplay import _variants, _write_pool

    return str(_write_pool(tmp_path / "pool.json", _variants()))


#: The keyword arguments `match_queue` gave `run_workers` in the last `_run`, and its build.
_LAST_RUN: dict = {}


def _run(monkeypatch, out: Path, pool: str, *argv: str, config: bytes = b'{"k": 1}\n'):  # noqa: ANN001, ANN202
    """`match_queue.main` with stand-in servers to its `run_workers`; (exit code, jobs or
    None when no worker would have started, the monitor)."""
    from pokeuraou import rustnet

    match_queue = load_tool("match_queue")
    seen: dict = {}

    def fake_run_workers(indices, build, *, monitor, **kwargs) -> int:  # noqa: ANN001
        seen["jobs"] = list(indices)
        seen["monitor"] = monitor
        _LAST_RUN.clear()
        _LAST_RUN.update(kwargs, build=build)
        return 0

    def fake_config(command, **_kwargs):  # noqa: ANN001, ANN202
        Path(command[command.index("--rust-config") + 1]).write_bytes(config)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(match_queue, "run_workers", fake_run_workers)
    monkeypatch.setattr(rustnet, "server_command", lambda *args, **kwargs: [
        sys.executable, "-c", "print('127.0.0.1:1', flush=True)"])
    monkeypatch.setattr(match_queue.subprocess, "run", fake_config)
    monkeypatch.setattr(sys, "argv", [
        "match_queue.py", "--out", str(out), "--value", "a.pt", "--baseline", "b.pt",
        "--pool", pool, "--hide-bench", "--servers", "1", *argv, "--"])
    with pytest.raises(SystemExit) as ended:
        match_queue.main()
    return ended.value.code, seen.get("jobs"), seen.get("monitor")


def test_served_is_the_default(monkeypatch, tmp_path: Path, pool_file: str) -> None:  # noqa: ANN001
    code, jobs, _ = _run(monkeypatch, tmp_path / "out", pool_file, "--games", "3")
    assert code == 0 and jobs == list(range(6))
    code, jobs, _ = _run(monkeypatch, tmp_path / "out2", pool_file, "--games", "3", "--served")
    assert code == 0 and jobs == list(range(6))


@pytest.mark.parametrize("gate", sorted(shipped.GATES))
def test_a_gate_registers_the_shipped_test(monkeypatch, tmp_path: Path, pool_file: str, gate: str) -> None:  # noqa: ANN001
    code, _jobs, monitor = _run(monkeypatch, tmp_path / gate, pool_file, "--games", "2",
                                "--gate", gate)
    assert code == 0
    registered = json.loads((tmp_path / gate / "sprt.json").read_bytes())["registered"]
    elo0, elo1, alpha, beta = shipped.gate_params(gate)
    assert (registered["elo0"], registered["elo1"], registered["alpha"], registered["beta"]) == (
        elo0, elo1, alpha, beta)
    assert registered["gate"] == gate
    assert isinstance(monitor, sprt.StopWhenDecided)


@pytest.mark.parametrize("clash", [["--sprt", "0", "5"], ["--sprt-alpha", "0.1"], ["--sprt-beta", "0.1"]])
def test_a_gate_does_not_mix_with_sprt_flags(monkeypatch, tmp_path: Path, pool_file: str, clash) -> None:  # noqa: ANN001
    code, jobs, _ = _run(monkeypatch, tmp_path / "out", pool_file, "--games", "2",
                         "--gate", "value", *clash)
    assert code == 2 and jobs is None


def test_resume_queues_only_the_missing_seats(monkeypatch, tmp_path: Path, pool_file: str) -> None:  # noqa: ANN001
    out = tmp_path / "out"
    out.mkdir()
    (out / "games-worker0.jsonl").write_bytes(
        _line(0, 0, True) + _line(0, 1, False) + _line(2, 1, True) + b'{"outcome": 0.0, "dec')
    (out / "games-worker1.jsonl").write_bytes(_line(1, 0, True) + _line(4, 1, False))
    (out / "workers.json").write_bytes(b'{"old": true}\n')
    code, jobs, monitor = _run(monkeypatch, out, pool_file, "--games", "5", "--resume")
    assert code == 0 and monitor is None
    assert jobs == [3, 4, 6, 7, 8]
    assert (out / "games-worker0.jsonl.torn").read_bytes() == b'{"outcome": 0.0, "dec'
    assert (out / "games-worker0.jsonl").read_bytes().endswith(b"\n")
    assert (out / "workers.resume1.json").read_bytes() == b'{"old": true}\n'


def test_resume_of_a_finished_run_starts_nothing(monkeypatch, tmp_path: Path, pool_file: str) -> None:  # noqa: ANN001
    out = tmp_path / "out"
    out.mkdir()
    _write_games(out, range(3), percent=50)
    code, jobs, _ = _run(monkeypatch, out, pool_file, "--games", "3", "--resume")
    assert code == 0 and jobs is None


def test_resume_refuses_another_worker_config(monkeypatch, tmp_path: Path, pool_file: str) -> None:  # noqa: ANN001
    out = tmp_path / "out"
    out.mkdir()
    (out / "worker-config.json").write_bytes(b'{"k": 1}\n')
    _write_games(out, range(1), percent=50)
    code, jobs, _ = _run(monkeypatch, out, pool_file, "--games", "3", "--resume")
    assert code == 0 and jobs == [2, 3, 4, 5]
    code, jobs, _ = _run(monkeypatch, out, pool_file, "--games", "3", "--resume",
                         config=b'{"k": 2}\n')
    assert "another worker config" in str(code) and jobs is None
    assert (out / "worker-config.json").read_bytes() == b'{"k": 1}\n'


def test_a_resumed_sprt_replays_then_polls(monkeypatch, tmp_path: Path, pool_file: str) -> None:  # noqa: ANN001
    out = tmp_path / "out"
    code, _, _ = _run(monkeypatch, out, pool_file, "--games", "50", "--gate", "value")
    assert code == 0
    _write_games(out, range(10), percent=50)
    code, jobs, monitor = _run(monkeypatch, out, pool_file, "--games", "50", "--gate", "value",
                               "--resume")
    assert code == 0 and jobs == list(range(20, 100))
    assert monitor.test.pairs == 10 and monitor.next_game == 10
    assert monitor.prior_resolved == set(range(20))
    assert json.loads((out / "sprt.json").read_bytes())["pairs"] == 10


def test_a_resumed_sprt_already_decided_starts_nothing(monkeypatch, tmp_path: Path, pool_file: str) -> None:  # noqa: ANN001
    out = tmp_path / "out"
    code, _, _ = _run(monkeypatch, out, pool_file, "--games", "1000", "--gate", "value")
    assert code == 0
    _write_games(out, range(400), percent=90)
    code, jobs, _ = _run(monkeypatch, out, pool_file, "--games", "1000", "--gate", "value",
                         "--resume")
    assert code == 0 and jobs is None
    state = json.loads((out / "sprt.json").read_bytes())
    assert state["decision"] == "H1" and state["stoppedEarly"]


def test_a_resume_keeps_the_registered_test(monkeypatch, tmp_path: Path, pool_file: str) -> None:  # noqa: ANN001
    out = tmp_path / "out"
    _run(monkeypatch, out, pool_file, "--games", "5", "--gate", "value")
    before = (out / "sprt.json").read_bytes()
    code, jobs, _ = _run(monkeypatch, out, pool_file, "--games", "5", "--gate", "q", "--resume")
    assert "registered another test" in str(code) and jobs is None
    code, jobs, _ = _run(monkeypatch, out, pool_file, "--games", "5", "--resume")
    assert "registered a test" in str(code) and jobs is None
    assert (out / "sprt.json").read_bytes() == before
    # Without --resume the registration still belongs to its run.
    code, jobs, _ = _run(monkeypatch, out, pool_file, "--games", "5", "--gate", "value")
    assert "already exists" in str(code) and jobs is None


def test_a_test_is_not_registered_after_games_exist(monkeypatch, tmp_path: Path, pool_file: str) -> None:  # noqa: ANN001
    out = tmp_path / "out"
    out.mkdir()
    _write_games(out, range(2), percent=50)
    code, jobs, _ = _run(monkeypatch, out, pool_file, "--games", "5", "--gate", "value",
                         "--resume")
    assert "not fixed in advance" in str(code) and jobs is None
    assert not (out / "sprt.json").exists()


def test_a_decided_match_ends_its_games_in_flight(monkeypatch, tmp_path: Path, pool_file: str) -> None:  # noqa: ANN001
    """With a test registered the board ends the games in flight once it decides, cuts torn
    lines off the games files, and looks every two seconds; --drain-on-stop keeps the old
    wait, and a match without a test has nothing to stop it."""
    from pokeuraou.workqueue import DEFAULT_POLL

    assert DEFAULT_POLL == 2.0
    code, _, _ = _run(monkeypatch, tmp_path / "a", pool_file, "--games", "3", "--sprt", "0", "10")
    assert code == 0
    assert _LAST_RUN["cancel_on_stop"] is True and _LAST_RUN["poll"] == DEFAULT_POLL
    assert tuple(_LAST_RUN["torn_patterns"]) == sprt.GAME_FILES
    code, _, _ = _run(monkeypatch, tmp_path / "b", pool_file, "--games", "3", "--sprt", "0", "10",
                      "--drain-on-stop", "--poll", "7")
    assert code == 0 and _LAST_RUN["cancel_on_stop"] is False and _LAST_RUN["poll"] == 7.0
    code, _, _ = _run(monkeypatch, tmp_path / "c", pool_file, "--games", "3")
    assert code == 0 and _LAST_RUN["cancel_on_stop"] is False


def test_compact_reaches_every_worker(monkeypatch, tmp_path: Path, pool_file: str) -> None:  # noqa: ANN001
    from pokeuraou import engine_client, rustworker

    monkeypatch.setattr(engine_client, "require_current_binary", lambda: None)
    for flags, wanted in (((), False), (("--compact",), True)):
        out = tmp_path / ("compact" if wanted else "full")
        code, _, _ = _run(monkeypatch, out, pool_file, "--games", "2", *flags)
        assert code == 0
        command = _LAST_RUN["build"](3, "127.0.0.1:9")
        assert ("--compact" in command) is wanted
        assert command[command.index("--games-out") + 1].endswith("games-worker3.jsonl")
        manifest = json.loads((out / "run.json").read_bytes())
        assert json.dumps(manifest).count('"compact": ' + json.dumps(wanted)) == 1
    assert "--compact" in rustworker.board_command(
        Path("c.json"), "h:1", Path("g.jsonl"), Path("s.jsonl"), queue="h:2", compact=True)
