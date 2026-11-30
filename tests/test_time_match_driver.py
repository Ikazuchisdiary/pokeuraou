"""`tools/time_match.py`'s driver: the SPRT's looks read the games files incrementally, and
``--parallel auto`` fills the machine on the count clock only."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from pokeuraou.sprt import Sprt

from ._harness import load_tool


@pytest.fixture(scope="module")
def time_match():  # noqa: ANN201
    return load_tool("time_match")


def _line(pair: int, game: int, tested_won: bool | None) -> bytes:
    return (json.dumps({
        "pair": pair, "game": game, "endReason": "wipeout" if tested_won is not None else "turn-cap",
        "testedScore": None if tested_won is None else float(tested_won),
    }) + "\n").encode()


class _Queue:
    def __init__(self, resolved: set[int]) -> None:
        self._resolved = resolved

    def resolved(self) -> set[int]:
        return set(self._resolved)


def test_the_tail_reads_only_whole_lines_and_only_once(time_match, tmp_path: Path) -> None:  # noqa: ANN001
    games = tmp_path / "games-worker0.jsonl"
    games.write_bytes(_line(0, 0, True) + _line(0, 1, False)[:7])
    tail = time_match.LineTail(tmp_path)
    assert [ln["pair"] for ln in tail()] == [0]
    with games.open("ab") as handle:
        handle.write(_line(0, 1, False)[7:] + _line(1, 0, True))
    (tmp_path / "games-worker1.jsonl").write_bytes(_line(1, 1, True))
    assert sorted((ln["pair"], ln["game"]) for ln in tail()) == [(0, 0), (0, 1), (1, 0), (1, 1)]
    # Incremental: what was read is not parsed again.
    games.write_bytes(b"x" * games.stat().st_size)
    assert len(tail()) == 4


def test_an_incremental_monitor_stops_where_a_whole_read_does(time_match, tmp_path: Path) -> None:  # noqa: ANN001
    pairs = 300
    won = [(p * 2654435761) % 100 < 80 for p in range(2 * pairs)]
    live = tmp_path / "live"
    live.mkdir()
    monitor = time_match.Monitor(live, 0, Sprt(0, 10))
    reason = None
    for p in range(pairs):
        with (live / f"games-worker{p % 3}.jsonl").open("ab") as handle:
            handle.write(_line(p, 0, won[2 * p] if p % 17 else None) + _line(p, 1, won[2 * p + 1]))
        if p % 5 == 4:
            reason = monitor(_Queue(set(range(p + 1))))
            if reason:
                break
    assert reason is not None and "accepted H1" in reason, "positive control: the run decides"
    whole = time_match.Monitor(live, 0, Sprt(0, 10))
    assert whole(_Queue(set(range(pairs)))) == reason
    for key in ("decision", "pairs", "counts", "llr", "stoppedAtPair", "skippedPairs", "llrTrail"):
        assert monitor.state()[key] == whole.state()[key], key


def test_parallel_auto_fills_the_machine_on_the_count_clock_only(time_match) -> None:  # noqa: ANN001
    count = ["a:seconds=1,clock=count", "b:seconds=2,clock=count"]
    assert time_match.resolve_parallel("auto", count) == os.cpu_count()
    assert time_match.resolve_parallel(
        "auto", ["a:seconds=1,clock=count,threads=2", "b:seconds=2,clock=count"]
    ) == (os.cpu_count() or 1) // 2
    assert time_match.resolve_parallel("auto", ["a:seconds=1", "b:seconds=2,clock=count"]) == 2
    assert time_match.resolve_parallel("5", count) == 5
    for bad in ("0", "many"):
        with pytest.raises(SystemExit):
            time_match.resolve_parallel(bad, count)
    assert time_match.parse_args([
        "--arm", count[0], "--arm", count[1], "--out", "x", "--pairs", "1",
    ]).parallel == 2
