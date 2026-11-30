"""A decided run ends its games in flight at once instead of waiting for them.

`run_workers(cancel_on_stop=True)` kills the workers still holding games when the monitor
stops the run, and every process they started: a match's worker starts ports and selection
readers, and a killed parent on Windows leaves its children running. A worker killed while
writing leaves a torn last line, which is cut off (and kept as `.torn`) before the run
returns, so every reader of the games files sees whole lines only.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import psutil

from pokeuraou.workqueue import WorkQueue, cut_torn_tails, run_workers

#: A worker: indices below `fast` are written whole at once; any other starts a child that
#: sleeps, writes half a line, and hangs -- a game in flight when the run decides.
WORKER = """
import json, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, {src!r})
from pokeuraou.workqueue import WorkClient
out = Path({out!r})
worker = int(sys.argv[1])
games = out / f"games-worker{{worker}}.jsonl"
with WorkClient(sys.argv[2]) as client:
    while (index := client.take()) is not None:
        if index < {fast}:
            with games.open("ab") as handle:
                handle.write((json.dumps({{"index": index}}) + "\\n").encode())
            client.finish(index)
            continue
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        with games.open("ab") as handle:
            handle.write(b'{{"index": ' + str(index).encode() + b', "torn')
        (out / f"child-{{worker}}.pid").write_text(str(child.pid))
        time.sleep(120)
"""


def _src_dir() -> str:
    return str(Path(__file__).resolve().parents[1] / "src")


def test_a_decided_run_ends_its_games_in_flight_at_once(tmp_path: Path) -> None:
    fast = 4
    workers = 3
    script = tmp_path / "worker.py"
    script.write_bytes(WORKER.format(src=_src_dir(), out=str(tmp_path), fast=fast).encode())

    def monitor(queue: WorkQueue) -> str | None:
        # Decided once the fast games are in and every worker is stuck in a game of its own.
        hung = len(list(tmp_path.glob("child-*.pid")))
        if set(range(fast)) <= queue.resolved() and hung == workers:
            return "decided"
        return None

    outcome: dict = {}
    started = time.perf_counter()
    code = run_workers(
        range(10), lambda k, address: [sys.executable, str(script), str(k), address],
        workers=workers, out_dir=tmp_path, monitor=monitor, poll=0.1, outcome=outcome,
        cancel_on_stop=True, torn_patterns=("games-*worker*.jsonl",),
    )
    took = time.perf_counter() - started
    assert took < 60, f"the run waited for its games in flight ({took:.0f}s)"
    assert code == 0, outcome
    assert outcome["monitorStop"] == "decided"
    assert outcome["failed"] == 0, "a worker the stop ended was counted as failed"
    assert outcome["cancelledWorkers"] == workers
    assert outcome["leftUnplayed"] == 0
    assert outcome["dropped"] == 10 - fast
    # The control that games were in flight: each hung worker left half a line, now cut off.
    torn = sorted(tmp_path.glob("games-worker*.jsonl.torn"))
    assert len(torn) == workers
    indices = []
    for path in sorted(tmp_path.glob("games-worker*.jsonl")):
        raw = path.read_bytes()
        assert not raw or raw.endswith(b"\n")
        indices += [json.loads(line)["index"] for line in raw.splitlines() if line.strip()]
    assert sorted(indices) == list(range(fast))
    # The workers' own children went with them.
    children = [int(p.read_text()) for p in tmp_path.glob("child-*.pid")]
    deadline = time.time() + 10
    while time.time() < deadline and any(psutil.pid_exists(pid) for pid in children):
        time.sleep(0.1)
    alive = [pid for pid in children if psutil.pid_exists(pid)
             and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE]
    assert not alive, f"children of the ended workers still run: {alive}"


def test_a_cancelled_queue_drops_what_was_held() -> None:
    queue = WorkQueue(range(6))
    assert queue.take(1) == 0
    assert queue.take(2) == 1
    queue.finish(1, 0)
    assert queue.take(1) == 2
    assert queue.close() == 3
    assert queue.remaining == 2
    assert queue.drop_held() == 2
    assert queue.remaining == 0
    assert sorted(queue.dropped) == [1, 2, 3, 4, 5]
    assert queue.release(1) == [] and queue.release(2) == []
    assert queue.resolved() == {0}


def test_torn_tails_are_cut_for_every_pattern_once(tmp_path: Path) -> None:
    whole = tmp_path / "games-worker0.jsonl"
    whole.write_bytes(b'{"a": 1}\n')
    torn = tmp_path / "transcripts-worker0.jsonl"
    torn.write_bytes(b'{"a": 1}\n{"b"')
    cut = cut_torn_tails(tmp_path, ("games-*worker*.jsonl", "*-worker0.jsonl",
                                    "transcripts-worker*.jsonl"))
    assert cut == [(torn, 4)]
    assert torn.read_bytes() == b'{"a": 1}\n'
    assert (tmp_path / "transcripts-worker0.jsonl.torn").read_bytes() == b'{"b"'
    assert whole.read_bytes() == b'{"a": 1}\n'
    assert cut_torn_tails(tmp_path, ("*.jsonl",)) == []
