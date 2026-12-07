"""Runs a long job and records how it ended, on Windows and Linux alike.

The cross-platform successor to the retired `tools/run_and_report.sh`: starting and watching are one
step, so the ending is written down whatever it was.

    uv run python tools/run_job.py --out DIR [--expect-games] [--log PATH] -- COMMAND [ARGS...]

The job's stdout and stderr go to the console and to `<out>/job.log` (or `--log`), with
`PYTHONUNBUFFERED=1`. When it ends:

* the job log, `<out>/*.log` and `<out>/logs/*.log` are scanned for a Python traceback
  (`Traceback (most recent call last):`) and a Rust panic (`panicked at`);
* the lines of `<out>/games-*.jsonl` are counted (both layouts: `games-seedN` and
  `games-workerN`). Zero games fails the run only with `--expect-games`, so training or
  encoding jobs can use this too;
* `<out>/run-status.json` is written atomically (LF): status DONE or FAILED, exit code,
  start and end times, elapsed seconds, command, games and the logs with an error marker;
* `<out>/DONE` or `<out>/FAILED` holds the one-line verdict (the other one is removed), for
  watchers and `tools/ratings.py`.

Exit status: 0 on DONE; the job's own code if it failed, else 1.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou.atomicfile import json_bytes, write_bytes_atomic  # noqa: E402

#: Byte markers of a crash in a log.
ERROR_MARKERS = (b"Traceback (most recent call last):", b"panicked at")

_CHUNK = 1 << 20


def _now() -> str:
    return _dt.datetime.now(_dt.UTC).isoformat(timespec="seconds")


def log_has_error(path: Path) -> bool:
    """Whether `path` holds any `ERROR_MARKERS`, read in chunks."""
    overlap = max(len(m) for m in ERROR_MARKERS) - 1
    try:
        with path.open("rb") as handle:
            tail = b""
            while chunk := handle.read(_CHUNK):
                window = tail + chunk
                if any(m in window for m in ERROR_MARKERS):
                    return True
                tail = window[-overlap:]
    except OSError:
        return False
    return False


def error_logs(out: Path, job_log: Path) -> list[str]:
    """The logs (job log, `<out>/*.log`, `<out>/logs/*.log`) with an error marker."""
    candidates = {job_log.resolve(): job_log}
    for pattern in ("*.log", "logs/*.log"):
        for path in sorted(out.glob(pattern)):
            candidates.setdefault(path.resolve(), path)
    return [str(path) for path in candidates.values() if path.is_file() and log_has_error(path)]


def count_games(out: Path) -> int:
    """Non-blank lines across `<out>/games-*.jsonl`."""
    total = 0
    for path in sorted(out.glob("games-*.jsonl")):
        with path.open("rb") as handle:
            total += sum(1 for line in handle if line.strip())
    return total


def run(command: Sequence[str], job_log: Path) -> int:
    """Runs `command`, teeing its merged output to the console and `job_log`; its exit code."""
    env = dict(os.environ)
    env["PYTHONUNBUFFERED"] = "1"
    job_log.parent.mkdir(parents=True, exist_ok=True)
    console = getattr(sys.stdout, "buffer", None)
    with job_log.open("wb") as log:
        try:
            process = subprocess.Popen(  # noqa: S603
                list(command), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        except OSError as error:
            message = f"run_job: could not start {command[0]!r}: {error}\n".encode()
            log.write(message)
            if console is not None:
                console.write(message)
                console.flush()
            return 127
        assert process.stdout is not None
        try:
            for line in iter(process.stdout.readline, b""):
                log.write(line)
                log.flush()
                if console is not None:
                    console.write(line)
                    console.flush()
            return process.wait()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            log.write(b"run_job: interrupted\n")
            return 130


def verdict(code: int, errors: list[str], games: int, *, expect_games: bool) -> str:
    if code != 0:
        return f"FAILED (exit {code})"
    if errors:
        return f"FAILED ({len(errors)} log(s) with a traceback or panic)"
    if expect_games and games == 0:
        return "FAILED (no games written)"
    return "ok"


def write_markers(out: Path, status: str, line: str) -> None:
    """`<out>/DONE` or `<out>/FAILED` with `line`; the other marker removed."""
    keep, drop = ("DONE", "FAILED") if status == "DONE" else ("FAILED", "DONE")
    (out / drop).unlink(missing_ok=True)
    write_bytes_atomic(out / keep, (line + "\n").encode("utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: run_job.py --out DIR [--expect-games] [--log PATH] -- COMMAND [ARGS...]",
              file=sys.stderr)
        return 2
    split = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect-games", action="store_true",
                    help="fail when no games-*.jsonl line was written")
    ap.add_argument("--log", type=Path, default=None, help="default: <out>/job.log")
    args = ap.parse_args(argv[:split])
    command = argv[split + 1:]
    if not command:
        ap.error("no command after --")
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    job_log: Path = args.log or out / "job.log"
    # A re-run starts with no verdict on disk.
    for stale in ("DONE", "FAILED", "run-status.json"):
        (out / stale).unlink(missing_ok=True)

    started_at, started = _now(), time.monotonic()
    code = run(command, job_log)
    elapsed = time.monotonic() - started
    errors = error_logs(out, job_log)
    games = count_games(out)
    said = verdict(code, errors, games, expect_games=args.expect_games)
    status = "DONE" if said == "ok" else "FAILED"
    write_bytes_atomic(out / "run-status.json", json_bytes({
        "status": status,
        "verdict": said,
        "exitCode": code,
        "startedAt": started_at,
        "finishedAt": _now(),
        "elapsedSeconds": round(elapsed, 3),
        "command": command,
        "games": games,
        "errorLogs": errors,
    }))
    seconds = int(elapsed)
    line = f"{out.name}: {said}, {games} games, {seconds // 60}m{seconds % 60}s"
    write_markers(out, status, line)
    print(line, flush=True)
    if status == "DONE":
        return 0
    return code if code != 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
