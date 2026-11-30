"""Run manifests (`pokeuraou.runmanifest`), their check in `queue_restart.py merge` and
`match_queue.py`, `tools/run_job.py`, and `tools/q_teach.py fill`'s server cleanup and
served-leaf provenance."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from pokeuraou import runmanifest

from ._harness import load_tool

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ runmanifest


def _manifest(tmp_path: Path, **overrides) -> dict:  # noqa: ANN003
    model = tmp_path / "value.pt"
    if not model.exists():
        model.write_bytes(b"weights-a")
    kwargs = {"pool": "regmc-matchupweb", "seed": 1, "games": 10,
              "value_models": [str(model)], "q_models": {"q": "missing-q.pt"}}
    kwargs.update(overrides)
    return runmanifest.build_manifest("generation", ["generate_queue.py", "--seed", "1"], **kwargs)


def test_file_sha256_or_none(tmp_path: Path) -> None:
    path = tmp_path / "m.pt"
    path.write_bytes(b"abc")
    assert runmanifest.file_sha256_or_none(path) == hashlib.sha256(b"abc").hexdigest()
    assert runmanifest.file_sha256_or_none("a.pt") is None
    assert runmanifest.file_sha256_or_none(tmp_path) is None  # a directory


def test_build_manifest_records_models_and_git(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, baseline_models=["b.pt"], extra={"limit": 12})
    assert manifest["kind"] == "generation"
    assert manifest["pool"] == "regmc-matchupweb" and manifest["seed"] == 1
    assert manifest["games"] == 10 and manifest["extra"] == {"limit": 12}
    assert manifest["createdAt"].endswith("+00:00")
    value = manifest["models"]["value"][0]
    assert value["name"] == "value.pt"
    assert value["sha256"] == hashlib.sha256(b"weights-a").hexdigest()
    assert manifest["models"]["baseline"] == [{"path": "b.pt", "name": "b.pt", "sha256": None}]
    assert manifest["models"]["q"] == [
        {"arm": "q", "path": "missing-q.pt", "name": "missing-q.pt", "sha256": None}]
    assert set(manifest["git"]) == {"head", "dirty"}
    json.dumps(manifest)  # serialisable


def test_git_info_without_a_repository(tmp_path: Path) -> None:
    assert runmanifest.git_info(tmp_path) == {"head": None, "dirty": None}


def test_write_manifest_is_lf_json(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path)
    path = runmanifest.write_manifest(tmp_path / "out", manifest)
    assert path == tmp_path / "out" / "run.json"
    data = path.read_bytes()
    assert b"\r\n" not in data and data.endswith(b"\n")
    assert json.loads(data) == manifest


def test_compare_manifests(tmp_path: Path) -> None:
    base = _manifest(tmp_path)
    assert runmanifest.compare_manifests(base, _manifest(tmp_path, games=99)) == []
    reasons = runmanifest.compare_manifests(base, _manifest(tmp_path, pool="other", seed=2))
    assert any(r.startswith("pool") for r in reasons) and any(r.startswith("seed") for r in reasons)
    other_model = tmp_path / "other.pt"
    other_model.write_bytes(b"weights-b")
    reasons = runmanifest.compare_manifests(base, _manifest(tmp_path, value_models=[str(other_model)]))
    assert len(reasons) == 1 and reasons[0].startswith("value model 0: sha256")
    # Dummy paths have no digest and are not compared.
    assert runmanifest.compare_manifests(
        _manifest(tmp_path, value_models=["a.pt"]), _manifest(tmp_path, value_models=["b.pt"])) == []
    # A q digest that differs, and an arm on one side only.
    q1, q2 = tmp_path / "q1.pt", tmp_path / "q2.pt"
    q1.write_bytes(b"q1")
    q2.write_bytes(b"q2")
    reasons = runmanifest.compare_manifests(
        _manifest(tmp_path, q_models={"q": str(q1)}),
        _manifest(tmp_path, q_models={"q": str(q2), "q2": str(q2)}))
    assert any("q model q" in r for r in reasons) and any("'q2'" in r for r in reasons)
    # A manifest without the fields (or missing pool / seed) compares nothing.
    assert runmanifest.compare_manifests({}, base) == []


# ------------------------------------------------------------------ queue_restart merge


def _games(path: Path, indices: list[int]) -> None:
    path.write_bytes(b"".join(json.dumps({"gameIndex": i}).encode() + b"\n" for i in indices))


def _merge_dirs(tmp_path: Path) -> tuple[Path, Path]:
    out, resume = tmp_path / "out", tmp_path / "r1"
    out.mkdir(parents=True)
    resume.mkdir(parents=True)
    _games(out / "games-worker0.jsonl", [0, 1])
    _games(resume / "games-worker0.jsonl", [2, 3])
    return out, resume


def test_merge_refuses_a_mismatched_manifest(tmp_path: Path) -> None:
    queue_restart = load_tool("queue_restart")
    out, resume = _merge_dirs(tmp_path)
    runmanifest.write_manifest(out, _manifest(tmp_path))
    runmanifest.write_manifest(resume, _manifest(tmp_path, seed=2))
    with pytest.raises(SystemExit, match="--allow-mismatch") as stopped:
        queue_restart.merge(out, resume, "r1")
    assert "seed" in str(stopped.value)
    assert (resume / "games-worker0.jsonl").exists() and not (out / "games-r1-worker0.jsonl").exists()
    assert queue_restart.merge(out, resume, "r1", allow_mismatch=True) == 2
    assert (out / "games-r1-worker0.jsonl").exists()


def test_merge_with_matching_or_missing_manifests(tmp_path: Path) -> None:
    queue_restart = load_tool("queue_restart")
    out, resume = _merge_dirs(tmp_path / "same")
    runmanifest.write_manifest(out, _manifest(tmp_path))
    runmanifest.write_manifest(resume, _manifest(tmp_path, games=5))
    assert queue_restart.merge(out, resume, "r1") == 2
    out, resume = _merge_dirs(tmp_path / "one")
    runmanifest.write_manifest(out, _manifest(tmp_path))
    runmanifest.write_manifest(out / "elsewhere", _manifest(tmp_path, seed=9))
    assert queue_restart.merge(out, resume, "r1") == 2  # the resume has no run.json


def test_merge_cli_flag(tmp_path: Path) -> None:
    out, resume = _merge_dirs(tmp_path)
    runmanifest.write_manifest(out, _manifest(tmp_path))
    runmanifest.write_manifest(resume, _manifest(tmp_path, pool="other"))
    command = [sys.executable, str(ROOT / "tools" / "queue_restart.py"), "merge",
               str(out), str(resume), "r1"]
    refused = subprocess.run(command, capture_output=True, text=True, check=False)  # noqa: S603
    assert refused.returncode != 0 and "pool" in refused.stderr
    allowed = subprocess.run([*command, "--allow-mismatch"], capture_output=True, text=True,  # noqa: S603
                             check=False)
    assert allowed.returncode == 0, allowed.stderr


# ------------------------------------------------------------------ match_queue


def test_match_queue_writes_and_archives_its_manifest(monkeypatch, tmp_path: Path) -> None:  # noqa: ANN001
    from .test_poolplay import _variants, _write_pool
    from .test_sprt_resume import _run

    pool = str(_write_pool(tmp_path / "pool.json", _variants()))
    out = tmp_path / "out"
    code, jobs, _ = _run(monkeypatch, out, pool, "--games", "3")
    assert code == 0 and jobs == list(range(6))
    first = json.loads((out / "run.json").read_bytes())
    assert first["kind"] == "match" and first["seed"] == 77 and first["pool"] == pool
    assert [m["name"] for m in first["models"]["value"]] == ["a.pt"]
    assert first["models"]["baseline"][0]["sha256"] is None
    # A refused resume (another worker config) leaves the manifest where it was.
    code, jobs, _ = _run(monkeypatch, out, pool, "--games", "3", "--resume", config=b'{"k": 2}\n')
    assert "another worker config" in str(code) and jobs is None
    assert not (out / "run.resume1.json").exists()
    code, jobs, _ = _run(monkeypatch, out, pool, "--games", "3", "--resume")
    assert code == 0 and jobs == list(range(6))
    assert json.loads((out / "run.resume1.json").read_bytes()) == first
    assert json.loads((out / "run.json").read_bytes())["extra"]["resume"] is True


# ------------------------------------------------------------------ run_job


def _run_job(out: Path, *command: str, flags: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    return subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "tools" / "run_job.py"), "--out", str(out), *flags, "--",
         *command],
        capture_output=True, check=False,
    )


def _status(out: Path) -> dict:
    data = (out / "run-status.json").read_bytes()
    assert b"\r\n" not in data
    return json.loads(data)


def test_run_job_success_without_games(tmp_path: Path) -> None:
    out = tmp_path / "job"
    done = _run_job(out, sys.executable, "-c", "print('hello')")
    assert done.returncode == 0, done.stdout
    assert b"hello" in done.stdout
    assert b"hello" in (out / "job.log").read_bytes()
    status = _status(out)
    assert status["status"] == "DONE" and status["exitCode"] == 0 and status["games"] == 0
    assert status["errorLogs"] == [] and status["command"][0] == sys.executable
    assert {"startedAt", "finishedAt", "elapsedSeconds"} <= set(status)
    assert (out / "DONE").exists() and not (out / "FAILED").exists()
    assert b"\r\n" not in (out / "DONE").read_bytes()


def test_run_job_failure_exit_code_replaces_a_stale_done(tmp_path: Path) -> None:
    out = tmp_path / "job"
    assert _run_job(out, sys.executable, "-c", "pass").returncode == 0
    failed = _run_job(out, sys.executable, "-c", "import sys; sys.exit(3)")
    assert failed.returncode == 3
    status = _status(out)
    assert status["status"] == "FAILED" and status["exitCode"] == 3
    assert (out / "FAILED").exists() and not (out / "DONE").exists()
    assert "exit 3" in (out / "FAILED").read_text(encoding="utf-8")


def test_run_job_expect_games(tmp_path: Path) -> None:
    out = tmp_path / "job"
    empty = _run_job(out, sys.executable, "-c", "pass", flags=("--expect-games",))
    assert empty.returncode != 0
    assert _status(out)["status"] == "FAILED"
    assert "no games" in (out / "FAILED").read_text(encoding="utf-8")
    write_games = ("import pathlib, sys; pathlib.Path(sys.argv[1]).write_bytes("
                   "b'{\"gameIndex\": 0}\\n{\"gameIndex\": 1}\\n')")
    ok = _run_job(out, sys.executable, "-c", write_games, str(out / "games-worker0.jsonl"),
                  flags=("--expect-games",))
    assert ok.returncode == 0, ok.stdout
    status = _status(out)
    assert status["status"] == "DONE" and status["games"] == 2
    assert (out / "DONE").exists() and not (out / "FAILED").exists()


@pytest.mark.parametrize("text", [
    "Traceback (most recent call last):\\n  File x\\nValueError: boom",
    "thread 'main' panicked at src/main.rs:1:1:\\noops",
])
def test_run_job_finds_an_error_in_a_log(tmp_path: Path, text: str) -> None:
    out = tmp_path / "job"
    (out / "logs").mkdir(parents=True)
    # Exits 0, but a worker's log says it crashed.
    script = f"import pathlib, sys; pathlib.Path(sys.argv[1]).write_text({text!r} + '\\n')"
    ended = _run_job(out, sys.executable, "-c", script, str(out / "logs" / "worker3.log"))
    assert ended.returncode == 1
    status = _status(out)
    assert status["status"] == "FAILED" and status["exitCode"] == 0
    assert [Path(p).name for p in status["errorLogs"]] == ["worker3.log"]


def test_run_job_finds_an_error_in_its_own_output(tmp_path: Path) -> None:
    out = tmp_path / "job"
    ended = _run_job(out, sys.executable, "-c", "print('Traceback (most recent call last):')")
    assert ended.returncode == 1
    assert [Path(p).name for p in _status(out)["errorLogs"]] == ["job.log"]


def test_failed_marker_is_read_by_ratings(tmp_path: Path) -> None:
    ratings = load_tool("ratings")
    run = tmp_path / "run"
    run.mkdir()
    (run / "FAILED").write_bytes(b"run: FAILED (exit 1), 0 games, 0m1s\n")
    ok = tmp_path / "ok"
    ok.mkdir()
    (ok / "DONE").write_bytes(b"ok: ok, 3 games, 0m1s\n")
    _files, failed = ratings.read_games(tmp_path)
    assert failed == {"run": "run: run: FAILED (exit 1), 0 games, 0m1s"}


# ------------------------------------------------------------------ q_teach


class _FakeServer:
    def __init__(self) -> None:
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        return 0 if self.terminated or self.killed else None

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        self.killed = True


def _fill_args(tmp_path: Path, **overrides) -> argparse.Namespace:  # noqa: ANN003
    values = {
        "worker": None, "out": tmp_path / "shards", "served": 2, "value": ["a.pt"],
        "regulation": "gen9championsvgc2026regmc", "index": tmp_path / "index.npz",
        "start": 0, "stop": 10, "shard": 5, "pool": "regmc-matchupweb", "device": "cuda",
        "check_every": 0, "branch_spread": False, "games_dir": None, "jobs": 2,
        "inference": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


@pytest.mark.parametrize("failure", [KeyboardInterrupt, OSError])
def test_q_teach_fill_stops_its_servers_on_an_error(monkeypatch, tmp_path: Path, failure) -> None:  # noqa: ANN001
    from pokeuraou import inference

    q_teach = load_tool("q_teach")
    servers: list[_FakeServer] = []

    def fake_start_server(arms, **_kwargs):  # noqa: ANN001, ANN202
        servers.append(_FakeServer())
        return servers[-1], f"127.0.0.1:{len(servers)}"

    def failing_popen(*_args, **_kwargs):  # noqa: ANN002, ANN003, ANN202
        raise failure("stopped")

    stopped: list[list] = []
    real_stop = getattr(q_teach, "stop_servers", None)

    def recording_stop(processes, timeout=30.0):  # noqa: ANN001, ANN202
        stopped.append(list(processes))
        real_stop(processes, timeout)

    monkeypatch.setattr(inference, "start_server", fake_start_server)
    monkeypatch.setattr(q_teach.subprocess, "Popen", failing_popen)
    # raising=False: before the fix there was no stop_servers, and the leak is what fails.
    monkeypatch.setattr(q_teach, "stop_servers", recording_stop, raising=False)
    with pytest.raises(failure):
        q_teach.run_fill(_fill_args(tmp_path))
    assert len(servers) == 2 and all(s.terminated for s in servers)
    assert any(group == servers for group in stopped)


def test_q_teach_fill_stops_its_servers_on_success(monkeypatch, tmp_path: Path) -> None:  # noqa: ANN001
    from pokeuraou import inference

    q_teach = load_tool("q_teach")
    servers: list[_FakeServer] = []
    workers: list[_FakeServer] = []

    def fake_start_server(arms, **_kwargs):  # noqa: ANN001, ANN202
        servers.append(_FakeServer())
        return servers[-1], "127.0.0.1:1"

    def fake_popen(command, **_kwargs):  # noqa: ANN001, ANN202
        assert "--inference" in command
        workers.append(_FakeServer())
        return workers[-1]

    monkeypatch.setattr(inference, "start_server", fake_start_server)
    monkeypatch.setattr(q_teach.subprocess, "Popen", fake_popen)
    q_teach.run_fill(_fill_args(tmp_path, served=1))
    assert len(workers) == 2 and servers[0].terminated


def test_q_teach_served_shard_meta_keeps_the_value_files(tmp_path: Path) -> None:
    q_teach = load_tool("q_teach")
    model = tmp_path / "value-mc9.pt"
    model.write_bytes(b"net")
    served = q_teach.shard_meta(
        argparse.Namespace(value=[str(model), "missing.pt"], inference="127.0.0.1:1",
                           device="cuda", worker=3), "pool-id", "pool-sha")
    assert served["value"] == ["value-mc9.pt", "missing.pt"]
    assert served["value_sha256"] == [hashlib.sha256(b"net").hexdigest(), None]
    assert served["served"] is True and served["device"] == "served"
    assert served["pool"] == "pool-id" and served["pool_sha256"] == "pool-sha" and served["worker"] == 3
    direct = q_teach.shard_meta(
        argparse.Namespace(value=[str(model)], inference=None, device="cpu", worker=0), "p", "s")
    assert direct["served"] is False and direct["device"] == "cpu"
    assert direct["value"] == ["value-mc9.pt"]
