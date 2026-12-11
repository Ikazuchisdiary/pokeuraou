"""Unit tests for per-condition VPQ arms (`vpq.using`, `timematch.Match.other_vpq`,
`time_match --other-vpq-model`)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from pokeuraou import timematch, vpq

ROOT = Path(__file__).resolve().parents[1]


def _load_time_match():
    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    spec = importlib.util.spec_from_file_location("time_match_mod", ROOT / "tools" / "time_match.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_vpq_using_restores_previous_and_empty() -> None:
    sentinel_a = object()
    sentinel_b = object()
    key = "_test_using_slot"

    with pytest.raises(RuntimeError):
        vpq.installed(key)

    with vpq.using(sentinel_a, key):
        assert vpq.installed(key) is sentinel_a
        with vpq.using(sentinel_b, key):
            assert vpq.installed(key) is sentinel_b
        assert vpq.installed(key) is sentinel_a

    with pytest.raises(RuntimeError):
        vpq.installed(key)

    with pytest.raises(ValueError, match="boom"), vpq.using(sentinel_a, key):
        assert vpq.installed(key) is sentinel_a
        raise ValueError("boom")

    with pytest.raises(RuntimeError):
        vpq.installed(key)


def test_match_solve_key_and_vpq_of_split_when_other_vpq_set() -> None:
    tested = timematch.parse_condition(
        "cand:seconds=4,clock=wall,search=sm,sm_prior=vp,selection=stage=sm;sims=64;width=8"
    )
    other = timematch.parse_condition(
        "base:seconds=4,clock=wall,search=sm,sm_prior=vp,selection=stage=sm;sims=64;width=8"
    )
    vp_a = object()
    vp_b = object()

    shared = timematch.Match(
        reg=None,
        evaluate=None,
        leaf_name="leaf",
        rank_fill="q",
        bench_drop="none",
        tested=tested,
        other=other,
        seed=0,
        max_turns=10,
    )
    assert shared.solve_key(tested) == shared.solve_key(other)
    assert shared.vpq_of(tested) is None
    assert shared.vpq_of(other) is None

    split = timematch.Match(
        reg=None,
        evaluate=None,
        leaf_name="leaf",
        rank_fill="q",
        bench_drop="none",
        tested=tested,
        other=other,
        seed=0,
        max_turns=10,
        tested_vpq=vp_a,
        other_vpq=vp_b,
    )
    assert split.solve_key(tested) != split.solve_key(other)
    assert split.vpq_of(tested) is vp_a
    assert split.vpq_of(other) is vp_b


def test_time_match_cli_other_vpq_model_validation(tmp_path: Path) -> None:
    tm = _load_time_match()
    fake_a = tmp_path / "a.pt"
    fake_b = tmp_path / "b.pt"
    fake_a.write_bytes(b"a")
    fake_b.write_bytes(b"b")

    args = tm.parse_args([
        "--arm", "cand:seconds=4,clock=wall,search=sm,sm_prior=vp,selection=stage=sm;sims=64;width=8",
        "--arm", "base:seconds=4,clock=wall,search=sm,sm_prior=vp,selection=stage=sm;sims=64;width=8",
        "--vpq-model", str(fake_a),
        "--other-vpq-model", str(fake_b),
        "--served",
        "--pairs", "1",
        "--out", str(tmp_path / "out"),
    ])
    tested, other = tm.conditions(args)
    assert tested.name == "cand"
    assert other.name == "base"
    assert tm.other_vpq_files(args) == [fake_b]

    # --selection-pool must be rejected when --other-vpq-model is used with other.selection
    args_pool = tm.parse_args([
        "--arm", "cand:seconds=4,clock=wall,search=sm,sm_prior=vp,selection=stage=sm;sims=64;width=8",
        "--arm", "base:seconds=4,clock=wall,search=sm,sm_prior=vp,selection=stage=sm;sims=64;width=8",
        "--vpq-model", str(fake_a),
        "--other-vpq-model", str(fake_b),
        "--served",
        "--selection-pool",
        "--pairs", "1",
        "--out", str(tmp_path / "out2"),
    ])
    with pytest.raises(SystemExit, match="--selection-pool"):
        tm.conditions(args_pool)


# --------------------------------------------------------------------------------------------
# IKA-FJ: one inference server for every arm of a --served run


ARM_SPEC = "seconds=4,clock=wall,search=sm,sm_prior=vp,selection=stage=sm;sims=64;width=8"


def _files(tmp_path: Path, *names: str) -> list[Path]:
    out = []
    for name in names:
        path = tmp_path / name
        path.write_bytes(name.encode())
        out.append(path)
    return out


def _vpq_vs_vpq_argv(tmp_path: Path, *extra: str) -> list[str]:
    value, other, vp_a, vp_b, q = _files(tmp_path, "v.pt", "ov.pt", "a.pt", "b.pt", "q.pt")
    return [
        "--arm", f"cand:{ARM_SPEC}", "--arm", f"base:{ARM_SPEC}",
        "--value", str(value), "--other-value", str(other), "--q-model", str(q),
        "--vpq-model", str(vp_a), "--other-vpq-model", str(vp_b),
        "--served", "--pairs", "1", "--out", str(tmp_path / "out"),
        # The tests ask for --parallel 7 whatever the machine; unpinned, the driver splits the
        # logical cores evenly and refuses 7 processes on a 4-core CI runner.
        "--cpu-sets", "none", *extra,
    ]


def test_the_arms_and_their_slots(tmp_path: Path) -> None:
    tm = _load_time_match()
    args = tm.parse_args(_vpq_vs_vpq_argv(tmp_path, "--parallel", "7"))
    values, _q = tm.files(args)
    arms, vpq_arms = tm.served_arms(args, values)
    assert arms == {"value": [tmp_path / "v.pt"], tm.OTHER_ARM: [tmp_path / "ov.pt"]}
    assert vpq_arms == {"vpq": [tmp_path / "a.pt"], tm.OTHER_VPQ_ARM: [tmp_path / "b.pt"]}
    # One slot a game process (each asks one thing at a time), within the bound.
    assert tm.served_slots(args) == 7
    assert tm.served_slots(tm.parse_args(_vpq_vs_vpq_argv(tmp_path, "--parallel", "1"))) == 2
    wide = tm.parse_args(_vpq_vs_vpq_argv(tmp_path, "--parallel", "14"))
    assert tm.served_slots(wide) == tm.MAX_SERVED_SLOTS
    # Without the other condition's files, the server holds the tested ones only.
    plain = tm.parse_args([
        "--arm", f"cand:{ARM_SPEC}", "--arm", f"base:{ARM_SPEC}", "--value", str(tmp_path / "v.pt"),
        "--q-model", str(tmp_path / "q.pt"), "--served", "--pairs", "1", "--out", str(tmp_path / "o2"),
    ])
    assert tm.served_arms(plain, [tmp_path / "v.pt"]) == ({"value": [tmp_path / "v.pt"]}, {})


def test_a_worker_reads_the_other_conditions_arms_by_the_names_it_is_given(tmp_path: Path) -> None:
    tm = _load_time_match()
    args = tm.parse_args(_vpq_vs_vpq_argv(tmp_path))
    # A server a person started holds each condition's files under the old names.
    assert (args.other_arm, args.other_vpq_arm) == ("value", "vpq")
    named = tm.parse_args([*_vpq_vs_vpq_argv(tmp_path), "--other-arm", tm.OTHER_ARM,
                           "--other-vpq-arm", tm.OTHER_VPQ_ARM])
    assert (named.other_arm, named.other_vpq_arm) == ("other-value", "other-vpq")


def _drive(tm, tmp_path: Path, monkeypatch, argv: list[str]):  # noqa: ANN001, ANN202
    """Run the driver up to its workers: (the servers it started, worker 0's and 1's command
    lines, whether every server was ended)."""
    from pokeuraou import inference

    started: list[dict] = []

    class Process:
        terminated = False

        def terminate(self) -> None:
            self.terminated = True

    processes: list[Process] = []

    def fake_start(arms, **kwargs):  # noqa: ANN001, ANN003, ANN202
        started.append({"arms": arms, **kwargs})
        processes.append(Process())
        return processes[-1], f"127.0.0.1:{9 + len(started)}"

    commands: list[list[str]] = []

    class Stop(Exception):
        pass

    def fake_run(numbers, command, **_kwargs):  # noqa: ANN001, ANN003, ANN202
        commands.extend([command(0, "127.0.0.1:8"), command(1, "127.0.0.1:8")])
        raise Stop

    monkeypatch.setattr(inference, "start_server", fake_start)
    monkeypatch.setattr(tm, "run_workers", fake_run)
    monkeypatch.setattr(tm, "server_shared", lambda address: {})
    with pytest.raises(Stop):
        tm.driver(tm.parse_args(argv), argv)
    return started, commands, all(p.terminated for p in processes)


def _flag(command: list[str], name: str) -> str | None:
    return command[command.index(name) + 1] if name in command else None


def test_the_driver_gives_each_condition_its_own_server(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Two servers by default (one process tops out below two): each condition's leaf and VPQ under
    the names a server a person starts uses, and the Q on the tested condition's when asked."""
    from .test_poolplay import _variants, _write_pool

    tm = _load_time_match()
    pool = _write_pool(tmp_path / "pool.json", _variants())
    argv = _vpq_vs_vpq_argv(tmp_path, "--parallel", "7", "--pool", str(pool))
    argv[argv.index("--arm") + 1] = f"cand:{ARM_SPEC},sm_root=q"
    started, commands, ended = _drive(tm, tmp_path, monkeypatch, argv)
    assert len(started) == 2 and ended
    tested, other = started
    assert tested["arms"] == {"value": [tmp_path / "v.pt"]} and set(tested["vpq_arms"]) == {"vpq"}
    assert set(tested["q_arms"]) == {"q"} and other["q_arms"] is None
    assert other["arms"] == {"value": [tmp_path / "ov.pt"]}
    assert other["vpq_arms"] == {"vpq": [tmp_path / "b.pt"]}
    assert tested["slots"] == other["slots"] == 4
    for worker in commands:
        assert _flag(worker, "--inference") == "127.0.0.1:10"
        assert _flag(worker, "--other-inference") == "127.0.0.1:11"
        assert "--q-inference" not in worker and "--other-arm" not in worker
        parsed = tm.parse_args(worker[2:])
        assert (parsed.other_arm, parsed.other_vpq_arm) == ("value", "vpq")


def test_one_server_holds_every_arm_with_servers_1(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    from .test_poolplay import _variants, _write_pool

    tm = _load_time_match()
    pool = _write_pool(tmp_path / "pool.json", _variants())
    argv = _vpq_vs_vpq_argv(tmp_path, "--parallel", "3", "--pool", str(pool), "--servers", "1")
    argv[argv.index("--arm") + 1] = f"cand:{ARM_SPEC},sm_root=q"
    started, commands, ended = _drive(tm, tmp_path, monkeypatch, argv)
    assert len(started) == 1 and ended
    one = started[0]
    assert set(one["arms"]) == {"value", tm.OTHER_ARM}
    assert set(one["vpq_arms"]) == {"vpq", tm.OTHER_VPQ_ARM} and set(one["q_arms"]) == {"q"}
    assert one["slots"] == 8
    worker = commands[0]
    assert _flag(worker, "--inference") == _flag(worker, "--other-inference") == "127.0.0.1:10"
    assert _flag(worker, "--other-arm") == tm.OTHER_ARM
    assert _flag(worker, "--other-vpq-arm") == tm.OTHER_VPQ_ARM
    parsed = tm.parse_args(worker[2:])
    assert (parsed.other_arm, parsed.other_vpq_arm) == (tm.OTHER_ARM, tm.OTHER_VPQ_ARM)


def test_one_leaf_is_dealt_over_two_servers_of_the_same_arms(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    from .test_poolplay import _variants, _write_pool

    tm = _load_time_match()
    pool = _write_pool(tmp_path / "pool.json", _variants())
    value, vp, q = _files(tmp_path, "v.pt", "a.pt", "q.pt")
    argv = ["--arm", f"cand:{ARM_SPEC},sm_root=q", "--arm", f"base:{ARM_SPEC},sm_root=q",
            "--value", str(value), "--vpq-model", str(vp), "--q-model", str(q), "--served",
            "--pairs", "2", "--parallel", "7", "--cpu-sets", "none", "--pool", str(pool),
            "--out", str(tmp_path / "out")]
    started, commands, ended = _drive(tm, tmp_path, monkeypatch, argv)
    assert len(started) == 2 and ended
    assert started[0]["arms"] == started[1]["arms"] == {"value": [value]}
    assert started[0]["vpq_arms"] == started[1]["vpq_arms"] == {"vpq": [vp]}
    assert all(set(s["q_arms"]) == {"q"} for s in started) and started[0]["slots"] == 4
    assert [_flag(c, "--inference") for c in commands] == ["127.0.0.1:10", "127.0.0.1:11"]
    assert all("--other-inference" not in c for c in commands)


def test_selection_pool_scales_slots_by_server_share(tmp_path: Path) -> None:
    """--selection-pool caps total slots across servers so two servers do not double VRAM."""
    tm = _load_time_match()
    value, vp, q = _files(tmp_path, "v.pt", "a.pt", "q.pt")
    args = tm.parse_args([
        "--arm", f"cand:{ARM_SPEC}", "--arm", f"base:{ARM_SPEC}", "--value", str(value),
        "--vpq-model", str(vp), "--q-model", str(q), "--served", "--selection-pool",
        "--pairs", "1", "--parallel", "4", "--out", str(tmp_path / "out"),
    ])
    assert tm.served_slots(args, 1.0) == tm.MAX_SERVED_SLOTS
    assert tm.served_slots(args, 0.5) == 4
    plan, mode = tm.served_plan(args, [value])
    assert mode == "dealt" and [s["slots"] for s in plan] == [4, 4]


def test_a_second_server_failure_ends_the_first(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """If the second inference server fails to start, the first server is terminated."""
    from pokeuraou import inference

    from .test_poolplay import _variants, _write_pool

    tm = _load_time_match()
    pool = _write_pool(tmp_path / "pool.json", _variants())
    argv = _vpq_vs_vpq_argv(tmp_path, "--parallel", "4", "--pool", str(pool))

    class Process:
        terminated = False

        def terminate(self) -> None:
            self.terminated = True

    first = Process()
    calls = 0

    def fake_start(_arms, **_kwargs):  # noqa: ANN001, ANN003, ANN202
        nonlocal calls
        calls += 1
        if calls == 1:
            return first, "127.0.0.1:10"
        raise SystemExit("inference server exited before naming an address")

    monkeypatch.setattr(inference, "start_server", fake_start)
    with pytest.raises(SystemExit, match="before naming an address"):
        tm.driver(tm.parse_args(argv), argv)
    assert first.terminated is True


def test_served_rejects_other_inference(tmp_path: Path) -> None:
    from .test_poolplay import _variants, _write_pool

    tm = _load_time_match()
    pool = _write_pool(tmp_path / "pool.json", _variants())
    argv = _vpq_vs_vpq_argv(
        tmp_path, "--parallel", "2", "--pool", str(pool), "--other-inference", "127.0.0.1:9999",
    )
    with pytest.raises(SystemExit, match="do not combine with --other-inference"):
        tm.driver(tm.parse_args(argv), argv)


def test_vp_rooted_conditions_start_no_q(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    """Two ``search=sm,sm_prior=vp,sm_root=vp`` conditions ask no Q: no server holds one, the
    run names none (a missing --q-model file is no stop), and the settings say so. The positive
    control: one condition with the Q's root menus puts the Q back on the tested server."""
    from .test_poolplay import _variants, _write_pool

    tm = _load_time_match()
    pool = _write_pool(tmp_path / "pool.json", _variants())
    vp_spec = ARM_SPEC + ",sm_root=vp"
    argv = _vpq_vs_vpq_argv(tmp_path, "--parallel", "7", "--pool", str(pool))
    argv[argv.index("--arm") + 1] = f"cand:{vp_spec}"
    argv[argv.index("--arm", argv.index("--arm") + 1) + 1] = f"base:{vp_spec}"
    (tmp_path / "q.pt").unlink()
    args = tm.parse_args(argv)
    assert not tm.needs_q(args)
    values, q_path = tm.files(args)
    assert q_path is None
    plan, mode = tm.served_plan(args, values, with_q=False)
    assert mode == "split" and not any(one["q"] for one in plan)
    tested, other = tm.conditions(args)
    fixed = tm.settings(args, tested, other, values, q_path)
    assert fixed["qModel"] is None and fixed["rankFill"] == "vp"
    assert fixed["tested"]["sm_root"] == "vp"
    started, _commands, ended = _drive(tm, tmp_path, monkeypatch, argv)
    assert len(started) == 2 and ended
    assert all(one["q_arms"] is None for one in started)
    # The positive control: one arm explicitly asking for Q root menus brings the Q back.
    mixed = _vpq_vs_vpq_argv(tmp_path, "--parallel", "7", "--pool", str(pool))
    mixed[mixed.index("--arm") + 1] = f"cand:{vp_spec}"
    mixed[mixed.index("--arm", mixed.index("--arm") + 1) + 1] = f"base:{ARM_SPEC},sm_root=q"
    margs = tm.parse_args(mixed)
    assert tm.needs_q(margs) and tm.files(margs)[1] == tmp_path / "q.pt"
