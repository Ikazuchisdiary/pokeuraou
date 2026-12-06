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
