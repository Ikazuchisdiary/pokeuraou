"""`tools/time_match.py` defaults its leaf, Q and VPQ to the pool's regulation's shipped ones.

The bug this holds shut: an M-D match with no ``--value`` played M-C's ``value-mc7`` leaf,
because the default was the registry's top-level (M-C) entry whatever the pool. The pool
here is a stub file holding only its ``regulation`` (the defaults read nothing else), and
the repository root is a temporary directory holding empty model files, so nothing needs
``data/``, torch or a server.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokeuraou import regulation, shipped

from ._harness import load_tool

MC = "gen9championsvgc2026regmc"
MD = "gen9championsvgc2026regmd"
VP_ARM = "seconds=4,clock=wall,search=sm,sm_prior=vp"


@pytest.fixture
def tm():  # noqa: ANN201
    return load_tool("time_match")


@pytest.fixture
def root(tmp_path: Path, monkeypatch) -> Path:  # noqa: ANN001
    """A repository root holding every shipped model file (empty)."""
    for entry in shipped.load_shipped()["regulations"].values():
        for kind in ("value", "vpq", "q"):
            paths = entry.get(kind) or []
            for rel in [paths] if isinstance(paths, str) else paths:
                (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / rel).write_bytes(b"")
    monkeypatch.setattr(regulation, "repo_root", lambda: tmp_path)
    return tmp_path


def _pool(directory: Path, format_id: str) -> Path:
    path = directory / f"pool-{format_id}.json"
    path.write_bytes(json.dumps({"id": "stub", "regulation": format_id, "teams": []}).encode())
    return path


def _args(tm, root: Path, format_id: str, *arms: str, extra: tuple[str, ...] = ()):  # noqa: ANN001, ANN202
    arms = arms or ("long:seconds=1", "short:seconds=0.5")
    argv = [a for spec in arms for a in ("--arm", spec)]
    return tm.parse_args([*argv, "--pool", str(_pool(root, format_id)), "--pairs", "1",
                          "--out", str(root / "out"), *extra])


def test_an_md_pool_reads_md_models_not_mc(tm, root: Path) -> None:  # noqa: ANN001
    values, q_path = tm.files(_args(tm, root, MD))
    expected = [Path(p).name for p in shipped.for_regulation(MD)["value"]]
    assert [v.name for v in values] == expected
    assert [v.name for v in values] != [Path(p).name for p in shipped.for_regulation(MC)["value"]]
    assert q_path == root / shipped.for_regulation(MD)["q"]


def test_an_mc_pool_reads_mc_models(tm, root: Path) -> None:  # noqa: ANN001
    """The positive control: the default does move with the pool's regulation."""
    values, q_path = tm.files(_args(tm, root, MC))
    assert [v.name for v in values] == ["value-mc7.pt", "value-mc7-s1.pt"]
    assert q_path == root / shipped.for_regulation(MC)["q"]


def test_a_named_leaf_wins_and_reads_no_pool(tm, root: Path, tmp_path: Path) -> None:  # noqa: ANN001
    leaf = tmp_path / "mine.pt"
    leaf.write_bytes(b"")
    q = tmp_path / "q.pt"
    q.write_bytes(b"")
    args = _args(tm, root, MD, extra=("--value", str(leaf), "--q-model", str(q)))
    args.pool = str(root / "no-such-pool.json")
    assert tm.files(args) == ([leaf], q)


def test_an_unlisted_regulation_stops_rather_than_taking_mc(tm, root: Path) -> None:  # noqa: ANN001
    with pytest.raises(KeyError, match="no shipped models"):
        tm.files(_args(tm, root, "gen9championsvgc2026regmb"))


def test_a_vp_reading_condition_defaults_to_the_regulations_vpq(tm, root: Path) -> None:  # noqa: ANN001
    args = _args(tm, root, MD, f"cand:{VP_ARM}", "base:seconds=4,clock=wall")
    tm.default_vpq(args)
    expected_vpq = [Path(p).name for p in shipped.for_regulation(MD)["vpq"]]
    assert [Path(p).name for p in args.vpq_model] == expected_vpq
    # A run with no condition reading a VPQ gets none (its served arms stay as they were).
    plain = _args(tm, root, MD)
    tm.default_vpq(plain)
    assert plain.vpq_model is None
    # M-C ships no VPQ: nothing is filled in (the condition check then says what is missing).
    mc = _args(tm, root, MC, f"cand:{VP_ARM}", "base:seconds=4,clock=wall")
    tm.default_vpq(mc)
    assert mc.vpq_model is None


def test_the_other_condition_with_its_own_vpq_does_not_pull_the_default(tm, root: Path,  # noqa: ANN001
                                                                       tmp_path: Path) -> None:
    other = tmp_path / "other-vp.pt"
    other.write_bytes(b"")
    args = _args(tm, root, MD, "cand:seconds=4,clock=wall", f"base:{VP_ARM}",
                 extra=("--other-vpq-model", str(other)))
    tm.default_vpq(args)
    assert args.vpq_model is None


def test_an_unnamed_search_is_msm_on_the_regulations_vpq(tm, root: Path) -> None:  # noqa: ANN001
    """The time match plays a person's default agent: M-SM, on the vp prior (and the vp root
    menus, so no Q) where the regulation ships a VPQ, written into each condition."""
    from pokeuraou import timematch

    md = _args(tm, root, MD)
    tm.default_search(md)
    assert md.arm == ["long:seconds=1,search=sm,sm_prior=vp", "short:seconds=0.5,search=sm,sm_prior=vp"]
    tested, other = tm.conditions(md)
    assert (tested.search, tested.sm_prior) == ("sm", "vp") and not tested.uses_q
    assert not tm.needs_q(md)
    tm.default_vpq(md)
    assert [Path(p).name for p in md.vpq_model] == ["vpq-md4.pt", "vpq-md4-s1.pt"]
    assert tm.files(md)[1] is None, "no condition asks the Q"
    # Reg M-C ships no VPQ: M-SM on its Q, which the match then serves.
    mc = _args(tm, root, MC)
    tm.default_search(mc)
    assert mc.arm == ["long:seconds=1,search=sm,sm_prior=q", "short:seconds=0.5,search=sm,sm_prior=q"]
    assert tm.needs_q(mc) and tm.files(mc)[1] == root / shipped.for_regulation(MC)["q"]
    # Named settings stay: the deepening for legacy comparisons, and a named prior.
    named = _args(tm, root, MD, "old:seconds=1,search=deepen", "q:seconds=1,sm_prior=q")
    tm.default_search(named)
    assert named.arm == ["old:seconds=1,search=deepen", "q:seconds=1,sm_prior=q,search=sm"]
    assert timematch.parse_condition(named.arm[1]).uses_q


def test_the_other_condition_reads_its_own_vpq_by_default(tm, root: Path, tmp_path: Path) -> None:  # noqa: ANN001
    """Reg M-C with --other-vpq-model: only the other condition has a VPQ to read."""
    other = tmp_path / "other-vp.pt"
    other.write_bytes(b"")
    args = _args(tm, root, MC, extra=("--other-vpq-model", str(other)))
    tm.default_search(args)
    assert args.arm == ["long:seconds=1,search=sm,sm_prior=q", "short:seconds=0.5,search=sm,sm_prior=vp"]


def test_the_pool_defaults_to_the_default_regulations(tm, root: Path) -> None:  # noqa: ANN001
    argv = ["--arm", "a:seconds=1", "--arm", "b:seconds=1", "--pairs", "1", "--out", str(root / "o")]
    assert tm.parse_args(argv).pool == shipped.for_regulation(MD)["pool"]
    assert tm.parse_args([*argv, "--regulation", "regmc"]).pool == shipped.for_regulation(MC)["pool"]
