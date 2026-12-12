"""`tools/presolve_selection.py`: which pairs are solved, what is skipped, and what is checked.

No GPU, server or engine runs here. The deep M-SM solve is replaced by a function that returns a
well-formed `BookEntry`; what is held is everything around it:

- **the pairs**: a manifest's pairs only (a manifest of another pool stops the run), or every
  pair of a small pool; "every pair" of a wide pool is refused;
- **resume and the content store**: a pair already in ``--out`` is not solved, a pair in the
  content store is copied (even from a pool with the teams in another order) and a pair solved
  is written to both, in the files generation reads;
- **the sharding**: the pending pairs are dealt by stride, every pair to exactly one worker;
- **the checks**: mirror mean, duality gap and missing pairs, each in the exit code;
- **``--dry-run``** starts nothing and writes nothing, and the arguments are validated.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pokeuraou.damage import register_mega_stones
from pokeuraou.pair_sample import PairManifestError, shard, write_manifest
from pokeuraou.pool import load_pool
from pokeuraou.poolplay import content_store_for_leaf
from pokeuraou.selection_cache import BookEntry

from ._harness import load_tool
from .test_poolplay import _variants, _write_pool

tool = load_tool("presolve_selection")

LEAF = "value:vpq-test"
SELECTIONS = list(itertools.permutations(range(6), 4))[:90]


def fake_entry(teams, lo: int, hi: int, *, value: float | None = None, gap: float = 0.0) -> BookEntry:  # noqa: ANN001
    """A well-formed solve of pair (lo, hi): uniform strategies, value 0.5 for a mirror."""
    uniform = np.full(90, 1.0 / 90.0)
    row, col = teams[lo], teams[hi]
    return BookEntry(
        key=f"{row.id}|{col.id}", player=col.name, place=0, selections=tuple(SELECTIONS),
        our_strategy=uniform.copy(), our_ev_loss=np.zeros(90), class_weights=np.ones(1),
        class_sets=(tuple(col.sets),), their_strategies=(uniform.copy(),),
        their_ev_loss=(np.zeros(90),), value=0.5 if value is None else value, duality_gap=gap,
        model="fake",
    )


@pytest.fixture(scope="module")
def pool_path(tmp_path_factory) -> Path:  # noqa: ANN001
    return _write_pool(tmp_path_factory.mktemp("pool") / "p.json", _variants())


@pytest.fixture(scope="module")
def pool(pool_path):  # noqa: ANN001, ANN201
    loaded = load_pool(pool_path)
    register_mega_stones(loaded.reg)
    return loaded


@pytest.fixture(scope="module")
def identity(pool_path):  # noqa: ANN001, ANN201
    return tool.read_identity(pool_path)


def plan_for(tmp_path: Path, identity, pairs, *, out: Path | None = None,  # noqa: ANN001, PLR0913
             content: Path | None = None, workers: int = 2, label: str = LEAF) -> dict:
    """A coordinator's plan for ``pairs`` (cached ones split off by the files in ``out``)."""
    out = out or tmp_path / "out"
    out.mkdir(parents=True, exist_ok=True)
    cached, pending = tool.split_cached(pairs, out)
    job = tmp_path / "job"
    job.mkdir(exist_ok=True)
    return {
        "pool": {"id": identity.id, "sha256": identity.sha256, "teams": identity.teams,
                 "format": identity.format_id, "path": str(identity.path)},
        "out": str(out), "jobDir": str(job), "tag": f"{identity.sha256}|{label}", "label": label,
        "model": label, "leafArm": "vpq", "reading": tool.reading_spec(256, 16), "workers": workers,
        "contentRoot": None if content is None else str(content), "addresses": ["x:1"],
        "pending": [list(p) for p in pending], "cached": [list(p) for p in cached],
    }


def run_all_workers(plan: dict, pool, solved: list) -> list[dict]:  # noqa: ANN001
    """Every worker of the plan, one after the other, solving with `fake_entry`."""
    def solve(lo: int, hi: int) -> BookEntry:
        solved.append((lo, hi))
        return fake_entry(pool.teams, lo, hi)

    return [tool.solve_shard(plan, k, pool.reg, pool.teams, solve) for k in range(plan["workers"])]


# ------------------------------------------------------------------------- pairs


def test_a_manifest_lists_the_pairs_and_nothing_else(tmp_path, identity, pool) -> None:  # noqa: ANN001
    listed = [(0, 1), (1, 2), (2, 2)]
    manifest = tmp_path / "m.json"
    write_manifest(manifest, listed, teams=3, pool_id=pool.id, pool_sha256=pool.sha256)
    assert tool.listed_pairs(identity, manifest, 10) == listed


def test_a_manifest_of_another_pool_stops_the_run(tmp_path, identity) -> None:  # noqa: ANN001
    wrong_size = tmp_path / "size.json"
    write_manifest(wrong_size, [(0, 1)], teams=9)
    with pytest.raises(PairManifestError, match="3 teams|9 teams"):
        tool.listed_pairs(identity, wrong_size, 10)
    wrong_pool = tmp_path / "sha.json"
    write_manifest(wrong_pool, [(0, 1)], teams=3, pool_sha256="c" * 64)
    with pytest.raises(PairManifestError, match="sha256"):
        tool.listed_pairs(identity, wrong_pool, 10)


def test_without_a_manifest_every_pair_of_a_small_pool_and_none_of_a_wide_one(identity) -> None:  # noqa: ANN001
    assert tool.listed_pairs(identity, None, 100) == [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
    with pytest.raises(ValueError, match="--max-pairs"):
        tool.listed_pairs(identity, None, 5)


def test_the_stride_deals_every_pair_to_exactly_one_worker() -> None:
    pairs = [(a, b) for a in range(20) for b in range(a, 20)][:101]
    for workers in (1, 2, 7, 16):
        dealt = [shard(pairs, k, workers) for k in range(workers)]
        assert sorted(p for share in dealt for p in share) == sorted(pairs)
        assert [len(s) for s in dealt] == tool.shard_report(len(pairs), workers)


def test_a_leaf_is_labelled_as_generation_labels_it() -> None:
    assert tool.leaf_label_of(["data/models/vpq-md4.pt"]) == "value:vpq-md4"
    assert tool.leaf_label_of(["a/vpq-md4.pt", "a/vpq-md4-s1.pt"]) == "value:vpq-md4x2"
    assert tool.leaf_label_of(["a/value-md4-s1.pt"]) == "value:value-md4"
    with pytest.raises(ValueError, match="at least one"):
        tool.leaf_label_of([])


def test_the_reading_is_the_two_stage_msm_of_the_earlier_presolves() -> None:
    assert tool.reading_spec(256, 16) == "stage=sm,sims=256,width=16,rects=8-11,confirm=2,shift=add"
    assert tool.reading_spec(512, 12).startswith("stage=sm,sims=512,width=12,")


# ------------------------------------------------------------------------- the store


def test_the_index_files_are_named_as_generation_names_them(tmp_path) -> None:  # noqa: ANN001
    assert tool.index_path(tmp_path, 3, 41).name == "003-041.json"
    assert tool.index_path(tmp_path, 1203, 3999).name == "1203-3999.json"


def test_a_resumed_run_solves_only_the_pairs_it_does_not_have(tmp_path, identity, pool) -> None:  # noqa: ANN001
    pairs = tool.listed_pairs(identity, None, 100)
    first_plan = plan_for(tmp_path, identity, pairs[:3])
    solved: list = []
    run_all_workers(first_plan, pool, solved)
    assert sorted(solved) == pairs[:3]

    # The second run lists every pair: the first three are in --out, so they are not pending.
    second_plan = plan_for(tmp_path, identity, pairs)
    assert [tuple(p) for p in second_plan["cached"]] == pairs[:3]
    assert [tuple(p) for p in second_plan["pending"]] == pairs[3:]
    again: list = []
    run_all_workers(second_plan, pool, again)
    assert sorted(again) == pairs[3:]
    assert sorted(p.name for p in (tmp_path / "out").glob("*.json")) == [
        tool.index_path(tmp_path, lo, hi).name for lo, hi in pairs
    ]

    third: list = []
    run_all_workers(plan_for(tmp_path, identity, pairs), pool, third)
    assert third == []  # nothing pending: a finished store is a no-op


def test_the_files_carry_the_tag_and_names_generation_checks(tmp_path, identity, pool) -> None:  # noqa: ANN001
    plan = plan_for(tmp_path, identity, [(0, 2)])
    run_all_workers(plan, pool, [])
    data = json.loads(tool.index_path(tmp_path / "out", 0, 2).read_bytes().decode("utf-8"))
    assert data["tag"] == f"{identity.sha256}|{LEAF}"
    assert data["pair"] == [0, 2]
    assert data["teams"] == [pool.teams[0].id, pool.teams[2].id]
    assert len(data["entry"]["ourStrategy"]) == 90


def test_the_content_store_skips_what_another_run_solved(tmp_path, identity, pool) -> None:  # noqa: ANN001
    content = tmp_path / "content"
    pairs = [(0, 1), (1, 2), (2, 2)]
    first: list = []
    run_all_workers(plan_for(tmp_path / "a", identity, pairs, content=content), pool, first)
    assert sorted(first) == pairs
    assert len(list(content_store_for_leaf(content, LEAF).glob("*.json"))) == 3

    # Another --out, same content store: every pair is copied, none solved.
    second_plan = plan_for(tmp_path / "b", identity, pairs, content=content)
    second: list = []
    done = run_all_workers(second_plan, pool, second)
    assert second == []
    assert sum(d["fromContentStore"] for d in done) == 3 and sum(d["solved"] for d in done) == 0
    for lo, hi in pairs:  # ... and copied into the index store generation reads
        assert tool.index_path(tmp_path / "b" / "out", lo, hi).exists()


def test_the_content_store_is_keyed_on_the_sheets_not_their_positions(tmp_path, identity, pool) -> None:  # noqa: ANN001
    """The same teams in the reverse order are the same pairs: nothing is solved again."""
    content = tmp_path / "content"
    run_all_workers(plan_for(tmp_path / "a", identity, [(0, 1), (0, 2)], content=content), pool, [])

    reverse = tmp_path / "reverse.json"
    _write_pool(reverse, list(reversed(_variants())))
    reversed_identity = tool.read_identity(reverse)
    reversed_pool = load_pool(reverse)
    register_mega_stones(reversed_pool.reg)
    # Position 2 <-> 0 and 1 <-> 1: the pairs (0,1) and (0,2) are (2,1) -> (1,2) and (2,0) -> (0,2) here.
    plan = plan_for(tmp_path / "b", reversed_identity, [(1, 2), (0, 2)], content=content)
    solved: list = []
    done = run_all_workers(plan, reversed_pool, solved)
    assert solved == []
    assert sum(d["fromContentStore"] for d in done) == 2


def test_a_pair_in_out_but_not_in_the_content_store_is_added_to_it(tmp_path, identity, pool) -> None:  # noqa: ANN001
    run_all_workers(plan_for(tmp_path, identity, [(0, 1), (1, 2)]), pool, [])
    content = tmp_path / "content"
    plan = plan_for(tmp_path, identity, [(0, 1), (1, 2)], content=content)
    assert plan["pending"] == [] and len(plan["cached"]) == 2
    run_all_workers(plan, pool, [])
    assert len(list(content_store_for_leaf(content, LEAF).glob("*.json"))) == 2


def test_a_mirror_is_solved_with_one_strategy_for_both_chairs(tmp_path, identity, pool) -> None:  # noqa: ANN001
    entry = fake_entry(pool.teams, 1, 1)
    entry.their_strategies = (np.full(90, 0.0),)
    tool.mirror_symmetrised(entry)
    assert np.array_equal(entry.their_strategies[0], entry.our_strategy)


def test_a_file_of_another_pool_or_leaf_is_refused(tmp_path, identity, pool) -> None:  # noqa: ANN001
    run_all_workers(plan_for(tmp_path, identity, [(0, 1)]), pool, [])
    good = f"{identity.sha256}|{LEAF}"
    tool.check_store_tags(tmp_path / "out", [(0, 1)], good)
    with pytest.raises(ValueError, match="another pool or leaf"):
        tool.check_store_tags(tmp_path / "out", [(0, 1)], f"{identity.sha256}|value:other")
    with pytest.raises(ValueError, match="another pool or leaf"):
        tool.check_store_tags(tmp_path / "out", [(0, 1)], f"{'d' * 64}|{LEAF}")
    broken = tool.index_path(tmp_path / "out", 1, 2)
    broken.write_bytes(b"{not json")
    with pytest.raises(ValueError, match="not a readable store file"):
        tool.check_store_tags(tmp_path / "out", [(1, 2)], good)


# ------------------------------------------------------------------------- the checks


def solved_store(tmp_path: Path, identity, pool, *, mirror_value: float = 0.5, gap: float = 0.0) -> list:  # noqa: ANN001
    pairs = tool.listed_pairs(identity, None, 100)
    plan = plan_for(tmp_path, identity, pairs)

    def solve(lo: int, hi: int) -> BookEntry:
        return fake_entry(pool.teams, lo, hi, value=mirror_value if lo == hi else 0.4, gap=gap)

    for k in range(plan["workers"]):
        tool.solve_shard(plan, k, pool.reg, pool.teams, solve)
    return pairs


def test_a_clean_store_passes_and_reports_mirror_and_gap(tmp_path, identity, pool) -> None:  # noqa: ANN001
    pairs = solved_store(tmp_path, identity, pool, gap=1e-13)
    tag = f"{identity.sha256}|{LEAF}"
    summary = tool.verify_store(tmp_path / "out", pairs, tag, gap_tol=1e-6, mirror_tol=0.01)
    assert summary["problems"] == []
    assert summary["mirrors"] == 3 and summary["mirrorMean"] == pytest.approx(0.5)
    assert summary["mirrorSE"] == pytest.approx(0.0)
    assert summary["maxGap"] == pytest.approx(1e-13) and summary["missing"] == 0
    summary.update(cachedInOut=0, fromContentStore=0, solvedNow=6, wallSeconds=1.0)
    line = tool.format_summary(summary)
    assert "pairs 6" in line and "solved now 6" in line and "mirror 0.50000" in line and "max_gap" in line


def test_a_mirror_off_half_a_big_gap_or_a_missing_pair_each_fail_the_check(tmp_path, identity, pool) -> None:  # noqa: ANN001
    tag = f"{identity.sha256}|{LEAF}"
    pairs = solved_store(tmp_path / "mirror", identity, pool, mirror_value=0.6)
    bad = tool.verify_store(tmp_path / "mirror" / "out", pairs, tag, gap_tol=1e-6, mirror_tol=0.01)
    assert any("mirror mean" in p for p in bad["problems"])

    pairs = solved_store(tmp_path / "gap", identity, pool, gap=1e-3)
    bad = tool.verify_store(tmp_path / "gap" / "out", pairs, tag, gap_tol=1e-6, mirror_tol=0.01)
    assert any("duality gap" in p for p in bad["problems"])

    pairs = solved_store(tmp_path / "gone", identity, pool)
    tool.index_path(tmp_path / "gone" / "out", 0, 1).unlink()
    bad = tool.verify_store(tmp_path / "gone" / "out", pairs, tag, gap_tol=1e-6, mirror_tol=0.01)
    assert bad["missing"] == 1 and any("missing" in p for p in bad["problems"])


# ------------------------------------------------------------------------- the command line


def args_for(pool_path: Path, tmp_path: Path, *more: str, models: bool = True) -> list[str]:
    """The command line of a run; ``models`` makes the files it names (a dry run needs none)."""
    vpq = tmp_path / "vpq-x.pt"
    if models:
        vpq.write_bytes(b"")
    return ["--pool", str(pool_path), "--out", str(tmp_path / "out"), "--vpq-model", str(vpq), *more]


def test_dry_run_prints_the_plan_and_starts_nothing(tmp_path, pool_path, pool, monkeypatch, capsys) -> None:  # noqa: ANN001
    import pokeuraou.inference as inference

    def boom(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("a dry run must not start a server")

    monkeypatch.setattr(inference, "start_server", boom)
    manifest = tmp_path / "m.json"
    write_manifest(manifest, [(0, 1), (1, 2), (2, 2)], teams=3, pool_id=pool.id, pool_sha256=pool.sha256)
    code = tool.main(args_for(
        pool_path, tmp_path, "--pair-list", str(manifest), "--workers", "2", "--servers", "2",
        "--selection-content-store", str(tmp_path / "content"), "--dry-run"))
    shown = capsys.readouterr().out
    assert code == 0
    assert "pairs: 3 (--pair-list" in shown and "1 mirrors" in shown
    assert "3 teams" in shown and "6 pairs in all" in shown
    assert "reading: stage=sm,sims=256,width=16,rects=8-11,confirm=2,shift=add" in shown
    assert "servers: 2 x 4 slots" in shown
    assert "workers: 2, pairs dealt by stride: 2..1 each (3 in all)" in shown
    assert "|value:vpq-x" in shown  # the label of vpq-x.pt
    assert "content store:" in shown and "dry run" in shown
    assert not (tmp_path / "out").exists() and not (tmp_path / "content").exists()


def test_dry_run_counts_what_is_already_in_out(tmp_path, pool_path, pool, capsys) -> None:  # noqa: ANN001
    out = tmp_path / "out"
    out.mkdir()
    for name in ("000-000.json", "000-001.json"):
        (out / name).write_bytes(b"{}")
    assert tool.main(args_for(pool_path, tmp_path, "--dry-run")) == 0
    assert "2 already in" in capsys.readouterr().out


def test_the_leaf_label_override_is_what_the_store_is_tagged_with(tmp_path, pool_path, capsys) -> None:  # noqa: ANN001
    tool.main(args_for(pool_path, tmp_path, "--leaf-label", "value:vpq-md5", "--dry-run"))
    assert "|value:vpq-md5" in capsys.readouterr().out
    tool.main(["--pool", str(pool_path), "--out", str(tmp_path / "o"), "--vpq-model", "a/vpq-md4.pt",
               "a/vpq-md4-s1.pt", "--dry-run"])
    assert "|value:vpq-md4x2" in capsys.readouterr().out


@pytest.mark.parametrize(
    "flags",
    [
        ["--workers", "0"], ["--servers", "0"], ["--slots", "0"], ["--sims", "0"], ["--width", "0"],
        ["--limit", "-1"], ["--gap-tol", "-1"], ["--max-pairs", "0"],
    ],
)
def test_bad_numbers_are_refused(tmp_path, pool_path, flags) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        tool.main(args_for(pool_path, tmp_path, *flags, "--dry-run"))


def test_pool_and_out_are_required(tmp_path, pool_path) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        tool.main(["--out", str(tmp_path), "--dry-run"])
    with pytest.raises(SystemExit):
        tool.main(["--pool", str(pool_path), "--dry-run"])


def test_a_manifest_of_another_pool_is_refused_with_its_reason(tmp_path, pool_path, capsys) -> None:  # noqa: ANN001
    manifest = tmp_path / "m.json"
    write_manifest(manifest, [(0, 1)], teams=3, pool_sha256="c" * 64)
    with pytest.raises(SystemExit):
        tool.main(args_for(pool_path, tmp_path, "--pair-list", str(manifest), "--dry-run"))
    assert "--pair-list" in capsys.readouterr().err


def test_every_pair_of_a_wide_pool_is_refused_without_a_manifest(tmp_path, pool_path, capsys) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        tool.main(args_for(pool_path, tmp_path, "--max-pairs", "5", "--dry-run"))
    assert "--max-pairs" in capsys.readouterr().err


def test_a_pool_regulation_mismatch_is_refused(tmp_path, pool_path) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        tool.main(args_for(pool_path, tmp_path, "--regulation", "gen9championsvgc2026regmd"))


# ------------------------------------------------------------------------- the coordinator


class _Proc:
    def terminate(self) -> None: ...

    def wait(self, timeout=None) -> int:  # noqa: ANN001
        return 0


def coordinate(monkeypatch, pool, *, mirror_value: float = 0.5, gap: float = 0.0) -> list:  # noqa: ANN001
    """`run` with the servers, the leaf probe and the worker processes replaced: the workers'
    job is `solve_shard` called in this process with a fake solve."""
    import pokeuraou.encode as encode
    import pokeuraou.inference as inference

    started: list = []

    def start_server(arms, **kwargs):  # noqa: ANN001, ANN003, ANN202
        started.append((arms, kwargs))
        return _Proc(), f"127.0.0.1:{4000 + len(started)}"

    class Probe:
        def __init__(self, address, arm, _encoder) -> None:  # noqa: ANN001
            self.arm = arm

        def describe(self) -> list[str]:
            return ["m/vpq-test-s1.pt"] if self.arm == "vpq" else ["m/value-test.pt"]

        def close(self) -> None: ...

    monkeypatch.setattr(inference, "start_server", start_server)
    monkeypatch.setattr(inference, "RemoteValue", Probe)
    monkeypatch.setattr(encode, "Encoder", lambda reg: object())

    def solve(lo: int, hi: int) -> BookEntry:
        return fake_entry(pool.teams, lo, hi, value=mirror_value if lo == hi else 0.4, gap=gap)

    def run_workers(args, plan_path, job, env, total, out):  # noqa: ANN001, ANN202, ARG001, PLR0913
        plan = json.loads(plan_path.read_bytes().decode("utf-8"))
        plan["workers"] = min(args.workers, max(1, len(plan["pending"]) + len(plan["cached"])))
        for k in range(plan["workers"]):
            tool.solve_shard(plan, k, pool.reg, pool.teams, solve)
        return []

    monkeypatch.setattr(tool, "_run_workers", run_workers)
    return started


def test_a_run_solves_the_listed_pairs_and_passes(  # noqa: PLR0913
    tmp_path, pool_path, pool, monkeypatch, capsys  # noqa: ANN001
) -> None:
    started = coordinate(monkeypatch, pool)
    manifest = tmp_path / "m.json"
    listed = [(0, 1), (1, 2), (2, 2)]
    write_manifest(manifest, listed, teams=3, pool_id=pool.id, pool_sha256=pool.sha256)
    content = tmp_path / "content"
    code = tool.main(args_for(pool_path, tmp_path, "--pair-list", str(manifest), "--workers", "2",
                              "--selection-content-store", str(content)))
    assert code == 0
    # Two servers of 4 slots with the VPQ arm named `vpq` and no value arm.
    assert len(started) == 2 and started[0][0] == {}
    assert started[0][1]["vpq_arms"] == {"vpq": [str(tmp_path / "vpq-x.pt")]}
    assert started[0][1]["slots"] == 4
    out = tmp_path / "out"
    assert sorted(p.name for p in out.glob("*.json")) == ["000-001.json", "001-002.json", "002-002.json"]
    summary = json.loads((tmp_path / "out-job" / "summary.json").read_bytes().decode("utf-8"))
    assert summary["solvedNow"] == 3 and summary["cachedInOut"] == 0 and summary["problems"] == []
    assert summary["tag"].endswith("|value:vpq-test")  # the server's own echo of its files
    assert (tmp_path / "out-job" / "DONE").exists()
    assert "solved now 3" in capsys.readouterr().out

    # A rerun: all cached, nothing solved, and it still passes.
    started.clear()
    assert tool.main(args_for(pool_path, tmp_path, "--pair-list", str(manifest), "--workers", "2",
                              "--selection-content-store", str(content))) == 0
    again = json.loads((tmp_path / "out-job" / "summary.json").read_bytes().decode("utf-8"))
    assert again["solvedNow"] == 0 and again["cachedInOut"] == 3


def test_the_value_flag_makes_the_value_ensemble_the_leaf(tmp_path, pool_path, pool, monkeypatch) -> None:  # noqa: ANN001
    started = coordinate(monkeypatch, pool)
    value = tmp_path / "value-x.pt"
    value.write_bytes(b"")
    code = tool.main(args_for(pool_path, tmp_path, "--value", str(value), "--workers", "2"))
    assert code == 0
    assert started[0][0] == {"value": [str(value)]}
    summary = json.loads((tmp_path / "out-job" / "summary.json").read_bytes().decode("utf-8"))
    assert summary["tag"].endswith("|value:value-test")


def test_a_failed_check_has_its_own_exit_code_and_no_done_marker(  # noqa: PLR0913
    tmp_path, pool_path, pool, monkeypatch, capsys  # noqa: ANN001
) -> None:
    coordinate(monkeypatch, pool, mirror_value=0.7)
    code = tool.main(args_for(pool_path, tmp_path, "--workers", "2"))
    assert code == tool.EXIT_CHECK_FAILED
    assert "CHECK FAILED: mirror mean" in capsys.readouterr().err
    assert not (tmp_path / "out-job" / "DONE").exists()


def test_an_existing_file_of_another_leaf_stops_before_any_worker(  # noqa: PLR0913
    tmp_path, pool_path, pool, monkeypatch, capsys  # noqa: ANN001
) -> None:
    coordinate(monkeypatch, pool)
    out = tmp_path / "out"
    out.mkdir()
    (out / "000-001.json").write_bytes(json.dumps(
        {"tag": "other|value:else", "pair": [0, 1], "entry": {"ourStrategy": [0.0] * 90}}).encode("utf-8"))
    assert tool.main(args_for(pool_path, tmp_path)) == 1
    assert "another pool or leaf" in capsys.readouterr().err
    assert not (tmp_path / "out-job" / "plan.json").exists()  # no worker was ever planned


def test_a_missing_model_file_is_refused_outside_a_dry_run(tmp_path, pool_path) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        tool.main(args_for(pool_path, tmp_path, models=False))


def test_the_default_models_are_the_shipped_ones() -> None:
    """With no --vpq-model the shipped regulation's VPQ files are used (no file is touched in a dry run)."""
    from pokeuraou.shipped import for_regulation

    shipped = for_regulation("gen9championsvgc2026regmd")
    ns = SimpleNamespace(vpq_model=None, value=None)
    vpq, value = tool.resolve_models(ns, "gen9championsvgc2026regmd", None)  # type: ignore[arg-type]
    assert [Path(p).name for p in vpq] == [Path(p).name for p in shipped["vpq"]] and value is None
