"""`tools/refresh_pools.py`: the command it assembles, the files it refuses to touch, the checks.

Nothing is fetched or built. What is held:

- **every flag it passes is one the tool takes**: `wide_pool.py` and `augment_pool_sp.py` parse the
  assembled command with their own parsers; `fetch_limitless_regmd.py` and `sample_pairs.py` (whose
  parsers are built inside ``main``) are asked for ``--help`` and must list every flag;
- **the pipeline**: ``--offline`` skips the fetch, a fetch writes its pools into the staging
  directory (never ``regmd-eval.json``) and hands its events to `wide_pool.py`, the seed and the
  numbers reach the right tools;
- **nothing is overwritten by accident**: a shipped, excluded or spread pool, the cache, or an
  existing file is refused as an output (``--force`` allows only the last); a fetch into the live
  cache needs ``--update-live-cache``;
- **``--dry-run``** prints the commands, runs none of them and writes nothing;
- **the result is checked on its own**: a holdout team inside the augmented pool, an augmented
  team that is no variant of a train team, or a pair list of another pool file each fail.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from pokeuraou.pair_sample import coverage, sample_pairs, write_manifest
from pokeuraou.regulation import repo_root

from ._harness import load_tool
from .test_poolplay import _roster_team

tool = load_tool("refresh_pools")
wide_pool = load_tool("wide_pool")
augment = load_tool("augment_pool_sp")

REG = "gen9championsvgc2026regmd"
ROOT = repo_root()


def parse(argv: list[str], tmp_path: Path):  # noqa: ANN201
    """The tool's arguments and paths, with every output under ``tmp_path``."""
    ap = tool.build_parser()
    args = ap.parse_args([
        "--train-out", str(tmp_path / "train.json"), "--holdout-out", str(tmp_path / "holdout.json"),
        "--augmented-out", str(tmp_path / "aug.json"), "--pair-list-out", str(tmp_path / "pairs.json"),
        "--work-dir", str(tmp_path / "work"), *argv,
    ])
    return args, tool.resolve(args, ap)


def steps_of(argv: list[str], tmp_path: Path) -> dict[str, list[str]]:
    args, paths = parse(argv, tmp_path)
    return {s.name: s.cmd for s in tool.build_pipeline(args, paths)}


def flags_of(cmd: list[str]) -> list[str]:
    return [c for c in cmd if c.startswith("--")]


def help_of(script: str) -> str:
    done = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "tools" / script), "--help"],
        capture_output=True, text=True, check=True, timeout=120,
    )
    return done.stdout


# ------------------------------------------------------------------------- command assembly


def test_wide_pool_parses_the_command_with_its_own_parser(tmp_path) -> None:  # noqa: ANN001
    cmd = steps_of(["--offline"], tmp_path)["wide_pool"]
    got = wide_pool.build_parser().parse_args(cmd[2:])
    assert got.regulation == REG
    assert got.exclude_pool == ["regmd-eval"]
    assert got.disjoint_on == "sets" and got.near_dup == 1
    assert got.holdout_fraction == 0.1 and got.seed == 1
    assert got.holdout_out == str(tmp_path / "holdout.json") and got.out == str(tmp_path / "train.json")
    assert set(got.spread_pools) <= set(tool.DEFAULT_SPREAD_POOLS)  # the ones on disk
    assert got.perturb is False and got.tournaments_from is None


def test_augment_parses_the_command_with_its_own_parser(tmp_path) -> None:  # noqa: ANN001
    cmd = steps_of(["--offline", "--variants", "3", "--perturb-rate", "0.5", "--seed", "7"], tmp_path)[
        "augment_pool_sp"]
    got = augment.build_parser().parse_args(cmd[2:])
    assert got.src == str(tmp_path / "train.json") and got.out == str(tmp_path / "aug.json")
    assert got.variants == 3 and got.perturb_rate == 0.5 and got.seed == 7
    assert got.regulation == REG


def test_the_other_two_tools_list_every_flag_it_passes(tmp_path) -> None:  # noqa: ANN001
    steps = steps_of(["--cache", str(tmp_path / "stage"), "--update-live-cache"], tmp_path)
    for step, script in (("fetch", "fetch_limitless_regmd.py"), ("sample_pairs", "sample_pairs.py")):
        text = help_of(script)
        for flag in flags_of(steps[step][2:]):
            assert flag in text, f"{script} has no {flag}"


def test_the_numbers_reach_the_tools_that_use_them(tmp_path) -> None:  # noqa: ANN001
    steps = steps_of(["--offline", "--pairs", "123", "--seed", "9", "--holdout-fraction", "0.2",
                      "--near-dup", "0", "--disjoint-on", "species"], tmp_path)
    sample = steps["sample_pairs"]
    assert sample[sample.index("--pairs") + 1] == "123" and sample[sample.index("--seed") + 1] == "9"
    assert sample[sample.index("--pool") + 1] == str(tmp_path / "aug.json")  # the augmented pool
    assert sample[sample.index("--out") + 1] == str(tmp_path / "pairs.json")
    wide = steps["wide_pool"]
    assert wide[wide.index("--holdout-fraction") + 1] == "0.2" and wide[wide.index("--seed") + 1] == "9"
    assert wide[wide.index("--near-dup") + 1] == "0" and wide[wide.index("--disjoint-on") + 1] == "species"


def test_exclude_pools_replace_the_default(tmp_path) -> None:  # noqa: ANN001
    wide = steps_of(["--offline", "--exclude-pool", "regmd-eval", "regmd-eval-unseen103"], tmp_path)[
        "wide_pool"]
    got = wide_pool.build_parser().parse_args(wide[2:])
    assert got.exclude_pool == ["regmd-eval", "regmd-eval-unseen103"]


def test_structural_perturbation_is_off_unless_asked(tmp_path) -> None:  # noqa: ANN001
    off = steps_of(["--offline"], tmp_path)["wide_pool"]
    assert "--perturb" not in off
    on = steps_of(["--offline", "--structural-perturb-rate", "0.3"], tmp_path)["wide_pool"]
    got = wide_pool.build_parser().parse_args(on[2:])
    assert got.perturb is True and got.perturb_rate == 0.3


# ------------------------------------------------------------------------- the fetch


def test_offline_and_skip_fetch_both_skip_the_network(tmp_path) -> None:  # noqa: ANN001
    for flag in ("--offline", "--skip-fetch"):
        steps = steps_of([flag], tmp_path)
        assert steps["fetch"] == [] and list(steps) == [
            "fetch", "wide_pool", "augment_pool_sp", "sample_pairs"]


def test_a_fetch_writes_its_pools_into_staging_and_hands_its_events_on(tmp_path) -> None:  # noqa: ANN001
    stage = tmp_path / "stage"
    args, paths = parse(["--cache", str(stage), "--delay", "5"], tmp_path)
    steps = {s.name: s.cmd for s in tool.build_pipeline(args, paths)}
    fetch = steps["fetch"]
    assert fetch[fetch.index("--cache") + 1] == str(stage)
    assert fetch[fetch.index("--delay") + 1] == "5.0"
    staged = {fetch[fetch.index(f) + 1] for f in ("--out", "--eval-out", "--stats-out")}
    assert all(Path(p).parent == tmp_path / "work" for p in staged)
    assert "regmd-eval.json" not in " ".join(fetch) and "--offline" not in fetch
    wide = steps["wide_pool"]
    assert wide[wide.index("--tournaments-from") + 1] == str(paths.fetched_pool)
    assert wide[wide.index("--cache") + 1] == str(stage)


def test_a_fetch_into_the_live_cache_needs_to_be_asked_for(tmp_path, capsys) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        parse([], tmp_path)  # the default cache, a fetch, no --update-live-cache
    assert "--update-live-cache" in capsys.readouterr().err
    parse(["--update-live-cache"], tmp_path)
    parse(["--offline"], tmp_path)


def test_offline_with_explicit_events_passes_them_to_wide_pool(tmp_path) -> None:  # noqa: ANN001
    wide = steps_of(["--offline", "--tournaments-from", "regmd-limitless"], tmp_path)["wide_pool"]
    got = wide_pool.build_parser().parse_args(wide[2:])
    assert got.tournaments_from == ["regmd-limitless"]


# ------------------------------------------------------------------------- what it refuses


@pytest.mark.parametrize("flag", ["--train-out", "--holdout-out", "--augmented-out", "--pair-list-out"])
def test_a_shipped_eval_pool_is_never_an_output(tmp_path, flag) -> None:  # noqa: ANN001
    args, paths = parse(["--offline", flag, str(ROOT / "data" / "pool" / "regmd-eval.json")], tmp_path)
    assert any("pool this run reads or ships" in p for p in tool.output_problems(args, paths))


def test_an_excluded_or_spread_pool_is_never_an_output(tmp_path) -> None:  # noqa: ANN001
    args, paths = parse(["--offline", "--exclude-pool", "regmd-eval-unseen103", "--train-out",
                         str(ROOT / "data" / "pool" / "regmd-eval-unseen103.json")], tmp_path)
    assert any("pool this run reads or ships" in p for p in tool.output_problems(args, paths))
    args, paths = parse(["--offline", "--augmented-out",
                         str(ROOT / "data" / "pool" / "pool120.json")], tmp_path)
    assert any("pool this run reads or ships" in p for p in tool.output_problems(args, paths))


def test_the_cache_and_two_outputs_in_one_file_are_refused(tmp_path) -> None:  # noqa: ANN001
    cache = tmp_path / "cache"
    args, paths = parse(["--offline", "--cache", str(cache), "--train-out", str(cache / "x.json")], tmp_path)
    assert any("inside the standings cache" in p for p in tool.output_problems(args, paths))
    args, paths = parse(["--offline", "--holdout-out", str(tmp_path / "train.json")], tmp_path)
    assert any("same file" in p for p in tool.output_problems(args, paths))


def test_an_existing_output_needs_force(tmp_path) -> None:  # noqa: ANN001
    (tmp_path / "aug.json").write_bytes(b"{}")
    args, paths = parse(["--offline"], tmp_path)
    assert any("aug.json" in p and "--force" in p for p in tool.output_problems(args, paths))
    args, paths = parse(["--offline", "--force"], tmp_path)
    assert tool.output_problems(args, paths) == []


@pytest.mark.parametrize(
    "flags",
    [
        ["--variants", "0"], ["--pairs", "0"], ["--perturb-rate", "1.5"], ["--holdout-fraction", "0"],
        ["--holdout-fraction", "1"], ["--near-dup", "-1"], ["--exclude-pool"],
        ["--structural-perturb-rate", "2"],
    ],
)
def test_bad_numbers_and_an_empty_exclusion_are_refused(tmp_path, flags) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        parse(["--offline", *flags], tmp_path)


# ------------------------------------------------------------------------- the dry run


def test_dry_run_prints_the_pipeline_and_runs_nothing(tmp_path, monkeypatch, capsys) -> None:  # noqa: ANN001
    def boom(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        raise AssertionError("a dry run must not run a command")

    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    code = tool.main([
        "--offline", "--dry-run", "--name", "unit-wide", "--work-dir", str(tmp_path / "work"),
        "--train-out", str(tmp_path / "t.json"), "--holdout-out", str(tmp_path / "h.json"),
        "--augmented-out", str(tmp_path / "a.json"), "--pair-list-out", str(tmp_path / "p.json"),
    ])
    shown = capsys.readouterr().out
    assert code == 0
    for tool_name in ("wide_pool.py", "augment_pool_sp.py", "sample_pairs.py"):
        assert f"tools/{tool_name}" in shown
    assert "[1/4] fetch -- skipped" in shown and "fetch_limitless_regmd.py" not in shown
    assert "--pairs 8000" in shown and "--variants 2" in shown and "--perturb-rate 0.25" in shown
    assert "dry run: nothing fetched, nothing written" in shown
    assert list(tmp_path.iterdir()) == []  # not even the staging directory


def test_dry_run_with_a_fetch_shows_the_delay_and_the_staged_pools(tmp_path, capsys) -> None:  # noqa: ANN001
    code = tool.main(["--dry-run", "--cache", str(tmp_path / "stage"), "--work-dir", str(tmp_path / "w"),
                      "--name", "unit-wide"])
    shown = capsys.readouterr().out
    assert code == 0
    assert "tools/fetch_limitless_regmd.py" in shown and "--delay 3.0" in shown
    assert "limitless-fetched.json" in shown and "eval-fetched.json" in shown
    assert "data/pool/regmd-eval.json" not in shown


def test_dry_run_notes_what_the_real_run_would_refuse(tmp_path, capsys) -> None:  # noqa: ANN001
    (tmp_path / "t.json").write_bytes(b"{}")
    code = tool.main(["--offline", "--dry-run", "--train-out", str(tmp_path / "t.json"),
                      "--work-dir", str(tmp_path / "w")])
    assert code == 0
    assert "the real run would stop" in capsys.readouterr().out


def test_a_real_run_that_would_overwrite_stops_before_any_command(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    ran: list = []
    monkeypatch.setattr(tool, "run_step", lambda step: ran.append(step) or 0)
    (tmp_path / "t.json").write_bytes(b"{}")
    assert tool.main(["--offline", "--train-out", str(tmp_path / "t.json"),
                      "--work-dir", str(tmp_path / "w")]) == 1
    assert ran == []


def test_a_failing_step_stops_the_chain_with_its_exit_code(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    """A missing exclusion pool stops the run first; with it present, the first failing step ends it."""
    pool = tmp_path / "ex.json"
    pool.write_bytes(b'{"teams": []}')
    ran: list[str] = []

    def fake(step):  # noqa: ANN001, ANN202
        ran.append(step.name)
        return 7 if step.name == "augment_pool_sp" else 0

    monkeypatch.setattr(tool, "run_step", fake)
    code = tool.main(["--offline", "--exclude-pool", str(pool), "--train-out", str(tmp_path / "t.json"),
                      "--holdout-out", str(tmp_path / "h.json"), "--augmented-out", str(tmp_path / "a.json"),
                      "--pair-list-out", str(tmp_path / "p.json"), "--work-dir", str(tmp_path / "w")])
    assert code == 7 and ran == ["wide_pool", "augment_pool_sp"]


def test_a_missing_exclusion_pool_stops_a_real_run(tmp_path, monkeypatch, capsys) -> None:  # noqa: ANN001
    monkeypatch.setattr(tool, "run_step", lambda step: 0)
    code = tool.main(["--offline", "--exclude-pool", str(tmp_path / "nowhere.json"),
                      "--train-out", str(tmp_path / "t.json"),
                      "--holdout-out", str(tmp_path / "h.json"),
                      "--augmented-out", str(tmp_path / "a.json"),
                      "--pair-list-out", str(tmp_path / "p.json"),
                      "--work-dir", str(tmp_path / "w")])
    assert code == 1 and "is not on disk" in capsys.readouterr().err


def test_offline_passes_exclude_moves_to_wide_pool(tmp_path) -> None:  # noqa: ANN001
    ap = tool.build_parser()
    args = ap.parse_args(["--offline", "--exclude-moves", "sleeptalk", "snore",
                          "--train-out", str(tmp_path / "t.json"),
                          "--holdout-out", str(tmp_path / "h.json"),
                          "--augmented-out", str(tmp_path / "a.json"),
                          "--pair-list-out", str(tmp_path / "p.json"),
                          "--work-dir", str(tmp_path / "w")])
    steps = {s.name: s for s in tool.build_pipeline(args, tool.resolve(args, ap))}
    cmd = steps["wide_pool"].cmd
    idx = cmd.index("--exclude-moves")
    assert cmd[idx + 1:idx + 3] == ["sleeptalk", "snore"]


def test_limitless_nature_canonicalizes_lowercase() -> None:
    from pokeuraou.regulation import load_regulation
    from pokeuraou.standings import parse_limitless_decklist

    reg = load_regulation("gen9championsvgc2026regmd")
    base = [
        {"name": "Rillaboom", "ability": "Grassy Surge", "item": "Assault Vest",
         "nature": "adamant", "attacks": ["Fake Out", "Wood Hammer", "Grassy Glide", "U-turn"]},
        {"name": "Heatran", "ability": "Flash Fire", "item": "Leftovers",
         "nature": "modest", "attacks": ["Heat Wave", "Earth Power", "Flash Cannon", "Protect"]},
        {"name": "Sneasler", "ability": "Unburden", "item": "Grassy Seed",
         "nature": "jolly", "attacks": ["Close Combat", "Dire Claw", "Acrobatics", "Protect"]},
        {"name": "Whimsicott", "ability": "Prankster", "item": "Focus Sash",
         "nature": "timid", "attacks": ["Moonblast", "Tailwind", "Encore", "Protect"]},
        {"name": "Primarina", "ability": "Liquid Voice", "item": "Life Orb",
         "nature": "Modest", "attacks": ["Hyper Voice", "Moonblast", "Haze", "Protect"]},
        {"name": "Garchomp", "ability": "Rough Skin", "item": "Choice Scarf",
         "nature": "Jolly", "attacks": ["Earthquake", "Dragon Claw", "Stomping Tantrum", "Protect"]},
    ]
    team, err = parse_limitless_decklist(base, reg)
    assert not err and team is not None
    assert [m.nature for m in team] == ["Adamant", "Modest", "Jolly", "Timid", "Modest", "Jolly"]


# ------------------------------------------------------------------------- the result's checks


def team(index: int) -> list[dict]:
    """A team of the regmb fixture, with the species of its members renamed per ``index`` so two
    of them are not within a field of each other (the species set is what `six_key` reads)."""
    base = _roster_team()
    for member in base:
        member["moves"] = [*member["moves"][:3], f"unit-move-{index}"]
        member["species"] = f"{member['species']}{index}" if index else member["species"]
    return base


def pool_json(name: str, teams: list[tuple[str, list[dict]]]) -> dict:
    return {"id": name, "regulation": "gen9championsvgc2026regmb",
            "teams": [{"id": i, "name": i, "team": t} for i, t in teams]}


def write(path: Path, data: dict) -> None:
    path.write_bytes(json.dumps(data).encode("utf-8"))


def staged(tmp_path: Path, *, holdout_in_augmented: bool = False, stray: bool = False,
           pair_sha: str | None = None):  # noqa: ANN201
    """A finished refresh: train [a, b], holdout [c], augmented = two variants of each train team."""
    a, b, c = team(0), team(1), team(2)
    write(tmp_path / "train.json", pool_json("train", [("a", a), ("b", b)]))
    write(tmp_path / "holdout.json", pool_json("holdout", [("c", c)]))
    variants = [(f"{i}__sp{k}", t) for i, t in (("a", a), ("b", b)) for k in range(2)]
    if holdout_in_augmented:
        variants.append(("c__sp0", c))
    if stray:
        variants.append(("zzz__sp0", team(3)))
    write(tmp_path / "aug.json", pool_json("aug", variants))
    write(tmp_path / "ex.json", pool_json("ex", [("e", team(4))]))
    n = len(variants)
    import hashlib

    sha = pair_sha or hashlib.sha256((tmp_path / "aug.json").read_bytes()).hexdigest()
    pairs = sample_pairs(n, min(5, n * (n + 1) // 2), 1)
    write_manifest(tmp_path / "pairs.json", pairs, teams=n, pool_sha256=sha)
    args, paths = parse(["--offline", "--regulation", "gen9championsvgc2026regmb",
                         "--exclude-pool", str(tmp_path / "ex.json"), "--pairs", str(len(pairs)),
                         "--holdout-fraction", "0.5"], tmp_path)
    return args, paths


def test_a_clean_refresh_passes_every_check(tmp_path) -> None:  # noqa: ANN001
    args, paths = staged(tmp_path)
    report = tool.verify_outputs(args, paths)
    assert report["problems"] == []
    assert (report["train"], report["holdout"], report["augmented"]) == (2, 1, 4)
    assert report["leaks"]["holdout"]["leaks"] == 0 and report["leaks"]["excluded"]["leaks"] == 0
    assert report["pairs"]["uncovered"] == 0


def test_a_holdout_team_inside_the_augmented_pool_is_a_leak(tmp_path) -> None:  # noqa: ANN001
    args, paths = staged(tmp_path, holdout_in_augmented=True)
    problems = tool.verify_outputs(args, paths)["problems"]
    assert any("leaks into the holdout" in p for p in problems)
    assert any("holdout team id" in p for p in problems)


def test_an_augmented_team_that_is_no_variant_of_a_train_team_is_refused(tmp_path) -> None:  # noqa: ANN001
    args, paths = staged(tmp_path, stray=True)
    assert any("no variant of a train team" in p for p in tool.verify_outputs(args, paths)["problems"])


def test_a_pair_list_of_another_pool_file_is_refused(tmp_path) -> None:  # noqa: ANN001
    args, paths = staged(tmp_path, pair_sha="e" * 64)
    assert any("another pool file" in p for p in tool.verify_outputs(args, paths)["problems"])


def test_a_missing_holdout_or_pair_list_is_a_problem(tmp_path) -> None:  # noqa: ANN001
    args, paths = staged(tmp_path)
    paths.holdout.unlink()
    paths.pairs.unlink()
    problems = tool.verify_outputs(args, paths)["problems"]
    assert any("no holdout pool" in p for p in problems) and any("no pair list" in p for p in problems)


def test_an_excluded_team_in_the_augmented_pool_is_a_leak(tmp_path) -> None:  # noqa: ANN001
    args, paths = staged(tmp_path)
    data = json.loads(paths.augmented.read_bytes().decode("utf-8"))
    data["teams"].append({"id": "a__sp9", "name": "x", "team": team(4)})  # the excluded team's sheet
    write(paths.augmented, data)
    problems = tool.verify_outputs(args, paths)["problems"]
    assert any("leaks into the excluded" in p for p in problems)


def test_variant_ids_map_back_to_their_train_team() -> None:
    assert tool.base_id("l12ab__sp3") == "l12ab"
    assert tool.base_id("l12ab") == "l12ab"
    assert tool.base_id("x__spy") == "x__spy"
    assert coverage([(0, 1)], 2)["uncovered"] == 0
