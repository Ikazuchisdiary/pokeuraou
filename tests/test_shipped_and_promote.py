"""The shipped registry (`configs/shipped.json`, `pokeuraou.shipped`) and `tools/promote.py`.

The registry is the one place the shipped leaf, Q and pools are named; every tool that
defaulted to its own copy now reads it, so the defaults are checked to agree. A promotion
copies models only behind a passed SPRT gate, so each way of failing the gate is checked to
stop it -- and the passing case to go through, so the refusals are not vacuous.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokeuraou import qrank, shipped

from ._harness import load_tool

# ------------------------------------------------------------------ the registry


def test_the_registry_loads_and_names_the_shipped_models() -> None:
    data = shipped.load_shipped()
    assert data == json.loads(shipped.SHIPPED_PATH.read_bytes())
    assert tuple(data["value"]) == shipped.DEFAULT_VALUE
    assert data["q"] == shipped.DEFAULT_Q
    assert data["pool"] == shipped.DEFAULT_POOL
    assert data["expandedPool"] == shipped.EXPANDED_POOL
    assert set(shipped.GATES) == {"value", "q"}
    for name in shipped.GATES:
        elo0, elo1, alpha, beta = shipped.gate_params(name)
        assert elo1 > elo0 and 0 < alpha < 0.5 and 0 < beta < 0.5
    with pytest.raises(KeyError, match="no gate"):
        shipped.gate_params("selection")


def test_the_registry_file_is_lf() -> None:
    assert b"\r\n" not in shipped.SHIPPED_PATH.read_bytes()


def test_save_and_load_round_trip_as_lf(tmp_path: Path) -> None:
    path = tmp_path / "shipped.json"
    data = shipped.load_shipped()
    data["value"] = ["data/models/x.pt"]
    shipped.save_shipped(data, path)
    raw = path.read_bytes()
    assert b"\r\n" not in raw and raw.endswith(b"\n")
    assert shipped.load_shipped(path) == data
    assert [p.name for p in tmp_path.iterdir()] == ["shipped.json"], "a temporary file was left"


def test_for_regulation_returns_regmd_override_and_falls_back_for_mc() -> None:
    mc = shipped.for_regulation("gen9championsvgc2026regmc")
    assert tuple(mc["value"]) == shipped.DEFAULT_VALUE
    assert mc["q"] == shipped.DEFAULT_Q
    assert mc["pool"] == shipped.DEFAULT_POOL

    md = shipped.for_regulation("gen9championsvgc2026regmd")
    assert md["regulation"] == "gen9championsvgc2026regmd"
    assert md["value"] == ["data/models/value-md1.pt", "data/models/value-md1-s1.pt"]
    assert md["vpq"] == ["data/models/vpq-md1.pt", "data/models/vpq-md1-s1.pt"]
    assert md["pool"] == "regmd-eval"
    assert md["expandedPool"] == "regmd-limitless"


@pytest.mark.parametrize("broken", [
    {"value": []},
    {"q": ""},
    {"gates": {"value": {"elo0": 0.0, "elo1": 10.0, "alpha": 0.05}}},
    {"gates": {"value": {"elo0": 5.0, "elo1": 5.0, "alpha": 0.05, "beta": 0.05}}},
    {"regulations": "bad"},
    {"regulations": {"gen9championsvgc2026regmd": {"value": []}}},
    {"regulations": {"gen9championsvgc2026regmd": {"vpq": []}}},
])
def test_a_malformed_registry_is_refused(tmp_path: Path, broken: dict) -> None:
    data = {**shipped.load_shipped(), **broken}
    with pytest.raises(ValueError):
        shipped.save_shipped(data, tmp_path / "s.json")
    assert not (tmp_path / "s.json").exists()


def test_a_save_retries_a_move_windows_refused(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    from pokeuraou import atomicfile

    real = atomicfile.os.replace
    calls = []

    def flaky(src, dst):  # noqa: ANN001, ANN202
        calls.append(dst)
        if len(calls) < 3:
            raise PermissionError("held open")
        return real(src, dst)

    monkeypatch.setattr(atomicfile.os, "replace", flaky)
    atomicfile.write_bytes_atomic(tmp_path / "a.json", b"{}\n", pause=0.0)
    assert len(calls) == 3 and (tmp_path / "a.json").read_bytes() == b"{}\n"
    calls.clear()

    def always(src, dst):  # noqa: ANN001, ANN202
        calls.append(dst)
        raise PermissionError("held open")

    monkeypatch.setattr(atomicfile.os, "replace", always)
    with pytest.raises(PermissionError):
        atomicfile.write_bytes_atomic(tmp_path / "b.json", b"{}\n", attempts=4, pause=0.0)
    assert len(calls) == 4
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.json"], "a temporary file was left"


def test_the_tools_default_to_the_registry() -> None:
    assert qrank.DEFAULT_Q == shipped.DEFAULT_Q
    assert load_tool("selection_diag").DEFAULT_VALUE == shipped.DEFAULT_VALUE
    assert load_tool("selection_diag").DEFAULT_POOL == shipped.DEFAULT_POOL
    human = load_tool("play_human")
    assert human.DEFAULT_VALUE == shipped.DEFAULT_VALUE
    assert human.DEFAULT_Q == shipped.DEFAULT_Q


def test_data_relative_paths_keep_the_data_directory_semantics() -> None:
    """`ranked_entry` / `ranked_position_controls` join the shipped paths to a data directory."""
    assert shipped.data_relative("data/models/value-mc7.pt") == "models/value-mc7.pt"
    assert [shipped.data_relative(p) for p in shipped.DEFAULT_VALUE] == [
        p.removeprefix("data/") for p in shipped.DEFAULT_VALUE]
    with pytest.raises(ValueError):
        shipped.data_relative("models/x.pt")


def test_no_tool_keeps_its_own_copy_of_the_shipped_paths() -> None:
    root = shipped.SHIPPED_PATH.parents[1]
    for name in ("tools/play_human.py", "tools/selection_diag.py", "tools/ranked_entry.py",
                 "tools/ranked_position_controls.py", "src/pokeuraou/qrank.py"):
        text = (root / name).read_bytes().decode("utf-8")
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        for model in (*shipped.DEFAULT_VALUE, shipped.DEFAULT_Q):
            assert f'"{Path(model).name}"' not in code, (name, model)
            assert f'"{model}"' not in code, (name, model)


# ------------------------------------------------------------------ promote


@pytest.fixture
def promote():  # noqa: ANN201
    return load_tool("promote")


@pytest.fixture
def world(tmp_path: Path) -> dict[str, Path]:
    """A registry, a models directory, two candidate seeds, a Q, and a passed gate match."""
    registry = tmp_path / "shipped.json"
    shipped.save_shipped(shipped.load_shipped(), registry)
    models = tmp_path / "models"
    models.mkdir()
    cand = tmp_path / "cand"
    cand.mkdir()
    (cand / "a.pt").write_bytes(b"seed zero")
    (cand / "b.pt").write_bytes(b"seed one")
    (cand / "q.pt").write_bytes(b"a q")
    match = tmp_path / "match"
    match.mkdir()
    _sprt(match, "H1", shipped.GATES["value"])
    return {"registry": registry, "models": models, "cand": cand, "match": match,
            "root": tmp_path}


def _sprt(directory: Path, decision: str | None, gate: dict, **override: float) -> None:
    registered = {**gate, **override}
    (directory / "sprt.json").write_bytes(json.dumps({
        "registered": registered, "decision": decision, "pairs": 400, "llr": 3.1,
    }).encode())


def _argv(world: dict[str, Path], *extra: str, kind: str = "value",
          models: tuple[str, ...] = ("a.pt", "b.pt")) -> list[str]:
    return ["--kind", kind, "--model", *[str(world["cand"] / m) for m in models],
            "--shipped-file", str(world["registry"]), "--models-dir", str(world["models"]),
            *extra]


def test_a_dry_run_writes_nothing(promote, world, capsys) -> None:  # noqa: ANN001
    before = world["registry"].read_bytes()
    assert promote.main(_argv(world, "--sprt", str(world["match"]), "--name", "value-mc8")) == 0
    out = capsys.readouterr().out
    assert "dry run" in out and "H1 after 400 pairs" in out
    assert promote.sha256(world["cand"] / "a.pt") in out
    assert world["registry"].read_bytes() == before
    assert list(world["models"].iterdir()) == []


def test_apply_copies_the_seeds_and_rewrites_the_registry(promote, world, capsys) -> None:  # noqa: ANN001
    code = promote.main(_argv(world, "--sprt", str(world["match"] / "sprt.json"),
                              "--name", "value-mc8", "--apply"))
    assert code == 0, capsys.readouterr().err
    assert (world["models"] / "value-mc8.pt").read_bytes() == b"seed zero"
    assert (world["models"] / "value-mc8-s1.pt").read_bytes() == b"seed one"
    data = shipped.load_shipped(world["registry"])
    assert [Path(p).name for p in data["value"]] == ["value-mc8.pt", "value-mc8-s1.pt"]
    assert data["q"] == shipped.DEFAULT_Q, "a value promotion touched the Q"
    assert b"\r\n" not in world["registry"].read_bytes()
    # A second apply of the same bytes is a no-op, not a refusal.
    assert promote.main(_argv(world, "--sprt", str(world["match"]), "--name", "value-mc8",
                              "--apply")) == 0


def test_the_source_names_are_kept_without_a_name(promote, world) -> None:  # noqa: ANN001
    assert promote.main(_argv(world, "--sprt", str(world["match"]), "--apply")) == 0
    assert sorted(p.name for p in world["models"].iterdir()) == ["a.pt", "b.pt"]


def test_a_q_is_promoted_under_its_own_gate(promote, world) -> None:  # noqa: ANN001
    _sprt(world["match"], "H1", shipped.GATES["q"])
    assert promote.main(_argv(world, "--sprt", str(world["match"]), "--name", "q-mc7",
                              "--apply", kind="q", models=("q.pt",))) == 0
    data = shipped.load_shipped(world["registry"])
    assert Path(data["q"]).name == "q-mc7.pt"
    assert data["value"] == list(shipped.DEFAULT_VALUE)


def test_a_q_promotion_is_one_file(promote, world, capsys) -> None:  # noqa: ANN001
    assert promote.main(_argv(world, "--force", kind="q", models=("q.pt", "a.pt"))) == 1
    assert "one model" in capsys.readouterr().err


@pytest.mark.parametrize(("decision", "why"), [("H0", "not H1"), (None, "not H1")])
def test_an_unpassed_gate_is_refused(promote, world, capsys, decision, why) -> None:  # noqa: ANN001
    _sprt(world["match"], decision, shipped.GATES["value"])
    assert promote.main(_argv(world, "--sprt", str(world["match"]), "--apply")) == 1
    assert why in capsys.readouterr().err
    assert list(world["models"].iterdir()) == []


@pytest.mark.parametrize("override", [{"elo0": -5.0}, {"elo1": 5.0}, {"alpha": 0.1}])
def test_a_test_weaker_than_the_gate_is_refused(promote, world, capsys, override) -> None:  # noqa: ANN001
    _sprt(world["match"], "H1", shipped.GATES["value"], **override)
    assert promote.main(_argv(world, "--sprt", str(world["match"]), "--apply")) == 1
    assert "weaker than the value gate" in capsys.readouterr().err


def test_a_stricter_test_passes(promote, world) -> None:  # noqa: ANN001
    _sprt(world["match"], "H1", shipped.GATES["value"], elo0=2.0, elo1=15.0, alpha=0.01)
    assert promote.main(_argv(world, "--sprt", str(world["match"]))) == 0


def test_a_q_gate_run_does_not_pass_the_value_gate(promote, world, capsys) -> None:  # noqa: ANN001
    _sprt(world["match"], "H1", shipped.GATES["q"])
    assert promote.main(_argv(world, "--sprt", str(world["match"]))) == 1
    assert "weaker" in capsys.readouterr().err


def test_a_run_stopped_for_failures_is_refused(promote, world, capsys) -> None:  # noqa: ANN001
    (world["match"] / "workers.json").write_bytes(
        json.dumps({"stoppedForFailures": "1 worker failed"}).encode())
    assert promote.main(_argv(world, "--sprt", str(world["match"]))) == 1
    assert "failed workers" in capsys.readouterr().err
    (world["match"] / "workers.json").write_bytes(json.dumps({"stoppedForFailures": None}).encode())
    assert promote.main(_argv(world, "--sprt", str(world["match"]))) == 0


def test_the_gate_needs_a_record_unless_forced(promote, world, capsys) -> None:  # noqa: ANN001
    assert promote.main(_argv(world)) == 1
    assert "--sprt is required" in capsys.readouterr().err
    assert promote.main(_argv(world, "--sprt", str(world["root"] / "nowhere"))) == 1
    _sprt(world["match"], "H0", shipped.GATES["value"])
    assert promote.main(_argv(world, "--force", "--sprt", str(world["match"]), "--apply")) == 0
    assert "skipped (--force)" in capsys.readouterr().out
    assert (world["models"] / "a.pt").exists()


def test_a_missing_model_is_refused(promote, world, capsys) -> None:  # noqa: ANN001
    assert promote.main(_argv(world, "--force", models=("a.pt", "nope.pt"))) == 1
    assert "no such model" in capsys.readouterr().err


def test_an_existing_file_with_other_bytes_is_never_overwritten(promote, world, capsys) -> None:  # noqa: ANN001
    (world["models"] / "value-mc8.pt").write_bytes(b"the shipped one")
    before = world["registry"].read_bytes()
    assert promote.main(_argv(world, "--force", "--name", "value-mc8", "--apply")) == 1
    assert "exists with other bytes" in capsys.readouterr().err
    assert (world["models"] / "value-mc8.pt").read_bytes() == b"the shipped one"
    assert world["registry"].read_bytes() == before


def test_a_backup_holds_the_models_and_the_old_registry(promote, world) -> None:  # noqa: ANN001
    backup = world["root"] / "backup"
    before = world["registry"].read_bytes()
    assert promote.main(_argv(world, "--sprt", str(world["match"]), "--name", "value-mc8",
                              "--backup-dir", str(backup), "--apply")) == 0
    assert (backup / "value-mc8.pt").read_bytes() == b"seed zero"
    assert (backup / "value-mc8-s1.pt").read_bytes() == b"seed one"
    assert (backup / "shipped.before.json").read_bytes() == before


def test_multi_seed_names(promote, tmp_path: Path) -> None:
    models = [tmp_path / f"m{i}.pt" for i in range(3)]
    names = [p.name for p in promote.destinations("value", models, tmp_path, "value-mc9")]
    assert names == ["value-mc9.pt", "value-mc9-s1.pt", "value-mc9-s2.pt"]
    names = [p.name for p in promote.destinations("value", models[:1], tmp_path, "value-mc9.pt")]
    assert names == ["value-mc9.pt"]
