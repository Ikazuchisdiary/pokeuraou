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
    assert md["value"] == ["data/models/value-md2.pt", "data/models/value-md2-s1.pt"]
    assert md["vpq"] == ["data/models/vpq-md2.pt", "data/models/vpq-md2-s1.pt"]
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


MC = "gen9championsvgc2026regmc"
MD = "gen9championsvgc2026regmd"


def _ckpt(path: Path, kind: str, regulation: str, *, seed: int = 0, vocab: str = "v1",
          head_dim: int = 256) -> Path:
    """A file shaped as `torch.save` writes one: a zip holding ``<stem>/data.pkl``.

    The blob carries the keys each writer sets, so `pokeuraou.ckptinfo` reads its kind
    without torch; ``seed`` is a training key (ensembles may differ), ``head_dim`` is not."""
    import pickle
    import zipfile

    config = {"seed": seed, "head_dim": head_dim, "mon_dim": 160}
    if kind == "value":
        blob = {"weights": {}, "config": config, "format_id": regulation,
                "vocab_fingerprint": vocab, "widths": {"mon": 100}}
    elif kind == "q":
        blob = {"state": {}, "config": {"rank": 32}, "regulation": regulation,
                "vocab_fingerprint": vocab, "widths": {"mon": 100}}
    else:
        blob = {"kind": kind, "regulation": regulation, "vocab_fingerprint": vocab,
                "config": {"act_dim": 128}, "value_config": config, "state": {}}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{path.stem}/data.pkl", pickle.dumps(blob, protocol=2))
        archive.writestr(f"{path.stem}/version", "3\n")
    return path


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
    _ckpt(cand / "a.pt", "value", MC, seed=0)
    _ckpt(cand / "b.pt", "value", MC, seed=1)
    _ckpt(cand / "q.pt", "q", MC)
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
    assert (world["models"] / "value-mc8.pt").read_bytes() == (world["cand"] / "a.pt").read_bytes()
    assert (world["models"] / "value-mc8-s1.pt").read_bytes() == (world["cand"] / "b.pt").read_bytes()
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
    assert (backup / "value-mc8.pt").read_bytes() == (world["cand"] / "a.pt").read_bytes()
    assert (backup / "value-mc8-s1.pt").read_bytes() == (world["cand"] / "b.pt").read_bytes()
    assert (backup / "shipped.before.json").read_bytes() == before


def test_multi_seed_names(promote, tmp_path: Path) -> None:
    models = [tmp_path / f"m{i}.pt" for i in range(3)]
    names = [p.name for p in promote.destinations("value", models, tmp_path, "value-mc9")]
    assert names == ["value-mc9.pt", "value-mc9-s1.pt", "value-mc9-s2.pt"]
    names = [p.name for p in promote.destinations("value", models[:1], tmp_path, "value-mc9.pt")]
    assert names == ["value-mc9.pt"]


# ------------------------------------------------------------------ vpq, regulations, checks


def _md_world(world: dict[str, Path]) -> dict[str, Path]:
    _ckpt(world["cand"] / "v0.pt", "vpq", MD, seed=0)
    _ckpt(world["cand"] / "v1.pt", "vpq", MD, seed=1)
    _ckpt(world["cand"] / "v2.pt", "vpq", MD, seed=2)
    return world


@pytest.mark.parametrize("alias", ["regmd", "md", "M-D", "reg-md", MD])
def test_regulation_aliases_resolve(alias: str) -> None:
    assert shipped.resolve_format_id(alias) == MD


@pytest.mark.parametrize("bad", ["", "zz", "reg"])
def test_an_unknown_or_ambiguous_regulation_is_refused(bad: str) -> None:
    with pytest.raises(ValueError):
        shipped.resolve_format_id(bad)


def test_a_vpq_ensemble_is_promoted_under_a_regulation(promote, world, capsys) -> None:  # noqa: ANN001
    _md_world(world)
    before = shipped.load_shipped(world["registry"])
    code = promote.main(_argv(world, "--regulation", "regmd", "--sprt", str(world["match"]),
                              "--name", "vpq-md3", "--apply", kind="vpq",
                              models=("v0.pt", "v1.pt", "v2.pt")))
    out = capsys.readouterr()
    assert code == 0, out.err
    assert f"regulations[{MD}]" in out.out and "value gate" in out.out
    data = shipped.load_shipped(world["registry"])
    assert [Path(p).name for p in data["regulations"][MD]["vpq"]] == [
        "vpq-md3.pt", "vpq-md3-s1.pt", "vpq-md3-s2.pt"]
    # Only that one key moved: the defaults and the regulation's other entries stay.
    expect = json.loads(json.dumps(before))
    expect["regulations"][MD]["vpq"] = data["regulations"][MD]["vpq"]
    assert data == expect
    merged = shipped.for_regulation(MD, world["registry"])
    assert merged["vpq"] == data["regulations"][MD]["vpq"]
    assert merged["value"] == before["regulations"][MD]["value"]
    assert shipped.for_regulation(MC, world["registry"])["value"] == before["value"]
    for i, name in enumerate(("vpq-md3.pt", "vpq-md3-s1.pt", "vpq-md3-s2.pt")):
        assert (world["models"] / name).read_bytes() == (world["cand"] / f"v{i}.pt").read_bytes()
    assert b"\r\n" not in world["registry"].read_bytes()


def test_a_vpq_dry_run_writes_nothing(promote, world, capsys) -> None:  # noqa: ANN001
    _md_world(world)
    before = world["registry"].read_bytes()
    assert promote.main(_argv(world, "--regulation", "M-D", "--force", "--dry-run",
                              kind="vpq", models=("v0.pt", "v1.pt"))) == 0
    out = capsys.readouterr().out
    assert "dry run" in out and "checked v0.pt: vpq" in out
    assert world["registry"].read_bytes() == before
    assert list(world["models"].iterdir()) == []


def test_apply_and_dry_run_contradict(promote, world) -> None:  # noqa: ANN001
    with pytest.raises(SystemExit):
        promote.main(_argv(world, "--force", "--apply", "--dry-run"))


def test_a_vpq_gate_of_its_own_is_used_when_present(promote, world, capsys) -> None:  # noqa: ANN001
    _md_world(world)
    data = shipped.load_shipped(world["registry"])
    data["gates"]["vpq"] = {"elo0": 0.0, "elo1": 20.0, "alpha": 0.05, "beta": 0.05}
    shipped.save_shipped(data, world["registry"])
    # The value gate's run is weaker than this registry's vpq gate.
    assert promote.main(_argv(world, "--regulation", "regmd", "--sprt", str(world["match"]),
                              kind="vpq", models=("v0.pt",))) == 1
    assert "weaker than the vpq gate" in capsys.readouterr().err


def test_a_value_promotion_under_a_regulation_keeps_its_vpq(promote, world) -> None:  # noqa: ANN001
    _ckpt(world["cand"] / "m0.pt", "value", MD, seed=0)
    _ckpt(world["cand"] / "m1.pt", "value", MD, seed=1)
    assert promote.main(_argv(world, "--regulation", "regmd", "--force", "--name", "value-md3",
                              "--apply", models=("m0.pt", "m1.pt"))) == 0
    data = shipped.load_shipped(world["registry"])
    assert [Path(p).name for p in data["regulations"][MD]["value"]] == [
        "value-md3.pt", "value-md3-s1.pt"]
    assert data["regulations"][MD]["vpq"] == shipped.load_shipped()["regulations"][MD]["vpq"]
    assert data["value"] == list(shipped.DEFAULT_VALUE)


def test_the_default_regulation_is_the_top_level(promote, world) -> None:  # noqa: ANN001
    assert promote.main(_argv(world, "--regulation", "regmc", "--force", "--name", "value-mc9",
                              "--apply")) == 0
    data = shipped.load_shipped(world["registry"])
    assert [Path(p).name for p in data["value"]] == ["value-mc9.pt", "value-mc9-s1.pt"]
    assert MC not in data["regulations"]


def test_a_new_regulation_entry_is_created_and_merges_over_defaults(promote, world, capsys) -> None:  # noqa: ANN001
    _ckpt(world["cand"] / "vb.pt", "vpq", "gen9championsvgc2026regmb")
    assert promote.main(_argv(world, "--regulation", "regmb", "--force", "--apply",
                              kind="vpq", models=("vb.pt",))) == 0
    assert "new regulation entry" in capsys.readouterr().out
    merged = shipped.for_regulation("gen9championsvgc2026regmb", world["registry"])
    assert [Path(p).name for p in merged["vpq"]] == ["vb.pt"]
    assert merged["value"] == list(shipped.DEFAULT_VALUE)


def test_the_wrong_kind_of_checkpoint_is_refused(promote, world, capsys) -> None:  # noqa: ANN001
    _md_world(world)
    # A vpq file promoted as a value ensemble, and a value file promoted as a vpq.
    assert promote.main(_argv(world, "--regulation", "regmd", "--force",
                              models=("v0.pt", "v1.pt"))) == 1
    assert "is a 'vpq' checkpoint, not 'value'" in capsys.readouterr().err
    _ckpt(world["cand"] / "m0.pt", "value", MD)
    assert promote.main(_argv(world, "--regulation", "regmd", "--force", kind="vpq",
                              models=("m0.pt",))) == 1
    assert "not 'vpq'" in capsys.readouterr().err
    # --no-check-model is the escape hatch, and says so.
    assert promote.main(_argv(world, "--regulation", "regmd", "--force", "--no-check-model",
                              kind="vpq", models=("m0.pt",))) == 0
    assert "model check skipped" in capsys.readouterr().out


def test_a_file_that_is_not_a_checkpoint_is_refused(promote, world, capsys) -> None:  # noqa: ANN001
    (world["cand"] / "junk.pt").write_bytes(b"not a zip")
    assert promote.main(_argv(world, "--force", kind="q", models=("junk.pt",))) == 1
    assert "not a torch zip checkpoint" in capsys.readouterr().err
    assert list(world["models"].iterdir()) == []


def test_a_missing_vpq_member_is_refused(promote, world, capsys) -> None:  # noqa: ANN001
    _md_world(world)
    assert promote.main(_argv(world, "--regulation", "regmd", "--force", kind="vpq",
                              models=("v0.pt", "gone.pt"))) == 1
    assert "no such model" in capsys.readouterr().err


def test_a_model_of_another_regulation_needs_the_flag(promote, world, capsys) -> None:  # noqa: ANN001
    # q-mc6 ships under M-D: an M-C vocabulary the M-D one extends.
    assert promote.main(_argv(world, "--regulation", "regmd", "--force", kind="q",
                              models=("q.pt",))) == 1
    assert "trained on gen9championsvgc2026regmc" in capsys.readouterr().err
    assert promote.main(_argv(world, "--regulation", "regmd", "--force", "--apply",
                              "--allow-regulation-mismatch", kind="q", models=("q.pt",))) == 0
    assert Path(shipped.load_shipped(world["registry"])["regulations"][MD]["q"]).name == "q.pt"


@pytest.mark.parametrize(("other", "why"), [
    ({"vocab": "v2"}, "vocabularies differ"),
    ({"head_dim": 128}, "architectures differ"),
])
def test_an_ensemble_of_mixed_models_is_refused(promote, world, capsys, other, why) -> None:  # noqa: ANN001
    _md_world(world)
    _ckpt(world["cand"] / "odd.pt", "vpq", MD, seed=5, **other)
    assert promote.main(_argv(world, "--regulation", "regmd", "--force", kind="vpq",
                              models=("v0.pt", "odd.pt"))) == 1
    assert why in capsys.readouterr().err


def test_the_default_regulation_with_its_own_override_is_ambiguous(promote, world, capsys) -> None:  # noqa: ANN001
    data = shipped.load_shipped(world["registry"])
    data["regulations"][MC] = {"pool": "regmc-matchupweb"}
    shipped.save_shipped(data, world["registry"])
    assert promote.main(_argv(world, "--regulation", "regmc", "--force")) == 1
    assert "ambiguous" in capsys.readouterr().err


@pytest.mark.parametrize("broken", [
    {"vpq": []},
    {"regulations": {MD: {"pool": ""}}},
])
def test_new_schema_fields_are_checked(tmp_path: Path, broken: dict) -> None:
    data = {**shipped.load_shipped(), **broken}
    with pytest.raises(ValueError):
        shipped.save_shipped(data, tmp_path / "s.json")


def test_the_checkpoint_reader_runs_no_code_from_the_file(tmp_path: Path) -> None:
    """A pickle naming `os.system` comes back as a stub; nothing is imported or called."""
    import collections
    import pickle
    import zipfile

    from pokeuraou.ckptinfo import inspect_checkpoint

    marker = tmp_path / "ran"

    class Evil:
        def __reduce__(self):  # noqa: ANN204
            import os
            return (os.system, (f"echo x > {marker}",))

    blob = {"kind": "vpq", "regulation": MD, "vocab_fingerprint": "v1",
            "config": collections.OrderedDict(a=1), "state": Evil()}
    path = tmp_path / "evil.pt"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("evil/data.pkl", pickle.dumps(blob, protocol=2))
    info = inspect_checkpoint(path)
    assert info.kind == "vpq" and info.regulation == MD
    assert not marker.exists()


def test_ckptinfo_rejects_corrupt_zip_cyclic_dict_and_mixed_keys(tmp_path: Path) -> None:
    """SF1: malformed zips, cyclic dicts and mixed-type keys all raise CheckpointError."""
    import pickle
    import zipfile

    from pokeuraou.ckptinfo import CheckpointError, inspect_checkpoint

    # Corrupt zip payload (valid central directory, corrupted deflate stream).
    bad_zip = tmp_path / "corrupt.pt"
    with zipfile.ZipFile(bad_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("m/data.pkl", b"hello world " * 100)
    raw = bytearray(bad_zip.read_bytes())
    raw[40:60] = b"\xff" * 20
    bad_zip.write_bytes(bytes(raw))
    with pytest.raises(CheckpointError):
        inspect_checkpoint(bad_zip)

    # Cyclic config dict must not hit RecursionError.
    cyclic_cfg: dict[str, object] = {}
    cyclic_cfg["self"] = cyclic_cfg
    cyc = tmp_path / "cyclic.pt"
    with zipfile.ZipFile(cyc, "w") as archive:
        archive.writestr("m/data.pkl", pickle.dumps({
            "kind": "vpq", "regulation": MD, "vocab_fingerprint": "v1", "config": cyclic_cfg,
        }))
    with pytest.raises(CheckpointError, match="cyclic|deep"):
        inspect_checkpoint(cyc)

    # Mixed-type top-level keys on an unknown checkpoint must not crash sorted(blob).
    mixed = tmp_path / "mixed.pt"
    with zipfile.ZipFile(mixed, "w") as archive:
        archive.writestr("m/data.pkl", pickle.dumps({1: "a", "b": 2}))
    with pytest.raises(CheckpointError):
        inspect_checkpoint(mixed)


def test_promote_refuses_default_regulation_override_even_without_flag(promote) -> None:  # noqa: ANN001
    """SF2: omitting --regulation still refuses when regulations[<default>] exists."""
    import copy

    reg = copy.deepcopy(shipped.load_shipped())
    default_fmt = reg["regulation"]
    reg.setdefault("regulations", {})[default_fmt] = {"value": ["data/models/override.pt"]}
    with pytest.raises(promote.Refused, match="ambiguous"):
        promote.target_scope(reg, None)
