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


MC = "gen9championsvgc2026regmc"
MD = "gen9championsvgc2026regmd"


def test_the_registry_loads_and_names_the_shipped_models() -> None:
    data = shipped.load_shipped()
    assert data == json.loads(shipped.SHIPPED_PATH.read_bytes())
    # Reg M-D is the default since its md4 + VPQ stack shipped; M-C stays selectable by name.
    assert data["schema"] == 2 and shipped.default_regulation() == MD
    assert sorted(data["regulations"]) == [MC, MD]
    for entry in data["regulations"].values():
        assert set(shipped.ENTRY_KEYS) <= set(entry)
    assert set(shipped.GATES) == {"value", "q", "vpq"}
    assert shipped.GATES["vpq"] == shipped.GATES["value"]
    for name in shipped.GATES:
        elo0, elo1, alpha, beta = shipped.gate_params(name)
        assert elo1 > elo0 and 0 < alpha < 0.5 and 0 < beta < 0.5
    with pytest.raises(KeyError, match="no gate"):
        shipped.gate_params("selection")


def test_the_registry_file_is_lf() -> None:
    assert b"\r\n" not in shipped.SHIPPED_PATH.read_bytes()


def test_the_shipped_models_are_the_pre_schema_2_ones() -> None:
    """The v2 migration moved every path, pool and gate without changing one."""
    data = shipped.load_shipped()
    assert data["gates"]["value"] == {"elo0": 0.0, "elo1": 10.0, "alpha": 0.05, "beta": 0.05}
    assert data["gates"]["q"] == {"elo0": -10.0, "elo1": 0.0, "alpha": 0.05, "beta": 0.05}
    assert data["regulations"][MC] == {
        "value": ["data/models/value-mc7.pt", "data/models/value-mc7-s1.pt"],
        "q": "data/models/q-mc6.pt", "pool": "regmc-matchupweb", "expandedPool": "pool120"}
    assert data["regulations"][MD] == {
        "value": ["data/models/value-md4.pt", "data/models/value-md4-s1.pt"],
        "vpq": ["data/models/vpq-md4.pt", "data/models/vpq-md4-s1.pt"],
        "q": "data/models/q-mc6.pt", "pool": "regmd-eval", "expandedPool": "regmd-limitless",
        "inherits": {"q": MC},
        "spreadPools": ["regmd-vgcpastes", "regmc-vgcpastes", "regmc-matchupweb", "pool120"]}


def test_a_save_of_the_registry_is_byte_identical(tmp_path: Path) -> None:
    shipped.save_shipped(shipped.load_shipped(), tmp_path / "s.json")
    assert (tmp_path / "s.json").read_bytes() == shipped.SHIPPED_PATH.read_bytes()


def test_save_and_load_round_trip_as_lf(tmp_path: Path) -> None:
    path = tmp_path / "shipped.json"
    data = shipped.load_shipped()
    data["regulations"][MC]["value"] = ["data/models/x.pt"]
    shipped.save_shipped(data, path)
    raw = path.read_bytes()
    assert b"\r\n" not in raw and raw.endswith(b"\n")
    assert shipped.load_shipped(path) == data
    assert [p.name for p in tmp_path.iterdir()] == ["shipped.json"], "a temporary file was left"


def test_for_regulation_reads_each_regulation_entry() -> None:
    mc = shipped.for_regulation(MC)
    assert mc["regulation"] == MC
    assert mc["value"] == ["data/models/value-mc7.pt", "data/models/value-mc7-s1.pt"]
    assert mc["q"] == "data/models/q-mc6.pt" and mc["pool"] == "regmc-matchupweb"
    assert "vpq" not in mc and "inherits" not in mc
    assert mc == shipped.for_regulation("regmc") != shipped.for_regulation()

    md = shipped.for_regulation(MD)
    assert md == shipped.for_regulation("M-D") == shipped.for_regulation()
    assert md["regulation"] == MD
    assert md["value"] == ["data/models/value-md4.pt", "data/models/value-md4-s1.pt"]
    assert md["vpq"] == ["data/models/vpq-md4.pt", "data/models/vpq-md4-s1.pt"]
    assert md["pool"] == "regmd-eval"
    assert md["expandedPool"] == "regmd-limitless"
    assert md["inherits"] == {"q": MC}
    # A fresh copy: changing it does not change the registry.
    md["value"].append("x.pt")
    assert len(shipped.for_regulation(MD)["value"]) == 2


@pytest.mark.parametrize("name", ["gen9unknown", "gen9championsvgc2026regmb", "regmb", "zz"])
def test_an_unlisted_regulation_never_gets_mc_models(name: str) -> None:
    """The live M-D bug's class: an unlisted regulation used to inherit M-C's leaf."""
    for error in (KeyError, ValueError):
        with pytest.raises(error, match="no shipped models"):
            shipped.for_regulation(name)
    assert not shipped.has_regulation(name)


def _broken(edit):  # noqa: ANN001, ANN202
    data = shipped.load_shipped()
    edit(data)
    return data


@pytest.mark.parametrize("edit", [
    lambda d: d.update(schema=1),
    lambda d: d.pop("schema"),
    lambda d: d.pop("defaultRegulation"),
    lambda d: d.update(defaultRegulation="gen9championsvgc2026regmb"),
    lambda d: d.update(value=["data/models/x.pt"]),  # a schema-1 top-level model
    lambda d: d["gates"].pop("vpq"),
    lambda d: d["gates"]["value"].pop("beta"),
    lambda d: d["gates"]["value"].update(elo0=10.0),
    lambda d: d.update(regulations="bad"),
    lambda d: d.update(regulations={}),
    lambda d: d["regulations"][MC].update(value=[]),
    lambda d: d["regulations"][MC].update(q=""),
    lambda d: d["regulations"][MC].pop("pool"),
    lambda d: d["regulations"][MC].pop("expandedPool"),
    lambda d: d["regulations"][MC].update(junk=1),
    lambda d: d["regulations"][MD].update(vpq=[]),
    lambda d: d["regulations"][MD].update(pool=""),
    lambda d: d["regulations"][MD].update(inherits={}),
    lambda d: d["regulations"][MD].update(inherits={"q": MD}),
    lambda d: d["regulations"][MD].update(inherits={"q": "gen9championsvgc2026regmb"}),
    lambda d: d["regulations"][MC].update(inherits={"vpq": MD}),  # MC ships no vpq
])
def test_a_malformed_registry_is_refused(tmp_path: Path, edit) -> None:  # noqa: ANN001
    data = _broken(edit)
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
    root = shipped.SHIPPED_PATH.parents[1]
    assert qrank.default_q() == root / shipped.for_regulation()["q"]
    assert qrank.default_q(MD) == root / shipped.for_regulation(MD)["q"]
    with pytest.raises(KeyError):
        qrank.default_q("gen9championsvgc2026regmb")
    assert shipped.for_regulation()["pool"] == load_tool("selection_diag").DEFAULT_POOL
    assert shipped.default_regulation() == load_tool("ranked_entry").FORMAT_ID
    for gone in ("DEFAULT_VALUE", "DEFAULT_Q", "DEFAULT_POOL", "EXPANDED_POOL", "REGULATION",
                 "MODEL_KINDS"):
        assert not hasattr(shipped, gone), gone
    assert not hasattr(qrank, "DEFAULT_Q")
    human = load_tool("play_human")
    assert not hasattr(human, "DEFAULT_VALUE") and not hasattr(human, "DEFAULT_Q")


def test_data_relative_paths_keep_the_data_directory_semantics() -> None:
    """`ranked_entry` / `ranked_position_controls` join the shipped paths to a data directory."""
    assert shipped.data_relative("data/models/value-mc7.pt") == "models/value-mc7.pt"
    values = shipped.for_regulation()["value"]
    assert [shipped.data_relative(p) for p in values] == [p.removeprefix("data/") for p in values]
    with pytest.raises(ValueError):
        shipped.data_relative("models/x.pt")


def test_no_tool_keeps_its_own_copy_of_the_shipped_paths() -> None:
    root = shipped.SHIPPED_PATH.parents[1]
    models = {m for entry in shipped.load_shipped()["regulations"].values()
              for kind in ("value", "vpq", "q") for m in (
                  entry.get(kind) if isinstance(entry.get(kind), list) else [entry.get(kind)])
              if m}
    for name in ("tools/play_human.py", "tools/selection_diag.py", "tools/ranked_entry.py",
                 "tools/ranked_position_controls.py", "src/pokeuraou/qrank.py",
                 "tools/time_match.py", "tools/analyze.py", "tools/agent_drift.py"):
        text = (root / name).read_bytes().decode("utf-8")
        code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
        for model in sorted(models):
            assert f'"{Path(model).name}"' not in code, (name, model)
            assert f'"{model}"' not in code, (name, model)


# ------------------------------------------------------------------ promote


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
    # An M-C world: its candidates are M-C's, so a promotion without --regulation targets M-C
    # (the shipped registry's own default is Reg M-D).
    data = shipped.load_shipped()
    data["defaultRegulation"] = MC
    shipped.save_shipped(data, registry)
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
    mc = data["regulations"][MC]
    assert [Path(p).name for p in mc["value"]] == ["value-mc8.pt", "value-mc8-s1.pt"]
    assert mc["q"] == shipped.for_regulation(MC)["q"], "a value promotion touched the Q"
    assert data["regulations"][MD] == shipped.load_shipped()["regulations"][MD]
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
    assert Path(data["regulations"][MC]["q"]).name == "q-mc7.pt"
    assert data["regulations"][MC]["value"] == shipped.for_regulation(MC)["value"]
    # M-D's Q is its own entry: an M-C Q promotion does not move it.
    assert data["regulations"][MD]["q"] == shipped.for_regulation(MD)["q"]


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
    assert f"regulations[{MD}]" in out.out and "vpq gate" in out.out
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
    assert shipped.for_regulation(MC, world["registry"])["value"] == before["regulations"][MC]["value"]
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


def test_a_vpq_is_judged_by_gates_vpq(promote, world, capsys) -> None:  # noqa: ANN001
    _md_world(world)
    data = shipped.load_shipped(world["registry"])
    data["gates"]["vpq"] = {"elo0": 0.0, "elo1": 20.0, "alpha": 0.05, "beta": 0.05}
    shipped.save_shipped(data, world["registry"])
    # The value gate's run is weaker than this registry's vpq gate.
    assert promote.main(_argv(world, "--regulation", "regmd", "--sprt", str(world["match"]),
                              kind="vpq", models=("v0.pt",))) == 1
    assert "weaker than the vpq gate" in capsys.readouterr().err
    # The vpq gate's own run passes, though the value gate stays as it was.
    _sprt(world["match"], "H1", data["gates"]["vpq"])
    assert promote.main(_argv(world, "--regulation", "regmd", "--sprt", str(world["match"]),
                              kind="vpq", models=("v0.pt",))) == 0
    assert "vpq gate" in capsys.readouterr().out
    assert not hasattr(promote, "GATE_FALLBACK")


def test_a_value_promotion_under_a_regulation_keeps_its_vpq(promote, world) -> None:  # noqa: ANN001
    _ckpt(world["cand"] / "m0.pt", "value", MD, seed=0)
    _ckpt(world["cand"] / "m1.pt", "value", MD, seed=1)
    assert promote.main(_argv(world, "--regulation", "regmd", "--force", "--name", "value-md3",
                              "--apply", models=("m0.pt", "m1.pt"))) == 0
    data = shipped.load_shipped(world["registry"])
    assert [Path(p).name for p in data["regulations"][MD]["value"]] == [
        "value-md3.pt", "value-md3-s1.pt"]
    assert data["regulations"][MD]["vpq"] == shipped.load_shipped()["regulations"][MD]["vpq"]
    assert data["regulations"][MC] == shipped.load_shipped()["regulations"][MC]


@pytest.mark.parametrize(("flag", "fmt", "seeds"), [
    ((), MC, MC), (("--regulation", "regmc"), MC, MC), (("--regulation", MC), MC, MC),
    (("--regulation", "regmd"), MD, MD), (("--regulation", "M-D"), MD, MD),
])
def test_promotion_writes_regulations_fmt_for_every_regulation(
        promote, world, capsys, flag, fmt, seeds) -> None:  # noqa: ANN001
    """M-C (the default) and M-D are written the same way: regulations[fmt][kind], no top level."""
    _ckpt(world["cand"] / "s0.pt", "value", seeds, seed=0)
    _ckpt(world["cand"] / "s1.pt", "value", seeds, seed=1)
    before = shipped.load_shipped(world["registry"])
    assert promote.main(_argv(world, *flag, "--force", "--name", "value-x9", "--apply",
                              models=("s0.pt", "s1.pt"))) == 0
    assert f"regulations[{fmt}]" in capsys.readouterr().out
    data = shipped.load_shipped(world["registry"])
    expect = json.loads(json.dumps(before))
    expect["regulations"][fmt]["value"] = ["value-x9.pt", "value-x9-s1.pt"]
    data["regulations"][fmt]["value"] = [Path(p).name for p in data["regulations"][fmt]["value"]]
    assert data == expect
    assert set(data) == {"schema", "defaultRegulation", "gates", "regulations"}


def test_a_regulation_without_an_entry_is_refused(promote, world, capsys) -> None:  # noqa: ANN001
    """No silent new entry whose missing kinds would fall back to M-C's models."""
    _ckpt(world["cand"] / "vb.pt", "vpq", "gen9championsvgc2026regmb")
    before = world["registry"].read_bytes()
    assert promote.main(_argv(world, "--regulation", "regmb", "--force", "--apply",
                              kind="vpq", models=("vb.pt",))) == 1
    assert "has no entry for gen9championsvgc2026regmb" in capsys.readouterr().err
    assert world["registry"].read_bytes() == before
    assert list(world["models"].iterdir()) == []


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
    md = shipped.load_shipped(world["registry"])["regulations"][MD]
    assert Path(md["q"]).name == "q.pt"
    # Still a model taken from another regulation: the provenance note stays.
    assert md["inherits"] == {"q": MC}


def test_a_native_model_drops_its_inherits_note(promote, world, capsys) -> None:  # noqa: ANN001
    _ckpt(world["cand"] / "qmd.pt", "q", MD)
    assert promote.main(_argv(world, "--regulation", "regmd", "--force", "--apply",
                              kind="q", models=("qmd.pt",))) == 0
    assert f"drops inherits[q] ({MC})" in capsys.readouterr().out
    md = shipped.load_shipped(world["registry"])["regulations"][MD]
    assert Path(md["q"]).name == "qmd.pt"
    assert "inherits" not in md, "an emptied inherits is removed"
    # A native value under M-D has no note to drop and leaves the Q's alone.
    data = shipped.load_shipped(world["registry"])
    data["regulations"][MD]["inherits"] = {"q": MC}
    shipped.save_shipped(data, world["registry"])
    _ckpt(world["cand"] / "m0.pt", "value", MD)
    assert promote.main(_argv(world, "--regulation", "regmd", "--force", "--apply",
                              models=("m0.pt",))) == 0
    assert "drops inherits" not in capsys.readouterr().out
    assert shipped.load_shipped(world["registry"])["regulations"][MD]["inherits"] == {"q": MC}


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


def test_promote_targets_the_default_regulation_without_a_flag(promote) -> None:  # noqa: ANN001
    reg = shipped.load_shipped()
    assert promote.target_format(reg, None) == MD
    assert promote.target_format(reg, "md") == MD
    assert promote.target_format(reg, "mc") == MC
    with pytest.raises(promote.Refused):
        promote.target_format(reg, "gen9unknown")
