"""`pokeuraou.agent_config`: the set-up a person's agent is built from, shared by `play_human`,
`analyze`, `ranked_entry`, `time_match` and `ranked_position_controls` (Phase E-2c).

The repository root is a temporary directory holding empty model files where a test needs
them, so nothing needs ``data/``, torch or a server.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from pokeuraou import agent_config, qrank, regulation, shipped
from pokeuraou.agent_config import (
    NO_Q_FILL,
    Q_FILL,
    AgentConfig,
    ServedLeaf,
    add_model_args,
    add_regulation_args,
    add_search_args,
    install_agent_menus,
    install_menus,
    leaf_name,
    oracle_width_for,
    resolve_agent_paths,
    resolve_pool,
    resolve_search,
)
from pokeuraou.deepen import ALL_ACTIONS

from ._harness import load_tool

ROOT = Path(__file__).resolve().parents[1]
MC = "gen9championsvgc2026regmc"
MD = "gen9championsvgc2026regmd"


def _models(entry: dict, kind: str) -> list[str]:
    paths = entry.get(kind) or []
    return [paths] if isinstance(paths, str) else list(paths)


@pytest.fixture
def root(tmp_path: Path, monkeypatch) -> Path:  # noqa: ANN001
    """A repository root holding every shipped model file (empty)."""
    for entry in shipped.load_shipped()["regulations"].values():
        for kind in ("value", "vpq", "q"):
            for rel in _models(entry, kind):
                (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
                (tmp_path / rel).write_bytes(b"")
    monkeypatch.setattr(regulation, "repo_root", lambda: tmp_path)
    return tmp_path


@pytest.fixture
def no_q(monkeypatch):  # noqa: ANN001, ANN201
    monkeypatch.setattr(qrank, "_INSTALLED", {})


# ------------------------------------------------------------------ the files


@pytest.mark.parametrize("format_id", [MC, MD])
def test_the_shipped_files_follow_the_regulation(root: Path, format_id: str) -> None:
    own = shipped.for_regulation(format_id)
    values, q_path, vpqs = resolve_agent_paths(format_id)
    assert values == [root / p for p in own["value"]]
    assert q_path == root / own["q"]
    assert vpqs == [root / p for p in _models(own, "vpq")]


def test_the_two_regulations_read_different_leaves(root: Path) -> None:  # noqa: ARG001
    """The positive control: the default does move with the regulation."""
    assert resolve_agent_paths(MC)[0] != resolve_agent_paths(MD)[0]


def test_a_data_root_places_the_shipped_files_under_it(root: Path, tmp_path: Path) -> None:
    data = root / "data"
    values, q_path, _ = resolve_agent_paths(MC, data_root=data)
    own = shipped.for_regulation(MC)
    assert values == [data / shipped.data_relative(p) for p in own["value"]]
    assert q_path == data / shipped.data_relative(own["q"])
    del tmp_path


def test_an_unknown_regulation_raises_rather_than_taking_another(root: Path) -> None:  # noqa: ARG001
    with pytest.raises(shipped.UnknownRegulation):
        resolve_agent_paths("gen9championsvgc2026regzz")


def test_named_files_win_and_need_no_shipped_files(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(regulation, "repo_root", lambda: tmp_path / "empty")
    leaf, q, vpq = tmp_path / "v.pt", tmp_path / "q.pt", tmp_path / "vpq.pt"
    assert resolve_agent_paths(MD, value=[leaf], q_model=q, vpq_model=[vpq]) == ([leaf], q, [vpq])


def test_a_missing_leaf_or_a_required_vpq_stops(root: Path, tmp_path: Path) -> None:
    missing_leaf = root / shipped.for_regulation(MC)["value"][-1]
    missing_leaf.unlink()
    with pytest.raises(SystemExit) as leaf_err:
        resolve_agent_paths(MC)
    assert str(missing_leaf) in str(leaf_err.value) and "--value" in str(leaf_err.value)
    empty_data = tmp_path / "other_data"
    with pytest.raises(SystemExit) as data_err:
        resolve_agent_paths(MD, data_root=empty_data)
    assert str(empty_data) in str(data_err.value)
    own = shipped.for_regulation(MD)
    assert _models(own, "vpq"), "M-D ships a VPQ: the control below needs one"
    (root / _models(own, "vpq")[0]).unlink()
    # A shipped VPQ with a file missing is not read; required, it stops.
    assert resolve_agent_paths(MD)[2] == []
    with pytest.raises(SystemExit, match="--sm-prior vp needs a VPQ arm"):
        resolve_agent_paths(MD, require_vpq=True, vpq_reason="--sm-prior vp")


def test_the_config_reads_no_vpq_unless_asked(root: Path) -> None:
    with_vpq = AgentConfig.resolve(MD, oracle_width=8)
    assert with_vpq.vpq == [root / p for p in _models(shipped.for_regulation(MD), "vpq")]
    without = AgentConfig.resolve(MD, use_vpq=False, require_vpq=True)
    assert without.vpq is None and without.vpq_paths == ()
    assert with_vpq.regulation == MD and with_vpq.oracle_width == 8
    assert with_vpq.leaf_name == leaf_name(with_vpq.value_paths)


# ------------------------------------------------------------------ the search


def test_resolve_search_defaults_to_msm_on_the_vpq_where_one_is_read() -> None:
    assert resolve_search(None, None, None, has_vpq=True) == ("sm", "vp", "vp")
    # No VPQ (Reg M-C ships none): M-SM on the regulation's Q.
    assert resolve_search(None, None, None, has_vpq=False) == ("sm", "q", "q")
    # Named settings win; the deepening stays selectable and reads neither prior nor root.
    assert resolve_search(None, "q", None, has_vpq=True) == ("sm", "q", "q")
    assert resolve_search("sm", "vp", "q", has_vpq=True) == ("sm", "vp", "q")
    assert resolve_search("deepen", None, None, has_vpq=True) == ("deepen", None, None)
    with pytest.raises(SystemExit, match="--sm-root"):
        resolve_search(None, "q", "vp", has_vpq=True)
    with pytest.raises(SystemExit, match="--sm-root"):
        resolve_search("deepen", None, "vp", has_vpq=True)
    with pytest.raises(SystemExit, match="--search"):
        resolve_search("mcts", None, None, has_vpq=True)


def test_the_config_defaults_to_the_regulations_newest_stack(root: Path) -> None:
    md = AgentConfig.resolve(MD)
    assert (md.search, md.sm_prior, md.sm_root, md.sm_pipe) == ("sm", "vp", "vp", None)
    assert md.vpq == [root / p for p in _models(shipped.for_regulation(MD), "vpq")]
    assert [p.name for p in md.value_paths] == ["value-md4.pt", "value-md4-s1.pt"]
    assert not md.reads_q_below_root, "M-SM on the vp prior asks no Q below the root"
    assert md.analysis_sm() == {"prior": "vp"}
    # Reg M-C, named, ships no VPQ: M-SM on its Q, which the search then asks.
    mc = AgentConfig.resolve(MC)
    assert (mc.search, mc.sm_prior, mc.sm_root, mc.vpq) == ("sm", "q", "q", None)
    assert mc.reads_q_below_root and mc.analysis_sm() == {"prior": "q"}
    with pytest.raises(SystemExit, match="--sm-prior vp needs a VPQ arm"):
        AgentConfig.resolve(MC, sm_prior="vp")
    # The deepening by name, legacy comparisons: no prior, and the Q below the root.
    deepen = AgentConfig.resolve(MD, search="deepen", sm_pipe=2)
    assert (deepen.search, deepen.sm_prior, deepen.sm_root) == ("deepen", None, None)
    assert deepen.reads_q_below_root and deepen.describe_search() == "search deepen"
    # use_vpq=None reads the VPQ only when the search does.
    assert AgentConfig.resolve(MD, use_vpq=None).vpq is not None
    assert AgentConfig.resolve(MD, use_vpq=None, search="deepen").vpq is None
    assert AgentConfig.resolve(MD, use_vpq=None, sm_prior="q").vpq is None
    # use_vpq=False reads none, so the default prior is the Q's.
    assert AgentConfig.resolve(MD, use_vpq=False).sm_prior == "q"


def test_add_search_args_leaves_every_search_flag_to_the_config() -> None:
    ap = argparse.ArgumentParser()
    add_search_args(ap)
    assert ap.parse_args([]) == argparse.Namespace(search=None, sm_prior=None, sm_root=None,
                                                   sm_pipe=None, sm_trees=None, sm_async_oracle=None,
                                                   sm_lanes=None, sm_vloss=None)
    got = ap.parse_args(["--search", "deepen", "--sm-prior", "q", "--sm-root", "q", "--sm-pipe", "2",
                         "--sm-trees", "4", "--sm-async-oracle", "on", "--sm-lanes", "3",
                         "--sm-vloss", "1.5"])
    assert (got.search, got.sm_prior, got.sm_root, got.sm_pipe, got.sm_trees, got.sm_async_oracle,
            got.sm_lanes, got.sm_vloss) == ("deepen", "q", "q", 2, 4, True, 3, 1.5)
    for bad in ("0", "17"):
        with pytest.raises(SystemExit):
            ap.parse_args(["--sm-trees", bad])
    with pytest.raises(SystemExit):
        ap.parse_args(["--sm-async-oracle", "1"])
    for flag, bad in (("--sm-lanes", "9"), ("--sm-lanes", "-1"), ("--sm-vloss", "-0.5"),
                      ("--sm-vloss", "x"), ("--sm-vloss", "inf")):
        with pytest.raises(SystemExit):
            ap.parse_args([flag, bad])
    rootless = argparse.ArgumentParser()
    add_search_args(rootless, include_root=False)
    with pytest.raises(SystemExit):
        rootless.parse_args(["--sm-root", "vp"])


def test_the_pool_defaults_to_the_default_regulations_shipped_pool() -> None:
    ap = argparse.ArgumentParser()
    add_regulation_args(ap)
    unset = ap.parse_args([])
    assert (unset.pool, unset.regulation) == (None, None)
    assert resolve_pool(None) == shipped.for_regulation(MD)["pool"] == "regmd-eval"
    assert resolve_pool(None, "regmc") == shipped.for_regulation(MC)["pool"]
    assert resolve_pool("some-pool") == "some-pool"
    with pytest.raises(SystemExit, match="--regulation"):
        resolve_pool(None, "regzz")


def test_a_named_pool_must_be_the_named_regulations(tmp_path: Path) -> None:
    pool = tmp_path / "p.json"
    pool.write_bytes(json.dumps({"id": "p", "regulation": MC, "teams": []}).encode())
    assert resolve_pool(str(pool), "regmc") == str(pool)
    with pytest.raises(SystemExit, match="not --regulation"):
        resolve_pool(str(pool), "regmd")


# ------------------------------------------------------------------ the small helpers


def test_oracle_width_for() -> None:
    assert oracle_width_for("sall") == ALL_ACTIONS
    assert oracle_width_for("s8") == 8
    assert oracle_width_for("none") is None
    assert oracle_width_for(None) is None
    for bad in ("s0", "x", "sAll", "8"):
        with pytest.raises(SystemExit):
            oracle_width_for(bad)


def test_leaf_name() -> None:
    assert leaf_name([Path("data/models/value-mc7.pt"), Path("data/models/value-mc7-s1.pt")]) == "value-mc7x2"
    assert leaf_name(["value-mc7-s1.pt"]) == "value-mc7"
    assert leaf_name(["value-md2.pt"]) == "value-md2"


class _Encoder:
    pass


class _GoodQ:
    def __init__(self, path, encoder, device="cpu") -> None:  # noqa: ANN001, ARG002
        self.path = Path(path)

    def describe(self) -> list[str]:
        return [self.path.name]


class _VocabQ:
    def __init__(self, path, encoder, device="cpu") -> None:  # noqa: ANN001, ARG002
        raise qrank.QVocabularyError(f"{path} reads another vocabulary than this encoder's")


def test_install_menus(monkeypatch, tmp_path: Path, no_q) -> None:  # noqa: ANN001, ARG001
    q_file = tmp_path / "q-mc0.pt"
    q_file.write_bytes(b"")
    said: list[str] = []
    monkeypatch.setattr(qrank, "LocalQ", _GoodQ)
    assert install_menus(None, q_file, _Encoder(), None, said.append) == (Q_FILL, ["q-mc0.pt"])
    assert said == []
    # No Q (no file, or none named and none shipped): the fallback, said.
    assert install_menus(None, None, _Encoder(), None, said.append) == (NO_Q_FILL, [])
    assert install_menus(None, tmp_path / "none.pt", _Encoder(), None, said.append)[0] == NO_Q_FILL
    assert len(said) == 2 and all(f"note: menus ranked by {NO_Q_FILL}" in s for s in said)
    # Named, a q fill is played or the tool stops.
    with pytest.raises(SystemExit, match="needs a Q"):
        install_menus(Q_FILL, None, _Encoder(), None, said.append)
    # A Q of another vocabulary: a note unnamed (IKA-341), the error named.
    monkeypatch.setattr(qrank, "LocalQ", _VocabQ)
    said.clear()
    assert install_menus(None, q_file, _Encoder(), None, said.append) == (NO_Q_FILL, [])
    assert len(said) == 1 and "another vocabulary" in said[0]
    with pytest.raises(qrank.QVocabularyError):
        install_menus(Q_FILL, q_file, _Encoder(), None, said.append)


def test_install_agent_menus_installs_the_deepening_q_unless_width_only(tmp_path: Path, no_q) -> None:  # noqa: ANN001, ARG001
    served = ServedLeaf(address=None, evaluate=None, encoder=_Encoder(), name="x")  # type: ignore[arg-type]
    base = {"regulation": MC, "value_paths": (tmp_path / "v.pt",), "q_path": None,
            "rank_fill": "refs2"}
    said: list[str] = []
    assert install_agent_menus(AgentConfig(**base, width_only=True), served, said.append) == ("refs2", [])
    # M-SM on the vp prior asks no Q below the root: none is installed and none is needed.
    vp = AgentConfig(**base, search="sm", sm_prior="vp")
    assert install_agent_menus(vp, served, said.append) == ("refs2", [])
    # The deepening and M-SM's q prior (the library default) need the server's Q: none here,
    # so each stops before the first move.
    for config in (AgentConfig(**base), AgentConfig(**base, search="deepen"),
                   AgentConfig(**base, search="sm", sm_prior="q")):
        with pytest.raises(SystemExit, match="deepening"):
            install_agent_menus(config, served, said.append)


# ------------------------------------------------------------------ the flags


def test_add_model_args_takes_vpq_and_vpq_model_alike() -> None:
    ap = argparse.ArgumentParser()
    add_model_args(ap)
    assert ap.parse_args([]) == argparse.Namespace(value=None, q_model=None, vpq_model=None)
    a = ap.parse_args(["--vpq", "a.pt", "b.pt", "--value", "v.pt", "--q-model", "q.pt"])
    b = ap.parse_args(["--vpq-model", "a.pt", "b.pt", "--value", "v.pt", "--q-model", "q.pt"])
    assert a == b and a.vpq_model == [Path("a.pt"), Path("b.pt")]
    plain = argparse.ArgumentParser()
    add_model_args(plain, include_vpq=False)
    with pytest.raises(SystemExit):
        plain.parse_args(["--vpq", "a.pt"])


class _Parsed(Exception):  # noqa: N818
    def __init__(self, namespace: argparse.Namespace) -> None:
        self.namespace = namespace


def _parsed(monkeypatch, tool: str, argv: list[str]) -> argparse.Namespace:  # noqa: ANN001
    """The namespace ``tool``'s own parser gives ``argv``; the tool stops right after."""
    original = argparse.ArgumentParser.parse_args

    def stop(self, args=None, namespace=None):  # noqa: ANN001, ANN202
        raise _Parsed(original(self, args, namespace))

    module = load_tool(tool)
    with monkeypatch.context() as m:
        m.setattr(argparse.ArgumentParser, "parse_args", stop)
        with pytest.raises(_Parsed) as got:
            if tool == "time_match":
                module.parse_args(argv)
            else:
                module.main(argv)
    return got.value.namespace


@pytest.mark.parametrize("tool,base", [
    ("play_human", []),
    ("analyze", []),
    ("ranked_entry", []),
    ("time_match", ["--arm", "a:seconds=1", "--arm", "b:seconds=1", "--out", "o", "--pairs", "1"]),
])
def test_every_tool_takes_the_same_model_flags(monkeypatch, tool: str, base: list[str]) -> None:  # noqa: ANN001
    short = _parsed(monkeypatch, tool, [*base, "--vpq", "a.pt", "b.pt", "--value", "v.pt",
                                        "--q-model", "q.pt"])
    long = _parsed(monkeypatch, tool, [*base, "--vpq-model", "a.pt", "b.pt", "--value", "v.pt",
                                       "--q-model", "q.pt"])
    assert short.vpq_model == long.vpq_model == [Path("a.pt"), Path("b.pt")]
    assert short.value == long.value == [Path("v.pt")]
    assert short.q_model == long.q_model == Path("q.pt")
    unset = _parsed(monkeypatch, tool, base)
    assert (unset.value, unset.q_model, unset.vpq_model) == (None, None, None)


@pytest.mark.parametrize("tool", ["play_human", "analyze", "ranked_entry"])
def test_every_tool_leaves_its_search_to_the_config(monkeypatch, tool: str) -> None:  # noqa: ANN001
    """Unset, the search flags are None in every tool, so `AgentConfig.resolve` gives each
    the same default (M-SM, on the vp prior where a VPQ is read)."""
    unset = _parsed(monkeypatch, tool, [])
    assert (unset.search, unset.sm_prior, unset.sm_pipe) == (None, None, None)
    assert getattr(unset, "sm_root", None) is None
    named = _parsed(monkeypatch, tool, ["--search", "deepen", "--sm-prior", "q", "--sm-pipe", "2"])
    assert (named.search, named.sm_prior, named.sm_pipe) == ("deepen", "q", 2)


@pytest.mark.parametrize("tool,base", [
    ("play_human", []),
    ("analyze", []),
    ("time_match", ["--arm", "a:seconds=1", "--arm", "b:seconds=1", "--out", "o", "--pairs", "1"]),
])
def test_every_pool_tool_takes_the_regulation(monkeypatch, tool: str, base: list[str]) -> None:  # noqa: ANN001
    unset = _parsed(monkeypatch, tool, base)
    assert (unset.pool, unset.regulation) == (None, None)
    named = _parsed(monkeypatch, tool, [*base, "--regulation", "regmc"])
    assert resolve_pool(named.pool, named.regulation) == shipped.for_regulation(MC)["pool"]


# ------------------------------------------------------------------ no tool imports another


def test_the_agent_tools_import_no_other_tool() -> None:
    assert load_tool("agent_drift").agent_tools_drift() == []


def _tree(tmp_path: Path) -> Path:
    """A copy of the agent tools and agent_config under a temporary root."""
    drift = load_tool("agent_drift")
    root = tmp_path / "tree"
    (root / "tools").mkdir(parents=True)
    (root / "src" / "pokeuraou").mkdir(parents=True)
    for name in drift.AGENT_TOOLS:
        (root / "tools" / name).write_bytes((ROOT / "tools" / name).read_bytes())
    (root / "tools" / "play.py").write_bytes((ROOT / "tools" / "play.py").read_bytes())
    (root / drift.AGENT_CONFIG).write_bytes((ROOT / drift.AGENT_CONFIG).read_bytes())
    return root


def _edit(path: Path, old: bytes, new: bytes) -> None:
    source = path.read_bytes()
    assert source.count(old) == 1, old
    path.write_bytes(source.replace(old, new))


def test_the_import_check_fails_on_each_shape_it_names(tmp_path: Path) -> None:
    drift = load_tool("agent_drift")
    root = _tree(tmp_path)
    assert drift.agent_tools_drift(root) == []
    # (1) a tool imports play_human by name, and one loads it from its file.
    _edit(root / "tools/time_match.py", b"from pokeuraou import analysis, ",
          b"import play_human  # noqa\nfrom pokeuraou import analysis, ")
    _edit(root / "tools/ranked_position_controls.py", b"def load_analyzer(args):",
          b"def _ph():\n    return importlib.util.spec_from_file_location('x', 'play_human.py')\n\n\n"
          b"def load_analyzer(args):")
    # (2) a tool declares a model flag itself.
    _edit(root / "tools/analyze.py", b'    ap.add_argument("--hp-share"',
          b'    ap.add_argument("--vpq", default=None)\n    ap.add_argument("--hp-share"')
    # (3) a tool stops registering the shared flags.
    _edit(root / "tools/ranked_entry.py", b"    add_model_args(ap)\n", b"")
    problems = drift.agent_tools_drift(root)
    assert any("time_match.py imports the tool play_human" in p for p in problems), problems
    assert any("ranked_position_controls.py loads a file" in p for p in problems), problems
    assert any("analyze.py declares --vpq itself" in p for p in problems), problems
    assert any("ranked_entry.py does not register" in p for p in problems), problems


def test_the_search_flag_check_fails_on_each_shape_it_names(tmp_path: Path) -> None:
    drift = load_tool("agent_drift")
    root = _tree(tmp_path)
    assert drift.agent_tools_drift(root) == []
    # (1) a tool stops registering the shared search flags; (2) one declares one itself.
    _edit(root / "tools/play_human.py", b"    add_search_args(ap)\n", b"")
    _edit(root / "tools/analyze.py", b'    ap.add_argument("--hp-share"',
          b'    ap.add_argument("--sm-prior", default="q")\n    ap.add_argument("--hp-share"')
    problems = drift.agent_tools_drift(root)
    assert any("play_human.py does not register its search flags" in p for p in problems), problems
    assert any("analyze.py declares --sm-prior itself" in p for p in problems), problems


def _loaded_play_human(tmp_path: Path, *tools: str) -> list[str]:
    """The modules made from `tools/play_human.py` once ``tools`` are loaded, in a fresh process."""
    probe = (
        "import importlib.util, json, sys\n"
        "sys.path.insert(0, sys.argv[1])  # as when run as a script: tools/ on the path\n"
        "for name in sys.argv[2:]:\n"
        "    spec = importlib.util.spec_from_file_location('t_' + name, sys.argv[1] + '/' + name + '.py')\n"
        "    module = importlib.util.module_from_spec(spec)\n"
        "    sys.modules['t_' + name] = module\n"
        "    spec.loader.exec_module(module)\n"
        "loaded = [n for n, m in list(sys.modules.items())\n"
        "          if (getattr(m, '__file__', None) or '').replace('\\\\', '/')\n"
        "          .endswith('tools/play_human.py')]\n"
        "print(json.dumps(loaded))\n"
    )
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    got = subprocess.run(  # noqa: S603
        [sys.executable, "-c", probe, str(ROOT / "tools"), *tools], env=env, cwd=str(tmp_path),
        capture_output=True, text=True, check=True, timeout=180,
    )
    return json.loads(got.stdout.strip().splitlines()[-1])


def test_loading_the_tools_loads_no_play_human(tmp_path: Path) -> None:
    """At run time: the three tools that loaded `tools/play_human.py` before Phase E-2c leave
    it unloaded -- and the probe sees it when it is loaded (the control)."""
    assert _loaded_play_human(tmp_path, "ranked_entry", "time_match", "ranked_position_controls") == []
    assert _loaded_play_human(tmp_path, "play_human") == ["t_play_human"]


def test_the_shared_module_is_where_the_tools_get_it() -> None:
    """`play_human` uses the shared helpers rather than copies of its own."""
    human = load_tool("play_human")
    for name in ("install_menus", "install_deepening_q", "memory_watch"):
        assert getattr(human, name) is getattr(agent_config, name)
    assert not hasattr(human, "_oracle_width") and not hasattr(human, "leaf_name")
