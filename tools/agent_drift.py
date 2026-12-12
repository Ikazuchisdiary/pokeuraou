"""Which tools build a different agent than generation does.

Generation and the board are played by the Rust workers (IKA-458 stage 3.7); their agents are
the configs `rustworker.build_config` and `rustworker.board_config` write, and `worker_drift`
builds both from generation's flags and compares them by value. A tool that leaves its fill or
its Q unnamed must resolve it as generation does (`resolution_drift`), and the time match must
build the agent a person meets (`play_agent_drift`). The time match's M-SM settings (search,
prior, VPQ temperature, root menus, ...) must each reach the agent and the port's read the same
way in both seats (`sm_drift`). The tools that build a person's agent take its set-up and their
model flags from `pokeuraou.agent_config`, never from another tool (`agent_tools_drift`, Phase
E-2c). A tool that drifts is not measuring the
agent that ships -- it is measuring a different one and labelling the difference as whatever
it set out to study.

That is not hypothetical. On 2026-09-19 `selection_check` was found never to pass
`evaluate`, so every board number it had ever produced came from games the hp-share
heuristic played while the value function's claim sat beside them; it voided G2's recorded
-21.8 point miss, a six-team calibration panel and a 0-for-30 that looked like a
value-function collapse. Until IKA-463 this file also read every tool's `play_game(...)` call
for the arguments that decide the agent; IKA-463 removed `play_game`, so no tool calls it.

    uv run python tools/agent_drift.py            # the report
    uv run python tools/agent_drift.py --check    # and fail on any drift

`--check` is what CI calls.
"""

from __future__ import annotations

import argparse
import ast
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou import shipped  # noqa: E402
from pokeuraou.search import SHIPPED_RANK_FILL  # noqa: E402

#: The options that name a leaf-ranked menu's fill. M-C generation's worker leaves them
#: unset and resolves them with `search.resolve_rank_fill` (q-nocover for a leaf-ranked
#: menu, IKA-338); a tool that defaults one to a label of its own plays another menu than
#: generation whenever the flag is left off -- the IKA-338 switch would have left every
#: board at refs2 had `pool_match.py` kept `default=DEFAULT_RANK_FILL`.
FILL_OPTIONS = ("--rank-fill", "--baseline-rank-fill")
#: A launcher's `--q-model`: unset, the Q the workers' fills want (`qrank.tail_wants_default_q`).
Q_OPTIONS = ("--q-model",)
#: Where a person's game (`tools/play_human.py`) differs from generation and the time match on
#: purpose, and why. Not a drift: the check names it so that it is read as a decision.
PLAY_ONLY_DEFAULTS = (
    "the selection is read deeper than the leaf's one estimate of each cell, at most 90 s of wall "
    "time on every core, when the game is on the wall clock with a leaf (`--selection-reading "
    "none` turns it off; IKA-392: the depth-1 reading beat the leaf's selection by +23.2 Elo "
    "[+8.0, +38.6] on the time match's board). Where a VPQ arm is served each cell is read by "
    "M-SM (`humanplay.PLAY_SELECTION_READING_SM`, 512 sims, width 16: 0.8 s a pair against "
    "d1's 5.8 s and +1.5 Elo over it, Pillar 1-a); without one, at depth 1 "
    "(`humanplay.PLAY_SELECTION_READING_D1`, IKA-440: +12.7 Elo [-0.1, +25.6] over the "
    "depth-2 cells at equal cost; IKA-464 removed the depth-2 cells with the ladder). "
    "Generation (`poolplay`, `selfplay`), the time match's conditions and the move's reading "
    "do not read it",
)
#: Tools that resolve an unnamed fill or Q their own way on purpose, and why.
OWN_RESOLUTION = {
    "play_human.py": "a person's game: q-nocover when the Q is there, else refs2 with a "
    "note, as for a missing leaf (IKA-330, IKA-338)",
    "analyze.py": "play_human's agent, for a person reading (IKA-330)",
    "profile_stages.py": "hands --q-model to generate_queue.py only when given, so the "
    "driver's own default runs (IKA-98)",
    "time_match.py": "play_human's agent in both seats: q-nocover by the default Q, and a "
    "match stops without it as a board does (IKA-333)",
    "ranked_entry.py": "reads a ranked match's selection with a person's game's set-up "
    "(agent_config.install_menus: q-nocover by the Q it names, the default Q; its leaf, its "
    "default reading, M-SM where a VPQ arm is served, else depth 1, at most 90 s); plays no "
    "game (IKA-407)",
    "show_game.py": "--reread re-solves a recorded generation game with the Q the record names "
    "(its qModel, checked against qModelSha256), not the default; plays no game",
    "optimize_sp.py": "--scorer selection reads only the value arm's selection game "
    "(`selection.solve_selection`), no menus and no Q; --q-model is accepted for the shared "
    "flags and ignored with a note; plays no game",
}


#: Where the shared set-up of a person's agent lives (Phase E-2c), and the tools that build
#: one from it. Each registers its model flags with `add_model_args` (the same names, defaults
#: and the ``--vpq`` alias everywhere) and imports no other tool for its set-up.
AGENT_CONFIG = "src/pokeuraou/agent_config.py"
AGENT_TOOLS = ("play_human.py", "analyze.py", "ranked_entry.py", "time_match.py",
               "ranked_position_controls.py")
#: The model flags `add_model_args` registers: a tool that declares one itself drifts.
MODEL_FLAGS = ("--value", "--q-model", "--vpq-model", "--vpq")
#: Tools that call `add_model_args`.
MODEL_FLAG_TOOLS = ("play_human.py", "analyze.py", "ranked_entry.py", "time_match.py")
#: The search flags `add_search_args` registers (``--search``, ``--sm-prior``, ``--sm-root``,
#: ``--sm-pipe``, ``--sm-trees``, ``--sm-async-oracle``): the same names, choices and defaults
#: (None: `agent_config.resolve_search`, M-SM on the vp prior where a VPQ is read) in every tool
#: that takes them. A tool that declares one itself drifts. The time match names them per
#: condition (`timematch.CONDITION_KEYS`).
SEARCH_FLAGS = ("--search", "--sm-prior", "--sm-root", "--sm-pipe", "--sm-trees",
                "--sm-async-oracle")
#: Tools that call `add_search_args`.
SEARCH_FLAG_TOOLS = ("play_human.py", "analyze.py", "ranked_entry.py", "ranked_position_controls.py")


def _called(tree: ast.AST, name: str) -> bool:
    """Whether the tree calls ``name(...)`` or ``<x>.name(...)``."""
    return any(
        isinstance(node, ast.Call)
        and (node.func.attr if isinstance(node.func, ast.Attribute)
             else getattr(node.func, "id", "")) == name
        for node in ast.walk(tree)
    )


def _option_calls(tree: ast.AST, options: tuple[str, ...]) -> list[tuple[str, ast.Call]]:
    """(the option, its `add_argument` call) for every call that declares one of ``options``,
    under any of its names."""
    found = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument"):
            continue
        names = [a.value for a in node.args if isinstance(a, ast.Constant)]
        found.extend((name, node) for name in names if name in options)
    return found


def agent_tools_drift(root: Path | None = None) -> list[str]:
    """How the tools that build a person's agent fail to share `pokeuraou.agent_config`: one that
    imports another tool (by name, or by `importlib`'s file loaders), one of `MODEL_FLAG_TOOLS`
    that does not register its model flags with `add_model_args` (of `SEARCH_FLAG_TOOLS`, its
    search flags with `add_search_args`), or one that declares a model or a search flag itself."""
    root = ROOT if root is None else root
    tool_names = {Path(p).stem for p in glob.glob(str(root / "tools" / "*.py"))}
    problems: list[str] = []
    for name in AGENT_TOOLS:
        path = root / "tools" / name
        if not path.exists():
            problems.append(f"{name} is gone: update AGENT_TOOLS")
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imported = [node.module.split(".")[0]]
            else:
                imported = []
            for other in imported:
                if other in tool_names:
                    problems.append(f"{name} imports the tool {other}")
        for loader in ("spec_from_file_location", "SourceFileLoader", "load_tool"):
            if _called(tree, loader):
                problems.append(f"{name} loads a file as a module ({loader})")
        if name in MODEL_FLAG_TOOLS and not _called(tree, "add_model_args"):
            problems.append(f"{name} does not register its model flags with add_model_args")
        own = sorted({option for option, _ in _option_calls(tree, MODEL_FLAGS)})
        if own:
            problems.append(f"{name} declares {', '.join(own)} itself, not by add_model_args")
        if name in SEARCH_FLAG_TOOLS and not _called(tree, "add_search_args"):
            problems.append(f"{name} does not register its search flags with add_search_args")
        own = sorted({option for option, _ in _option_calls(tree, SEARCH_FLAGS)})
        if own:
            problems.append(f"{name} declares {', '.join(own)} itself, not by add_search_args")
    return problems


def agent_kwargs(path: Path) -> set[str]:
    """The keyword names of every `Agent(...)` / `humanplay.Agent(...)` call in this file."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name == "Agent":
            names |= {k.arg or "**" for k in node.keywords}
    return names


def flag_defaults(path: Path) -> dict[str, str]:
    """``--flag``: its default as source text, for every `add_argument` in this file
    (``store_true`` flags as ``False``)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: dict[str, str] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "add_argument" and node.args
                and isinstance(node.args[0], ast.Constant)):
            continue
        keywords = {k.arg: k.value for k in node.keywords}
        if "default" in keywords:
            out[node.args[0].value] = ast.unparse(keywords["default"])
        elif isinstance(keywords.get("action"), ast.Constant) and keywords["action"].value == "store_true":
            out[node.args[0].value] = "False"
    return out


def play_agent_drift() -> list[str]:
    """How the time match's agent (`timematch`, IKA-333) differs from a person's opponent
    (`tools/play_human.py`): an argument its `Agent(...)` leaves out, or a condition's
    default that is not the flag's default a person's game plays with."""
    from pokeuraou import humanplay, timematch

    problems: list[str] = []
    reference = agent_kwargs(ROOT / "tools/play_human.py")
    mine = agent_kwargs(ROOT / "src/pokeuraou/timematch.py")
    if not reference:
        problems.append("tools/play_human.py builds no Agent(...) to compare with")
    if reference - mine:
        problems.append(f"timematch's Agent(...) omits {', '.join(sorted(reference - mine))}")
    flags = flag_defaults(ROOT / "tools/play_human.py")
    base = timematch.Condition(name="default", seconds=1.0)
    wanted = {
        # flag: (what play_human's default resolves to, the condition's default)
        "--oracle": (timematch._oracle(eval(flags.get("--oracle", "None")) or "none"), base.oracle),  # noqa: S307
        "--clock": (eval(flags.get("--clock", "None")), base.clock),  # noqa: S307
        "--max-levels": (
            humanplay.PLAY_MAX_LEVELS if flags.get("--max-levels") == "humanplay.PLAY_MAX_LEVELS"
            else flags.get("--max-levels"),
            base.max_levels,
        ),
        "--threads": (humanplay.default_threads() if flags.get("--threads") == "None"
                      else flags.get("--threads"), base.threads),
        "--width-only": (eval(flags.get("--width-only", "None")), base.width_only),  # noqa: S307
    }
    for flag, (theirs, ours) in wanted.items():
        if theirs != ours:
            problems.append(f"play_human {flag} plays {theirs!r}, a condition's default is {ours!r}")
    return problems


#: The `humanplay.Agent` fields of M-SM (and the VPQ arm it reads) and the `engine_deepen.
#: sm_settings` argument each becomes in `HumanGame._agent_move`'s ``sm={...}``; ``sm_root`` and
#: ``search`` are read by the move itself (its root menus, `engine_deepen.sm_root`, and
#: ``search=``), not by the settings.
SM_AGENT_FIELDS = {
    "sm_batch": "batch", "sm_k0": "k0", "sm_anchor": "anchor", "sm_prior": "prior",
    "sm_vp_temp": "vp_temp", "sm_info_set": "info_set", "sm_pipe": "pipe",
    "sm_oracle_free_ms": "oracle_free_ms", "sm_oracle_ms": "oracle_ms", "sm_skip_done": "skip_done",
    "sm_trees": "trees", "sm_async_oracle": "async_oracle", "sm_lanes": "lanes",
    "sm_vloss": "vloss", "sm_skip_live": "skip_min_live", "sm_skip_still": "skip_min_still",
}
SM_MOVE_FIELDS = ("search", "sm_root")
#: A time-match condition's M-SM field for each Agent field it fills (`timematch.Match.agent`).
SM_CONDITION_FIELDS = {"sm_vp_temp": "vp_temp"}


def _sm_dict_keys(path: Path) -> set[str] | None:
    """The keys of the ``sm={...}`` dict a `solve_move(...)` call passes in this file (None: none)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        if name != "solve_move":
            continue
        for k in node.keywords:
            if k.arg == "sm" and isinstance(k.value, ast.Dict):
                return {key.value for key in k.value.keys if isinstance(key, ast.Constant)}
    return None


def sm_drift() -> list[str]:
    """How the time match's M-SM / VPQ settings fail to reach the read, or to read the same in
    a person's game: every M-SM field of `humanplay.Agent` is passed by `timematch.Match.agent`
    (a field it leaves out is played at the Agent's default in one seat's tool and at the
    condition's in another), every one but those the move reads itself reaches `engine_deepen.
    sm_settings` through the move's ``sm={...}``, the Agent's defaults are the condition's (both
    None: `engine_deepen`'s), and a condition of ``search=sm,sm_prior=vp,sm_root=vp`` asks no Q
    while every other asks one (`Condition.uses_q`, what decides that ``--served`` starts no Q)."""
    import dataclasses
    import inspect

    from pokeuraou import engine_deepen, humanplay, timematch

    problems: list[str] = []
    agent_fields = {f.name: f for f in dataclasses.fields(humanplay.Agent)}
    sm_fields = sorted(n for n in agent_fields if n.startswith("sm_") or n == "search")
    known = set(SM_AGENT_FIELDS) | set(SM_MOVE_FIELDS)
    unknown = [n for n in sm_fields if n not in known]
    if unknown:
        problems.append(f"Agent's M-SM field(s) {', '.join(unknown)} are not in SM_AGENT_FIELDS "
                        "or SM_MOVE_FIELDS: say how the read takes them")
    passed = agent_kwargs(ROOT / "src/pokeuraou/timematch.py")
    missing = [n for n in sm_fields if n not in passed]
    if missing:
        problems.append(f"timematch's Agent(...) omits {', '.join(missing)}")
    keys = _sm_dict_keys(ROOT / "src/pokeuraou/humanplay.py")
    settings = set(inspect.signature(engine_deepen.sm_settings).parameters) - {"more"}
    if keys is None:
        problems.append("humanplay's solve_move(...) passes no sm={...} dict")
    else:
        lost = sorted(v for v in SM_AGENT_FIELDS.values() if v not in keys)
        if lost:
            problems.append(f"the move's sm={{...}} drops {', '.join(lost)}")
        stray = sorted(keys - settings)
        if stray:
            problems.append(f"the move's sm={{...}} names {', '.join(stray)}, which "
                            "engine_deepen.sm_settings does not take")
    base = timematch.Condition(name="default", seconds=1.0)
    for name in sm_fields:
        theirs = agent_fields[name].default
        ours = getattr(base, SM_CONDITION_FIELDS.get(name, name), None)
        if theirs != ours:
            problems.append(f"Agent.{name} defaults to {theirs!r}, a condition's to {ours!r}")
    for spec in ("vp:seconds=1,search=sm,sm_prior=vp",
                 "vp:seconds=1,search=sm,sm_prior=vp,sm_root=vp"):
        if timematch.parse_condition(spec).uses_q:
            problems.append(f"{spec.partition(':')[2]} asks the Q")
    for spec in ("q:seconds=1", "q:seconds=1,search=sm,sm_prior=vp,sm_root=q",
                 "q:seconds=1,search=sm,sm_prior=vp,sm_root=vp,selection=default"):
        if not timematch.parse_condition(spec).uses_q:
            problems.append(f"{spec.partition(':')[2]} plays without the Q it asks")
    return problems


def resolution_drift(path: Path) -> list[str]:
    """How this tool's fill and Q options fail to resolve as M-C generation's do (IKA-338).

    A fill option (`FILL_OPTIONS`) must default to None and the file must resolve it with
    `resolve_rank_fill`; a `--q-model` must default to None and the file must ask
    `tail_wants_default_q`. Empty when the file declares neither.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {
        node.id if isinstance(node, ast.Name) else node.attr
        for node in ast.walk(tree)
        if isinstance(node, (ast.Name, ast.Attribute))
    }
    declared = _option_calls(tree, FILL_OPTIONS + Q_OPTIONS)
    if _called(tree, "add_model_args"):
        # The model flags `agent_config.add_model_args` registers are this tool's flags.
        shared = ast.parse((ROOT / AGENT_CONFIG).read_text(encoding="utf-8"))
        declared += _option_calls(shared, Q_OPTIONS)
    problems: list[str] = []
    for option, node in declared:
        default = next((k.value for k in node.keywords if k.arg == "default"), None)
        if default is not None and not (isinstance(default, ast.Constant)
                                        and default.value is None):
            problems.append(f"{option} defaults to {ast.unparse(default)}")
        resolver = "resolve_rank_fill" if option in FILL_OPTIONS else "tail_wants_default_q"
        if resolver not in names:
            problems.append(f"{option} is not resolved by {resolver}")
    return problems


#: IKA-458 stage 3.7: generation's config (`rustworker.build_config`) and every board arm
#: (`rustworker.board_config`) built from generation's flags agree on every key, by value, except
#: those `pokeuraou.workeragent.ALLOWED_DIFFERENT` names with its reason.
WORKER_AGENT = "every key but pokeuraou.workeragent.ALLOWED_DIFFERENT"


def worker_drift(rustworker_source: Path | None = None) -> list[str]:
    """How a board arm of generation's leaf, Q and width plays another agent than generation.

    Builds both configs from the same flags on the stand-in inference server and compares
    them by value (`pokeuraou.workeragent.agent_differences`), checks the node keys the Rust workers
    write after reading a config (`rust_node_writes`), and holds the board's default width to
    generation's. Empty when the two build the same agent.
    """
    from pokeuraou import workeragent

    problems = workeragent.worker_drift(rustworker_source)
    generation = flag_defaults(ROOT / "tools/generate_queue.py").get("--limit")
    board = next((ast.unparse(n.value) for n in ast.parse(
        (ROOT / "tools/pool_match.py").read_text(encoding="utf-8")).body
        if isinstance(n, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "GENERATION_LIMIT" for t in n.targets)), None)
    if generation != board:
        problems.append(f"the board's default width {board} is not generation's {generation}")
    return problems


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="which tools build a different agent")
    ap.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero on any drift",
    )
    args = ap.parse_args(argv)

    worker = worker_drift()
    if worker:
        print(f"  DRIFTED   rustworker.py: the board's worker builds another agent than "
              f"generation's: {'; '.join(worker)}")
    else:
        print("  ok        rustworker.py: generation's config and every board arm agree on "
              f"{WORKER_AGENT}, by value (IKA-458 stage 3.7)")
    # IKA-338: the fill and the Q a tool plays when they are left off, beside the arguments
    # it passes. The reference is M-C generation's worker, held to the same rule.
    default_q = shipped.for_regulation("gen9championsvgc2026regmc")["q"]
    print(f"  an unnamed fill of a leaf-ranked menu (M-C): {SHIPPED_RANK_FILL} by {default_q} "
          "(search.resolve_rank_fill, qrank.tail_wants_default_q)")
    unresolved: list[str] = []
    for path in sorted(glob.glob(str(ROOT / "tools/**/*.py"), recursive=True)):
        p = Path(path)
        problems = resolution_drift(p)
        if not problems:
            continue
        if p.name in OWN_RESOLUTION:
            print(f"  own way   {p.name:<26} {'; '.join(problems)}  -- {OWN_RESOLUTION[p.name]}")
            continue
        unresolved.append(p.relative_to(ROOT).as_posix())
        print(f"  DEFAULT   {p.name:<26} {'; '.join(problems)}")
    if "resolve_rank_fill" not in (ROOT / "tools/selfplay.py").read_text(encoding="utf-8"):
        unresolved.append("tools/selfplay.py")
        print("  DEFAULT   selfplay.py                M-C generation's worker does not "
              "resolve its fill with resolve_rank_fill")
    play_drift = play_agent_drift()
    if play_drift:
        print(f"  DRIFTED   time_match.py (IKA-333) plays another agent than play_human: "
              f"{'; '.join(play_drift)}")
    else:
        print("  ok        time_match.py (IKA-333): play_human's agent, its defaults included")
    sm = sm_drift()
    if sm:
        print(f"  DRIFTED   time_match.py (M-SM / VPQ): {'; '.join(sm)}")
    else:
        print("  ok        time_match.py (M-SM / VPQ): every M-SM setting reaches the read, the "
              "Agent's defaults are the condition's, and only sm_root=vp conditions play without a Q")
    shared = agent_tools_drift()
    if shared:
        print(f"  DRIFTED   agent_config (Phase E-2c): {'; '.join(shared)}")
    else:
        print(f"  ok        agent_config (Phase E-2c): {', '.join(AGENT_TOOLS)} build their agent "
              "from pokeuraou.agent_config, its model and search flags included, and import no "
              "other tool")
    for note in PLAY_ONLY_DEFAULTS:
        print(f"  own way   play_human.py: {note}")
    print()
    if not args.check:
        return 0

    if unresolved:
        print(
            f"\n  DEFAULT: {', '.join(unresolved)} resolve an unnamed fill or Q apart from "
            "generation.\n  Default the option to None and resolve it with "
            "search.resolve_rank_fill / qrank.tail_wants_default_q, or add the file to "
            "OWN_RESOLUTION with the reason."
        )
    if worker:
        print(
            f"\n  WORKER: {'; '.join(worker)}.\n  The board's arms have to play generation's "
            "agent: build each key the same way in rustworker, or name it in ALLOWED_DIFFERENT."
        )
    if play_drift:
        print(
            f"\n  PLAY: {'; '.join(play_drift)}.\n  The time match has to play the agent a "
            "person meets: build it as play_human does, with play_human's defaults."
        )
    if sm:
        print(
            f"\n  M-SM: {'; '.join(sm)}.\n  Each M-SM setting has to reach the read the same way in "
            "both seats: pass it in timematch.Match.agent and humanplay's sm={...}."
        )
    if shared:
        print(
            f"\n  SHARED: {'; '.join(shared)}.\n  Take the set-up from pokeuraou.agent_config and "
            "register --value / --q-model / --vpq-model with its add_model_args and --search / "
            "--sm-prior / --sm-root / --sm-pipe / --sm-trees / --sm-async-oracle with its "
            "add_search_args."
        )
    return 1 if (worker or unresolved or play_drift or sm or shared) else 0


if __name__ == "__main__":
    sys.exit(main())
