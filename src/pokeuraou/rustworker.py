"""IKA-458 stage 3.7: the generation and board workers are the port's executable
(`rust/src/worker.rs`, `rust/src/match_worker.rs`).

`pokeuraou-engine selfplay-worker` plays a queue's games itself: per game it prepares the game
(`prepGame`), solves a new pair's selection with the leaf, plays it (`playGame`), writes the
record and tells the queue. The Python loop that did this (`poolplay.generate_pool`,
`tools/pool_match.py`'s) was removed in stage 3.7. Python keeps what is the same for the whole
run and is decided by the flags: this module turns a tool's parsed flags into one JSON file
(`build_config`, `board_config`) -- the pool
in the shapes the record and the store write, the seed, the exploration, the store and its tag,
the static parts of `playGame`'s request and the record's fields that no game changes, in
`GameRecord.to_json`'s order -- and `command` names the executable that reads it.

Only the shape generation plays goes this way (the leaf and the Q on an inference server, the
solved selection with its store, the leaf ranking by a `q-nocover` fill, no deepening, depth 1,
every completion believed); `unsupported` and `board_unsupported` say what else the remaining
flags ask for, and the tool stops.

`--sm` (Milestone 2B-1, `add_sm_flags`) is generation's other shape: each move an M-SM read per
side in the worker (`playgame.rs`' `decide_sm`), the menus and the priors by a VPQ arm of the
server, no Q, the budget KataGo's playout cap, and a full search's turn recording each side's
root strategy, losses and value (`policyTarget`). Without it the config is the one before it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .chance import ChanceConfig
from .deepen import DEFAULT_DEEPEN
from .hidden import DEFAULT_BENCH_DROP
from .regulation import repo_root
from .selfplay import DEFAULT_EQ_SELECT

#: The executable's subcommand.
SUBCOMMAND = "selfplay-worker"


#: Milestone 2B-1: M-SM self-play's defaults (`playgame.rs`' `SmPlay`): simulations of a full and
#: of a fast search, a turn's chance of a full one (KataGo's playout cap randomization), the
#: descents of a batch, the vp prior's softmax temperature and the information sets' alignment.
SM_FULL_SIMS = 512
SM_FAST_SIMS = 64
SM_P_FULL = 0.25
SM_BATCH = 64
SM_VP_TEMP = 0.5
SM_IS_ALIGN = 4
#: The most Pokemon alive over both sides for a turn to take `--sm-endgame-p-full`.
SM_ENDGAME_MAX_ALIVE = 4
#: The VPQ arm the servers load `--vp-model` as.
SM_VP_ARM = "vpq"


def sm_on(args: Any) -> bool:  # noqa: ANN401 - tools/selfplay.py's namespace
    """Whether the flags ask for M-SM self-play (``--sm``)."""
    return bool(getattr(args, "sm", False))


def _endgame_p_full(text: str) -> float:
    """`--sm-endgame-p-full`'s value: a probability."""
    import argparse

    value = float(text)
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"{value} is not in [0, 1]")
    return value


def _endgame_max_alive(text: str) -> int:
    """`--sm-endgame-max-alive`'s value: a positive count."""
    import argparse

    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"{value} is not 1 or more")
    return value


def add_sm_flags(ap: Any) -> None:  # noqa: ANN401 - an argparse.ArgumentParser
    """M-SM self-play's flags (Milestone 2B-1), the same in `tools/selfplay.py` and
    `tools/generate_queue.py` (which hands them on, `sm_argv`)."""
    import argparse

    ap.add_argument(
        "--sm", action="store_true",
        help="M-SM self-play (Milestone 2B-1): each move an M-SM read per side, its menus and "
        "priors by the VPQ arm, its budget KataGo's playout cap (a full search with probability "
        "--sm-p-full, else a fast one); a full search's turn records each side's root strategy, "
        "losses and value (policyTarget). Without it generation is the depth-1 node, unchanged.",
    )
    ap.add_argument("--sm-full-sims", type=int, default=SM_FULL_SIMS,
                    help=f"simulations of a full search (default {SM_FULL_SIMS})")
    ap.add_argument("--sm-fast-sims", type=int, default=SM_FAST_SIMS,
                    help=f"simulations of a fast search (default {SM_FAST_SIMS})")
    ap.add_argument("--sm-p-full", type=float, default=SM_P_FULL,
                    help=f"a turn's chance of a full search (default {SM_P_FULL})")
    ap.add_argument("--sm-endgame-p-full", type=_endgame_p_full, default=None,
                    help="an endgame turn's chance of a full search instead of --sm-p-full: a turn "
                    "with --sm-endgame-max-alive or fewer unfainted Pokemon over both sides "
                    "(default: unset, every turn takes --sm-p-full)")
    ap.add_argument("--sm-endgame-max-alive", type=_endgame_max_alive, default=SM_ENDGAME_MAX_ALIVE,
                    help="the most Pokemon alive over both sides for --sm-endgame-p-full "
                    f"(default {SM_ENDGAME_MAX_ALIVE})")
    ap.add_argument("--sm-batch", type=int, default=SM_BATCH,
                    help=f"M-SM's descents per batch (default {SM_BATCH})")
    ap.add_argument("--sm-vp-temp", type=float, default=SM_VP_TEMP,
                    help=f"the vp prior's softmax temperature (default {SM_VP_TEMP})")
    ap.add_argument("--sm-is", choices=("on", "off"), default="off",
                    help="M-SM's information sets below a hidden root (default off)")
    ap.add_argument("--sm-is-align", type=int, default=SM_IS_ALIGN,
                    help=f"the information sets' isAlign (default {SM_IS_ALIGN})")
    ap.add_argument("--sm-record-policy", action=argparse.BooleanOptionalAction, default=True,
                    help="record a full search's policyTarget (default on)")


def sm_argv(args: Any) -> list[str]:  # noqa: ANN401
    """`add_sm_flags`' flags as a command line (empty without ``--sm``)."""
    if not sm_on(args):
        return []
    endgame = getattr(args, "sm_endgame_p_full", None)
    return [
        "--sm", "--sm-full-sims", str(args.sm_full_sims), "--sm-fast-sims", str(args.sm_fast_sims),
        "--sm-p-full", str(args.sm_p_full), "--sm-batch", str(args.sm_batch),
        "--sm-vp-temp", str(args.sm_vp_temp), "--sm-is", str(args.sm_is),
        "--sm-is-align", str(args.sm_is_align),
        "--sm-record-policy" if args.sm_record_policy else "--no-sm-record-policy",
        # Only when set: without it the command line is the one before the flag.
        *([] if endgame is None else
          ["--sm-endgame-p-full", str(endgame),
           "--sm-endgame-max-alive", str(args.sm_endgame_max_alive)]),
    ]


def sm_node_settings(args: Any, vp: Any) -> dict[str, Any]:  # noqa: ANN401
    """`playGame`'s ``node.sm`` for the flags: the playout cap's keys, `smStart`'s ``sm``
    (`engine_deepen.sm_settings`, the vp prior) and the VPQ arm's server without the keys of the
    run (`worker.rs` sets its address and block, and each game's ``key``)."""
    from .engine_deepen import sm_settings

    full, fast, batch = int(args.sm_full_sims), int(args.sm_fast_sims), int(args.sm_batch)
    p_full = float(args.sm_p_full)
    if not 1 <= fast <= full:
        raise SystemExit(f"--sm-fast-sims {fast} and --sm-full-sims {full}: want 1 <= fast <= full")
    if not 1 <= batch <= fast:
        raise SystemExit(f"--sm-batch {batch} and --sm-fast-sims {fast}: want 1 <= batch <= fast")
    if not 0.0 <= p_full <= 1.0:
        raise SystemExit(f"--sm-p-full {p_full} is not in [0, 1]")
    if args.sm_is not in ("on", "off"):
        raise SystemExit(f"--sm-is is on or off, not {args.sm_is!r}")
    out: dict[str, Any] = {
        "enabled": True, "fullSims": full, "fastSims": fast, "pFull": p_full,
        "recordPolicy": bool(args.sm_record_policy),
    }
    out.update(sm_settings(batch=int(args.sm_batch), prior="vp", vp_temp=float(args.sm_vp_temp),
                           info_set=args.sm_is == "on", isAlign=int(args.sm_is_align)))
    endgame = getattr(args, "sm_endgame_p_full", None)
    if endgame is not None:
        # Only when set, so a config (and its records' `sm`) without it is the one before it.
        max_alive = int(getattr(args, "sm_endgame_max_alive", SM_ENDGAME_MAX_ALIVE))
        if not 0.0 <= float(endgame) <= 1.0:
            raise SystemExit(f"--sm-endgame-p-full {endgame} is not in [0, 1]")
        if max_alive < 1:
            raise SystemExit(f"--sm-endgame-max-alive {max_alive} is not 1 or more")
        out["endgamePFull"] = float(endgame)
        out["endgameMaxAlive"] = max_alive
    out["vpServer"] = {"model": vp.model, "bytes": int(vp.buffer_bytes)}
    out["vpProperties"] = bool(vp.properties)
    return out


def sm_record(settings: dict[str, Any], vp: Any) -> dict[str, Any]:  # noqa: ANN401
    """What every record of an M-SM run says of its search: the settings without the server,
    and the VPQ arm's files."""
    out = {k: v for k, v in settings.items() if k not in ("vpServer", "enabled")}
    out["vpModel"] = [Path(f).stem for f in vp.describe()]
    return out


def sm_agent_node(vp: Any, limit: int, leaf: Any, settings: dict[str, Any]) -> dict[str, Any]:  # noqa: ANN401
    """`agent_node` for M-SM self-play: the root menus ranked by the VPQ arm (no Q server), the
    same budget and leaf, and ``sm``."""
    from .encode import rules_of

    menus = {
        "widths": [int(limit), int(limit)],
        "properties": bool(vp.properties),
        "megaFromSlots": bool(vp.encoder.rules.mega_from_slots),
    }
    node = static_node(menus, leaf, leaf.encoder, rules_of(leaf), ChanceConfig.matrix())
    node["sm"] = settings
    return node


def unsupported(args: Any) -> list[str]:  # noqa: ANN401 - tools/selfplay.py's namespace
    """What the flags ask for that the Rust worker does not play, as the flags' words."""
    from .qrank import is_q
    from .search import rank_fill_covers

    out = []
    if args.inference is None:
        out.append("a leaf not on an inference server (--inference)")
    if sm_on(args):
        # M-SM self-play ranks its menus by the VPQ arm: no rank fill, no Q.
        return out
    if not args.rank_leaf:
        out.append("the damage ranking (no --rank-leaf)")
    elif not is_q(args.rank_fill) or rank_fill_covers(args.rank_fill):
        out.append(f"--rank-fill {args.rank_fill} (only a q-nocover fill)")
    return out


def _record_template(
    leaf_label: str, rank_fill: str, limit: int, q_record: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> list[list[Any]]:
    """The record's keys in `GameRecord.to_json`'s order, with the values no game changes.

    The record the removed Python loop (`generate_pool` over `play_game`) made for the shape this
    worker plays, with placeholders for the per-game fields (`worker.rs`'s `PER_GAME`).
    """
    from .selfplay import GameRecord

    record = GameRecord(own_team=[], foe_team=[], foe_archetype="pool")
    record.information = "hidden-bench"
    record.ranking = "leaf"
    record.rank_view = ["heaviest", "heaviest"]
    record.rank_fill = [rank_fill, rank_fill]
    record.bench_drop = [DEFAULT_BENCH_DROP, DEFAULT_BENCH_DROP]
    record.deepen = [DEFAULT_DEEPEN, DEFAULT_DEEPEN]
    record.knockouts = [False, False]
    record.rust_binary = [None, None]
    record.ally_targets = ["off", "off"]
    record.force_mega = [None, None]
    record.hold_baton = [None, None]
    record.baton_hold = [None, None]
    record.depth = [1, 1]
    record.solve_restricted = [False, False]
    record.eq_select = [DEFAULT_EQ_SELECT, DEFAULT_EQ_SELECT]
    record.selection_source = "solved"
    record.leads = [[], []]
    record.final_position = {}
    record.end_reason = "wipeout"
    payload = record.to_json(objective=leaf_label, search_limit=limit)
    payload["pool"] = {}
    payload.update(q_record)
    # Milestone 2B-1: M-SM self-play's settings (`sm`), only in its records.
    payload.update(extra or {})
    payload["gameIndex"] = 0
    return [[key, value] for key, value in payload.items()]


#: The keys of `agent_node` the board worker fills per arm itself (its servers, blocks and widths).
BOARD_FILLS = ("server", "qServer", "widths")


def agent_node(model: Any, limit: int, leaf: Any) -> dict[str, Any]:  # noqa: ANN401
    """The agent of a move node, the same for generation and every board arm: `playGame`'s static
    `node` for this Q, width and leaf (its menus, its budget, its leaf's rules).

    Generation (`build_config`) and the board (`board_config`) build their agents here and
    nowhere else; `tools/agent_drift.py --check` holds them to it."""
    from .encode import rules_of
    from .rootmenus import static_request

    return static_node(static_request(model, (limit, limit), "qServer"), leaf, leaf.encoder,
                       rules_of(leaf), ChanceConfig.matrix())


def static_node(menus: dict[str, Any], leaf: Any, encoder: Any, rules: Any, budget: Any) -> dict[str, Any]:  # noqa: ANN401
    """`playGame`'s ``node``: the menus' static request (`rootmenus.static_request`), the matrix
    budget, the leaf's server and the encoder's columns the node patches. The same for every
    position of a game. (IKA-463 moved it here from `playgame.py`, which went with `play_game`.)"""
    from .encode import HP_SCALE
    from .engine_client import dump_budget

    mon_k = {name: k for k, name in enumerate(encoder.mon_names)}
    side_k = {name: k for k, name in enumerate(encoder.side_names)}
    node = dict(menus)
    node["budget"] = dump_budget(budget)
    node["server"] = {
        "address": leaf.address,
        "model": leaf.model,
        "shm": leaf._block.name,  # noqa: SLF001 - the leaf's own block, idle while the port asks
        "bytes": int(leaf._block.size),  # noqa: SLF001
        "batch": int(leaf.batch_size),
    }
    node["netScoresEnds"] = bool(leaf.encoder.rules.net_scores_ends)
    node["patch"] = {
        "can_mega": mon_k["can_mega"],
        "maxhp_scaled": mon_k["maxhp_scaled"],
        "hp_fraction": mon_k["hp_fraction"],
        "fainted": mon_k["fainted"],
        "mega_used": side_k["mega_used"],
        "mega_available": side_k["mega_available"],
        "alive_fraction": side_k["alive_fraction"],
        "team_hp_fraction": side_k["team_hp_fraction"],
        "hp_scale": float(HP_SCALE),
    }
    if rules.mega_from_slots:
        node["encoding"] = rules.to_request()
    return node


def exact_budget() -> dict[str, Any]:
    """The budget of the exact resolution that advances a game (both workers)."""
    from .engine_client import dump_budget

    return dump_budget(ChanceConfig.exact())


def max_turns(args: Any) -> int:  # noqa: ANN401
    """The turn cap (both workers)."""
    from .selfplay import MAX_TURNS

    return int(getattr(args, "max_turns", MAX_TURNS))


def selection_notes() -> list[str]:
    """The selection solve's notes (both workers)."""
    from .selection import NOTES

    return list(NOTES)


def build_config(  # noqa: PLR0913 - the run's settings
    args: Any,  # noqa: ANN401 - tools/selfplay.py's namespace
    pool: Any,  # noqa: ANN401 - pool.Pool
    evaluate: Any,  # noqa: ANN401 - inference.RemoteValue
    leaf_label: str,
    q_record: dict[str, Any],
    pairs: list[tuple[int, int]] | None,
    store: Path,
    vp: Any = None,  # noqa: ANN401 - vpq.RemoteVP, M-SM self-play's (``--sm``)
    pool_pairs: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """The worker's config for these flags (`unsupported` empty), with the leaf and the Q this
    process connected to; their blocks' names are the worker's own (`worker.rs` writes them).
    With ``--sm`` (Milestone 2B-1) the node is M-SM self-play's (`sm_agent_node`): its menus and
    priors by the VPQ arm ``vp``, no Q (``q`` null).

    ``pool_pairs`` replaces the pool block's pair list, which is every ``n(n+1)/2`` pair of the
    pool by default -- millions for a wide pool (``--pair-list``, `pair_sample`). A record's
    ``pool.pair`` is then an index into this list, not into ``pool.pairs``; ``pairs`` (the
    games' own subset) must lie inside it."""
    from . import qrank
    from .beliefnode import _stack_leaf
    from .encode import rules_of
    from .inference import BUFFER_BYTES
    from .qrank import Q_BUFFER_BYTES
    from .selection_cache import set_to_json
    from .selfplay import _HiddenBench, _self_switch_request, _set_json

    reg = pool.reg
    rules = rules_of(evaluate)
    leaf = _stack_leaf(getattr(evaluate, "__self__", evaluate), rules)
    sm = sm_on(args)
    model = None if sm else qrank.installed(qrank.q_name(args.rank_fill))
    if sm and (leaf is None or vp is None):
        raise SystemExit(
            "M-SM self-play plays the leaf and the VPQ arm of an inference server (--inference, --vp-arm)"
        )
    if not sm and (leaf is None or type(model) is not qrank.RemoteQ):
        raise SystemExit(
            "the Rust worker plays the leaf and the Q of an inference server (--inference, --q-arm)"
        )
    ready = _self_switch_request((evaluate, evaluate), _HiddenBench((), [], None, [None, None], 0))
    if ready is None:
        raise SystemExit("the Rust worker needs the leaf of an inference server")
    context = ready[0]
    if sm:
        settings = sm_node_settings(args, vp)
        node = sm_agent_node(vp, args.limit, leaf, settings)
        template = _record_template(leaf_label, "vp", args.limit, q_record,
                                    {"sm": sm_record(settings, vp)})
    else:
        node = agent_node(model, args.limit, leaf)
        template = _record_template(leaf_label, args.rank_fill, args.limit, q_record)

    def sheet(s: Any) -> dict[str, Any]:  # noqa: ANN401
        return {"species": s.species, "ability": s.ability, "item": s.item, "nature": s.nature,
                "sp": dict(s.sp), "moves": list(s.moves)}

    return {
        "regulation": str(repo_root() / "configs" / "regulations" / f"{reg.meta.format_id}.json"),
        "seed": int(args.seed),
        "maxTurns": max_turns(args),
        "epsilon": float(args.explore_epsilon),
        "temperature": float(args.explore_temperature),
        "store": str(Path(store).resolve()),
        "tag": f"{pool.sha256}|{leaf_label}",
        "model": leaf_label,
        "notes": selection_notes(),
        "pool": {
            "id": pool.id,
            "sha256": pool.sha256,
            "teams": [
                {
                    "id": team.id,
                    "name": team.name,
                    "sets": [sheet(s) for s in team.sets],
                    "recordSets": [_set_json(reg, s) for s in team.sets],
                    "bookSets": [set_to_json(s) for s in team.sets],
                }
                for team in pool.teams
            ],
            "pairs": [[a, b] for a, b in (pool.pairs if pool_pairs is None else pool_pairs)],
        },
        "pairs": None if pairs is None else [[a, b] for a, b in pairs],
        "value": {"model": leaf.model, "bytes": int(BUFFER_BYTES)},
        "q": None if model is None else {"model": model.model, "bytes": int(Q_BUFFER_BYTES)},
        "context": context,
        "node": node,
        "exactBudget": exact_budget(),
        "record": template,
    }


#: The board's worker (`rust/src/match_worker.rs`).
BOARD_SUBCOMMAND = "pool-match-worker"

#: `--aivat`'s sampled paths a turn for the chance term (`rust/src/aivat.rs`): the MC term's
#: variance is about the exact term's plus Var(V) / K, so 8 keeps about 7/8 of its gain.
AIVAT_SAMPLES = 8


def board_unsupported(args: Any) -> list[str]:  # noqa: ANN401 - tools/pool_match.py's namespace
    """What a board's flags ask for that the Rust worker does not play, as the flags' words."""
    from .qrank import is_q
    from .search import rank_fill_covers

    out = []
    if args.inference is None:
        out.append("a leaf not on an inference server (--inference)")
    for prefix, flag in (("", "--"), ("baseline_", "--baseline-")):
        fill = getattr(args, prefix + "rank_fill")
        if not getattr(args, prefix + "rank_leaf"):
            out.append(f"the damage ranking (no {flag}rank-leaf)")
        elif not is_q(fill) or rank_fill_covers(fill):
            out.append(f"{flag}rank-fill {fill} (only a q-nocover fill)")
    return out


def _board_template(  # noqa: PLR0913 - one seat's record
    which: int, arms: tuple[Any, Any], arm_label: str, pool: Any,  # noqa: ANN401
    args: Any, q_record: dict[str, Any],  # noqa: ANN401
) -> list[list[Any]]:
    """The record `tools/pool_match.py` wrote for a game with the tested arm at side ``which``, in
    `write_game`'s order, with placeholders for the per-game fields (`match_worker.rs`'s `PER_GAME`)."""
    from .payoff import HP_SHARE
    from .poolplay import SOLVED
    from .provenance import provenance
    from .selfplay import GameRecord, _fingerprint

    side_arms = (arms[0], arms[1]) if which == 0 else (arms[1], arms[0])
    record = GameRecord(own_team=[], foe_team=[], foe_archetype="pool")
    record.information = "hidden-bench"
    record.ranking = "leaf"
    record.rank_view = ["heaviest", "heaviest"]
    record.rank_fill = [arm.rank_fill for arm in side_arms]
    record.bench_drop = [DEFAULT_BENCH_DROP, DEFAULT_BENCH_DROP]
    record.deepen = [DEFAULT_DEEPEN, DEFAULT_DEEPEN]
    record.rust_binary = [None if arm.rust_binary is None else _fingerprint(arm.rust_binary)
                          for arm in side_arms]
    record.eq_select = [DEFAULT_EQ_SELECT, DEFAULT_EQ_SELECT]
    sources = tuple(arm.selection for arm in side_arms)
    record.selection_source = sources[0] if sources[0] == sources[1] else "mixed"
    record.leads = [[], []]
    record.final_position = {}
    record.end_reason = "wipeout"
    leaves = tuple(arm.name for arm in side_arms)
    limits = tuple(arm.limit for arm in side_arms)
    payload = record.to_json(
        objective=leaves[0] if leaves[0] == HP_SHARE.name else f"value:{leaves[0]}",
        search_limit=limits,
    )
    payload["provenance"] = provenance(
        "pool-match",
        seat=f"{arm_label} = side {which}",
        leaves=leaves,
        limits=limits,
        rankings=("leaf", "leaf"),
        rank_fills=tuple(arm.rank_fill for arm in side_arms),
        bench_drops=(DEFAULT_BENCH_DROP, DEFAULT_BENCH_DROP),
        deepens=(DEFAULT_DEEPEN, DEFAULT_DEEPEN),
        depths=(1, 1),
        solvers=("full", "full"),
        books=sources,
        information=("hidden-bench", "hidden-bench"),
        beliefs=tuple("uniform" if arm.solver is None else SOLVED for arm in side_arms),
    )
    payload.update({
        "gameIndex": 0,
        "seatIndex": which,
        "pool": {"id": pool.id, "sha256": pool.sha256, "pair": 0, "teams": [], "mirror": False,
                 "picks": [], "epsilon": args.explore_epsilon, "temperature": args.explore_temperature},
        **q_record,
    })
    return [[key, value] for key, value in payload.items()]


def board_config(  # noqa: PLR0913 - the board's settings
    args: Any,  # noqa: ANN401 - tools/pool_match.py's namespace
    pool: Any,  # noqa: ANN401 - pool.Pool
    arms: tuple[Any, Any],  # noqa: ANN401 - poolplay.PoolArm, tested then other
    arm_label: str,
    q_record: dict[str, Any],
    pairs: list[tuple[int, int]] | None,
) -> dict[str, Any]:
    """The board worker's config for these flags (`board_unsupported` empty), with the leaves and
    the Qs this process connected to; their blocks and addresses are the worker's own."""
    from . import qrank
    from .beliefnode import _stack_leaf
    from .encode import rules_of
    from .selection_cache import set_to_json
    from .selfplay import _HiddenBench, _self_switch_request, _set_json

    reg = pool.reg
    ready = _self_switch_request(
        (arms[0].evaluate, arms[1].evaluate), _HiddenBench((), [], None, [None, None], 0)
    )
    if ready is None:
        raise SystemExit("the Rust worker plays the leaves of an inference server")
    context, owners = ready
    servers = []
    for server, owner in zip(context["servers"], owners, strict=True):
        servers.append({**server, "role": "inference" if owner.address == args.inference
                        else "baseline-inference"})
    qs: list[Any] = []
    arm_configs = []
    for k, arm in enumerate(arms):
        leaf = _stack_leaf(getattr(arm.evaluate, "__self__", arm.evaluate), rules_of(arm.evaluate))
        model = qrank.installed(qrank.q_name(arm.rank_fill))
        if leaf is None or type(model) is not qrank.RemoteQ:
            raise SystemExit("the Rust worker plays the leaves and the Qs of an inference server")
        if not any(model is seen for seen in qs):
            qs.append(model)
        node = agent_node(model, arm.limit, leaf)
        for key in BOARD_FILLS:
            node.pop(key)
        solver = arm.solver
        arm_configs.append({
            "name": arm.name,
            "leaf": context["leaf"][k],
            "q": next(i for i, seen in enumerate(qs) if seen is model),
            "limit": int(arm.limit),
            "store": None if solver is None else str(Path(solver.store).resolve()),
            "tag": None if solver is None else solver.tag,
            "model": None if solver is None else solver.model,
            "binary": None if arm.rust_binary is None else str(Path(arm.rust_binary).resolve()),
            "node": node,
        })

    def sheet(s: Any) -> dict[str, Any]:  # noqa: ANN401
        return {"species": s.species, "ability": s.ability, "item": s.item, "nature": s.nature,
                "sp": dict(s.sp), "moves": list(s.moves)}

    config = {
        "mode": "board",
        "regulation": str(repo_root() / "configs" / "regulations" / f"{reg.meta.format_id}.json"),
        "seed": int(args.seed),
        "maxTurns": max_turns(args),
        "epsilon": float(args.explore_epsilon),
        "temperature": float(args.explore_temperature),
        "notes": selection_notes(),
        "label": arm_label,
        "pool": {
            "id": pool.id,
            "sha256": pool.sha256,
            "teams": [
                {
                    "id": team.id,
                    "name": team.name,
                    "sets": [sheet(s) for s in team.sets],
                    "recordSets": [_set_json(reg, s) for s in team.sets],
                    "bookSets": [set_to_json(s) for s in team.sets],
                }
                for team in pool.teams
            ],
            "pairs": [[a, b] for a, b in pool.pairs],
        },
        "pairs": None if pairs is None else [[a, b] for a, b in pairs],
        "servers": servers,
        "qServers": [{"model": q.model, "bytes": int(q.buffer_bytes)} for q in qs],
        "arms": arm_configs,
        "exactBudget": exact_budget(),
        "records": [_board_template(which, arms, arm_label, pool, args, q_record) for which in (0, 1)],
    }
    if getattr(args, "keyed_rng", False):
        # Only when asked: a config without the key is byte for byte the one before it, so a
        # run resumed across this change is not refused.
        config["keyedRng"] = True
    if getattr(args, "aivat", False):
        # Phase 2-B, only when asked (a config without it is the one before it): the chance
        # term's reference is the other arm's leaf (the worker's default) on a block of its own,
        # and each record ends with its game's terms (`match_worker.rs`'s `PER_GAME_OPTIONAL`),
        # after `provenance`, where `sprt.aivat_of_line` reads them.
        config["aivat"] = {
            "samples": int(getattr(args, "aivat_samples", None) or AIVAT_SAMPLES),
            "chance": getattr(args, "aivat_chance", None) or "mc",
        }
        for template in config["records"]:
            template.append(["aivat", None])
    return config


def board_command(config: Path, inference: str, games_out: Path, summary: Path, *,
                  baseline_inference: str | None = None, queue: str | None = None,
                  first_index: int = 0, indices: int = 0, compact: bool = False) -> list[str]:
    """The board worker's command line: the queue's indices, or ``indices`` from ``first_index``.
    ``compact`` drops each decision's position from the records (`match_queue.py --compact`)."""
    from .engine_client import binary_path, require_current_binary

    require_current_binary()
    tail = (["--queue", queue] if queue
            else ["--first-index", str(first_index), "--indices", str(indices)])
    return [str(binary_path()), BOARD_SUBCOMMAND, "--config", str(config), "--inference", inference,
            *(["--baseline-inference", baseline_inference] if baseline_inference else []),
            "--games-out", str(games_out), "--out", str(summary), *tail,
            *(["--compact"] if compact else [])]


def write_config(config: dict[str, Any], path: Path) -> None:
    """Bytes, so the file is LF on Windows too."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(config, ensure_ascii=False) + "\n").encode("utf-8"))


def command(config: Path, inference: str, out: Path, *, queue: str | None = None,
            first_game: int = 0, games: int = 0) -> list[str]:
    """The worker's command line: the queue's games, or ``games`` from ``first_game``."""
    from .engine_client import binary_path, require_current_binary

    require_current_binary()
    tail = ["--queue", queue] if queue else ["--first-game", str(first_game), "--games", str(games)]
    return [str(binary_path()), SUBCOMMAND, "--config", str(config), "--inference", inference,
            "--out", str(out), *tail]
