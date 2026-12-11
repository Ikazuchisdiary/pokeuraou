"""Writes the config of M-C generation's worker, `pokeuraou-engine selfplay-worker` (IKA-458).

`--pool regmc-matchupweb` has no own side: both seats are drawn from the pool's 65 teams
as a uniform pair of the 2,145 (mirrors included) with a coin for the seats, and each
game's selection is solved with the leaf where it starts. The bench is hidden in every game.

The games are played by the Rust worker (`rust/src/worker.rs`); `tools/generate_queue.py`
runs this once per run to turn the flags into the JSON every worker reads
(`pokeuraou.rustworker.build_config`). The Python loop that played them here was removed in
IKA-458 stage 3.7, with the flags only it played (a leaf loaded here, the uniform selection,
the deepening, depth 2, the bench drop, the recorded rankings).

    uv run python tools/selfplay.py --pool regmc-matchupweb --inference HOST:PORT --q-arm q \\
        --rank-leaf --rust-config worker-config.json

`--sm` (Milestone 2B-1) writes M-SM self-play's config instead: each move an M-SM read per side,
its menus and priors by the server's VPQ arm (`--vp-arm`), no Q and no rank fill, the budget
KataGo's playout cap (`rustworker.add_sm_flags`).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

# IKA-431: OpenBLAS commits a buffer per thread it may run when it loads. Set before numpy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokeuraou import qrank, rustworker
from pokeuraou.benchflags import add_bench_flags
from pokeuraou.damage import register_mega_stones
from pokeuraou.regulation import Regulation
from pokeuraou.search import (
    SHIPPED_RANK_FILL,
    parse_rank_fill,
    resolve_rank_fill,
)
from pokeuraou.selection_cache import (
    DEFAULT_EPSILON,
    DEFAULT_TEMPERATURE,
)
from pokeuraou.selfplay import MAX_TURNS, SEARCH_LIMIT, selfplay_dir


def add_pool_flags(ap: argparse.ArgumentParser) -> None:
    """The pool-against-pool path's own flags (IKA-81)."""
    ap.add_argument(
        "--pool",
        required=True,
        help="draw BOTH seats from this pool (a data/pool/<id>.json, e.g. regmc-matchupweb). "
        "The regulation is the pool's.",
    )
    ap.add_argument(
        "--selection-store",
        type=Path,
        default=None,
        help="the directory the pair solves are shared through, so a pair is solved once for "
        "the whole run rather than once per worker. Default: selection-solved/ beside --out, "
        "which is every worker's directory under tools/generate_queue.py.",
    )
    ap.add_argument(
        "--selection-content-store",
        type=Path,
        default=None,
        help="Phase F-3a: a root of content-keyed selection solves that outlives the pool "
        "(the leaf in its own subdirectory). Every pair it holds is copied into "
        "--selection-store before the config is written, so a changed pool solves only its "
        "new pairs; tools/generate_queue.py fills it back after the run. Default: none",
    )
    ap.add_argument(
        "--rank-fill",
        default=None,
        help="with --rank-leaf: how the leaf ranking fills its cells. The Rust worker plays "
        f"a q-nocover fill only. Default {SHIPPED_RANK_FILL} (IKA-338), by the default "
        "regulation's shipped Q (configs/shipped.json) "
        "unless --q-arm / --q-model names a Q.",
    )
    ap.add_argument(
        "--pairs-with",
        nargs="+",
        default=None,
        metavar="SPECIES",
        help="draw only the pairs with a team holding one of these species "
        "(IKA-444; as tools/pool_match.py). Default: every pair.",
    )
    ap.add_argument(
        "--pairs-no-mirror",
        action="store_true",
        help="leave out the pairs of a team with itself (IKA-444)",
    )
    ap.add_argument(
        "--pair-list",
        type=Path,
        default=None,
        metavar="MANIFEST",
        help="draw only the pairs of this manifest (tools/sample_pairs.py), for a pool too wide "
        "to presolve every pair. The pool's own pair list is replaced by it, so a record's "
        "pool.pair indexes the manifest; --pairs-with / --pairs-no-mirror narrow it further. "
        "Default: every pair.",
    )


def pool_pairs(
    pool: Any,
    species: list[str] | None,
    no_mirror: bool,
    error: Any,
    base: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int]] | None:
    """The pairs `--pairs-with` / `--pairs-no-mirror` leave of ``base`` (`--pair-list`; default
    every pair of the pool), or None for every pair of the pool."""
    if not species and not no_mirror:
        return None if base is None else list(base)
    pairs = list(pool.pairs if base is None else base)
    if species:
        unknown = [s for s in species if s not in pool.reg.species]
        if unknown:
            error(f"--pairs-with: not species ids of {pool.reg.meta.format_id}: {unknown}")
        holding = {t for t, team in enumerate(pool.teams)
                   if any(s.species in species for s in team.sets)}
        pairs = [(a, b) for a, b in pairs if a in holding or b in holding]
    if no_mirror:
        pairs = [(a, b) for a, b in pairs if a != b]
    if not pairs:
        error(f"--pairs-with {species}{' --pairs-no-mirror' if no_mirror else ''}: no pair left")
    return pairs


def _install_q(
    args: argparse.Namespace, reg: Regulation, ap: argparse.ArgumentParser
) -> dict[str, list[str]]:
    """The Q a q rank fill ranks by (IKA-274), installed and echoed; nothing otherwise.
    Returns what each record names it by (`qrank.record_fields`, IKA-340), empty without."""
    if qrank.is_q(args.rank_fill) and not args.rank_leaf:
        ap.error(f"--rank-fill {args.rank_fill} ranks the leaf-ranked menu: it needs --rank-leaf")
    from pokeuraou.encode import Encoder

    wanted = qrank.is_q(args.rank_fill)
    encoder = Encoder(reg) if wanted else None
    models = qrank.install_from_args(args, encoder, (args.rank_fill,), ap.error)
    if models:
        print(f"  Q: {', '.join(qrank.describe_installed(models))} "
              + (f"(the {args.q_arm} arm on {args.inference})" if args.q_arm else "(loaded here)"),
              file=sys.stderr)
    return qrank.record_fields(models)


def build_leaf(args: argparse.Namespace, reg: Regulation) -> tuple[Any, str]:
    """The inference server's leaf, and the label every record carries for it."""
    from pokeuraou.encode import Encoder
    from pokeuraou.inference import RemoteValue

    evaluate = RemoteValue(args.inference, args.inference_arm, Encoder(reg))
    # Asked of the server, not taken from this command line. A worker is told which arm to
    # use and never what that arm holds, and this label is stamped into every game it
    # records -- it is how a dataset says which model made it, months later.
    files = evaluate.describe()
    stem = re.sub(r"-s\d+$", "", Path(files[0]).stem) if files else args.inference_arm
    leaf_label = f"value:{stem}" if len(files) <= 1 else f"value:{stem}x{len(files)}"
    print(f"leaf = the {args.inference_arm} arm on {args.inference} = {leaf_label}",
          file=sys.stderr)
    return evaluate, leaf_label


def connect_vp(args: argparse.Namespace, reg: Regulation) -> Any:  # noqa: ANN401
    """M-SM self-play's VPQ arm on the server (`vpq.RemoteVP`), echoed."""
    from pokeuraou import vpq
    from pokeuraou.encode import Encoder

    vp = vpq.RemoteVP(args.inference, args.vp_arm, Encoder(reg))
    print(f"  VPQ: the {args.vp_arm} arm on {args.inference} = {vp.describe()} "
          f"(M-SM self-play, full {args.sm_full_sims} / fast {args.sm_fast_sims} simulations, "
          f"p_full {args.sm_p_full}"
          + ("" if args.sm_endgame_p_full is None else
             f", {args.sm_endgame_p_full} with {args.sm_endgame_max_alive} or fewer alive")
          + ")", file=sys.stderr)
    return vp


def seed_selection_content(
    pool: Any,  # noqa: ANN401 - pool.Pool
    store: Path,
    leaf_label: str,
    root: Path,
    pairs: Any,  # noqa: ANN401 - the (lo, hi) pairs the workers will meet
) -> int:
    """Phase F-3a: the index store the workers share, filled from the leaf's content store
    under ``root`` for ``pairs``, before any worker starts (Python's index writes do not hold
    the Rust workers' lock). The count written."""
    from pokeuraou.poolplay import SolvedSelections, content_store_for_leaf

    solver = SolvedSelections(
        pool.reg, pool.teams, None, store=Path(store), tag=f"{pool.sha256}|{leaf_label}",
        content_store=content_store_for_leaf(root, leaf_label), leaf_tag=leaf_label,
    )
    return solver.seed_index_from_content(pairs)


def write_config(args: argparse.Namespace, ap: argparse.ArgumentParser) -> None:
    """The Rust worker's config for these flags, written once."""
    from pokeuraou.pool import load_pool

    pool = load_pool(args.pool)
    reg = pool.reg
    register_mega_stones(reg)
    refused = rustworker.unsupported(args)
    if refused:
        ap.error(f"the Rust worker does not play {', '.join(refused)}")
    evaluate, leaf_label = build_leaf(args, reg)
    sm = rustworker.sm_on(args)
    q_record = {} if sm else _install_q(args, reg, ap)
    vp = connect_vp(args, reg) if sm else None
    listed = None
    pair_list = getattr(args, "pair_list", None)
    if pair_list is not None:
        from pokeuraou.pair_sample import PairManifestError, load_pairs_for_pool

        try:
            listed = load_pairs_for_pool(pair_list, pool)
        except PairManifestError as problem:
            ap.error(f"--pair-list: {problem}")
    pairs = pool_pairs(pool, args.pairs_with, args.pairs_no_mirror, ap.error, listed)
    print(pool.summary(), file=sys.stderr)
    if pairs is not None:
        narrowed = (f" (--pairs-with {args.pairs_with}"
                    f"{', no mirror' if args.pairs_no_mirror else ''})"
                    if args.pairs_with or args.pairs_no_mirror else "")
        listing = f" (--pair-list {pair_list.name}: {len(listed)})" if listed is not None else ""
        print(f"  pairs: {len(pairs)} of {pool.pair_count}{listing}{narrowed}", file=sys.stderr)
    print(
        f"pool vs pool / {reg.meta.format_id} / search {args.limit}x{args.limit} / "
        f"leaf {leaf_label} / selection solved "
        f"(eps={args.explore_epsilon}, T={args.explore_temperature}) / bench hidden / "
        + ("M-SM, menus and priors by the VPQ arm" if sm else f"leaf ranking, fill {args.rank_fill}"),
        file=sys.stderr,
    )
    out = args.out or selfplay_dir() / f"pool-{pool.id}-seed{args.seed}.jsonl"
    store = args.selection_store or out.parent / "selection-solved"
    content_root = getattr(args, "selection_content_store", None)
    if content_root is not None:
        seeded = seed_selection_content(
            pool, store, leaf_label, content_root, pairs if pairs is not None else pool.pairs
        )
        print(f"  selection content store {content_root}: {seeded} pair(s) seeded into {store}",
              file=sys.stderr)
    # Only a manifest shrinks the config's pool block; without one the call is as it was.
    listed_kwargs = {} if listed is None else {"pool_pairs": listed}
    rustworker.write_config(
        rustworker.build_config(
            args, pool, evaluate, leaf_label, q_record, pairs, store, vp=vp, **listed_kwargs
        ),
        args.rust_config,
    )
    print(f"  rust worker config -> {args.rust_config}", file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--limit", type=int, default=SEARCH_LIMIT)
    ap.add_argument(
        "--rank-leaf",
        action="store_true",
        help="order candidates by the leaf instead of by expected damage; the Rust worker "
        "plays the leaf ranking only, so this is required",
    )
    ap.add_argument("--max-turns", type=int, default=MAX_TURNS)
    ap.add_argument(
        "--inference",
        default=None,
        metavar="HOST:PORT",
        help="the inference server that scores the leaves (required)",
    )
    ap.add_argument(
        "--inference-arm",
        default="value",
        help="which named arm on the server to score with",
    )
    qrank.add_q_flags(ap)
    rustworker.add_sm_flags(ap)
    ap.add_argument(
        "--vp-arm",
        default=rustworker.SM_VP_ARM,
        help="with --sm: the VPQ arm on the server whose policy ranks and expands M-SM's menus "
        f"(default {rustworker.SM_VP_ARM})",
    )
    add_bench_flags(ap)
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where the games go; only places the default --selection-store",
    )
    ap.add_argument(
        "--explore-epsilon",
        type=float,
        default=DEFAULT_EPSILON,
        help="share of games drawn off the equilibrium, for coverage. 0 plays the "
        "equilibrium exactly and visits one selection pair per opponent, which starves "
        "the next solve of cells.",
    )
    ap.add_argument(
        "--explore-temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help="in win probability: how far down the EV-loss list the exploration share "
        "reaches. inf spreads it uniformly.",
    )
    add_pool_flags(ap)
    ap.add_argument(
        "--rust-config",
        type=Path,
        required=True,
        help="write the config `pokeuraou-engine selfplay-worker` reads for these flags "
        "(IKA-458 stage 3.7; tools/generate_queue.py does this once a run)",
    )
    args = ap.parse_args()
    # Named, or the pool path's shipped fill for a leaf-ranked menu (IKA-338).
    args.rank_fill = resolve_rank_fill(args.rank_fill, args.rank_leaf)
    try:
        parse_rank_fill(args.rank_fill)
    except ValueError as problem:
        ap.error(str(problem))
    write_config(args, ap)


if __name__ == "__main__":
    main()
