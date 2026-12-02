"""The VPQ's policy targets from M-SM self-play records (Milestone 2B-2).

M-SM self-play (`selfplay-worker --sm`, Milestone 2B-1) writes on every full search's move
decision (``fullSearch`` true) a ``policyTarget``: each side's root menu (``choices``), the
equilibrium strategy it played, each action's loss against that equilibrium (``regret``,
>= 0, 0 on the support) and the side's value. This reads those decisions into the arrays
`tools/train_vpq.py --policy-data` trains the policy branch on, in place of `q_teach.py`'s
shards and their HiGHS solves: the search already solved the game it played.

Per view (one full-search decision):

* the decision's position, encoded by `Encoder.encode_positions` (the 8 arrays of
  `qhead.POSITION_ARRAYS`, the trunk's input);
* each side's menu as `qhead.encode_actions` codes ((n, 2, 7), the actions the menu's choice
  texts name among `actions.side_actions`), and with ``--properties`` each action's 34
  features from the port (`qhead.port_features`, zeros where the port refuses the position:
  `qrank._pool_arrays`' rule, which is what a served VPQ reads at inference);
* ``x``, ``y`` (side 0's and side 1's strategies), ``r0``, ``r1`` (their regrets), ``v0``,
  ``v1`` (each side's own value), ``shared`` (one read of side 0 answered both sides);
* ``game_id``: the game's number in the order the files are read (directories in the order
  given, each one's ``*.jsonl`` sorted, lines in order, finished games only), so a split by
  it keeps every view of a game on one side.

The arrays are flat over views (``acts0`` is every view's side-0 menu, ``n0`` how many rows
each view takes); ``encoding_revision``, ``vocab_fingerprint`` and ``properties`` say what
they were encoded with, and `train_vpq.py` refuses a file that does not match its encoder.

    uv run --group learn python tools/encode_sm_policy.py --dir data/selfplay-sm0 \\
        --out data/selfplay-sm0-policy.npz
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokeuraou.actions import side_actions
from pokeuraou.atomicfile import write_bytes_atomic
from pokeuraou.encode import ENCODING_REVISION, Encoder
from pokeuraou.position import Position
from pokeuraou.qhead import FEATURE_WIDTH, POSITION_ARRAYS, encode_actions, port_features
from pokeuraou.regulation import load_regulation

#: Positions per `encode_positions` call.
CHUNK = 1024


def sources(dirs: list[Path], files: list[Path]) -> list[Path]:
    """The JSONL files in reading order: each directory's sorted, then the files as given."""
    out: list[Path] = []
    for directory in dirs:
        found = sorted(directory.glob("*.jsonl"))
        if not found:
            raise SystemExit(f"no games in {directory}")
        out += found
    return out + list(files)


def finished_games(paths: list[Path]) -> Iterator[dict[str, Any]]:
    """Every finished game of `paths`, in order (`encode_dataset.py`'s reading rules: blank
    lines and a partial line skipped, a game without an outcome not counted)."""
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a run still in flight can leave a partial last line
                if record.get("outcome") is None:
                    continue
                yield record


def menu_actions(
    reg: Any, pos: Position, side: int, choices: list[str], where: str, *, full_legal: bool = False
) -> tuple[list[Any], int]:  # noqa: ANN401
    """The legal actions `choices` names, in its order (the menu the search played), plus all
    remaining legal actions when `full_legal` is set (as softmax negatives)."""
    legal_list = side_actions(reg, pos, side)
    legal = {a.to_choice(): a for a in legal_list}
    missing = [c for c in choices if c not in legal]
    if missing:
        raise SystemExit(f"{where}: side {side}'s menu names actions that are not legal: {missing}")
    menu = [legal[c] for c in choices]
    n_searched = len(menu)
    if full_legal:
        seen = set(choices)
        for a in legal_list:
            if a.to_choice() not in seen:
                menu.append(a)
    return menu, n_searched


def encode(args: argparse.Namespace) -> dict[str, Any]:  # noqa: C901, PLR0915
    from pokeuraou.damage import register_mega_stones

    started = time.perf_counter()
    reg = load_regulation(args.regulation)
    register_mega_stones(reg)
    encoder = Encoder(reg)
    paths = sources(args.dir or [], args.jsonl or [])

    acts: list[list[np.ndarray]] = [[], []]
    feats: list[list[np.ndarray]] = [[], []]
    strategy: list[list[np.ndarray]] = [[], []]
    regret: list[list[np.ndarray]] = [[], []]
    value: list[list[float]] = [[], []]
    counts: list[list[int]] = [[], []]
    shared: list[bool] = []
    game_ids: list[int] = []
    turns: list[int] = []
    pending: list[Position] = []
    chunks: list[Any] = []
    games = full_moves = refused = 0

    def flush() -> None:
        nonlocal pending
        if pending:
            chunks.append(encoder.encode_positions(pending))
            pending = []

    for game_id, record in enumerate(finished_games(paths)):
        if args.limit and len(game_ids) >= args.limit:
            break
        games += 1
        for decision in record["decisions"]:
            if args.limit and len(game_ids) >= args.limit:
                break
            if decision.get("kind") != "move" or not decision.get("fullSearch", False):
                continue
            full_moves += 1
            target = decision.get("policyTarget")
            if target is None:
                continue  # a full search recorded without targets (--no-sm-record-policy)
            where = f"game {record.get('gameIndex', game_id)} turn {decision['turn']}"
            pos = Position.from_json(decision["position"])
            menus = []
            for side in (0, 1):
                one = target[f"side{side}"]
                menu, n_searched = menu_actions(
                    reg, pos, side, list(one["choices"]), where, full_legal=bool(args.full_legal)
                )
                x = np.asarray(one["strategy"], dtype=np.float64)
                r = np.asarray(one["regret"], dtype=np.float64)
                if x.shape != (n_searched,) or r.shape != (n_searched,):
                    raise SystemExit(f"{where}: side {side}'s strategy / regret do not match its menu")
                extra = len(menu) - n_searched
                if extra > 0:
                    x = np.concatenate([x, np.zeros(extra, dtype=np.float64)])
                    r = np.concatenate([r, np.full(extra, float(args.unsearched_regret), dtype=np.float64)])
                menus.append(menu)
                acts[side].append(encode_actions(encoder.vocab, pos, side, menu).astype(np.int16))
                strategy[side].append(x)
                regret[side].append(r)
                value[side].append(float(one["value"]))
                counts[side].append(len(menu))
            if args.properties:
                got = port_features(reg, pos, (menus[0], menus[1]))
                if got is None:
                    # As `qrank._pool_arrays`: a position the port refuses has zero features.
                    refused += 1
                    got = (
                        np.zeros((len(menus[0]), FEATURE_WIDTH), np.float32),
                        np.zeros((len(menus[1]), FEATURE_WIDTH), np.float32),
                    )
                for side in (0, 1):
                    feats[side].append(np.ascontiguousarray(got[side], dtype=np.float32))
            shared.append(bool(target.get("shared", False)))
            game_ids.append(game_id)
            turns.append(int(decision["turn"]))
            pending.append(pos)
            if len(pending) >= CHUNK:
                flush()
    flush()

    n = len(game_ids)
    if n == 0:
        raise SystemExit(
            f"no full-search decision with a policyTarget in {len(paths)} file(s), {games} games"
        )
    arrays: dict[str, Any] = {
        name: np.concatenate([getattr(c, name) for c in chunks]) for name in POSITION_ARRAYS
    }
    unknown: dict[str, int] = {}
    for c in chunks:
        for k, v in c.unknown_volatiles.items():
            unknown[k] = unknown.get(k, 0) + int(v)
    for side, (xs_name, rs_name) in enumerate((("x", "r0"), ("y", "r1"))):
        arrays[f"acts{side}"] = np.concatenate(acts[side])
        arrays[xs_name] = np.concatenate(strategy[side])
        arrays[rs_name] = np.concatenate(regret[side])
        arrays[f"n{side}"] = np.asarray(counts[side], dtype=np.int32)
        arrays[f"v{side}"] = np.asarray(value[side], dtype=np.float64)
        if args.properties:
            arrays[f"feats{side}"] = np.concatenate(feats[side])
    arrays["shared"] = np.asarray(shared, dtype=bool)
    arrays["game_id"] = np.asarray(game_ids, dtype=np.int64)
    arrays["turn"] = np.asarray(turns, dtype=np.int16)
    arrays["encoding_revision"] = np.asarray(ENCODING_REVISION, dtype=np.int64)
    arrays["vocab_fingerprint"] = np.asarray(encoder.vocab.fingerprint())
    arrays["properties"] = np.asarray(bool(args.properties))
    meta = {
        "format_id": encoder.vocab.format_id,
        "sources": [[str(p), p.stat().st_size] for p in paths],
        "games": games,
        "fullSearchMoves": full_moves,
        "views": n,
        "shared": int(np.sum(shared)),
        "featuresRefused": refused,
        "unknown_volatiles": unknown,
        "limit": args.limit,
        "fullLegal": bool(args.full_legal),
        "unsearchedRegret": float(args.unsearched_regret) if args.full_legal else None,
    }
    arrays["meta_json"] = np.asarray(json.dumps(meta))
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_bytes_atomic(args.out, buffer.getvalue())
    seconds = time.perf_counter() - started
    n0, n1 = arrays["n0"], arrays["n1"]
    print(
        f"{games:,} games read, {n:,} full-search views ({full_moves:,} full-search moves); "
        f"shared {meta['shared']:,}, not shared {n - meta['shared']:,}; mean actions "
        f"side 0 {n0.mean():.1f}, side 1 {n1.mean():.1f}"
        + (f"; features refused {refused}" if args.properties else "; no features")
        + f"; {seconds:.1f} s -> {args.out}",
        flush=True,
    )
    return meta | {"seconds": seconds}


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, nargs="+", default=None, help="directories of self-play JSONL")
    ap.add_argument("--jsonl", type=Path, nargs="+", default=None, help="JSONL files (after --dir's)")
    ap.add_argument("--out", type=Path, required=True, help="the .npz to write")
    ap.add_argument("--regulation", default="gen9championsvgc2026regmc")
    ap.add_argument(
        "--properties",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="each action's 34 port features (qfeatures), as a VPQ with properties reads them",
    )
    ap.add_argument(
        "--full-legal",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="append unsearched legal actions as zero-strategy negatives so the policy head "
        "learns to rank across the full legal pool, not only the truncated root menu",
    )
    ap.add_argument(
        "--unsearched-regret",
        type=float,
        default=1.0,
        help="regret assigned to appended unsearched legal actions under --full-legal (default 1.0)",
    )
    ap.add_argument("--limit", type=int, default=0, help="views at most (0: all)")
    args = ap.parse_args(argv)
    if not args.dir and not args.jsonl:
        ap.error("give --dir or --jsonl")
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    return encode(parse(argv))


if __name__ == "__main__":
    main()
