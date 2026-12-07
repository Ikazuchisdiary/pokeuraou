"""A VPQ's value rows and policy views from one read of the self-play records (Phase D-1).

`tools/encode_dataset.py` (the value rows, in the port) and `tools/encode_sm_policy.py` (the
M-SM policy views, in Python, one position at a time through the node) each read every record.
Here one `pokeuraou-engine encode-games --policy-out` run reads them once, over ``--jobs``
threads, and writes both:

* the value dataset, the arrays `encode_dataset.py` writes from the same files (its
  `read_rust_files`; `save_dataset`'s `.npz`). With one ``--dir`` and no ``--out-value`` it is
  that directory's cached shard (``<dir>-encoded.npz``, the meta `encode_dataset.py` checks), so
  a later `encode_dataset.py --dir <dir>` reads it as current;
* the policy views, the arrays `encode_sm_policy.py` writes from the same files and flags, as a
  `pokeuraou.policy_file` (``.vpqp``: uncompressed, memory-mapped by `tools/train_vpq.py
  --policy-data`), with each view's row in the value dataset (``value_row``).

The files are read in `encode_sm_policy.py`'s order (each directory's ``*.jsonl`` sorted, then
``--jsonl``); a game's number is its place among the finished games, in both outputs.

    uv run --group learn python tools/encode_vpq.py --dir data/selfplay-md2/part1 \\
        --out-policy data/selfplay-md2-part1.vpqp --regulation gen9championsvgc2026regmd \\
        --full-legal --jobs 16
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import encode_dataset  # noqa: E402
from encode_sm_policy import sources  # noqa: E402

from pokeuraou import policy_file  # noqa: E402
from pokeuraou.encode import ENCODING_REVISION  # noqa: E402
from pokeuraou.value import save_dataset  # noqa: E402


def _first_format(paths: list[Path]) -> str | None:
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("outcome") is not None:
                    decisions = record.get("decisions") or []
                    if decisions:
                        return decisions[0]["position"]["format"]
    return None


def encode(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    dirs: list[Path] = args.dir or []
    shard = len(dirs) == 1 and not args.jsonl and args.out_value is None
    if shard:
        directory = dirs[0]
        shard_sources = encode_dataset.sources_of(directory)
        paths = [directory / name for name, _size in shard_sources]
        if not paths:
            raise SystemExit(f"no jsonl files under {directory}")
    else:
        shard_sources = None
        paths = sources(dirs, args.jsonl or [])
    if args.out_value is None and not shard:
        raise SystemExit("--out-value is needed unless one --dir is given (then it is the dir's shard)")
    if shard and args.limit:
        raise SystemExit("a --limit run is not a shard: give --out-value")
    # Snapshot sizes once BEFORE reading so files appended/added mid-run never mark a stale shard current.
    pre_sources = [[str(p), p.stat().st_size] for p in paths]
    format_id = args.regulation or _first_format(paths)
    if format_id is None:
        raise SystemExit(f"no finished games in {len(paths)} file(s)")
    out_policy: Path = args.out_policy
    out_policy.parent.mkdir(parents=True, exist_ok=True)
    meta_file = out_policy.with_name(out_policy.name + ".meta.json")
    from pokeuraou.encode import Encoder
    from pokeuraou.regulation import load_regulation

    encoder = Encoder(load_regulation(format_id))
    policy_meta = {
        "format_id": encoder.vocab.format_id,
        "encoding_revision": ENCODING_REVISION,
        "vocab_fingerprint": encoder.vocab.fingerprint(),
        "sources": pre_sources,
        "limit": args.limit,
        "encoder": "encode-games --policy-out",
    }
    meta_file.write_bytes(json.dumps(policy_meta).encode("utf-8"))
    extra = ["--policy-out", str(out_policy), "--policy-meta", str(meta_file)]
    if not args.properties:
        extra.append("--policy-no-properties")
    if args.full_legal:
        extra += ["--policy-full-legal", "--policy-unsearched-regret", repr(float(args.unsearched_regret))]
    run = argparse.Namespace(jobs=args.jobs, limit=args.limit, kinds=None)
    try:
        games = encode_dataset.read_rust_files(format_id, paths, run, extra)
    finally:
        meta_file.unlink(missing_ok=True)
    if games is None:
        raise SystemExit(f"no finished games in {len(paths)} file(s)")
    port_seconds = float((games.port or {}).get("seconds", float("nan")))
    read_seconds = time.perf_counter() - started

    header, _start = policy_file.read_header(out_policy)
    views = int(header["meta"]["views"])
    if views == 0:
        out_policy.unlink(missing_ok=True)
        raise SystemExit(f"no full-search policy views in {len(paths)} file(s)")

    if shard:
        assert shard_sources is not None
        directory = dirs[0]
        want = encode_dataset.shard_want(shard_sources, run)
        meta = encode_dataset.shard_meta(directory, want, games)
        out_value = encode_dataset.shard_path(directory)
    else:
        want = encode_dataset.shard_want(pre_sources, run)
        meta = encode_dataset.shard_meta(dirs[0] if dirs else paths[0].parent, want, games)
        meta["source_dir"] = [str(d) for d in dirs] + [str(p) for p in args.jsonl or []]
        out_value = args.out_value
    out_value.parent.mkdir(parents=True, exist_ok=True)
    save_dataset(out_value, games.dataset, meta=meta)
    seconds = time.perf_counter() - started

    small = {k: getattr(games.dataset, k) for k in encode_dataset._SMALL_ARRAYS}  # noqa: SLF001
    encode_dataset._summary(  # noqa: SLF001
        [meta], small, games.dataset.foe_names, games.dataset.encoded.unknown_volatiles
    )
    pm = header["meta"]
    print(
        f"\npolicy: {views:,} full-search views ({pm['fullSearchMoves']:,} full-search moves); "
        f"shared {pm['shared']:,}; features refused {pm['featuresRefused']}; rows {pm['rows']}"
        f" -> {out_policy} ({out_policy.stat().st_size / 1e6:,.0f} MB)"
    )
    print(
        f"value: {len(games.dataset):,} rows -> {out_value} ({out_value.stat().st_size / 1e6:,.0f} MB)\n"
        f"one pass: port {port_seconds:.1f} s, read {read_seconds:.1f} s, total {seconds:.1f} s",
        flush=True,
    )
    return {
        "games": games.games,
        "rows": len(games.dataset),
        "views": views,
        "out_value": str(out_value),
        "out_policy": str(out_policy),
        "seconds": seconds,
        "port_seconds": port_seconds,
    }


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, nargs="+", default=None, help="directories of self-play JSONL")
    ap.add_argument("--jsonl", type=Path, nargs="+", default=None, help="JSONL files (after --dir's)")
    ap.add_argument("--out-policy", type=Path, required=True, help="the policy views (.vpqp)")
    ap.add_argument(
        "--out-value",
        type=Path,
        default=None,
        help="the value dataset (.npz); default with one --dir: that directory's shard",
    )
    ap.add_argument("--regulation", default=None, help="default: read it from the games")
    ap.add_argument("--jobs", type=int, default=1, help="files the port reads at once")
    ap.add_argument("--limit", type=int, default=0, help="games at most (0: all); not a shard")
    ap.add_argument(
        "--properties",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="each action's 34 port features (qfeatures), as encode_sm_policy.py --properties",
    )
    ap.add_argument(
        "--full-legal",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="append unsearched legal actions as zero-strategy rows (encode_sm_policy.py's)",
    )
    ap.add_argument("--unsearched-regret", type=float, default=1.0)
    args = ap.parse_args(argv)
    if not args.dir and not args.jsonl:
        ap.error("give --dir or --jsonl")
    if args.jobs < 1:
        ap.error("--jobs is at least 1")
    return args


def main(argv: list[str] | None = None) -> dict[str, Any]:
    return encode(parse(argv))


if __name__ == "__main__":
    main()
