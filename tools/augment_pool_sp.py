"""Re-assigns (and optionally multiplies) the SP of a pool with the 3-tier hybrid rule.

`pokeuraou.sp_augment` explains the tiers. In short, per member:

1. a real spread from the reference pools, chosen by ``(species, item, nature)``, then
   ``(species, item)``, ``(species, nature)``, ``(species)`` -- the first with at least
   ``--min-samples`` observations, the whole frequency distribution kept;
2. otherwise (or blended with the few real ones) 3 to 5 role-aware custom spreads built from
   the base stats, nature, moves and item;
3. optionally (``--perturb-rate``) a nearby spread, 1..``--perturb-delta`` points moved.

Every changed member carries ``spSource`` (``real:item+nature`` | ``real:item`` |
``real:nature`` | ``real:species`` | ``custom:<role>`` | ``perturbed``) and the team's
``source.spAssignments`` lists them all, so real-SP evidence stays separable from the
augmented pool. A member whose spread was pasted (it has ``sp`` and no ``spSource``) is kept
as is unless ``--reassign-real``.

    # re-assign the rule-filled spreads of a pool, one team per input team
    uv run python tools/augment_pool_sp.py --in data/pool/regmd-limitless.json \\
        --out data/pool/regmd-limitless-sp.json \\
        --spread-pools regmd-vgcpastes regmc-vgcpastes pool120 regmc-matchupweb

    # training augmentation: up to 4 SP variants per team (ids <id>__sp0 .. __sp3),
    # a third of the members nudged
    uv run python tools/augment_pool_sp.py --in data/pool/regmd-wide.json \\
        --out data/pool/regmd-wide-sp4.json --variants 4 --perturb-rate 0.3 --seed 1

Every output team is checked with `teams.roster_from_data`; the file is written atomically
with LF line endings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou import sp_augment  # noqa: E402
from pokeuraou.atomicfile import json_bytes, write_bytes_atomic  # noqa: E402
from pokeuraou.regulation import load_regulation, repo_root  # noqa: E402
from pokeuraou.teams import TeamError  # noqa: E402

DEFAULT_SPREAD_POOLS = ("regmd-vgcpastes", "regmc-vgcpastes", "pool120", "regmc-matchupweb")


def resolve_pool(name: str) -> Path | None:
    """A path, else ``data/pool/<name>.json`` of this checkout; None when neither exists."""
    path = Path(name)
    if path.exists():
        return path
    candidate = repo_root() / "data" / "pool" / f"{name}.json"
    return candidate if candidate.exists() else None


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes().decode("utf-8"))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="src", required=True, help="the pool to augment (path or data/pool name)")
    ap.add_argument("--out", required=True, help="where the augmented pool goes")
    ap.add_argument(
        "--spread-pools", nargs="*", default=list(DEFAULT_SPREAD_POOLS),
        help="pools whose pasted spreads are the real evidence (names or paths; "
        "a missing one is named and skipped)",
    )
    ap.add_argument("--regulation", default=None, help="default: the input pool's")
    ap.add_argument("--variants", type=int, default=1, help="SP variants per team; 1 keeps the team's id")
    ap.add_argument("--min-samples", type=int, default=3, help="observations a real bucket needs")
    ap.add_argument("--perturb-rate", type=float, default=0.0, help="chance a member's spread is nudged")
    ap.add_argument("--perturb-delta", type=int, default=3, help="most points one nudge moves")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reassign-real", action="store_true", help="also replace spreads that were pasted")
    ap.add_argument(
        "--no-mode-first", action="store_true",
        help="draw the first variant too, instead of taking each member's most likely spread",
    )
    ap.add_argument(
        "--no-dedup-variants", action="store_true",
        help="count a member repeated by variants of one six-species core every time",
    )
    return ap


def print_report(stats: sp_augment.AugmentStats, library: sp_augment.RealSpLibrary, used: list[str],
                 missing: list[str]) -> None:
    lib = library.stats
    print(
        f"real spreads: {lib.sets} sets from {lib.teams_read} teams of {len(used)} pool(s) "
        f"({lib.teams_duplicate} duplicate teams, {lib.skipped_rule_filled} rule-filled, "
        f"{lib.skipped_invalid} invalid, {lib.skipped_variant_repeat} variant repeats skipped)"
    )
    if missing:
        print(f"WARNING: spread pools not found and skipped: {', '.join(missing)}", file=sys.stderr)
    print(
        f"teams: {stats.teams_in} in -> {stats.teams_out} out "
        f"({stats.variants_made}/{stats.variants_requested} variants; "
        f"{stats.short_teams} team(s) ran out of distinct spreads)"
    )
    print(f"members: {stats.members}; tiers {dict(sorted(stats.tiers.items()))}")
    print(f"tags: {dict(sorted(stats.tags.items()))}")
    if stats.custom_roles:
        print(f"custom roles: {dict(sorted(stats.custom_roles.items()))}")


def main(argv: list[str] | None = None) -> int:  # noqa: PLR0911
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.variants < 1:
        ap.error("--variants must be at least 1")
    if args.min_samples < 1:
        ap.error("--min-samples must be at least 1")
    if args.perturb_delta < 1:
        ap.error("--perturb-delta must be at least 1")
    if not 0.0 <= args.perturb_rate <= 1.0:
        ap.error("--perturb-rate outside [0, 1]")

    src = resolve_pool(args.src)
    if src is None:
        print(f"no pool at {args.src} or in data/pool", file=sys.stderr)
        return 1
    raw = src.read_bytes()
    data = json.loads(raw.decode("utf-8"))
    format_id = args.regulation or str(data["regulation"])
    reg = load_regulation(format_id)

    library = sp_augment.RealSpLibrary(
        reg, min_samples=args.min_samples, dedup_variants=not args.no_dedup_variants
    )
    used, missing = [], []
    for name in args.spread_pools:
        path = resolve_pool(name)
        if path is None:
            missing.append(name)
            continue
        library.add_pool(read_json(path))
        used.append(path.stem)

    try:
        teams, stats = sp_augment.augment_pool_data(
            data, reg, library, variants=args.variants, seed=args.seed,
            perturb_rate=args.perturb_rate, perturb_delta=args.perturb_delta,
            reassign_real=args.reassign_real, mode_first=not args.no_mode_first,
        )
    except TeamError as exc:
        print(f"refusing to write: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.out)
    out = {k: v for k, v in data.items() if k != "teams"}
    out["id"] = out_path.stem
    out["name"] = f"{data.get('name', src.stem)} (SP augmented)"
    out["regulation"] = format_id
    if (out.get("validatedAgainst") or {}).get("formatId") not in (None, format_id):
        out.pop("validatedAgainst")
    note = (
        "配分（SP）を 3 段階の規則（実配分・役割別の自作配分・微小変更）で割り当て直したプール。"
        "各個体の spSource と source.spAssignments が出所を示す。"
    )
    out["character"] = f"{data['character']} {note}" if data.get("character") else note
    out["spAugment"] = {
        "tool": "tools/augment_pool_sp.py",
        "input": {"id": data.get("id", src.stem), "sha256": hashlib.sha256(raw).hexdigest()},
        "spreadPools": used,
        "missingSpreadPools": missing,
        "regulation": format_id,
        "variants": args.variants,
        "minSamples": args.min_samples,
        "perturbRate": args.perturb_rate,
        "perturbDelta": args.perturb_delta,
        "seed": args.seed,
        "reassignReal": args.reassign_real,
        "modeFirst": not args.no_mode_first,
        "dedupVariants": not args.no_dedup_variants,
        "library": library.stats.as_dict(),
        "stats": stats.as_dict(),
    }
    out["teams"] = teams
    write_bytes_atomic(out_path, json_bytes(out))
    print_report(stats, library, used, missing)
    print(f"-> {out_path} ({len(teams)} teams)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
