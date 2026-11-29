"""Convert a `pokecam-kifu` JSON into a `pokeuraou` `GameRecord` JSONL for `tools/analyze.py`.

    uv run python tools/kifu_to_record.py data/kifu/battle.json --out data/kifu/battle.jsonl
    uv run python tools/kifu_to_record.py data/kifu/battle.json --out data/kifu/battle.jsonl \\
        --own-team my_party.json --foe-ots opponent.txt
    uv run python tools/kifu_to_record.py data/kifu/battle.json --out data/kifu/battle.jsonl --both-views
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou.kifu_to_record import kifu_to_record, load_team_any, write_record_jsonl  # noqa: E402
from pokeuraou.regulation import load_regulation  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kifu", type=Path, help="input kifu JSON (from tools/extract_video.py)")
    ap.add_argument("--out", type=Path, required=True, help="output GameRecord JSONL path")
    ap.add_argument("--regulation", default=None, help="override regulation id")
    ap.add_argument(
        "--own-team", type=Path, default=None, help="ally team (Roster JSON / pokemon_cam party / Paste)"
    )
    ap.add_argument("--foe-ots", type=Path, default=None, help="opponent OTS (Roster JSON / PokePaste)")
    ap.add_argument("--view", default="live", choices=("live", "postgame"))
    ap.add_argument(
        "--both-views", action="store_true", help="write both live and postgame views into the JSONL"
    )
    args = ap.parse_args(argv)

    kifu = json.loads(args.kifu.read_bytes().decode("utf-8"))
    reg = load_regulation(args.regulation or kifu.get("regulation") or "gen9championsvgc2026regmc")
    own_roster = load_team_any(args.own_team, reg) if args.own_team else None
    foe_roster = load_team_any(args.foe_ots, reg) if args.foe_ots else None

    views = ("live", "postgame") if args.both_views else (args.view,)
    records = [kifu_to_record(kifu, reg, own_roster=own_roster, foe_roster=foe_roster, view=v) for v in views]
    write_record_jsonl(args.out, records)
    print(f"変換完了: {args.out} ({len(records)} 局)", file=sys.stderr)
    for rec in records:
        print(f"  {rec['label']}: {len(rec['decisions'])} ターン", file=sys.stderr)


if __name__ == "__main__":
    main()
