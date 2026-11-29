"""Extract a battle kifu JSON from a recorded 1080p Champions video (offline, zero API cost).

    uv run python tools/extract_video.py path/to/battle.mp4 --out data/kifu/battle.json
    uv run python tools/extract_video.py path/to/battle.mp4 \\
        --out data/kifu/battle.json --record-out data/kifu/battle.jsonl \\
        --foe-six Charizard,Gardevoir,Raichu,Greninja,Gengar,Steelix

Then inspect every turn in the analysis view:

    uv run python tools/analyze.py --record data/kifu/battle.jsonl
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou.kifu_to_record import kifu_to_record, load_team_any, write_record_jsonl  # noqa: E402
from pokeuraou.match_store import MatchStore, build_match_v2, format_analysis_summary  # noqa: E402
from pokeuraou.names import localiser  # noqa: E402
from pokeuraou.regulation import load_regulation, repo_root  # noqa: E402
from pokeuraou.video_kifu import (  # noqa: E402
    DEFAULT_ANTHROPIC_MODEL,
    DEFAULT_FPS,
    AnthropicVlm,
    OpenAICompatVlm,
    VlmClient,
    extract_video,
    resolve_anthropic_auth,
    write_kifu,
)


def _csv(raw: str | None) -> list[str] | None:
    if not raw:
        return None
    return [part.strip() for part in raw.split(",") if part.strip()]


def build_vlm(args: argparse.Namespace) -> VlmClient | None:
    """The VLM the flags name, or None. Only a named ``--vlm-provider`` sends images out."""
    vlm: VlmClient | None = None
    if args.vlm_provider == "anthropic":
        key_env = args.vlm_key_env or "ANTHROPIC_API_KEY"
        auth_kind, secret = resolve_anthropic_auth(key_env=key_env)
        if not secret:
            raise SystemExit(
                f"--vlm-provider anthropic requires `ant auth login`, {key_env}, or ANTHROPIC_AUTH_TOKEN"
            )
        vlm = AnthropicVlm(
            api_key=secret if auth_kind == "api_key" else "",
            auth_token=secret if auth_kind == "auth_token" else "",
            model=args.vlm_model or DEFAULT_ANTHROPIC_MODEL,
            base_url=args.vlm_url or "https://api.anthropic.com",
        )
    elif args.vlm_provider == "openai":
        if not args.vlm_url or not args.vlm_model:
            raise SystemExit("--vlm-provider openai requires --vlm-url and --vlm-model")
        # The key goes to whatever --vlm-url names, so it is read only from a named variable.
        vlm = OpenAICompatVlm(
            base_url=args.vlm_url,
            model=args.vlm_model,
            api_key=os.environ.get(args.vlm_key_env, "") if args.vlm_key_env else "",
        )
    elif args.vlm_url or args.vlm_model or args.vlm_key_env:
        raise SystemExit("--vlm-url / --vlm-model / --vlm-key-env need --vlm-provider anthropic or openai")
    return vlm


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path, help="recorded 1080p battle video (mp4/mkv/etc.)")
    ap.add_argument("--out", type=Path, required=True, help="output kifu JSON path")
    ap.add_argument(
        "--record-out", type=Path, default=None, help="also write GameRecord JSONL for tools/analyze.py"
    )
    ap.add_argument(
        "--save-match",
        action="store_true",
        help="also save as unified pokeuraou-match-v2 JSON under data/matches/",
    )
    ap.add_argument(
        "--matches-dir",
        type=Path,
        default=None,
        help="directory for --save-match (default data/matches/)",
    )
    ap.add_argument(
        "--auto-analyze",
        type=float,
        default=0.0,
        help="with --save-match: auto-analyze every turn for N seconds with the hp-share proxy leaf "
        "and refs2 menus (not the production leaf and Q; use tools/analyze.py --record for those)",
    )
    ap.add_argument("--regulation", default="gen9championsvgc2026regmc")
    ap.add_argument("--fps", type=float, default=DEFAULT_FPS, help="scan framerate (default 4.0)")
    ap.add_argument("--own-six", default=None, help="comma-separated ally 6 species (optional)")
    ap.add_argument(
        "--foe-six", default=None, help="comma-separated opponent 6 species (optional, improves CTS bench)"
    )
    ap.add_argument(
        "--own-team", type=Path, default=None, help="ally team file (Roster JSON / pokemon_cam party / Paste)"
    )
    ap.add_argument("--foe-ots", type=Path, default=None, help="opponent OTS file (Roster JSON / PokePaste)")
    ap.add_argument(
        "--view", default="live", choices=("live", "postgame"), help="CTS perspective for --record-out"
    )
    ap.add_argument(
        "--vlm-provider",
        default="none",
        choices=("none", "anthropic", "openai"),
        help="optional VLM for 1-shot team-preview opponent 6-mon recognition (default none)",
    )
    ap.add_argument(
        "--vlm-url",
        default=None,
        help="base URL (required for --vlm-provider openai; optional override for anthropic)",
    )
    ap.add_argument(
        "--vlm-model",
        default=None,
        help=f"VLM model id (default {DEFAULT_ANTHROPIC_MODEL} for anthropic)",
    )
    ap.add_argument(
        "--vlm-key-env",
        default=None,
        help="env var holding the API key (anthropic: default ANTHROPIC_API_KEY; openai: no key "
        "is sent unless this names one)",
    )
    args = ap.parse_args(argv)

    reg = load_regulation(args.regulation)
    vlm = build_vlm(args)

    own_roster = load_team_any(args.own_team, reg) if args.own_team else None
    foe_roster = load_team_any(args.foe_ots, reg) if args.foe_ots else None
    own_hint = [s.species for s in own_roster.sets] if own_roster else _csv(args.own_six)
    foe_hint = [s.species for s in foe_roster.sets] if foe_roster else _csv(args.foe_six)

    kifu = extract_video(
        args.video,
        reg,
        fps=args.fps,
        own_six_hint=own_hint,
        foe_six_hint=foe_hint,
        vlm=vlm,
    )
    write_kifu(args.out, kifu)

    meta = kifu["meta"]
    print(
        f"抽出完了: {args.out} ({len(kifu['turns'])} ターン, "
        f"走査 {meta['scanSeconds']}s + OCR {meta['ocrSeconds']}s, 結果={kifu['result']})",
        file=sys.stderr,
    )
    print(f"  味方 6 体: {kifu['ally']['six']} / 選出: {kifu['ally']['pick']}", file=sys.stderr)
    print(f"  相手 6 体: {kifu['opponent']['six']} / 出現: {kifu['opponent']['seen']}", file=sys.stderr)
    for w in kifu["warnings"]:
        print(f"  注意: {w}", file=sys.stderr)

    if args.record_out is not None:
        record = kifu_to_record(kifu, reg, own_roster=own_roster, foe_roster=foe_roster, view=args.view)
        write_record_jsonl(args.record_out, [record])
        print(f"検討用 JSONL 出力: {args.record_out} ({len(record['decisions'])} 局面)", file=sys.stderr)

    if args.save_match:
        loc = localiser(reg, "ja")
        store = MatchStore(args.matches_dir or (repo_root() / "data" / "matches"))
        match = build_match_v2(
            kifu,
            reg,
            own_roster=own_roster,
            foe_roster=foe_roster,
            view=args.view,
            loc=loc,
        )
        saved_path = store.save(match)
        print(f"統一棋譜(v2) 保存: {saved_path} (id={match['id']})", file=sys.stderr)
        if args.auto_analyze > 0:
            from pokeuraou import analysis

            print(
                "  注意: --auto-analyze は hp-share の代用の葉と refs2 の候補集合で読む"
                "（本番の評価モデルと Q ではない）。本番の読みは tools/analyze.py --record で行う",
                file=sys.stderr,
            )

            analyzer = analysis.Analyzer(
                reg, None, "hp-share", loc=loc, settings=analysis.Settings(rank_fill="refs2")
            )
            game = analysis.game_from_record(match, 0, {}, reg=reg)
            for dec_idx, point in enumerate(game.points):
                res = analyzer.run(game, point, 0, max_seconds=args.auto_analyze)
                summary = format_analysis_summary(
                    reg, point.pos(), res, played_choice=point.played[0], loc=loc
                )
                store.update_turn_analysis(match["id"], dec_idx, result=res, summary=summary)
                print(
                    f"  T{point.turn}: 勝率 {summary['winRate'] * 100:.1f}% "
                    f"(steps={res.steps}, {res.seconds:.1f}s)",
                    file=sys.stderr,
                )


if __name__ == "__main__":
    main()
