"""One ``pokeuraou-match-v2`` kifu for every entry path (`pokeuraou.kifu_v2`) and its viewer.

Synthetic fixtures only (no ``data/``, no Rust engine): positions are built from sets
(`selfplay._opening`), the ranked prior from a made-up standings file, the reads by stand-ins.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pokeuraou import analysis, liveview
from pokeuraou.actions import side_actions
from pokeuraou.analysis import Result
from pokeuraou.kifu_v2 import (
    SCHEMA_V2,
    convert_any,
    eval_curve,
    match_from_game_record,
    match_from_human_play,
    match_from_transcript,
    normalize_match_v2,
    save_match,
    source_of,
    trace_timeline,
)
from pokeuraou.match_store import MatchStore
from pokeuraou.position import Position
from pokeuraou.priors import SampledSet
from pokeuraou.regulation import to_id
from pokeuraou.selfplay import _opening, _set_json

ROOT = Path(__file__).resolve().parents[1]

OWN = [
    ("garchomp", ["earthquake", "dragonclaw", "protect", "rockslide"]),
    ("incineroar", ["fakeout", "flareblitz", "knockoff", "partingshot"]),
    ("rillaboom", ["grassyglide", "woodhammer", "fakeout", "uturn"]),
    ("milotic", ["scald", "icebeam", "recover", "protect"]),
]
FOE = [
    ("tyranitar", ["rockslide", "crunch", "protect", "firepunch"]),
    ("salamence", ["protect", "tailwind", "flamethrower", "icywind"]),
    ("talonflame", ["protect", "tailwind", "flamethrower", "icywind"]),
    ("sylveon", ["protect", "tailwind", "flamethrower", "icywind"]),
]


def _sets(reg, rows):  # noqa: ANN001, ANN202
    return [SampledSet(species=s, ability=to_id(reg.species[s].abilities[0]), item=None, nature="Adamant",
                       sp={"hp": 32, "atk": 32}, moves=list(m)) for s, m in rows]


def _record(reg) -> dict:  # noqa: ANN001
    """A two-turn native record: turn 1, a replacement, turn 2, and the final position."""
    own, foe = _sets(reg, OWN), _sets(reg, FOE)
    p1 = _opening(reg, own, foe)
    p2 = Position.from_json(p1.to_json())
    p2.turn = 2
    tyr = p2.sides[1].pokemon[0]
    tyr.hp = tyr.maxhp // 2
    final = Position.from_json(p2.to_json())
    final.sides[1].pokemon[0].hp = 0
    final.sides[1].pokemon[0].fainted = True

    def dec(pos: Position, value: float, foe_value: float | None = None) -> dict:
        ours = [a.to_choice() for a in side_actions(reg, pos, 0)[:3]]
        theirs = [a.to_choice() for a in side_actions(reg, pos, 1)[:2]]
        out = {
            "turn": pos.turn, "kind": "move", "position": pos.to_json(),
            "ownActions": ours, "ownPolicy": [0.6, 0.3, 0.1],
            "foeActions": theirs, "foePolicy": [0.75, 0.25],
            "searchValue": value, "ownChosen": ours[1], "foeChosen": theirs[0],
            "shownIdentities": [sorted(m.species for m in pos.sides[0].pokemon),
                                sorted(m.species for m in pos.sides[1].pokemon)],
        }
        if foe_value is not None:
            out["foeSearchValue"] = foe_value
        return out

    replacement = {**dec(p2, 0.6), "kind": "replacement"}
    return {
        "ownTeam": [_set_json(reg, s) for s in own], "foeTeam": [_set_json(reg, s) for s in foe],
        "ownSix": [s.species for s in own], "foeSix": [s.species for s in foe],
        "ownPick": [0, 1, 2, 3], "foePick": [0, 1, 2, 3],
        "leads": [["garchomp", "incineroar"], ["salamence", "tyranitar"]],
        "information": "hidden-bench", "outcome": 1.0, "endReason": "wipeout", "turns": 2,
        "decisions": [dec(p1, 0.42, 0.45), replacement, dec(p2, 0.71, 0.66)],
        "finalPosition": final.to_json(),
    }


class _DummyServer:
    wire = liveview.Wire()

    def listener(self, kind: str, data: object) -> None:
        del kind, data

    def begin_run(self) -> None:
        pass

    def status(self, frame: bytes) -> None:
        del frame


def _service(reg, tmp_path: Path) -> analysis.Service:  # noqa: ANN001
    analyzer = analysis.Analyzer(reg, None, "stub", settings=analysis.Settings(rank_fill="refs2", width=8))
    return analysis.Service(analyzer, _DummyServer(), [], matches_dir=tmp_path / "matches",  # type: ignore[arg-type]
                            max_steps=1, auto_seconds=0.5)


# ------------------------------------------------------------------------------ native records


def test_a_native_record_keeps_every_decision_and_reads_back_as_a_record(reg, tmp_path) -> None:  # noqa: ANN001
    record = _record(reg)
    match = match_from_game_record(record, reg, match_id="sp-1")
    assert match["schema"] == SCHEMA_V2 and match["source"]["kind"] == "selfplay"
    assert [d["turn"] for d in match["decisions"]] == [1, 2]
    assert [r["recordIndex"] for r in match["replacements"]] == [1]       # nothing dropped
    d0 = match["decisions"][0]
    assert d0["boardDisplay"]["slots"]["opp_left"]["species"] in {"tyranitar", "salamence"}
    assert d0["analysis"]["winRate"] == 0.42 and d0["analysis"]["foeWinRate"] == 0.45
    assert d0["analysis"]["playedRank"] == 2 and d0["analysis"]["topChoices"][1]["isPlayed"]
    assert match["names"]["species"]["garchomp"] == "ガブリアス"
    assert match["selection"]["leads"][1] == ["salamence", "tyranitar"]
    assert match["result"] == {"outcome": 1.0, "endReason": "wipeout", "winner": 0}
    # The last turn's timeline reads the final position: Tyranitar fainted.
    effs = [e for n in match["decisions"][1]["timeline"] for e in n.get("effects", [])]
    assert {"kind": "faint", "side": "opponent", "target": "tyranitar"} in effs
    # Saved where a directory says, it is a record `analysis.load_games` reads.
    saved = save_match(match, tmp_path / "store")
    assert saved == tmp_path / "store" / "sp-1.json"
    games = analysis.load_games(saved, reg=reg)
    assert len(games) == 1 and [p.turn for p in games[0].points] == [1, 2]
    assert games[0].points[1].value == 0.71
    assert b"\r\n" not in saved.read_bytes()


def test_the_curve_is_the_same_whatever_the_source(reg) -> None:  # noqa: ANN001
    match = match_from_game_record(_record(reg), reg)
    curve = eval_curve(match)
    assert [(p["turn"], p["value"]) for p in curve] == [(1, 0.42), (2, 0.71), (3, 1.0)]
    assert curve[1]["delta"] == pytest.approx(0.29) and curve[1]["swing"]
    assert curve[0]["foeValue"] == 0.45 and curve[-1]["final"] and curve[-1]["decision"] is None
    assert curve[0]["playedLabel"] and curve[0]["bestLabel"]
    # A video match from before this phase: no `source`, values only in `analysis`.
    old = {"id": "20260101-000000-000000-abcdef-battle", "observed": {}, "outcome": None,
           "decisions": [{"turn": 1, "kind": "move", "searchValue": None, "analysis": {"winRate": 0.5}},
                         {"turn": 2, "kind": "move", "searchValue": None, "analysis": None}]}
    assert source_of(old) == {"kind": "video"}
    assert [p["value"] for p in eval_curve(old)] == [0.5, None]
    assert source_of({"id": "20260101-000000-000000-abcdef-live"}) == {"kind": "live"}


def test_the_studio_view_of_a_record_is_the_same_builder(reg) -> None:  # noqa: ANN001
    from pokeuraou.studio_api import game_record_to_studio

    match = game_record_to_studio(_record(reg), reg, match_id="selfplay-x-0", label="x #1")
    assert match["sourceKind"] == "selfplay" and match["id"] == "selfplay-x-0"
    assert match["analysisStatus"] == "done" and len(match["decisions"]) == 2


# ------------------------------------------------------------------------------ human play


def _tool(name: str):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(f"kifu_test_{name}", ROOT / "tools" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(ROOT / "tools"))
    return module


def test_a_human_game_saves_as_a_v2_kifu_the_analysis_mode_opens(reg, tmp_path) -> None:  # noqa: ANN001
    payload = {**_record(reg), "human": {"side": 1, "inputs": []}, "gameIndex": 4, "seed": 7,
               "teams": ["team-a", "team-b"], "pool": {"id": "regmc-test", "sha256": "0"}}
    match = match_from_human_play(payload, reg)
    assert match["source"] == {"kind": "human_play", "humanSide": 1, "gameIndex": 4, "seed": 7,
                               "pool": {"id": "regmc-test", "sha256": "0"}}
    assert [s["name"] for s in match["teamSheets"]] == ["AI", "あなた"]
    assert "5 局目" in match["label"] and "あなたの負け" in match["label"]
    assert match["human"] == {"side": 1, "inputs": []}                   # the record's keys stay
    # play_human --save-match: a directory, or a .json file with the game index when several.
    play_human = _tool("play_human")
    one = play_human.save_human_match(payload, reg, None, tmp_path / "games", 4)
    many = play_human.save_human_match(payload, reg, None, tmp_path / "out.json", 4, games=3)
    assert one.parent == tmp_path / "games" and many == tmp_path / "out-4.json"
    games = analysis.load_games(many, reg=reg)
    assert games[0].side == 1 and "あなた" in games[0].label and len(games[0].points) == 2
    reloaded = MatchStore(tmp_path / "games").get(one.stem)
    assert reloaded is not None and reloaded["schema"] == SCHEMA_V2


# ------------------------------------------------------------------------------ time match transcripts


def _transcript_line(reg) -> dict:  # noqa: ANN001
    record = _record(reg)
    decs = [d for d in record["decisions"]]
    t_decs = []
    for i, d in enumerate(decs):
        t = {
            "kind": d["kind"], "turn": d["turn"], "position": d["position"],
            "ownChosen": d["ownChosen"], "foeChosen": d["foeChosen"], "value": d["searchValue"],
            "shown": None,
            "own": [[a, p] for a, p in zip(d["ownActions"], d["ownPolicy"], strict=True)][:2],
            "foe": [[a, p] for a, p in zip(d["foeActions"], d["foePolicy"], strict=True)][:1],
            "events": None, "reads": {},
        }
        if d["kind"] == "move":
            t["reads"] = {
                "0": {"supp": [[a, p] for a, p in zip(d["ownActions"], d["ownPolicy"], strict=True)],
                      "oppSupp": [[d["foeActions"][0], 1.0]], "chosen": d["ownChosen"]},
                "1": {"supp": [[a, p] for a, p in zip(d["foeActions"], d["foePolicy"], strict=True)],
                      "oppSupp": [[d["ownActions"][0], 1.0]], "chosen": d["foeChosen"]},
            }
            t["events"] = {
                "lines": ["p1a <- garchomp", "p2a -40 (earthquake)", "p2b fainted", "p1a atk +1 -> 1 (x)",
                          "weather -> raindance"] if i == 0 else ["p2a -80 (rockslide)"],
                "acts": [[1, "p1a earthquake"], [4, "residual"]] if i == 0 else [[0, "p1b rockslide"]],
                "paused": False, "matched": True,
            }
        t_decs.append(t)
    moves = [
        {"decision": 0, "turn": 1, "kind": "move", "side": 0, "value0": 0.42},
        {"decision": 0, "turn": 1, "kind": "move", "side": 1, "value0": 0.47},
        {"decision": 2, "turn": 2, "kind": "move", "side": 0, "value0": 0.71},
        {"decision": 2, "turn": 2, "kind": "move", "side": 1, "value0": 0.64},
    ]
    return {
        "pair": 3, "game": 1, "seed": 0, "teams": ["team-a", "team-b"], "picks": [[0, 1, 2, 3], [0, 1, 2, 3]],
        "conditions": ["tested-a", "other-b"], "testedSide": 1, "outcome": 1.0, "turns": 2,
        "endReason": "wipeout", "moves": moves, "others": [],
        "aivat": {"evaluator": "ref", "C": 0.05, "A": -0.02,
                  "stages": [{"d": 0, "t": 1, "s": "exact", "st": 0, "c": 0.03},
                             {"d": 2, "t": 2, "s": "exact", "st": 0, "c": 0.02}],
                  "actions": [{"d": 0, "t": 1, "s": "corrected", "c": -0.02, "c0": -0.01, "c1": -0.01}]},
        "transcript": {
            "version": 1, "ownSix": record["ownSix"], "foeSix": record["foeSix"],
            "ownPick": record["ownPick"], "foePick": record["foePick"],
            "ownTeam": record["ownTeam"], "foeTeam": record["foeTeam"],
            "decisions": t_decs, "finalPosition": record["finalPosition"], "teamNames": ["A", "B"],
        },
    }


def test_a_transcript_converts_with_both_seats_and_its_aivat(reg) -> None:  # noqa: ANN001
    line = _transcript_line(reg)
    match = match_from_transcript(line, reg, run="run-x")
    assert match["source"]["kind"] == "time_match" and match["source"]["pair"] == 3
    assert match["source"]["conditions"] == ["tested-a", "other-b"] and match["source"]["run"] == "run-x"
    assert [d["searchValue"] for d in match["decisions"]] == [0.42, 0.71]
    assert [d["foeSearchValue"] for d in match["decisions"]] == [0.47, 0.64]
    d0 = match["decisions"][0]
    assert d0["ownPolicy"] == [0.6, 0.3, 0.1] and len(d0["ownActions"]) == 3   # the support, not the top 2
    assert d0["foePolicy"] == [0.75, 0.25]
    assert d0["boardDisplay"]["slots"]["ally_left"]["species"] == "garchomp"
    assert d0["seatReads"]["1"]["chosen"] == d0["foeChosen"]
    assert d0["shownIdentities"][0]                                          # rebuilt from the positions
    assert d0["aivat"] == {"chance": 0.03, "action": -0.02} and match["aivat"]["C"] == 0.05
    assert [r["recordIndex"] for r in match["replacements"]] == [1]
    # The port's trace is the timeline: the action, its hits, the end of the turn.
    kinds = [n["kind"] for n in d0["timeline"]]
    assert "action" in kinds and "residual" in kinds and kinds[-1] == "turn-outcome"
    act = next(n for n in d0["timeline"] if n["kind"] == "action")
    assert act["actor"] == "garchomp" and act["move"] == "earthquake"
    hp = next(e for e in act["effects"] if e["kind"] == "hp")
    assert hp["change"] == -40 and hp["side"] == "opponent" and "changePercent" in hp
    assert any(e["kind"] == "faint" for e in act["effects"])
    assert any(e["kind"] == "stat-change" and e["changes"] == {"atk": 1} for e in act["effects"])
    curve = eval_curve(match)
    assert [p["value"] for p in curve[:2]] == [0.42, 0.71] and curve[0]["foeValue"] == 0.47
    assert curve[0]["aivat"] == {"chance": 0.03, "action": -0.02}
    assert "時間対局 ペア 3" in match["label"] and match["teamSheets"][0]["name"] == "A（tested-a）"


def test_an_unread_trace_line_is_kept_as_a_log_line(reg) -> None:  # noqa: ANN001
    pos = _opening(reg, _sets(reg, OWN), _sets(reg, FOE))
    nodes = trace_timeline(pos, ["p1a some new thing happened", "p2a -10 (sandstorm)"], [[0, "residual"]])
    assert nodes[0]["kind"] == "residual"
    assert nodes[0]["effects"][0] == {"kind": "log", "text": "p1a some new thing happened"}


def test_show_game_exports_a_transcript_and_a_record_as_v2(reg, tmp_path) -> None:  # noqa: ANN001
    line = _transcript_line(reg)
    tr = tmp_path / "run"
    tr.mkdir()
    (tr / "transcripts-worker0.jsonl").write_bytes((json.dumps(line, ensure_ascii=False) + "\n").encode())
    out = tmp_path / "game.json"
    tool = [sys.executable, str(ROOT / "tools" / "show_game.py")]
    done = subprocess.run([*tool, "--transcript", str(tr), "--pair", "3", "--which", "1",
                           "--export-match-v2", str(out)], capture_output=True, cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    match = json.loads(out.read_bytes())
    assert match["schema"] == SCHEMA_V2 and match["source"]["kind"] == "time_match"
    assert [d["foeSearchValue"] for d in match["decisions"]] == [0.47, 0.64]
    record = tmp_path / "games.jsonl"
    record.write_bytes((json.dumps(_record(reg)) + "\n").encode())
    done = subprocess.run([*tool, "--file", str(record), "--game", "0",
                           "--export-match-v2", str(tmp_path / "d")],
                          capture_output=True, cwd=ROOT, check=False)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    (saved,) = list((tmp_path / "d").glob("*.json"))
    assert json.loads(saved.read_bytes())["source"]["kind"] == "selfplay"


# ------------------------------------------------------------------------------ ranked entry (CTS)


RANKED_MINE = [
    ("garchomp", "Jolly", {"hp": 2, "atk": 32, "spe": 32},
     ["earthquake", "dragonclaw", "protect", "rockslide"], "yacheberry"),
    ("incineroar", "Careful", {"hp": 32, "def": 20, "spd": 14},
     ["fakeout", "flareblitz", "knockoff", "partingshot"], "sitrusberry"),
    ("rillaboom", "Adamant", {"hp": 32, "atk": 32, "spe": 2},
     ["grassyglide", "woodhammer", "fakeout", "uturn"], "miracleseed"),
    ("milotic", "Bold", {"hp": 32, "def": 32, "spd": 2},
     ["scald", "icebeam", "recover", "protect"], "leftovers"),
    ("sneasler", "Jolly", {"hp": 2, "atk": 32, "spe": 32},
     ["closecombat", "direclaw", "protect", "fakeout"], "focussash"),
    ("gholdengo", "Modest", {"hp": 32, "spa": 32, "spe": 2},
     ["makeitrain", "shadowball", "protect", "trick"], "metalcoat"),
]
OPP = ["tyranitar", "salamence", "talonflame", "ninetales", "kingambit", "sylveon"]
OTHER_ITEMS = ["sitrusberry", "focussash", "lumberry", "scopelens", "mentalherb"]
TYRANITAR = [
    ("leftovers", "Careful", ["stoneedge", "knockoff", "protect", "taunt"], 6),
    ("lifeorb", "Adamant", ["rockslide", "crunch", "protect", "firepunch"], 4),
    ("choicescarf", "Adamant", ["rockslide", "crunch", "protect", "icywind"], 2),
]


@pytest.fixture(scope="module")
def world(reg):  # noqa: ANN001, ANN201
    from pokeuraou.rankedentry import FieldPrior
    from pokeuraou.standings import Standings, TeamMember, TournamentTeam
    from pokeuraou.teams import Roster

    def member(species, item, moves, nature="Adamant"):  # noqa: ANN001, ANN202
        return TeamMember(species=species, ability=to_id(reg.species[species].abilities[0]), item=item,
                          nature=nature, moves=tuple(moves))

    mine = Roster(
        id="mine", name="自分", reg=reg, shown_stats=[None] * 6, source={"kind": "test"},
        sets=[SampledSet(species=s, ability=to_id(reg.species[s].abilities[0]), item=item, nature=n, sp=sp,
                         moves=mv) for s, n, sp, mv, item in RANKED_MINE])
    mine.sets[1].ability = "intimidate"
    teams = []
    for item, nature, moves, count in TYRANITAR:
        for _ in range(count):
            team = [member("tyranitar", item, moves, nature)]
            team += [member(s, it, ["protect", "tailwind", "flamethrower", "icywind"])
                     for s, it in zip(OPP[1:], OTHER_ITEMS, strict=True)]
            teams.append(team)
    standings = Standings(
        event="Test Open", event_format="M-C", player_count=len(teams),
        teams=[TournamentTeam(player=f"p{i}", place=i, country="", wins=0, losses=0, made_cut=False,
                              phase_two=False, members=tuple(t)) for i, t in enumerate(teams)])
    prior = FieldPrior(reg, standings, None)
    base = {s: prior.fill(s, OPP) for s in OPP}
    return SimpleNamespace(reg=reg, mine=mine, prior=prior, base=base)


def _ranked_app(world, match_target=None):  # noqa: ANN001, ANN202
    from pokeuraou.rankedweb import RankedApp

    def reader(game, point, seconds, report):  # noqa: ANN001, ANN202, ARG001
        pos = Position.from_json(point.position)
        ours = [a.to_choice() for a in side_actions(world.reg, pos, 0)[:2]]
        theirs = [a.to_choice() for a in side_actions(world.reg, pos, 1)[:1]]
        return Result(side=0, turn=point.turn, ours=ours, strategy=np.array([0.75, 0.25]), theirs=theirs,
                      model=[1.0], value0=0.57, value=0.57, steps=3, seconds=0.2, stop="time", guard=16,
                      guard_lines=0, nodes=4, exact=False, classes=1, deepened=None)

    app = RankedApp(world.reg, world.prior, None, None, lambda m, o, r: (None, "stub"), seconds=1.0,
                    reader=reader, read_seconds=0.5, match_target=match_target)
    app.mine = world.mine
    app.opponent = [world.base[s] for s in OPP]
    app._recheck()
    return app


def _walk(board) -> None:  # noqa: ANN001
    """Turn 1 (Tyranitar seen using Fire Punch), turn 2 (its order typed in), a read of turn 2."""
    state = board.start([0, 1, 2, 3], OPP[:2], [])
    form = state["turns"][0]["form"]
    form["theirs"]["tyranitar"].update(pct=40, moves=["firepunch"])
    board.save(0, form)
    nxt = board.next_turn()
    form = nxt["turns"][1]["form"]
    form["events"]["order"].append({"first": "m:0", "second": "t:tyranitar",
                                    "firstMove": "earthquake", "secondMove": "rockslide"})
    board.save(1, form)
    board.start_read(1)
    for _ in range(200):
        if board.job()["state"] != "running":
            break
        time.sleep(0.02)
    assert board.job()["state"] == "done"


def test_the_ranked_board_exports_a_cts_kifu_with_its_belief(world) -> None:  # noqa: ANN001
    app = _ranked_app(world)
    board = app.board
    _walk(board)
    match = board.export_match(evidence=False)
    assert match["schema"] == SCHEMA_V2 and match["format"] == "cts"
    assert match["source"]["kind"] == "ranked_entry" and match["human"] == {"side": 0}
    assert match["ownPick"] == [0, 1, 2, 3] and match["foeSix"] == OPP
    assert match["leads"] == [["garchomp", "incineroar"], ["tyranitar", "salamence"]]
    assert [d["turn"] for d in match["decisions"]] == [1, 2]
    d0, d1 = match["decisions"]
    assert d0["searchValue"] is None and d0["analysis"] is None               # turn 1 was not read
    assert d1["searchValue"] == 0.57 and d1["ownPolicy"] == [0.75, 0.25]
    assert d1["analysis"]["rankedRead"]["value"] == 0.57
    # Turn 1's flow is what turn 2's form says happened in it.
    assert [(n["side"], n["actor"], n["move"]) for n in d0["timeline"]] == [
        ("ally", "garchomp", "earthquake"), ("opponent", "tyranitar", "rockslide")]
    summary = match["ctsBeliefSummary"]
    assert summary["schema"] == "pokeuraou-cts-belief-v1" and set(summary["species"]) == set(OPP)
    tyr = summary["species"]["tyranitar"]
    assert tyr["moves"][0] == {"id": "firepunch", "prob": 1.0, "confirmed": True}
    assert tyr["items"][0]["id"] == "lifeorb"                                 # the only set with Fire Punch
    assert set(match["ctsBelief"]) == set(OPP) and "tyranitar" in d1["ctsBelief"]
    assert match["names"]["items"]["lifeorb"] == "いのちのたま"
    # With the evidence on, the typed-in order is the Rust engine's speed observation of turn 2.
    full = board.export_match()
    speed = full["ctsBeliefSummary"]["species"]["tyranitar"]["evidence"]
    assert [e["kind"] for e in speed["items"]] == ["speed"] and speed["items"][0]["turn"] == 1
    assert full["decisions"][0]["ctsBelief"]["tyranitar"]["evidence"] == []      # strictly causal
    # An edit after the read: the export drops the stale read.
    form = board.state()["turns"][1]["form"]
    form["mine"]["0"]["hp"] = 50
    board.save(1, form)
    assert board.export_match(evidence=False)["decisions"][1]["searchValue"] is None
    # A v2 kifu reads back as a record for the analysis mode.
    game = analysis.game_from_record(match, 0, reg=world.reg)
    assert game.teams is not None and len(game.points) == 2


def test_the_ranked_server_saves_the_kifu_and_serves_the_viewer(world, tmp_path) -> None:  # noqa: ANN001
    from pokeuraou.rankedweb import RankedServer

    app = _ranked_app(world, match_target=tmp_path / "matches")
    board = app.board
    board.start([0, 1, 2, 3], OPP[:2], [])
    server = RankedServer(app, "127.0.0.1", 0).start()
    try:
        def call(path, body=None, method=None, content_type="application/json"):  # noqa: ANN001, ANN202
            data = None if body is None else json.dumps(body).encode()
            headers = {"Content-Type": content_type} if data is not None and content_type else {}
            req = urllib.request.Request(
                server.url.rstrip("/") + path, data=data, headers=headers, method=method,
            )
            try:
                with urllib.request.urlopen(req) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read())

        code, saved = call("/api/board/save-match", {})
        assert code == 200 and saved["viewer"] == f"/matches#id={saved['matchId']}"
        assert Path(saved["path"]).is_file()
        code, listing = call("/api/matches")
        assert code == 200 and listing["matches"][0]["source"]["kind"] == "ranked_entry"
        assert listing["matches"][0]["hasCtsBelief"] and listing["matches"][0]["format"] == "cts"
        code, detail = call(f"/api/matches/{saved['matchId']}")
        assert code == 200 and detail["match"]["ctsBeliefSummary"]["schema"] == "pokeuraou-cts-belief-v1"
        assert [p["turn"] for p in detail["evalCurve"]] == [1]
        code, direct = call("/api/board/match")
        assert code == 200 and direct["schema"] == SCHEMA_V2
        for page, marker in (("matches", b"matches.js"), ("matches.js", b"/api/matches"),
                             ("matches.css", b".kv-curve"), ("position", b"saveKifu"),
                             ("ranked-position.js", b"/api/board/save-match")):
            with urllib.request.urlopen(f"{server.url}{page}") as resp:
                assert marker in resp.read()
        assert call(f"/api/matches/{saved['matchId']}", method="DELETE")[0] == 200
        assert call("/api/matches")[1]["matches"] == []
    finally:
        server.close()
    # Without a place to save, the screen says so.
    bare = _ranked_app(world)
    bare.board.start([0, 1, 2, 3], OPP[:2], [])
    from pokeuraou.rankedentry import RankedError

    with pytest.raises(RankedError, match="保存先"):
        bare.save_match()


# ------------------------------------------------------------------------------ the analysis service


def test_the_service_serves_every_source_with_its_curve_and_belief(reg, world, tmp_path) -> None:  # noqa: ANN001
    service = _service(reg, tmp_path)
    app = _ranked_app(world)
    _walk(app.board)
    ranked = app.board.export_match(evidence=False)
    human = {**_record(reg), "human": {"side": 0, "inputs": []}, "gameIndex": 0}
    for payload in (_transcript_line(reg), human, {"match": ranked}, _record(reg)):
        st, res = service.handle_http("POST", "/api/matches/import", json.dumps(payload).encode())
        assert st == 200 and res["match"]["schema"] == SCHEMA_V2 and res["evalCurve"]
    st, listing = service.handle_http("GET", "/api/matches", b"")
    assert st == 200
    kinds = sorted(m["source"]["kind"] for m in listing["matches"])
    assert kinds == ["human_play", "ranked_entry", "selfplay", "time_match"]
    by_kind = {m["source"]["kind"]: m for m in listing["matches"]}
    assert by_kind["ranked_entry"]["hasCtsBelief"]
    assert by_kind["ranked_entry"]["sourceLabel"] == "ランクマ検討"
    assert by_kind["time_match"]["hasAivat"] and by_kind["time_match"]["winRates"] == [0.42, 0.71]
    st, detail = service.handle_http("GET", f"/api/matches/{by_kind['ranked_entry']['id']}", b"")
    assert st == 200 and detail["source"]["kind"] == "ranked_entry"
    assert detail["match"]["ctsBeliefSummary"]["species"]["tyranitar"]["items"][0]["id"] == "lifeorb"
    assert detail["evalCurve"][1]["value"] == 0.57
    st, detail = service.handle_http("GET", f"/api/matches/{by_kind['time_match']['id']}", b"")
    assert detail["evalCurve"][0]["aivat"] == {"chance": 0.03, "action": -0.02}
    # The same id imported again gets a fresh one; the first is not overwritten.
    st, again = service.handle_http("POST", "/api/matches/import", json.dumps({"match": ranked}).encode())
    assert st == 200 and again["matchId"] != ranked["id"]
    # Not a kifu: refused (the server answers 400).
    with pytest.raises(ValueError, match="pokeuraou-match-v2"):
        service.handle_http("POST", "/api/matches/import", b'{"hello": 1}')
    # The old routes answer as before.
    assert service.handle_http("GET", "/api/matches/nope", b"")[0] == 404
    assert service.handle_http("DELETE", "/api/matches/nope", b"")[0] == 404


def test_an_old_match_file_is_normalised_without_losing_anything(reg) -> None:  # noqa: ANN001
    old = {"schema": SCHEMA_V2, "id": "20260101-000000-000000-abcdef-live",
           "recordedAt": "2026-01-01T00:00:00+09:00", "format": "cts", "ownSix": [], "foeSix": [],
           "decisions": [{"turn": 1, "kind": "move"}], "ctsOverrides": {"x": {}}}
    match = normalize_match_v2(copy.deepcopy(old), reg=reg)
    assert match["source"] == {"kind": "live"} and match["createdAt"] == old["recordedAt"]
    assert match["ctsOverrides"] == {"x": {}} and match["format"] == "cts"
    assert match["decisions"][0]["boardDisplay"] == {"slots": {}, "field": []}
    taken = convert_any(old, reg, taken=lambda mid: True)
    assert taken["id"] != old["id"] and taken["source"]["kind"] == "live"


def test_the_viewer_is_served_behind_the_token_and_parses(reg, tmp_path) -> None:  # noqa: ANN001
    service = _service(reg, tmp_path)
    server = liveview.LiveServer("127.0.0.1", 0, on_http=lambda m, p, b: service.handle_http(m, p, b),
                                 api_token="secret").start()
    try:
        for page, marker in (("matches", b"matches.js"), ("matches.js", b"ctsBeliefSummary"),
                             ("matches.css", b".kv-cts")):
            with urllib.request.urlopen(f"{server.url}{page}") as resp:
                assert marker in resp.read()
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(f"{server.url}api/matches")
        assert refused.value.code == 403
        req = urllib.request.Request(f"{server.url}api/matches", headers={liveview.TOKEN_HEADER: "secret"})
        with urllib.request.urlopen(req) as resp:
            assert json.loads(resp.read())["matches"] == []
    finally:
        server.close()
    node = shutil.which("node")
    if node is not None:
        for name in ("matches.js", "ranked-position.js"):
            done = subprocess.run([node, "--check", str(ROOT / "src" / "pokeuraou" / "web" / name)],
                                  capture_output=True, check=False)
            assert done.returncode == 0, done.stderr.decode("utf-8", "replace")


def test_review_fixes_security_and_corrupt_match_resilience(reg, world, tmp_path) -> None:  # noqa: ANN001
    """Regression checks for Phase B-2B review findings (XSS, CSRF Content-Type, corrupt files)."""
    from pokeuraou.match_store import MatchStore
    from pokeuraou.rankedweb import RankedServer

    # M1: matches.js escapes playedRank, likelihood, cand.index, and evidence counts.
    js = (ROOT / "src" / "pokeuraou" / "web" / "matches.js").read_text(encoding="utf-8")
    assert "${a.playedRank}" not in js
    assert "${e.likelihood[0]}" not in js and "${e.likelihood[1]}" not in js
    assert 'data-cand="${c.index}"' not in js
    assert "${ev.speed || 0}" not in js and "${ev.damage || 0}" not in js

    # M2: ranked server rejects non-JSON Content-Type on POST (415) so cross-origin no-cors fails.
    app = _ranked_app(world, match_target=tmp_path / "matches")
    app.board.start([0, 1, 2, 3], OPP[:2], [])
    server = RankedServer(app, "127.0.0.1", 0).start()
    try:
        req = urllib.request.Request(
            server.url.rstrip("/") + "/api/matches/import",
            data=b'{"schema": "pokeuraou-match-v2"}',
            headers={"Content-Type": "text/plain"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as err:
            urllib.request.urlopen(req)
        assert err.value.code == 415
    finally:
        server.close()

    # SF3 & SF4: malformed searchValue / turn fails import BEFORE writing any file, and a corrupt
    # file already on disk does not break MatchStore.list_summaries().
    service = _service(reg, tmp_path / "svc")
    bad = {"schema": SCHEMA_V2, "id": "bad-search-value", "decisions": [{"turn": 1, "searchValue": "x"}]}
    with pytest.raises(ValueError):
        service.handle_http("POST", "/api/matches/import", json.dumps(bad).encode())
    assert list((tmp_path / "svc" / "matches").glob("*.json")) == []

    store = MatchStore(tmp_path / "svc" / "matches")
    corrupt = {"schema": SCHEMA_V2, "id": "corrupt", "decisions": [{"turn": 1, "searchValue": "x"}]}
    (store.root / "corrupt.json").write_bytes(json.dumps(corrupt).encode())
    good = _record(reg)
    st, saved = service.handle_http("POST", "/api/matches/import", json.dumps(good).encode())
    assert st == 200
    listed = store.list_summaries()
    assert [m["id"] for m in listed] == [saved["matchId"]]
