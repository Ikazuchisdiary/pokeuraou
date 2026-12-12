"""Tests for local video kifu parsing, CTS/OTS record conversion, and inline analysis loading."""

from __future__ import annotations

import json
from pathlib import Path

from pokeuraou import analysis
from pokeuraou.actions import side_actions
from pokeuraou.kifu_to_record import (
    kifu_to_record,
    load_pokecam_party,
    parse_pokepaste,
    pokecam_live_to_record,
    write_record_jsonl,
)
from pokeuraou.position import Position
from pokeuraou.regulation import load_regulation
from pokeuraou.video_kifu import (
    AnthropicVlm,
    RegulationDict,
    normalize_ocr_ja,
    parse_ally_hp,
    parse_banner_event,
    parse_field_banner,
    parse_message_event,
    parse_opp_hp_percent,
)


def _reg():
    return load_regulation("gen9championsvgc2026regmc")


def test_normalize_and_fuzzy_dictionary() -> None:
    reg = _reg()
    rdict = RegulationDict(reg)
    assert normalize_ocr_ja("工 ル フ ー ン") == "えるふーん"
    roster = ["whimsicott", "basculegion", "floetteeternal", "charizard", "gardevoir", "greninja", "steelix"]
    assert rdict.match_species("工 ル フ ー ン", roster=roster) == "whimsicott"
    assert rdict.match_species("グ ッ コ ウ ガ", roster=roster) == "greninja"
    assert rdict.match_species("ハ ガ ネ ル", roster=roster) == "steelix"
    assert rdict.match_species("リ グ ー ド ン", roster=roster) == "charizard"
    assert rdict.match_species("フ ラ エ ッ テ") == "floetteeternal"
    assert rdict.find_move_in_text("イ タ イ ト ウ の ウ 工 ー プ タ ッ ク ル /") == "wavecrash"
    assert rdict.find_move_in_text("あ い て 相 手 の ハ ガ ネ ル の へ ヒ ー ホ ン バ ー /") == "heavyslam"
    assert rdict.find_ability_in_text("ハ ガ ネ ー ル の が ん し よ う") == "sturdy"
    assert rdict.find_item_in_text("工 ル フ ー ン の き あ い の タ ス キ") == "focussash"


def test_hp_and_field_banner_parsers() -> None:
    assert parse_ally_hp("165 /165", bar_pct=100.0) == (165, 165)
    assert parse_ally_hp("| /137", bar_pct=0.0) == (1, 137)
    assert parse_ally_hp("0/199", bar_pct=0.0) == (0, 199)
    assert parse_opp_hp_percent("100%", bar_pct=99.6, bar_color="g") == 100
    assert parse_opp_hp_percent("45%", bar_pct=45.9, bar_color="g") == 45
    assert parse_opp_hp_percent("", bar_pct=0.0, bar_color="0") == 0

    fb = parse_field_banner("お い か せ 状 態 2 / 4")
    assert fb == [{"effect": "tailwind", "remaining": 2, "total": 4}]


def test_message_and_banner_parsers() -> None:
    reg = _reg()
    rdict = RegulationDict(reg)
    ally = ["whimsicott", "basculegion", "floetteeternal", "garchomp"]
    foe = ["steelix", "greninja", "charizard", "gardevoir"]

    ev_tw = parse_message_event(
        "工 ル フ ー ン の お い か せ /", rdict, ally_roster=ally, foe_roster=foe, t_sec=114.0
    )
    assert any(e["kind"] == "move" and e["move"] == "tailwind" and e["side"] == "ally" for e in ev_tw)
    assert any(e["kind"] == "field" and e["effect"] == "tailwind" and e["active"] is True for e in ev_tw)

    ev_prot = parse_message_event(
        "工 ル フ ー ン は 攻 撃 か ら 身 を 守 っ た /", rdict, ally_roster=ally, foe_roster=foe, t_sec=283.0
    )
    assert ev_prot[0]["kind"] == "protected"
    assert not any(e["kind"] == "move" for e in ev_prot)

    ev_type = parse_message_event(
        "あ い て 相 手 の グ ッ コ ウ ガ は く さ タ イ プ に な っ た /",
        rdict,
        ally_roster=ally,
        foe_roster=foe,
        t_sec=139.5,
    )
    assert ev_type[0]["kind"] == "type-change"
    assert ev_type[0]["types"] == ["Grass"]

    ev_ban = parse_banner_event(
        "ハ ガ ネ ー ル の が ん し よ う", "opponent", rdict, roster=foe, t_sec=128.0
    )
    assert ev_ban is not None
    assert ev_ban["kind"] == "ability" and ev_ban["ability"] == "sturdy" and ev_ban["side"] == "opponent"

    # Interleaved 2-line OCR where move text splits the species name
    ev_inter = parse_message_event(
        "あ い て 相 手 の ハ ガ ネ へ ヒ ー ホ ン バ ー / ル の",
        rdict,
        ally_roster=ally,
        foe_roster=foe,
        t_sec=152.0,
    )
    assert ev_inter[0]["kind"] == "move"
    assert ev_inter[0]["species"] == "steelix"
    assert ev_inter[0]["move"] == "heavyslam"


def test_kifu_to_record_and_inline_analysis_load(tmp_path: Path) -> None:
    reg = _reg()
    kifu = {
        "kind": "pokecam-kifu",
        "version": 1,
        "regulation": reg.meta.format_id,
        "sourceVideo": "sample.mp4",
        "result": "win",
        "ally": {
            "six": ["whimsicott", "garchomp", "floetteeternal", "charizard", "kingambit", "basculegion"],
            "pick": [5, 0, 2, 1],
            "seen": ["basculegion", "whimsicott", "floetteeternal"],
            "maxHp": {"basculegion": 199, "whimsicott": 137, "floetteeternal": 165},
            "observed": {
                "basculegion": {
                    "species": "basculegion",
                    "moves": ["wavecrash"],
                    "ability": None,
                    "item": "lifeorb",
                    "mega": False,
                },
                "whimsicott": {
                    "species": "whimsicott",
                    "moves": ["tailwind", "moonblast", "protect"],
                    "ability": None,
                    "item": "focussash",
                    "mega": False,
                },
                "floetteeternal": {
                    "species": "floetteeternal",
                    "moves": ["dazzlinggleam"],
                    "ability": "fairyaura",
                    "item": "floettite",
                    "mega": True,
                },
            },
        },
        "opponent": {
            "six": ["charizard", "gardevoir", "raichu", "greninja", "gengar", "steelix"],
            "seen": ["steelix", "greninja", "charizard", "gardevoir"],
            "observed": {
                "steelix": {
                    "species": "steelix",
                    "moves": ["heavyslam"],
                    "ability": "sturdy",
                    "item": None,
                    "mega": False,
                },
                "greninja": {
                    "species": "greninja",
                    "moves": ["grassknot"],
                    "ability": "protean",
                    "item": "greninjite",
                    "mega": True,
                },
                "charizard": {
                    "species": "charizard",
                    "moves": ["flamecharge", "flareblitz"],
                    "ability": None,
                    "item": None,
                    "mega": False,
                },
                "gardevoir": {
                    "species": "gardevoir",
                    "moves": ["shadowball"],
                    "ability": None,
                    "item": None,
                    "mega": False,
                },
            },
        },
        "turns": [
            {
                "turn": 1,
                "selectTime": 98.0,
                "boardStart": {
                    "slots": {
                        "ally_left": {"species": "basculegion", "hp": 199, "maxhp": 199},
                        "ally_right": {"species": "whimsicott", "hp": 137, "maxhp": 137},
                        "opp_left": {"species": "steelix", "hpPercent": 100},
                        "opp_right": {"species": "greninja", "hpPercent": 100},
                    },
                    "fieldBanner": [],
                },
                "events": [
                    {"t": 112.0, "kind": "mega", "side": "opponent", "species": "greninja"},
                    {"t": 114.0, "kind": "move", "side": "ally", "species": "whimsicott", "move": "tailwind"},
                    {"t": 118.0, "kind": "field", "effect": "tailwind", "active": True, "side": "ally"},
                    {
                        "t": 120.5,
                        "kind": "move",
                        "side": "ally",
                        "species": "basculegion",
                        "move": "wavecrash",
                    },
                    {
                        "t": 137.0,
                        "kind": "move",
                        "side": "opponent",
                        "species": "greninja",
                        "move": "grassknot",
                    },
                    {
                        "t": 139.5,
                        "kind": "type-change",
                        "side": "opponent",
                        "species": "greninja",
                        "types": ["Grass"],
                    },
                    {"t": 147.5, "kind": "faint", "side": "ally", "species": "basculegion"},
                    {
                        "t": 152.0,
                        "kind": "move",
                        "side": "opponent",
                        "species": "steelix",
                        "move": "heavyslam",
                    },
                    {
                        "t": 162.5,
                        "kind": "item",
                        "side": "ally",
                        "species": "whimsicott",
                        "item": "focussash",
                        "consumed": True,
                    },
                    {
                        "t": 170.0,
                        "kind": "switch",
                        "side": "ally",
                        "species": "floetteeternal",
                        "direction": "in",
                    },
                ],
            },
            {
                "turn": 2,
                "selectTime": 175.0,
                "boardStart": {
                    "slots": {
                        "ally_left": {"species": "floetteeternal", "hp": 165, "maxhp": 165},
                        "ally_right": {"species": "whimsicott", "hp": 1, "maxhp": 137},
                        "opp_left": {"species": "steelix", "hpPercent": 1},
                        "opp_right": {"species": "greninja", "hpPercent": 100},
                    },
                    "fieldBanner": [{"effect": "tailwind", "remaining": 3, "total": 4}],
                },
                "events": [
                    {"t": 206.5, "kind": "mega", "side": "ally", "species": "floetteeternal"},
                    {
                        "t": 211.5,
                        "kind": "move",
                        "side": "ally",
                        "species": "whimsicott",
                        "move": "moonblast",
                    },
                    {
                        "t": 219.0,
                        "kind": "move",
                        "side": "ally",
                        "species": "floetteeternal",
                        "move": "dazzlinggleam",
                    },
                ],
            },
        ],
        "warnings": [],
    }

    rec_live = kifu_to_record(kifu, reg, view="live")
    rec_post = kifu_to_record(kifu, reg, view="postgame")
    assert rec_live["information"] == "hidden-bench"
    assert rec_post["information"] == "open"
    assert len(rec_live["decisions"]) == 2

    # Turn 2 position must preserve Mega Greninja, Grass type, Tailwind 3 turns, Whimsicott 1 HP
    pos2 = Position.from_json(rec_live["decisions"][1]["position"])
    assert pos2.sides[0].has_side_condition("tailwind")
    assert pos2.sides[0].side_condition("tailwind").duration == 3  # type: ignore[union-attr]
    assert pos2.sides[1].mega_used is True
    assert side_actions(reg, pos2, 0)
    assert side_actions(reg, pos2, 1)

    # Round-trip through analysis.load_games with inline teamSheets
    jsonl = tmp_path / "kifu.jsonl"
    write_record_jsonl(jsonl, [rec_live, rec_post])
    games = analysis.load_games(jsonl, reg=reg)
    assert len(games) == 2
    assert games[0].teams is not None
    assert len(games[0].teams[0].sets) == 6
    assert len(games[0].teams[1].sets) == 6
    assert len(games[0].points) == 2


def test_pokecam_party_and_paste_loaders(tmp_path: Path) -> None:
    reg = _reg()
    party_json = tmp_path / "party.json"
    party_json.write_bytes(
        json.dumps(
            [
                {
                    "speciesNameEn": "Whimsicott",
                    "nature": "Timid",
                    "ability": "いたずらごころ",
                    "item": "きあいのタスキ",
                    "statBonus": {"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32},
                    "moves": ["ムーンフォース", "おいかぜ", "アンコール", "まもる"],
                }
            ],
            ensure_ascii=False,
        ).encode("utf-8")
    )
    roster = load_pokecam_party(party_json, reg)
    assert len(roster.sets) == 1
    s = roster.sets[0]
    assert s.species == "whimsicott"
    assert s.ability == "prankster"
    assert s.item == "focussash"
    assert s.sp["spe"] == 32
    assert "tailwind" in s.moves

    paste = """Charizard @ Charizardite Y
Ability: Blaze
Timid Nature
EVs: 4 HP / 252 SpA / 252 Spe
- Heat Wave
- Protect
"""
    parsed = parse_pokepaste(paste, reg)
    assert len(parsed) == 1
    assert parsed[0].species == "charizard"
    assert parsed[0].item == "charizarditey"
    assert parsed[0].sp["spe"] == 32


def test_anthropic_vlm_request_shape(monkeypatch) -> None:  # noqa: ANN001
    captured: dict[str, object] = {}

    class _Resp:
        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"content": [{"type": "text", "text": '["Charizard", "Gardevoir"]'}]}).encode(
                "utf-8"
            )

    def fake_urlopen(req, timeout=0):  # noqa: ANN001
        captured["url"] = req.full_url
        captured["headers"] = {k.lower(): v for k, v in req.header_items()}
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _Resp()

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    client = AnthropicVlm(api_key="sk-ant-test")
    out = client.ask_image(b"\x89PNG\r\n\x1a\n", "identify")
    assert out == '["Charizard", "Gardevoir"]'
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    headers = captured["headers"]
    assert isinstance(headers, dict)
    assert headers["x-api-key"] == "sk-ant-test"
    assert headers["anthropic-version"] == "2023-06-01"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["model"] == "claude-haiku-5-5"
    assert body["messages"][0]["content"][0]["type"] == "image"


def test_pokecam_live_http_bridge(tmp_path: Path) -> None:
    reg = _reg()
    payload = {
        "kind": "pokecam-live-snapshot",
        "turn": 2,
        "party": [
            {
                "speciesNameEn": "Whimsicott",
                "nature": "Timid",
                "ability": "いたずらごころ",
                "item": "きあいのタスキ",
                "statBonus": {"hp": 0, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32},
                "moves": ["ムーンフォース", "おいかぜ", "アンコール", "まもる"],
            },
            {
                "speciesNameEn": "Floette-Eternal",
                "nature": "Modest",
                "ability": "Fairy Aura",
                "item": "Floettite",
                "statBonus": {"hp": 12, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 22},
                "moves": ["マジカルシャイン", "ムーンフォース", "はめつのひかり", "まもる"],
            },
            {
                "speciesNameEn": "Basculegion",
                "nature": "Adamant",
                "ability": "Adaptability",
                "item": "Life Orb",
                "statBonus": {"hp": 4, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 30},
                "moves": ["ウェーブタックル", "おわりのだいち", "アクアジェット", "まもる"],
            },
            {
                "speciesNameEn": "Garchomp",
                "nature": "Jolly",
                "ability": "Rough Skin",
                "item": "Sitrus Berry",
                "statBonus": {"hp": 0, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 32},
                "moves": ["じしん", "ドラゴンクロー", "いわなだれ", "まもる"],
            },
        ],
        "allies": [
            {
                "speciesNameEn": "Floette-Eternal",
                "hpActual": 165,
                "hpMax": 165,
                "isActive": True,
                "isMega": True,
            },
            {"speciesNameEn": "Whimsicott", "hpActual": 1, "hpMax": 137, "isActive": True},
        ],
        "opponents": [
            {"speciesNameEn": "Gardevoir", "hpPercent": 45, "isActive": True, "moves": ["シャドーボール"]},
            {"speciesNameEn": "Charizard", "hpPercent": 67, "isActive": True, "boosts": {"spe": 1}},
            {"speciesNameEn": "Steelix", "hpPercent": 0, "isActive": False, "seen": True},
            {"speciesNameEn": "Greninja", "hpPercent": 0, "isActive": False, "seen": True},
        ],
        "field": {"weather": "None", "terrain": "None", "isTrickRoom": False},
        "tailwind": {"ally": True, "opponent": False},
        "foeOtsText": "",
    }
    rec = pokecam_live_to_record(payload, reg)
    assert rec["turns"] == 2
    pos = Position.from_json(rec["decisions"][0]["position"])
    assert pos.sides[0].has_side_condition("tailwind")
    assert pos.sides[0].mega_used is True
    assert side_actions(reg, pos, 0)
    assert side_actions(reg, pos, 1)

    # Verify Service.handle_http GET /api/live/health & POST /api/live without requiring socket access
    analyzer = analysis.Analyzer(
        reg, None, "hp-share", settings=analysis.Settings(rank_fill="refs2", width=16)
    )
    events: list[tuple[str, object]] = []

    class _DummyServer:
        def listener(self, kind: str, data: object) -> None:
            events.append((kind, data))

        def publish(self, event: object) -> None:
            events.append(("publish", event))

    service = analysis.Service(
        analyzer,
        _DummyServer(),  # type: ignore[arg-type]
        [analysis.Source("PokéCam ライブ", live=True)],
        matches_dir=tmp_path,
        live=True,
    )
    status, health = service.handle_http("GET", "/api/live/health", b"")
    assert status == 200
    assert health["ok"] is True

    status, pushed = service.handle_http("POST", "/api/live", json.dumps(payload).encode("utf-8"))
    assert status == 200
    assert pushed["ok"] is True
    assert pushed["turn"] == 2
    assert any(k == "catalogue" for k, _ in events)
    cmd = service.commands.get(timeout=2)
    assert cmd["cmd"] == "analyze"
    assert cmd["source"] == 0

    status, err = service.handle_http("POST", "/api/live", b"{not-json")
    assert status == 400
    assert err["ok"] is False


def test_match_v2_timeline_store_and_api(tmp_path: Path) -> None:
    from pokeuraou.match_store import SCHEMA_V2, MatchStore, build_match_v2

    reg = _reg()
    kifu = {
        "kind": "pokecam-kifu",
        "version": 1,
        "regulation": reg.meta.format_id,
        "sourceVideo": "battle-01.mp4",
        "result": "win",
        "ally": {
            "six": ["whimsicott", "garchomp", "floetteeternal", "charizard", "kingambit", "basculegion"],
            "pick": [5, 0, 1, 2],
            "seen": ["basculegion", "whimsicott", "floetteeternal"],
            "maxHp": {"basculegion": 199, "whimsicott": 137, "floetteeternal": 165},
            "observed": {
                "basculegion": {"species": "basculegion", "moves": ["wavecrash"], "item": "lifeorb"},
                "whimsicott": {"species": "whimsicott", "moves": ["tailwind"], "item": "focussash"},
            },
        },
        "opponent": {
            "six": ["charizard", "gardevoir", "raichu", "greninja", "gengar", "steelix"],
            "seen": ["steelix", "greninja"],
            "observed": {
                "steelix": {"species": "steelix", "moves": ["heavyslam"], "ability": "sturdy"},
                "greninja": {
                    "species": "greninja",
                    "moves": ["grassknot"],
                    "ability": "protean",
                    "mega": True,
                },
            },
        },
        "turns": [
            {
                "turn": 1,
                "boardStart": {
                    "slots": {
                        "ally_left": {"species": "basculegion", "hp": 199, "maxhp": 199, "rawName": "x"},
                        "ally_right": {"species": "whimsicott", "hp": 137, "maxhp": 137},
                        "opp_left": {"species": "steelix", "hpPercent": 100, "barPct": 99.6},
                        "opp_right": {"species": "greninja", "hpPercent": 100, "barPct": 99.6},
                    },
                    "fieldBanner": [],
                },
                "events": [
                    {"t": 1.0, "kind": "mega", "side": "opponent", "species": "greninja"},
                    {"t": 2.0, "kind": "move", "side": "ally", "species": "basculegion", "move": "wavecrash"},
                    {
                        "t": 3.0,
                        "kind": "hp-observed",
                        "side": "opponent",
                        "species": "steelix",
                        "hpPercent": 1,
                    },
                    {
                        "t": 3.2,
                        "kind": "ability",
                        "side": "opponent",
                        "species": "steelix",
                        "ability": "sturdy",
                    },
                    {"t": 3.4, "kind": "endured", "side": "opponent", "species": "steelix"},
                    {
                        "t": 3.6,
                        "kind": "ability",
                        "side": "opponent",
                        "species": "steelix",
                        "ability": "sturdy",
                    },
                    {"t": 4.0, "kind": "recoil", "side": "ally", "species": "basculegion"},
                    {
                        "t": 4.2,
                        "kind": "hp-observed",
                        "side": "ally",
                        "species": "basculegion",
                        "hp": 139,
                        "maxhp": 199,
                    },
                    {"t": 5.0, "kind": "other", "side": None, "species": None, "raw": "noise"},
                    {"t": 6.0, "kind": "faint", "side": "ally", "species": "basculegion"},
                    {
                        "t": 7.0,
                        "kind": "switch",
                        "side": "ally",
                        "species": "floetteeternal",
                        "direction": "in",
                    },
                ],
            }
        ],
        "warnings": [],
    }
    match = build_match_v2(kifu, reg, match_id="test-match-1")
    assert match["schema"] == SCHEMA_V2
    assert match["id"] == "test-match-1"
    assert match["names"]["species"]["floetteeternal"] == "フラエッテ"
    tl = match["decisions"][0]["timeline"]
    assert tl[0]["kind"] == "mega"
    assert tl[0]["to"] == "greninjamega"
    assert tl[1]["kind"] == "action"
    assert tl[1]["move"] == "wavecrash"
    # Duplicate sturdy dropped, recoil+hp merged, noise dropped
    eff_kinds = [e["kind"] for e in tl[1]["effects"]]
    assert eff_kinds.count("ability") == 1
    assert "other" not in eff_kinds
    recoil_eff = next(e for e in tl[1]["effects"] if e["kind"] == "recoil")
    assert recoil_eff["hp"] == 139
    assert tl[-1] == {
        "kind": "switch",
        "side": "ally",
        "actor": "floetteeternal",
        "direction": "in",
        "reason": "faint",
        # Basculegion fainted on the left: the one open slot (S2).
        "slot": 0,
    }

    # Verify MatchStore + direct load_games compatibility + Service HTTP API
    store = MatchStore(tmp_path)
    saved = store.save(match)
    loaded_games = analysis.load_games(saved, reg=reg)
    assert len(loaded_games) == 1
    assert len(loaded_games[0].points) == 1

    from pokeuraou import liveview

    class _DummyServer:
        wire = liveview.Wire()

        def listener(self, kind: str, data: object) -> None:
            del kind, data

        def begin_run(self) -> None:
            pass

        def status(self, frame: bytes) -> None:
            del frame

    analyzer = analysis.Analyzer(
        reg, None, "hp-share", settings=analysis.Settings(rank_fill="refs2", width=16)
    )
    service = analysis.Service(
        analyzer,
        _DummyServer(),  # type: ignore[arg-type]
        [analysis.Source("PokéCam ライブ", live=True)],
        matches_dir=tmp_path,
        max_steps=2,
        auto_seconds=0.5,
    )
    st, listing = service.handle_http("GET", "/api/matches", b"")
    assert st == 200
    assert len(listing["matches"]) == 1
    assert listing["matches"][0]["id"] == "test-match-1"

    st, detail = service.handle_http("GET", "/api/matches/test-match-1", b"")
    assert st == 200
    assert detail["match"]["schema"] == SCHEMA_V2

    st, queued = service.handle_http("POST", "/api/matches/test-match-1/analyze", b'{"seconds": 0.5}')
    assert st == 200
    assert queued["queued"] == 1
    cmd = service.commands.get(timeout=2)
    assert cmd["cmd"] == "analyze-match"
    service.analyze_match_turn(cmd)

    updated = store.get("test-match-1")
    assert updated is not None
    assert updated["analysisStatus"] == "done"
    assert updated["decisions"][0]["analysis"]["winRate"] is not None
    assert len(updated["decisions"][0]["analysis"]["topChoices"]) >= 1

    st, deleted = service.handle_http("DELETE", "/api/matches/test-match-1", b"")
    assert st == 200
    assert deleted["ok"] is True
    assert store.get("test-match-1") is None
