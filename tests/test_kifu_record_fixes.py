"""IKA-479 review fixes in the video kifu -> record path (W2): each test failed before the fix."""

from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
from pathlib import Path

import pytest

from pokeuraou.kifu_to_record import kifu_to_record
from pokeuraou.position import Position, validate_position
from pokeuraou.regulation import load_regulation
from pokeuraou.video_kifu import RegulationDict, parse_message_event

ROOT = Path(__file__).resolve().parents[1]


def _reg():
    return load_regulation("gen9championsvgc2026regmc")


def _kifu() -> dict:
    return {
        "kind": "pokecam-kifu",
        "version": 1,
        "sourceVideo": "fixes.mp4",
        "result": None,
        "ally": {
            "six": ["whimsicott", "garchomp", "floetteeternal", "charizard", "kingambit", "basculegion"],
            "pick": [5, 0, 2, 1],
            "seen": ["basculegion", "whimsicott"],
            "maxHp": {},
            "observed": {},
        },
        "opponent": {
            "six": ["charizard", "gardevoir", "raichu", "greninja", "gengar", "steelix"],
            "seen": ["steelix", "greninja"],
            "observed": {},
        },
        "turns": [
            {
                "turn": 1,
                "boardStart": {
                    "slots": {
                        "ally_left": {"species": "basculegion"},
                        "ally_right": {"species": "whimsicott"},
                        "opp_left": {"species": "steelix", "hpPercent": 100},
                        "opp_right": {"species": "greninja", "hpPercent": 100},
                    },
                    "fieldBanner": [],
                },
                "events": [],
            },
            {
                "turn": 2,
                "boardStart": {
                    "slots": {
                        "ally_left": {"species": "basculegion"},
                        "ally_right": {"species": "whimsicott"},
                        "opp_left": {"species": "steelix", "hpPercent": 100},
                        "opp_right": {"species": "greninja", "hpPercent": 100},
                    },
                    "fieldBanner": [],
                },
                "events": [],
            },
        ],
        "warnings": [],
    }


# ------------------------------------------------------------------ M2: win / lose


def test_lost_match_message_reads_as_lose() -> None:
    rdict = RegulationDict(_reg())
    lose = parse_message_event("勝負に負けた！", rdict, ally_roster=[], foe_roster=[], t_sec=1.0)
    win = parse_message_event("勝負に勝った！", rdict, ally_roster=[], foe_roster=[], t_sec=1.0)
    assert [e.get("result") for e in lose if e["kind"] == "match-end"] == ["lose"]
    assert [e.get("result") for e in win if e["kind"] == "match-end"] == ["win"]


# ------------------------------------------------------------------ S1: hp 0 is a faint


def test_hp_zero_read_marks_the_pokemon_fainted() -> None:
    reg = _reg()
    kifu = _kifu()
    # The bar reads empty but OCR missed the faint message; next turn's plate is gone.
    kifu["turns"][0]["events"] = [
        {"t": 1.0, "kind": "hp-observed", "side": "opponent", "species": "steelix", "hpPercent": 0}
    ]
    del kifu["turns"][1]["boardStart"]["slots"]["opp_left"]
    rec = kifu_to_record(kifu, reg)
    pos = Position.from_json(rec["decisions"][1]["position"])
    steelix = next(m for m in pos.sides[1].pokemon if m.base_species == "steelix")
    assert steelix.hp == 0
    assert steelix.fainted
    assert validate_position(pos, reg.meta.active_per_side) == []


# ------------------------------------------------------------------ S2: one Pokemon, two slots


def test_same_pokemon_in_both_slots_is_not_kept_twice() -> None:
    reg = _reg()
    kifu = _kifu()
    kifu["turns"][1]["boardStart"]["slots"]["ally_right"] = {"species": "basculegion"}
    rec = kifu_to_record(kifu, reg)
    pos = Position.from_json(rec["decisions"][1]["position"])
    active = [i for i in pos.sides[0].active if i is not None]
    assert len(active) == len(set(active))
    assert validate_position(pos, reg.meta.active_per_side) == []
    assert any("どちらも basculegion" in n for n in rec["notes"])


def test_every_reconstructed_position_is_checked() -> None:
    reg = _reg()
    rec = kifu_to_record(copy.deepcopy(_kifu()), reg)
    for dec in rec["decisions"]:
        assert validate_position(Position.from_json(dec["position"]), reg.meta.active_per_side) == []


# ------------------------------------------------------------------ S15: VLM only when named


def _extract_video_module():
    spec = importlib.util.spec_from_file_location("extract_video_tool", ROOT / "tools" / "extract_video.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["extract_video_tool"] = mod
    spec.loader.exec_module(mod)
    return mod


def _ns(**kw: object) -> argparse.Namespace:
    base = {"vlm_provider": "none", "vlm_url": None, "vlm_model": None, "vlm_key_env": None}
    base.update(kw)
    return argparse.Namespace(**base)


def test_vlm_url_and_model_without_a_provider_send_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _extract_video_module()
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-should-not-leave")
    assert mod.build_vlm(_ns()) is None
    with pytest.raises(SystemExit):
        mod.build_vlm(_ns(vlm_url="http://example.invalid/v1", vlm_model="m"))


def test_openai_vlm_sends_no_key_unless_named(monkeypatch: pytest.MonkeyPatch) -> None:
    mod = _extract_video_module()
    monkeypatch.setenv("OPENROUTER_API_KEY", "secret-should-not-leave")
    monkeypatch.setenv("MY_VLM_KEY", "named-key")
    bare = mod.build_vlm(_ns(vlm_provider="openai", vlm_url="http://example.invalid/v1", vlm_model="m"))
    assert bare is not None and bare.api_key == ""
    named = mod.build_vlm(
        _ns(
            vlm_provider="openai",
            vlm_url="http://example.invalid/v1",
            vlm_model="m",
            vlm_key_env="MY_VLM_KEY",
        )
    )
    assert named.api_key == "named-key"
    assert "named-key" not in repr(named)
