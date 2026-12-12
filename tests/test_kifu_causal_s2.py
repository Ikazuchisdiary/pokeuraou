"""The live CTS kifu view is causal, and the match timeline is structured (S2).

A move, item and ability the opponent shows first on turn 3 must not reach turn 1's
position or the opponent's sheet in the live view (it did: the sets were completed once from
the whole match), while the postgame view keeps them from turn 1. The timeline carries the
field effects' scopes and the switch-ins' slots, and says so with ``seenVersion`` 2.
"""

from __future__ import annotations

import copy

import pytest

from pokeuraou import kifu_verify
from pokeuraou.actions import MoveAction, side_actions
from pokeuraou.cts_likelihood import extract_match_evidence
from pokeuraou.kifu_to_record import kifu_to_record
from pokeuraou.match_store import build_match_v2, build_turn_timeline, field_scope
from pokeuraou.position import Position

#: Revealed only on turn 3 (and unlikely in any prior): Haze, Iron Ball, Battle Bond.
LATE_MOVE, LATE_ITEM, LATE_ABILITY = "haze", "ironball", "battlebond"


def _board(ally: tuple[str, str], opp: tuple[str, str]) -> dict:
    return {
        "slots": {
            "ally_left": {"species": ally[0]},
            "ally_right": {"species": ally[1]},
            "opp_left": {"species": opp[0], "hpPercent": 100},
            "opp_right": {"species": opp[1], "hpPercent": 100},
        },
        "fieldBanner": [],
    }


def _kifu() -> dict:
    ev = lambda **kw: {"t": 0.0, **kw}  # noqa: E731
    return {
        "kind": "pokecam-kifu",
        "version": 1,
        "sourceVideo": "causal.mp4",
        "result": "win",
        "ally": {
            "six": ["whimsicott", "garchomp", "floetteeternal", "charizard", "kingambit", "basculegion"],
            "pick": [5, 0, 1, 3],
            "seen": ["basculegion", "whimsicott", "garchomp"],
            "maxHp": {},
            "observed": {},
        },
        "opponent": {
            "six": ["steelix", "greninja", "gengar", "charizard", "gardevoir", "raichu"],
            "seen": ["steelix", "greninja", "gengar"],
            # The whole match's summary (what the postgame view reads from turn 1).
            "observed": {
                "greninja": {"moves": ["darkpulse", "raindance", LATE_MOVE], "ability": LATE_ABILITY,
                             "item": LATE_ITEM},
                "steelix": {"moves": ["ironhead"]},
                "gengar": {"moves": ["trickroom"]},
            },
        },
        "turns": [
            {
                "turn": 1,
                "boardStart": _board(("basculegion", "whimsicott"), ("steelix", "greninja")),
                "events": [
                    ev(kind="move", side="ally", species="whimsicott", move="tailwind"),
                    ev(kind="field", side="ally", effect="tailwind", active=True),
                    ev(kind="move", side="opponent", species="greninja", move="darkpulse"),
                    ev(kind="move", side="opponent", species="steelix", move="ironhead"),
                ],
            },
            {
                "turn": 2,
                "boardStart": _board(("basculegion", "whimsicott"), ("steelix", "greninja")),
                "events": [
                    ev(kind="switch", side="ally", species="basculegion", direction="out"),
                    ev(kind="switch", side="ally", species="garchomp", direction="in"),
                    ev(kind="move", side="opponent", species="greninja", move="raindance"),
                    ev(kind="field", effect="raindance", active=True),
                    ev(kind="move", side="ally", species="whimsicott", move="moonblast"),
                    ev(kind="faint", side="opponent", species="steelix"),
                    ev(kind="switch", side="opponent", species="gengar", direction="in"),
                ],
            },
            {
                "turn": 3,
                "boardStart": _board(("garchomp", "whimsicott"), ("gengar", "greninja")),
                "events": [
                    ev(kind="ability", side="opponent", species="greninja", ability=LATE_ABILITY),
                    ev(kind="move", side="opponent", species="greninja", move=LATE_MOVE),
                    ev(kind="item", side="opponent", species="greninja", item=LATE_ITEM, consumed=False),
                    ev(kind="move", side="opponent", species="gengar", move="trickroom"),
                    ev(kind="field", effect="trickroom", active=True),
                ],
            },
            {
                "turn": 4,
                "boardStart": _board(("garchomp", "whimsicott"), ("gengar", "greninja")),
                "events": [],
            },
        ],
        "warnings": [],
    }


def _foe(pos_json: dict, species: str):  # noqa: ANN202
    pos = Position.from_json(pos_json)
    return next(m for m in pos.sides[1].pokemon if m.base_species == species)


def _sheet(rec: dict, species: str) -> dict:
    return next(m for m in rec["teamSheets"][1]["sheet"] if m["species"] == species)


def test_the_live_view_shows_a_late_reveal_only_from_the_turn_after_it(reg) -> None:  # noqa: ANN001
    rec = kifu_to_record(_kifu(), reg, view="live")
    first = _foe(rec["decisions"][0]["position"], "greninja")
    assert LATE_MOVE not in [ms.id for ms in first.moves]
    assert "darkpulse" not in [ms.id for ms in first.moves]  # used on turn 1, not known before it
    assert first.item != LATE_ITEM and first.base_item != LATE_ITEM
    assert first.ability != LATE_ABILITY
    sheet = _sheet(rec, "greninja")
    assert LATE_MOVE not in sheet["moves"] and sheet.get("item") != LATE_ITEM
    assert sheet.get("ability") != LATE_ABILITY

    # Turn 2 knows turn 1's Dark Pulse; turn 3 still not its own reveals.
    second = _foe(rec["decisions"][1]["position"], "greninja")
    assert "darkpulse" in [ms.id for ms in second.moves]
    third = _foe(rec["decisions"][2]["position"], "greninja")
    assert LATE_MOVE not in [ms.id for ms in third.moves] and third.item != LATE_ITEM

    fourth = _foe(rec["decisions"][3]["position"], "greninja")
    ids = [ms.id for ms in fourth.moves]
    assert LATE_MOVE in ids and "darkpulse" in ids and "raindance" in ids
    assert fourth.item == LATE_ITEM and fourth.ability == LATE_ABILITY
    # The live state is kept through the new set: a used move's PP is spent.
    dark = next(ms for ms in fourth.moves if ms.id == "darkpulse")
    assert dark.used and dark.pp == dark.maxpp - 1
    # Steelix fainted on turn 2 and stays fainted under its new set.
    steelix = _foe(rec["decisions"][3]["position"], "steelix")
    assert steelix.fainted and steelix.hp == 0


def test_the_postgame_view_still_reveals_the_whole_match_from_turn_one(reg) -> None:  # noqa: ANN001
    rec = kifu_to_record(_kifu(), reg, view="postgame")
    first = _foe(rec["decisions"][0]["position"], "greninja")
    assert LATE_MOVE in [ms.id for ms in first.moves]
    assert first.item == LATE_ITEM
    assert LATE_MOVE in _sheet(rec, "greninja")["moves"]


def test_field_scopes_and_switch_slots_are_structured(reg) -> None:  # noqa: ANN001
    match = build_match_v2(_kifu(), reg, view="live", verify=False)
    decs = match["decisions"]
    assert all(d["seenVersion"] == 2 for d in decs)

    def fields(dec: dict) -> list[dict]:
        out = []
        for node in dec["timeline"]:
            for eff in node.get("effects") or [node]:
                if eff.get("kind") == "field":
                    out.append(eff)
        return out

    assert [(f["effect"], f["scope"]) for f in fields(decs[0])] == [("tailwind", "side")]
    assert [(f["effect"], f["scope"]) for f in fields(decs[1])] == [("raindance", "weather")]
    assert [(f["effect"], f["scope"]) for f in fields(decs[2])] == [("trickroom", "pseudo")]
    switches = [n for n in decs[1]["timeline"] if n["kind"] == "switch"]
    by_actor = {n["actor"]: n for n in switches}
    assert by_actor["garchomp"]["slot"] == 0 and by_actor["garchomp"]["reason"] == "switch"
    assert by_actor["gengar"]["slot"] == 0 and by_actor["gengar"]["reason"] == "faint"

    # The structured record reads with the mid-turn evidence.
    seen, skipped = extract_match_evidence(match, reg, len(decs), mode="midturn")
    assert isinstance(seen, dict) and isinstance(skipped, list)


def test_a_switch_slot_is_left_out_when_it_cannot_be_told(reg) -> None:  # noqa: ANN001
    board = _board(("basculegion", "whimsicott"), ("steelix", "greninja"))
    both_out = [
        {"kind": "faint", "side": "opponent", "species": "steelix"},
        {"kind": "faint", "side": "opponent", "species": "greninja"},
        {"kind": "switch", "side": "opponent", "species": "gengar", "direction": "in"},
    ]
    node = next(n for n in build_turn_timeline(both_out, reg, board) if n["kind"] == "switch")
    assert "slot" not in node
    named = [{"kind": "switch", "side": "opponent", "species": "gengar", "direction": "in", "slot": "right"}]
    assert build_turn_timeline(named, reg, board)[0]["slot"] == 1
    # Without a start board nothing is deduced.
    one_out = [{"kind": "faint", "side": "opponent", "species": "steelix"}, both_out[2]]
    assert "slot" not in next(n for n in build_turn_timeline(one_out, reg) if n["kind"] == "switch")
    assert field_scope("electricterrain") == "terrain" and field_scope("snowscape") == "weather"
    assert field_scope("somethingelse") is None


def test_verification_checks_a_new_move_on_a_copy_and_keeps_the_record(reg) -> None:  # noqa: ANN001
    match = build_match_v2(_kifu(), reg, view="live", verify=False)
    dec = match["decisions"][2]
    before = copy.deepcopy(dec["position"])
    record_pos = Position.from_json(dec["position"])
    checked, revealed = kifu_verify._with_revealed(reg, record_pos, dec["timeline"])  # noqa: SLF001
    assert {"species": "greninja", "move": LATE_MOVE} in revealed
    assert dec["position"] == before
    greninja = next(m for m in checked.sides[1].pokemon if m.base_species == "greninja")
    assert LATE_MOVE in [ms.id for ms in greninja.moves]
    assert LATE_MOVE not in [ms.id for ms in _foe(dec["position"], "greninja").moves]

    with_haze = next(a for a in side_actions(reg, checked, 1)
                     if any(isinstance(s, MoveAction) and s.move_id == LATE_MOVE for s in a.slots))
    # The slot Haze was put in means another move (or nothing) on the record's position.
    assert not kifu_verify._same_action_on(reg, record_pos, 1, with_haze)  # noqa: SLF001
    plain = next(a for a in side_actions(reg, record_pos, 1)
                 if all(isinstance(s, MoveAction) for s in a.slots))
    assert kifu_verify._same_action_on(reg, record_pos, 1, plain)  # noqa: SLF001


def test_the_port_checks_a_turn_with_a_new_move_and_keeps_the_record_s_slots(reg) -> None:  # noqa: ANN001
    """Turn 3's Haze and Trick Room are on no guessed set: the port plays the turn on a copy
    with them, our choice is taken, the opponent's (a slot the record fills otherwise) not."""
    match = build_match_v2(_kifu(), reg, view="live", verify=True)
    dec = match["decisions"][2]
    ver = dec["verify"]
    assert {"species": "greninja", "move": LATE_MOVE} in ver["revealed"]
    assert ver["status"] in ("exact", "cts-plausible")
    assert ver["foeChoiceOnRecord"] is False
    assert dec["ownChosen"] == ver["ownChoice"]
    assert dec["foeChosen"] is None
    # Turn 4 shows nothing new: its choices are the port's on the record's own position.
    last = match["decisions"][3]
    assert "revealed" not in last["verify"] and last["verify"]["foeChoiceOnRecord"] is True


def test_an_ots_record_is_not_changed_by_the_causal_view(reg) -> None:  # noqa: ANN001
    from pokeuraou.priors import SampledSet
    from pokeuraou.regulation import to_id
    from pokeuraou.teams import Roster

    sets = [
        SampledSet(species=s, ability=to_id(reg.species[s].abilities[0]), item=None, nature="Adamant",
                   sp={"hp": 32}, moves=["protect", "darkpulse", LATE_MOVE, "ironhead"])
        for s in ("steelix", "greninja", "gengar", "charizard", "gardevoir", "raichu")
    ]
    roster = Roster(id="ots", name="OTS", reg=reg, sets=sets, shown_stats=[None] * 6, source={"kind": "test"})
    rec = kifu_to_record(_kifu(), reg, foe_roster=roster, view="live")
    assert LATE_MOVE in [ms.id for ms in _foe(rec["decisions"][0]["position"], "greninja").moves]


@pytest.mark.parametrize("view", ["live", "postgame"])
def test_both_views_still_build_valid_positions(reg, view) -> None:  # noqa: ANN001
    from pokeuraou.position import validate_position

    rec = kifu_to_record(_kifu(), reg, view=view)
    for d in rec["decisions"]:
        assert validate_position(Position.from_json(d["position"]), reg.meta.active_per_side) == []
