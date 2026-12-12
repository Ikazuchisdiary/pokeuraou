"""CTS belief v3: the M-D spread prior (S0), the false-zero guards (S1), structured field
effects (S2) and mid-turn snapshots (S3).

Every fixture is synthetic: positions from `selfplay._opening`, records built by hand in the
shape `ctsmatch.CtsSeat` writes. Only the Reg M-D dump is needed (no ``data/``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from pokeuraou import cts_belief, cts_evidence_legacy, cts_likelihood, ctsmatch
from pokeuraou.cts_likelihood import extract_match_evidence
from pokeuraou.priors import SampledSet
from pokeuraou.rankedentry import (
    REG_MD,
    spread_pool_names,
    spread_pool_paths,
    spread_sets_from_teams,
)
from pokeuraou.regulation import STAT_IDS, load_regulation, regulation_dir
from pokeuraou.selfplay import _opening


@pytest.fixture(scope="module")
def md():  # noqa: ANN201
    if not (regulation_dir() / f"{REG_MD}.json").exists():
        pytest.skip("Reg M-D regulation dump missing")
    return load_regulation(REG_MD)


def _set(species: str, item: str | None, ability: str, nature: str, sp: tuple[int, ...],
         moves: list[str]) -> SampledSet:
    return SampledSet(species=species, ability=ability, item=item, nature=nature,
                      sp=dict(zip(STAT_IDS, sp, strict=True)), moves=moves)


GARCHOMP = _set("garchomp", "lifeorb", "roughskin", "Jolly", (2, 32, 0, 0, 0, 32),
                ["earthquake", "dragonclaw", "protect", "rockslide"])
INCINEROAR = _set("incineroar", "sitrusberry", "intimidate", "Careful", (32, 0, 2, 0, 32, 0),
                  ["fakeout", "flareblitz", "knockoff", "partingshot"])
WHIMSICOTT = _set("whimsicott", "focussash", "prankster", "Timid", (2, 0, 0, 32, 0, 32),
                  ["tailwind", "moonblast", "encore", "protect"])
RILLA = _set("rillaboom", "miracleseed", "grassysurge", "Adamant", (32, 32, 0, 0, 2, 0),
             ["woodhammer", "grassyglide", "fakeout", "protect"])
TRAN = _set("heatran", "assaultvest", "flashfire", "Modest", (32, 0, 0, 2, 32, 0),
            ["heatwave", "earthpower", "flashcannon", "eruption"])
FOE_SIX = ["heatran", "rillaboom", "incineroar", "tatsugiri", "dondozo", "whimsicott"]


def _position(md) -> dict[str, Any]:  # noqa: ANN001
    return _opening(md, [GARCHOMP, INCINEROAR, WHIMSICOTT], [RILLA, TRAN]).to_json()


def _action(side: str, actor: str, move: str, effects: list[dict[str, Any]] | None = None,
            **extra: Any) -> dict[str, Any]:  # noqa: ANN401
    return {"kind": "action", "side": side, "actor": actor, "move": move, "effects": effects or [], **extra}


def _hp(side: str, target: str, **values: int) -> dict[str, Any]:
    return {"kind": "hp", "side": side, "target": target, **values}


def _match(md, turns: list[list[dict[str, Any]]], *, version: int = 2,  # noqa: ANN001
           pos: dict[str, Any] | None = None) -> dict[str, Any]:
    pos = pos or _position(md)
    decisions = []
    for tl in [*turns, []]:
        d: dict[str, Any] = {"position": pos, "timeline": tl}
        if version >= 2:
            d["seenVersion"] = version
        decisions.append(d)
    return {"format": "cts", "foeSix": FOE_SIX, "decisions": decisions}


def _side_field(side: str, effect: str, on: bool = True) -> dict[str, Any]:
    return {"kind": "field", "scope": "side", "side": side, "effect": effect, "active": on}


def _ids(rows: list[dict[str, Any]]) -> set[str]:
    return {str(r.get("id")) for r in rows}


def _speeds(seen: dict[str, list[Any]]) -> list[Any]:
    return [o for obs in seen.values() for o in obs if o.kind == "speed"]


def _skips(skipped: list[dict[str, Any]], reason: str) -> int:
    return sum(1 for s in skipped if s["reason"] == reason)


# ----------------------------------------------------------------------------- S0


def test_md_reads_the_reference_pools_for_spreads() -> None:
    from pokeuraou.shipped import for_regulation

    assert for_regulation(REG_MD)["spreadPools"] == [
        "regmd-vgcpastes", "regmc-vgcpastes", "regmc-matchupweb", "pool120",
    ]
    names = spread_pool_names(REG_MD)
    assert names.index("regmc-matchupweb") > names.index(for_regulation(REG_MD)["pool"])
    assert len(names) == len(set(names))


def test_spread_teams_skip_filled_sets_and_read_a_paste_once(md) -> None:  # noqa: ANN001
    pasted = [{"species": "Incineroar", "nature": "Careful", "sp": {"hp": 32, "spd": 14}},
              {"species": "Rillaboom", "nature": "Adamant", "sp": {"atk": 32},
               "spSource": "filled"}]
    sets, read = spread_sets_from_teams(md, [pasted, [dict(m) for m in pasted]])
    assert read == 1
    assert sets == [("incineroar", "Careful", (32, 0, 0, 0, 14, 0))]
    seen: set[Any] = set()
    spread_sets_from_teams(md, [pasted], seen)
    assert spread_sets_from_teams(md, [pasted], seen) == ([], 0)


def test_spread_pool_paths_take_names_and_paths(tmp_path: Path) -> None:
    other = tmp_path / "x.json"
    got = spread_pool_paths(tmp_path, REG_MD, ["pool120", str(other)])
    assert got == [tmp_path / "pool" / "pool120.json", other]
    assert spread_pool_paths(tmp_path, REG_MD, []) == []
    assert [p.stem for p in spread_pool_paths(tmp_path, REG_MD)] == spread_pool_names(REG_MD)


# ----------------------------------------------------------------------------- belief specs


def test_v3_and_aliases_parse() -> None:
    v2 = cts_belief.belief_config("v2")
    assert (v2.evidence, v2.spreads, v2.marginal_variants) == ("guard", True, None)
    v3 = cts_belief.belief_config("v3")
    assert (v3.evidence, v3.marginal_variants) == ("midturn", cts_belief.V3_MARGINAL_VARIANTS)
    assert v3.joint == v2.joint and v3.negative == v2.negative and v3.choice == v2.choice
    old = cts_belief.belief_config("v2_old")
    assert (old.evidence, old.spreads, old.name) == ("legacy", False, "v2_old")
    assert old.joint == v2.joint
    s0 = cts_belief.belief_config("v2_s0")
    assert (s0.evidence, s0.spreads) == ("legacy", True)
    knobs = cts_belief.belief_config("v2_old+mv4")
    assert (knobs.evidence, knobs.spreads, knobs.marginal_variants) == ("legacy", False, 4)
    assert cts_belief.belief_config("v3+ev_guard+nosp").evidence == "guard"
    assert cts_belief.belief_config("v2+noevid").evidence == "none"
    assert cts_belief.DEFAULT_BELIEF == "v3"
    for bad in ("v4", "v3+ev_bogus", "v2+mv0"):
        with pytest.raises(ValueError):
            cts_belief.belief_config(bad)


def test_prior_for_strips_spreads_and_sets_variants(md) -> None:  # noqa: ANN001
    from pokeuraou.rankedentry import FieldPrior
    from pokeuraou.standings import Standings

    standings = Standings(event="S", event_format=REG_MD, player_count=0, teams=[])
    prior = FieldPrior(md, standings, None,
                       spread_sets=[("incineroar", "Careful", (32, 0, 2, 0, 32, 0))])
    assert prior.spreads
    assert cts_belief.prior_for(prior, cts_belief.belief_config("v2")) is prior
    bare = cts_belief.prior_for(prior, cts_belief.belief_config("v2_old"))
    assert bare is not prior and bare.spreads == {} and prior.spreads
    assert cts_belief.prior_for(prior, cts_belief.belief_config("v2_old")) is bare
    v3 = cts_belief.prior_for(prior, cts_belief.belief_config("v3"))
    assert v3.smoothing.marginal_variants == cts_belief.V3_MARGINAL_VARIANTS
    assert v3.spreads is prior.spreads


# ----------------------------------------------------------------------------- S1 guards


def test_screens_are_field_moves(md) -> None:  # noqa: ANN001
    turns = [[_action("opponent", "heatran", "reflect"),
              _action("opponent", "rillaboom", "woodhammer"),
              _action("ally", "garchomp", "earthquake")]]
    seen, skipped = extract_match_evidence(_match(md, turns, version=1), md, 1)
    # The order Reflect itself started is read on the turn's start; the ones after it are not.
    assert [o.first_move for o in _speeds(seen)] == ["reflect"]
    assert _skips(skipped, "the field changed earlier in the turn")


def test_encore_voids_the_pairs_after_it(md) -> None:  # noqa: ANN001
    turns = [[_action("ally", "incineroar", "encore"),
              _action("opponent", "rillaboom", "woodhammer"),
              _action("ally", "garchomp", "earthquake")]]
    seen, skipped = extract_match_evidence(_match(md, turns), md, 1)
    pairs = {(o.first, o.second) for o in _speeds(seen)}
    assert ((1, 0), (0, 0)) not in pairs
    assert _skips(skipped, "Encore: the move may not be the one its priority was read for")


@pytest.mark.parametrize(("move", "pre", "reason"), [
    ("eruption", [_action("ally", "garchomp", "earthquake", [_hp("opponent", "heatran", hpPercent=70)])],
     "HP-scaled power and the user's HP changed earlier in the turn"),
    ("ragefist", [], "base power counts faints or hits taken"),
    ("lastrespects", [], "base power counts faints or hits taken"),
])
def test_power_that_reads_the_game_is_not_a_roll(md, move, pre, reason) -> None:  # noqa: ANN001
    attacker = "heatran" if move == "eruption" else "rillaboom"
    turns = [[*pre, _action("opponent", attacker, move, [_hp("ally", "incineroar", hp=50)])]]
    for mode in ("guard", "midturn"):
        seen, skipped = extract_match_evidence(_match(md, turns), md, 1, mode=mode)
        assert not [o for o in seen.get(attacker, []) if o.kind == "damage" and o.move == move], mode
        assert _skips(skipped, reason), (mode, skipped)


def test_a_boost_inside_the_action_voids_its_hit(md) -> None:  # noqa: ANN001
    turns = [[_action("opponent", "heatran", "flashcannon", [
        {"kind": "stat-change", "side": "opponent", "target": "heatran", "changes": {"spa": 1}},
        _hp("ally", "incineroar", hp=50)])]]
    seen, skipped = extract_match_evidence(_match(md, turns), md, 1)
    assert not [o for o in seen.get("heatran", []) if o.kind == "damage"]
    assert _skips(skipped, "the user's stat changed inside the action (Electro Shot, ...)")


def test_commander_on_the_field_voids_hits(md) -> None:  # noqa: ANN001
    pos = _position(md)
    pos["sides"][1]["pokemon"][1]["volatiles"] = [{"id": "commanded"}]
    turns = [[_action("opponent", "heatran", "flashcannon", [_hp("ally", "incineroar", hp=50)])]]
    seen, skipped = extract_match_evidence(_match(md, turns, pos=pos), md, 1)
    assert not [o for o in seen.get("heatran", []) if o.kind == "damage"]
    assert _skips(skipped, "Commander on the field")


def test_legacy_records_guard_an_unrecorded_item_loss(md) -> None:  # noqa: ANN001
    """A record before S2 may have missed a Seed used on the lead: Unburden's order is read only
    after a recorded loss, Acrobatics' hit only once the item is known gone."""
    assert cts_likelihood._loss_may_be_unrecorded(("orig",))  # noqa: SLF001
    assert cts_likelihood._loss_may_be_unrecorded(("known", "whiteherb"))  # noqa: SLF001
    assert not cts_likelihood._loss_may_be_unrecorded(("known", None))  # noqa: SLF001
    assert cts_likelihood.item_state_may_hide_unburden(md, "sneasler", {})
    assert not cts_likelihood.item_state_may_hide_unburden(md, "sneasler", {"sneasler": ("known", None)})
    assert not cts_likelihood.item_state_may_hide_unburden(md, "rillaboom", {})


# ----------------------------------------------------------------------------- S2


@pytest.mark.parametrize(("line", "want"), [
    ("weather -> SunnyDay", {"scope": "weather", "effect": "sunnyday", "active": True}),
    ("terrain -> Grassy Terrain", None),
    ("terrain -> GrassyTerrain", {"scope": "terrain", "effect": "grassyterrain", "active": True}),
    ("p2a set psychicterrain", {"scope": "terrain", "effect": "psychicterrain", "active": True}),
    ("p1 side +tailwind", {"scope": "side", "side": 0, "effect": "tailwind", "active": True}),
    ("p2 side -reflect", {"scope": "side", "side": 1, "effect": "reflect", "active": False}),
    ("trickroom started", {"scope": "pseudo", "effect": "trickroom", "active": True}),
    ("trickroom ended", {"scope": "pseudo", "effect": "trickroom", "active": False}),
    ("sunnyday ended", {"scope": "weather", "effect": "sunnyday", "active": False}),
    ("none ended", None),
    ("substitute started", None),
])
def test_field_lines_become_structured_effects(md, line, want) -> None:  # noqa: ANN001
    got = ctsmatch._field_effect(md, line)  # noqa: SLF001
    if want is None:
        assert got is None
    else:
        assert got == {"kind": "field", **want}


def test_legacy_reading_sees_only_what_it_saw_then() -> None:
    weather = {"kind": "field", "scope": "weather", "effect": "sunnyday", "active": True}
    assert cts_likelihood.legacy_field_change(weather)
    assert cts_likelihood.legacy_field_change({"kind": "field"})
    for newer in ({"kind": "field", "scope": "side", "side": "ally", "effect": "reflect", "active": True},
                  {"kind": "field", "scope": "pseudo", "effect": "trickroom", "active": True},
                  {**weather, "active": False}):
        assert not cts_likelihood.legacy_field_change(newer)
    seen_then = cts_evidence_legacy._seen_then  # noqa: SLF001
    assert seen_then({"kind": "item", "consumed": True})
    assert not seen_then({"kind": "item", "consumed": True, "again": True})
    assert not seen_then({"kind": "item", "consumed": True, "entry": True})


def test_legacy_reading_puts_caused_switches_back_before_the_action() -> None:
    act = {"kind": "action", "side": "ally", "actor": "incineroar", "move": "partingshot"}
    sw = {"kind": "switch", "side": "ally", "actor": "whimsicott", "within": True}
    other = {"kind": "action", "side": "opponent", "actor": "rillaboom", "move": "woodhammer"}
    order = cts_evidence_legacy._then_order([act, sw, other])  # noqa: SLF001
    assert order == [sw, act, other]
    assert cts_evidence_legacy._then_order([act, other]) == [act, other]  # noqa: SLF001


def test_seen_keeps_its_version_and_old_logs_stay_old() -> None:
    new = ctsmatch.Seen(version=ctsmatch.SEEN_VERSION)
    assert ctsmatch.seen_from_json(json.loads(json.dumps(ctsmatch.seen_to_json(new)))).version == 2
    assert ctsmatch.seen_from_json({"nodes": [], "unordered": [], "entered": []}).version == 1
    assert "version" not in ctsmatch.seen_to_json(ctsmatch.Seen())


def test_an_item_shown_then_lost_is_recorded_again() -> None:
    reveals = ctsmatch._Reveals([{}, {"rillaboom": RILLA}])  # noqa: SLF001
    first = reveals.effect(1, "rillaboom", "item", "miracleseed")
    assert first is not None and "consumed" not in first
    assert reveals.effect(1, "rillaboom", "item", "miracleseed") is None
    lost = reveals.effect(1, "rillaboom", "item", "miracleseed", consumed=True)
    assert lost is not None and lost["again"] and lost["consumed"]
    assert reveals.effect(1, "rillaboom", "item", "miracleseed", consumed=True) is None


def test_entry_reveals_record_an_item_used_on_entry(md) -> None:  # noqa: ANN001
    from pokeuraou.position import Position

    pos = Position.from_json(_position(md))
    rilla = pos.sides[1].pokemon[0]
    rilla.item = None
    reveals = ctsmatch._Reveals([{}, {"rillaboom": RILLA, "heatran": TRAN}])  # noqa: SLF001
    out = ctsmatch.entry_reveals(pos, None, {(1, "rillaboom"), (1, "heatran")}, reveals)
    items = [e for e in out if e["kind"] == "item"]
    assert items == [{"kind": "item", "side": 1, "target": "rillaboom", "item": "miracleseed",
                      "consumed": True, "entry": True}]


# ----------------------------------------------------------------------------- S3


def _plan(md, timeline: list[dict[str, Any]], *, version: int = 2,  # noqa: ANN001
          pos: dict[str, Any] | None = None) -> cts_likelihood._TurnPlan:  # noqa: SLF001
    d = {"position": pos or _position(md), "timeline": timeline}
    if version >= 2:
        d["seenVersion"] = version
    return cts_likelihood._build_turn_plan(md, d)  # noqa: SLF001


def test_snapshots_carry_side_and_field_wide_conditions(md) -> None:  # noqa: ANN001
    plan = _plan(md, [
        _action("opponent", "whimsicott", "tailwind", [_side_field("opponent", "tailwind")]),
        _action("ally", "incineroar", "reflect", [_side_field("ally", "reflect")]),
        _action("opponent", "heatran", "trickroom", [
            {"kind": "field", "scope": "pseudo", "effect": "trickroom", "active": True}]),
        _action("ally", "garchomp", "sunnyday", [
            {"kind": "field", "scope": "weather", "effect": "sunnyday", "active": True}]),
        _action("opponent", "rillaboom", "woodhammer"),
    ])
    start, end = plan.before[0], plan.before[4]
    assert not _ids(start["sides"][1]["sideConditions"])
    assert "tailwind" in _ids(plan.before[1]["sides"][1]["sideConditions"])
    assert "reflect" in _ids(end["sides"][0]["sideConditions"])
    assert "trickroom" in _ids(end["field"]["pseudoWeather"])
    assert end["field"]["weather"] == "sunnyday" and plan.before[3]["field"]["weather"] != "sunnyday"
    assert plan.unknown_field_at > 4
    # The start position is never changed.
    assert not _ids(start["field"]["pseudoWeather"]) and start["field"].get("weather") is None


def test_legacy_snapshots_infer_conditions_from_the_move(md) -> None:  # noqa: ANN001
    plan = _plan(md, [
        _action("opponent", "whimsicott", "tailwind"),
        _action("opponent", "heatran", "trickroom"),
        _action("ally", "incineroar", "auroraveil"),
    ], version=1)
    assert "tailwind" in _ids(plan.before[1]["sides"][1]["sideConditions"])
    assert "trickroom" in _ids(plan.before[2]["field"]["pseudoWeather"])
    # Aurora Veil works only in snow, which an old record may have missed: not replayed.
    assert plan.unknown_field_at == 2


def test_snapshots_carry_switch_ins_boosts_status_items_and_mega(md) -> None:  # noqa: ANN001
    pos = _position(md)
    pos["sides"][0]["pokemon"][1]["boosts"] = {"atk": -1}
    plan = _plan(md, [
        {"kind": "switch", "side": "ally", "actor": "whimsicott", "slot": 1},
        _action("opponent", "rillaboom", "woodhammer", [
            {"kind": "stat-change", "side": "opponent", "target": "rillaboom", "changes": {"spe": 1}},
            {"kind": "status", "side": "ally", "target": "garchomp", "status": "par"},
            {"kind": "item", "side": "opponent", "target": "rillaboom", "item": "miracleseed",
             "consumed": True}]),
        {"kind": "mega", "side": "ally", "actor": "garchomp", "to": "garchompmega"},
        _action("ally", "garchomp", "earthquake"),
    ], pos=pos)
    after_switch = plan.before[1]
    assert after_switch["sides"][0]["active"][1] == 2  # Whimsicott, party 2, in slot 1
    assert plan.before[0]["sides"][0]["active"][1] == 1
    mid = plan.before[2]
    rilla = mid["sides"][1]["pokemon"][0]
    assert rilla["boosts"].get("spe") == 1 and rilla["item"] is None
    assert mid["sides"][0]["pokemon"][0]["status"] == "par"
    mega = plan.before[3]["sides"][0]["pokemon"][0]
    assert mega["species"] == "garchompmega" and mega["isMega"]
    assert mega["item"] == "garchompite"
    assert plan.before[0]["sides"][0]["pokemon"][0]["species"] == "garchomp"
    assert plan.layout_unknown_at > 3


def test_white_herb_restores_lowered_stats(md) -> None:  # noqa: ANN001
    plan = _plan(md, [_action("opponent", "rillaboom", "woodhammer", [
        {"kind": "stat-change", "side": "opponent", "target": "rillaboom", "changes": {"def": -1}},
        {"kind": "item", "side": "opponent", "target": "rillaboom", "item": "whiteherb",
         "consumed": True}])])
    assert plan.before[1]["sides"][1]["pokemon"][0]["boosts"].get("def", 0) == 0


def test_a_switch_to_an_unknown_slot_voids_later_spread_hits(md) -> None:  # noqa: ANN001
    turns = [[{"kind": "switch", "side": "ally", "actor": "whimsicott"},
              _action("opponent", "heatran", "heatwave", [_hp("ally", "garchomp", hp=100)])]]
    plan = _plan(md, turns[0], version=1)
    assert plan.layout_unknown_at == 0
    seen, skipped = extract_match_evidence(_match(md, turns, version=1), md, 1, mode="midturn")
    assert not [o for o in seen.get("heatran", []) if o.kind == "damage"]
    assert _skips(skipped, "a spread move after a switch-in to an unrecorded slot")


def test_midturn_reads_orders_after_a_tailwind_on_its_snapshot(md) -> None:  # noqa: ANN001
    turns = [[_action("opponent", "heatran", "tailwind", [_side_field("opponent", "tailwind")]),
              _action("opponent", "rillaboom", "woodhammer"),
              _action("ally", "garchomp", "earthquake")]]
    match = _match(md, turns)
    guard, _ = extract_match_evidence(match, md, 1, mode="guard")
    assert not [o for o in _speeds(guard) if o.first_move == "woodhammer"]
    mid, _ = extract_match_evidence(match, md, 1, mode="midturn")
    after = [o for o in _speeds(mid) if o.first_move == "woodhammer"]
    assert len(after) == 1
    assert "tailwind" in _ids(after[0].position["sides"][1]["sideConditions"])
    assert "tailwind" not in _ids(match["decisions"][0]["position"]["sides"][1]["sideConditions"])
    # The snapshot is cached: a second read gives the same object (observations group by it).
    again, _ = extract_match_evidence(match, md, 1, mode="midturn")
    assert [o for o in _speeds(again) if o.first_move == "woodhammer"][0].position is after[0].position


def test_midturn_reads_a_hit_after_a_plain_switch(md) -> None:  # noqa: ANN001
    turns = [[{"kind": "switch", "side": "ally", "actor": "whimsicott", "slot": 1},
              _action("opponent", "heatran", "flashcannon", [_hp("ally", "garchomp", hp=100)],
                      target="garchomp", targetSide="ally")]]
    match = _match(md, turns)
    mid, _ = extract_match_evidence(match, md, 1, mode="midturn")
    hits = [o for o in mid.get("heatran", []) if o.kind == "damage"]
    assert len(hits) == 1 and hits[0].position["sides"][0]["active"][1] == 2


def test_evidence_modes_are_checked(md) -> None:  # noqa: ANN001
    with pytest.raises(ValueError):
        extract_match_evidence(_match(md, [[]]), md, 1, mode="bogus")


# ----------------------------------------------------------------------------- analysis


def test_analysis_reads_the_seat_belief(md, monkeypatch) -> None:  # noqa: ANN001
    calls: list[Any] = []
    monkeypatch.setattr(cts_belief, "load_field_prior", lambda *a, **k: (None, {}))
    monkeypatch.setattr(cts_belief, "build_match_cts_belief",
                        lambda *a, **k: calls.append(a) or {})
    assert cts_belief.build_match_seat_belief(_match(md, [[]]), md, 1) == {}
    assert calls, "without a field prior the seat belief falls back to v1's"
    source = (Path(__file__).resolve().parents[1] / "src" / "pokeuraou" / "analysis.py").read_text(
        encoding="utf-8")
    assert "build_match_seat_belief(" in source
