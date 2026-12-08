"""Closed team sheet matches (`ctsmatch`, ``time_match --cts``).

What these hold (stand-in leaf and VPQ on a served socket, the count clock, a synthetic field;
no ``data/``, no GPU):

- **nothing unseen reaches a seat.** Changing the other side's items, moves, natures, SP and
  silent abilities before turn 1 leaves the seat's world positions and its turn-1 mixture and
  value bit for bit as they were. The control: the open-sheet agent's read of the same two
  games does move, so the change is one a solver can feel;
- **what the game hides in the state is rebuilt, not copied**: exact HP, ``choicelock``, the
  mega-capable slots and an extended screen's counter;
- **a turn narrows the belief**: a move used and an item shown are read, and a move that did
  not happen (flinch) is not;
- **AIVAT under a closed sheet** leaves the games as they were, and an A/A pair is a half;
- **the driver end to end**: one pair through ``time_match.main`` writes ``settings.json``,
  ``sprt.json`` and ``summary.json`` with no failed process and no fallback.
"""

from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

from pokeuraou import ctsmatch, engine, humanplay, timematch, vpq
from pokeuraou.actions import side_actions
from pokeuraou.chance import ChanceConfig
from pokeuraou.encode import Encoder
from pokeuraou.inference import RemoteValue
from pokeuraou.position import Effect
from pokeuraou.rankedentry import FieldPrior
from pokeuraou.regulation import to_id
from pokeuraou.selfplay import position_from_sets
from pokeuraou.standings import Standings, TeamMember, TournamentTeam
from pokeuraou.stubs import serve
from pokeuraou.teams import Roster

from ._exact_standins import ExactVPStub, exact_leaf
from ._harness import load_tool
from .test_timematch import _timeless, pool  # noqa: F401 - the fixture

#: The items the field's second variant holds (a non-mega member's, in order).
_OTHER_ITEMS = ("sitrusberry", "focussash", "lumberry", "choicescarf", "leftovers", "mentalherb")


def _variant(reg, sets):  # noqa: ANN001, ANN202
    """The same six with other items (mega stones kept), natures, SP and a swapped move."""
    taken = {s.item for s in sets}
    spare = [i for i in _OTHER_ITEMS if i not in taken] or list(_OTHER_ITEMS)
    out = []
    for k, s in enumerate(sets):
        stone = bool(s.item and reg.items[s.item].mega_stone)
        item = s.item if stone else spare[k % len(spare)]
        # Only the last two moves change: the first ones stay for the games to use.
        moves = [*s.moves[:2], *[m for m in ("substitute", "endure") if m not in s.moves[:2]]]
        sp = dict(zip(("hp", "atk", "def", "spa", "spd", "spe"), (2, 0, 32, 0, 32, 0), strict=True))
        out.append(replace(s, item=item, moves=moves, nature="Bold", sp=sp))
    return out


def _field(reg, rosters) -> FieldPrior:  # noqa: ANN001
    """A field where every team of the pool was played five times as it is and three times as
    `_variant` has it."""
    teams = []
    for roster in rosters:
        for k in range(8):
            sets = roster.sets if k < 5 else _variant(reg, roster.sets)
            members = tuple(TeamMember(species=s.species, ability=s.ability, item=s.item,
                                       nature=s.nature, moves=tuple(s.moves)) for s in sets)
            teams.append(TournamentTeam(
                player=f"p{len(teams)}", place=k, country="", wins=0, losses=0, made_cut=False,
                phase_two=False, members=members))
    standings = Standings(event="Test Open", event_format="M-B", player_count=len(teams), teams=teams)
    return FieldPrior(reg, standings, None)


@pytest.fixture(scope="module")
def served(pool):  # noqa: ANN001, ANN201, F811
    """The stand-in server with a leaf and a VPQ arm, installed."""
    encoder = Encoder(pool.reg)
    stub = ExactVPStub(encoder.vocab.fingerprint())
    server, address = serve({"value": exact_leaf}, arms={"value": ["exact.pt"]},
                            vp_models={"vpq": stub})
    leaf = RemoteValue(address, "value", Encoder(pool.reg))
    vp = vpq.RemoteVP(address, "vpq", encoder)
    saved = dict(vpq._INSTALLED)  # noqa: SLF001
    vpq.install(vp)
    yield leaf, address
    vpq._INSTALLED.clear()  # noqa: SLF001
    vpq._INSTALLED.update(saved)  # noqa: SLF001
    vp.close()
    leaf.close()
    server.shutdown()
    server.server_close()


@pytest.fixture(scope="module")
def settings(pool):  # noqa: ANN001, ANN201, F811
    return ctsmatch.CtsSettings(prior=_field(pool.reg, pool.teams), selection="d1")


def _arm(name: str, seconds: float) -> timematch.Condition:
    return timematch.parse_condition(ctsmatch.arm_spec(f"{name}:seconds={seconds},clock=count"))


def _match(pool, served, settings, tested, other, **kwargs) -> timematch.Match:  # noqa: ANN001, ANN003, F811
    given = {"seed": 3, "max_turns": 6, "cts": settings, **kwargs}
    return timematch.Match(
        reg=pool.reg, evaluate=served[0], leaf_name="exact", rank_fill="q-nocover",
        bench_drop="none", tested=tested, other=other, **given,
    )


def test_a_cts_condition_is_m_sm_with_vp_and_no_oracle() -> None:
    got = _arm("a", 1)
    assert (got.search, got.sm_prior, got.sm_root, got.oracle) == ("sm", "vp", "vp", None)
    assert not got.uses_q
    assert ctsmatch.arm_spec("a:seconds=1,search=sm,oracle=none").count("search=") == 1
    for bad in ("search=deepen", "sm_prior=q", "sm_root=q", "oracle=sall", "selection=default",
                "width_only=on"):
        with pytest.raises(ValueError, match="--cts"):
            ctsmatch.arm_spec(f"a:seconds=1,{bad}")


def test_the_time_match_flags_are_cts_only_with_cts() -> None:
    time_match = load_tool("time_match")
    base = ["--arm", "a:seconds=1", "--arm", "b:seconds=2", "--out", "x", "--pairs", "1"]
    plain = time_match.parse_args(base)
    assert not plain.cts and plain.arm == ["a:seconds=1", "b:seconds=2"]
    closed = time_match.parse_args([*base, "--cts"])
    assert (closed.cts_sheets, closed.cts_particles, closed.cts_selection) == (4, 4, "sm")
    assert all("search=sm" in a and "oracle=none" in a for a in closed.arm)
    for bad in (["--cts-sheets", "2"], ["--cts", "--selection-pool"], ["--cts", "--cts-sheets", "0"]):
        with pytest.raises(SystemExit):
            time_match.parse_args([*base, *bad])


def test_the_prior_drops_the_pools_excluded_moves(pool, tmp_path) -> None:  # noqa: ANN001, F811
    """A move the port refuses is off the pools' teams, so it must be off every belief."""
    _field_file(pool.reg, pool.teams, tmp_path / "field.json")
    (tmp_path / "excl.json").write_bytes(json.dumps(
        {"regulation": pool.reg.meta.format_id, "excludedMoves": ["Toxic"]}).encode("utf-8"))
    held, _about = ctsmatch.load_prior(pool.reg, tmp_path / "field.json", data_dir=tmp_path)
    assert any("toxic" in m.moves for m in held.members["toxapex"])
    prior, about = ctsmatch.load_prior(pool.reg, tmp_path / "field.json", data_dir=tmp_path,
                                       pool_file=tmp_path / "excl.json")
    assert about["excludedMoves"] == ["toxic"] and len(about["sha256"]) == 64
    assert not any("toxic" in m.moves for m in prior.members["toxapex"])
    with pytest.raises(FileNotFoundError, match="--cts-prior"):
        ctsmatch.load_prior(pool.reg, data_dir=tmp_path)


def test_a_declined_world_is_told_from_a_broken_request() -> None:
    from pokeuraou import engine_client

    assert ctsmatch._declined(engine_client.EngineRefused("no"))  # noqa: SLF001
    assert ctsmatch._declined(engine_client.EngineFault(  # noqa: SLF001
        "smStart", "the root's fill: the port refused a cell: [[0,5,\"sleeptalk\"]]"))
    assert not ctsmatch._declined(engine_client.EngineFault("smRun", "connection refused"))  # noqa: SLF001


# ------------------------------------------------------------------------------ no leak


def _hidden_changed(reg, roster: Roster) -> Roster:  # noqa: ANN001
    return replace(roster, sets=_variant(reg, roster.sets))


def _seat(pool, settings, opponent) -> ctsmatch.CtsSeat:  # noqa: ANN001, F811
    return ctsmatch.CtsSeat(pool.reg, 0, opponent.sets, settings)


def test_a_seats_worlds_do_not_depend_on_what_it_has_not_seen(pool, settings) -> None:  # noqa: ANN001, F811
    reg = pool.reg
    mine, theirs = pool.teams[0], pool.teams[1]
    changed = _hidden_changed(reg, theirs)
    assert any(a.item != b.item for a, b in zip(theirs.sets, changed.sets, strict=True))
    got = []
    for opponent in (theirs, changed):
        pos = position_from_sets(reg, mine.sets[:4], opponent.sets[:4])
        worlds = _seat(pool, settings, opponent).worlds(pos)
        got.append([(round(w.weight, 12), w.position.to_json()) for w in worlds])
        # The truths do differ, so the equality below is not vacuous.
        got[-1].append(pos.to_json())
    assert got[0][-1] != got[1][-1]
    assert got[0][:-1] == got[1][:-1]
    assert len(got[0]) > 2, "the field leaves more than one world to read"


def test_hidden_state_is_rebuilt_from_the_world(pool, settings) -> None:  # noqa: ANN001, F811
    reg = pool.reg
    mine, theirs = pool.teams[0], pool.teams[1]
    pos = position_from_sets(reg, mine.sets[:4], theirs.sets[:4])
    foe = pos.sides[1]
    mon = foe.active_pokemon()[0]
    mon.hp = mon.maxhp * 6 // 10 + 1
    mon.volatiles.append(Effect(id="choicelock", move=mon.moves[0].id))
    mon.volatiles.append(Effect(id="substitute", extra={"hp": 3}))
    foe.side_conditions.append(Effect(id="reflect", duration=7))
    originals = {to_id(s.species): s for s in theirs.sets}
    sets = {to_id(s.species): s for s in _variant(reg, theirs.sets)}
    book = ctsmatch.TimerBook()
    world = ctsmatch.public_position(reg, pos, 0, originals, sets, (), timers=book)
    seen = world.sides[1].active_pokemon()[0]
    guess = sets[to_id(mon.base_species)]
    assert seen.nature == "Bold" and seen.sp["def"] == 32 and seen.item == guess.item
    assert seen.maxhp != mon.maxhp
    assert 100 * seen.hp // seen.maxhp == 100 * mon.hp // mon.maxhp
    if guess.item != "choicescarf":
        assert seen.volatile("choicelock") is None
    assert seen.volatile("substitute").extra["hp"] == seen.maxhp // 4
    assert world.sides[1].side_condition("reflect").duration == 4, "an extended screen reads as a plain one"
    assert world.sides[1].mega_capable_slots == [
        m.slot for m in world.sides[1].pokemon if reg.mega_target(m.species, m.item) is not None]
    # Our own side is ours.
    assert world.sides[0].to_json() == pos.sides[0].to_json()


def _first_reads(pool, served, settings, opponent, *, cts: bool) -> dict:  # noqa: ANN001, F811
    """Seat 0's turn-1 read of one game against ``opponent``."""
    match = _match(pool, served, settings if cts else None, _arm("a", 0.3), _arm("b", 0.3),
                   max_turns=1, transcript=True)
    line = timematch.play_pair(match, 0, (pool.teams[0], opponent), games=(0,))[0]
    row = next(r for r in line["moves"] if r["side"] == 0)
    return {"read": line["transcript"]["decisions"][0]["reads"]["0"], "value": row["value0"]}


def test_a_seats_turn_one_read_does_not_depend_on_the_hidden_sheet(  # noqa: ANN201
    pool, served, settings, monkeypatch,  # noqa: ANN001, F811
):
    # The same four each way: the other side's own selection may read its own sets.
    monkeypatch.setattr(humanplay, "agent_pick", lambda entry, side, six, size, rng: (0, 1, 2, 3))
    changed = _hidden_changed(pool.reg, pool.teams[1])
    closed = [_first_reads(pool, served, settings, o, cts=True) for o in (pool.teams[1], changed)]
    assert closed[0] == closed[1]
    # The control: an open sheet reads the change.
    monkeypatch.setattr(humanplay, "solve_entry", lambda *a, **k: None)
    open_ = [_first_reads(pool, served, settings, o, cts=False) for o in (pool.teams[1], changed)]
    assert open_[0] != open_[1]


# ------------------------------------------------------------------------------ observations


def _action(reg, pos, side: int, *wanted: tuple[str, int]):  # noqa: ANN001, ANN202
    """The side's action whose slots use these moves at these targets (1, 2: the foes)."""
    for action in side_actions(reg, pos, side, allow_mega=False, allow_switch=False):
        if [(getattr(s, "move_id", None), getattr(s, "target", None)) for s in action.slots] == list(wanted):
            return action
    raise AssertionError(f"side {side} cannot use {wanted}")


def test_a_turn_narrows_the_belief_and_a_flinched_move_stays_hidden(  # noqa: ANN201
    pool, settings,  # noqa: ANN001, F811
):
    reg = pool.reg
    by_species = {to_id(s.species): s for s in pool.teams[0].sets}
    lead = [by_species[s] for s in ("incineroar", "toxapex", "sylveon", "garchomp")]
    pos = position_from_sets(reg, lead, lead)
    seat = _seat(pool, settings, pool.teams[0])
    before = seat.beliefs()
    assert all(not b.observed_moves and b.observed_item is None for b in before.values())
    # Our Fake Out flinches their Toxapex before its Toxic; their Flare Blitz goes off.
    ours = _action(reg, pos, 0, ("fakeout", 2), ("infestation", 1))
    foes = _action(reg, pos, 1, ("flareblitz", 2), ("toxic", 1))
    got = engine.turn(reg, pos, [ours, foes], ChanceConfig.exact(), select=0, events=True)
    assert got.position is not None
    assert any("did not happen (flinch)" in line for line in got.events)
    seat.observe(pos, ctsmatch.turn_seen(reg, [by_species, by_species], pos, got.position,
                                         got.events, got.acts))
    read = seat.beliefs()
    assert read["incineroar"].observed_moves == ["flareblitz"]
    assert read["toxapex"].observed_moves == []
    assert all("flareblitz" in c.sampled.moves for c in read["incineroar"].candidates)


def test_a_shown_move_and_item_narrow_the_candidates(pool, settings) -> None:  # noqa: ANN001, F811
    seat = _seat(pool, settings, pool.teams[0])
    before = seat.beliefs()["toxapex"]
    assert len(before.candidates) > 1 and before.candidates[0].prob < 0.9
    item = next(s.item for s in pool.teams[0].sets if to_id(s.species) == "toxapex")
    seen = ctsmatch.Seen(nodes=[
        {"kind": "action", "side": 1, "actor": "toxapex", "move": "infestation", "effects": [
            {"kind": "item", "side": 1, "target": "toxapex", "item": item}]},
    ])
    pos = position_from_sets(pool.reg, pool.teams[1].sets[:4], pool.teams[0].sets[:4])
    seat.observe(pos, seen)
    after = seat.beliefs()["toxapex"]
    assert after.observed_item == item and "infestation" in after.observed_moves
    assert after.candidates[0].sampled.item == item
    assert after.candidates[0].prob > before.candidates[0].prob


# ------------------------------------------------------------------------------ games and AIVAT


def _untimed(value):  # noqa: ANN001, ANN202
    """`_timeless`, and M-SM's own timings."""
    if isinstance(value, dict):
        return {k: _untimed(v) for k, v in value.items() if k not in ("elapsedMs", "ms")}
    if isinstance(value, list):
        return [_untimed(v) for v in value]
    return value


def _stripped(lines: list[dict]) -> str:
    return json.dumps(_untimed(_timeless(
        [{k: v for k, v in ln.items() if k != "aivat"} for ln in lines])))


def test_aivat_leaves_a_cts_pair_as_it_was_and_an_aa_pair_is_a_half(  # noqa: ANN201
    pool, served, settings,  # noqa: ANN001, F811
):
    a = _arm("a", 0.3)
    b = replace(a, name="b")
    teams = (pool.teams[0], pool.teams[1])
    on = timematch.play_pair(_match(
        pool, served, settings, a, b, aivat=True, aivat_evaluate=served[0], aivat_name="exact",
        aivat_detail=True), 1, teams)
    off = timematch.play_pair(_match(pool, served, settings, a, b), 1, teams)
    assert _stripped(on) == _stripped(off)
    pairs, left = timematch.corrected_pair_scores(
        [{**ln, "testedScore": ln["testedScore"] if ln["testedScore"] is not None else 1.0 - ln["game"]}
         for ln in on])
    assert not left and pairs[1].corrected == pytest.approx(0.5, abs=1e-9)
    status = [ln["aivat"]["status"] for ln in on]
    for one in status:
        assert not {"weights", "mismatch", "refused", "unplayed", "undrawn", "fallback"} & set(one)
    assert any(one.get("corrected") for one in status), "the action term was read somewhere"


def test_a_cts_pair_updates_both_seats(pool, served, settings) -> None:  # noqa: ANN001, F811
    lines = timematch.play_pair(
        _match(pool, served, settings, _arm("a", 0.3), _arm("b", 0.2)), 1,
        (pool.teams[0], pool.teams[1]))
    assert [ln["conditions"] for ln in lines] == [["a", "b"], ["b", "a"]]
    for line in lines:
        assert line["fallbacks"] == [0, 0]
        for seat in line["cts"]["seats"]:
            assert seat["updates"] > 1 and seat["revealedMoves"] > 0
            assert seat["maxTypes"] > 1 and seat["droppedWorlds"] == 0
    assert any(s["evidenceApplied"] for ln in lines for s in ln["cts"]["seats"])
    got = ctsmatch.summarise(lines)
    assert set(got) == {"a", "b"} and got["a"]["seats"] == 2


# ------------------------------------------------------------------------------ the driver


def _field_file(reg, rosters, path) -> None:  # noqa: ANN001
    """`_field` in the shape `standings.load_standings` reads."""
    prior = _field(reg, rosters)
    standings = {
        f"p{i}": {"name": f"p{i}", "place": i, "team": [
            {"code": m.species, "ability": m.ability, "itemcode": m.item or "", "nature": m.nature,
             "moves": [{"name": move} for move in m.moves]} for m in team.members]}
        for i, team in enumerate(prior.standings.teams)
    }
    path.write_bytes(json.dumps(
        {"event": {"name": "Test Open", "format": "M-B"}, "standings": standings}).encode("utf-8"))


def test_one_cts_pair_through_the_driver(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    from pokeuraou.regulation import repo_root

    base = json.loads(
        (repo_root() / "configs" / "teams" / "rizabanadohido.json").read_text(encoding="utf-8"))["team"]
    data = {
        "id": "test-pool", "name": "test", "regulation": "gen9championsvgc2026regmb",
        "character": "a test pool", "validatedAgainst": {"formatId": "gen9championsvgc2026regmb"},
        "teams": [{"id": f"t{i}", "name": f"team {i}", "team": t}
                  for i, t in enumerate([base, copy.deepcopy(base[2:] + base[:2])])],
    }
    (tmp_path / "pool.json").write_bytes(json.dumps(data).encode("utf-8"))
    _field_file(pool.reg, pool.teams, tmp_path / "field.json")
    for name in ("exact.pt", "vpq-exact-stub.pt"):
        (tmp_path / name).write_bytes(b"stand-in")
    out = tmp_path / "run"
    time_match = load_tool("time_match")
    code = time_match.main([
        "--out", str(out), "--pairs", "1", "--parallel", "1", "--max-turns", "5",
        "--arm", "a:seconds=0.3,clock=count", "--arm", "b:seconds=0.2,clock=count",
        "--pool", str(tmp_path / "pool.json"), "--inference", served[1],
        "--value", str(tmp_path / "exact.pt"), "--vpq-model", str(tmp_path / "vpq-exact-stub.pt"),
        "--cts", "--cts-prior", str(tmp_path / "field.json"), "--sprt", "0", "10", "--aivat",
    ])
    logs = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in (out / "logs").glob("*"))
    assert code == 0, logs
    settings_json = json.loads((out / "settings.json").read_bytes())
    assert settings_json["cts"] is True and settings_json["ctsSheets"] == 4
    assert settings_json["ctsParticles"] == 4 and settings_json["ctsSelection"] == "sm"
    assert len(settings_json["ctsPrior"]["sha256"]) == 64
    summary = json.loads((out / "summary.json").read_bytes())
    assert summary["games"] == 2, logs
    assert summary["fallbacks"] == {"a": 0, "b": 0}
    assert set(summary["cts"]) == {"a", "b"}
    assert summary["cts"]["a"]["selectionFallbacks"] == 0
    assert "registered" in json.loads((out / "sprt.json").read_bytes())
    games = [json.loads(raw) for raw in (out / "games-worker0.jsonl").read_bytes().splitlines()]
    assert all(g["selection"]["a"]["stage"] == "sm" for g in games)
    assert "closed team sheet" in logs
