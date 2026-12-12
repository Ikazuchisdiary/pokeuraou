"""Open team sheets with hidden SP (`ots_belief`, ``time_match --ots-hidden``,
``play_human --hidden-sp``).

What these hold (synthetic fields and records; the Reg M-D dump for the belief, the M-B test
pool with stand-in models for the match; no ``data/``, no GPU):

- **the SP prior** keeps every hypothesis inside the regulation (0..32 a stat, 66 in all),
  sums to 1, puts the (species, nature) pastes first and backs off to the species' and the
  neutral spread; field natures are read whatever their case;
- **the nature is public in ``sp`` mode**: every hypothesis holds the sheet's nature;
  ``nature+sp`` reads it from the field;
- **nothing hidden leaks**: a seat whose other side changes only its SP (and in ``nature+sp``
  its natures) reads the same hypotheses, sheets and worlds bit for bit, and its worlds show
  the true HP only as the floored per cent. The control: ``oracle`` reads the change;
- **the evidence moves the read**: who moved first and a hit taken move the mass to the true
  SP, through `OtsSeatBelief.posterior` and a seat record's `OtsSeatBelief.read`;
- **the selection's sheets** are the exact top K of the product;
- **the wiring**: `CtsSeat`'s ots mode, a pair through `ctsmatch.play_pair` and the driver,
  ``--ots-hidden`` / ``sp_belief=`` / ``--spread-pools`` parsing, ``play_human --hidden-sp``'s
  sheet and flags, the kifu formats and the analysis branch.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from pokeuraou import ctsmatch, humanplay, kifu_v2, ots_belief, timematch
from pokeuraou.cts_likelihood import DamageObservation, SpeedObservation
from pokeuraou.ots_belief import OtsSeatBelief, sp_belief_config, sp_distribution
from pokeuraou.priors import SampledSet
from pokeuraou.rankedentry import REG_MD, FieldPrior, neutral_spread, spread_sets_from_teams
from pokeuraou.regulation import STAT_IDS, load_regulation, regulation_dir, to_id
from pokeuraou.selfplay import _opening, position_from_sets
from pokeuraou.standings import Standings

from ._harness import load_tool
from .test_cts_match import _arm, _field, served  # noqa: F401 - the fixture
from .test_timematch import pool  # noqa: F401 - the fixture


@pytest.fixture(scope="module")
def md():  # noqa: ANN201
    if not (regulation_dir() / f"{REG_MD}.json").exists():
        pytest.skip("Reg M-D regulation dump missing")
    return load_regulation(REG_MD)


def _set(species: str, item: str | None, ability: str, nature: str, sp: tuple[int, ...],
         moves: list[str]) -> SampledSet:
    return SampledSet(species=species, ability=ability, item=item, nature=nature,
                      sp=dict(zip(STAT_IDS, sp, strict=True)), moves=moves)


BULKY_RILLA = (32, 32, 0, 0, 2, 0)
FAST_RILLA = (2, 32, 0, 0, 0, 32)
BULKY_TRAN = (32, 0, 0, 2, 32, 0)
FAST_TRAN = (2, 0, 0, 32, 0, 32)
RILLA = _set("rillaboom", "miracleseed", "grassysurge", "Adamant", FAST_RILLA,
             ["woodhammer", "grassyglide", "fakeout", "protect"])
TRAN = _set("heatran", "assaultvest", "flashfire", "Modest", BULKY_TRAN,
            ["heatwave", "earthpower", "flashcannon", "eruption"])
INCINEROAR = _set("incineroar", "sitrusberry", "intimidate", "Careful", (32, 0, 2, 0, 32, 0),
                  ["fakeout", "flareblitz", "knockoff", "partingshot"])
#: 122 Speed: a fast Rillaboom (137) outspeeds it, a bulky one (105) does not.
SLOW_CHOMP = _set("garchomp", "lifeorb", "roughskin", "Adamant", (2, 32, 0, 0, 32, 0),
                  ["earthquake", "dragonclaw", "protect", "rockslide"])
SPECIAL_CHOMP = _set("garchomp", "lifeorb", "roughskin", "Modest", (2, 0, 0, 32, 0, 32),
                     ["earthpower", "dracometeor", "protect", "earthquake"])
WHIMSICOTT = _set("whimsicott", "focussash", "prankster", "Timid", (2, 0, 0, 32, 0, 32),
                  ["tailwind", "moonblast", "encore", "protect"])
SHEET = [RILLA, TRAN, INCINEROAR, WHIMSICOTT]


@pytest.fixture(scope="module")
def prior(md):  # noqa: ANN001, ANN201
    """Rillaboom: Adamant bulky 3 and fast 3, a Jolly fast 2 (written ``jolly``), one pasted
    spread past the bounds. Heatran: Modest bulky 3, fast 3. Incineroar: none."""
    spreads = (
        [("rillaboom", "Adamant", BULKY_RILLA)] * 3 + [("rillaboom", "Adamant", FAST_RILLA)] * 3
        + [("rillaboom", "jolly", FAST_RILLA)] * 2
        + [("rillaboom", "Adamant", (32, 32, 32, 0, 0, 0))]  # 96 in all: never kept
        + [("heatran", "Modest", BULKY_TRAN)] * 3 + [("heatran", "Modest", FAST_TRAN)] * 3
    )
    standings = Standings(event="Synthetic", event_format=REG_MD, player_count=0, teams=[])
    return FieldPrior(md, standings, None, spread_sets=spreads)


def _sp(values: dict[str, int] | tuple[int, ...]) -> tuple[int, ...]:
    return tuple(int(values[k]) for k in STAT_IDS) if isinstance(values, dict) else tuple(values)


def _resp(sheet: list[SampledSet], sp: tuple[int, ...] = (0, 0, 32, 0, 32, 2), nature: str | None = None,
          ) -> list[SampledSet]:
    """The same sheet with every SP (and, given, nature) changed: what the other side hides."""
    return [replace(s, sp=dict(zip(STAT_IDS, sp, strict=True)), nature=nature or s.nature) for s in sheet]


# ----------------------------------------------------------------------------- the specs


def test_modes_and_beliefs_parse() -> None:
    assert ots_belief.parse_mode(None) == "sp" == ots_belief.DEFAULT_MODE
    assert ots_belief.parse_mode("nature-sp") == "nature+sp" == ots_belief.parse_mode("Nature_SP")
    with pytest.raises(ValueError):
        ots_belief.parse_mode("item")
    default = sp_belief_config(None)
    assert (default.name, default.kind, default.hp, default.item) == (
        "evidence+hp+item", "evidence", True, True,
    )
    got = sp_belief_config("evidence+ev_guard+h3")
    assert (got.kind, got.evidence, got.hypotheses) == ("evidence", "guard", 3)
    assert got.name == "evidence+ev_guard+h3"
    for kind in ots_belief.SP_BELIEFS:
        assert sp_belief_config(kind).kind == kind
    for bad in ("v3", "evidence+ev_bogus", "prior+h0", "oracle+x"):
        with pytest.raises(ValueError):
            sp_belief_config(bad)


# ----------------------------------------------------------------------------- the prior


def test_the_sp_prior_stays_in_bounds_and_backs_off(md, prior) -> None:  # noqa: ANN001
    reg_neutral = _sp(neutral_spread(md, "rillaboom"))
    got = sp_distribution(md, prior, "rillaboom", "Adamant", hypotheses=8)
    assert abs(sum(p for _sp, p, _s in got) - 1.0) < 1e-9
    for sp, _p, _source in got:
        assert all(0 <= v <= 32 for v in sp) and sum(sp) <= 66
    assert (32, 32, 32, 0, 0, 0) not in {sp for sp, _p, _s in got}
    ranked = {sp: (p, s) for sp, p, s in got}
    # The Adamant pastes (3 each) hold nearly all of it; the backoff leans to the species'
    # (FAST: 5 of its 8 legal pastes), and Rillaboom's neutral spread is that one.
    assert ranked[BULKY_RILLA][1] == ranked[FAST_RILLA][1] == "pool-nature"
    assert ranked[FAST_RILLA][0] > ranked[BULKY_RILLA][0] > 0.45
    assert reg_neutral == FAST_RILLA and len(got) == 2
    tran = {sp: s for sp, _p, s in sp_distribution(md, prior, "heatran", "Modest")}
    assert tran[BULKY_TRAN] == "pool-nature"
    # Jolly was pasted lower-case: it is read as Jolly, so FAST is all of it.
    jolly = sp_distribution(md, prior, "rillaboom", "Jolly")
    assert jolly[0][0] == FAST_RILLA and jolly[0][2] == "pool-nature" and jolly[0][1] > 0.85
    # A nature nobody pasted backs off to the species.
    brave = sp_distribution(md, prior, "rillaboom", "Brave")
    assert {s for _sp, _p, s in brave} <= {"pool-species", "neutral"}
    assert brave[0][0] == FAST_RILLA  # 5 of the 8 legal pastes
    # A species nobody pasted: the neutral spread alone.
    assert sp_distribution(md, prior, "incineroar", "Careful") == [
        (_sp(neutral_spread(md, "incineroar")), 1.0, "neutral")]
    assert len(sp_distribution(md, prior, "rillaboom", "Adamant", hypotheses=2)) == 2
    assert ots_belief.canonical_nature(md, "modest") == "Modest" == ots_belief.canonical_nature(md, "Modest")


def test_sp_mode_keeps_the_sheets_nature(md, prior) -> None:  # noqa: ANN001
    seat = OtsSeatBelief(md, prior, SHEET, mode="sp", config="prior")
    assert seat.knowledge == "ots-sp"
    for s in SHEET:
        hyps = seat.hypotheses(to_id(s.species))
        assert {h.nature for h in hyps} == {s.nature}
        assert abs(sum(h.prior for h in hyps) - 1.0) < 1e-9
        assert all(0 <= v <= 32 for h in hyps for v in h.sp) and all(sum(h.sp) <= 66 for h in hyps)
        public = seat.public[to_id(s.species)]
        assert _sp(public.sp) == _sp(neutral_spread(md, to_id(s.species)))
        assert (public.item, public.ability, list(public.moves)) == (s.item, s.ability, list(s.moves))


def test_nature_sp_mode_reads_the_nature_from_the_field(md, prior) -> None:  # noqa: ANN001
    seat = OtsSeatBelief(md, prior, SHEET, mode="nature+sp", config="prior")
    assert seat.knowledge == "ots-nature-sp"
    assert all(p.nature == "" for p in seat.public.values())
    hyps = seat.hypotheses("rillaboom")
    by_nature: dict[str, float] = {}
    for h in hyps:
        by_nature[h.nature] = by_nature.get(h.nature, 0.0) + h.prior
    # 6 Adamant and 2 jolly pastes (the bad one still names a nature): one spelling each.
    assert set(by_nature) == {"Adamant", "Jolly"}
    assert by_nature["Adamant"] > by_nature["Jolly"] > 0.1
    assert abs(sum(by_nature.values()) - 1.0) < 1e-9
    # A species with no field data guesses one nature from the moves.
    assert len({h.nature for h in seat.hypotheses("incineroar")}) == 1


def test_neutral_and_oracle_put_all_mass_on_one(md, prior) -> None:  # noqa: ANN001
    neutral = OtsSeatBelief(md, prior, SHEET, config="neutral")
    oracle = OtsSeatBelief(md, prior, SHEET, config="oracle")
    for s in SHEET:
        sid = to_id(s.species)
        (n,) = neutral.hypotheses(sid)
        assert (n.nature, n.sp, n.prior, n.source) == (
            s.nature, _sp(neutral_spread(md, sid)), 1.0, "neutral")
        (o,) = oracle.hypotheses(sid)
        assert (o.nature, o.sp, o.prior, o.source) == (s.nature, _sp(s.sp), 1.0, "oracle")
    # Only the oracle keeps the truth.
    assert not neutral._oracle and oracle._oracle  # noqa: SLF001
    # nature+sp's neutral takes the field's likeliest nature.
    assert OtsSeatBelief(md, prior, SHEET, mode="nature+sp", config="neutral").hypotheses(
        "rillaboom")[0].nature == "Adamant"


# ----------------------------------------------------------------------------- no leak


@pytest.mark.parametrize("mode", ["sp", "nature+sp"])
def test_the_read_does_not_depend_on_the_hidden_sp(md, prior, mode) -> None:  # noqa: ANN001
    changed = _resp(SHEET, nature="Bold" if mode == "nature+sp" else None)
    got = []
    for sheet in (SHEET, changed):
        seat = OtsSeatBelief(md, prior, sheet, mode=mode, config="evidence")
        read = seat.read({"decisions": []}, seat.six, particles=4)
        got.append((
            {sid: [(h.nature, h.sp, h.prior) for h in seat.hypotheses(sid)] for sid in seat.six},
            json.dumps({sid: b.to_json() for sid, b in read.items()}, sort_keys=True),
            [(w, [(s.nature, _sp(s.sp)) for s in sets]) for w, sets in seat.sheets(4, particles=4)],
        ))
    assert got[0] == got[1]
    # The control: the oracle reads the change.
    oracles = [OtsSeatBelief(md, prior, s, mode=mode, config="oracle").hypotheses("rillaboom")
               for s in (SHEET, changed)]
    assert oracles[0] != oracles[1]


def test_a_read_is_deterministic(md, prior) -> None:  # noqa: ANN001
    reads = [json.dumps({k: v.to_json() for k, v in OtsSeatBelief(md, prior, SHEET).read(
        {"decisions": []}, [s.species for s in SHEET], particles=4).items()}, sort_keys=True)
        for _ in range(2)]
    assert reads[0] == reads[1]


# ----------------------------------------------------------------------------- the evidence


def _fast_mass(rows: list[tuple[Any, float]], fast: tuple[int, ...]) -> float:
    return sum(p for h, p in rows if h.sp == fast)


def test_moving_first_moves_the_mass_to_the_fast_spread(md, prior) -> None:  # noqa: ANN001
    pos = _opening(md, [SLOW_CHOMP, INCINEROAR], [RILLA, TRAN]).to_json()
    seat = OtsSeatBelief(md, prior, SHEET, config="evidence")
    before, _j, _s = seat.posterior("rillaboom", None)
    obs = SpeedObservation(turn=0, species="rillaboom", unknown=(1, 0), first=(1, 0), second=(0, 0),
                           first_move="woodhammer", second_move="earthquake", position=pos, label="order")
    after, joint, scored = seat.posterior("rillaboom", [obs])
    assert joint is not None and scored is not None
    assert abs(sum(p for _h, p in after) - 1.0) < 1e-9
    assert _fast_mass(before, FAST_RILLA) < 0.55
    assert _fast_mass(after, FAST_RILLA) > 0.9
    assert after[0][0].sp == FAST_RILLA
    # The prior belief never moves.
    flat, joint, _s = OtsSeatBelief(md, prior, SHEET, config="prior").posterior("rillaboom", [obs])
    assert joint is None and _fast_mass(flat, FAST_RILLA) == pytest.approx(_fast_mass(before, FAST_RILLA))


def test_a_hit_taken_moves_the_mass_to_the_true_bulk(md, prior) -> None:  # noqa: ANN001
    from pokeuraou import cts_likelihood
    from pokeuraou.rankedentry import JointCandidate

    pos = _opening(md, [SPECIAL_CHOMP, INCINEROAR], [TRAN, RILLA]).to_json()
    truth = JointCandidate("assaultvest", "flashfire", "Modest", BULKY_TRAN, "bulky", 1.0)
    probe = [DamageObservation(turn=0, species="heatran", unknown=(1, 0), attacker=(0, 0), defender=(1, 0),
                               move="dracometeor", position=pos, crit=False, pct_before=100, pct_after=p)
             for p in range(101)]
    raw = cts_likelihood.score(md, probe, [truth]).raw[:, 0]
    pct = max(range(101), key=lambda p: (raw[p] if raw[p] == raw[p] else -1.0))
    obs = DamageObservation(turn=0, species="heatran", unknown=(1, 0), attacker=(0, 0), defender=(1, 0),
                            move="dracometeor", position=pos, crit=None, pct_before=100, pct_after=pct,
                            label="draco")
    seat = OtsSeatBelief(md, prior, SHEET, config="evidence")
    before, _j, _s = seat.posterior("heatran", None)
    after, _j, _s = seat.posterior("heatran", [obs])
    assert _fast_mass(after, BULKY_TRAN) > _fast_mass(before, BULKY_TRAN) + 0.3
    assert after[0][0].sp == BULKY_TRAN


def _record(pos: dict[str, Any], turns: list[list[dict[str, Any]]]) -> dict[str, Any]:
    decisions = [{"position": pos, "timeline": tl, "seenVersion": 2} for tl in [*turns, []]]
    return {"format": "ots-sp", "foeSix": [to_id(s.species) for s in SHEET], "decisions": decisions}


def _action(side: str, actor: str, move: str) -> dict[str, Any]:
    return {"kind": "action", "side": side, "actor": actor, "move": move, "effects": []}


def test_a_seat_record_is_read_strictly_before_the_decision(md, prior) -> None:  # noqa: ANN001
    pos = _opening(md, [SLOW_CHOMP, INCINEROAR], [RILLA, TRAN]).to_json()
    record = _record(pos, [[_action("opponent", "rillaboom", "woodhammer"),
                            _action("ally", "garchomp", "earthquake")]])
    seat = OtsSeatBelief(md, prior, SHEET, config="evidence")
    six = [to_id(s.species) for s in SHEET]
    # Before any turn was played nothing is read.
    early = seat.read({**record, "decisions": []}, six, particles=4)
    assert not early["rillaboom"].evidence and seat.evidence_applied == 0
    read = seat.read(record, six, particles=4)
    assert seat.evidence_applied >= 1 and read["rillaboom"].evidence
    best = read["rillaboom"].candidates[0]
    assert best.sampled.sp["spe"] == 32 and best.prob > 0.9 and best.source == "ots-pool-nature"
    assert read["rillaboom"].observed_item == "miracleseed"
    assert [m["id"] for m in read["rillaboom"].move_probs] == RILLA.moves
    assert len(read["rillaboom"].candidates) <= 4 and seat.last_ms > 0.0
    assert seat.last_rows["rillaboom"][0][0].sp == FAST_RILLA
    # The analysis reader (a kifu, the sheet's true SP never read) agrees.
    kifu = {**record, "teamSheets": [{}, {"sheet": [
        {"species": s.species, "item": s.item, "ability": s.ability, "nature": s.nature,
         "moves": s.moves, "sp": {"hp": 9, "spe": 0}} for s in SHEET]}]}
    n = len(record["decisions"])
    got = ots_belief.build_match_ots_belief(kifu, md, n, prior=prior, belief="evidence")
    assert got["rillaboom"].candidates[0].sampled.sp["spe"] == 32
    assert ots_belief.build_match_ots_belief(kifu, md, 0, prior=prior)["rillaboom"].evidence == []


# ----------------------------------------------------------------------------- the selection


def test_the_sheets_are_the_exact_top_k(md, prior) -> None:  # noqa: ANN001
    seat = OtsSeatBelief(md, prior, SHEET, config="evidence")
    got = seat.sheets(3, particles=3)
    assert len(got) == 3 and abs(sum(w for w, _s in got) - 1.0) < 1e-9
    assert [w for w, _s in got] == sorted((w for w, _s in got), reverse=True)
    assert all([s.species for s in sets] == [s.species for s in SHEET] for _w, sets in got)
    # Brute force over every combination.
    per = []
    for s in SHEET:
        hyps = seat.hypotheses(to_id(s.species))[:3]
        total = sum(h.prior for h in hyps)
        per.append([(h.prior / total, (h.nature, h.sp)) for h in hyps])
    every = sorted((float(math.prod(p for p, _k in combo)), [k for _p, k in combo])
                   for combo in itertools.product(*per))[::-1][:3]
    assert [w for w, _k in every] == pytest.approx([w * sum(w for w, _k in every) for w, _s in got])
    assert [[(s.nature, _sp(s.sp)) for s in sets] for _w, sets in got] == [k for _w, k in every]


# ----------------------------------------------------------------------------- the seat


def _spread_field(reg, rosters) -> FieldPrior:  # noqa: ANN001
    """`test_cts_match._field` with the pool's own sets as pasted spreads, and a bulky one each."""
    field = _field(reg, rosters)
    spreads = []
    for roster in rosters:
        for s in roster.sets:
            spreads.append((to_id(s.species), s.nature, _sp(s.sp)))
            spreads.append((to_id(s.species), s.nature, (32, 0, 2, 0, 32, 0)))
    return FieldPrior(reg, field.standings, None, spread_sets=spreads)


@pytest.fixture(scope="module")
def ots_settings(pool):  # noqa: ANN001, ANN201, F811
    return ctsmatch.CtsSettings(prior=_spread_field(pool.reg, pool.teams), selection="d1", ots="sp")


@pytest.mark.parametrize("mode", ["sp", "nature+sp"])
def test_a_seats_worlds_hide_the_sp_and_the_exact_hp(pool, ots_settings, mode) -> None:  # noqa: ANN001, F811
    reg = pool.reg
    settings = replace(ots_settings, ots=mode)
    mine, theirs = pool.teams[0], pool.teams[1]
    changed = _resp(list(theirs.sets), nature="Bold" if mode == "nature+sp" else None)
    got = []
    for sheet in (list(theirs.sets), changed):
        pos = position_from_sets(reg, list(mine.sets[:4]), sheet[:4])
        foe = pos.sides[1].active_pokemon()[0]
        foe.hp = foe.maxhp * 37 // 100 + 1
        seat = ctsmatch.CtsSeat(reg, 0, sheet, settings, sp_belief="evidence")
        assert seat.knowledge == ctsmatch.CtsSettings(prior=settings.prior, ots=mode).knowledge
        worlds = seat.worlds(pos)
        seen = worlds[0].position.sides[1].active_pokemon()[0]
        assert 100 * seen.hp // seen.maxhp == 100 * foe.hp // foe.maxhp
        got.append(([(round(w.weight, 12), w.position.to_json()) for w in worlds], pos.to_json()))
    assert got[0][1] != got[1][1], "the truths differ"
    assert got[0][0] == got[1][0]
    assert len(got[0][0]) > 1
    # The control: the oracle seat reads the true SP.
    oracle = [ctsmatch.CtsSeat(reg, 0, sheet, settings, sp_belief="oracle").worlds(
        position_from_sets(reg, list(mine.sets[:4]), sheet[:4])) for sheet in (list(theirs.sets), changed)]
    assert [w.position.to_json() for w in oracle[0]] != [w.position.to_json() for w in oracle[1]]
    diag = ctsmatch.CtsSeat(reg, 0, list(theirs.sets), settings).diagnostics()
    assert diag["knowledge"] == ots_belief.KNOWLEDGE[mode]


def test_an_ots_pair_reads_both_seats(pool, served, ots_settings) -> None:  # noqa: ANN001, F811
    settings = replace(ots_settings, log=True)
    tested = timematch.parse_condition(ctsmatch.arm_spec("a:seconds=0.3,clock=count,sp_belief=evidence"))
    other = timematch.parse_condition(ctsmatch.arm_spec("b:seconds=0.2,clock=count,sp_belief=oracle"))
    match = timematch.Match(reg=pool.reg, evaluate=served[0], leaf_name="exact", rank_fill="q-nocover",
                            bench_drop="none", tested=tested, other=other, seed=3, max_turns=4, cts=settings)
    lines = ctsmatch.play_pair(match, 0, (pool.teams[0], pool.teams[1]))
    assert [ln["conditions"] for ln in lines] == [["a", "b"], ["b", "a"]]
    for line in lines:
        assert line["fallbacks"] == [0, 0]
        assert line["cts"]["knowledge"] == "ots-sp"
        assert "ctsLog" in line and len(line["ctsLog"]["sheets"]) == 2
        for seat in line["cts"]["seats"]:
            assert seat["knowledge"] == "ots-sp" and seat["updates"] >= 1
            assert seat["droppedWorlds"] == 0
    assert set(ctsmatch.summarise(lines)) == {"a", "b"}


# ----------------------------------------------------------------------------- the driver


def test_the_time_match_flags(tmp_path: Path) -> None:
    time_match = load_tool("time_match")
    base = ["--arm", "a:seconds=1", "--arm", "b:seconds=1,sp_belief=oracle", "--out", "x", "--pairs", "1"]
    got = time_match.parse_args([*base, "--ots-hidden", "sp", "--spread-pools", "p1", str(tmp_path),
                                 "--belief-log"])
    assert got.ots_hidden == "sp" and not got.cts and got.cts_log
    assert got.cts_spread_pools == ["p1", str(tmp_path)]
    assert all("search=sm" in a and "oracle=none" in a for a in got.arm)
    assert time_match.reads_seats(got)
    assert time_match.parse_args([*base, "--ots-hidden", "nature+sp"]).ots_hidden == "nature+sp"
    plain = ["--arm", "a:seconds=1", "--arm", "b:seconds=2", "--out", "x", "--pairs", "1"]
    assert not time_match.reads_seats(time_match.parse_args(plain))
    for bad in ([*base, "--ots-hidden", "sp", "--cts"],
                [*base],  # sp_belief= without --ots-hidden
                [*plain, "--ots-hidden", "sp", "--arm", "c:seconds=1,cts_belief=v3"],
                [*plain, "--spread-pools", "p1"],
                [*plain, "--ots-hidden", "item"],
                ["--arm", "a:seconds=1,sp_belief=bogus", "--arm", "b:seconds=1", "--out", "x",
                 "--pairs", "1", "--ots-hidden", "sp"]):
        with pytest.raises(SystemExit):
            time_match.parse_args(bad)


def test_the_condition_key_sp_belief() -> None:
    got = timematch.parse_condition("a:seconds=1,sp_belief=prior+h4")
    assert got.sp_belief == "prior+h4"
    assert got.to_json()["sp_belief"] == "prior+h4"
    plain = timematch.parse_condition("a:seconds=1")
    assert plain.sp_belief is None and "sp_belief" not in plain.to_json()
    assert ctsmatch.sp_belief_of(plain) == "evidence+hp+item"
    with pytest.raises(ValueError):
        timematch.parse_condition("a:seconds=1,sp_belief=v3")


def test_one_ots_pair_through_the_driver(pool, served, tmp_path) -> None:  # noqa: ANN001, F811
    from pokeuraou.regulation import repo_root

    from .test_cts_match import _field_file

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
    code = load_tool("time_match").main([
        "--out", str(out), "--pairs", "1", "--parallel", "1", "--max-turns", "4",
        "--arm", "a:seconds=0.3,clock=count", "--arm", "b:seconds=0.2,clock=count,sp_belief=prior",
        "--pool", str(tmp_path / "pool.json"), "--inference", served[1],
        "--value", str(tmp_path / "exact.pt"), "--vpq-model", str(tmp_path / "vpq-exact-stub.pt"),
        "--ots-hidden", "sp", "--cts-prior", str(tmp_path / "field.json"),
        "--spread-pools", str(tmp_path / "pool.json"), "--cts-log", "--sprt", "0", "10", "--aivat",
    ])
    logs = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in (out / "logs").glob("*"))
    assert code == 0, logs
    settings_json = json.loads((out / "settings.json").read_bytes())
    assert settings_json["otsHidden"] == "sp" and "cts" not in settings_json
    assert list(settings_json["ctsPrior"]["spreadPools"]) == ["pool"]
    summary = json.loads((out / "summary.json").read_bytes())
    assert summary["games"] == 2, logs
    assert summary["fallbacks"] == {"a": 0, "b": 0}
    games = [json.loads(raw) for raw in (out / "games-worker0.jsonl").read_bytes().splitlines()]
    assert all(g["cts"]["knowledge"] == "ots-sp" for g in games)
    assert all("aivat" in g for g in games)
    assert list(out.glob("ctslog-worker*.jsonl"))
    assert "open team sheet, sp hidden" in logs


# ----------------------------------------------------------------------------- play_human


def test_a_hidden_sheet_shows_no_sp(md) -> None:  # noqa: ANN001
    whole = humanplay.render_sheet(md, SHEET)
    assert "SP 2-32-0-0-0-32" in whole
    hidden = humanplay.render_sheet(md, SHEET, hidden="sp")
    assert "SP ?" in hidden and "2-32-0-0-0-32" not in hidden and "Adamant" in hidden
    both = humanplay.render_sheet(md, SHEET, hidden="nature+sp")
    assert "Adamant" not in both and "Modest" not in both and "/ ? /" in both
    view = humanplay.sheet_view(SHEET, None, md, hidden="sp")
    assert all(v["sp"] is None for v in view) and view[0]["nature"] == "Adamant"
    assert humanplay.sheet_view(SHEET, None, md, hidden="nature+sp")[0]["nature"] == "?"
    assert humanplay.sheet_view(SHEET, None, md)[0]["sp"] is not None


def test_the_play_human_flags() -> None:
    play_human = load_tool("play_human")
    for bad in (["--hidden-nature"], ["--sp-belief", "prior"], ["--spread-pools", "x"],
                ["--hidden-sp", "--sp-belief", "v3"], ["--hidden-sp", "item"]):
        with pytest.raises(SystemExit):
            play_human.main(bad)

    class Config:
        vpq = None

    with pytest.raises(SystemExit, match="VPQ"):
        play_human.hidden_sp_setup(
            type("A", (), {"spread_pools": None, "hidden_sp": "sp", "sp_belief": None})(), None, Config(),
            print)


def test_hidden_sp_plays_through_its_own_game(pool, served, ots_settings) -> None:  # noqa: ANN001, F811
    """`play_human --hidden-sp`'s game: the agent selects over the sheets it believes in and
    reads every move through its seat; the person's sheet shows no SP."""
    play_human = load_tool("play_human")
    match = timematch.Match(reg=pool.reg, evaluate=served[0], leaf_name="exact", rank_fill="q-nocover",
                            bench_drop="none", tested=_arm("a", 0.3), other=_arm("b", 0.3), seed=1,
                            max_turns=3, cts=ots_settings)
    seat_agent = match.agent(match.tested)
    hidden = {"settings": ots_settings, "mode": "sp", "sp_belief": "evidence"}
    said: list[str] = []
    kwargs = play_human.hidden_sp_game(hidden, seat_agent, pool.teams[0], pool.teams[1], 0, None, said.append)
    assert kwargs["hidden"] == "sp" and kwargs["agent_entry"] is not None
    assert any("SP sheets" in s for s in said)
    payload, _clock, game = humanplay.play(
        seat_agent, humanplay.PolicyPerson("first"), (pool.teams[0], pool.teams[1]),
        agent_side=0, seed=1, game_index=0, max_turns=3, **kwargs,
    )
    assert isinstance(game, ctsmatch.HiddenSpHumanGame)
    assert payload["format"] == "ots-sp"
    assert game.cts_seats[0] is not None and game.cts_seats[0].diag["updates"] >= 1


# ----------------------------------------------------------------------------- records and analysis


def test_the_kifu_formats_take_the_hidden_sp_ones() -> None:
    assert set(ots_belief.KNOWLEDGE.values()) <= set(kifu_v2.FORMATS)
    for fmt in ("ots-sp", "ots-nature-sp"):
        assert kifu_v2.match_format({"format": fmt}) == fmt


def test_the_analysis_reads_a_hidden_sp_record() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "pokeuraou" / "analysis.py").read_text(
        encoding="utf-8")
    assert "build_match_ots_belief(" in source and '"ots-sp", "ots-nature-sp"' in source


# ----------------------------------------------------------------------------- the +item tier

AV_RILLA = _set("rillaboom", "assaultvest", "grassysurge", "Adamant", BULKY_RILLA,
                ["woodhammer", "grassyglide", "fakeout", "protect"])
SCARF_RILLA = _set("rillaboom", "choicescarf", "grassysurge", "Adamant", FAST_RILLA,
                   ["woodhammer", "grassyglide", "fakeout", "protect"])
LIFE_RILLA = replace(AV_RILLA, item="lifeorb")


def _item_rows() -> list[tuple[str, str, tuple[int, ...], str]]:
    """Rillaboom Adamant: bulky on Assault Vest x4, fast on Choice Scarf x4; Jolly fast on
    Scarf x2 (a nature the Adamant rows must not leak into)."""
    return ([("rillaboom", "Adamant", BULKY_RILLA, "assaultvest")] * 4
            + [("rillaboom", "Adamant", FAST_RILLA, "choicescarf")] * 4
            + [("rillaboom", "Jolly", FAST_RILLA, "choicescarf")] * 2)


def _prior_of(md, rows) -> FieldPrior:  # noqa: ANN001
    standings = Standings(event="Synthetic", event_format=REG_MD, player_count=0, teams=[])
    return FieldPrior(md, standings, None, spread_sets=rows)


def test_the_item_knob_parses() -> None:
    assert (sp_belief_config("evidence").item, sp_belief_config("prior").item) == (False, False)
    got = sp_belief_config("evidence+item")
    assert (got.kind, got.item, got.item_pseudo, got.name) == (
        "evidence", True, ots_belief.ITEM_PSEUDO, "evidence+item")
    both = sp_belief_config("evidence+hp+item")
    assert (both.kind, both.hp, both.item) == ("evidence", True, True)
    assert sp_belief_config("prior+item").kind == "prior" and sp_belief_config("prior+item").item
    tuned = sp_belief_config("prior+itemp2")
    assert (tuned.item, tuned.item_pseudo) == (True, 2.0)
    assert sp_belief_config("evidence+h3+item+basis0.1").item
    for bad in ("evidence+itemp0", "evidence+itemp", "evidence+itemp-1", "evidence+items", "evidence+itemx"):
        with pytest.raises(ValueError):
            sp_belief_config(bad)


def test_pool_items_are_kept_beside_the_spreads(md) -> None:  # noqa: ANN001
    pasted = [{"species": "Rillaboom", "nature": "Adamant", "item": "Assault Vest",
               "sp": {"hp": 32, "atk": 32}},
              {"species": "Incineroar", "nature": "Careful", "sp": {"hp": 32}},
              {"species": "Heatran", "nature": "Modest", "item": "Leftovers", "sp": {"spa": 32},
               "spSource": "filled"}]
    plain, read = spread_sets_from_teams(md, [pasted])
    assert read == 1 and plain == [("rillaboom", "Adamant", (32, 32, 0, 0, 0, 0)),
                                   ("incineroar", "Careful", (32, 0, 0, 0, 0, 0))]
    rows, read = spread_sets_from_teams(md, [pasted], with_items=True)
    assert read == 1 and rows == [("rillaboom", "Adamant", (32, 32, 0, 0, 0, 0), "assaultvest"),
                                  ("incineroar", "Careful", (32, 0, 0, 0, 0, 0), "")]  # filled: skipped
    prior = _prior_of(md, rows)
    assert prior.spreads["rillaboom"] == [("Adamant", (32, 32, 0, 0, 0, 0))]
    assert prior.spread_items == {"rillaboom": ["assaultvest"], "incineroar": [""]}
    assert prior.spread_set_rows() == rows
    # Three-field rows are still read: no item known.
    bare = _prior_of(md, plain)
    assert bare.spreads == prior.spreads and bare.spread_items == {"rillaboom": [""], "incineroar": [""]}
    assert bare.spread_item_ids("heatran") == []


def test_the_default_is_bit_for_bit_unchanged_by_items(md) -> None:  # noqa: ANN001
    with_items = _prior_of(md, _item_rows())
    without = _prior_of(md, [row[:3] for row in _item_rows()])
    assert with_items.spreads == without.spreads
    for nature in ("Adamant", "Jolly", "Brave"):
        assert (sp_distribution(md, with_items, "rillaboom", nature)
                == sp_distribution(md, without, "rillaboom", nature)
                == sp_distribution(md, with_items, "rillaboom", nature, item=None))
    for belief in ("evidence", "prior"):
        for mode in ("sp", "nature+sp"):
            for sheet in ([AV_RILLA, SCARF_RILLA], [LIFE_RILLA]):
                a = OtsSeatBelief(md, with_items, sheet, mode=mode, config=belief).hypotheses("rillaboom")
                b = OtsSeatBelief(md, without, sheet, mode=mode, config=belief).hypotheses("rillaboom")
                assert a == b
    # +item on a sheet without an item (or a prior that never saw the item) changes nothing.
    noitem = replace(AV_RILLA, item=None)
    for sheet, prior in (([noitem], with_items), ([LIFE_RILLA], with_items), ([AV_RILLA], without)):
        assert (OtsSeatBelief(md, prior, sheet, config="prior+item").hypotheses("rillaboom")
                == OtsSeatBelief(md, prior, sheet, config="prior").hypotheses("rillaboom"))


def test_the_item_tier_separates_spreads_by_item(md) -> None:  # noqa: ANN001
    prior = _prior_of(md, _item_rows())
    base = {sp: p for sp, p, _s in sp_distribution(md, prior, "rillaboom", "Adamant")}
    # Without the item, 4 and 4 (and the neutral = FAST backoff): near even, FAST a hair ahead.
    assert abs(base[BULKY_RILLA] - base[FAST_RILLA]) < 0.1
    vest = sp_distribution(md, prior, "rillaboom", "Adamant", item="assaultvest")
    scarf = sp_distribution(md, prior, "rillaboom", "Adamant", item="choicescarf")
    for got in (vest, scarf):
        assert abs(sum(p for _sp, p, _s in got) - 1.0) < 1e-9
    assert vest[0][0] == BULKY_RILLA and vest[0][1] > 0.85 and vest[0][2] == "pool-item"
    assert scarf[0][0] == FAST_RILLA and scarf[0][1] > 0.85 and scarf[0][2] == "pool-item"
    # Through the seat: the same species and nature, the other item, the other top spread.
    for sheet, top in (([AV_RILLA], BULKY_RILLA), ([SCARF_RILLA], FAST_RILLA)):
        plain = OtsSeatBelief(md, prior, sheet, config="prior").hypotheses("rillaboom")
        itemed = OtsSeatBelief(md, prior, sheet, config="prior+item").hypotheses("rillaboom")
        assert itemed[0].sp == top and itemed[0].prior > 0.85 > plain[0].prior
        assert abs(sum(h.prior for h in itemed) - 1.0) < 1e-9
    # `itemp<x>`: a heavier pseudo-count leans back to (species, nature).
    light = OtsSeatBelief(md, prior, [AV_RILLA], config="prior+itemp0.1").hypotheses("rillaboom")
    heavy = OtsSeatBelief(md, prior, [AV_RILLA], config="prior+itemp8").hypotheses("rillaboom")
    assert light[0].prior > heavy[0].prior > 0.5
    # Another nature's pastes do not count: Jolly + Assault Vest has none, so it is (species, Jolly).
    jolly = sp_distribution(md, prior, "rillaboom", "Jolly", item="assaultvest")
    assert jolly == sp_distribution(md, prior, "rillaboom", "Jolly")


def test_the_item_tier_backs_off_to_the_nature_smoothly(md) -> None:  # noqa: ANN001
    prior = _prior_of(md, _item_rows() + [("rillaboom", "Adamant", (2, 32, 0, 0, 0, 32), "lifeorb")])
    nat = {sp: p for sp, p, _s in sp_distribution(md, prior, "rillaboom", "Adamant")}
    # 0 observations of (rillaboom, sitrusberry, Adamant): exactly the (species, nature) read.
    assert (sp_distribution(md, prior, "rillaboom", "Adamant", item="sitrusberry")
            == sp_distribution(md, prior, "rillaboom", "Adamant"))
    # 1 observation moves the read towards it by 1 / (1 + pseudo), no further.
    odd = (2, 32, 0, 0, 0, 32)
    one = {sp: p for sp, p, _s in sp_distribution(md, prior, "rillaboom", "Adamant", item="lifeorb")}
    pseudo = ots_belief.ITEM_PSEUDO
    assert one[odd] == pytest.approx((1 + pseudo * nat[odd]) / (1 + pseudo))
    assert one[BULKY_RILLA] == pytest.approx(pseudo * nat[BULKY_RILLA] / (1 + pseudo))
    assert nat[odd] < one[odd] < 1.0 and abs(sum(one.values()) - 1.0) < 1e-9
    # 4 observations: closer to the item's spread than 1 observation was.
    four = {sp: p for sp, p, _s in sp_distribution(md, prior, "rillaboom", "Adamant", item="assaultvest")}
    assert four[BULKY_RILLA] == pytest.approx((4 + pseudo * nat[BULKY_RILLA]) / (4 + pseudo))
    assert four[BULKY_RILLA] > one[odd] > nat[odd]


def test_the_item_tier_works_when_the_nature_is_hidden_too(md) -> None:  # noqa: ANN001
    prior = _prior_of(md, _item_rows())
    scarf = replace(SCARF_RILLA, nature="Serious")  # masked by the mode anyway
    seat = OtsSeatBelief(md, prior, [scarf], mode="nature+sp", config="prior+item")
    hyps = seat.hypotheses("rillaboom")
    assert {h.nature for h in hyps} == {"Adamant", "Jolly"}
    assert abs(sum(h.prior for h in hyps) - 1.0) < 1e-9
    # Each nature hypothesis conditions on (species, item, nature): Scarf is fast under both.
    for nature in ("Adamant", "Jolly"):
        top = max((h for h in hyps if h.nature == nature), key=lambda h: h.prior)
        assert top.sp == FAST_RILLA and top.source == "pool-item"
    vest = replace(AV_RILLA, nature="Serious")
    by_item = OtsSeatBelief(md, prior, [vest], mode="nature+sp", config="prior+item").hypotheses("rillaboom")
    adamant = max((h for h in by_item if h.nature == "Adamant"), key=lambda h: h.prior)
    assert adamant.sp == BULKY_RILLA and adamant.source == "pool-item"
    # The natures' own weights are the item-blind field's, not touched by the tier.
    plain = OtsSeatBelief(md, prior, [vest], mode="nature+sp", config="prior").hypotheses("rillaboom")
    for nature in ("Adamant", "Jolly"):
        assert (sum(h.prior for h in by_item if h.nature == nature)
                == pytest.approx(sum(h.prior for h in plain if h.nature == nature)))


# ----------------------------------------------------------------------------- +moves


def test_the_moves_knob_parses_and_defaults_off() -> None:
    assert sp_belief_config(None).moves is False
    assert sp_belief_config("evidence+hp+item").moves is False
    full = sp_belief_config("evidence+hp+item+moves")
    assert (full.kind, full.hp, full.item, full.moves) == ("evidence", True, True, True)
    assert sp_belief_config("prior+moves").moves is True


CHOMP_ATK = (2, 32, 0, 0, 0, 32)
CHOMP_SPA = (2, 0, 0, 32, 0, 32)


@pytest.fixture(scope="module")
def chomp_prior(md):  # noqa: ANN001, ANN201
    spreads = ([("garchomp", "Modest", CHOMP_ATK)] * 4 + [("garchomp", "Modest", CHOMP_SPA)] * 2
               + [("garchomp", "Adamant", CHOMP_SPA)] * 4 + [("garchomp", "Adamant", CHOMP_ATK)] * 2)
    standings = Standings(event="Synthetic", event_format=REG_MD, player_count=0, teams=[])
    return FieldPrior(md, standings, None, spread_sets=spreads)


def _spreads(md, prior, nature, moves):  # noqa: ANN001, ANN202
    return {sp for sp, _p, _s in sp_distribution(md, prior, "garchomp", nature, moves=moves)}


def test_moves_filter_drops_unused_attack_spreads(md, chomp_prior) -> None:  # noqa: ANN001
    special = ["earthpower", "dracometeor", "protect", "powergem"]
    physical = ["earthquake", "dragonclaw", "protect", "rockslide"]
    mixed = ["earthpower", "earthquake", "protect", "dragonclaw"]
    off = _spreads(md, chomp_prior, "Modest", ())
    assert {CHOMP_ATK, CHOMP_SPA} <= off
    sp_only = _spreads(md, chomp_prior, "Modest", special)
    assert sp_only and all(sp[1] == 0 for sp in sp_only)
    ph_only = _spreads(md, chomp_prior, "Adamant", physical)
    assert ph_only and all(sp[3] == 0 for sp in ph_only)
    assert {CHOMP_ATK, CHOMP_SPA} <= _spreads(md, chomp_prior, "Modest", mixed)
    got = sp_distribution(md, chomp_prior, "garchomp", "Modest", moves=special)
    assert abs(sum(p for _s, p, _src in got) - 1.0) < 1e-9


def test_moves_filter_falls_back_when_nothing_survives(md) -> None:  # noqa: ANN001
    only_atk = FieldPrior(md, Standings(event="Synthetic", event_format=REG_MD, player_count=0, teams=[]),
                          None, spread_sets=[("garchomp", "Modest", CHOMP_ATK)] * 3)
    special = ["earthpower", "dracometeor", "protect", "powergem"]
    got = sp_distribution(md, only_atk, "garchomp", "Modest", moves=special)
    assert got and abs(sum(p for _s, p, _src in got) - 1.0) < 1e-9
    # the neutral spread is not forced in when it invests in the dead stat
    neutral = _sp(neutral_spread(md, "garchomp"))
    assert all(sp[1] == 0 for sp, _p, _s in got) or neutral[1] > 0
    assert sp_distribution(md, only_atk, "garchomp", "Modest") == sp_distribution(
        md, only_atk, "garchomp", "Modest", moves=())


def test_basis_spreads_respect_the_moves(md) -> None:  # noqa: ANN001
    free = ots_belief.basis_spreads(md, "Serious")
    cut = ots_belief.basis_spreads(md, "Serious", moves=["earthpower", "dracometeor", "protect"])
    assert cut and all(sp[1] == 0 for sp, _w in cut) and any(sp[1] > 0 for sp, _w in free)
    assert abs(sum(w for _sp, w in cut) - 1.0) < 1e-9


@pytest.mark.parametrize("mode", ["sp", "nature+sp"])
def test_the_moves_knob_shapes_the_seat_hypotheses(md, chomp_prior, mode) -> None:  # noqa: ANN001
    sheet = [replace(SPECIAL_CHOMP, sp=dict(zip(STAT_IDS, CHOMP_ATK, strict=True)),
                     moves=["earthpower", "dracometeor", "protect", "powergem"])]
    base = OtsSeatBelief(md, chomp_prior, sheet, mode=mode, config="prior+item")
    filt = OtsSeatBelief(md, chomp_prior, sheet, mode=mode, config="prior+item+moves")
    assert any(h.sp[1] > 0 for h in base.hypotheses("garchomp"))
    hyps = filt.hypotheses("garchomp")
    assert hyps and all(h.sp[1] == 0 for h in hyps)
    assert abs(sum(h.prior for h in hyps) - 1.0) < 1e-9
