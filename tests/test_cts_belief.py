"""`cts_belief` (IKA-479): the opponent's sets from the field and what was seen.

- **a world's HP comes from the species' own base stats** (not a stand-in 80).
- **a turn reads only what was seen before it.** A move the record shows on a later turn is
  not on the sheet that stands in for a species the field lacks.
- **a nature the field gives is kept**; the moves seen do not rewrite it.
- **a candidate's probability is its share of every consistent set**, not of the top K.
- **Mega Charizard X and Y name different stones**, and an unknown form names none.
- **the worlds' bench completions are solved as types**, which can only lower our value
  against the game on the averaged matrices.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from pokeuraou import cts_belief
from pokeuraou.priors import SampledSet
from pokeuraou.rankedentry import FieldPrior, Smoothing
from pokeuraou.regulation import to_id
from pokeuraou.selfplay import position_from_sets
from pokeuraou.standings import Standings, TeamMember, TournamentTeam
from pokeuraou.stats import nature_multipliers, stats_from_sp

from .test_kifu_verify import _sets


def test_a_world_reads_the_species_base_hp(reg) -> None:  # noqa: ANN001
    pos = position_from_sets(reg, _sets(reg), _sets(reg), rng=np.random.default_rng(0))
    mon = next(m for m in pos.sides[1].pokemon if m.base_species == "incineroar")
    sset = SampledSet(
        species="incineroar",
        ability="intimidate",
        item="sitrusberry",
        nature="Careful",
        sp={"hp": 32, "def": 20, "spd": 14},
        moves=["fakeout", "flareblitz", "knockoff", "protect"],
    )
    cts_belief._apply_set_to_mon(reg, mon, sset)  # noqa: SLF001
    want = int(
        stats_from_sp(
            reg,
            np.array(reg.species["incineroar"].base_stats, dtype=np.int64),
            np.array([[32, 0, 20, 0, 14, 0]], dtype=np.int64),
            nature_multipliers(reg, ["Careful"]),
            level=mon.level,
        )[0, 0]
    )
    assert mon.maxhp == want
    assert reg.species["incineroar"].base_stats[0] != 80


def _match(reg) -> dict:  # noqa: ANN001
    """Two turns; the opponent's Milotic shows Ice Beam only on the second."""
    pos = position_from_sets(reg, _sets(reg), _sets(reg), rng=np.random.default_rng(0)).to_json()
    milotic = {
        "species": "milotic",
        "ability": "marvelscale",
        "item": "leftovers",
        "nature": "Bold",
        "sp": {"hp": 32, "def": 32, "spd": 2},
        "moves": ["scald", "icebeam"],
    }
    return {
        "foeSix": ["garchomp", "incineroar", "rillaboom", "milotic"],
        "teamSheets": [{"sheet": []}, {"sheet": [milotic]}],
        "decisions": [
            {
                "position": pos,
                "timeline": [
                    {
                        "kind": "action",
                        "side": "opponent",
                        "actor": "milotic",
                        "move": "scald",
                        "effects": [],
                    },
                ],
            },
            {
                "position": pos,
                "timeline": [
                    {
                        "kind": "action",
                        "side": "opponent",
                        "actor": "milotic",
                        "move": "icebeam",
                        "effects": [],
                    },
                ],
            },
        ],
    }


def test_a_turn_reads_only_what_was_seen_before_it(reg, monkeypatch) -> None:  # noqa: ANN001
    # No field data: the record's sheet stands in for every species.
    monkeypatch.setattr(cts_belief, "load_field_prior", lambda _f: (None, "test"), raising=False)
    monkeypatch.setattr(cts_belief, "get_field_prior", lambda _f: None)
    match = _match(reg)
    seen = {}
    for turn in (0, 1, 2):
        got = cts_belief.build_match_cts_belief(match, reg, turn)
        seen[turn] = set(got["milotic"].candidates[0].sampled.moves)
    assert "icebeam" not in seen[0]
    assert "icebeam" not in seen[1]  # shown during turn 1's own timeline: known from turn 2
    assert "icebeam" in seen[2]
    assert "scald" in seen[1]


def test_a_field_nature_is_kept(reg) -> None:  # noqa: ANN001
    nature, _sp = cts_belief._fit_spread_for_moves(  # noqa: SLF001
        reg,
        None,
        "milotic",
        "Bold",
        ["bodypress", "foulplay"],
    )
    assert nature == "Bold"


def _member(reg, item: str, moves: tuple[str, ...]) -> TeamMember:  # noqa: ANN001
    return TeamMember(
        species="incineroar",
        ability=to_id(reg.species["incineroar"].abilities[0]),
        item=item,
        nature="Careful",
        moves=moves,
    )


def test_a_candidate_holds_its_share_of_every_set(reg) -> None:  # noqa: ANN001
    kinds = [
        ("sitrusberry", ("fakeout", "flareblitz", "knockoff", "partingshot"), 5),
        ("safetygoggles", ("fakeout", "flareblitz", "knockoff", "protect"), 3),
        ("assaultvest", ("fakeout", "flareblitz", "knockoff", "uturn"), 1),
        ("lumberry", ("fakeout", "flareblitz", "darkestlariat", "partingshot"), 1),
    ]
    teams = []
    for item, moves, count in kinds:
        teams += [(_member(reg, item, moves),) for _ in range(count)]
    standings = Standings(
        event="Test Open",
        event_format="M-C",
        player_count=len(teams),
        teams=[
            TournamentTeam(
                player=f"p{i}",
                place=i,
                country="",
                wins=0,
                losses=0,
                made_cut=False,
                phase_two=False,
                members=t,
            )
            for i, t in enumerate(teams)
        ],
    )
    prior = FieldPrior(reg, standings, None)
    # Without the marginal component the read is the field's own shares: 5 of 10.
    got = cts_belief.build_species_belief(
        reg, prior, "incineroar", ["incineroar"], max_candidates=3,
        smoothing=Smoothing(marginal_mass=0.0),
    )
    assert abs(got.candidates[0].prob - 0.5) < 1e-9
    assert abs(sum(c.prob for c in got.candidates) + got.other_prob - 1.0) < 1e-9
    # The default keeps a marginal share; still one distribution over every set.
    smooth = cts_belief.build_species_belief(
        reg, prior, "incineroar", ["incineroar"], max_candidates=3
    )
    assert abs(sum(c.prob for c in smooth.candidates) + smooth.other_prob - 1.0) < 1e-9
    assert 0.45 < smooth.candidates[0].prob < 0.55


def test_charizard_x_and_y_name_their_own_stones(reg) -> None:  # noqa: ANN001
    stones = {
        iid
        for iid, item in reg.items.items()
        if item.mega_stone and "charizard" in {to_id(k) for k in item.mega_stone}
    }
    if len(stones) < 2:
        return  # the regulation has one Charizard stone at most: nothing to tell apart
    x = cts_belief._mega_stone_for(reg, "charizard", "charizardmegax")  # noqa: SLF001
    y = cts_belief._mega_stone_for(reg, "charizard", "charizardmegay")  # noqa: SLF001
    assert x == "charizarditex"
    assert y == "charizarditey"
    assert cts_belief._mega_stone_for(reg, "charizard") is None  # noqa: SLF001


def test_worlds_solve_their_completions_as_types() -> None:
    # Each world has two completions; the opponent knows which. Each completion has a column
    # that holds us to 0 whatever we play; averaged, every cell is 0.5.
    a = np.array([[1.0, 0.0], [1.0, 0.0]])
    b = np.array([[0.0, 1.0], [0.0, 1.0]])

    def world(mats, cw):  # noqa: ANN001, ANN202
        avg = sum(w * m for w, m in zip(cw, mats, strict=True))
        return SimpleNamespace(
            ours=["r0", "r1"],
            theirs=["c0", "c1"],
            payoff=avg,
            payoff_classes=mats,
            class_weights=np.asarray(cw),
            value0=0.5,
            classes=2,
        )

    results = [world([a, b], [0.5, 0.5]), world([b, a], [0.25, 0.75])]
    game = cts_belief.solve_world_game([0.5, 0.5], results)
    assert game.flattened
    assert game.types == 4

    averaged = [SimpleNamespace(ours=r.ours, theirs=r.theirs, payoff=r.payoff) for r in results]
    flat = cts_belief.solve_world_game([0.5, 0.5], averaged)
    assert not flat.flattened
    assert game.eq.value <= flat.eq.value + 1e-9
    assert game.eq.value < flat.eq.value - 1e-6
