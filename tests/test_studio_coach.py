"""The strategic coach (`studio_coach`): the bundle, the exact decomposition, the break-evens
and the HTTP routes.

Synthetic games on real positions: the matrices are made up, so every identity is checked
on numbers whose answer is known (the parts sum to the whole, a root is a root). The turn
facts of one test run the Rust engine (`simulate_what_if`), as every turn resolution does.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pokeuraou import analysis, liveview, studio_coach
from pokeuraou.actions import MoveAction, SwitchAction, side_actions
from pokeuraou.hidden import Determinization
from pokeuraou.match_store import MatchStore
from pokeuraou.position import Position
from pokeuraou.priors import SampledSet
from pokeuraou.regulation import to_id
from pokeuraou.selfplay import _opening
from pokeuraou.studio_coach import (
    CoachGame,
    CoachWorldInput,
    column_break_even,
    decompose,
    explain_turn_coach,
    make_bundle,
    subset_break_even,
)

OWN = [
    ("garchomp", ["dragonclaw", "earthquake", "protect", "rockslide"]),
    ("tyranitar", ["rockslide", "darkpulse", "protect", "lowkick"]),
    ("gengar", ["shadowball", "sludgebomb", "protect", "trickroom"]),
    ("charizard", ["flamethrower", "protect", "tailwind", "dragonclaw"]),
]
FOE = [
    ("salamence", ["dragonclaw", "flamethrower", "protect", "tailwind"]),
    ("steelix", ["ironhead", "bodypress", "protect", "heavyslam"]),
    ("greninja", ["darkpulse", "icebeam", "protect", "surf"]),
    ("raichu", ["grassknot", "protect", "uturn", "fakeout"]),
]


def _sets(reg, rows, item=None):  # noqa: ANN001, ANN202
    return [SampledSet(species=s, ability=to_id(reg.species[s].abilities[0]), item=item if i == 0 else None,
                       nature="Adamant", sp={"hp": 32, "atk": 32}, moves=list(m))
            for i, (s, m) in enumerate(rows)]


def _position(reg, lead_item=None) -> Position:  # noqa: ANN001
    """The opening, the foe's lead (Salamence) holding ``lead_item``."""
    return _opening(reg, _sets(reg, OWN), _sets(reg, FOE, lead_item))


def _find(reg, pos, side, want):  # noqa: ANN001, ANN202
    """The first legal action whose slots are, in order, the move ids (or ``"switch"``,
    ``"*"`` any) in ``want``."""
    for act in side_actions(reg, pos, side):
        ok = True
        for sa, w in zip(act.slots, want, strict=True):
            if w == "*":
                continue
            if w == "switch":
                ok = ok and isinstance(sa, SwitchAction)
            else:
                ok = ok and isinstance(sa, MoveAction) and sa.move_id == w and not sa.mega
        if ok:
            return act.to_choice()
    raise AssertionError(f"no legal action {want}")


def _menus(reg, pos):  # noqa: ANN001, ANN202
    ours = [
        _find(reg, pos, 0, ("dragonclaw", "rockslide")),
        _find(reg, pos, 0, ("protect", "rockslide")),
        _find(reg, pos, 0, ("earthquake", "protect")),
        _find(reg, pos, 0, ("dragonclaw", "darkpulse")),
    ]
    theirs = [
        _find(reg, pos, 1, ("dragonclaw", "ironhead")),
        _find(reg, pos, 1, ("protect", "ironhead")),
        _find(reg, pos, 1, ("switch", "bodypress")),
        _find(reg, pos, 1, ("flamethrower", "heavyslam")),
    ]
    return ours, theirs


def _three_worlds(reg, seed: int = 7, *, dominated: bool = False) -> dict:  # noqa: ANN001
    rng = np.random.default_rng(seed)
    positions = [_position(reg, "choicescarf"), _position(reg, "lifeorb"), _position(reg, "sitrusberry")]
    ours, theirs = _menus(reg, positions[0])
    m, n = len(ours), len(theirs)
    prices = rng.uniform(0.2, 0.8, size=(3, m, n))
    if dominated:
        prices[:, 3, :] = prices[:, 0, :] - 0.1  # row 3 loses to row 0 against everything
    avail = np.ones((3, n), dtype=bool)
    avail[2, 0] = False  # the Sitrus world never plays column 0
    ys = rng.dirichlet(np.ones(n), size=3) * avail
    ys[0, 2] = 0.0  # world 0 never switches: a zero-mass column
    worlds = [CoachWorldInput(f"世界{k}", w, positions[k], [f"tag{k}"])
              for k, w in enumerate((0.5, 0.3, 0.2))]
    return make_bundle(side=0, turn=1, ours=ours, theirs=theirs, strategy=rng.dirichlet(np.ones(m)),
                       worlds=worlds, prices=prices, foe_strategies=ys, avail=avail,
                       played_choice=ours[3], foe_played_choice=theirs[0])


def _no_sim(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
    raise AssertionError("resolveTurns was off")


# ----------------------------------------------------------------------------- persistence


def test_a_bundle_round_trips_through_the_store_and_goes_with_the_match(reg, tmp_path) -> None:  # noqa: ANN001
    bundle = _three_worlds(reg)
    store = MatchStore(tmp_path)
    store.save({"id": "m1", "decisions": [{"turn": 1}, {"turn": 2}]})
    store.save_coach_bundle("m1", 0, bundle)
    assert store.get_coach_bundle("m1", 0) == bundle
    assert store.get_coach_bundle("m1", 1) is None
    # A new store reads it from disk (no cache), and the sidecar is no match of its own.
    fresh = MatchStore(tmp_path)
    assert fresh.get_coach_bundle("m1", 0) == bundle
    assert [s["id"] for s in fresh.list_summaries()] == ["m1"]
    raw = (tmp_path / "m1.coach.json").read_bytes()
    assert b"\r\n" not in raw
    # The read's own save writes the bundle beside the analysis.
    result = SimpleNamespace(value0=0.5, ours=["a"], strategy=[1.0], theirs=["b"], model=[1.0])
    fresh.update_turn_analysis("m1", 1, result=result, summary={"winRate": 0.5}, coach_bundle=bundle)
    assert MatchStore(tmp_path).get_coach_bundle("m1", 1) == bundle
    assert fresh.delete("m1")
    assert not (tmp_path / "m1.coach.json").exists() and not (tmp_path / "m1.json").exists()
    assert fresh.get_coach_bundle("m1", 0) is None


# ----------------------------------------------------------------------------- the decomposition


def test_the_parts_add_up_to_the_whole(reg) -> None:  # noqa: ANN001
    bundle = _three_worlds(reg)
    game = CoachGame.from_bundle(bundle)
    v = game.row_ev()
    for i_b in range(len(game.ours)):
        pi_a = np.eye(len(game.ours))[int(np.argmax(v))]
        dec = decompose(game, i_b, pi_a)
        assert dec.contrib.sum() == pytest.approx(dec.ev_delta, abs=1e-12)
        assert dec.ev_delta == pytest.approx(v[i_b] - v.max(), abs=1e-12)
        assert np.all(dec.delta_cell[~game.avail] == 0.0)

    got = explain_turn_coach(reg, bundle, resolve_turns=False, simulate=_no_sim)
    ov = got["overview"]
    cats = ov["categoryBreakdown"]
    assert sum(c["foeMass"] for c in cats.values()) == pytest.approx(1.0, abs=1e-3)
    assert sum(c["evContribution"] for c in cats.values()) == pytest.approx(ov["evDelta"], abs=1e-4)
    assert cats["foeSwitch"]["foeMass"] > 0 and cats["foeProtect"]["foeMass"] > 0
    assert sum(w["weightedContribution"] for w in got["worlds"]) == pytest.approx(ov["evDelta"], abs=1e-4)
    # The played row is the default candidate; refutations lose for it, most first.
    assert ov["candidate"]["choice"] == bundle["ours"][3] and ov["candidate"]["isPlayed"]
    refs = [r["evContribution"] for r in got["refutations"]]
    assert refs == sorted(refs) and all(r < 0 for r in refs)
    assert all(r["turnFacts"] is None for r in got["refutations"])
    assert len(got["coachLinesJa"]) >= 2 if ov["evDelta"] < -0.002 else len(got["coachLinesJa"]) == 1


def test_the_three_baselines(reg) -> None:  # noqa: ANN001
    bundle = _three_worlds(reg)
    game = CoachGame.from_bundle(bundle)
    v = game.row_ev()
    best = explain_turn_coach(reg, bundle, resolve_turns=False, simulate=_no_sim)["overview"]
    assert best["baseline"]["kind"] == "best"
    assert best["baseline"]["choice"] == game.ours[int(np.argmax(v))]
    assert best["baseline"]["ev"] == pytest.approx(v.max(), abs=1e-4)
    assert best["evDelta"] <= 1e-9

    eq = explain_turn_coach(reg, bundle, baseline="equilibrium", resolve_turns=False,
                            simulate=_no_sim)["overview"]
    assert eq["baseline"]["kind"] == "equilibrium" and eq["baseline"]["choice"] is None
    assert eq["baseline"]["ev"] == pytest.approx(float(game.x @ v), abs=1e-4)
    assert eq["baseline"]["representativeChoice"] == game.ours[int(np.argmax(game.x))]
    assert eq["evDelta"] == pytest.approx(v[3] - game.x @ v, abs=1e-5)

    explicit = explain_turn_coach(reg, bundle, baseline=game.ours[1], candidate_choice=game.ours[2],
                                  resolve_turns=False, simulate=_no_sim)["overview"]
    assert explicit["baseline"]["kind"] == "choice" and explicit["baseline"]["choice"] == game.ours[1]
    assert explicit["candidate"]["choice"] == game.ours[2]
    assert explicit["evDelta"] == pytest.approx(v[2] - v[1], abs=1e-5)

    # Spaces around the commas do not matter; a hand not on the menu is refused.
    spaced = game.ours[2].replace(", ", " ,  ")
    again = explain_turn_coach(reg, bundle, candidate_choice=spaced, resolve_turns=False, simulate=_no_sim)
    assert again["overview"]["candidate"]["choice"] == game.ours[2]
    with pytest.raises(ValueError, match="candidateChoice"):
        explain_turn_coach(reg, bundle, candidate_choice="move 9 9, move 9 9", resolve_turns=False)
    with pytest.raises(ValueError, match="baseline"):
        explain_turn_coach(reg, bundle, baseline="move 9 9, move 9 9", resolve_turns=False)


def test_a_belief_break_even_is_a_root_and_domination_has_none(reg) -> None:  # noqa: ANN001
    bundle = _three_worlds(reg)
    game = CoachGame.from_bundle(bundle)
    got = explain_turn_coach(reg, bundle, resolve_turns=False, simulate=_no_sim)
    dec = decompose(game, 3, np.eye(len(game.ours))[int(np.argmax(game.row_ev()))])
    assert len(got["beliefBreakEven"]["perWorld"]) == 3
    for k, row in enumerate(got["beliefBreakEven"]["perWorld"]):
        raw = subset_break_even(game, dec, [k])
        assert row["direction"] == raw["direction"] and row["feasible"] == raw["feasible"]
        if raw["feasible"]:
            p = raw["breakEvenWeight"]
            assert p * raw["deltaS"] + (1 - p) * raw["deltaNotS"] == pytest.approx(0.0, abs=1e-4)
            assert 0.0 <= p <= 1.0
    # A feature in a proper subset of the worlds: each world's lead item.
    feats = {(f["species"], f["featureKind"], f["featureId"]) for f in got["beliefBreakEven"]["perFeature"]}
    assert feats <= {("salamence", "item", it) for it in ("choicescarf", "lifeorb", "sitrusberry")}
    assert feats

    dominated = _three_worlds(reg, dominated=True)
    gd = explain_turn_coach(reg, dominated, candidate_choice=dominated["ours"][3], resolve_turns=False,
                            simulate=_no_sim)
    assert gd["beliefBreakEven"]["globallyDominated"] is True
    assert not any(r["feasible"] for r in gd["beliefBreakEven"]["perWorld"])
    assert any("すべての相手世界" in line for line in gd["coachLinesJa"])


def test_an_action_read_matches_why_action_and_the_multi_world_shift(reg) -> None:  # noqa: ANN001
    pos = _position(reg)
    ours, theirs = _menus(reg, pos)
    # One world: why_action's break-even on a zero-mass column, total / (total - diff[j]).
    prices = np.array([[[0.60, 0.55, 0.30, 0.50],
                        [0.40, 0.45, 0.90, 0.35],
                        [0.50, 0.50, 0.50, 0.50],
                        [0.20, 0.20, 0.20, 0.20]]])
    y = np.array([[0.5, 0.3, 0.0, 0.2]])
    one = make_bundle(side=0, turn=1, ours=ours, theirs=theirs, strategy=[1, 0, 0, 0],
                      worlds=[CoachWorldInput("公開シート", 1.0, pos)], prices=prices, foe_strategies=y)
    got = explain_turn_coach(reg, one, candidate_choice=ours[1], resolve_turns=False, simulate=_no_sim)
    diff = prices[0, 1] - prices[0, 0]
    total = float(y[0] @ diff)
    assert total < 0
    switch_line = next(ln for ln in got["actionReadBreakEven"]["lines"] if ln["foeChoice"] == theirs[2])
    assert switch_line["currentProb"] == 0.0 and switch_line["feasible"]
    assert switch_line["breakEvenProb"] == pytest.approx(total / (total - diff[2]), abs=1e-4)
    assert "switch" in switch_line["foeTags"]
    cat = next(c for c in got["actionReadBreakEven"]["categories"] if c["category"] == "switch")
    assert cat["feasible"] and cat["breakEvenProb"] == pytest.approx(switch_line["breakEvenProb"], abs=1e-4)
    assert got["beliefBreakEven"]["globallyDominated"] is True  # one world, behind
    assert got["actionReadBreakEven"]["alreadyJustified"] is False

    # Two worlds, column 3 offered only by the light one: shifting it there is not enough.
    pos2 = _position(reg, "lifeorb")
    prices2 = np.stack([prices[0], prices[0]])
    prices2[0, 1, :] = prices2[0, 0, :] - 0.25  # world 0: B loses everywhere
    prices2[1, 1, :] = prices2[1, 0, :] - 0.10
    prices2[1, 1, 3] = prices2[1, 0, 3] + 0.05  # world 1: B wins only on column 3
    avail = np.array([[True, True, True, False], [True, True, True, True]])
    y2 = np.array([[0.5, 0.3, 0.2, 0.0], [0.4, 0.3, 0.2, 0.1]])
    two = make_bundle(side=0, turn=1, ours=ours, theirs=theirs, strategy=[1, 0, 0, 0],
                      worlds=[CoachWorldInput("A", 0.7, pos), CoachWorldInput("B", 0.3, pos2)],
                      prices=prices2, foe_strategies=y2, avail=avail)
    game = CoachGame.from_bundle(two)
    dec = decompose(game, 1, np.eye(4)[0])
    far = column_break_even(game, dec, 3)
    assert far["availableMass"] == pytest.approx(0.3)
    assert far["feasible"] is False and far["breakEvenProb"] is None
    got2 = explain_turn_coach(reg, two, candidate_choice=ours[1], resolve_turns=False, simulate=_no_sim)
    line3 = next(ln for ln in got2["actionReadBreakEven"]["lines"] if ln["foeChoice"] == theirs[3])
    assert line3["feasible"] is False and line3["breakEvenProb"] is None
    assert any("決め打ちしても" in s for s in got2["coachLinesJa"])

    # Where it is feasible, moving alpha of the offering worlds' reply onto j closes the gap.
    rng = np.random.default_rng(3)
    for _ in range(5):
        pr = rng.uniform(0.1, 0.9, size=(2, 4, 4))
        yy = rng.dirichlet(np.ones(4), size=2) * avail
        b = make_bundle(side=0, turn=1, ours=ours, theirs=theirs, strategy=[0.25] * 4,
                        worlds=[CoachWorldInput("A", 0.6, pos), CoachWorldInput("B", 0.4, pos2)],
                        prices=pr, foe_strategies=yy, avail=avail)
        g = CoachGame.from_bundle(b)
        d = decompose(g, 2, np.eye(4)[int(np.argmax(g.row_ev()))])
        for j in range(4):
            ln = column_break_even(g, d, j)
            if ln is None or not ln["feasible"] or d.ev_delta >= -1e-6:
                continue
            shifted = g.Y.copy()
            for k in range(2):
                if g.avail[k, j]:
                    shifted[k] = (1 - ln["alpha"]) * g.Y[k] + ln["alpha"] * np.eye(4)[j]
            assert float(g.w @ np.einsum("kj,kj->k", shifted, d.delta_cell)) == pytest.approx(0.0, abs=1e-9)
            new_prob = float(g.w @ shifted[:, j])
            assert new_prob == pytest.approx(ln["breakEvenProb"], abs=1e-9)


def test_turn_facts_are_resolved_in_each_world_s_own_position(reg) -> None:  # noqa: ANN001
    scarf, plain = _position(reg, "choicescarf"), _position(reg, "sitrusberry")
    ours, theirs = _menus(reg, scarf)
    prices = np.full((2, 4, 4), 0.5)
    prices[:, 3, 0] = 0.1  # the candidate loses to column 0 in both worlds
    y = np.array([[0.7, 0.1, 0.1, 0.1], [0.7, 0.1, 0.1, 0.1]])
    bundle = make_bundle(side=0, turn=1, ours=ours, theirs=theirs, strategy=[1, 0, 0, 0],
                         worlds=[CoachWorldInput("スカーフ", 0.5, scarf),
                                 CoachWorldInput("オボン", 0.5, plain)],
                         prices=prices, foe_strategies=y)
    seen: list[tuple[str | None, str, str]] = []

    def recording(reg_, pos_dict, own, foe, *, loc=None, own_side=0):  # noqa: ANN001, ANN202, ARG001
        lead = Position.from_json(pos_dict).sides[1].pokemon[0]
        seen.append((lead.item, own, foe))
        return {"ownChoice": own, "foeChoice": foe, "primary": {"sides": []}, "branches": [],
                "actionOrder": []}

    got = explain_turn_coach(reg, bundle, candidate_choice=ours[3], simulate=recording)
    by_world = {r["worldIndex"]: r for r in got["refutations"]}
    assert set(by_world) == {0, 1}
    assert ("choicescarf", ours[3], theirs[0]) in seen and ("sitrusberry", ours[3], theirs[0]) in seen
    assert ("choicescarf", ours[0], theirs[0]) in seen  # the baseline's turn too

    # The engine's own resolution: Scarf Salamence moves before Garchomp; without it, after.
    real = explain_turn_coach(reg, bundle, candidate_choice=ours[3])
    first = {r["worldIndex"]: r["turnFacts"]["candidateOutcome"]["actionOrder"][0]
             for r in real["refutations"]}
    assert (first[0]["side"], first[0]["species"]) == (1, "salamence")
    assert (first[1]["side"], first[1]["species"]) == (0, "garchomp")


# ----------------------------------------------------------------------------- building bundles


def test_worlds_read_one_by_one_join_on_the_move_not_the_slot(reg) -> None:  # noqa: ANN001
    from pokeuraou.cts_belief import CtsWorld, solve_world_game

    a = _position(reg)
    b = _opening(reg, _sets(reg, OWN), _sets(reg, [("salamence", ["flamethrower", "dragonclaw", "protect",
                                                                    "tailwind"]), *FOE[1:]]))
    ours, _ = _menus(reg, a)
    ta = [_find(reg, a, 1, ("dragonclaw", "ironhead")), _find(reg, a, 1, ("flamethrower", "ironhead"))]
    tb = [_find(reg, b, 1, ("flamethrower", "ironhead")), _find(reg, b, 1, ("dragonclaw", "ironhead")),
          _find(reg, b, 1, ("tailwind", "ironhead"))]
    # One string, two moves: slot 1 is Dragon Claw in world a and Flamethrower in world b.
    assert ta[0] == tb[0] and ta[0] != tb[1]
    rng = np.random.default_rng(1)
    results = [SimpleNamespace(ours=ours, theirs=ta, payoff=rng.uniform(0.2, 0.8, (4, 2))),
               SimpleNamespace(ours=ours, theirs=tb, payoff=rng.uniform(0.2, 0.8, (4, 3)))]
    worlds = [CtsWorld("A", 0.6, ["a"], a, None), CtsWorld("B", 0.4, ["b"], b, None)]
    game = solve_world_game([0.6, 0.4], results)
    bundle = studio_coach.bundle_from_world_game(reg, side=0, turn=1, worlds=worlds, game=game,
                                                 world_results=results)
    assert len(bundle["theirs"]) == 3  # Dragon Claw and Flamethrower joined, Tailwind added
    g = CoachGame.from_bundle(bundle)
    assert g.avail.tolist() == [[True, True, False], [True, True, True]]
    assert g.foe_choice(1, 0) == tb[1] and g.foe_choice(0, 0) == ta[0]
    assert g.value == pytest.approx(float(game.eq.value), abs=1e-6)
    rows = studio_coach.cts_world_summaries(reg, bundle)
    assert [r["label"] for r in rows] == ["A", "B"]
    assert sum(r["weight"] * r["winRate"] for r in rows) == pytest.approx(g.value, abs=1e-3)


def test_a_single_world_read_is_one_coach_world(reg, tmp_path) -> None:  # noqa: ANN001
    pos = _position(reg)
    ours, theirs = _menus(reg, pos)
    mat = np.array([[0.6, 0.4, 0.5, 0.55], [0.3, 0.7, 0.45, 0.5], [0.5, 0.5, 0.5, 0.5], [0.2, 0.3, 0.8, 0.4]])
    result = analysis.Result(
        side=0, turn=1, ours=ours, strategy=np.array([0.5, 0.2, 0.3, 0.0]), theirs=theirs,
        model=[0.25] * 4, value0=0.5, value=0.5, steps=1, seconds=0.1, stop="steps", guard=1,
        guard_lines=0, nodes=1, exact=True, classes=0, deepened=None,
        q_source=("node", [mat], [1.0]),
        root_items=[Determinization(position=pos, species=(), slots=(), weight=1.0, exact=True)],
    )
    point = analysis.Point(decision=0, turn=1, position=pos.to_json(), seen=(frozenset(), frozenset()),
                           played=(ours[3], theirs[0]))
    service = _service(reg, tmp_path)
    notes: list[str] = []
    bundle = service._coach_bundle(pos, point, result, [], [], bayesian=False, notes=notes)  # noqa: SLF001
    assert notes == []
    assert [w["label"] for w in bundle["worlds"]] == ["公開シート"]
    assert bundle["playedChoice"] == ours[3] and bundle["source"] == "node"
    g = CoachGame.from_bundle(bundle)
    assert np.allclose(g.P[0], mat)
    assert g.Y[0].sum() == pytest.approx(1.0)
    assert "q_source" not in json.dumps(result.to_json())


def test_a_bayesian_cts_turn_saves_its_root_and_its_worlds(monkeypatch, reg, tmp_path) -> None:  # noqa: ANN001
    """Path A: the Bayesian M-SM root's snapshot becomes the bundle (each world's column by its
    move), and the turn's summary gets ``ctsWorlds`` (it had none on this path)."""
    import base64

    from pokeuraou import cts_belief, match_store
    from pokeuraou.cts_belief import CtsWorld
    from pokeuraou.teams import Roster

    scarf = _position(reg, "choicescarf")
    flipped = _opening(reg, _sets(reg, OWN), _sets(reg, [("salamence", ["flamethrower", "dragonclaw",
                                                                          "protect", "tailwind"]), *FOE[1:]]))
    ours, _ = _menus(reg, scarf)
    theirs = [_find(reg, scarf, 1, ("dragonclaw", "ironhead")),
              _find(reg, scarf, 1, ("flamethrower", "ironhead"))]
    rng = np.random.default_rng(5)
    mats = rng.uniform(0.2, 0.8, (2, 4, 2))
    snap = {"prices": base64.b64encode(mats.astype("<f8").tobytes()).decode(), "x": [0.4, 0.3, 0.2, 0.1],
            "ys": [[0.7, 0.3], [0.2, 0.8]], "value": 0.5, "avail": [[True, True], [True, True]]}
    worlds = [CtsWorld("スカーフ", 0.6, ["スカーフ"], scarf, None),
              CtsWorld("入れ替え", 0.4, ["入替"], flipped, None)]
    roster = Roster(id="r", name="r", reg=reg, sets=_sets(reg, FOE), shown_stats=[None] * 4, source={})
    point = analysis.Point(decision=0, turn=1, position=scarf.to_json(), seen=(frozenset(), frozenset()),
                           played=(ours[1], None))
    game = analysis.Game(label="g", points=[point], teams=(roster, roster))

    def run(self, game_, point_, side=None, **kwargs):  # noqa: ANN001, ANN202, ARG001
        assert kwargs.get("cts_worlds") == worlds
        return analysis.Result(side=0, turn=1, ours=ours, strategy=np.array(snap["x"]), theirs=theirs,
                               model=[0.5, 0.5], value0=0.5, value=0.5, steps=1, seconds=0.1, stop="time",
                               guard=8, guard_lines=0, nodes=0, exact=False, classes=2, deepened=None,
                               q_source=("deepened", snap, [0.6, 0.4], 0))

    saved: list[dict] = []

    class Store:
        def get(self, match_id: str) -> dict:
            return {"id": match_id, "format": "cts"}

        def update_turn_analysis(self, match_id: str, decision: int, **kwargs) -> None:  # noqa: ANN003
            saved.append(kwargs)

    monkeypatch.setattr(analysis.Analyzer, "run", run)
    monkeypatch.setattr(analysis, "game_from_record", lambda match, index, pools, reg=None: game)
    monkeypatch.setattr(cts_belief, "build_match_seat_belief", lambda match, reg, index: {})
    monkeypatch.setattr(cts_belief, "build_cts_worlds", lambda *a, **k: worlds)
    monkeypatch.setattr(match_store, "format_analysis_summary", lambda *a, **k: {"notes": ["one read"]})
    settings = analysis.Settings(search="sm", sm={"prior": "vp"})
    analyzer = analysis.Analyzer(reg, None, "stub", settings=settings)
    service = analysis.Service(analyzer, _DummyServer(), [], matches_dir=tmp_path, max_steps=2,  # type: ignore[arg-type]
                               auto_seconds=0.5)
    service.match_store = Store()  # type: ignore[assignment]
    service._analyze_match_turn({"matchId": "m", "decision": 0})  # noqa: SLF001

    bundle = saved[-1]["coach_bundle"]
    assert bundle is not None and bundle["source"] == "deepened"
    assert [w["label"] for w in bundle["worlds"]] == ["スカーフ", "入れ替え"]
    g = CoachGame.from_bundle(bundle)
    assert np.allclose(g.P, mats) and g.ours == ours and g.played == ours[1]
    # World 1 holds its moves in another order: the column's string there is its own.
    assert g.foe_choice(1, 0) == _find(reg, flipped, 1, ("dragonclaw", "ironhead")) != theirs[0]
    rows = saved[-1]["summary"]["ctsWorlds"]
    assert [r["label"] for r in rows] == ["スカーフ", "入れ替え"]
    for k, row in enumerate(rows):
        assert row["winRate"] == pytest.approx(float(g.x @ mats[k] @ g.Y[k]), abs=1e-4)
        assert row["playedWinRate"] == pytest.approx(float(mats[k][1] @ g.Y[k]), abs=1e-4)
    assert rows[1]["topFoeChoice"] == g.foe_choice(1, 1)


# ----------------------------------------------------------------------------- HTTP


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


def test_the_coach_routes(reg, tmp_path) -> None:  # noqa: ANN001
    service = _service(reg, tmp_path)
    bundle = _three_worlds(reg)
    service.match_store.save({"id": "m1", "decisions": [{"turn": 1}, {"turn": 2}]})
    service.match_store.save_coach_bundle("m1", 0, bundle)

    st, got = service.handle_http("GET", "/api/matches/m1/coach/choices?decision=0", b"")
    assert st == 200 and got["ok"] and got["matchId"] == "m1" and got["decision"] == 0
    assert len(got["choices"]) == len(bundle["ours"])
    keys = [(-c["prob"], c["evLoss"]) for c in got["choices"]]
    assert keys == sorted(keys) and [c["rank"] for c in got["choices"]] == [1, 2, 3, 4]
    assert sum(c["isPlayed"] for c in got["choices"]) == 1
    assert {"choice", "label", "prob", "ev", "evLoss", "rank", "grade", "isPlayed"} <= set(got["choices"][0])

    body = json.dumps({"decision": 0, "baseline": "best", "resolveTurns": False}).encode()
    st, got = service.handle_http("POST", "/api/matches/m1/coach", body)
    assert st == 200 and got["ok"] and got["turn"] == 1
    for key in ("overview", "worlds", "refutations", "upsides", "beliefBreakEven", "actionReadBreakEven",
                "coachLinesJa"):
        assert key in got

    st, got = service.handle_http("POST", "/api/matches/m1/coach", json.dumps({"decision": 1}).encode())
    assert st == 409 and got == {
        "ok": False, "code": "coach_unavailable",
        "error": "このターンの戦略コーチ用データがありません。再解析を実行してください。",
    }
    st, _ = service.handle_http("GET", "/api/matches/m1/coach/choices?decision=5", b"")
    assert st == 400
    st, _ = service.handle_http("POST", "/api/matches/nope/coach", b"{}")
    assert st == 404
    bad = json.dumps({"decision": 0, "candidateChoice": "move 9 9, move 9 9", "resolveTurns": False}).encode()
    st, _ = service.handle_http("POST", "/api/matches/m1/coach", bad)
    assert st == 400

    stateless = json.dumps({"bundle": bundle, "candidateChoice": bundle["ours"][2], "resolveTurns": False})
    st, got = service.handle_http("POST", "/api/studio/coach", stateless.encode())
    assert st == 200 and got["overview"]["candidate"]["choice"] == bundle["ours"][2]
    st, _ = service.handle_http("POST", "/api/studio/coach", b"{}")
    assert st == 400
