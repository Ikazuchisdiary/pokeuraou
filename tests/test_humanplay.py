"""IKA-330: one game against a person, on a clock (`pokeuraou.humanplay`).

What these hold:

- **the budget rule** (`plan_move`): wider with more seconds, never past the legal
  actions, the rest to the deepening, none under `MIN_DEEPEN_MS` or with ``width_only``;
  an unmeasured core count reads the nearest measured one below it;
- **the count clock replays**: the same seed and the same stand-in person give the same
  record, byte for byte; the record's own inputs, read back as a script, give it again;
  another seed does not (the control that the comparison can fail), and the deepening
  fired in the game compared (the control that the clock's road was on it);
- **the wall clock stops at the budget**: `WallCost` reads the elapsed milliseconds, and
  a game on it spends the budget on some move;
- **the person sees their side only**: the opponent's four not yet shown are a count, not
  names;
- the script and terminal persons read what a person would type.

The pool is two variants of our M-B roster in the pool file's shape (test_poolplay's). The
games are played with hp-share scored in the port and damage-ranked menus, to stay cheap
(a leaf in Python costs seconds a node); the selection solve is checked apart, with an
antisymmetric stub leaf.
"""

from __future__ import annotations

import copy
import io
import json
import time

import numpy as np
import pytest

from pokeuraou import humanplay
from pokeuraou.actions import side_actions
from pokeuraou.damage import register_mega_stones
from pokeuraou.hidden import seen_identities
from pokeuraou.humanplay import (
    Agent,
    NodeTime,
    PolicyPerson,
    ScriptPerson,
    TerminalPerson,
    WallCost,
    parse_choice,
    parse_selection,
    plan_move,
    render_position,
)
from pokeuraou.pool import load_pool
from pokeuraou.regulation import repo_root
from pokeuraou.selfplay import position_from_sets

from ._equilibrium import GUARD_TOL, VALUE_TOL, bayesian_col_concession, bayesian_row_guarantee

# Antisymmetric: HP summed per side, the active pair counted twice; a served stand-in, since
# the port scores the selection game on the server (IKA-463).
from .test_poolplay import _stub

#: A fixed price table, so these tests do not move when `NODE_TIME` is re-measured.
PRICES = {("local", 1): NodeTime(fixed_ms=10.0, cell_ms=0.05),
          ("local", 8): NodeTime(fixed_ms=10.0, cell_ms=0.02)}


@pytest.fixture(autouse=True)
def _prices(monkeypatch):  # noqa: ANN001, ANN202
    monkeypatch.setattr(humanplay, "NODE_TIME", PRICES)




@pytest.fixture(scope="module")
def pool(tmp_path_factory):  # noqa: ANN001, ANN201
    base = json.loads(
        (repo_root() / "configs" / "teams" / "rizabanadohido.json").read_text(encoding="utf-8")
    )["team"]
    rotated = copy.deepcopy(base[2:] + base[:2])
    data = {
        "id": "test-pool", "name": "test", "regulation": "gen9championsvgc2026regmb",
        "character": "a test pool",
        "validatedAgainst": {"formatId": "gen9championsvgc2026regmb"},
        "teams": [{"id": f"t{i}", "name": f"team {i}", "team": t}
                  for i, t in enumerate([base, rotated])],
    }
    path = tmp_path_factory.mktemp("pool") / "p.json"
    path.write_bytes(json.dumps(data).encode("utf-8"))
    loaded = load_pool(path)
    register_mega_stones(loaded.reg)
    return loaded


def _agent(pool, **kwargs) -> Agent:  # noqa: ANN001
    """hp-share, scored in the port: a stub leaf in Python costs seconds a node here."""
    settings = {"seconds": 0.4, "cores": 1, "clock": "count", "rank_by_leaf": False,
                "rank_fill": "refs2", "evaluate": None, "name": "hp-share"}
    settings.update(kwargs)
    return Agent(reg=pool.reg, **settings)


def _play(pool, person, *, seed: int, agent: Agent | None = None, side: int = 1,  # noqa: ANN001
          turns: int = 3):  # noqa: ANN202
    agent = agent or _agent(pool)
    return humanplay.play(
        agent, person, (pool.teams[0], pool.teams[1]), agent_side=side, seed=seed,
        max_turns=turns,
    )


# ------------------------------------------------------------------------ the rule


def test_the_rule_widens_with_the_budget_and_gives_the_rest_to_depth() -> None:
    widths = [plan_move(s, 1, 40, 40, 3).width for s in (0.01, 0.2, 1.0, 5.0, 45.0)]
    assert widths == sorted(widths)
    assert widths[0] == humanplay.WIDTHS[0]
    big = plan_move(45.0, 1, 40, 40, 3)
    # The whole legal list on both sides fits: 64 would be the same menu as 48.
    assert big.width == 48
    assert big.deepen_ms == pytest.approx(45_000 - big.predicted_ms)
    assert big.predicted_ms <= humanplay.WIDTH_SHARE * 45_000


def test_no_deepening_below_the_floor_or_when_asked_for_width_only() -> None:
    tiny = plan_move(0.02, 1, 40, 40, 3)
    assert tiny.deepen_ms == 0.0
    assert plan_move(45.0, 1, 40, 40, 3, width_only=True).deepen_ms == 0.0


def test_an_unmeasured_core_count_reads_the_one_below() -> None:
    assert humanplay.node_time(4) is PRICES["local", 1]
    assert humanplay.node_time(16) is PRICES["local", 8]
    # More cores, cheaper cells: the same budget reaches at least as wide.
    assert plan_move(0.3, 8, 40, 40, 3).width >= plan_move(0.3, 1, 40, 40, 3).width


def test_the_count_clock_needs_measured_prices(pool) -> None:  # noqa: ANN001
    with pytest.raises(ValueError, match="no measured prices|measured prices"):
        _agent(pool, clock="count", cores=8)
    _agent(pool, clock="wall", cores=8)  # the wall clock needs none


def test_the_wall_cost_reads_elapsed_milliseconds() -> None:
    cost = WallCost(time.perf_counter() - 0.25)
    assert cost.cell == 1.0
    assert 240.0 <= cost.ms(0, 0, 0) < 5_000.0
    assert cost.ms(10**6, 10**6, 10**9) < 5_000.0  # counts are not read


# ------------------------------------------------------------------------ the person


def test_selection_and_choice_lines() -> None:
    assert parse_selection("3 1 5 6", 6, 4) == (2, 0, 4, 5)
    for bad in ("1 2 3", "1 1 2 3", "0 1 2 3", "1 2 3 x"):
        with pytest.raises(ValueError):
            parse_selection(bad, 6, 4)


def test_the_person_is_shown_only_what_their_side_has_seen(pool) -> None:  # noqa: ANN001
    reg = pool.reg
    own = list(pool.teams[0].sets[:4])
    foe = list(pool.teams[1].sets[:4])
    pos = position_from_sets(reg, own, foe)
    text = render_position(reg, pos, 0, seen_identities(pos, 1), None)
    for s in foe[:2]:
        assert s.species in text
    for s in foe[2:]:
        assert s.species not in text
    assert "まだ見ていない 2 体" in text
    for s in own:
        assert s.species in text
    # Exact HP for one's own side, the displayed percentage for the other's.
    assert f"HP {pos.sides[0].pokemon[0].hp}/{pos.sides[0].pokemon[0].maxhp}" in text
    assert "HP 100%" in text


def test_a_choice_is_a_number_or_its_string_and_the_terminal_asks_slot_by_slot(pool) -> None:  # noqa: ANN001
    reg = pool.reg
    pos = position_from_sets(reg, list(pool.teams[0].sets[:4]), list(pool.teams[1].sets[:4]))
    legal = side_actions(reg, pos, 0)
    assert parse_choice("1", legal) is legal[0]
    assert parse_choice(legal[5].to_choice().replace(" ", "  "), legal) is legal[5]
    with pytest.raises(ValueError, match="not legal"):
        parse_choice("move 9 9, move 9 9", legal)
    answers = iter(["1", "1"])
    person = TerminalPerson(reg, None, read=lambda _p: next(answers), out=io.StringIO())
    got = person.choose("move", legal, "")
    assert got.slots[0].to_choice() == legal[0].slots[0].to_choice()
    assert got in legal
    whole = iter([f"#{legal[3].to_choice()}"])
    person = TerminalPerson(reg, None, read=lambda _p: next(whole), out=io.StringIO())
    assert person.choose("move", legal, "") is legal[3]


# ------------------------------------------------------------------------ the games


def test_the_agent_draws_its_four_from_its_own_side_of_the_solve(pool) -> None:  # noqa: ANN001
    reg = pool.reg
    teams = (pool.teams[0], pool.teams[1])
    entry = humanplay.solve_entry(reg, teams, _stub, "stub")
    six = list(teams[1].sets)
    support = {
        tuple(entry.selections[i])
        for i, p in enumerate(entry.their_mixture(0, epsilon=0.0, temperature=1.0)) if p > 0
    }
    for seed in range(20):
        pick = humanplay.agent_pick(entry, 1, six, 4, np.random.default_rng(seed))
        assert pick in support
    # Without a leaf: four of six, uniformly.
    pick = humanplay.agent_pick(None, 1, six, 4, np.random.default_rng(0))
    assert len(set(pick)) == 4


def test_the_count_clock_replays_byte_for_byte(pool) -> None:  # noqa: ANN001
    first, clock, _ = _play(pool, PolicyPerson("random", 5), seed=5)
    again, _, _ = _play(pool, PolicyPerson("random", 5), seed=5)
    a = json.dumps(first, ensure_ascii=False)
    assert a == json.dumps(again, ensure_ascii=False)
    moves = [d for d in first["decisions"] if d["kind"] == "move"]
    assert moves, "no move decision; the comparison would be vacuous"
    # The positive control: the deepening ran in the game compared, on the count clock.
    deep = [d for d in moves if d.get("deepened") and d["plan"]["deepenBudget"] > 0]
    assert deep, "no move deepened; the clock's road was not on this game"
    assert all(d["plan"]["clock"] == "count" for d in moves)
    assert "searchSeconds" not in first
    assert clock["person"] == "random" and "person" not in first["human"]
    assert clock["moves"] == len(moves) and all(
        row["budget"] == 0.4 for row in clock["decisions"] if row["kind"] == "move"
    )
    # The person's own inputs, read back as a script, are the same game again.
    script = ScriptPerson(first["human"]["inputs"])
    replay, _, _ = _play(pool, script, seed=5)
    assert script.at == len(script.lines)
    assert json.dumps(replay, ensure_ascii=False) == a
    # And the comparison can fail: another seed is another game.
    other, _, _ = _play(pool, PolicyPerson("random", 5), seed=6)
    assert json.dumps(other, ensure_ascii=False) != a


def test_the_record_holds_both_menus_the_agent_mixture_and_the_person_choice(pool) -> None:  # noqa: ANN001
    record, _, _ = _play(pool, PolicyPerson("first"), seed=2, side=0)
    assert record["human"]["side"] == 1
    assert record["provenance"]["kind"] == "human-play"
    assert record["provenance"]["leaves"] == ["hp-share", "person"]
    assert record["human"]["inputs"][0] == "1 2 3 4"
    assert record["foePick"] == [0, 1, 2, 3]
    for d in record["decisions"]:
        if d["kind"] != "move":
            continue
        assert abs(sum(d["ownPolicy"]) - 1.0) < 1e-6
        assert d["ownChosen"] in d["ownActions"]
        assert d["foeChosen"] is not None
        assert d["humanOffMenu"] == (d["foeChosen"] not in d["foeActions"])


def _noisy(arrays, rows):  # noqa: ANN001, ANN202
    """A served leaf whose replacement games are often mixed: a smooth hash of the encoded
    arrays (HP share is nearly always pure there)."""
    from pokeuraou.stubs import encoded_of

    del rows
    e = encoded_of(arrays)
    n = len(e.species)
    x = (e.species.reshape(n, -1).sum(1) * 0.37
         + e.mon.reshape(n, -1).astype(np.float64).sum(1) * 1.3
         + e.side.reshape(n, -1).astype(np.float64).sum(1) * 0.71)
    return 0.5 + 0.45 * np.sin(x)


@pytest.fixture(scope="module")
def noisy_leaf(pool):  # noqa: ANN001, ANN201
    from pokeuraou.encode import Encoder
    from pokeuraou.inference import RemoteValue
    from pokeuraou.stubs import serve

    server, address = serve({"value": _noisy}, arms={"value": ["noisy.pt"]})
    leaf = RemoteValue(address, "value", Encoder(pool.reg))
    yield leaf
    leaf.close()
    server.shutdown()
    server.server_close()


def _replacement_before_ika463(game, pos, options, side, shown, leads):  # noqa: ANN001, ANN202, PLR0913
    """The reference: `HumanGame._replacement_mixture` as it was before IKA-463 (572bbcd),
    the cells filled by `selfplay.replacement_matrix` and the game solved by Python's
    `solve_bayesian`. Side ``side``'s mixture, its model of the other side, the value in
    side 0's units; None where it fell back. Then the games it solved (side ``side``'s view)
    and their weights, and the value in that side's units, for the equilibrium check."""
    from pokeuraou.equilibrium import solve_bayesian
    from pokeuraou.hidden import completions
    from pokeuraou.selfplay import _bench_weights, replacement_matrix

    other = 1 - side
    items = completions(
        game.reg, pos, other, game.sheets[other], seen=shown[other],
        weights=_bench_weights(game.bench_prior, other, pos, shown[other], game.record,
                               leads[other]),
    )
    built = [replacement_matrix(game.reg, item.position, options, game.agent.leaf)
             for item in items]
    weights = np.asarray([item.weight for item in items], dtype=np.float64)
    solved = solve_bayesian([m if side == 0 else -m.T for m in built], weights)
    model = humanplay._averaged(solved.col_strategies, weights)  # noqa: SLF001
    value = float(solved.value) if side == 0 else -float(solved.value)
    games = [m if side == 0 else -m.T for m in built]
    return ([float(x) for x in solved.row_strategy], model, value, len(items), games, weights,
            float(solved.value))


def test_the_agent_s_replacement_is_the_port_s_replacement_node(  # noqa: ANN001
    pool, noisy_leaf, monkeypatch
) -> None:
    """IKA-463: the agent's side at a replacement phase is solved by the port's
    `replacementNode` (`replacenode.solve`), its own game only, one request a phase where
    either side has a choice. Its mixture, its model of the person's and its value are the
    ones the Python solve before it gave (`_replacement_before_ika463`, the reference).

    The games begin at a replacement phase (`GameStart`): both sides lost one of the pair,
    and each has two Pokemon on a bench the other has not seen (six completions). On the
    noisy leaf a third of these 2 x 2 Bayesian games are mixed, at both seats, so a seat or
    a bench taken for the other's moves the answer away from the reference (IKA-463 record,
    section 10, gives the broken versions this test failed on)."""
    from pokeuraou import engine_lp, replacenode
    from pokeuraou.hidden import identity

    asked: list[tuple[int, ...]] = []
    real_solve = replacenode.solve

    answers: list[dict] = []

    def counting(reg, options, spreads, leaves, sides=(0, 1)):  # noqa: ANN001, ANN202
        asked.append(tuple(sides))
        answers.append(real_solve(reg, options, spreads, leaves, sides=sides))
        return answers[-1]

    compared: list[tuple] = []
    real_mixture = humanplay.HumanGame._replacement_mixture  # noqa: SLF001

    def checked(game, pos, options, side, shown, leads):  # noqa: ANN001, ANN202, PLR0913
        got = real_mixture(game, pos, options, side, shown, leads)
        if len(options[side]) * len(options[1 - side]) > 1:
            # The port's per-completion replies of the asked side (the other side's mixtures).
            compared.append((side, got, _replacement_before_ika463(
                game, pos, options, side, shown, leads), answers[-1][side][2]))
        return got

    monkeypatch.setattr(replacenode, "solve", counting)
    monkeypatch.setattr(humanplay.HumanGame, "_replacement_mixture", checked)
    before = engine_lp.COUNTS["replaced"]
    for seed in range(16):
        rng = np.random.default_rng(seed)
        picks = tuple(tuple(int(x) for x in rng.permutation(6)[:4]) for _ in (0, 1))
        four = [[list(pool.teams[s].sets)[i] for i in picks[s]] for s in (0, 1)]
        pos = position_from_sets(pool.reg, four[0], four[1], rng=rng)
        for side in pos.sides:
            pair = [m for m in side.pokemon if m.active_index is not None]
            for mon in pair:
                mon.hp = max(1, int(mon.maxhp * rng.uniform(0.2, 1.0)))
            down = pair[int(rng.integers(2))]
            down.hp, down.fainted = 0, True
        seen = tuple(frozenset(identity(m) for m in side.pokemon if m.active_index is not None)
                     for side in pos.sides)
        start = humanplay.GameStart(name=f"s{seed}", teams=(pool.teams[0].id, pool.teams[1].id),
                                    position=pos, seen=seen, picks=picks)
        humanplay.play(
            _agent(pool, evaluate=noisy_leaf, name="noisy", width_only=True),
            PolicyPerson("first"), (pool.teams[0], pool.teams[1]), agent_side=seed % 2,
            seed=seed, max_turns=1, start=start, probe=True,
        )
    mixed = [c for c in compared if max(c[1][0]) < 1 - 1e-6]
    assert len(compared) == 16, "a start did not reach its replacement phase"
    assert {c[0] for c in mixed} == {0, 1}, "no mixed answer at one of the seats"
    assert all(c[2][3] > 1 for c in compared), "a bench was not hidden at a replacement"
    # The control: the check refuses a mixture worse than the reference's value.
    assert not any(bayesian_row_guarantee(c[2][4], c[2][5], np.eye(len(c[1][0]))[0])
                   >= c[2][6] - GUARD_TOL for c in mixed), "a pure policy passed the check"
    assert not any(bayesian_col_concession(c[2][4], c[2][5], [np.eye(len(r))[0] for r in c[3]])
                   <= c[2][6] + GUARD_TOL for c in mixed), "a pure reply passed the check"
    for _side, (policy, model, value), ref, replies in compared:
        # IKA-470: the port's HiGHS may end on another optimal vertex than scipy's options
        # do, so on a degenerate game the mixture is not the reference's. It is held to the
        # reference's value and to being an optimal row strategy of the reference's games.
        ref_value, games, weights, raw_value = ref[2], ref[4], ref[5], ref[6]
        assert sum(policy) == pytest.approx(1.0)
        assert sum(model) == pytest.approx(1.0) and min(model) >= 0.0
        # The model is the port's per-completion replies averaged by the completions' weights,
        # and those replies concede no more than the value to the row player's best reply
        # (they are the column side of an equilibrium, as the policy is the row side).
        np.testing.assert_allclose(model, humanplay._averaged(replies, weights), atol=1e-12)  # noqa: SLF001
        assert bayesian_col_concession(games, weights, list(replies)) <= raw_value + GUARD_TOL
        assert value == pytest.approx(ref_value, abs=VALUE_TOL)
        assert bayesian_row_guarantee(games, weights, np.asarray(policy)) >= raw_value - GUARD_TOL
    # One request a phase, the agent's own game only.
    assert len(asked) == len(compared) and engine_lp.COUNTS["replaced"] - before == len(asked)
    assert asked == [(c[0],) for c in compared]


def test_the_open_node_is_the_port_s_belief_node(pool, noisy_leaf) -> None:  # noqa: ANN001
    """IKA-463: the open depth-1 node of a move (`solve_move(exact=True)`, no deepening) is
    the port's `beliefNode` on one exact completion a side, one request a node. Its mixture,
    its model of the other side and its value are those of the search it replaced
    (`search.search`: the port's fill and Python's LP), at both seats, on mixed games (IKA-463
    record, section 11, gives the broken versions this test failed on)."""
    from pokeuraou import engine_lp
    from pokeuraou.action_filter import narrow
    from pokeuraou.chance import ChanceConfig
    from pokeuraou.search import search

    reg = pool.reg
    rng = np.random.default_rng(5)
    mixed = 0
    for _ in range(6):
        four = [list(pool.teams[s].sets)[:4] for s in (0, 1)]
        pos = position_from_sets(reg, four[0], four[1], rng=rng)
        for side in pos.sides:
            for mon in side.pokemon:
                if mon.active_index is not None:
                    mon.hp = max(1, int(mon.maxhp * rng.uniform(0.3, 1.0)))
        ours = narrow(reg, pos, 0, limit=6).actions
        theirs = narrow(reg, pos, 1, limit=6).actions
        old = search(reg, pos, ours, theirs, noisy_leaf, budget=ChanceConfig.matrix()).equilibrium
        for me in (0, 1):
            before = engine_lp.COUNTS["exact"]
            new = humanplay.solve_move(reg, pos, me, list(ours), list(theirs), None, noisy_leaf,
                                       budget=ChanceConfig.matrix(), exact=True)
            assert engine_lp.COUNTS["exact"] == before + 1
            want = old.row_strategy if me == 0 else old.col_strategy
            model = old.col_strategy if me == 0 else old.row_strategy
            np.testing.assert_allclose(new.strategy, want, atol=1e-9)
            np.testing.assert_allclose(new.model, model, atol=1e-9)
            assert new.value == pytest.approx(float(old.value), abs=1e-9)
            mixed += float(np.max(want)) < 1 - 1e-6
    assert mixed >= 2, "no mixed answer; a seat mix-up between pure answers would pass"


def test_the_wall_clock_spends_the_budget(pool, tmp_path) -> None:  # noqa: ANN001
    agent = _agent(pool, clock="wall", seconds=0.3)
    record, clock, _ = _play(pool, PolicyPerson("first"), seed=3, agent=agent, turns=2)
    moves = [row for row in clock["decisions"] if row["kind"] == "move"]
    assert moves
    assert max(row["ratio"] for row in moves) >= 1.0
    assert all(row["ratio"] < 5.0 for row in moves)
    # The files: one line each, LF only.
    out = tmp_path / "g.jsonl"
    humanplay.write_line(out, record)
    humanplay.write_line(humanplay.clock_path(out), clock)
    assert humanplay.clock_path(out).name == "g.clock.jsonl"
    for path in (out, humanplay.clock_path(out)):
        raw = path.read_bytes()
        assert raw.count(b"\n") == 1 and b"\r" not in raw


# ------------------------------------------------------------------------ IKA-343 defaults


def _tool(name: str):  # noqa: ANN202
    import importlib
    import sys

    tools = str(repo_root() / "tools")
    if tools not in sys.path:
        sys.path.insert(0, tools)
    return importlib.import_module(name)


def test_the_play_defaults_follow_the_records() -> None:
    from pokeuraou.deepen import ALL_ACTIONS

    # IKA-307: the rest of the budget deepens with the swap oracle over every action.
    assert humanplay.PLAY_ORACLE == ALL_ACTIONS
    # IKA-342: a person's game and the analysis mode deepen to guard 16; generation and the
    # board keep deepen.MAX_LEVELS.
    from pokeuraou.deepen import MAX_LEVELS

    assert humanplay.PLAY_MAX_LEVELS == 16
    assert MAX_LEVELS == 8
    # IKA-307's width-only optima are among the widths a small budget can take.
    assert {18, 26, 36} <= set(humanplay.WIDTHS)
    assert list(humanplay.WIDTHS) == sorted(humanplay.WIDTHS)
    # IKA-32 stage 2: 4 threads, fewer on a machine with fewer physical cores.
    assert humanplay.default_threads(16) == humanplay.PLAY_THREADS == 4
    assert humanplay.default_threads(4) == 2
    assert humanplay.default_threads(1) == 1


def test_play_human_prices_the_count_clock_at_one_core_at_any_thread_count() -> None:
    resolve = _tool("play_human").resolve_cores
    threads = humanplay.default_threads()
    assert resolve(None, None, "wall") == (threads, threads)
    # The count clock has prices for 1 core only: the threads change no move there.
    assert resolve(None, None, "count") == (threads, 1)
    assert resolve(8, None, "count") == (8, 1)
    # --cores alone sets both, as before IKA-343.
    assert resolve(None, 8, "wall") == (8, 8)
    assert resolve(2, 1, "wall") == (2, 1)


def test_the_record_names_the_oracle_only_when_set(pool) -> None:  # noqa: ANN001
    from pokeuraou.deepen import ALL_ACTIONS

    plain, _, _ = _play(pool, PolicyPerson("first"), seed=4, turns=1)
    assert "oracle" not in plain["clock"] and "maxLevels" not in plain["clock"]
    agent = _agent(pool, oracle=ALL_ACTIONS, max_levels=8)
    named, _, _ = _play(pool, PolicyPerson("first"), seed=4, agent=agent, turns=1)
    assert named["clock"]["oracle"] == "sall" and named["clock"]["maxLevels"] == 8


def test_the_memory_brake_stops_the_deepening_and_changes_nothing_unset(pool) -> None:  # noqa: ANN001
    import threading

    plain, plain_clock, _ = _play(pool, PolicyPerson("random", 7), seed=7)
    brake = threading.Event()
    free, free_clock, _ = _play(pool, PolicyPerson("random", 7), seed=7,
                                agent=_agent(pool, halt=brake))
    # Unset, the brake is the cost it wraps: the same game to the byte.
    assert json.dumps(free, ensure_ascii=False) == json.dumps(plain, ensure_ascii=False)
    assert not any(row.get("memoryStop") for row in free_clock["decisions"])
    deep = [row for row in plain_clock["decisions"]
            if row["kind"] == "move" and row.get("deepened", {}).get("expanded", 0) > 0]
    assert deep, "no move deepened; the brake would have nothing to stop"
    # Set, every move that would deepen stops before its first step and says so.
    brake.set()
    _, held_clock, _ = _play(pool, PolicyPerson("random", 7), seed=7,
                             agent=_agent(pool, halt=brake))
    moves = [row for row in held_clock["decisions"]
             if row["kind"] == "move" and row["deepenBudget"] > 0]
    assert moves and all(row["memoryStop"] for row in moves)
    assert all(row["deepened"]["expanded"] == 0 for row in moves)


def test_the_oracle_game_is_the_same_at_any_thread_count(pool) -> None:  # noqa: ANN001
    from pokeuraou import engine_client, engine_deepen
    from pokeuraou.deepen import ALL_ACTIONS

    agent = _agent(pool, oracle=ALL_ACTIONS)
    one, _, _ = _play(pool, PolicyPerson("random", 9), seed=9, agent=agent)
    try:
        humanplay.use_threads(3)
        threads = engine_client.port_threads()
        before = engine_deepen.COUNTS["reads"]
        three, _, _ = _play(pool, PolicyPerson("random", 9), seed=9, agent=agent)
        reads = engine_deepen.COUNTS["reads"] - before
    finally:
        humanplay.use_threads(1)
    assert json.dumps(three, ensure_ascii=False) == json.dumps(one, ensure_ascii=False)
    # The positive controls: the port read the moves on three cell threads, and the oracle
    # was asked.
    assert threads == 3 and reads > 0
    moves = [d for d in one["decisions"] if d["kind"] == "move" and d.get("deepened")]
    assert any("probed" in (d["deepened"][0] or d["deepened"][1] or {}) for d in moves)


# ------------------------------------------------------------------------ IKA-344 ponder


class _Budget:
    """A reading of the budget that is the counted cells, one unit a cell."""

    cell = 1.0

    def ms(self, fills, refines, cells, probed=0, qs=0):  # noqa: ANN001, ANN201, ARG002
        return float(fills + refines + cells)


def test_the_ponder_cost_holds_past_the_budget_until_ready_and_replays_by_work() -> None:
    import threading

    from pokeuraou.deepen import _Meter

    chosen = threading.Event()
    cost = humanplay.PonderCost(_Budget(), 10, 100, lambda _u, _w: chosen.is_set())
    meter = _Meter(cost)
    meter.refined(4, 0)  # work 5
    assert meter.spent == 5.0 and not cost.floor.is_set()
    meter.refined(9, 0)  # work 15: past the budget, held under it
    assert meter.spent < 10 and cost.held and cost.floor.is_set()
    meter.refined(9, 0)  # work 25
    chosen.set()
    assert meter.spent == 25.0 and cost.ready_work == 25
    # Replayed with the stop point, ready at the same work; without one, only the cap.
    again = humanplay.PonderCost(_Budget(), 10, 100, None, replay=True, stop_at=25)
    meter = _Meter(again)
    meter.refined(14, 0)
    assert meter.spent < 10
    meter.refined(9, 0)
    assert meter.spent == 25.0 and again.ready_work == 25
    capped = humanplay.PonderCost(_Budget(), 10, 30, None, replay=True)
    meter = _Meter(capped)
    meter.refined(24, 0)
    assert meter.spent < 10
    meter.refined(9, 0)
    assert meter.spent == 35.0 and capped.capped and capped.ready_work is None
    # Ready before the budget is read: the budget still stops the move.
    early = humanplay.PonderCost(_Budget(), 10, 100, lambda _u, _w: True)
    meter = _Meter(early)
    meter.refined(4, 0)
    assert meter.spent == 5.0 and early.ready_work == 5 and not early.held


class _SlowPerson(PolicyPerson):
    """A stand-in who takes ``delay`` seconds over each move."""

    def __init__(self, policy: str, seed: int, delay: float) -> None:
        super().__init__(policy, seed)
        self.delay = delay

    def choose(self, kind, legal, text):  # noqa: ANN001, ANN201
        if kind == "move":
            time.sleep(self.delay)
        return super().choose(kind, legal, text)


def _no_ponder(record: dict) -> str:
    record = copy.deepcopy(record)
    record["clock"].pop("ponder", None)
    for d in record["decisions"]:
        d.get("plan", {}).pop("ponder", None)
    return json.dumps(record, ensure_ascii=False)


def test_a_person_who_answers_at_once_meets_the_agent_without_ponder(pool) -> None:  # noqa: ANN001
    plain, _, _ = _play(pool, PolicyPerson("random", 5), seed=5)
    ponder, clock, _ = _play(pool, PolicyPerson("random", 5), seed=5,
                             agent=_agent(pool, ponder=True))
    # The budget is a floor: the same game, the stop points aside.
    assert _no_ponder(ponder) == json.dumps(plain, ensure_ascii=False)
    # The positive control: the ponder road ran on every move of the agent.
    moves = [d for d in ponder["decisions"] if "plan" in d]
    assert moves and all("ponder" in d["plan"] for d in moves)
    assert any(d["plan"]["ponder"]["ready"] is not None for d in moves)
    assert all("personSeconds" in row for row in clock["decisions"] if row["kind"] == "move")


def test_a_pondering_agent_reads_until_the_person_chooses_and_replays(pool, tmp_path) -> None:  # noqa: ANN001
    agent = _agent(pool, ponder=True, ponder_seconds=3.0)
    first, clock, _ = _play(pool, _SlowPerson("random", 5, 1.0), seed=5, agent=agent, turns=2)
    moves = [row for row in clock["decisions"] if row["kind"] == "move"]
    held = [row for row in moves if row.get("ponderHeld")]
    # The person took a second a move: the agent read past its budget while they chose.
    assert held, "no move read past its budget; the ponder was never on the game"
    assert all(row["spentUnits"] > row["deepenBudget"] for row in held)
    assert all(row["personSeconds"] >= 1.0 for row in moves)
    plain, _, _ = _play(pool, PolicyPerson("random", 5), seed=5, turns=2)
    assert _no_ponder(first) != json.dumps(plain, ensure_ascii=False)
    # Read back from its record, stop points and all: the same game, byte for byte.
    path = tmp_path / "g.jsonl"
    humanplay.write_line(path, first)
    script = ScriptPerson.from_record(path)
    assert script.ponder and len(script.ponder) == len(
        [d for d in first["decisions"] if "plan" in d]
    )
    again, _, _ = _play(pool, script, seed=5, agent=agent, turns=2)
    assert json.dumps(again, ensure_ascii=False) == json.dumps(first, ensure_ascii=False)
    # The control: the same inputs without the stop points are another game. The game can part
    # so early that a scripted input is no longer legal (IKA-476's replacements did that here):
    # the script has left the game, which is another game too.
    try:
        bare, _, _ = _play(pool, ScriptPerson(first["human"]["inputs"]), seed=5, agent=agent,
                           turns=2)
    except ValueError as left:
        assert "is not legal here" in str(left)
    else:
        assert json.dumps(bare, ensure_ascii=False) != json.dumps(first, ensure_ascii=False)
    # The person's action is read only after the agent drew its own: another first
    # answer, the same stop points, the same first move of the agent.
    from pokeuraou.position import Position

    first_move = next(d for d in first["decisions"] if "plan" in d)
    side = first["human"]["side"]
    mine = "ownChosen" if side == 1 else "foeChosen"
    theirs = "foeChosen" if side == 1 else "ownChosen"
    inputs = list(first["human"]["inputs"])
    at = inputs.index(first_move[theirs], 1)
    legal = side_actions(pool.reg, Position.from_json(first_move["position"]), side)
    other = next(a.to_choice() for a in legal if a.to_choice() != inputs[at])
    swapped = _ThenFirst([*inputs[:at], other])
    swapped.ponder = list(script.ponder)
    changed, _, _ = _play(pool, swapped, seed=5, agent=agent, turns=1)
    move = next(d for d in changed["decisions"] if "plan" in d)
    assert move[theirs] == other != first_move[theirs]
    assert move[mine] == first_move[mine]


class _ThenFirst(ScriptPerson):
    """A script, then the first legal action once it runs out."""

    def choose(self, kind, legal, text):  # noqa: ANN001, ANN201
        if self.at >= len(self.lines):
            return legal[0]
        return super().choose(kind, legal, text)
