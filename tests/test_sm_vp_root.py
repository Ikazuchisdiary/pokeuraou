"""M-SM's root menus by the VPQ arm (``sm_root=vp``) and M-SM's count clock (`deepen.SmPrices`).

On the stand-in server (`tests/_exact_standins.py`: the exact leaf and an exact VPQ arm, **no Q
arm and no Q installed**):

- **vp root menus are the VPQ's ranking**: `rootmenus.vp_menus` keeps each side's legal pool
  in the order of the arm's policy logits (ties by choice text), a menu of a width is the first
  actions of a wider one, and a hidden root ranks each side from its own view;
- **a vp-rooted M-SM game asks no Q**: a time-match pair of two ``search=sm,sm_prior=vp,
  sm_root=vp`` conditions plays end to end with no Q anywhere (the positive control: a move with
  the Q's root menus stops there for want of one), and on the count clock the same pair twice
  is the same two games, M-SM's prices read;
- **M-SM's count clock prices its own kinds**: `SmPrices.ms` charges each kind of M-SM's work,
  its expansions among them, and `_Meter` reads it in place of the deepening's kinds.
"""

from __future__ import annotations

import copy
import json

import pytest

from pokeuraou import deepen, engine_deepen, humanplay, qrank, rootmenus, timematch, vpq
from pokeuraou.damage import register_mega_stones
from pokeuraou.hidden import DEFAULT_BENCH_DROP
from pokeuraou.pool import load_pool
from pokeuraou.qhead import legal_pool
from pokeuraou.regulation import repo_root
from pokeuraou.selfplay import ranking_view

from .test_portdeepen import _hidden_spreads, _positions  # noqa: PLC2701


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


@pytest.fixture(scope="module")
def vp_only(pool):  # noqa: ANN001, ANN201
    """The stand-in server with the exact leaf and an exact VPQ arm, and no Q arm: the VPQ is
    installed and no Q is."""
    from pokeuraou.encode import Encoder
    from pokeuraou.inference import RemoteValue
    from pokeuraou.stubs import serve

    from ._exact_standins import ExactVPStub, exact_leaf

    encoder = Encoder(pool.reg)
    server, address = serve({"value": exact_leaf}, arms={"value": ["exact.pt"]},
                            vp_models={"vpstub": ExactVPStub(encoder.vocab.fingerprint())})
    leaf = RemoteValue(address, "value", Encoder(pool.reg))
    vp_model = vpq.RemoteVP(address, "vpstub", encoder)
    saved_q, saved_vp = dict(qrank._INSTALLED), dict(vpq._INSTALLED)  # noqa: SLF001
    qrank._INSTALLED.clear()  # noqa: SLF001
    vpq.install(vp_model)
    yield leaf, vp_model
    qrank._INSTALLED.clear()  # noqa: SLF001
    qrank._INSTALLED.update(saved_q)  # noqa: SLF001
    vpq._INSTALLED.clear()  # noqa: SLF001
    vpq._INSTALLED.update(saved_vp)  # noqa: SLF001
    for model in (vp_model, leaf):
        model.close()
    server.shutdown()
    server.server_close()


def choice_text(action) -> str:  # noqa: ANN001
    return action.to_choice()


def _ranked(pool, vp_model, view, side: int) -> list[str]:  # noqa: ANN001
    """Side ``side``'s legal pool on ``view`` in the arm's logit order, ties by choice text."""
    pools = (legal_pool(pool.reg, view, 0), legal_pool(pool.reg, view, 1))
    _v, *logits = vp_model.batched(pool.reg, [(view, pools)])[0]
    texts = [choice_text(a) for a in pools[side]]
    order = sorted(range(len(texts)), key=lambda i: (-float(logits[side][i]), texts[i]))
    return [texts[i] for i in order]


def test_vp_root_menus_are_the_vpq_arms_ranking(pool, vp_only) -> None:  # noqa: ANN001
    _leaf, vp_model = vp_only
    checked = 0
    for pos in _positions(pool, 3, seed=81):
        wide = rootmenus.vp_menus(pool.reg, pos, (pos, pos), (1 << 30, 1 << 30))
        narrow = rootmenus.vp_menus(pool.reg, pos, (pos, pos), (5, 7))
        for side in (0, 1):
            texts = [choice_text(a) for a in wide[side]]
            assert texts == _ranked(pool, vp_model, pos, side)
            assert [choice_text(a) for a in narrow[side]] == texts[: (5, 7)[side]]
            checked += len(texts)
    assert checked > 20
    # A hidden root: each side ranks from its own view (the heaviest completion of the other's
    # bench), and the swap oracle's candidates come from the same one request.
    pos = _positions(pool, 1, seed=83)[0]
    spreads = _hidden_spreads(pool, pos)
    ours, theirs, outside = humanplay.vp_root_menus(pool.reg, pos, spreads, (4, 6), 9)
    view0 = ranking_view(pos, spreads, 0, "heaviest", None)
    assert [choice_text(a) for a in ours] == _ranked(pool, vp_model, view0, 0)[:4]
    assert [choice_text(a) for a in outside[0]][:4] == [choice_text(a) for a in ours]
    assert len(outside[0]) == min(9, len(_ranked(pool, vp_model, view0, 0)))
    assert len(theirs) == 6 and [choice_text(a) for a in outside[1]][:6] == [choice_text(a) for a in theirs]


def test_a_vp_root_needs_the_vp_prior() -> None:
    assert engine_deepen.sm_root("sm", "vp", "vp") == "vp"
    assert engine_deepen.sm_root("sm", "vp", None) == "vp"
    assert engine_deepen.sm_root("sm", "vp", "q") == "q"
    assert engine_deepen.sm_root(None, None, None) == "q"
    for search, prior in (("deepen", "vp"), ("sm", "q"), (None, None)):
        with pytest.raises(ValueError, match="sm_prior=vp"):
            engine_deepen.sm_root(search, prior, "vp")
    with pytest.raises(ValueError, match="root menus"):
        engine_deepen.sm_root("sm", "vp", "policy")
    with pytest.raises(ValueError, match="sm_root"):
        timematch.parse_condition("a:seconds=1,sm_root=other")
    with pytest.raises(ValueError, match="sm_prior=vp"):
        timematch.parse_condition("a:seconds=1,search=sm,sm_root=vp")
    vp = timematch.parse_condition("a:seconds=1,search=sm,sm_prior=vp,sm_root=vp")
    assert vp.sm_root == "vp" and not vp.uses_q and vp.to_json()["sm_root"] == "vp"
    assert "M-SM root menus vp" in vp.describe()
    # Unnamed, the condition is written as every run before it wrote one; M-SM + vp defaults to vp root.
    assert "sm_root" not in timematch.parse_condition("a:seconds=1").to_json()
    assert not timematch.parse_condition("a:seconds=1,search=sm,sm_prior=vp").uses_q
    assert timematch.parse_condition("a:seconds=1,search=sm,sm_prior=vp,sm_root=q").uses_q


def _vp_cond(name: str, seconds: float, **kwargs) -> timematch.Condition:  # noqa: ANN003
    return timematch.Condition(name=name, seconds=seconds, threads=1, clock="count", search="sm",
                               sm_prior="vp", sm_root="vp", sm_batch=16, **kwargs)


def _match(pool, leaf, tested, other, *, seed: int = 5) -> timematch.Match:  # noqa: ANN001
    return timematch.Match(
        reg=pool.reg, evaluate=leaf, leaf_name="exact", rank_fill="q-nocover",
        bench_drop=DEFAULT_BENCH_DROP, tested=tested, other=other, seed=seed, max_turns=2,
    )


def test_a_vp_rooted_sm_game_asks_no_q_and_replays_on_the_count_clock(pool, vp_only) -> None:  # noqa: ANN001
    leaf, _vp_model = vp_only
    assert qrank._INSTALLED == {}  # noqa: SLF001
    match = _match(pool, leaf, _vp_cond("a", 0.4), _vp_cond("b", 0.2))
    first = timematch.play_pair(match, 0, (pool.teams[0], pool.teams[1]), games=(0,))
    again = timematch.play_pair(match, 0, (pool.teams[0], pool.teams[1]), games=(0,))
    rows = [r for r in first[0]["moves"] if r.get("kind", "move") == "move" and r["deepenBudget"] > 0]
    assert rows and all(r.get("sm") for r in rows), "no M-SM move read"
    assert all(r["sm"]["expansions"] > 0 and r["sm"]["overlapped"] > 0 for r in rows)
    times = ("seconds", "ratio", "menuSeconds", "selectionSeconds", "ms", "elapsedMs")

    def timeless(value):  # noqa: ANN001, ANN202
        if isinstance(value, dict):
            return {k: timeless(v) for k, v in value.items() if k not in times}
        if isinstance(value, list):
            return [timeless(v) for v in value]
        return value

    assert timeless(first) == timeless(again)
    # Each move stopped on M-SM's prices: its spent units are `SmPrices.ms` over a cell's price,
    # at or just past its budget.
    cost = deepen.COSTS["local", 1]
    for r in rows:
        units = r["spentUnits"]
        assert units >= r["deepenBudget"]
        assert units < r["deepenBudget"] + 50.0 / cost.cell, (units, r["deepenBudget"])
    # The positive control: a condition explicitly asking for Q root menus stops without a Q.
    q_rooted = timematch.Condition(name="q", seconds=0.03, threads=1, clock="count", search="sm",
                                   sm_prior="vp", sm_root="q", sm_batch=16)
    with pytest.raises(RuntimeError, match="Q"):
        timematch.play_pair(_match(pool, leaf, q_rooted, _vp_cond("b", 0.03)), 0,
                            (pool.teams[0], pool.teams[1]), games=(0,))


def test_sm_prices_charge_each_kind_and_the_meter_reads_them() -> None:
    prices = deepen.SmPrices(batch=1.0, leaf_request=0.5, leaf=0.01, turn=0.1, expansion=0.2)
    snap = {"leafRequests": 10, "sm": {"batches": 4, "leafEvals": 100, "turns": 30, "expansions": 20}}
    assert prices.ms(snap) == pytest.approx(4 * 1.0 + 10 * 0.5 + 100 * 0.01 + 30 * 0.1 + 20 * 0.2)
    more = copy.deepcopy(snap)
    more["sm"]["expansions"] += 5
    assert prices.ms(more) == pytest.approx(prices.ms(snap) + 1.0), "an expansion is charged"
    cost = deepen.Cost(fill=4.0, refine=1.0, cell=0.5, sm=prices)
    meter = deepen._Meter(cost)  # noqa: SLF001
    meter.fills, meter.refines, meter.cells = 3, 7, 11
    assert meter.spent == pytest.approx((3 * 4.0 + 7 * 1.0 + 11 * 0.5) / 0.5)
    meter.sm_ms = prices.ms(snap)
    assert meter.spent == pytest.approx(prices.ms(snap) / 0.5)
    assert deepen.COSTS["local", 1].sm is deepen.SM_LOCAL_1


def test_agent_drift_holds_every_m_sm_setting_to_the_read(monkeypatch, tmp_path) -> None:  # noqa: ANN001
    """`tools/agent_drift.py`'s M-SM check passes on the tree, and fails on a fault of each shape
    it names: the time match's Agent(...) stops passing an M-SM field, and the move's sm={...}
    drops a setting."""
    from ._harness import load_tool

    drift = load_tool("agent_drift")
    assert drift.sm_drift() == []
    root = tmp_path / "tree"
    (root / "src" / "pokeuraou").mkdir(parents=True)
    timematch_src = (repo_root() / "src/pokeuraou/timematch.py").read_bytes()
    humanplay_src = (repo_root() / "src/pokeuraou/humanplay.py").read_bytes()
    monkeypatch.setattr(drift, "ROOT", root)
    # (1) the time match's Agent(...) leaves sm_root out.
    assert timematch_src.count(b" sm_root=condition.sm_root,") == 1
    (root / "src" / "pokeuraou" / "timematch.py").write_bytes(
        timematch_src.replace(b" sm_root=condition.sm_root,", b""))
    (root / "src" / "pokeuraou" / "humanplay.py").write_bytes(humanplay_src)
    assert any("omits sm_root" in p for p in drift.sm_drift())
    # (2) the move's sm={...} drops the vp temperature.
    (root / "src" / "pokeuraou" / "timematch.py").write_bytes(timematch_src)
    needle = b' "vp_temp": agent.sm_vp_temp,'
    assert humanplay_src.count(needle) == 1
    (root / "src" / "pokeuraou" / "humanplay.py").write_bytes(humanplay_src.replace(needle, b""))
    assert any("drops vp_temp" in p for p in drift.sm_drift())
