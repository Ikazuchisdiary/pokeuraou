"""`kifu_verify` (IKA-479): a recorded turn checked against the port.

- **a missing port stops the check.** `EngineUnavailable` is raised, not read as "skipped".
- **a turn that did not match keeps the recorded choices.** Only an ``exact`` or
  ``cts-plausible`` turn has its ``ownChosen`` / ``foeChosen`` replaced.
- **a turn the port declines is counted as refused**, not as a mismatch.
- **the target is resolved from the next turn's board.** The next position taken from one
  target's branch gives back that target, and the other target's branch the other.
"""

from __future__ import annotations

import numpy as np
import pytest

from pokeuraou import engine, kifu_verify
from pokeuraou.actions import MoveAction, side_actions
from pokeuraou.engine_client import EngineUnavailable
from pokeuraou.priors import SampledSet
from pokeuraou.regulation import to_id
from pokeuraou.selfplay import position_from_sets

SETS = [
    (
        "garchomp",
        "Jolly",
        {"hp": 2, "atk": 32, "spe": 32},
        ["earthquake", "dragonclaw", "protect", "rockslide"],
        "yacheberry",
    ),
    (
        "incineroar",
        "Careful",
        {"hp": 32, "def": 20, "spd": 14},
        ["fakeout", "flareblitz", "knockoff", "partingshot"],
        "sitrusberry",
    ),
    (
        "rillaboom",
        "Adamant",
        {"hp": 32, "atk": 32, "spe": 2},
        ["grassyglide", "woodhammer", "fakeout", "uturn"],
        "assaultvest",
    ),
    (
        "milotic",
        "Bold",
        {"hp": 32, "def": 32, "spd": 2},
        ["scald", "icebeam", "recover", "protect"],
        "leftovers",
    ),
]


def _sets(reg) -> list[SampledSet]:  # noqa: ANN001
    return [
        SampledSet(
            species=s,
            ability=to_id(reg.species[s].abilities[0]),
            item=item,
            nature=n,
            sp=dict(sp),
            moves=list(mv),
        )
        for s, n, sp, mv, item in SETS
    ]


def _pos(reg):  # noqa: ANN001, ANN202
    return position_from_sets(reg, _sets(reg), _sets(reg), rng=np.random.default_rng(0))


def _pick(reg, pos, side: int, wants: dict[int, tuple[str, int | None]]):  # noqa: ANN001, ANN202
    """The legal action whose slots use the given (move, target), no Mega Evolution."""
    for act in side_actions(reg, pos, side):
        ok = True
        for sa in act.slots:
            want = wants.get(sa.slot)
            if want is None:
                continue
            if (
                not isinstance(sa, MoveAction)
                or sa.move_id != want[0]
                or sa.mega
                or sa.target != want[1]
            ):
                ok = False
                break
        if ok and len(act.slots) == len(wants):
            return act
    raise AssertionError(f"no legal action for {wants}")


def _timeline(pos) -> list[dict]:  # noqa: ANN001
    """The four moves of the turn, as the record shows them (no targets)."""
    out = []
    for side, name, moves in (
        (0, "ally", ("dragonclaw", "knockoff")),
        (1, "opponent", ("protect", "knockoff")),
    ):
        for mon, mv in zip(pos.sides[side].active_pokemon(), moves, strict=True):
            out.append(
                {
                    "kind": "action",
                    "side": name,
                    "actor": mon.base_species,
                    "move": mv,
                    "effects": [],
                }
            )
    return out


def test_a_missing_port_stops_the_check(reg, monkeypatch) -> None:  # noqa: ANN001
    pos = _pos(reg)
    decisions = [
        {"position": pos.to_json(), "timeline": _timeline(pos)},
        {"position": pos.to_json()},
    ]

    def no_port(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        raise EngineUnavailable("no port in this test")

    monkeypatch.setattr(engine, "turns", no_port)
    with pytest.raises(EngineUnavailable):
        kifu_verify.verify_turn(reg, decisions, 0)


def test_a_turn_the_port_declines_is_refused(reg, monkeypatch) -> None:  # noqa: ANN001
    pos = _pos(reg)
    decisions = [
        {"position": pos.to_json(), "timeline": _timeline(pos)},
        {"position": pos.to_json()},
    ]
    monkeypatch.setattr(
        engine, "turns", lambda _r, asks, *_a, **_k: [engine.EngineRefused("no") for _ in asks]
    )
    got = kifu_verify.verify_turn(reg, decisions, 0)
    assert got["status"] == "refused"


def test_a_mismatched_turn_keeps_the_recorded_choices(reg, monkeypatch) -> None:  # noqa: ANN001
    match = {
        "decisions": [
            {"position": {}, "ownChosen": "move 1 1, move 1 1", "foeChosen": "move 1 1, move 1 1"},
            {"position": {}, "ownChosen": "move 2 1, move 2 1", "foeChosen": "move 2 1, move 2 1"},
        ],
    }
    answers = iter(
        [
            {
                "status": "mismatch",
                "ownChoice": "move 4 2, move 4 2",
                "foeChoice": "move 4 2, move 4 2",
            },
            {
                "status": "exact",
                "ownChoice": "move 3 2, move 3 2",
                "foeChoice": "move 3 2, move 3 2",
            },
        ]
    )
    monkeypatch.setattr(kifu_verify, "verify_turn", lambda *_a, **_k: next(answers))
    kifu_verify.verify_match(match, reg)
    first, second = match["decisions"]
    assert first["ownChosen"] == "move 1 1, move 1 1"
    assert first["foeChosen"] == "move 1 1, move 1 1"
    assert second["ownChosen"] == "move 3 2, move 3 2"


def test_the_target_is_read_from_the_next_board(reg) -> None:  # noqa: ANN001
    pos = _pos(reg)
    foe = _pick(reg, pos, 1, {0: ("protect", None), 1: ("knockoff", 2)})
    resolved = {}
    for target in (1, 2):
        own = _pick(reg, pos, 0, {0: ("dragonclaw", target), 1: ("knockoff", target)})
        res = engine.turn(reg, pos, [own, foe], kifu_verify.DEFAULT_VERIFY_BUDGET, full=True)
        branch = max(res.outcomes, key=lambda b: b.probability)
        decisions = [
            {"position": pos.to_json(), "timeline": _timeline(pos)},
            {"position": branch.position.to_json()},
        ]
        got = kifu_verify.verify_turn(reg, decisions, 0, is_ots=True)
        assert got["status"] == "exact", got
        resolved[target] = got["ownChoice"]
        assert got["ownChoice"] == own.to_choice()
        assert got["foeChoice"] == foe.to_choice()
    assert resolved[1] != resolved[2]
