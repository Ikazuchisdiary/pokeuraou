"""Phase E-3a: the port's wire contract.

* a process is asked its `protocolVersion` when it starts, and one older than
  `engine_client.PROTOCOL_VERSION` is refused (with a fake binary as the positive control
  that the harness itself accepts a current one);
* every error reply carries one envelope, `{"err": {"class", "msg", ...}}`, and
  `engine_client.raise_for_reply` raises each class as its own exception; since protocol 3
  the legacy top-level keys (`fault`, `refused`, `error`, ...) are no longer beside it;
* a refusal's reason travels in the `EngineRefused` it raises: the node keeps no `refusal`,
  so two threads sharing one node never read each other's reason.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import pytest

from pokeuraou import engine, engine_client, engine_lp
from pokeuraou.action_filter import narrow
from pokeuraou.chance import ChanceConfig
from pokeuraou.cli import _modal, build_beliefs
from pokeuraou.damage import register_mega_stones
from pokeuraou.engine_client import (
    EngineError,
    EngineFault,
    EngineInvalid,
    EngineProtocolError,
    EngineRefused,
    EngineTooBig,
    EngineUnavailable,
    raise_for_reply,
    refusal_of,
)
from pokeuraou.inference import ServerOutOfMemory
from pokeuraou.position import Position, validate_position
from pokeuraou.setup import load_scenario, with_spreads

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "scenario-turn5.json"


# -- `raise_for_reply`: one exception per class, without a process.


def _err(cls: str, msg: str = "why", **extra: object) -> dict:
    return {"err": {"class": cls, "msg": msg, **extra}}


def test_a_reply_without_an_envelope_raises_nothing() -> None:
    raise_for_reply({"payoffs": [[0.5]], "refused": [[0, 1, "a cell"]]})
    raise_for_reply({"kind": "handshake", "protocolVersion": 3})
    assert refusal_of({"payoffs": []}) is None


def test_protocol() -> None:
    with pytest.raises(EngineProtocolError, match="refused the request: bad line") as caught:
        raise_for_reply(_err("protocol", "bad line"))
    assert isinstance(caught.value, RuntimeError)  # what the readers caught before
    # An unknown kind stops at once: a restart is the same binary.
    with pytest.raises(EngineUnavailable, match="predates it"):
        raise_for_reply(_err("protocol", "unknown request kind", unknownKind=True))


def test_refused_with_a_reason() -> None:
    with pytest.raises(EngineRefused, match="`turn`: ability: iceface") as caught:
        raise_for_reply(_err("refused", "ability: iceface"), "turn")
    assert caught.value.reason == "ability: iceface" and caught.value.cells == []
    assert caught.value.err["class"] == "refused"
    # The same class the production roads raise and the tests import from `engine`.
    assert engine.EngineRefused is EngineRefused


def test_refused_cell_by_cell() -> None:
    cells = [[0, 1, "ability: iceface"], [2, 0, "move: transform"]]
    with pytest.raises(EngineRefused) as caught:
        raise_for_reply(_err("refused", "the port refused 2 cell(s)", cells=cells), "beliefNode")
    assert caught.value.cells == [(0, 1, "ability: iceface"), (2, 0, "move: transform")]
    # A batch's refused item is handed back, not raised.
    got = refusal_of(_err("refused", "ability: iceface"), "turn")
    assert isinstance(got, EngineRefused) and got.reason == "ability: iceface"


def test_fault() -> None:
    with pytest.raises(EngineFault, match="could not answer `deepenRun`: no tree") as caught:
        raise_for_reply(_err("fault", "no tree"), "deepenRun")
    assert caught.value.where == "deepenRun" and caught.value.why == "no tree"
    assert engine_lp.EngineFault is EngineFault
    # Any class but a refusal is raised by `refusal_of` too.
    with pytest.raises(EngineFault):
        refusal_of(_err("fault"))


def test_server_with_and_without_oom() -> None:
    with pytest.raises(ServerOutOfMemory, match=r"12 GB.*cuda full"):
        raise_for_reply(_err("server", "cuda full", oom=True, capGb=12.0), "rootMenus")
    with pytest.raises(RuntimeError, match="rootMenus: inference failed: broken pipe") as caught:
        raise_for_reply(_err("server", "broken pipe"), "rootMenus")
    assert not isinstance(caught.value, ServerOutOfMemory)


def test_too_big() -> None:
    with pytest.raises(EngineTooBig, match="past the cap") as caught:
        raise_for_reply(_err("tooBig", "past the cap"), "smStart")
    # engine_deepen's contract was an EngineFault, rootmenus' a RuntimeError: it is both.
    assert isinstance(caught.value, EngineFault) and isinstance(caught.value, RuntimeError)


def test_invalid_and_an_unknown_class() -> None:
    with pytest.raises(EngineInvalid, match="a bad view") as caught:
        raise_for_reply(_err("invalid", "a bad view"), "rootMenus")
    assert isinstance(caught.value, ValueError) and isinstance(caught.value, EngineError)
    with pytest.raises(EngineProtocolError, match="unknown error class 'odd'"):
        raise_for_reply(_err("odd"))
    with pytest.raises(EngineProtocolError, match="malformed envelope"):
        raise_for_reply({"err": "not an object"})


# -- The handshake.


@pytest.fixture()
def bridged(monkeypatch: pytest.MonkeyPatch):
    if not engine_client.binary_path().exists():
        pytest.fail(f"no Rust binary at {engine_client.binary_path()}; `cargo build --release`")
    monkeypatch.setenv(engine_client.ENV_ENABLE, "1")
    engine_client.reset()
    yield
    engine_client.reset()


def _node(limit: int = 3):
    scenario = load_scenario(EXAMPLE)
    reg = scenario.reg
    register_mega_stones(reg)
    beliefs = build_beliefs(scenario)
    pos = with_spreads(scenario, {key: _modal(b) for key, b in beliefs.items()})
    assert not validate_position(pos, reg.meta.active_per_side)
    row = narrow(reg, pos, 0, limit=limit).actions
    col = narrow(reg, pos, 1, limit=limit).actions
    return reg, pos, row, col


def test_the_binary_answers_the_protocol_version(bridged: None) -> None:
    reg, *_ = _node()
    node = engine_client.require_node(reg)
    assert node.protocol_version == engine_client.PROTOCOL_VERSION == 3
    reply = node._exchange({"kind": "handshake"})  # noqa: SLF001
    assert reply == {"kind": "handshake", "protocolVersion": 3}


#: A stand-in binary: answers its first line with `REPLY`, then waits for stdin to close.
FAKE = """
import sys
sys.stdin.buffer.readline()
sys.stdout.buffer.write(REPLY + b"\\n")
sys.stdout.buffer.flush()
sys.stdin.buffer.read()
"""


def _fake_binary(monkeypatch: pytest.MonkeyPatch, reply: bytes) -> None:
    real = subprocess.Popen

    def popen(args, **kwargs):  # noqa: ANN001, ANN003, ANN202
        return real([sys.executable, "-c", f"REPLY = {reply!r}\n{FAKE}"], **kwargs)

    monkeypatch.setattr(engine_client.subprocess, "Popen", popen)


def test_a_current_fake_binary_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    """The positive control for the refusals below: the stand-in harness itself passes."""
    reg, *_ = _node()
    _fake_binary(monkeypatch, b'{"kind": "handshake", "protocolVersion": 3}')
    node = engine_client.RustNode(reg)
    try:
        assert node.protocol_version == 3
    finally:
        node.close()


@pytest.mark.parametrize(
    "reply",
    [
        # A binary from before the handshake: it answers an unknown kind.
        b'{"error": "unknown request kind \\"handshake\\"", "unknownKind": true}',
        b'{"kind": "handshake", "protocolVersion": 1}',
        # Phase E-3a: the envelope, but the legacy keys still beside it.
        b'{"kind": "handshake", "protocolVersion": 2}',
        b"not json",
    ],
)
def test_an_older_binary_is_refused(monkeypatch: pytest.MonkeyPatch, reply: bytes) -> None:
    reg, *_ = _node()
    _fake_binary(monkeypatch, reply)
    with pytest.raises(EngineUnavailable, match=r"this source needs 3 or later.*rebuild it"):
        engine_client.RustNode(reg)


def test_a_crashing_binary_reports_stderr_and_cleans_up(monkeypatch: pytest.MonkeyPatch) -> None:
    reg, *_ = _node()
    real = subprocess.Popen
    spawned: list[int] = []

    def popen(args, **kwargs):  # noqa: ANN001, ANN003, ANN202
        proc = real(
            [sys.executable, "-c", "import sys; sys.stderr.write('missing dll\\n'); sys.exit(1)"],
            **kwargs,
        )
        spawned.append(proc.pid)
        return proc

    monkeypatch.setattr(engine_client.subprocess, "Popen", popen)
    with pytest.raises(EngineUnavailable, match="missing dll") as caught:
        engine_client.RustNode(reg)
    assert "rebuild it" not in str(caught.value)
    assert spawned and spawned[0] not in engine_client.PORT_PIDS


def test_a_handshake_timeout_raises_unavailable_and_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reg, *_ = _node()
    real = subprocess.Popen
    spawned: list[int] = []

    def popen(args, **kwargs):  # noqa: ANN001, ANN003, ANN202
        proc = real([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        spawned.append(proc.pid)
        return proc

    monkeypatch.setattr(engine_client.subprocess, "Popen", popen)
    monkeypatch.setattr(engine_client, "NODE_TIMEOUT", 0.2)
    with pytest.raises(EngineUnavailable, match="stopped during handshake"):
        engine_client.RustNode(reg)
    assert spawned and spawned[0] not in engine_client.PORT_PIDS


# -- The envelope over the real wire.


def test_error_replies_carry_the_envelope(bridged: None) -> None:
    reg, *_ = _node()
    node = engine_client.require_node(reg)
    # fault: protocol 3 carries the envelope alone, no legacy `fault` beside it.
    reply = node._exchange({"kind": "deepenRun"})  # noqa: SLF001
    assert reply == {"err": {"class": "fault", "msg": "deepenRun without an id"}}, reply
    with pytest.raises(EngineFault, match="`deepenRun`: deepenRun without an id"):
        raise_for_reply(reply, "deepenRun")
    # protocol: raised by every crossing.
    with pytest.raises(EngineProtocolError, match="without a list of requests"):
        node._exchange({"kind": "many"})  # noqa: SLF001
    with pytest.raises(EngineUnavailable, match="does not know this request"):
        node._exchange({"kind": "noSuchKind"})  # noqa: SLF001


#: The top-level keys an error reply carried before protocol 3.
LEGACY_KEYS = ("error", "refused", "fault", "serverError", "tooBig", "invalid", "unknownKind",
               "oom", "capGb", "broken")


def test_wire_replies_carry_no_legacy_error_keys(bridged: None) -> None:
    reg, pos, row, col = _node()
    node = engine_client.require_node(reg)
    actions = [[engine_client.dump_action(a) for a in side.slots] for side in (row[0], col[0])]
    budget = engine_client.dump_budget(ChanceConfig.matrix())
    resolve = {"kind": "resolve", "actions": actions, "budget": budget}
    # The control: the same turn without Ice Face is answered, with no envelope.
    answered = node._exchange({**resolve, "position": pos.to_json()})  # noqa: SLF001
    assert "err" not in answered and answered["branches"], answered
    # refused: the reason rides in the envelope alone.
    refused = node._exchange({**resolve, "position": _iceface(pos).to_json()})  # noqa: SLF001
    assert refused["err"]["class"] == "refused" and "iceface" in refused["err"]["msg"], refused
    assert not set(LEGACY_KEYS) & set(refused), refused
    # A batch's items are each a reply of their own, envelope included.
    turn = {**resolve, "kind": "turn", "full": True, "select": None}
    many = node._exchange({"kind": "many", "requests": [  # noqa: SLF001
        {**turn, "position": pos.to_json()}, {**turn, "position": _iceface(pos).to_json()}]})
    first, second = many["answers"]
    assert "err" not in first, first
    assert second["err"]["class"] == "refused" and not set(LEGACY_KEYS) & set(second), second


def test_a_bad_cts_likelihood_request_is_invalid(bridged: None) -> None:
    """`ctsLikelihood`'s bad inputs are `invalid` (a `ValueError`), not a protocol error."""
    from pokeuraou import cts_likelihood

    reg, pos, *_ = _node()
    node = engine_client.require_node(reg)
    reply = node.cts_likelihood({"kind": "ctsLikelihood", "position": pos.to_json(),
                                 "candidates": [], "speed": [], "damage": []})
    assert reply == {"err": {"class": "invalid", "msg": "`ctsLikelihood` needs `unknown`: [side, party]"}}
    with pytest.raises(EngineInvalid, match="needs `unknown`") as caught:
        raise_for_reply(reply, "ctsLikelihood")
    assert isinstance(caught.value, ValueError)
    # The reader raises it rather than reading a reply without rows (a KeyError before).
    import types

    seen = cts_likelihood.SpeedObservation(turn=1, species="x", unknown=(1, 0), first=(0, 0),
                                           second=(1, 0), first_move=None, second_move=None,
                                           position=pos.to_json())
    fake = types.SimpleNamespace(cts_likelihood=lambda _request: reply)
    with pytest.raises(EngineInvalid, match="needs `unknown`"):
        cts_likelihood.score(reg, [seen], [types.SimpleNamespace(request=dict)], node=fake)


def _iceface(pos: Position) -> Position:
    out = Position.from_json(pos.to_json())
    mine = out.sides[0].active_pokemon()[0]
    assert mine is not None
    mine.ability = "iceface"
    return out


def _other_format(pos: Position) -> Position:
    out = Position.from_json(pos.to_json())
    out.format = "gen9notthisone"
    return out


def test_a_refusal_raises_with_its_reason_and_leaves_nothing_on_the_node(bridged: None) -> None:
    reg, pos, row, col = _node()
    node = engine_client.require_node(reg)
    actions = [row[0], col[0]]
    budget = ChanceConfig.matrix()
    # The control: the same turn without Ice Face is answered.
    assert node.resolve(pos, actions, budget).branches
    with pytest.raises(EngineRefused, match="iceface") as caught:
        node.resolve(_iceface(pos), actions, budget)
    assert "iceface" in caught.value.reason and caught.value.err["class"] == "refused"
    with pytest.raises(EngineRefused, match="iceface"):
        node.turn(_iceface(pos), actions, budget, full=True)
    with pytest.raises(EngineRefused, match="iceface"):
        engine.turn(reg, _iceface(pos), actions, budget, full=True)
    assert not hasattr(node, "refusal")
    assert not hasattr(engine_client.RustNode, "refusal")
    # A batch hands each refusal back in its place, the answered ones beside it.
    got = node.turn_many([(pos, actions), (_iceface(pos), actions)], budget, full=True)
    assert not isinstance(got[0], EngineRefused) and got[0].outcomes
    assert isinstance(got[1], EngineRefused) and "iceface" in got[1].reason


def test_two_threads_never_read_each_others_refusal(bridged: None) -> None:
    """One node shared by two threads (the HTTP server's case), each asking a turn the port
    refuses for its own reason: every refusal a thread sees is its own."""
    reg, pos, row, col = _node()
    node = engine_client.require_node(reg)
    actions = [row[0], col[0]]
    budget = ChanceConfig.matrix()
    asks = {"iceface": _iceface(pos), "another regulation": _other_format(pos)}
    # The control: the two reasons differ, so a crossed one would show.
    for word, asked in asks.items():
        with pytest.raises(EngineRefused, match=word):
            node.resolve(asked, actions, budget)
    rounds = 40
    seen: dict[str, list[str]] = {word: [] for word in asks}
    errors: list[BaseException] = []
    start = threading.Barrier(len(asks))

    def run(word: str, asked: Position) -> None:
        try:
            start.wait()
            for _ in range(rounds):
                try:
                    node.resolve(asked, actions, budget)
                except EngineRefused as refused:
                    seen[word].append(refused.reason)
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)

    threads = [threading.Thread(target=run, args=item) for item in asks.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not errors, errors
    for word, reasons in seen.items():
        assert len(reasons) == rounds, (word, len(reasons))
        assert all(word in reason for reason in reasons), (word, set(reasons))
