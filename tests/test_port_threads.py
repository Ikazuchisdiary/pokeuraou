"""The port answers a node the same at any cell-thread count (IKA-32).

`node --threads N` resolves a node's cells on N threads and gathers them back in the order
they were asked for; everything after the gathering -- a leaf the node already has, the
encoding, the header -- stays on one thread. So the answer is the same bytes at 1 and at N,
which is what keeps a game played on N threads the game played on one.

Each request below is sent to a 1-thread and a 4-thread process as the same line, and the
two answers are compared as bytes: the header less the child's own clocks, and the arrays
behind it. The 4-thread process is then asked how much of the work ran off the thread that
reads requests (`parallel`): an agreement where the threads never ran would be no check.
The control build (`--features ika32-control`) gathers in finishing order and fails here.
"""

from __future__ import annotations

import json
import os
from typing import Any

import pytest

from pokeuraou import engine_client
from pokeuraou.chance import ChanceConfig

from .test_rust_node import _node, _with_parting_shot

#: The child's own clocks and cache counters: how long this answer took (and per-thread
#: `bindCache` hits/misses, IKA-429), which depend on thread count rather than the answer bytes.
#: `bindUs` (IKA-429) is the part of `encodeUs` the bind columns took, so it is a clock too.
CLOCKS = ("resolveUs", "encodeUs", "bindUs", "foldUs", "parseUs", "headerUs")


@pytest.fixture()
def processes():
    if not engine_client.binary_path().exists():
        pytest.fail(f"no Rust binary at {engine_client.binary_path()}; `cargo build --release`")
    reg, pos, row, col = _node(limit=10)
    # A Parting Shot that goes first pauses the turn for a replacement, so the pool's
    # resuming (`resume_all`) is on the road too, not only plain cells.
    pos.sides[0].active_pokemon()[1].boosts["spe"] = 6
    row = _with_parting_shot(reg, pos, row)
    one = engine_client.RustNode(reg, threads=1)
    many = engine_client.RustNode(reg, threads=4)
    yield reg, pos, row, col, one, many
    one.close()
    many.close()


def _ask(node: engine_client.RustNode, request: dict[str, Any]) -> tuple[dict[str, Any], bytes, list[int]]:
    """One line out; the header back with the clocks/cache counters taken off, the body, and raw bindCache."""
    process = node._process
    process.stdin.write(json.dumps(request).encode("utf-8") + b"\n")
    process.stdin.flush()
    header = json.loads(process.stdout.readline().decode("utf-8"))
    body = b""
    if header.get("via") == "pipe":
        body = process.stdout.read(int(header["bytes"]))
    for key in CLOCKS:
        header.pop(key, None)
    # IKA-429: `bindCache` is the reading thread's encoder hits/misses. Both `many` (stage 2)
    # and a single node encoded on the pool (`encode::encode_on`) run leaf encoding on pool
    # threads' own encoders, so the cache counter depends on thread count while the encoded
    # arrays behind the header (compared as bytes) stay identical.
    raw_bind_cache = list(header.pop("bindCache", [0, 0]))
    for nested in header.get("nodes", []):
        for key in CLOCKS:
            nested.pop(key, None)
        nested.pop("bindCache", None)
    return header, body, raw_bind_cache


def _node_request(pos: Any, row: list, col: list, **extra: Any) -> dict[str, Any]:
    return {
        "position": pos.to_json(),
        "ours": [[engine_client.dump_action(a) for a in side.slots] for side in row],
        "theirs": [[engine_client.dump_action(a) for a in side.slots] for side in col],
        "budget": engine_client.dump_budget(ChanceConfig.matrix()),
        "objectives": ["hp-share", "faints"],
        **extra,
    }


def test_the_answers_are_the_same_bytes_at_one_and_at_four_threads(processes) -> None:
    reg, pos, row, col, one, many = processes
    cells = [[i, j] for i in range(len(row)) for j in range(len(col)) if (i * 7 + j) % 3]
    requests = [
        _node_request(pos, row, col),
        _node_request(pos, row, col, encode=True),
        _node_request(pos, row, col, encode=True, cells=cells),
        {
            "kind": "many",
            "requests": [
                {
                    "kind": "turn",
                    "position": pos.to_json(),
                    "actions": [
                        [engine_client.dump_action(a) for a in row[i].slots],
                        [engine_client.dump_action(a) for a in col[j].slots],
                    ],
                    "budget": engine_client.dump_budget(ChanceConfig.matrix()),
                    "full": True,
                    "select": None,
                    "events": False,
                }
                for i in range(len(row))
                for j in range(0, len(col), 3)
            ]
            + [
                {
                    "kind": "score",
                    "position": pos.to_json(),
                    "side": side,
                    "candidates": [
                        [engine_client.dump_action(a) for a in c.slots] for c in (row, col)[side]
                    ],
                }
                for side in (0, 1)
            ],
        },
    ]
    folded = 0
    looked_up = 0
    for request in requests:
        alone, alone_body, alone_bind = _ask(one, request)
        spread, spread_body, _ = _ask(many, request)
        assert "err" not in alone, alone
        assert spread == alone, f"{request.get('kind', 'fill')}: the headers differ"
        assert spread_body == alone_body, f"{request.get('kind', 'fill')}: the arrays differ"
        folded += len(alone.get("folded", []))
        looked_up += sum(alone_bind)
    assert folded, "no cell paused: the pool's resuming was never compared"
    # Positive control: the 1-thread run exercised its bind cache while encoding leaves, so
    # the byte-identical encoded arrays above really exercised the bind path.
    assert looked_up > 0, "the bind cache was never asked on the 1-thread run"

    counted = many.parallel()
    assert counted["threads"] == 4
    assert counted["maps"] >= len(requests)
    assert counted["offMain"] > 0, "no cell ran on a worker thread"
    alone = one.parallel()
    assert alone["threads"] == 1 and alone["maps"] == 0, alone


def test_the_thread_count_reaches_the_process(monkeypatch: pytest.MonkeyPatch) -> None:
    """`set_port_threads` and the environment both reach the child, and a count set here
    wins over the environment's (it is passed as `--threads`)."""
    if not engine_client.binary_path().exists():
        pytest.fail(f"no Rust binary at {engine_client.binary_path()}; `cargo build --release`")
    reg, *_ = _node(limit=2)
    monkeypatch.setenv(engine_client.ENV_THREADS, "3")
    engine_client.reset()
    try:
        from_env = engine_client.RustNode(reg)
        assert from_env.parallel()["threads"] == 3
        from_env.close()
        engine_client.set_port_threads(2)
        assert engine_client.port_threads() == 2
        set_here = engine_client.RustNode(reg)
        assert set_here.parallel()["threads"] == 2
        set_here.close()
    finally:
        engine_client.set_port_threads(None)
        engine_client.reset()
        os.environ.pop(engine_client.ENV_THREADS, None)
    with pytest.raises(ValueError):
        engine_client.set_port_threads(0)
