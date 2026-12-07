"""A screen for a game against a person (IKA-332): the agent's answer as it forms, the
board, and the person's input, in a browser.

**Three hops, three forms.**

1. Engine to host, inside one process: a callback with Python objects (`deepen.Step`, read
   by `progress.Reader` into a `progress.Snapshot` of numpy arrays). Nothing serialised.
2. Host to screen: WebSocket binary frames (`Wire`). A step -- up to ten a second, the
   big stream -- is a fixed layout of little-endian numbers: counts, the value, and per
   action a string id, its probability (f64, so the last one equals the recorded policy
   bit for bit) and its loss (f32), the opponent's per completion, and the principal
   variation as a pre-order list. Every string (an action's label, a bench, a branch's
   text) goes once, in a strings frame, the first time it is used, and is an id after. An
   action's label is an id into a second table, of labels (IKA-345): each label's parts,
   one per active slot with the slot's number, so the page never splits a text.
   The events that come once a turn or less (the board, the sheets, the person's prompt,
   the turn's result, the end) are small JSON texts in an event frame: they are read once
   by the page, not streamed, and JSON keeps them readable.
3. The record (``--live-out``): the same frames, each with its length and the seconds
   since the start (`FileSink`), so a game can be shown again (`replay`) or read back in
   Python (`read_record`, `Decoder`).

**The server** is the standard library only: `http.server` serves the page
(`web/live.html`) and upgrades ``/ws`` to a WebSocket (RFC 6455, the part a browser uses:
unfragmented frames, text and binary, ping and close). A page that connects late is sent
the game so far: every event, and the steps of the decision in progress plus the last
step of each earlier one. The page sends the person's answers as text frames
(``{"line": "..."}``) and `WebPerson` hands them to the game.
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import html
import json
import queue
import re
import secrets
import socket
import struct
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np

from .actions import SideAction
from .humanplay import MovePlan, Person, parse_choice, parse_selection
from .priors import SampledSet
from .progress import SLOT_SEPARATOR, PvBranch, PvNode, PvPair, Snapshot, label_parts

# ----------------------------------------------------------------------------- the wire

#: Frame types (the first byte of every frame).
STRINGS = 1
EVENT = 2
STEP = 3
#: The analysis mode's status (IKA-337): the elapsed time, the steps, the lines at the depth
#: guard, the tree's size and the memory against its limits, a few times a second.
STATUS = 4
#: New labels (IKA-345): the first id and the count, then each label's parts -- a count,
#: and per part `_PART`: the active slot (i8, -1: none), the text, the move, the target's
#: side (i8, -1: none), name and sprite id (NONE: none), and flags (1 Mega Evolves, 2 a
#: switch: the target is the Pokemon coming in).
LABELS = 5
_PART = struct.Struct("<bIIbIIB")

#: No string (a field's empty slot, a change without a new status).
NONE = 0xFFFFFFFF
#: A cause (`progress.Cause`): plain, head, body, title.
_CAUSE = struct.Struct("<BIII")
#: A change (`progress.Change`): name, sprite, HP before and after (%), flags (1 came in,
#: 2 fainted), status (or NONE).
_CHANGE = struct.Struct("<IIBBBI")
#: A node's active (`progress.NodeMon`): name, sprite, HP %, flags (1 fainted, 2 came in,
#: 4 empty slot).
_FIELD = struct.Struct("<IIBB")
#: A branch's flags: 1 ended, 2 has a node, 4 the node read further than sent, and 8
#: (IKA-356) a branch of a record upgraded from before IKA-345 (`upgrade_record`): its text
#: (``what``) only -- no draws, no changes, no field.
BRANCH_TEXT_ONLY = 8

#: A step's kind, by index on the wire; ``grow`` (the root widened mid-read, IKA-354) last
#: so the older indices stay.
KINDS = ("start", "refine", "refused", "widen", "done", "grow")
READS = ("leaf", "deep", "refused")

#: The step frame's fixed head, after the type byte (see `Wire.step`).
_HEAD = struct.Struct("<BHIIIfIfIIIIIIHHddffHHH")

#: The status frame after the type byte (see `Wire.status`): state, flags, elapsed seconds,
#: steps, lines at the guard, nodes, guard, depth, threads, then the memory (GB; NaN when
#: unknown): resident, its limit, host free, its floor, card used, card total, its limit.
_STATUS = struct.Struct("<BBdIIIHHHfffffff")
STATUS_FIELDS = (
    "state", "flags", "elapsed", "steps", "guardLines", "nodes", "guard", "depth", "threads",
    "rss", "rssLimit", "free", "freeFloor", "gpu", "gpuTotal", "gpuLimit",
)


def _plain(value: Any) -> Any:  # noqa: ANN401
    """An event's payload as JSON-ready values (actions by their choice strings)."""
    if isinstance(value, SideAction):
        return value.to_choice()
    if isinstance(value, MovePlan):
        return value.to_json()
    if isinstance(value, np.ndarray):
        return [float(x) for x in value]
    if isinstance(value, np.floating | np.integer):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if hasattr(value, "to_json"):
        return value.to_json()
    return value


class Wire:
    """Packs a game's events and snapshots into frames, keeping the table of strings sent."""

    def __init__(self) -> None:
        self.ids: dict[str, int] = {}
        self._new: list[str] = []
        self.label_ids: dict[tuple[Any, ...], int] = {}
        self._new_labels: list[tuple[bytes, ...]] = []

    def label(self, text: str) -> int:
        """A label's id in the table of labels (its parts' strings interned first)."""
        parts = label_parts(text)
        got = self.label_ids.get(parts)
        if got is None:
            got = len(self.label_ids)
            self.label_ids[parts] = got
            self._new_labels.append(tuple(
                _PART.pack(
                    max(-1, min(p.slot, 127)), self.intern(p.text), self.intern(p.verb),
                    p.target_side, self.intern(p.target_name) if p.target_side >= 0 else NONE,
                    self.intern(p.target_sprite) if p.target_side >= 0 else NONE,
                    (1 if p.mega else 0) | (2 if p.switch_in else 0),
                )
                for p in parts
            ))
        return got

    def _labels(self) -> list[bytes]:
        if not self._new_labels:
            return []
        first = len(self.label_ids) - len(self._new_labels)
        out = [struct.pack("<BIH", LABELS, first, len(self._new_labels))]
        for parts in self._new_labels:
            out.append(struct.pack("<B", len(parts)))
            out.extend(parts)
        self._new_labels = []
        return [b"".join(out)]

    def intern(self, text: str) -> int:
        got = self.ids.get(text)
        if got is None:
            got = len(self.ids)
            self.ids[text] = got
            self._new.append(text)
        return got

    def _strings(self) -> list[bytes]:
        if not self._new:
            return []
        first = len(self.ids) - len(self._new)
        parts = [struct.pack("<BIH", STRINGS, first, len(self._new))]
        for text in self._new:
            raw = text.encode("utf-8")
            parts.append(struct.pack("<H", len(raw)) + raw)
        self._new = []
        return [b"".join(parts)]

    def event(self, kind: str, payload: Any) -> list[bytes]:  # noqa: ANN401
        body = json.dumps({"type": kind, **_plain(payload)}, ensure_ascii=False)
        return [bytes([EVENT]) + body.encode("utf-8")]

    @staticmethod
    def status(
        *, state: int, elapsed: float, steps: int, guard_lines: int, nodes: int, guard: int,
        depth: int, threads: int, rss: float, free: float, gpu: float, gpu_total: float,
        rss_limit: float, free_floor: float, gpu_limit: float, warn: bool = False,
    ) -> bytes:
        """The analysis mode's status frame (`_STATUS`); ``warn``: a reading is near a limit."""
        return bytes([STATUS]) + _STATUS.pack(
            state, 1 if warn else 0, elapsed, steps, guard_lines, nodes, min(guard, 0xFFFF),
            min(depth, 0xFFFF), min(threads, 0xFFFF), rss, rss_limit, free, free_floor, gpu,
            gpu_total, gpu_limit,
        )

    def step(self, snap: Snapshot) -> list[bytes]:
        """A snapshot's frames: new strings first, then the step."""
        ours = np.array([self.label(t) for t in snap.our_labels], dtype="<u4")
        theirs = np.array([self.label(t) for t in snap.their_labels], dtype="<u4")
        parts = [
            bytes([STEP]),
            _HEAD.pack(
                KINDS.index(snap.kind), min(snap.depth, 0xFFFF), snap.decision, snap.turn,
                snap.step, snap.ms, snap.budget, snap.spent, snap.cells, snap.fills,
                snap.refines, snap.expanded, snap.refused, snap.probed,
                min(snap.widened, 0xFFFF), min(snap.swapped, 0xFFFF), snap.value0, snap.value,
                snap.read, snap.gap, len(ours), len(theirs), len(snap.classes),
            ),
            ours.tobytes(),
            np.asarray(snap.our_p, dtype="<f8").tobytes(),
            np.asarray(snap.our_loss, dtype="<f4").tobytes(),
            theirs.tobytes(),
            np.asarray(snap.their_p, dtype="<f4").tobytes(),
            np.asarray(snap.their_loss, dtype="<f4").tobytes(),
        ]
        for view in snap.classes:
            parts.append(struct.pack(
                "<ffII", view.weight, view.value, self.intern(SLOT_SEPARATOR.join(view.bench)),
                self.intern(SLOT_SEPARATOR.join(view.bench_ids)),
            ))
            parts.append(np.asarray(view.p, dtype="<f4").tobytes())
        self._pairs(snap.pv, parts)
        frame = b"".join(parts)
        labels = self._labels()
        return [*self._strings(), *labels, frame]

    def _pairs(self, pairs: Sequence[PvPair], parts: list[bytes]) -> None:
        parts.append(struct.pack("<B", len(pairs)))
        for pair in pairs:
            parts.append(struct.pack(
                "<IIhBffB", self.label(pair.ours), self.label(pair.theirs), pair.klass,
                READS.index(pair.read), pair.p, pair.value, len(pair.branches),
            ))
            for branch in pair.branches:
                self._branch(branch, parts)

    def _branch(self, branch: PvBranch, parts: list[bytes]) -> None:
        node = branch.node
        flags = (1 if branch.ended else 0) | (2 if node is not None else 0) | (
            4 if node is not None and node.more else 0
        )
        parts.append(struct.pack(
            "<ffIB", branch.weight, branch.value, self.intern(branch.what), flags
        ))
        parts.append(struct.pack("<B", len(branch.causes)))
        for cause in branch.causes:
            parts.append(_CAUSE.pack(
                1 if cause.plain else 0, self.intern(cause.head), self.intern(cause.body),
                self.intern(cause.title),
            ))
        for side in branch.changes:
            parts.append(struct.pack("<B", len(side)))
            for c in side:
                parts.append(_CHANGE.pack(
                    self.intern(c.name), self.intern(c.sprite), _pct(c.hp_from), _pct(c.hp_to),
                    (1 if c.entered else 0) | (2 if c.fainted else 0),
                    self.intern(c.status) if c.status else NONE,
                ))
        if node is not None:
            parts.append(struct.pack("<f", node.value))
            for side in node.field:
                parts.append(struct.pack("<B", len(side)))
                for mon in side:
                    if mon is None:
                        parts.append(_FIELD.pack(NONE, NONE, 0, 4))
                    else:
                        parts.append(_FIELD.pack(
                            self.intern(mon.name), self.intern(mon.sprite), _pct(mon.percent),
                            (1 if mon.fainted else 0) | (2 if mon.new else 0),
                        ))
            parts.append(struct.pack("<B", len(node.ours)))
            for label, p in node.ours:
                parts.append(struct.pack("<If", self.label(label), p))
            parts.append(struct.pack("<B", len(node.theirs)))
            for label, p in node.theirs:
                parts.append(struct.pack("<If", self.label(label), p))
            self._pairs(node.pairs, parts)


def _pct(value: int) -> int:
    return max(0, min(int(value), 255))


class Decoder:
    """Reads frames back (the page's reader, in Python): for tests and analysis."""

    def __init__(self) -> None:
        self.strings: list[str] = []
        #: The table of labels: each a list of [slot, text].
        self.labels: list[list[list[Any]]] = []

    def label(self, lid: int) -> str:
        """A label's text (its parts joined, as `progress.Label` writes it)."""
        return SLOT_SEPARATOR.join(part[1] for part in self.labels[lid])

    def feed(self, frame: bytes) -> dict[str, Any] | None:
        kind = frame[0]
        if kind == LABELS:
            first, count = struct.unpack_from("<IH", frame, 1)
            if first != len(self.labels):
                raise ValueError(f"labels from {first}, table has {len(self.labels)}")
            at = 7
            for _ in range(count):
                (n,) = struct.unpack_from("<B", frame, at)
                at += 1
                parts = []
                for _ in range(n):
                    slot, text, verb, tside, tname, tsprite, flags = _PART.unpack_from(frame, at)
                    at += _PART.size
                    s = self.strings
                    parts.append([slot, s[text], s[verb], tside,
                                  "" if tname == NONE else s[tname],
                                  "" if tsprite == NONE else s[tsprite], bool(flags & 1),
                                  bool(flags & 2)])
                self.labels.append(parts)
            return None
        if kind == STRINGS:
            first, count = struct.unpack_from("<IH", frame, 1)
            if first != len(self.strings):
                raise ValueError(f"strings from {first}, table has {len(self.strings)}")
            at = 7
            for _ in range(count):
                (size,) = struct.unpack_from("<H", frame, at)
                at += 2
                self.strings.append(frame[at:at + size].decode("utf-8"))
                at += size
            return None
        if kind == EVENT:
            return json.loads(frame[1:].decode("utf-8"))
        if kind == STEP:
            return self._step(frame)
        if kind == STATUS:
            return {"type": "status", **dict(zip(STATUS_FIELDS, _STATUS.unpack_from(frame, 1), strict=True))}
        raise ValueError(f"unknown frame type {kind}")

    def _step(self, frame: bytes) -> dict[str, Any]:
        head = _HEAD.unpack_from(frame, 1)
        (kind, depth, decision, turn, step, ms, budget, spent, cells, fills, refines,
         expanded, refused, probed, widened, swapped, value0, value, read, gap, n_ours,
         n_theirs, n_classes) = head
        at = 1 + _HEAD.size

        def take(dtype: str, count: int) -> np.ndarray:
            nonlocal at
            size = np.dtype(dtype).itemsize * count
            got = np.frombuffer(frame, dtype=dtype, count=count, offset=at)
            at += size
            return got

        s = self.strings
        our_ids = take("<u4", n_ours)
        ours = [self.label(i) for i in our_ids]
        our_p = take("<f8", n_ours)
        our_loss = take("<f4", n_ours)
        their_ids = take("<u4", n_theirs)
        theirs = [self.label(i) for i in their_ids]
        their_p = take("<f4", n_theirs)
        their_loss = take("<f4", n_theirs)
        classes = []
        for _ in range(n_classes):
            weight, cvalue, bench, ids = struct.unpack_from("<ffII", frame, at)
            at += 16
            classes.append({"weight": weight, "value": cvalue,
                            "bench": [b for b in s[bench].split(SLOT_SEPARATOR) if b],
                            "benchIds": [b for b in s[ids].split(SLOT_SEPARATOR) if b],
                            "p": take("<f4", n_theirs).tolist()})

        def pairs() -> list[dict[str, Any]]:
            nonlocal at
            (count,) = struct.unpack_from("<B", frame, at)
            at += 1
            out = []
            for _ in range(count):
                o, t, klass, rd, p, v, nb = struct.unpack_from("<IIhBffB", frame, at)
                at += struct.calcsize("<IIhBffB")
                out.append({"ours": self.label(o), "theirs": self.label(t),
                            "oursParts": self.labels[o], "theirsParts": self.labels[t],
                            "class": klass, "read": READS[rd],
                            "p": p, "value": v, "branches": [branch() for _ in range(nb)]})
            return out

        def top() -> list[tuple[str, float]]:
            nonlocal at
            (count,) = struct.unpack_from("<B", frame, at)
            at += 1
            out = []
            for _ in range(count):
                i, p = struct.unpack_from("<If", frame, at)
                at += 8
                out.append((self.label(i), p))
            return out

        def branch() -> dict[str, Any]:
            nonlocal at
            w, v, what, flags = struct.unpack_from("<ffIB", frame, at)
            at += struct.calcsize("<ffIB")
            got: dict[str, Any] = {"weight": w, "value": v, "what": s[what],
                                   "ended": bool(flags & 1), "more": bool(flags & 4),
                                   "textOnly": bool(flags & BRANCH_TEXT_ONLY)}
            (nc,) = struct.unpack_from("<B", frame, at)
            at += 1
            causes = []
            for _ in range(nc):
                plain, head, body, title = _CAUSE.unpack_from(frame, at)
                at += _CAUSE.size
                causes.append({"plain": bool(plain), "head": s[head], "body": s[body],
                               "title": s[title]})
            got["causes"] = causes
            changes = []
            for _side in range(2):
                (n,) = struct.unpack_from("<B", frame, at)
                at += 1
                row = []
                for _ in range(n):
                    name, sprite, a, b, cf, status = _CHANGE.unpack_from(frame, at)
                    at += _CHANGE.size
                    row.append({"name": s[name], "sprite": s[sprite], "from": a, "to": b,
                                "entered": bool(cf & 1), "fainted": bool(cf & 2),
                                "status": "" if status == NONE else s[status]})
                changes.append(row)
            got["changes"] = changes
            if flags & 2:
                (nv,) = struct.unpack_from("<f", frame, at)
                at += 4
                field = []
                for _side in range(2):
                    (n,) = struct.unpack_from("<B", frame, at)
                    at += 1
                    row = []
                    for _ in range(n):
                        name, sprite, pct, ff = _FIELD.unpack_from(frame, at)
                        at += _FIELD.size
                        row.append(None if ff & 4 else {
                            "name": s[name], "sprite": s[sprite], "percent": pct,
                            "fainted": bool(ff & 1), "new": bool(ff & 2)})
                    field.append(row)
                got["node"] = {"value": nv, "field": field, "ours": top(), "theirs": top(),
                               "pairs": pairs()}
            return got

        pv = pairs()
        if at != len(frame):
            raise ValueError(f"step frame has {len(frame) - at} bytes left over")
        return {
            "type": "step", "kind": KINDS[kind], "depth": depth, "decision": decision,
            "turn": turn, "step": step, "ms": ms, "budget": budget, "spent": spent,
            "cells": cells, "fills": fills, "refines": refines, "expanded": expanded,
            "refused": refused, "probed": probed, "widened": widened, "swapped": swapped,
            "value0": value0, "value": value, "read": read, "gap": gap,
            "ours": ours, "ourP": our_p.tolist(), "ourLoss": our_loss.tolist(),
            "theirs": theirs, "theirP": their_p.tolist(), "theirLoss": their_loss.tolist(),
            "oursParts": [self.labels[i] for i in our_ids],
            "theirsParts": [self.labels[i] for i in their_ids],
            "classes": classes, "pv": pv,
        }


# ----------------------------------------------------------------------------- the record


class FileSink:
    """The frames to a file: per frame ``<u32 length><f64 seconds since the start>`` and the
    frame. Written as they come, so a game stopped halfway is still a record."""

    def __init__(self, path: Path, clock: Callable[[], float] = time.perf_counter) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = path.open("wb")
        self.clock = clock
        self.started = clock()

    def __call__(self, frame: bytes) -> None:
        self.handle.write(struct.pack("<Id", len(frame), self.clock() - self.started) + frame)
        self.handle.flush()

    def close(self) -> None:
        self.handle.close()


def read_record(path: Path) -> Iterator[tuple[float, bytes]]:
    """A `FileSink` file's frames, with their seconds."""
    data = path.read_bytes()
    at = 0
    while at < len(data):
        size, seconds = struct.unpack_from("<Id", data, at)
        at += 12
        yield seconds, data[at:at + size]
        at += size


class _Upgrade:
    """Reads a record kept before IKA-345 into today's frames (`upgrade_record`).

    Before IKA-345 a step named an action by a string id (the label's whole text) and a
    chance branch had only its text (``what``); the table of labels, the draws (causes), the
    changes and the node's field did not exist. The upgrade keeps one table of strings of its
    own (the old strings in their order, plus each label's parts where they are new), so
    every string id in a step is mapped; each old label becomes a label of its parts split at
    `SLOT_SEPARATOR` (two parts are active slots 0 and 1; otherwise no slot, so no icon), a
    part's move its text and no target; each branch gets no causes, no changes and an empty
    field, and the flag `BRANCH_TEXT_ONLY` so that the page shows its text instead."""

    def __init__(self) -> None:
        self.strings: list[str] = []
        self.ids: dict[str, int] = {}
        self.old: list[int] = []  # an old string id -> ours
        self._new: list[str] = []
        self.labels: dict[int, int] = {}  # an old string id (a label's text) -> a label id
        self._new_labels: list[bytes] = []

    def intern(self, text: str) -> int:
        got = self.ids.get(text)
        if got is None:
            got = len(self.strings)
            self.strings.append(text)
            self.ids[text] = got
            self._new.append(text)
        return got

    def old_strings(self, frame: bytes) -> list[bytes]:
        first, count = struct.unpack_from("<IH", frame, 1)
        if first != len(self.old):
            raise ValueError(f"strings from {first}, the old table has {len(self.old)}")
        at = 7
        for _ in range(count):
            (size,) = struct.unpack_from("<H", frame, at)
            at += 2
            self.old.append(self.intern(frame[at:at + size].decode("utf-8")))
            at += size
        return self._flush_strings()

    def _flush_strings(self) -> list[bytes]:
        if not self._new:
            return []
        first = len(self.strings) - len(self._new)
        parts = [struct.pack("<BIH", STRINGS, first, len(self._new))]
        for text in self._new:
            raw = text.encode("utf-8")
            parts.append(struct.pack("<H", len(raw)) + raw)
        self._new = []
        return [b"".join(parts)]

    def label(self, sid: int) -> int:
        got = self.labels.get(sid)
        if got is None:
            got = len(self.labels)
            self.labels[sid] = got
            texts = [t for t in self.strings[self.old[sid]].split(SLOT_SEPARATOR) if t] or [""]
            slots = [0, 1] if len(texts) == 2 else [-1] * len(texts)
            self._new_labels.append(struct.pack("<B", len(texts)) + b"".join(
                _PART.pack(slot, self.intern(t), self.intern(t), -1, NONE, NONE, 0)
                for slot, t in zip(slots, texts, strict=True)
            ))
        return got

    def step(self, frame: bytes) -> list[bytes]:
        out = [bytes([STEP]), frame[1:1 + _HEAD.size]]
        head = _HEAD.unpack_from(frame, 1)
        n_ours, n_theirs, n_classes = head[-3:]
        at = 1 + _HEAD.size

        def copy(size: int) -> None:
            nonlocal at
            out.append(frame[at:at + size])
            at += size

        def unpack(fmt: str) -> tuple[Any, ...]:
            nonlocal at
            got = struct.unpack_from(fmt, frame, at)
            at += struct.calcsize(fmt)
            return got

        def labels(count: int) -> None:
            nonlocal at
            ids = np.frombuffer(frame, dtype="<u4", count=count, offset=at)
            out.append(np.array([self.label(int(i)) for i in ids], dtype="<u4").tobytes())
            at += 4 * count

        def pairs() -> None:
            (count,) = unpack("<B")
            out.append(struct.pack("<B", count))
            for _ in range(count):
                o, t, klass, rd, p, v, nb = unpack("<IIhBffB")
                out.append(struct.pack("<IIhBffB", self.label(o), self.label(t), klass, rd, p, v, nb))
                for _ in range(nb):
                    branch()

        def top() -> None:
            (count,) = unpack("<B")
            out.append(struct.pack("<B", count))
            for _ in range(count):
                sid, p = unpack("<If")
                out.append(struct.pack("<If", self.label(sid), p))

        def branch() -> None:
            w, v, what, flags = unpack("<ffIB")
            out.append(struct.pack("<ffIB", w, v, self.old[what], flags | BRANCH_TEXT_ONLY))
            out.append(b"\x00\x00\x00")  # no causes; no changes on either side
            if flags & 2:
                (value,) = unpack("<f")
                out.append(struct.pack("<f", value) + b"\x00\x00")  # the field: none a side
                top()
                top()
                pairs()

        labels(n_ours)
        copy(8 * n_ours + 4 * n_ours)
        labels(n_theirs)
        copy(4 * n_theirs + 4 * n_theirs)
        for _ in range(n_classes):
            weight, value, bench, ids = unpack("<ffII")
            out.append(struct.pack("<ffII", weight, value, self.old[bench], self.old[ids]))
            copy(4 * n_theirs)
        pairs()
        if at != len(frame):
            raise ValueError(f"old step frame has {len(frame) - at} bytes left over")
        frames = self._flush_strings()
        if self._new_labels:
            first = len(self.labels) - len(self._new_labels)
            frames.append(struct.pack("<BIH", LABELS, first, len(self._new_labels))
                          + b"".join(self._new_labels))
            self._new_labels = []
        return [*frames, b"".join(out)]


def upgrade_record(frames: Sequence[tuple[float, bytes]]) -> tuple[list[tuple[float, bytes]], int]:
    """A record's frames in today's form, and how many steps were upgraded (0: it already
    was). A record is from before IKA-345 when a step comes before any table of labels (today's
    `Wire` sends a step's labels before the step)."""
    frames = list(frames)
    kinds = [frame[0] for _seconds, frame in frames]
    if STEP not in kinds or (LABELS in kinds and kinds.index(LABELS) < kinds.index(STEP)):
        return frames, 0
    up = _Upgrade()
    out: list[tuple[float, bytes]] = []
    steps = 0
    for seconds, frame in frames:
        if frame[0] == STRINGS:
            out.extend((seconds, f) for f in up.old_strings(frame))
        elif frame[0] == STEP:
            out.extend((seconds, f) for f in up.step(frame))
            steps += 1
        else:
            out.append((seconds, frame))
    return out, steps


# ----------------------------------------------------------------------------- the websocket

_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


def ws_accept(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key + _GUID).encode("ascii")).digest()).decode("ascii")


def ws_frame(payload: bytes, opcode: int = 2, *, mask: bytes | None = None) -> bytes:
    """One unfragmented frame (a server's unmasked; a client's with ``mask``)."""
    size = len(payload)
    head = bytearray([0x80 | opcode])
    bit = 0x80 if mask is not None else 0
    if size < 126:
        head.append(bit | size)
    elif size < 1 << 16:
        head.append(bit | 126)
        head += struct.pack(">H", size)
    else:
        head.append(bit | 127)
        head += struct.pack(">Q", size)
    if mask is None:
        return bytes(head) + payload
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return bytes(head) + mask + masked


def _read_exact(sock: socket.socket, size: int) -> bytes:
    chunks = []
    while size:
        got = sock.recv(size)
        if not got:
            raise ConnectionError("the socket closed")
        chunks.append(got)
        size -= len(got)
    return b"".join(chunks)


def ws_read(sock: socket.socket) -> tuple[int, bytes]:
    """One frame: (opcode, payload), unmasked. Fragments are not expected."""
    b0, b1 = _read_exact(sock, 2)
    opcode = b0 & 0x0F
    size = b1 & 0x7F
    if size == 126:
        (size,) = struct.unpack(">H", _read_exact(sock, 2))
    elif size == 127:
        (size,) = struct.unpack(">Q", _read_exact(sock, 8))
    mask = _read_exact(sock, 4) if b1 & 0x80 else None
    payload = _read_exact(sock, size)
    if mask is not None:
        payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return opcode, payload


def ws_connect(host: str, port: int, path: str = "/ws", timeout: float = 30.0) -> socket.socket:
    """A client's socket after the handshake (tests and scripted persons)."""
    sock = socket.create_connection((host, port), timeout=timeout)
    key = base64.b64encode(b"pokeuraou-ika332").decode("ascii")
    sock.sendall(
        (f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nUpgrade: websocket\r\n"
         f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n")
        .encode("ascii")
    )
    head = b""
    while b"\r\n\r\n" not in head:
        got = sock.recv(1)
        if not got:
            raise ConnectionError("no handshake")
        head += got
    if b" 101 " not in head.split(b"\r\n", 1)[0] or ws_accept(key).encode() not in head:
        raise ConnectionError(f"bad handshake: {head!r}")
    return sock


def ws_send_text(sock: socket.socket, text: str) -> None:
    sock.sendall(ws_frame(text.encode("utf-8"), 1, mask=b"\x11\x22\x33\x44"))


#: The page's images by default (the user's decision of 9/26): Showdown's sprite server,
#: asked by the browser that opens the page. Nothing is downloaded into the repository or
#: data/. ``{id}`` is Showdown's sprite id (`humanplay.sprite_id`).
SPRITE_URL = "https://play.pokemonshowdown.com/sprites/gen5/{id}.png"

#: The page's files: the structure, the look (CSS variables and layout), the data half
#: (socket, frames, strings -- no drawing) and the drawing half. A designed page replaces
#: the look and the drawing and keeps the data half.
WEB = Path(__file__).resolve().parent / "web"
PAGE = WEB / "live.html"
FILES = {
    "/": ("live.html", "text/html; charset=utf-8"),
    "/live.html": ("live.html", "text/html; charset=utf-8"),
    "/live.css": ("live.css", "text/css; charset=utf-8"),
    "/live-data.js": ("live-data.js", "text/javascript; charset=utf-8"),
    "/choice.js": ("choice.js", "text/javascript; charset=utf-8"),
    "/live-view.js": ("live-view.js", "text/javascript; charset=utf-8"),
    # The kifu viewer (every pokeuraou-match-v2 match: its curve, turns and CTS belief).
    "/matches": ("matches.html", "text/html; charset=utf-8"),
    "/matches.html": ("matches.html", "text/html; charset=utf-8"),
    "/matches.css": ("matches.css", "text/css; charset=utf-8"),
    "/matches.js": ("matches.js", "text/javascript; charset=utf-8"),
}


#: Events of which a page connecting late is sent only the newest (IKA-356): the analysis
#: mode's catalogue is sent again after each read, with the reads.
LATEST_ONLY = frozenset({"catalogue"})

#: The header that carries `LiveServer.api_token` on every ``/api/*`` request (IKA-479). A
#: custom header also makes a browser ask first (CORS preflight), so a page on another
#: origin cannot send it unless that origin is allowed.
TOKEN_HEADER = "X-Pokeuraou-Token"
#: The largest ``/api/*`` POST body read (64 MB: a frame is a few MB; a long video is
#: imported from a file under ``data/`` instead).
MAX_BODY = 64 * 2**20
#: The content types a binary ``/api/*`` POST may declare (`LiveServer.binary_paths`).
_BINARY_TYPES = ("image/", "video/")


class LiveServer:
    """The page, the socket, and the game's frames for every page connected.

    `listener` is what `humanplay.play` is handed: it packs each event (`Wire`), keeps it
    for pages that connect later, sends it to the ones connected, and to ``sink`` (a
    `FileSink`) if there is one. `inbox` holds what the pages send (the person's answers).
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 0,
        *,
        sink: Callable[[bytes], None] | None = None,
        web: Path = WEB,
        sprite_url: str | None = None,
        on_command: Callable[[dict[str, Any]], None] | None = None,
        on_http: Callable[[str, str, bytes], tuple[int, dict[str, Any]] | None] | None = None,
        keep_steps: int | None = None,
        links: dict[str, str] | None = None,
        api_token: str | None = None,
        allow_origins: Sequence[str] = (),
        binary_paths: Sequence[str] = (),
        max_body: int = MAX_BODY,
        say: Callable[[str], None] | None = None,
    ) -> None:
        self.wire = Wire()
        #: Called (on the socket's thread) with each ``{"cmd": ...}`` a page sends: the
        #: analysis mode's requests (IKA-337). None: such messages are dropped.
        self.on_command = on_command
        #: Optional JSON HTTP handler ``(method, path, body) -> (status, payload) | None``
        #: for external bridges such as pokemon_cam live push (IKA-479). ``path`` is the
        #: request's whole path, query included, for every method. None: no ``/api/*``.
        #: A ``ValueError`` / ``TypeError`` / ``KeyError`` it raises answers 400, anything
        #: else 500; both are said (``say``).
        self.on_http = on_http
        #: The secret every ``/api/*`` request carries in `TOKEN_HEADER`: ``api_token``, or
        #: a random one made here when ``on_http`` is given (shown at start-up, so the
        #: capture tool can be set to it). None when there is no ``/api/*``.
        self.api_token = (api_token or secrets.token_urlsafe(24)) if on_http is not None else None
        #: The origins a browser page may call ``/api/*`` from (CORS); none by default, so
        #: no web page can, whatever its origin.
        self.allow_origins = frozenset(allow_origins)
        #: The ``/api/*`` paths whose POST body is an image or a video (``image/*``,
        #: ``video/*``, ``application/octet-stream``); every other POST is JSON
        #: (``application/json``, an object).
        self.binary_paths = frozenset(binary_paths)
        #: The largest POST body read; a longer one is refused with 413, unread.
        self.max_body = int(max_body)
        self.say = say or (lambda _text: None)
        #: At most this many steps of the decision in progress are kept for a page that
        #: connects late (every other one is dropped past it); None keeps them all. A read
        #: with no budget sends steps for as long as it runs.
        self.keep_steps = keep_steps
        #: The last status frame, for a page that connects late.
        self._status: bytes | None = None
        self.sink = sink
        self.web = web
        #: Where the page takes its images (``{id}`` is Showdown's sprite id), written into
        #: the page's ``sprite-url`` meta. None keeps the page's (`SPRITE_URL`, Showdown's
        #: server: the browser asks it, nothing is stored); "" is no images, name cards.
        self.sprite_url = sprite_url
        #: The other page's address (IKA-349), written into the page's meta: ``game-url`` on
        #: the analysis page, ``analysis-url`` on the game page. Absent: the page guesses the
        #: launcher's ports on the same host.
        self.links = dict(links or {})
        self.inbox: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self.clients: list[tuple[socket.socket, threading.Lock]] = []
        #: What a page connecting now is sent first: strings, events, the steps kept.
        self.history: list[bytes] = []
        #: Where in `history` the event of each `LATEST_ONLY` kind is.
        self._latest: dict[str, int] = {}
        self._current: list[bytes] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # noqa: ANN401
                del args

            def _send_cors(self) -> None:
                # Only an origin named with `allow_origins` is told it may read the answer.
                origin = self.headers.get("Origin")
                if origin is None or origin not in server.allow_origins:
                    return
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers", f"Content-Type, X-Capture-Time, {TOKEN_HEADER}"
                )

            def _send_json(self, status: int, payload: dict[str, Any]) -> None:
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self._send_cors()
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)

            def _refuse(self, status: int, error: str) -> None:
                # The body (if any) is left unread: the connection is not reused.
                self.close_connection = True
                self._send_json(status, {"ok": False, "error": error})

            def _api(self, method: str) -> bool:
                """Answers an ``/api/*`` request; False when it is not one (or there is no
                ``on_http``), for the caller's own answer."""
                path = self.path.split("?", 1)[0]
                if server.on_http is None or not path.startswith("/api/"):
                    return False
                sent = self.headers.get(TOKEN_HEADER) or ""
                if server.api_token is None or not hmac.compare_digest(
                    sent.encode("utf-8"), server.api_token.encode("utf-8")
                ):
                    self._refuse(403, f"{TOKEN_HEADER} が合いません")
                    return True
                body = b""
                if method == "POST":
                    kind = (self.headers.get("Content-Type") or "").split(";", 1)[0]
                    kind = kind.strip().lower()
                    binary = path in server.binary_paths
                    if binary:
                        fits = kind.startswith(_BINARY_TYPES) or kind == "application/octet-stream"
                    else:
                        fits = kind == "application/json"
                    if not fits:
                        want = "image/*・video/*・application/octet-stream" if binary else (
                            "application/json")
                        self._refuse(415, f"Content-Type は {want} にしてください")
                        return True
                    length = (self.headers.get("Content-Length") or "0").strip()
                    if not length.isdigit():
                        self._refuse(400, "Content-Length が数ではありません")
                        return True
                    size = int(length)
                    if size > server.max_body:
                        self._refuse(413, f"本文が {server.max_body} バイトを超えています")
                        return True
                    body = self.rfile.read(size) if size > 0 else b""
                    if not binary:
                        try:
                            parsed = json.loads(body.decode("utf-8")) if body else {}
                        except (UnicodeDecodeError, ValueError) as problem:
                            self._send_json(400, {"ok": False, "error": f"JSON が読めません: {problem}"})
                            return True
                        if not isinstance(parsed, dict):
                            self._send_json(
                                400, {"ok": False, "error": "JSON のオブジェクトを送ってください"}
                            )
                            return True
                try:
                    handled = server.on_http(method, self.path, body)
                except (ValueError, TypeError, KeyError) as problem:
                    server.say(f"http {method} {path}: 400 {type(problem).__name__}: {problem}")
                    self._send_json(400, {"ok": False, "error": f"{type(problem).__name__}: {problem}"})
                    return True
                except Exception as problem:  # noqa: BLE001 - the answer says it, the log too
                    server.say(f"http {method} {path}: 500 {type(problem).__name__}: {problem}")
                    self._send_json(500, {"ok": False, "error": f"{type(problem).__name__}: {problem}"})
                    return True
                if handled is None:
                    self._send_json(404, {"ok": False, "error": "その API はありません"})
                else:
                    self._send_json(handled[0], handled[1])
                return True

            def do_OPTIONS(self) -> None:  # noqa: N802
                origin = self.headers.get("Origin")
                if server.on_http is None or origin is None or origin not in server.allow_origins:
                    self.send_error(403)
                    return
                self.send_response(204)
                self._send_cors()
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_DELETE(self) -> None:  # noqa: N802
                if not self._api("DELETE"):
                    self.send_error(404)

            def do_POST(self) -> None:  # noqa: N802
                if not self._api("POST"):
                    self.send_error(404)

            def do_GET(self) -> None:  # noqa: N802
                if self.path.startswith("/ws"):
                    server._serve_socket(self)
                    return
                if self._api("GET"):
                    return
                path = self.path.split("?", 1)[0]
                found = FILES.get(path)
                if found is not None:
                    body = (server.web / found[0]).read_bytes()
                    if found[0] == "live.html" and server.links:
                        extra = "".join(
                            f'<meta name="{html.escape(k)}" content="{html.escape(v)}">'
                            for k, v in server.links.items()
                        ).encode("utf-8")
                        body = body.replace(b"</head>", extra + b"\n</head>", 1)
                    if found[0].endswith(".html") and server.sprite_url is not None:
                        body = re.sub(
                            rb'<meta name="sprite-url" content="[^"]*">',
                            lambda _m: b'<meta name="sprite-url" content="'
                            + html.escape(server.sprite_url).encode("utf-8") + b'">',
                            body,
                        )
                    self.send_response(200)
                    self.send_header("Content-Type", found[1])
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_error(404)

        self.httpd = ThreadingHTTPServer((host, port), Handler)
        self.httpd.daemon_threads = True
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    @property
    def address(self) -> tuple[str, int]:
        host, port = self.httpd.server_address[:2]
        return str(host), int(port)

    def _own_origin(self, origin: str) -> bool:
        """Whether ``origin`` is this server's own page (by its host or a loopback name)."""
        from urllib.parse import urlsplit

        try:
            parts = urlsplit(origin)
            port = parts.port
        except ValueError:
            return False
        host, own_port = self.address
        names = {str(host), "localhost", "127.0.0.1", "::1"}
        return parts.scheme == "http" and parts.hostname in names and port == own_port

    @property
    def url(self) -> str:
        host, port = self.address
        return f"http://{host}:{port}/"

    def start(self) -> LiveServer:
        self.thread.start()
        return self

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        with self.lock:
            for sock, _ in self.clients:
                with contextlib.suppress(OSError):
                    sock.close()
            self.clients = []

    # -- the game's side
    def listener(self, kind: str, payload: Any) -> None:  # noqa: ANN401
        if kind == "step":
            frames = self.wire.step(payload)
            self._send(frames, keep="step", done=payload.kind == "done")
            return
        frames = self.wire.event(kind, payload)
        self._send(frames, keep="latest" if kind in LATEST_ONLY else "event", kind=kind)

    def _send(self, frames: list[bytes], *, keep: str, done: bool = False, kind: str = "") -> None:
        with self.lock:
            for frame in frames:
                if keep == "latest":
                    # One of its kind is kept, where the first one was: a page connecting
                    # late reads the newest (the catalogue with the reads so far, IKA-356).
                    at = self._latest.get(kind)
                    if at is None:
                        self._latest[kind] = len(self.history)
                        self.history.append(frame)
                    else:
                        self.history[at] = frame
                elif frame[0] in (STRINGS, LABELS) or keep == "event":
                    self.history.append(frame)
                elif done:
                    # The decision's last step stays; the ones before it are dropped.
                    self._current = []
                    self.history.append(frame)
                else:
                    self._current.append(frame)
                    if self.keep_steps is not None and len(self._current) > self.keep_steps:
                        self._current = self._current[::2]
                if self.sink is not None:
                    self.sink(frame)
            clients = list(self.clients)
        for sock, lock in clients:
            try:
                with lock:
                    for frame in frames:
                        sock.sendall(ws_frame(frame))
            except OSError:
                self._drop(sock)

    def status(self, frame: bytes) -> None:
        """A status frame to the pages (and the sink); only the last one is kept."""
        with self.lock:
            self._status = frame
            if self.sink is not None:
                self.sink(frame)
            clients = list(self.clients)
        for sock, lock in clients:
            try:
                with lock:
                    sock.sendall(ws_frame(frame))
            except OSError:
                self._drop(sock)

    def begin_run(self) -> None:
        """A new read begins: the steps and the status of the last one are not sent again."""
        with self.lock:
            self._current = []
            self._status = None

    def _drop(self, sock: socket.socket) -> None:
        with self.lock:
            self.clients = [(s, lk) for s, lk in self.clients if s is not sock]

    # -- a page's side
    def _serve_socket(self, handler: BaseHTTPRequestHandler) -> None:
        key = handler.headers.get("Sec-WebSocket-Key")
        if not key or "websocket" not in handler.headers.get("Upgrade", "").lower():
            handler.send_error(400, "a websocket is asked for with Upgrade")
            return
        # A page of another site must not drive the service (quit, analyze) or read it.
        origin = handler.headers.get("Origin")
        if origin is not None and not self._own_origin(origin) and origin not in self.allow_origins:
            handler.send_error(403, "this origin may not open the socket")
            return
        handler.send_response(101, "Switching Protocols")
        handler.send_header("Upgrade", "websocket")
        handler.send_header("Connection", "Upgrade")
        handler.send_header("Sec-WebSocket-Accept", ws_accept(key))
        handler.end_headers()
        handler.wfile.flush()
        sock = handler.connection
        lock = threading.Lock()
        with self.lock:
            # The game so far, before anything new: the history and the steps in progress,
            # under the same lock the sender holds, so nothing is missed or sent twice.
            with lock:
                for frame in [*self.history, *self._current,
                              *([self._status] if self._status is not None else [])]:
                    sock.sendall(ws_frame(frame))
            self.clients.append((sock, lock))
        try:
            while True:
                opcode, payload = ws_read(sock)
                if opcode == 8:
                    with lock:
                        sock.sendall(ws_frame(payload[:2], 8))
                    break
                if opcode == 9:
                    with lock:
                        sock.sendall(ws_frame(payload, 10))
                    continue
                if opcode == 1:
                    try:
                        message = json.loads(payload.decode("utf-8"))
                    except ValueError:
                        continue
                    line = message.get("line") if isinstance(message, dict) else None
                    if isinstance(line, str):
                        self.inbox.put(line)
                    elif (
                        isinstance(message, dict) and isinstance(message.get("cmd"), str)
                        and self.on_command is not None
                    ):
                        self.on_command(message)
        except (ConnectionError, OSError):
            pass
        finally:
            self._drop(sock)
            handler.close_connection = True


# ----------------------------------------------------------------------------- the person


class WebPerson(Person):
    """The person at the page: each question waits for a line from the page (`LiveServer.inbox`),
    read as a script line would be; a line that does not parse is said back and asked again."""

    kind = "web"

    def __init__(self, server: LiveServer, *, timeout: float | None = None) -> None:
        self.server = server
        self.timeout = timeout

    def _line(self) -> str:
        try:
            return self.server.inbox.get(timeout=self.timeout)
        except queue.Empty:
            raise TimeoutError("no answer from the page") from None

    def select(self, six: Sequence[SampledSet], size: int, text: str) -> tuple[int, ...]:  # noqa: ARG002
        while True:
            line = self._line()
            try:
                return parse_selection(line, len(six), size)
            except ValueError as problem:
                self.server.listener("error", {"message": str(problem)})

    def choose(self, kind: str, legal: Sequence[SideAction], text: str) -> SideAction:  # noqa: ARG002
        while True:
            line = self._line()
            try:
                return parse_choice(line.lstrip("#"), legal)
            except ValueError as problem:
                self.server.listener("error", {"message": str(problem)})


@dataclass
class Replay:
    """A recorded game's frames sent again to the pages, at ``speed`` times the pace they
    were written (0: all at once)."""

    server: LiveServer
    frames: list[tuple[float, bytes]]
    speed: float = 1.0

    def run(self) -> None:
        started = time.perf_counter()
        for seconds, frame in self.frames:
            if self.speed > 0:
                wait = seconds / self.speed - (time.perf_counter() - started)
                if wait > 0:
                    time.sleep(wait)
            if frame[0] == STRINGS:
                self.server._send([frame], keep="event")
            elif frame[0] == STEP:
                kind = frame[1]
                self.server._send([frame], keep="step", done=KINDS[kind] == "done")
            elif frame[0] == STATUS:
                self.server.status(frame)
            else:
                self.server._send([frame], keep="event")


__all__ = [
    "EVENT",
    "FILES",
    "PAGE",
    "WEB",
    "STATUS",
    "STEP",
    "SPRITE_URL",
    "LABELS",
    "STRINGS",
    "Decoder",
    "FileSink",
    "LiveServer",
    "PvNode",
    "Replay",
    "WebPerson",
    "Wire",
    "read_record",
    "upgrade_record",
    "ws_connect",
    "ws_read",
    "ws_send_text",
]
