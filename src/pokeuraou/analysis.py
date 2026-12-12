"""The analysis mode (検討モード, IKA-337 stage 1): pick a position and read it with no
budget, deepening until the person stops it.

A move decision of a recorded game -- a game against a person (`tools/play_human.py`), a
board game or a generated one (`pool_match` / `poolplay` records) -- or the move in hand of
a game still being played (``play_human --current-out``) is read from one side's view: its
bench belief (the other side's completions of its unseen bench, weighted by the selection
solve as `humanplay` weighs them), its menus at a fixed width, and then the best-first
deepening in the port (`engine_deepen`, IKA-464) with the root's swap oracle, as IKA-307
recommends for a long read: width first, the rest to deepening with the oracle. The
deepening is anytime, so the answer after every step is an answer, and the screen of
IKA-332 shows it as it forms.

**No budget.** The deepening is handed a `deepen.EndlessBudget` that reads the wall clock
until a `threading.Event` is set: the read stops at the end of its slice of wall time
(`engine_deepen.SLICE_MS`, a quarter second). The
event is set by the page's Stop button, by ``max_seconds``, by ``max_steps`` (a slice is
then one step, and the read stops after that many steps -- the same position, settings and
step count give the same answer, bit for bit, whatever the machine and its load or the
number of threads), by the memory watch, or never; the
deepening also stops on its own when nothing inside the depth guard is worth a step
(``exhausted``). A stop set inside a slice is read at its end, so a read stopped by
``max_seconds`` (or by the page, or the memory watch) may run up to one slice (250 ms) and
one step (a refinement with its children's fills) past the moment the stop was set; IKA-464
measured 0.10 to 0.14 s past a 4-second stop.

**The depth guard.** Long reads meet `deepen.MAX_LEVELS` (IKA-307: 69-86% of the steps of
a 44-second move were decided by it). ``levels`` raises it (a label's ``g<L>``); the lines
that end at the guard with a cell still worth a step are counted as the read goes
(`guard_lines`, the report's ``lines`` guard count) and shown.

**Widening while it reads** (IKA-354). A wider width asked for the position being read
(the page's gear, the same position, side and guard) does not stop the read: the menus at
the new width are built with the read's own ranking and appended to the root, their cells
filled at depth 1 and the root re-solved, the tree already deepened kept (`deepen.Grow`,
`Widen`). A narrower width, or any other change, reads again from the start as before.

**Memory.** A long read grows the tree. `MemoryWatch` reads the host's free memory, this
process's resident memory with its worker processes' and its port processes' (the tree is
the port's, IKA-464), and the card's (``nvidia-smi``),
and stops the read with a reason before a limit (`Limits`).
"""

from __future__ import annotations

import collections
import contextlib
import ctypes
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .actions import SideAction
from .chance import ChanceConfig
from .deepen import ALL_ACTIONS, ENDLESS, MAX_LEVELS, EndlessBudget, Step
from .equilibrium import EquilibriumError
from .hidden import DEFAULT_BENCH_DROP, completions, seen_slots
from .humanplay import (
    BELIEF_EPSILON,
    PLAY_DISCOUNT,
    board_view,
    open_spreads,
    sheet_view,
    solve_entry,
    solve_move,
)
from .names import Localiser
from .notes_ja import notes_ja
from .payoff import HP_SHARE
from .position import Position
from .progress import Reader, Recorder
from .regulation import Regulation
from .selection_cache import BenchPrior, set_from_json
from .selfplay import GameRecord, _believed, _bench_weights, _menus, _set_json
from .teams import Roster

#: IKA-307's allocation: width first -- the widest menu the human form uses, every legal
#: action on most turns -- and the rest to deepening with the root's swap oracle over
#: every legal action (``sall``).
DEFAULT_WIDTH = 64
DEFAULT_ORACLE = ALL_ACTIONS

#: Why a read stopped, as the page says it.
STOPS = {
    "person": "止めました",
    "exhausted": "読み切り（深さの上限の内に深化のステップに値するセルが無い）",
    "steps": "指定の深化のステップ数で止めました",
    "time": "指定の秒で止めました",
    "memory": "メモリの上限の手前で止めました",
    "new": "別の局面に移りました",
    "error": "止まりました（エラー）",
}


# ----------------------------------------------------------------------------- positions


@dataclass
class Point:
    """One move decision of a game: its position (the record's canonical JSON, parsed when
    read) and what each side had shown there (`Decision.shown`: ``seen[i]`` is side i's
    identities its opponent's belief was conditioned on)."""

    decision: int
    turn: int
    position: dict[str, Any]
    seen: tuple[frozenset[str], frozenset[str]]
    #: The record's value at this decision, side 0's (``searchValue``), where it has one.
    value: float | None = None
    #: The actions each side played here (choice strings, side 0's first), where recorded.
    played: tuple[str | None, str | None] = (None, None)

    def pos(self) -> Position:
        return Position.from_json(self.position)


@dataclass
class Game:
    """A recorded game's move decisions, and what reading them from a side needs: the two
    sheets (to complete the unseen bench and to solve the selection that weighs it), the
    leads, whether the record hid the bench."""

    label: str
    points: list[Point]
    teams: tuple[Roster, Roster] | None
    leads: tuple[frozenset[str] | None, frozenset[str] | None] = (None, None)
    #: The side read by default: the person's in a game against a person, else 0.
    side: int = 0
    information: str = "hidden-bench"
    note: str = ""
    #: The record's ``gameIndex`` (play_human's game index), where it has one: the game page's
    #: links name the game by it (IKA-356).
    index: int | None = None


def _roster(reg: Regulation, data: dict[str, Any]) -> Roster:
    sets = [set_from_json(s) for s in data["sheet"]]
    return Roster(
        id=str(data.get("id", "")), name=str(data.get("name", data.get("id", ""))), reg=reg,
        sets=sets, shown_stats=[None] * len(sets), source={},
    )


def _pool_teams(
    record: dict[str, Any], pools: dict[str, Any]
) -> tuple[tuple[Roster, Roster] | None, str]:
    """The two sheets of a record from its pool: ``teams`` (a game against a person) or
    ``pool.teams`` (board and generation records) name the pool's team ids."""
    from .pool import load_pool

    info = record.get("pool") or {}
    ids = record.get("teams") or info.get("teams")
    pool_id = info.get("id")
    if not ids or not pool_id:
        return None, "記録にチームの id が無いので、裏を全公開として読みます"
    pool = pools.get(pool_id)
    if pool is None:
        try:
            pool = load_pool(pool_id)
        except (FileNotFoundError, OSError, ValueError) as problem:
            return None, f"構築プール {pool_id} が読めない（{problem}）ので、全公開として読みます"
        pools[pool_id] = pool
    note = ""
    if info.get("sha256") and info["sha256"] != pool.sha256:
        note = f"構築プール {pool_id} の sha256 が記録と違います"
    by_id = {t.id: t for t in pool.teams}
    if ids[0] not in by_id or ids[1] not in by_id:
        return None, f"構築プール {pool_id} に {ids} が無いので、全公開として読みます"
    return (by_id[ids[0]], by_id[ids[1]]), note


def _leads(record: dict[str, Any]) -> tuple[frozenset[str] | None, frozenset[str] | None]:
    leads = record.get("leads")
    if not leads or len(leads) != 2:
        return (None, None)
    return (frozenset(leads[0]), frozenset(leads[1]))


def _points(record: dict[str, Any]) -> list[Point]:
    out = []
    for index, decision in enumerate(record.get("decisions", [])):
        if decision.get("kind") != "move":
            continue
        shown = decision.get("shownIdentities") or decision.get("shown") or [[], []]
        value = decision.get("searchValue")
        out.append(Point(
            decision=index, turn=int(decision["turn"]), position=decision["position"],
            seen=(frozenset(shown[0]), frozenset(shown[1])),
            value=None if value is None else float(value),
            played=(decision.get("ownChosen"), decision.get("foeChosen")),
        ))
    return out


def _played(
    reg: Regulation, pos: Position, point: Point, me: int, loc: Any  # noqa: ANN401
) -> list[dict[str, Any]]:
    """The actions the record played at ``point``, the reading side's first (IKA-349): each
    side, its label's text (as the reading labels its menus, so the page finds it there) and
    parts. A side with no recorded action, or one the legal actions do not parse, is left out."""
    from .actions import side_actions
    from .humanplay import parse_choice
    from .progress import action_label, part_json

    out = []
    for side in (me, 1 - me):
        choice = point.played[side]
        if not choice:
            continue
        try:
            action = parse_choice(choice, side_actions(reg, pos, side))
        except (ValueError, KeyError, IndexError):
            continue
        label = action_label(reg, action, pos, side, loc)
        out.append({"side": side, "text": str(label), "parts": [part_json(p) for p in label.rich]})
    return out


def game_from_record(
    record: dict[str, Any],
    index: int,
    pools: dict[str, Any] | None = None,
    *,
    reg: Regulation | None = None,
) -> Game:
    """One record line (`GameRecord.to_json`'s shape) as a `Game`."""
    pools = {} if pools is None else pools
    inline_sheets = record.get("teamSheets")
    if inline_sheets and len(inline_sheets) == 2 and reg is not None:
        teams: tuple[Roster, Roster] | None = (
            _roster(reg, inline_sheets[0]),
            _roster(reg, inline_sheets[1]),
        )
        note = " / ".join(str(n) for n in (record.get("notes") or []) if n)
    else:
        teams, note = _pool_teams(record, pools)
    human = record.get("human")
    side = int(human["side"]) if human else 0
    outcome = record.get("outcome")
    names = [t.name for t in teams] if teams else ["側0", "側1"]
    if record.get("label"):
        you = "勝ち" if outcome is not None and (outcome > 0.5) == (side == 0) else (
            "負け" if outcome is not None else "不明")
        label = f"{record['label']}・{you}・{record.get('turns')} ターン"
    elif human:
        you = "勝ち" if outcome is not None and (outcome > 0.5) == (side == 0) else (
            "負け" if outcome is not None else "打ち切り")
        # Counted from 1, as the game page counts its games (IKA-356).
        number = int(record.get("gameIndex", index)) + 1
        label = f"{number} 局目: あなた（側 {side}）の{you}・{record.get('turns')} ターン"
    else:
        result = "側0 の勝ち" if outcome == 1.0 else "側1 の勝ち" if outcome == 0.0 else "打ち切り"
        label = (
            f"局 {record.get('gameIndex', index)}: {names[0]} 対 {names[1]}・{result}"
            f"・{record.get('turns')} ターン"
        )
    return Game(
        label=label, points=_points(record), teams=teams, leads=_leads(record), side=side,
        information=str(record.get("information", "open")), note=note,
        index=int(record["gameIndex"]) if record.get("gameIndex") is not None else None,
    )


def load_games(
    path: Path,
    *,
    pools: dict[str, Any] | None = None,
    limit: int | None = None,
    reg: Regulation | None = None,
) -> list[Game]:
    """The games of a record file (JSONL or a single pretty-printed match JSON), up to ``limit``.

    The first non-blank line decides: a line that is a JSON object is JSONL, streamed and
    stopped at ``limit``; otherwise the file is one JSON document (a ``pokeuraou-match-v2``
    written with indent), and only then is the whole file read."""
    pools = {} if pools is None else pools
    with path.open("rb") as handle:
        first = b""
        for raw in handle:
            if raw.strip():
                first = raw
                break
    jsonl = False
    if first:
        try:
            jsonl = isinstance(json.loads(first), dict)
        except ValueError:
            jsonl = False
    if first and not jsonl:
        one = json.loads(path.read_bytes())
        if isinstance(one, dict) and "decisions" in one:
            return [game_from_record(one, 0, pools, reg=reg)]
        raise ValueError(f"{path}: neither JSON lines nor one match record")
    games = []
    with path.open("rb") as handle:
        for index, raw in enumerate(handle):
            if limit is not None and len(games) >= limit:
                break
            if not raw.strip():
                continue
            games.append(game_from_record(json.loads(raw), index, pools, reg=reg))
    return games


def point_json(
    reg: Regulation,
    pos: Position,
    side: int,
    seen: Sequence[frozenset[str]],
    leads: Sequence[Sequence[str]] | None,
    teams: tuple[Roster, Roster],
    *,
    label: str,
) -> dict[str, Any]:
    """The move in hand of a game being played, for the analysis mode to read
    (``play_human --current-out``): the position in its canonical JSON, what each side had
    shown, the leads, the two sheets whole (a roster file is not in any pool), the side to
    read (the person's)."""
    return {
        "kind": "analysis-point",
        "label": label,
        "turn": pos.turn,
        "side": side,
        "position": pos.to_json(),
        "shown": [sorted(seen[0]), sorted(seen[1])],
        "leads": [list(x) for x in leads] if leads else None,
        "teams": [
            {"id": t.id, "name": t.name, "sheet": [_set_json(reg, s) for s in t.sets]}
            for t in teams
        ],
        "information": "hidden-bench",
    }


def write_point(path: Path, payload: dict[str, Any]) -> None:
    """Writes a point file whole and then renames it over the old one, so a reader never
    sees half of it. LF, UTF-8 (bytes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fresh = path.with_name(path.name + ".tmp")
    fresh.write_bytes((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
    os.replace(fresh, path)


def load_point(reg: Regulation, path: Path) -> Game:
    """A point file as a one-decision game."""
    data = json.loads(path.read_bytes().decode("utf-8"))
    teams = (_roster(reg, data["teams"][0]), _roster(reg, data["teams"][1]))
    leads = data.get("leads")
    shown = data["shown"]
    point = Point(decision=0, turn=int(data["turn"]), position=data["position"],
                  seen=(frozenset(shown[0]), frozenset(shown[1])))
    return Game(
        label=str(data.get("label", "進行中の局")), points=[point], teams=teams,
        leads=(frozenset(leads[0]), frozenset(leads[1])) if leads else (None, None),
        side=int(data.get("side", 0)), information=str(data.get("information", "hidden-bench")),
    )


# ----------------------------------------------------------------------------- the guard


def guard_lines(root: Any) -> tuple[int, int]:  # noqa: ANN401 - a deepen.Root
    """(lines at the guard, nodes below the root): the deepened lines whose last node sits at
    the read's guard with a cell still worth a step -- what the report's ``lines`` count as
    ``guard`` -- and the tree's size, as the port counted them in its snapshot (0 and 0 at a
    depth-1 answer)."""
    snap = getattr(root, "port", None)
    if not snap:
        return 0, 0
    return int(snap["lines"][2]), int(snap["nodes"])


# ----------------------------------------------------------------------------- memory


@dataclass(frozen=True)
class Limits:
    """Where the memory watch stops a read. ``rss_gb``: this process and its worker
    processes, resident. ``free_gb``: the host's available memory may not fall under it.
    ``gpu_gb``: the card's memory in use (every process on it; the house rule stops at 11
    GB of the 12). 0 turns one off.

    ``hard_free_gb``: the floor under ``free_gb`` that a person's game keeps whatever the
    cause (IKA-355, `Reading.brake`); the analysis mode's watch (`Reading.over`) does not
    read it."""

    rss_gb: float = 10.0
    free_gb: float = 2.0
    gpu_gb: float = 11.0
    #: The share of a limit from which the page warns.
    warn: float = 0.9
    hard_free_gb: float = 0.5


def host_available_gb() -> float | None:
    """The host's available physical memory, or None where it cannot be read."""
    if sys.platform == "win32":
        class _Status(ctypes.Structure):
            _fields_ = [  # noqa: RUF012
                ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                ("total", ctypes.c_ulonglong), ("avail", ctypes.c_ulonglong),
                ("page_total", ctypes.c_ulonglong), ("page_avail", ctypes.c_ulonglong),
                ("virtual_total", ctypes.c_ulonglong), ("virtual_avail", ctypes.c_ulonglong),
                ("extended", ctypes.c_ulonglong),
            ]

        status = _Status()
        status.length = ctypes.sizeof(_Status)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
            return None
        return status.avail / 2**30
    with contextlib.suppress(OSError, ValueError):
        for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024 / 2**30
    return None


def process_rss_gb(pid: int | None = None) -> float | None:
    """A process's resident memory (this one when ``pid`` is None), or None."""
    if sys.platform == "win32":
        class _Counters(ctypes.Structure):
            _fields_ = [  # noqa: RUF012
                ("cb", ctypes.c_ulong), ("faults", ctypes.c_ulong),
                ("peak_ws", ctypes.c_size_t), ("ws", ctypes.c_size_t),
                ("peak_paged", ctypes.c_size_t), ("paged", ctypes.c_size_t),
                ("peak_nonpaged", ctypes.c_size_t), ("nonpaged", ctypes.c_size_t),
                ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t),
            ]

        kernel = ctypes.windll.kernel32  # type: ignore[attr-defined]
        psapi = ctypes.windll.psapi  # type: ignore[attr-defined]
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
        kernel.CloseHandle.argtypes = [ctypes.c_void_p]
        # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ
        handle = (
            kernel.GetCurrentProcess() if pid is None else kernel.OpenProcess(0x1000 | 0x0010, False, pid)
        )
        if not handle:
            return None
        try:
            counters = _Counters()
            counters.cb = ctypes.sizeof(_Counters)
            if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
                return None
            return counters.ws / 2**30
        finally:
            if pid is not None:
                kernel.CloseHandle(handle)
    with contextlib.suppress(OSError, ValueError):
        fields = Path(f"/proc/{pid or 'self'}/statm").read_text(encoding="ascii").split()
        return int(fields[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    return None


def tree_rss_gb() -> float | None:
    """This process's resident memory with its live worker processes' and its port
    processes' (`engine_client.PORT_PIDS`: the port's deepening keeps its tree there, IKA-464)."""
    import multiprocessing

    from . import engine_client

    own = process_rss_gb()
    if own is None:
        return None
    pids = {child.pid for child in multiprocessing.active_children()} | set(engine_client.PORT_PIDS)
    for pid in sorted(p for p in pids if p is not None):
        got = process_rss_gb(pid)
        if got is not None:
            own += got
    return own


def gpu_used_gb() -> tuple[float, float] | None:
    """The card's memory in use and its total (GB, first card), from ``nvidia-smi``, or
    None without one."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
        used, total = (float(x) for x in out.splitlines()[0].split(","))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None
    return used / 1024, total / 1024


@dataclass
class Reading:
    """One look at the memory."""

    rss_gb: float = math.nan
    free_gb: float = math.nan
    gpu_gb: float = math.nan
    gpu_total_gb: float = math.nan

    def over(self, limits: Limits, share: float = 1.0) -> str:
        """The first limit this reading is past (at ``share`` of it), in words, or ""."""
        if limits.rss_gb > 0 and self.rss_gb >= share * limits.rss_gb:
            return f"このプロセスと補助のメモリ {self.rss_gb:.1f} GB（上限 {limits.rss_gb:g} GB）"
        if limits.free_gb > 0 and self.free_gb <= limits.free_gb / share:
            return f"ホストの空きメモリ {self.free_gb:.1f} GB（下限 {limits.free_gb:g} GB）"
        if limits.gpu_gb > 0 and self.gpu_gb >= share * limits.gpu_gb:
            return f"GPU のメモリ {self.gpu_gb:.1f} GB（上限 {limits.gpu_gb:g} GB）"
        return ""

    def brake(self, limits: Limits, base_rss: float, share: float = 1.0) -> tuple[str, str]:
        """A person's game's reading of the limits (IKA-355): what this reading asks of
        the move in hand, and why in words.

        ``("stop", why)``: stop deepening -- this process with its workers past
        ``rss_gb``, the card past ``gpu_gb``, the host's free memory under
        ``hard_free_gb`` whatever the cause, or under ``free_gb`` because this process
        grew: without its growth since ``base_rss`` (the resident memory when the move's
        deepening began) the host would be at the floor or above.
        ``("low", why)``: under ``free_gb``, but other work took the memory (the host
        would be under the floor without this move's growth too) -- read on, say so.
        ``("", "")``: nothing. ``share`` reads each limit at that share, as `over`."""
        if limits.rss_gb > 0 and self.rss_gb >= share * limits.rss_gb:
            return "stop", f"このプロセスと補助のメモリ {self.rss_gb:.1f} GB（上限 {limits.rss_gb:g} GB）"
        if limits.gpu_gb > 0 and self.gpu_gb >= share * limits.gpu_gb:
            return "stop", f"GPU のメモリ {self.gpu_gb:.1f} GB（上限 {limits.gpu_gb:g} GB）"
        if limits.hard_free_gb > 0 and self.free_gb <= limits.hard_free_gb / share:
            return "stop", f"ホストの空きメモリ {self.free_gb:.1f} GB（底 {limits.hard_free_gb:g} GB）"
        if limits.free_gb > 0 and self.free_gb <= limits.free_gb / share:
            grown = self.rss_gb - base_rss
            grown = 0.0 if math.isnan(grown) else max(0.0, grown)
            if self.free_gb + grown >= limits.free_gb / share:
                return "stop", (
                    f"ホストの空きメモリ {self.free_gb:.1f} GB（下限 {limits.free_gb:g} GB）、"
                    f"この手の読みで {grown:.1f} GB 増えた"
                )
            return "low", (
                f"ホストの空きメモリ {self.free_gb:.1f} GB（下限 {limits.free_gb:g} GB）は"
                f"ほかの処理によるもの（この手の読みの増え {grown:.1f} GB）"
            )
        return "", ""


class MemoryWatch:
    """Reads the memory every ``every`` seconds (the card every ``gpu_every``) while a read
    runs, and stops it (``halt("memory", why)``) the first time a reading is past a limit.
    ``tick`` is called after each look (the status frames). ``judge`` reads a reading into
    the reason to stop ("" for none), `Reading.over` by default; a person's game gives its
    own (IKA-355). ``lock`` is held over each look, so a caller can look in between."""

    def __init__(
        self,
        limits: Limits,
        halt: Callable[[str, str], None],
        *,
        every: float = 0.5,
        gpu_every: float = 5.0,
        tick: Callable[[Reading], None] | None = None,
        read_host: Callable[[], float | None] = host_available_gb,
        read_rss: Callable[[], float | None] = tree_rss_gb,
        read_gpu: Callable[[], tuple[float, float] | None] = gpu_used_gb,
        judge: Callable[[Reading], str] | None = None,
    ) -> None:
        self.limits = limits
        self.judge = judge
        self.lock = threading.RLock()
        self.halt = halt
        self.every = every
        self.gpu_every = gpu_every
        self.tick = tick
        self.read_host = read_host
        self.read_rss = read_rss
        self.read_gpu = read_gpu
        self.last = Reading()
        self.peak = Reading(rss_gb=0.0, free_gb=math.inf, gpu_gb=0.0)
        self._gpu_at = -math.inf
        self._done = threading.Event()
        self._thread: threading.Thread | None = None

    def look(self) -> Reading:
        with self.lock:
            return self._look()

    def _look(self) -> Reading:
        now = time.perf_counter()
        reading = Reading(gpu_gb=self.last.gpu_gb, gpu_total_gb=self.last.gpu_total_gb)
        host = self.read_host()
        rss = self.read_rss()
        reading.free_gb = math.nan if host is None else host
        reading.rss_gb = math.nan if rss is None else rss
        if self.limits.gpu_gb > 0 and now - self._gpu_at >= self.gpu_every:
            self._gpu_at = now
            got = self.read_gpu()
            if got is not None:
                reading.gpu_gb, reading.gpu_total_gb = got
        self.last = reading
        if not math.isnan(reading.rss_gb):
            self.peak.rss_gb = max(self.peak.rss_gb, reading.rss_gb)
        if not math.isnan(reading.free_gb):
            self.peak.free_gb = min(self.peak.free_gb, reading.free_gb)
        if not math.isnan(reading.gpu_gb):
            self.peak.gpu_gb = max(self.peak.gpu_gb, reading.gpu_gb)
        why = reading.over(self.limits) if self.judge is None else self.judge(reading)
        if why:
            self.halt("memory", why)
        return reading

    def _run(self) -> None:
        while not self._done.is_set():
            with self.lock:
                reading = self._look()
                if self.tick is not None:
                    self.tick(reading)
            self._done.wait(self.every)

    def start(self) -> MemoryWatch:
        self._thread = threading.Thread(target=self._run, daemon=True, name="memory-watch")
        self._thread.start()
        return self

    def close(self) -> None:
        self._done.set()
        if self._thread is not None:
            self._thread.join(timeout=15)


# ----------------------------------------------------------------------------- one read


@dataclass
class Settings:
    """How a read is set up: the width of both menus, the root's oracle (a width, or
    `deepen.ALL_ACTIONS` for every legal action, or None), the depth guard, the menus'
    ranking, and whether to read the bench open."""

    width: int = DEFAULT_WIDTH
    oracle: int | None = DEFAULT_ORACLE
    levels: int = MAX_LEVELS
    #: The depth discount (``d<P>``, IKA-342), a factor a ply, or None: none. The default is
    #: a person's game's (`humanplay.PLAY_DISCOUNT`, IKA-477).
    discount: float | None = PLAY_DISCOUNT
    #: IKA-477 iterative deepening level share (e.g. 0.1), or None: off.
    iterative: float | None = None
    #: The menus' fill (`search.parse_rank_fill`). Unnamed (None), a leaf-ranked menu takes
    #: `search.SHIPPED_RANK_FILL` and needs the process's Q (IKA-341); `tools/analyze.py`
    #: always names one -- q-nocover by the Q, else refs2 with a note, as play_human does.
    rank_fill: str | None = None
    rank_by_leaf: bool = True
    bench_drop: str = DEFAULT_BENCH_DROP
    open_information: bool = False
    #: Least milliseconds between two steps sent to the page.
    interval_ms: float = 100.0
    #: The search below the root (``deepen`` or ``sm``; None: `engine_deepen.SEARCH`, ``sm``), and
    #: M-SM's settings (`engine_deepen.sm_settings` keys, e.g. ``{"prior": "vp"}``; None: its
    #: defaults). Phase C-2: a CTS read on M-SM with the vp prior is one Bayesian root over the
    #: worlds (`cts_belief.solve_cts_move`, `cts_bayesian_msm`).
    search: str | None = None
    sm: dict[str, Any] | None = None

    def oracle_label(self) -> str:
        if self.oracle is None:
            return "none"
        return "sall" if self.oracle >= ALL_ACTIONS else f"s{self.oracle}"


class Widen:
    """A read's width raised while it runs (IKA-354): `request` from the page's thread,
    `deepen.Grow` on the deepening's.

    ``build(width)`` gives both sides' menus at a width, ranked as the read's own were;
    ``on_grown(width, menus)`` is told of each widening as it is handed to the deepening.
    The deepening asks at the top of every step, so a request is taken at the next one.
    `close` ends it; a width asked for and never taken (the read ended first) is returned,
    to be read from the start."""

    def __init__(
        self,
        width: int,
        build: Callable[[int], tuple[list[SideAction], list[SideAction]]],
        on_grown: Callable[[int, tuple[list[SideAction], list[SideAction]]], None] | None = None,
    ) -> None:
        self.width = width
        self.build = build
        self.on_grown = on_grown
        self.pending: int | None = None
        self.closed = False
        #: Widenings handed to the deepening.
        self.grown = 0
        self.lock = threading.Lock()

    def request(self, width: int) -> bool:
        """Asks for ``width`` (at least the width now). False once the read has ended."""
        with self.lock:
            if self.closed:
                return False
            if width > max(self.width, self.pending or 0):
                self.pending = width
            return True

    def __call__(self, spent: float) -> tuple[list[SideAction], list[SideAction]] | None:  # noqa: ARG002
        with self.lock:
            width, self.pending = self.pending, None
        if width is None:
            return None
        menus = self.build(width)
        with self.lock:
            self.width = width
            self.grown += 1
        if self.on_grown is not None:
            self.on_grown(width, menus)
        return menus

    def close(self) -> int | None:
        """Ends it; the width asked for and not taken, if any."""
        with self.lock:
            self.closed = True
            left, self.pending = self.pending, None
        return left


class Session:
    """One read's progress callback (`deepen.Progress`) and its state: the steps, the lines
    at the guard, why it stopped. Stops the read (``stop``) after ``max_steps`` steps."""

    def __init__(
        self,
        stop: threading.Event,
        *,
        guard: int,
        recorder: Callable[[Step], None] | None = None,
        max_steps: int | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.stop = stop
        self.guard = guard
        self.recorder = recorder
        self.max_steps = max_steps
        self.clock = clock
        self.started = clock()
        self.steps = 0
        self.guard_count = 0
        self.nodes = 0
        self.depth = 1
        self.reason = ""
        self.why = ""
        self.lock = threading.Lock()
        #: The read's width, raised while it runs (IKA-354), and what it reads (`Service`
        #: compares a new request with it: source, game, decision, side, guard).
        self.widen: Widen | None = None
        self.key: dict[str, Any] = {}
        #: A width asked for too late (the read had ended), read from the start next.
        self.left: int | None = None

    def halt(self, reason: str, why: str = "") -> None:
        """Stops the read; the first reason given is the one kept."""
        with self.lock:
            if not self.reason:
                self.reason = reason
                self.why = why
        self.stop.set()

    def __call__(self, step: Step) -> None:
        if step.kind not in ("start", "done"):
            self.steps = step.index
        self.depth = step.depth
        # The port counts them in each snapshot: read at every step, nothing walked here.
        self.guard_count, self.nodes = guard_lines(step.root)
        if self.recorder is not None:
            self.recorder(step)
        if self.max_steps is not None and step.kind != "done" and step.index >= self.max_steps:
            self.halt("steps")

    @property
    def elapsed(self) -> float:
        return self.clock() - self.started


@dataclass
class Result:
    """A read's answer when it stopped."""

    side: int
    turn: int
    #: The side's menu (choice strings) and its mixture; the other side's menu and the
    #: mixture this side models for it.
    ours: list[str]
    strategy: np.ndarray
    theirs: list[str]
    model: list[float]
    #: In side 0's units, and as the side's own.
    value0: float
    value: float
    steps: int
    seconds: float
    stop: str
    guard: int
    guard_lines: int
    nodes: int
    exact: bool
    classes: int
    deepened: dict[str, Any] | None
    notes: list[str] = field(default_factory=list)
    memory: Reading | None = None
    #: The width it ended at, and the widths it was widened to while it read (IKA-354).
    width: int = 0
    widened_to: list[int] = field(default_factory=list)
    #: Per-action EV loss (equilibrium value - action EV, >= 0) aligned with `ours` / `theirs`.
    ev_loss: list[float] | None = None
    foe_ev_loss: list[float] | None = None
    #: Expected win-rate payoff matrix (len(ours), len(theirs)) in `side`'s units [0, 1].
    payoff: np.ndarray | None = None
    #: The root the read solved (`humanplay.SolvedMove.q_source`) and the other side's
    #: completions it was solved over, in order (`hidden.Determinization`; None for a CTS
    #: root, whose types are its worlds): what the strategic coach decomposes
    #: (`studio_coach`). Not in `to_json`.
    q_source: tuple[Any, ...] | None = None
    root_items: list[Any] | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "side": self.side, "turn": self.turn, "ours": self.ours,
            "strategy": [float(x) for x in self.strategy], "theirs": self.theirs,
            "model": [float(x) for x in self.model], "value0": self.value0,
            "value": self.value, "steps": self.steps, "seconds": round(self.seconds, 3),
            "stop": self.stop, "guard": self.guard, "guardLines": self.guard_lines,
            "nodes": self.nodes, "exact": self.exact, "classes": self.classes,
            "deepened": self.deepened, "notes": self.notes,
            **({"width": self.width} if self.width else {}),
            **({"widenedTo": self.widened_to} if self.widened_to else {}),
            **({"memory": {"peakRssGb": round(self.memory.rss_gb, 3),
                           "leastFreeGb": round(self.memory.free_gb, 3),
                           "peakGpuGb": round(self.memory.gpu_gb, 3)}}
               if self.memory is not None else {}),
        }


def side_names(side: int) -> tuple[str, str]:
    """The two sides as the page names them: the side read, and its opponent."""
    return tuple("検討する側" if s == side else "相手" for s in (0, 1))  # type: ignore[return-value]


def cts_bayesian_msm(settings: Settings) -> bool:
    """Phase C-2: whether a CTS read with these settings is one Bayesian M-SM root over its
    worlds (`cts_belief.solve_cts_move`): M-SM below the root (``search`` ``sm``, or
    `engine_deepen.SEARCH`) with the vp prior (``sm["prior"]`` ``vp``, or
    `engine_deepen.SM_PRIOR`). Otherwise each world is read on its own and combined after."""
    from . import engine_deepen

    search = engine_deepen.SEARCH if settings.search is None else settings.search
    prior = (settings.sm or {}).get("prior")
    prior = engine_deepen.SM_PRIOR if prior is None else prior
    return search == "sm" and prior == "vp"


class Analyzer:
    """Reads positions with one leaf. ``evaluate`` None is hp-share (no selection solve,
    so the bench belief is uniform)."""

    def __init__(
        self,
        reg: Regulation,
        evaluate: Any,  # noqa: ANN401 - a leaf evaluator or None
        name: str,
        *,
        loc: Any = None,  # noqa: ANN401
        settings: Settings | None = None,
    ) -> None:
        self.reg = reg
        self.evaluate = evaluate
        self.name = name
        self.loc = loc
        self.settings = settings or Settings()
        self._priors: dict[tuple[str, str], tuple[BenchPrior, BenchPrior] | None] = {}

    @property
    def leaf(self) -> Any:  # noqa: ANN401
        return self.evaluate if self.evaluate is not None else HP_SHARE.batch

    def prior(self, game: Game) -> tuple[BenchPrior, BenchPrior] | None:
        """The bench prior of both sides from the two sheets' selection game, solved once
        per pair (`humanplay.play`'s: the solve's mixtures, epsilon `BELIEF_EPSILON`)."""
        if self.evaluate is None or game.teams is None:
            return None
        key = (game.teams[0].id, game.teams[1].id)
        if key not in self._priors:
            entry = solve_entry(self.reg, game.teams, self.evaluate, self.name)
            species = tuple([s.species for s in t.sets] for t in game.teams)
            self._priors[key] = tuple(  # type: ignore[assignment]
                BenchPrior.of(entry, s, species[s], epsilon=BELIEF_EPSILON, temperature=1.0)
                for s in (0, 1)
            )
        return self._priors[key]

    def spreads(
        self, game: Game, point: Point, pos: Position, settings: Settings, notes: list[str]
    ) -> dict[int, list] | None:
        """Each side's completions as the belief holds them, or None to read open."""
        if settings.open_information or game.information == "open" or game.teams is None:
            return None
        reg = self.reg
        prior = self.prior(game)
        scratch = GameRecord(own_team=[], foe_team=[], foe_archetype="analysis")
        shown = [seen_slots(pos, i, point.seen[i]) for i in (0, 1)]
        spreads = {}
        for s in (0, 1):
            try:
                weights = _bench_weights(prior, s, pos, shown[s], scratch, game.leads[s])
            except ValueError as problem:
                notes.append(f"leads: {problem}")
                weights = _bench_weights(prior, s, pos, shown[s], scratch, None)
            spreads[s] = completions(
                reg, pos, s, list(game.teams[s].sets), seen=shown[s], weights=weights
            )
        notes.extend(scratch.unmodelled)
        return _believed(spreads, (settings.bench_drop, settings.bench_drop))

    def run(
        self,
        game: Game,
        point: Point,
        side: int | None = None,
        *,
        settings: Settings | None = None,
        stop: threading.Event | None = None,
        listener: Callable[[str, Any], None] | None = None,
        run: int = 0,
        max_steps: int | None = None,
        max_seconds: float | None = None,
        limits: Limits | None = None,
        status: Callable[[Session, Reading, str], None] | None = None,
        on_session: Callable[[Session], None] | None = None,
        tag: dict[str, Any] | None = None,
        cts_worlds: Sequence[Any] | None = None,
    ) -> Result:
        """Reads ``point`` from ``side`` (the game's default when None) until ``stop`` is
        set -- by the caller, after ``max_steps`` steps, after ``max_seconds``, or by the
        memory watch when ``limits`` is given -- or the deepening runs out of cells worth
        a step. ``listener`` hears what the IKA-332 page draws (``sheets``, ``board``,
        ``analysis``, ``think``, ``step``, ``answer``); ``status`` is called with the
        session and each memory reading (and a state) while it runs; ``on_session`` with
        the session as soon as it exists (to stop it from elsewhere); ``tag`` goes into the
        ``analysis`` events as it is (which source, game and decision the page picked).

        Phase C-2: ``cts_worlds`` (`cts_belief.build_cts_worlds`, two or more) with
        `cts_bayesian_msm` settings read the move as one Bayesian M-SM root over the worlds
        (`cts_belief.solve_cts_move`: each world its own menu for the other side, no swap oracle,
        no widening); otherwise they are ignored and the read is the one without them."""
        settings = settings or self.settings
        reg = self.reg
        worlds = list(cts_worlds) if cts_worlds is not None and len(cts_worlds) > 1 else None
        if worlds is not None and not cts_bayesian_msm(settings):
            worlds = None
        me = game.side if side is None else side
        you = 1 - me
        stop = stop or threading.Event()
        started = time.perf_counter()
        pos = point.pos()
        notes: list[str] = [game.note] if game.note else []
        if worlds is None:
            spreads = self.spreads(game, point, pos, settings, notes)
            exact = spreads is None or all(
                len(items) == 1 and items[0].exact for items in spreads.values()
            )
            classes = 0 if spreads is None else len(spreads[you])
        else:
            # Each world is one exact type of the root (its own sets).
            spreads, exact, classes = None, False, len(worlds)
        names = side_names(me)
        emit = listener or (lambda kind, payload: None)
        if game.teams is not None:
            emit("sheets", {
                "analysis": True, "agentSide": me, "personSide": you, "agent": self.name,
                "seconds": None, "clock": "analysis", "cores": None, "names": list(names),
                "teams": [sheet_view(list(t.sets), self.loc, reg) for t in game.teams],
                "statNames": {
                    k: (self.loc.stat(k, short=True) if self.loc is not None else k)
                    for k in ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")
                },
                "statusNames": {
                    k: (self.loc.status(k) if self.loc is not None else k)
                    for k in ("brn", "par", "psn", "tox", "slp", "frz")
                },
            })
        emit("board", board_view(reg, pos, me, point.seen[you], self.loc, names=names))
        budget = ChanceConfig.matrix()
        wider: dict[int, tuple[list[SideAction], list[SideAction]]] = {}
        oracle = settings.oracle
        world_rank: dict[int, Any] = {}
        if worlds is None:
            ours, theirs = _menus(
                reg, pos, (settings.width, settings.width), self.leaf, budget,
                settings.rank_by_leaf, spreads, rank_fill=settings.rank_fill,
                wide=[oracle] if oracle is not None else [], wider=wider,
            )
            outside = wider.get(oracle) if oracle is not None else None
        else:
            from .cts_belief import _default_menus, world_menus  # noqa: PLC2701
            from .engine_deepen import union_menus

            # Each world ranked once: the menus shown and the read's are the same lists.
            ranker = _default_menus(reg, (settings.width, settings.width), self.leaf)
            for w in worlds:
                world_rank[id(w.position)] = ranker(w.position)
            mine, other = world_menus(reg, worlds, me, menus=lambda p: world_rank[id(p)])
            ours, theirs = (mine, union_menus(other)) if me == 0 else (union_menus(other), mine)
            outside = None
            notes.append(f"CTS の世界 {len(worlds)} 個をひとつのベイズ M-SM の根で読んだ")
        menu_ms = (time.perf_counter() - started) * 1000.0
        recorder = None
        if listener is not None:
            recorder = Recorder(
                Reader(reg, pos, me, loc=self.loc, names=names),
                lambda snapshot: emit("step", snapshot),
                decision=run, turn=pos.turn, started=started, interval_ms=settings.interval_ms,
            )
        session = Session(
            stop, guard=settings.levels, recorder=recorder, max_steps=max_steps,
        )
        # The menus the root holds so far, and the widths it was widened to (IKA-354).
        held = ([a.to_choice() for a in ours], [a.to_choice() for a in theirs])
        widened_to: list[int] = []

        def build(width: int) -> tuple[list[SideAction], list[SideAction]]:
            return _menus(
                reg, pos, (width, width), self.leaf, budget, settings.rank_by_leaf,
                spreads, rank_fill=settings.rank_fill,
            )

        def grown(width: int, menus: tuple[list[SideAction], list[SideAction]]) -> None:
            for have, menu in zip(held, menus, strict=True):
                have.extend(c for c in (a.to_choice() for a in menu) if c not in have)
            widened_to.append(width)
            state["width"] = width
            state["menu"] = [len(held[0]), len(held[1])]
            emit("analysis", {**state, "grown": True})

        session.widen = Widen(settings.width, build, grown)
        session.key = {
            **{k: v for k, v in (tag or {}).items() if k in ("source", "game", "decision")},
            "side": me, "guard": settings.levels,
        }
        if on_session is not None:
            on_session(session)
        state = {
            "played": _played(reg, pos, point, me, self.loc),
            "state": "running", "run": run, "turn": pos.turn, "side": me,
            "width": settings.width, "oracle": settings.oracle_label(), "guard": settings.levels,
            "exact": exact, "classCount": classes, "menu": [len(ours), len(theirs)],
            "maxSteps": max_steps, "maxSeconds": max_seconds,
            "notes": notes_ja(self.loc, notes), "notesRaw": list(notes),
            **(tag or {}),
        }
        emit("analysis", state)
        emit("think", {
            "decision": run, "turn": pos.turn, "analysis": True, "clock": "analysis",
            "seconds": None, "menuMs": menu_ms, "classCount": classes, "exact": exact,
            "plan": {"width": settings.width, "oracle": settings.oracle_label(),
                     "guard": settings.levels, "budgetMs": 0, "deepenMs": 0,
                     "predictedMs": 0, "nodeCells": len(ours) * len(theirs) * max(classes, 1)},
        })
        watch = None
        if limits is not None or status is not None or max_seconds is not None:
            def tick(reading: Reading) -> None:
                if max_seconds is not None and time.perf_counter() - started >= max_seconds:
                    session.halt("time")
                if status is not None:
                    status(session, reading, "running")

            watch = MemoryWatch(
                limits or Limits(rss_gb=0, free_gb=0, gpu_gb=0), session.halt, tick=tick,
                every=0.5 if max_seconds is None else min(0.5, max(0.01, max_seconds / 10)),
            ).start()
        # No budget: the stop ends the read. With ``max_steps`` a slice is one step, so the
        # count of steps stops it on any machine; else slices of wall time.
        endless = EndlessBudget(stop=stop.is_set, start=started, stepped=max_steps is not None)
        try:
            if worlds is None:
                solved = solve_move(
                    reg, pos, me, ours, theirs, spreads, self.leaf, budget=budget, exact=exact,
                    search_budget=endless, levels=settings.levels,
                    outside=outside, progress=session, discount=settings.discount,
                    iterative=settings.iterative, grow=session.widen,
                    include_payoff=True, search=settings.search, sm=settings.sm,
                )
            else:
                from .cts_belief import solve_cts_move

                solved = solve_cts_move(
                    reg, pos, worlds, me, self.leaf, budget=budget, search_budget=endless,
                    sm=settings.sm,
                    limits=(settings.width, settings.width), menus=lambda p: world_rank[id(p)],
                    progress=session, include_payoff=True, levels=settings.levels,
                )
        except EquilibriumError as problem:
            session.halt("error", str(problem))
            raise
        finally:
            if watch is not None:
                watch.close()
            #: A width asked for too late for this read: the caller reads it again.
            session.left = session.widen.close()
        reason = session.reason
        if not reason:
            report = solved.deepened
            reason = ("exhausted" if report is not None and report.stop == "exhausted"
                      else "person")
        mine = solved.ours if me == 0 else solved.theirs
        other = solved.theirs if me == 0 else solved.ours
        seconds = time.perf_counter() - started
        result = Result(
            side=me, turn=pos.turn, ours=[a.to_choice() for a in mine],
            strategy=solved.strategy, theirs=[a.to_choice() for a in other],
            model=list(solved.model), value0=solved.value,
            value=solved.value if me == 0 else 1.0 - solved.value,
            steps=session.steps, seconds=seconds, stop=reason, guard=settings.levels,
            guard_lines=session.guard_count, nodes=session.nodes, exact=exact,
            classes=classes,
            deepened=solved.deepened.to_json() if solved.deepened is not None else None,
            notes=notes + sorted(solved.unmodelled),
            memory=None if watch is None else watch.peak,
            width=int(state["width"]), widened_to=widened_to,
            ev_loss=solved.ev_loss, foe_ev_loss=solved.foe_ev_loss,
            payoff=solved.payoff, q_source=solved.q_source,
            root_items=None if worlds is not None else (
                open_spreads(pos)[you] if exact or spreads is None else list(spreads[you])),
        )
        if status is not None:
            status(session, Reading() if watch is None else watch.last, "done:" + reason)
        emit("answer", {
            "decision": run, "turn": pos.turn, "actions": result.ours,
            "strategy": result.strategy, "value0": result.value0, "seconds": seconds,
            "deepened": result.deepened, "steps": session.steps,
            "sent": None if recorder is None else recorder.sent,
        })
        emit("analysis", {
            **state, "state": "done", "value0": result.value0,
            "stop": reason, "stopText": STOPS.get(reason, reason),
            "why": session.why, "steps": session.steps, "seconds": seconds,
            "guardLines": session.guard_count, "nodes": session.nodes,
            # The page reads them in Japanese (IKA-349); `--out` keeps the port's own.
            "notes": notes_ja(self.loc, result.notes), "notesRaw": list(result.notes),
        })
        return result


# ----------------------------------------------------------------------------- the page


@dataclass
class Source:
    """Where the page's games come from: a record file, a point file of a game being
    played (read again each time it is asked), or an in-memory live push source."""

    name: str
    path: Path | None = None
    current: bool = False
    live: bool = False
    limit: int | None = None
    games: list[Game] = field(default_factory=list)

    def load(self, reg: Regulation, pools: dict[str, Any]) -> list[Game]:
        if self.live:
            return self.games
        if self.path is None:
            self.games = []
        elif self.current:
            self.games = [load_point(reg, self.path)] if self.path.exists() else []
        else:
            self.games = load_games(self.path, pools=pools, limit=self.limit, reg=reg)
        return self.games


def http_binary_paths() -> tuple[str, ...]:
    """The ``/api/*`` paths `Service.handle_http` takes a binary body on (`liveview.LiveServer`
    ``binary_paths``): a captured frame, a raw video upload."""
    from .studio_api import BINARY_PATHS

    return ("/api/capture/frame", *BINARY_PATHS)


#: The fields of a CTS set override (`cts_belief.build_species_belief`): which candidate
#: is pinned, and its moves, item, ability and nature.
CTS_OVERRIDE_FIELDS = ("candidateIndex", "moves", "item", "ability", "nature")

#: The status frame's states (`liveview.Wire.status`).
STATES = ("idle", "running", "done")


class Service:
    """The analysis page's loop: the catalogue of games, the person's commands (analyse a
    decision from a side at a width and guard; stop; read the sources again), one read at a
    time on the calling thread, the status frames while it runs.

    ``server`` is a `liveview.LiveServer` built with ``on_command=service.command``."""

    def __init__(
        self,
        analyzer: Analyzer,
        server: Any,  # noqa: ANN401 - liveview.LiveServer
        sources: Sequence[Source],
        *,
        limits: Limits | None = None,
        max_steps: int | None = None,
        max_seconds: float | None = None,
        threads: int = 1,
        out: Path | None = None,
        pools: dict[str, Any] | None = None,
        say: Callable[[str], None] = lambda text: None,
        matches_dir: Path | None = None,
        auto_seconds: float = 10.0,
        live: bool = False,
    ) -> None:
        self.analyzer = analyzer
        self.server = server
        self.sources = list(sources)
        self.limits = limits or Limits()
        self.max_steps = max_steps
        self.max_seconds = max_seconds
        self.threads = threads
        self.out = out
        self.pools = {} if pools is None else pools
        self.say = say
        self.auto_seconds = max(0.5, float(auto_seconds))
        self._latest_live_summary: dict[str, Any] | None = None
        #: The external clients' ``/api/*`` (IKA-479): the match store, the live capture and
        #: the video import, only with ``live`` or a ``matches_dir``. Without them nothing is
        #: made (no directory, no regulation dictionary) and `handle_http` answers nothing.
        self.http = bool(live or matches_dir is not None)
        self.match_store: Any = None  # match_store.MatchStore
        self.capture: Any = None  # live_capture.LiveCaptureSession
        self.video_importer: Any = None  # studio_api.VideoImportManager
        if self.http:
            from .live_capture import LiveCaptureSession
            from .match_store import MatchStore
            from .regulation import repo_root
            from .studio_api import VideoImportManager

            self.match_store = MatchStore(matches_dir or (repo_root() / "data" / "matches"))
            self.capture = LiveCaptureSession(
                analyzer.reg,
                self.match_store,
                loc=analyzer.loc,
                on_turn_ready=self._on_capture_turn_ready,
                on_match_finished=self._on_capture_match_finished,
                say=say,
            )
            self.video_importer = VideoImportManager(
                analyzer.reg,
                self.match_store,
                loc=analyzer.loc,
                on_match_ready=lambda mid, sec: self._on_capture_match_finished(mid, max_seconds=sec),
                say=say,
            )
        self.commands: queue.Queue[dict[str, Any]] = queue.Queue()
        self.session: Session | None = None
        self.runs = 0
        self.results: list[Result] = []
        #: The last read of each position (IKA-356), by `read_key`: the page's value over
        #: the game shows it again after a reload, from the catalogue. Seeded from ``out``
        #: (the answers of earlier runs) for the record sources.
        self.reads: dict[tuple[str, str, int, int], dict[str, Any]] = {}
        self._seed_reads()

    @staticmethod
    def read_key(source: Source, game: Game, point: Point) -> tuple[str, str, int, int]:
        """A position read, as the reads are kept: the source's and the game's names, the
        decision and its turn (the game in progress has one decision, a new one each move)."""
        return (source.name, game.label, point.decision, point.turn)

    @staticmethod
    def read_summary(result: Result) -> dict[str, Any]:
        """What the catalogue says of a read: its value (side 0's), the side it was read
        from, and how long and wide it read."""
        return {
            "value0": result.value0, "side": result.side, "steps": result.steps,
            "seconds": round(result.seconds, 1), "width": result.width, "guard": result.guard,
            "stop": result.stop,
        }

    def _seed_reads(self) -> None:
        """The reads ``out`` holds from earlier runs, for the record sources (a point file's
        game is a different game in another run)."""
        if self.out is None or not self.out.exists():
            return
        records = {s.name for s in self.sources if not s.current}
        try:
            lines = self.out.read_bytes().splitlines()
        except OSError:
            return
        for raw in lines:
            try:
                row = json.loads(raw)
                if row.get("source") not in records:
                    continue
                key = (str(row["source"]), str(row["game"]), int(row["decision"]), int(row["turn"]))
                self.reads[key] = {
                    "value0": float(row["value0"]), "side": int(row["side"]),
                    "steps": int(row.get("steps", 0)), "seconds": round(float(row.get("seconds", 0.0)), 1),
                    "width": int(row.get("width", 0)), "guard": int(row.get("guard", 0)),
                    "stop": str(row.get("stop", "")),
                }
            except (ValueError, KeyError, TypeError):
                continue

    # -- the page's side (the socket's thread)
    def command(self, message: dict[str, Any]) -> None:
        kind = message.get("cmd")
        if kind == "stop":
            if self.session is not None:
                self.session.halt("person")
        elif kind == "analyze":
            session = self.session
            if session is not None and self._widens(session, message):
                return
            if session is not None:
                session.halt("new")
            self.commands.put(message)
        elif kind in ("refresh", "quit"):
            if kind == "quit" and self.session is not None:
                self.session.halt("person")
            self.commands.put(message)

    def _on_capture_turn_ready(self, match_id: str, decision_idx: int) -> None:
        """Called in realtime mode when a new turn stabilizes: interrupt stale read and analyze it."""
        if self.session is not None:
            self.session.halt("new")
        self.commands.put(
            {
                "cmd": "analyze-match",
                "matchId": match_id,
                "decision": decision_idx,
                "maxSeconds": self.max_seconds or self.auto_seconds,
                "live": True,
            }
        )

    def _on_capture_match_finished(self, match_id: str, *, max_seconds: float | None = None) -> None:
        """Queue every unanalyzed turn of a finished match for background post-game analysis."""
        match = self.match_store.get(match_id)
        if match is None:
            return
        decs = match.get("decisions") or []
        queued = 0
        sec = max_seconds or self.auto_seconds
        for idx, dec in enumerate(decs):
            if dec.get("analysis") is None:
                self.commands.put(
                    {
                        "cmd": "analyze-match",
                        "matchId": match_id,
                        "decision": idx,
                        "maxSeconds": sec,
                    }
                )
                queued += 1
        if queued > 0:
            self.match_store.set_status(match_id, "running")
        elif decs:
            self.match_store.set_status(match_id, "done")

    def analyze_match_turn(self, message: dict[str, Any]) -> Result | None:
        """Analyze one decision of a stored ``pokeuraou-match-v2`` and persist its result.

        A read stopped by a newer request (``halt("new")``: the person's ``analyze``, a new
        live turn) is not saved: the request goes back on the queue. Anything the read
        raises but `EngineUnavailable` (which stops the service, as everywhere) marks the
        match ``error``, is said, and is shown on the page; the loop goes on."""
        from .engine_client import EngineUnavailable

        match_id = str(message.get("matchId") or "")
        try:
            return self._analyze_match_turn(message)
        except EngineUnavailable:
            raise
        except Exception as problem:  # noqa: BLE001 - said, marked and shown; the loop goes on
            text = f"{type(problem).__name__}: {problem}"
            self.say(f"match analysis failed ({match_id}#{message.get('decision')}): {text}")
            with contextlib.suppress(OSError, ValueError):
                self.match_store.set_status(match_id, "error")
            self.server.listener("error", {"message": f"試合の分析が止まりました: {text}"})
            return None

    def _analyze_match_turn(self, message: dict[str, Any]) -> Result | None:
        from .match_store import format_analysis_summary

        match_id = str(message.get("matchId") or "")
        dec_idx = int(message.get("decision", 0))
        match = self.match_store.get(match_id)
        if match is None:
            return None
        #: What the saved summary says about how it was read (`summary["notes"]`).
        notes: list[str] = []
        # A record or a decision that cannot be read raises: the match is marked ``error``.
        game = game_from_record(match, 0, self.pools, reg=self.analyzer.reg)
        if not 0 <= dec_idx < len(game.points):
            raise IndexError(f"decision {dec_idx} of {len(game.points)}")
        point = game.points[dec_idx]

        # Also mirror into the live source so the localhost:8337 analysis view shows it live!
        live_idx = next((i for i, s in enumerate(self.sources) if s.live), None)
        if live_idx is not None:
            self.sources[live_idx].games = [game]
            self.publish_catalogue(reload=False)

        self.server.begin_run()
        run = self.runs
        self.runs += 1
        kept: list[Session] = []

        def keep(session: Session) -> None:
            self.session = session
            kept.append(session)

        sec = float(message.get("maxSeconds") or self.auto_seconds)
        pos = point.pos()
        if "format" not in match:
            notes.append("記録に format が無いので、CTS の記録として読んだ")
        is_cts = match.get("format", "cts") == "cts" and game.teams is not None
        #: An open sheet with the SP hidden (``ots-sp``; ``ots-nature-sp``: the nature too).
        is_ots_sp = match.get("format") in ("ots-sp", "ots-nature-sp") and game.teams is not None

        cts_belief_json: dict[str, Any] | None = None
        cts_worlds: list[Any] = []
        if is_ots_sp and game.teams is not None:
            try:
                from .cts_belief import build_cts_worlds
                from .ots_belief import build_match_ots_belief

                # The sheet's SP read from the pasted spreads and the evidence before the turn.
                beliefs = build_match_ots_belief(match, self.analyzer.reg, dec_idx)
                cts_belief_json = {k: v.to_json() for k, v in beliefs.items()}
                cts_worlds = build_cts_worlds(
                    self.analyzer.reg, pos, game.teams[1], beliefs, loc=self.analyzer.loc,
                    max_worlds=3,
                )
            except (KeyError, ValueError, TypeError, OSError) as exc:
                self.say(f"ots-sp belief fallback ({match_id}#{dec_idx}): {exc}")
                notes.append(f"隠れた SP の推定を使わなかった（{type(exc).__name__}: {exc}）")
                cts_belief_json = None
                cts_worlds = []
        if is_cts and game.teams is not None:
            try:
                from .cts_belief import build_cts_worlds, build_match_seat_belief

                # The seat's read (v2: the team paste, the soft rules, the guarded evidence).
                beliefs = build_match_seat_belief(match, self.analyzer.reg, dec_idx)
                cts_belief_json = {k: v.to_json() for k, v in beliefs.items()}
                cts_worlds = build_cts_worlds(
                    self.analyzer.reg,
                    pos,
                    game.teams[1],
                    beliefs,
                    loc=self.analyzer.loc,
                    max_worlds=3,
                )
            except (KeyError, ValueError, TypeError, OSError) as exc:
                self.say(f"cts belief fallback ({match_id}#{dec_idx}): {exc}")
                notes.append(f"CTS の推定を使わなかった（{type(exc).__name__}: {exc}）")
                cts_belief_json = None
                cts_worlds = []

        self.say(
            f"match analysis {run}: {match_id} / turn {point.turn} ({sec:g}s"
            + (f", {len(cts_worlds)} CTS worlds" if len(cts_worlds) > 1 else "")
            + ")"
        )
        world_results: list[Result] = []
        result: Result | None = None
        stopped = False
        # Phase C-2: on M-SM with the vp prior, the worlds are one Bayesian root (one read of
        # the whole budget); otherwise each world is read on its own and combined after.
        bayesian = len(cts_worlds) > 1 and game.teams is not None and cts_bayesian_msm(self.analyzer.settings)
        try:
            if bayesian:
                result = self.analyzer.run(
                    game,
                    point,
                    0,
                    listener=self.server.listener,
                    run=run,
                    max_steps=self.max_steps,
                    max_seconds=sec,
                    limits=self.limits,
                    status=self.status,
                    on_session=keep,
                    tag=(
                        {"source": live_idx, "game": 0, "decision": dec_idx}
                        if live_idx is not None
                        else None
                    ),
                    cts_worlds=cts_worlds,
                )
                stopped = result.stop == "new"
            elif cts_worlds and game.teams is not None:
                n_w = len(cts_worlds)
                for wi, w in enumerate(cts_worlds):
                    w_sec = sec if n_w == 1 else max(0.7, sec * float(w.weight))
                    w_point = Point(
                        decision=point.decision,
                        turn=point.turn,
                        position=w.position.to_json(),
                        seen=point.seen,
                        value=point.value,
                        played=point.played,
                    )
                    w_game = Game(
                        label=game.label,
                        points=[w_point],
                        teams=(game.teams[0], w.foe_roster),
                        leads=game.leads,
                        side=game.side,
                        information=game.information,
                        note=game.note,
                        index=game.index,
                    )
                    res_w = self.analyzer.run(
                        w_game,
                        w_point,
                        0,
                        listener=self.server.listener if wi == 0 else None,
                        run=run,
                        max_steps=self.max_steps,
                        max_seconds=w_sec,
                        limits=self.limits,
                        status=self.status,
                        on_session=keep,
                        tag=(
                            {"source": live_idx, "game": 0, "decision": dec_idx}
                            if live_idx is not None and wi == 0
                            else None
                        ),
                    )
                    if res_w.stop == "new":
                        break
                    world_results.append(res_w)
                stopped = len(world_results) < n_w
                result = world_results[0] if world_results else None
            else:
                result = self.analyzer.run(
                    game,
                    point,
                    0,
                    listener=self.server.listener,
                    run=run,
                    max_steps=self.max_steps,
                    max_seconds=sec,
                    limits=self.limits,
                    status=self.status,
                    on_session=keep,
                    tag=(
                        {"source": live_idx, "game": 0, "decision": dec_idx}
                        if live_idx is not None
                        else None
                    ),
                )
                stopped = result.stop == "new"
        finally:
            self.session = None
        if stopped or result is None:
            # A newer request stopped this read: nothing is saved, it is read again later.
            self.say(f"match analysis {run}: stopped by a newer request, queued again")
            self.commands.put(message)
            return None

        # Compute hidden-bench belief distribution for UI when opponent has unseen slots
        bench_belief: list[dict[str, Any]] | None = None
        if game.teams is not None and game.information == "hidden-bench":
            try:
                # The read's own belief (`Analyzer.spreads`): side 1's completions, weighted.
                believed = self.analyzer.spreads(game, point, pos, self.analyzer.settings, [])
                comps = list(believed[1]) if believed is not None else []
                if len(comps) > 1:
                    total = sum(float(c.weight) for c in comps) or 1.0
                    pairs = sorted(comps, key=lambda c: -float(c.weight))
                    bench_belief = [
                        {"bench": list(c.species), "prob": round(float(c.weight) / total, 4)}
                        for c in pairs[:5]
                    ]
            except (KeyError, ValueError, TypeError) as exc:
                self.say(f"bench belief skipped ({match_id}#{dec_idx}): {exc}")
                bench_belief = None

        if bayesian:
            notes.append(f"CTS の世界 {len(cts_worlds)} 個をひとつのベイズ M-SM の根で読んだ")
        search_meta = {
            "budgetSeconds": round(sec, 2),
            "leaf": self.analyzer.name,
            "discount": self.analyzer.settings.discount,
            "iterative": self.analyzer.settings.iterative,
        }
        if cts_worlds and world_results:
            from .cts_belief import combine_world_results

            summary = combine_world_results(
                self.analyzer.reg,
                pos,
                cts_worlds,
                world_results,
                played_choice=point.played[0],
                foe_played_choice=point.played[1],
                loc=self.analyzer.loc,
                bench_belief=bench_belief,
                meta=search_meta,
            )
        else:
            summary = format_analysis_summary(
                self.analyzer.reg,
                pos,
                result,
                played_choice=point.played[0],
                foe_played_choice=point.played[1],
                loc=self.analyzer.loc,
                bench_belief=bench_belief,
                meta=search_meta,
            )
        coach_bundle = self._coach_bundle(
            pos, point, result, cts_worlds, world_results, bayesian=bayesian, notes=notes)
        if bayesian and coach_bundle is not None:
            # The Bayesian root's per-world rows (`combine_world_results` has none to read).
            from .studio_coach import cts_world_summaries

            summary["ctsWorlds"] = cts_world_summaries(
                self.analyzer.reg, coach_bundle, loc=self.analyzer.loc)
        if len(world_results) > 1:
            # The decision's mixtures (``ownPolicy``, ``foePolicy``) are saved from one read;
            # the win rate and the choices above are the worlds' together.
            notes.append(
                f"方策の列（ownPolicy・foePolicy）は CTS の世界 0（重み {float(cts_worlds[0].weight):.3f}）"
                f"の読みで、勝率と候補は {len(world_results)} 個の世界を合わせた結果"
            )
            summary["policyWorld"] = 0
        summary["notes"] = [*summary.get("notes", []), *notes]
        self._latest_live_summary = {"matchId": match_id, "turn": point.turn, **summary}
        self.match_store.update_turn_analysis(
            match_id,
            dec_idx,
            result=result,
            summary=summary,
            cts_belief=cts_belief_json,
            coach_bundle=coach_bundle,
        )
        self.results.append(result)
        return result

    def _coach_bundle(
        self,
        pos: Position,
        point: Point,
        result: Result,
        cts_worlds: Sequence[Any],
        world_results: Sequence[Result],
        *,
        bayesian: bool,
        notes: list[str],
    ) -> dict[str, Any] | None:
        """The decision's root game for the strategic coach (`studio_coach`), whichever way
        it was read: the Bayesian CTS root (A), the worlds read one by one (B), or one read
        over its completions or one exact world (C). None, with a note, when it cannot be
        built (the read kept no root)."""
        from .studio_coach import CoachWorldInput, bundle_from_q_source, bundle_from_world_game

        reg = self.analyzer.reg
        loc = self.analyzer.loc
        played, foe_played = point.played[0], point.played[1]
        try:
            if cts_worlds and world_results and not bayesian:
                from .cts_belief import solve_world_game

                game = solve_world_game([float(w.weight) for w in cts_worlds], world_results)
                return bundle_from_world_game(
                    reg, side=result.side, turn=point.turn, worlds=cts_worlds, game=game,
                    world_results=world_results, played_choice=played, foe_played_choice=foe_played)
            if result.q_source is None:
                notes.append("戦略コーチ用の根の利得行列が無い（この読みは根を残していない）")
                return None
            if bayesian:
                worlds = [CoachWorldInput(w.label, float(w.weight), w.position, list(w.diff_tags))
                          for w in cts_worlds]
                by_key = True
            else:
                items = result.root_items or []
                exact = len(items) == 1 and bool(getattr(items[0], "exact", False))
                worlds = []
                for k, item in enumerate(items):
                    bench = [loc.species(s) if loc is not None else s for s in item.species]
                    label = ("公開シート" if exact else
                             ("控え: " + "・".join(bench)) if bench else f"決定化 {k + 1}")
                    worlds.append(CoachWorldInput(label, float(item.weight), item.position))
                by_key = False
            return bundle_from_q_source(
                reg, side=result.side, turn=point.turn, ours=result.ours, theirs=result.theirs,
                strategy=result.strategy, q_source=result.q_source, worlds=worlds,
                match_by_key=by_key, played_choice=played, foe_played_choice=foe_played)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            self.say(f"coach bundle skipped: {type(exc).__name__}: {exc}")
            notes.append(f"戦略コーチ用のデータを作れなかった（{type(exc).__name__}: {exc}）")
            return None

    # -- `studio_api.StudioHost`: what the studio endpoints read
    @property
    def reg(self) -> Regulation:
        return self.analyzer.reg

    @property
    def loc(self) -> Localiser | None:
        return self.analyzer.loc

    @property
    def latest_live_summary(self) -> dict[str, Any] | None:
        """The summary of the last live-capture read (None before the first)."""
        return self._latest_live_summary

    def handle_http(self, method: str, path: str, body: bytes) -> tuple[int, dict[str, Any]] | None:
        """HTTP bridge endpoints for external live clients (e.g. pokemon_cam / PokéStudio).

        ``path`` is the request's whole path (query included). `liveview.LiveServer` has
        checked the token, the content type and the size, and parsed a JSON body to an
        object; a ``ValueError`` / ``TypeError`` / ``KeyError`` raised here answers 400.
        None (no ``/api/*`` without ``live`` or a ``matches_dir``): 404."""
        if not self.http:
            return None
        from .http_server import json_error
        from .live_capture import decode_image_rgb
        from .studio_api import handle_studio_http
        from .video_kifu import _find_ant_cli

        delegated = handle_studio_http(self, method, path, body)
        if delegated is not None:
            return delegated
        path = path.split("?", 1)[0]

        if method == "GET" and path == "/api/live/health":
            # Whether a VLM could be asked, without asking for the credentials (no
            # ``ant auth print-credentials`` a request): a key in the environment, or the CLI.
            vlm = bool(
                os.environ.get("ANTHROPIC_API_KEY", "").strip()
                or os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
                or _find_ant_cli()
            )
            return 200, {
                "ok": True,
                "regulation": self.analyzer.reg.meta.format_id,
                "agent": self.analyzer.name,
                "vlmAvailable": vlm,
                "autoSeconds": self.auto_seconds,
                "discount": self.analyzer.settings.discount,
                "iterative": self.analyzer.settings.iterative,
                "matchesCount": len(self.match_store.list_summaries()),
                "capture": self.capture.status(),
            }

        if method == "POST" and path == "/api/live":
            from .kifu_to_record import pokecam_live_to_record

            try:
                payload = json.loads(body.decode("utf-8"))
                side = int(payload.get("side", 0))
                if side not in (0, 1):
                    return json_error(400, f"side は 0 か 1 です: {side}")
                record = pokecam_live_to_record(payload, self.analyzer.reg)
                game = game_from_record(record, 0, self.pools, reg=self.analyzer.reg)
                if not game.points:
                    return json_error(400, "局面が空です")
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError, ValueError, TypeError) as exc:
                return json_error(400, str(exc))
            live_idx = next((i for i, s in enumerate(self.sources) if s.live), None)
            if live_idx is None:
                self.sources.append(Source("PokéCam ライブ", live=True))
                live_idx = len(self.sources) - 1
            self.sources[live_idx].games = [game]
            self.publish_catalogue(reload=False)
            dec_idx = len(game.points) - 1
            self.command(
                {
                    "cmd": "analyze",
                    "source": live_idx,
                    "game": 0,
                    "decision": dec_idx,
                    "side": side,
                }
            )
            return 200, {
                "ok": True,
                "label": game.label,
                "turn": game.points[dec_idx].turn,
                "decisions": len(game.points),
            }

        # -- Real-time capture session endpoints
        if method == "POST" and path == "/api/capture/start":
            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
                st = self.capture.configure(
                    party=payload.get("party"),
                    foe_ots_text=str(payload.get("foeOtsText") or ""),
                    analysis_mode=str(payload.get("analysisMode") or "postgame"),
                    # The VLM is sent images only when asked by name (IKA-479 review).
                    use_vlm=payload.get("useVlm") is True,
                )
            except (json.JSONDecodeError, UnicodeDecodeError, KeyError, ValueError, TypeError) as exc:
                return json_error(400, str(exc))
            return 200, {"ok": True, **st}

        if method == "POST" and path == "/api/capture/frame":
            if not body:
                return json_error(400, "フレームが空です")
            from .engine_client import EngineUnavailable

            try:
                frame = decode_image_rgb(body)
                st = self.capture.ingest_frame(frame)
            except EngineUnavailable as exc:
                return 503, {"ok": False, "error": str(exc), "portError": str(exc)}
            except (ValueError, TypeError, OSError, RuntimeError) as exc:
                return json_error(400, str(exc))
            return 200, {"ok": True, **st}

        if method == "POST" and path == "/api/capture/finish":
            match = self.capture.finish()
            return 200, {
                "ok": True,
                "matchId": match["id"] if match else None,
                "turns": len(match["decisions"]) if match else 0,
            }

        if method == "GET" and path == "/api/capture/status":
            return 200, {"ok": True, **self.capture.status()}

        # -- What-if single-turn Rust port simulation for Studio preview
        if method == "POST" and path == "/api/studio/simulate":
            from .studio_api import simulate_what_if

            try:
                payload = json.loads(body.decode("utf-8")) if body else {}
                res = simulate_what_if(
                    self.analyzer.reg,
                    payload["position"],
                    str(payload.get("ownChoice") or ""),
                    str(payload.get("foeChoice") or ""),
                    loc=self.analyzer.loc,
                )
            except (
                json.JSONDecodeError,
                UnicodeDecodeError,
                KeyError,
                ValueError,
                TypeError,
                RuntimeError,
            ) as exc:
                return json_error(400, str(exc))
            return 200, {"ok": True, **res}

        # -- Unified MatchStore endpoints: list, read, import and delete (`kifu_v2`), then the
        # reads and the CTS overrides, which need this service.
        from .kifu_v2 import handle_match_api

        answered = handle_match_api(
            self.match_store, self.analyzer.reg, self.analyzer.loc, method, path, body
        )
        if answered is not None:
            return answered

        if path.startswith("/api/matches/"):
            rest = path[len("/api/matches/") :].strip("/")
            parts = rest.split("/")
            match_id = parts[0]
            if method == "POST" and len(parts) == 2 and parts[1] == "cts-override":
                from .cts_belief import apply_cts_override_to_match

                payload = json.loads(body.decode("utf-8")) if body else {}
                species = str(payload.get("species") or "")
                if not species:
                    return json_error(400, "species が必要です")
                # The set's fields only: the request's own keys (species, reanalyzeDecision,
                # seconds) are not an override, and no field is no override (IKA-479 review).
                fields = {k: payload[k] for k in CTS_OVERRIDE_FIELDS if k in payload}
                override = None if payload.get("reset") or not fields else fields
                re_dec = payload.get("reanalyzeDecision")
                re_dec = None if re_dec is None else int(re_dec)
                seconds = float(payload.get("seconds") or self.auto_seconds)
                failed: list[BaseException] = []

                def change(match: dict[str, Any]) -> dict[str, Any]:
                    # Read, changed and written under the store's lock (no lost update).
                    try:
                        apply_cts_override_to_match(match, self.analyzer.reg, species, override)
                    except Exception as problem:
                        failed.append(problem)
                        raise
                    return match

                try:
                    match = self.match_store.update(match_id, change)
                except KeyError:
                    if failed:
                        raise
                    return json_error(404, "試合が見つかりません")
                from .kifu_v2 import add_belief_names

                add_belief_names(self.analyzer.reg, match, self.analyzer.loc)
                if re_dec is not None:
                    self.match_store.set_status(match_id, "running")
                    self.commands.put(
                        {
                            "cmd": "analyze-match",
                            "matchId": match_id,
                            "decision": re_dec,
                            "maxSeconds": seconds,
                        }
                    )
                return 200, {"ok": True, "match": match}
            if method == "POST" and len(parts) == 2 and parts[1] == "analyze":
                match = self.match_store.get(match_id)
                if match is None:
                    return json_error(404, "試合が見つかりません")
                payload = json.loads(body.decode("utf-8")) if body else {}
                seconds = float(payload.get("seconds") or self.auto_seconds)
                turn_only = payload.get("decision")
                decs = match.get("decisions") or []
                indices = (
                    [int(turn_only)]
                    if turn_only is not None
                    else list(range(len(decs)))
                )
                if any(not 0 <= idx < len(decs) for idx in indices):
                    return json_error(400, f"decision は 0 から {len(decs) - 1} です")
                if not indices:
                    return 200, {"ok": True, "queued": 0}
                self.match_store.set_status(match_id, "running")
                for idx in indices:
                    if 0 <= idx < len(decs):
                        self.commands.put(
                            {
                                "cmd": "analyze-match",
                                "matchId": match_id,
                                "decision": idx,
                                "maxSeconds": seconds,
                            }
                        )
                return 200, {"ok": True, "queued": len(indices)}

        return None

    def _widens(self, session: Session, message: dict[str, Any]) -> bool:
        """Whether ``message`` asks the running read for a wider width and nothing else
        (the same position, side and guard), and the read took the request (IKA-354)."""
        widen, key = session.widen, session.key
        if widen is None or not key or not message.get("width"):
            return False
        guard = int(message["guard"]) if message.get("guard") else self.analyzer.settings.levels
        same = (
            all(int(message.get(k, 0)) == key.get(k) for k in ("source", "game", "decision"))
            and message.get("side") is not None and int(message["side"]) == key["side"]
            and max(1, guard) == key["guard"]
        )
        if not same or int(message["width"]) <= widen.width:
            return False
        return widen.request(int(message["width"]))

    # -- the loop's side
    def catalogue(self, *, reload: bool = True) -> dict[str, Any]:
        """The games the page can read, each decision with its record's value and this
        service's last read of it (``read``, IKA-356). ``reload`` False lists the games as
        last loaded (after a read: the reads changed, not the files)."""
        reg = self.analyzer.reg
        out = []
        for index, source in enumerate(self.sources):
            problem = ""
            if reload:
                try:
                    games = source.load(reg, self.pools)
                except (OSError, ValueError, KeyError) as error:
                    games, problem = [], str(error)
            else:
                games = source.games
            out.append({
                "id": index, "name": source.name, "current": source.current, "problem": problem,
                "games": [
                    {
                        "index": g, "label": game.label, "side": game.side,
                        "gameIndex": game.index,
                        "open": game.teams is None or game.information == "open",
                        "note": game.note,
                        "decisions": [
                            {"index": k, "decision": p.decision, "turn": p.turn,
                             "value": p.value,
                             **({"read": read} if (read := self.reads.get(
                                 self.read_key(source, game, p))) is not None else {})}
                            for k, p in enumerate(game.points)
                        ],
                    }
                    for g, game in enumerate(games)
                ],
            })
        settings = self.analyzer.settings
        return {
            "sources": out,
            "settings": {
                "width": settings.width, "oracle": settings.oracle_label(),
                "guard": settings.levels, "threads": self.threads,
                "agent": self.analyzer.name, "maxSteps": self.max_steps,
                "maxSeconds": self.max_seconds,
                "limits": {"rssGb": self.limits.rss_gb, "freeGb": self.limits.free_gb,
                           "gpuGb": self.limits.gpu_gb},
            },
        }

    def publish_catalogue(self, *, reload: bool = True) -> None:
        self.server.listener("catalogue", self.catalogue(reload=reload))

    def status(self, session: Session, reading: Reading, state: str) -> None:
        self.server.status(self.server.wire.status(
            state=STATES.index(state.split(":")[0]) if state.split(":")[0] in STATES else 0,
            elapsed=session.elapsed, steps=session.steps, guard_lines=session.guard_count,
            nodes=session.nodes, guard=session.guard, depth=session.depth,
            threads=self.threads, rss=reading.rss_gb, free=reading.free_gb,
            gpu=reading.gpu_gb, gpu_total=reading.gpu_total_gb,
            rss_limit=self.limits.rss_gb, free_floor=self.limits.free_gb,
            gpu_limit=self.limits.gpu_gb, warn=reading.over(self.limits, self.limits.warn) != "",
        ))

    def analyze(self, message: dict[str, Any]) -> Result | None:
        try:
            source = self.sources[int(message.get("source", 0))]
            games = (
                source.load(self.analyzer.reg, self.pools)
                if source.current or not source.games else source.games
            )
            game = games[int(message.get("game", 0))]
            point = game.points[int(message.get("decision", 0))]
        except (IndexError, ValueError, OSError, KeyError) as problem:
            self.server.listener("error", {"message": f"その局面は読めません: {problem}"})
            return None
        base = self.analyzer.settings
        settings = Settings(**{**base.__dict__})
        if message.get("width"):
            settings.width = max(1, int(message["width"]))
        if message.get("guard"):
            settings.levels = max(1, int(message["guard"]))
        side = message.get("side")
        self.server.begin_run()
        run = self.runs
        self.runs += 1

        kept: list[Session] = []

        def keep(session: Session) -> None:
            self.session = session
            kept.append(session)

        self.say(f"analysis {run}: {source.name} / {game.label} / turn {point.turn}")
        try:
            result = self.analyzer.run(
                game, point, None if side is None else int(side), settings=settings,
                listener=self.server.listener, run=run, max_steps=self.max_steps,
                max_seconds=self.max_seconds, limits=self.limits, status=self.status,
                on_session=keep,
                tag={"source": self.sources.index(source), "game": games.index(game),
                     "decision": game.points.index(point)},
            )
        except EquilibriumError as problem:
            self.server.listener("error", {"message": f"均衡が解けませんでした: {problem}"})
            return None
        finally:
            self.session = None
        left = kept[0].left if kept else None
        if left is not None:
            # A wider width asked for as the read ended: read it from the start.
            self.commands.put({**message, "width": left})
        self.results.append(result)
        # The catalogue carries the read, so that a page loaded again shows it (IKA-356).
        self.reads[self.read_key(source, game, point)] = self.read_summary(result)
        self.publish_catalogue(reload=False)
        self.say(
            f"analysis {run}: {result.stop} after {result.steps} steps, {result.seconds:.1f} s, "
            f"value {result.value:.4f}, lines at the guard {result.guard_lines}, nodes {result.nodes}"
        )
        if self.out is not None:
            self.out.parent.mkdir(parents=True, exist_ok=True)
            with self.out.open("ab") as handle:
                handle.write((json.dumps({
                    "source": source.name, "game": game.label, "decision": point.decision,
                    **result.to_json(),
                }, ensure_ascii=False) + "\n").encode("utf-8"))
        return result

    def serve(self, first: dict[str, Any] | None = None, *, once: bool = False) -> None:
        """Runs commands until ``quit`` (or, with ``once``, after the first read)."""
        self.publish_catalogue()
        if first is not None:
            self.commands.put(first)
        #: Requests taken off the queue while looking for a newer ``analyze``, kept in order
        #: and run before the queue's next ones (an ``analyze-match`` is never dropped).
        backlog: collections.deque[dict[str, Any]] = collections.deque()
        while True:
            message = backlog.popleft() if backlog else self.commands.get()
            kind = message.get("cmd")
            if kind == "quit":
                return
            if kind == "refresh":
                self.publish_catalogue()
                continue
            if kind == "analyze":
                # A newer request waiting behind this one replaces it; the others wait.
                while True:
                    try:
                        later = self.commands.get_nowait()
                    except queue.Empty:
                        break
                    if later.get("cmd") == "quit":
                        return
                    if later.get("cmd") == "analyze":
                        message = later
                    else:
                        backlog.append(later)
                self.analyze(message)
                if once:
                    return
            elif kind == "analyze-match":
                self.analyze_match_turn(message)
                if once:
                    return


__all__ = [
    "DEFAULT_ORACLE",
    "DEFAULT_WIDTH",
    "ENDLESS",
    "STOPS",
    "Analyzer",
    "Game",
    "Limits",
    "MemoryWatch",
    "Point",
    "Reading",
    "Result",
    "Service",
    "Session",
    "Settings",
    "Source",
    "Widen",
    "game_from_record",
    "gpu_used_gb",
    "guard_lines",
    "host_available_gb",
    "load_games",
    "load_point",
    "point_json",
    "process_rss_gb",
    "side_names",
    "tree_rss_gb",
    "write_point",
]
