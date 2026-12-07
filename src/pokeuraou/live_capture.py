"""Real-time frame-by-frame capture session for ``pokemon_cam`` -> ``pokeuraou``.

Reuses the battle-tested 1080p fixed-ROI detectors, WinRT OCR batching, and optional
1-shot Claude Haiku 5.5 VLM from `video_kifu.py` to convert live frames pushed over HTTP
(``POST /api/capture/frame``) directly into a unified ``pokeuraou-match-v2`` record saved
in `MatchStore`, with automatic post-game (and optional per-turn real-time) analysis.
"""

from __future__ import annotations

import copy
import json
import queue
import re
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .engine_client import EngineUnavailable
from .kifu_to_record import _party_entries_to_roster, parse_pokepaste
from .match_store import MatchStore, build_match_v2, make_match_id
from .names import Localiser
from .regulation import Regulation
from .teams import Roster
from .video_kifu import (
    _PREVIEW_OPP_PROMPT,
    BANNER_L_ROI,
    BANNER_R_ROI,
    DEFAULT_ANTHROPIC_MODEL,
    FIELD_BANNER_ROI,
    MSG_ROI,
    PREVIEW_RIGHT_ROI,
    PREVIEW_ROWS,
    SLOTS,
    AnthropicVlm,
    H,
    RegulationDict,
    VlmClient,
    W,
    _SegmentTracker,
    encode_png,
    is_select_screen,
    is_team_preview,
    parse_ally_hp,
    parse_banner_event,
    parse_field_banner,
    parse_message_event,
    parse_opp_hp_percent,
    parse_preview_left,
    pick_rows_to_six,
    plate_present,
    prepare_hp_digits,
    preview_has_names,
    read_hp_bar,
    resolve_anthropic_auth,
    run_winrt_ocr_batch,
    upscale,
)

#: Seconds one frame's decode may take before ffmpeg is killed.
DECODE_TIMEOUT = 30.0


def decode_image_rgb(raw_bytes: bytes) -> np.ndarray:
    """Decode JPEG/PNG/WebP image bytes into a 1920x1080 RGB uint8 array via ffmpeg.

    The bytes come from outside (HTTP), so ffmpeg reads them with the image-pipe demuxer
    only and may open no protocol but the pipe: a playlist or concat file cannot make it
    read local files or URLs.
    """
    proc = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-protocol_whitelist",
            "pipe",
            "-f",
            "image2pipe",
            "-i",
            "pipe:0",
            "-vf",
            f"scale={W}:{H}",
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        input=raw_bytes,
        capture_output=True,
        check=True,
        timeout=DECODE_TIMEOUT,
    )
    expected = W * H * 3
    if len(proc.stdout) < expected:
        raise ValueError(f"decoded frame too small: {len(proc.stdout)} < {expected}")
    return np.frombuffer(proc.stdout[:expected], dtype=np.uint8).reshape((H, W, 3)).copy()


class LiveCaptureSession:
    """Stateful streaming match recorder driven by live 1080p frames from ``pokemon_cam``."""

    def __init__(
        self,
        reg: Regulation,
        store: MatchStore,
        *,
        loc: Localiser | None = None,
        pool_name: str = "regmc-matchupweb",
        on_turn_ready: Callable[[str, int], None] | None = None,
        on_match_finished: Callable[[str], None] | None = None,
        say: Callable[[str], None] = lambda _s: None,
    ) -> None:
        self.reg = reg
        self.store = store
        self.loc = loc
        self.pool_name = pool_name
        self.rdict = RegulationDict(reg)
        self.on_turn_ready = on_turn_ready
        self.on_match_finished = on_match_finished
        self.say = say

        self.lock = threading.Lock()
        self.active = False
        #: Set when the port is missing or stale (`EngineUnavailable`): the capture stops and
        #: takes no more frames, as every other path stops (CLAUDE.md).
        self.port_error: str | None = None
        self.analysis_mode = "postgame"  # "postgame" | "realtime"
        #: Off unless `configure(use_vlm=True)`: the VLM sends a crop of the screen to an
        #: outside API, which must never happen just because a key is in the environment.
        self.use_vlm = False
        self.own_roster: Roster | None = None
        self.foe_roster: Roster | None = None
        self.vlm: VlmClient | None = None

        #: Turn boundaries, battle-segment OCR and finishing run in this order on one worker
        #: thread, so turns are appended in the order the frames came and a battle segment's
        #: events land on the turn they belong to.
        self._jobs: queue.Queue[tuple[str, Any, threading.Event | None, list[Any]]] = queue.Queue()
        self._worker: threading.Thread | None = None
        #: A finish is queued: the next team preview waits for it before starting a match.
        self._finish_pending = False

        self._reset_match_state()

    def _reset_match_state(self) -> None:
        self.match_id: str | None = None
        self.phase: str = "idle"  # idle | preview | select | battle | finished
        self.frames_received: int = 0
        self.t0: float | None = None
        self.ally_six: list[str] = [s.species for s in self.own_roster.sets] if self.own_roster else []
        self.ally_pick: list[int] = []
        self.ally_preview_items: dict[str, str] = {}
        self.ally_max_hp: dict[str, int] = {}
        self.foe_six: list[str] = [s.species for s in self.foe_roster.sets] if self.foe_roster else []
        self.turns: list[dict[str, Any]] = []
        self.result: str | None = None
        self.warnings: list[str] = []

        self.preview_frame: np.ndarray | None = None
        self.preview_ocr_done = False
        self.preview_vlm_done = False

        self.in_select = False
        self.select_start = 0.0
        self.select_taken = False
        self.last_select_msg_count = -1
        self.last_select_t = -999.0

        self.msg_tr = _SegmentTracker("msg", MSG_ROI, white_min=185, min_area=350)
        self.bl_tr = _SegmentTracker(
            "banner_ally", BANNER_L_ROI, white_min=160, min_area=240, min_edge_ratio=0.11
        )
        self.br_tr = _SegmentTracker(
            "banner_opp", BANNER_R_ROI, white_min=160, min_area=240, min_edge_ratio=0.11
        )
        self.msg_ocr_idx = 0
        self.bl_ocr_idx = 0
        self.br_ocr_idx = 0
        self.hp_snaps: list[dict[str, Any]] = []
        self.hp_ocr_idx = 0
        self.slot_prev: dict[str, tuple[float, str] | None] = {s: None for s in SLOTS}
        self.slot_streak: dict[str, int] = {s: 0 for s in SLOTS}
        self.slot_last_logged: dict[str, tuple[float, str] | None] = {s: None for s in SLOTS}
        self._ocr_busy = False

    def configure(
        self,
        *,
        party: list[dict[str, Any]] | None = None,
        foe_ots_text: str = "",
        analysis_mode: str = "postgame",
        use_vlm: bool = False,
        vlm_model: str = DEFAULT_ANTHROPIC_MODEL,
    ) -> dict[str, Any]:
        # Resolving credentials may run the `ant` CLI for seconds: do it before taking the lock.
        vlm: VlmClient | None = None
        if use_vlm:
            kind, secret = resolve_anthropic_auth()
            if secret:
                vlm = AnthropicVlm(
                    api_key=secret if kind == "api_key" else "",
                    auth_token=secret if kind == "auth_token" else "",
                    model=vlm_model,
                )
        with self.lock:
            # A new start tries the port again: if it is still missing, the first turn stops
            # the capture the same way and says so.
            self.port_error = None
            self.analysis_mode = "realtime" if analysis_mode == "realtime" else "postgame"
            self.use_vlm = bool(use_vlm)
            if party:
                roster = _party_entries_to_roster(party, self.reg, name="自分(PokéCam)")
                self.own_roster = roster if len(roster.sets) >= 4 else None
            else:
                self.own_roster = None
            foe_ots_clean = foe_ots_text.strip()
            if foe_ots_clean:
                try:
                    sets = parse_pokepaste(foe_ots_clean, self.reg)
                    self.foe_roster = (
                        Roster(
                            id="pokecam-ots",
                            name="相手(OTS)",
                            reg=self.reg,
                            sets=sets[:6],
                            shown_stats=[None] * min(len(sets), 6),
                            source={"kind": "pokepaste"},
                        )
                        if len(sets) >= 4
                        else None
                    )
                except ValueError:
                    self.foe_roster = None
            else:
                self.foe_roster = None

            self.vlm = vlm

            self.active = True
            self._reset_match_state()
            return self.status_unlocked()

    def status_unlocked(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "phase": self.phase,
            "matchId": self.match_id,
            "turn": len(self.turns),
            "analysisMode": self.analysis_mode,
            "vlmEnabled": self.vlm is not None,
            "allySix": list(self.ally_six),
            "foeSix": list(self.foe_six),
            "result": self.result,
            "framesReceived": self.frames_received,
            "portError": self.port_error,
        }

    def status(self) -> dict[str, Any]:
        with self.lock:
            return self.status_unlocked()

    def _start_new_match_unlocked(self) -> None:
        self._reset_match_state()
        self.match_id = make_match_id("live")
        self.phase = "preview"

    def ingest_frame(self, frame: np.ndarray, t_sec: float | None = None) -> dict[str, Any]:
        """Process one live 1080p RGB frame. Returns immediately; OCR/VLM runs asynchronously."""
        now = time.perf_counter() if t_sec is None else float(t_sec)
        pending_select: dict[str, Any] | None = None
        should_ocr_preview = False
        should_vlm_preview = False
        should_flush_battle = False
        prev_match_to_finalize: str | None = None

        with self.lock:
            if self.port_error is not None:
                raise EngineUnavailable(self.port_error)
            if not self.active:
                self.active = True
            if self.t0 is None:
                self.t0 = now
            t = max(0.0, now - self.t0)
            self.frames_received += 1

            # 1. Team preview screen
            if is_team_preview(frame):
                # If we already recorded turns of a previous match, finalize it before starting fresh
                if self.turns and self.phase != "finished":
                    prev_match_to_finalize = self.match_id
                    self.phase = "finished"
                    self._finish_pending = True
                elif self._finish_pending:
                    # The previous match is still being finished on the worker; its turns
                    # must not be reset under it. A later preview frame starts the match.
                    pass
                elif self.match_id is None or self.phase == "finished":
                    self._start_new_match_unlocked()
                    self.t0 = now
                    t = 0.0
                if preview_has_names(frame):
                    self.preview_frame = frame.copy()
                    if not self.preview_ocr_done:
                        self.preview_ocr_done = True
                        should_ocr_preview = True
                    if not self.preview_vlm_done and self.vlm is not None and self.foe_roster is None:
                        self.preview_vlm_done = True
                        should_vlm_preview = True
                self.msg_tr.flush()
                self.bl_tr.flush()
                self.br_tr.flush()
            else:
                if self.match_id is None:
                    self._start_new_match_unlocked()
                    self.phase = "battle"
                if is_select_screen(frame):
                    self.phase = "select"
                    if not self.in_select:
                        self.in_select = True
                        self.select_start = t
                        self.select_taken = False
                    if not self.select_taken and (t - self.select_start) >= 0.45:
                        msgs_since = (
                            len(self.msg_tr.segments) - self.last_select_msg_count
                            if self.last_select_msg_count >= 0
                            else 99
                        )
                        is_new_turn = (
                            (not self.turns) or (msgs_since >= 2) or (t - self.last_select_t >= 30.0)
                        )
                        if is_new_turn:
                            plates_now = {}
                            for sname, sdef in SLOTS.items():
                                if plate_present(frame, sdef["side"], sdef["hdr"]):
                                    pct, col = read_hp_bar(frame, sdef["bar"])
                                    plates_now[sname] = {
                                        "barPct": pct,
                                        "color": col,
                                        "nameCrop": frame[
                                            sdef["name"][1] : sdef["name"][3],
                                            sdef["name"][0] : sdef["name"][2],
                                        ].copy(),
                                        "hpCrop": frame[
                                            sdef["hp"][1] : sdef["hp"][3],
                                            sdef["hp"][0] : sdef["hp"][2],
                                        ].copy(),
                                    }
                            self.msg_tr.flush()
                            self.bl_tr.flush()
                            self.br_tr.flush()
                            pending_select = {
                                "t": t,
                                "startT": self.select_start,
                                "fieldCrop": frame[
                                    FIELD_BANNER_ROI[1] : FIELD_BANNER_ROI[3],
                                    FIELD_BANNER_ROI[0] : FIELD_BANNER_ROI[2],
                                ].copy(),
                                "plates": plates_now,
                            }
                            self.last_select_msg_count = len(self.msg_tr.segments)
                            self.last_select_t = t
                        self.select_taken = True
                    self.msg_tr.flush()
                    self.bl_tr.flush()
                    self.br_tr.flush()
                else:
                    self.in_select = False
                    self.select_taken = False
                    if self.phase != "finished":
                        self.phase = "battle"
                    self.msg_tr.step(t, frame)
                    self.bl_tr.step(t, frame)
                    self.br_tr.step(t, frame)
                    for sname, sdef in SLOTS.items():
                        if plate_present(frame, sdef["side"], sdef["hdr"]):
                            pct, col = read_hp_bar(frame, sdef["bar"])
                            cur = (round(pct, 1), col)
                            if (
                                self.slot_prev[sname] is not None
                                and abs(cur[0] - self.slot_prev[sname][0]) <= 0.6
                            ):
                                self.slot_streak[sname] += 1
                            else:
                                self.slot_prev[sname] = cur
                                self.slot_streak[sname] = 1
                            if self.slot_streak[sname] == 2:
                                last = self.slot_last_logged[sname]
                                if last is None or abs(cur[0] - last[0]) >= 2.0 or cur[1] != last[1]:
                                    self.slot_last_logged[sname] = cur
                                    self.hp_snaps.append(
                                        {
                                            "t": t,
                                            "slot": sname,
                                            "barPct": pct,
                                            "color": col,
                                            "nameCrop": frame[
                                                sdef["name"][1] : sdef["name"][3],
                                                sdef["name"][0] : sdef["name"][2],
                                            ].copy(),
                                            "hpCrop": frame[
                                                sdef["hp"][1] : sdef["hp"][3],
                                                sdef["hp"][0] : sdef["hp"][2],
                                            ].copy(),
                                        }
                                    )
                        else:
                            self.slot_prev[sname] = None
                            self.slot_streak[sname] = 0

                    # Trigger async OCR check when a new message segment finishes
                    if self.turns and not self._ocr_busy and len(self.msg_tr.segments) > self.msg_ocr_idx:
                        self._ocr_busy = True
                        should_flush_battle = True

            snapshot_status = self.status_unlocked()

        if prev_match_to_finalize is not None:
            self._submit("finish", None)
        if should_ocr_preview and self.preview_frame is not None:
            threading.Thread(
                target=self._run_preview_ocr, args=(self.preview_frame.copy(),), daemon=True
            ).start()
        if should_vlm_preview and self.preview_frame is not None:
            threading.Thread(
                target=self._run_preview_vlm, args=(self.preview_frame.copy(),), daemon=True
            ).start()
        if pending_select is not None:
            self._submit("boundary", pending_select)
        elif should_flush_battle:
            self._submit("battle", None)

        return snapshot_status

    # ------------------------------------------------------------------ worker

    def _ensure_worker(self) -> None:
        with self.lock:
            if self._worker is None or not self._worker.is_alive():
                self._worker = threading.Thread(target=self._work, name="live-capture", daemon=True)
                self._worker.start()

    def _submit(self, kind: str, arg: Any, *, wait: bool = False) -> Any:  # noqa: ANN401
        """Queue one job for the worker; with ``wait``, block until it ran and return its value."""
        self._ensure_worker()
        done = threading.Event() if wait else None
        box: list[Any] = []
        self._jobs.put((kind, arg, done, box))
        if done is None:
            return None
        done.wait()
        if box and isinstance(box[0], BaseException):
            raise box[0]
        return box[0] if box else None

    def _work(self) -> None:
        while True:
            kind, arg, done, box = self._jobs.get()
            try:
                if kind == "boundary":
                    box.append(self._process_turn_boundary(arg))
                elif kind == "battle":
                    box.append(self._process_battle_segments())
                elif kind == "finish":
                    box.append(self._finish_now())
            except EngineUnavailable as exc:
                # No port, no record: stop taking frames instead of dropping every turn.
                msg = f"live capture stopped: the port is unavailable: {exc}"
                self.say(msg)
                with self.lock:
                    self.port_error = str(exc)
                    self.active = False
                    self.warnings.append(msg)
                    self._ocr_busy = False
                    self._finish_pending = False
                box[:] = [exc]
            except Exception as exc:  # noqa: BLE001 -- the worker must outlive one bad job
                # The error is not dropped: it goes to the log, to the match's warnings and,
                # for a waiting caller, back as the raised exception.
                msg = f"live capture {kind} failed: {type(exc).__name__}: {exc}"
                self.say(msg)
                with self.lock:
                    self.warnings.append(msg)
                    if kind == "battle":
                        self._ocr_busy = False
                    if kind == "finish":
                        self._finish_pending = False
                box[:] = [exc]
            finally:
                if done is not None:
                    done.set()
                self._jobs.task_done()

    def drain(self) -> None:
        """Block until every queued job has run (tests, and callers that need the store current)."""
        self._jobs.join()

    def _run_preview_ocr(self, pframe: np.ndarray) -> None:
        try:
            with tempfile.TemporaryDirectory(prefix="pokeuraou_live_prev_") as td:
                tmp = Path(td)
                paths: list[Path] = []
                has_badge: list[bool] = []
                for idx, (y1, y2) in enumerate(PREVIEW_ROWS):
                    p = tmp / f"row_{idx}.png"
                    p.write_bytes(encode_png(upscale(pframe[y1:y2, 130:510], 2)))
                    paths.append(p)
                    badge_sub = pframe[y1 + 20 : y2 - 20, 75:135]
                    white_tab = (
                        (badge_sub[:, :, 0] > 215) & (badge_sub[:, :, 1] > 215) & (badge_sub[:, :, 2] > 215)
                    )
                    has_badge.append(int(white_tab.sum()) > 1200)
                ja_res = run_winrt_ocr_batch(paths, lang="ja")
                row_texts = [ja_res.get(str(p), "") for p in paths]
                rows, pick = parse_preview_left(row_texts, [None] * 6, self.rdict, has_badge=has_badge)
                with self.lock:
                    if not self.ally_six:
                        self.ally_six = [r["species"] for r in rows if r["species"]]
                    # `pick` numbers screen rows; the kifu's pick indexes ally_six.
                    self.ally_pick = pick_rows_to_six(rows, pick, self.ally_six)
                    for r in rows:
                        if r["species"] and r["item"]:
                            self.ally_preview_items[r["species"]] = r["item"]
        except Exception as exc:  # noqa: BLE001
            self.say(f"live capture preview OCR warning: {exc}")

    def _run_preview_vlm(self, pframe: np.ndarray) -> None:
        vlm = self.vlm
        if vlm is None:
            return
        try:
            rcrop = pframe[
                PREVIEW_RIGHT_ROI[1] : PREVIEW_RIGHT_ROI[3], PREVIEW_RIGHT_ROI[0] : PREVIEW_RIGHT_ROI[2]
            ]
            reply = vlm.ask_image(encode_png(rcrop), _PREVIEW_OPP_PROMPT)
            m = re.search(r"\[[\s\S]*?\]", reply)
            if m:
                found: list[str] = []
                for raw_name in json.loads(m.group(0)):
                    sid = self.rdict.match_species(str(raw_name))
                    if sid and sid not in found:
                        found.append(sid)
                if found:
                    with self.lock:
                        self.foe_six = found
                    self.say(f"live capture VLM 相手6体: {found}")
        except Exception as exc:  # noqa: BLE001
            self.say(f"live capture preview VLM warning: {exc}")

    def _ocr_pending_battle_unlocked_copy(self) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        msgs = self.msg_tr.segments[self.msg_ocr_idx :]
        bls = self.bl_tr.segments[self.bl_ocr_idx :]
        brs = self.br_tr.segments[self.br_ocr_idx :]
        hps = self.hp_snaps[self.hp_ocr_idx :]
        self.msg_ocr_idx = len(self.msg_tr.segments)
        self.bl_ocr_idx = len(self.bl_tr.segments)
        self.br_ocr_idx = len(self.br_tr.segments)
        self.hp_ocr_idx = len(self.hp_snaps)
        return msgs, bls, brs, hps

    def _ocr_segments_to_events(
        self,
        msgs: list[Any],
        bls: list[Any],
        brs: list[Any],
        hps: list[Any],
        ally_six: list[str],
        foe_six: list[str],
    ) -> list[dict[str, Any]]:
        if not (msgs or bls or brs or hps):
            return []
        events: list[dict[str, Any]] = []
        with tempfile.TemporaryDirectory(prefix="pokeuraou_live_seg_") as td:
            tmp = Path(td)
            ja_jobs: list[tuple[tuple[str, int], Path]] = []
            en_jobs: list[tuple[tuple[str, int], Path]] = []

            def add_ja(tag: tuple[str, int], img: np.ndarray) -> None:
                p = tmp / f"ja_{tag[0]}_{tag[1]}.png"
                p.write_bytes(encode_png(upscale(img, 2)))
                ja_jobs.append((tag, p))

            def add_ja_white(tag: tuple[str, int], img: np.ndarray) -> None:
                p = tmp / f"ja_{tag[0]}_{tag[1]}.png"
                p.write_bytes(encode_png(prepare_hp_digits(img, scale=3)))
                ja_jobs.append((tag, p))

            def add_en(tag: tuple[str, int], img: np.ndarray) -> None:
                p = tmp / f"en_{tag[0]}_{tag[1]}.png"
                p.write_bytes(encode_png(prepare_hp_digits(img, scale=3)))
                en_jobs.append((tag, p))

            for k, (_st, _bt, crop) in enumerate(msgs):
                add_ja(("msg", k), crop)
            for k, (_st, _bt, crop) in enumerate(bls):
                add_ja(("bl", k), crop)
            for k, (_st, _bt, crop) in enumerate(brs):
                add_ja(("br", k), crop)
            for k, snap in enumerate(hps):
                add_ja_white(("hp_name", k), snap["nameCrop"])
                add_en(("hp_val", k), snap["hpCrop"])

            ja_raw = run_winrt_ocr_batch([p for _, p in ja_jobs], lang="ja") if ja_jobs else {}
            en_raw = run_winrt_ocr_batch([p for _, p in en_jobs], lang="en-US") if en_jobs else {}
            ja_map = {tag: ja_raw.get(str(p), "") for tag, p in ja_jobs}
            en_map = {tag: en_raw.get(str(p), "") for tag, p in en_jobs}

        for k, (st, _bt, _crop) in enumerate(msgs):
            raw = ja_map.get(("msg", k), "")
            for ev in parse_message_event(
                raw, self.rdict, ally_roster=ally_six, foe_roster=foe_six, t_sec=round(st, 2)
            ):
                events.append(ev)
        for k, (st, _bt, _crop) in enumerate(bls):
            ev = parse_banner_event(
                ja_map.get(("bl", k), ""), "ally", self.rdict, roster=ally_six, t_sec=round(st, 2)
            )
            if ev:
                events.append(ev)
        for k, (st, _bt, _crop) in enumerate(brs):
            ev = parse_banner_event(
                ja_map.get(("br", k), ""), "opponent", self.rdict, roster=foe_six, t_sec=round(st, 2)
            )
            if ev:
                events.append(ev)
        for k, snap in enumerate(hps):
            sname = snap["slot"]
            side = "ally" if sname.startswith("ally") else "opponent"
            roster = ally_six if side == "ally" else foe_six
            sid = self.rdict.match_species(ja_map.get(("hp_name", k), ""), roster=roster or None)
            if not sid:
                continue
            raw_hp = en_map.get(("hp_val", k), "")
            ev_hp: dict[str, Any] = {
                "t": round(snap["t"], 2),
                "kind": "hp-observed",
                "side": side,
                "slot": "left" if sname.endswith("left") else "right",
                "species": sid,
                "barPct": snap["barPct"],
                "barColor": snap["color"],
            }
            if side == "ally":
                with self.lock:
                    hint = self.ally_max_hp.get(sid)
                parsed = parse_ally_hp(raw_hp, bar_pct=snap["barPct"], max_hint=hint)
                if parsed is None:
                    continue
                ev_hp["hp"], ev_hp["maxhp"] = parsed
                with self.lock:
                    self.ally_max_hp[sid] = parsed[1]
            else:
                ev_hp["hpPercent"] = parse_opp_hp_percent(
                    raw_hp, bar_pct=snap["barPct"], bar_color=snap["color"]
                )
            events.append(ev_hp)

        events.sort(key=lambda e: float(e.get("t", 0.0)))
        return events

    def _process_battle_segments(self) -> None:
        match_ended = False
        try:
            with self.lock:
                msgs, bls, brs, hps = self._ocr_pending_battle_unlocked_copy()
                ally_six = list(self.ally_six)
                foe_six = list(self.foe_six)
            events = self._ocr_segments_to_events(msgs, bls, brs, hps, ally_six, foe_six)
            with self.lock:
                if self.turns and events:
                    self.turns[-1]["events"].extend(events)
                    for ev in events:
                        if ev.get("kind") == "match-end" and self.result is None:
                            self.result = ev.get("result")
                            match_ended = True
                        elif (
                            ev.get("side") == "opponent"
                            and ev.get("species")
                            and ev["species"] not in self.foe_six
                        ):
                            self.foe_six.append(ev["species"])
        finally:
            with self.lock:
                self._ocr_busy = False
        if match_ended:
            # Already on the worker: finish in place (queueing it would wait on ourselves).
            self._finish_now()

    def _process_turn_boundary(self, snap: dict[str, Any]) -> None:
        with self.lock:
            msgs, bls, brs, hps = self._ocr_pending_battle_unlocked_copy()
            ally_six = list(self.ally_six)
            foe_six = list(self.foe_six)

        prev_events = self._ocr_segments_to_events(msgs, bls, brs, hps, ally_six, foe_six)

        # OCR the new turn's 4 plates + field banner
        with tempfile.TemporaryDirectory(prefix="pokeuraou_live_sel_") as td:
            tmp = Path(td)
            ja_jobs: list[tuple[tuple[str, str], Path]] = []
            en_jobs: list[tuple[tuple[str, str], Path]] = []
            fp = tmp / "field.png"
            fp.write_bytes(encode_png(upscale(snap["fieldCrop"], 2)))
            ja_jobs.append((("field", "f"), fp))
            for sname, pdata in snap["plates"].items():
                np_path = tmp / f"name_{sname}.png"
                np_path.write_bytes(encode_png(prepare_hp_digits(pdata["nameCrop"], scale=3)))
                ja_jobs.append((("name", sname), np_path))
                hp_path = tmp / f"hp_{sname}.png"
                hp_path.write_bytes(encode_png(prepare_hp_digits(pdata["hpCrop"], scale=3)))
                en_jobs.append((("hp", sname), hp_path))
            ja_raw = run_winrt_ocr_batch([p for _, p in ja_jobs], lang="ja")
            en_raw = run_winrt_ocr_batch([p for _, p in en_jobs], lang="en-US") if en_jobs else {}
            ja_map = {tag: ja_raw.get(str(p), "") for tag, p in ja_jobs}
            en_map = {tag: en_raw.get(str(p), "") for tag, p in en_jobs}

        board_slots: dict[str, dict[str, Any]] = {}
        with self.lock:
            if self.turns and prev_events:
                self.turns[-1]["events"].extend(prev_events)
            for sname, pdata in snap["plates"].items():
                side = "ally" if sname.startswith("ally") else "opponent"
                roster = self.ally_six if side == "ally" else self.foe_six
                raw_name = ja_map.get(("name", sname), "")
                sid = self.rdict.match_species(raw_name, roster=roster or None)
                if sid:
                    target_list = self.ally_six if side == "ally" else self.foe_six
                    if sid not in target_list:
                        target_list.append(sid)
                raw_hp = en_map.get(("hp", sname), "")
                entry: dict[str, Any] = {
                    "species": sid,
                    "barPct": pdata["barPct"],
                    "barColor": pdata["color"],
                    "rawName": raw_name.strip(),
                    "rawHp": raw_hp.strip(),
                }
                if side == "ally":
                    parsed = parse_ally_hp(
                        raw_hp, bar_pct=pdata["barPct"], max_hint=self.ally_max_hp.get(sid or "")
                    )
                    if parsed is not None:
                        entry["hp"], entry["maxhp"] = parsed
                        if sid:
                            self.ally_max_hp[sid] = parsed[1]
                else:
                    pct = parse_opp_hp_percent(raw_hp, bar_pct=pdata["barPct"], bar_color=pdata["color"])
                    entry["hpPercent"] = 1 if pct == 0 else pct
                board_slots[sname] = entry

            field_raw = ja_map.get(("field", "f"), "")
            self.turns.append(
                {
                    "turn": len(self.turns) + 1,
                    "selectTime": round(snap["startT"], 2),
                    "boardStart": {
                        "slots": board_slots,
                        "fieldBanner": parse_field_banner(field_raw),
                        "rawFieldBanner": field_raw.strip(),
                    },
                    "events": [],
                }
            )
            kifu, match_id = self._snapshot_kifu_unlocked()
            mode = self.analysis_mode

        # Building the record (priors, pool, port verification) runs outside the session lock,
        # so frames keep arriving meanwhile.
        match = self._build_and_store(
            kifu, match_id, analysis_status="running" if mode == "realtime" else "pending"
        )
        dec_idx = len(match["decisions"]) - 1
        if mode == "realtime" and self.on_turn_ready is not None and dec_idx >= 0:
            self.on_turn_ready(match_id, dec_idx)

    def _snapshot_kifu_unlocked(self) -> tuple[dict[str, Any], str]:
        """A deep copy of the match so far as a kifu, and the match id (caller holds the lock)."""
        if self.match_id is None:
            self.match_id = make_match_id("live")
        observed: dict[str, dict[str, dict[str, Any]]] = {"ally": {}, "opponent": {}}

        def obs_entry(side: str, sid: str) -> dict[str, Any]:
            return observed[side].setdefault(
                sid, {"species": sid, "moves": [], "ability": None, "item": None, "mega": False}
            )

        for sid, item in self.ally_preview_items.items():
            obs_entry("ally", sid)["item"] = item

        ally_seen: list[str] = []
        foe_seen: list[str] = []
        for turn in self.turns:
            for sname, sinfo in (turn.get("boardStart") or {}).get("slots", {}).items():
                sid = sinfo.get("species")
                if not sid:
                    continue
                if sname.startswith("ally"):
                    if sid not in ally_seen:
                        ally_seen.append(sid)
                    obs_entry("ally", sid)
                else:
                    if sid not in foe_seen:
                        foe_seen.append(sid)
                    obs_entry("opponent", sid)
            for ev in turn.get("events") or []:
                kind = ev.get("kind")
                side = ev.get("side")
                sid = ev.get("species")
                if side in ("ally", "opponent") and sid:
                    seen_list = ally_seen if side == "ally" else foe_seen
                    if sid not in seen_list:
                        seen_list.append(sid)
                    ent = obs_entry(side, sid)
                    if kind == "move" and ev.get("move") and ev["move"] not in ent["moves"]:
                        ent["moves"].append(ev["move"])
                    elif kind == "ability" and ev.get("ability"):
                        ent["ability"] = ev["ability"]
                    elif kind == "item" and ev.get("item"):
                        ent["item"] = ev["item"]
                    elif kind == "mega":
                        ent["mega"] = True

        kifu = {
            "kind": "pokecam-kifu",
            "version": 1,
            "regulation": self.reg.meta.format_id,
            "sourceVideo": "live-capture",
            "result": self.result,
            "ally": {
                "six": list(self.ally_six),
                "pick": list(self.ally_pick),
                "seen": ally_seen,
                "maxHp": dict(self.ally_max_hp),
                "observed": observed["ally"],
            },
            "opponent": {
                "six": list(self.foe_six),
                "seen": foe_seen,
                "observed": observed["opponent"],
            },
            "turns": copy.deepcopy(self.turns),
            "warnings": list(self.warnings),
        }
        return kifu, self.match_id

    def _build_and_store(
        self, kifu: dict[str, Any], match_id: str, *, analysis_status: str
    ) -> dict[str, Any]:
        """Build the v2 record from ``kifu`` and save it, keeping per-turn analysis already stored.

        The merge with the stored match runs inside `MatchStore.update`, under the store's
        lock, so an analysis saved between the build and the save is not overwritten.
        """
        match = build_match_v2(
            kifu,
            self.reg,
            own_roster=self.own_roster,
            foe_roster=self.foe_roster,
            view="live",
            pool_name=self.pool_name,
            match_id=match_id,
            analysis_status=analysis_status,
            loc=self.loc,
        )

        def keep_analysis(existing: dict[str, Any]) -> dict[str, Any]:
            old_decs = existing.get("decisions") or []
            for idx, dec in enumerate(match["decisions"]):
                if idx >= len(old_decs):
                    continue
                if old_decs[idx].get("analysis") is not None:
                    for key in _ANALYSIS_KEYS:
                        dec[key] = old_decs[idx].get(key)
                if "ctsBelief" in old_decs[idx]:
                    dec["ctsBelief"] = old_decs[idx]["ctsBelief"]
            # A user's CTS override and the belief built from it outlive the next turn.
            for key in _MATCH_CTS_KEYS:
                if key in existing:
                    match[key] = existing[key]
            return match

        return self.store.update(match_id, keep_analysis, create=match)

    def finish(self) -> dict[str, Any] | None:
        """Finalize the current live match, save it to MatchStore, and trigger post-game analysis.

        Runs on the worker after every frame's queued job, and returns once the match is saved.
        """
        if self._worker is not None and threading.current_thread() is self._worker:
            return self._finish_now()
        return self._submit("finish", None, wait=True)

    def _finish_now(self) -> dict[str, Any] | None:
        try:
            with self.lock:
                if not self.turns:
                    self.phase = "idle"
                    return None
                self.msg_tr.flush()
                self.bl_tr.flush()
                self.br_tr.flush()
                msgs, bls, brs, hps = self._ocr_pending_battle_unlocked_copy()
                ally_six = list(self.ally_six)
                foe_six = list(self.foe_six)

            tail_events = self._ocr_segments_to_events(msgs, bls, brs, hps, ally_six, foe_six)
            with self.lock:
                if self.turns and tail_events:
                    self.turns[-1]["events"].extend(tail_events)
                    for ev in tail_events:
                        if ev.get("kind") == "match-end" and self.result is None:
                            self.result = ev.get("result")
                self.phase = "finished"
                kifu, match_id = self._snapshot_kifu_unlocked()
                result = self.result

            match = self._build_and_store(kifu, match_id, analysis_status="pending")
        finally:
            with self.lock:
                self._finish_pending = False
        self.say(f"試合を自動保存しました: {match_id} ({len(match['decisions'])} ターン, 結果={result})")
        if self.on_match_finished is not None:
            self.on_match_finished(match_id)
        return match


#: Decision keys that carry an analysis and survive rebuilding the record from the kifu.
_ANALYSIS_KEYS = ("searchValue", "ownActions", "ownPolicy", "foeActions", "foePolicy", "analysis")
_MATCH_CTS_KEYS = ("ctsOverrides", "ctsBelief", "ctsBeliefSheet", "ctsBeliefSummary")


__all__ = ["LiveCaptureSession", "decode_image_rgb"]
