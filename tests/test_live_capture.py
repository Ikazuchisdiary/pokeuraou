"""IKA-479 review fixes in `live_capture` (W2): message events reach the record, the VLM is
off unless asked for, and the live record is built and merged without losing analysis."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest

from pokeuraou import live_capture
from pokeuraou.live_capture import LiveCaptureSession, decode_image_rgb
from pokeuraou.match_store import MatchStore
from pokeuraou.regulation import load_regulation

ALLY_SIX = ["whimsicott", "garchomp", "floetteeternal", "charizard", "kingambit", "basculegion"]
FOE_SIX = ["charizard", "gardevoir", "raichu", "greninja", "gengar", "steelix"]
OCR_TEXT = {
    "name_ally_left.png": "イダイトウ",
    "name_ally_right.png": "エルフーン",
    "name_opp_left.png": "ハガネール",
    "name_opp_right.png": "ゲッコウガ",
    "hp_ally_left.png": "199/199",
    "hp_ally_right.png": "137/137",
    "hp_opp_left.png": "100%",
    "hp_opp_right.png": "100%",
}


def _reg():
    return load_regulation("gen9championsvgc2026regmc")


def _fake_ocr(message: str):
    def ocr(paths, lang="ja"):  # noqa: ANN001, ANN202
        out = {}
        for p in paths:
            name = Path(p).name
            out[str(p)] = message if name.startswith("ja_msg_") else OCR_TEXT.get(name, "")
        return out

    return ocr


def _snap(t: float) -> dict:
    crop = np.zeros((24, 80, 3), dtype=np.uint8)
    plates = {
        s: {"barPct": 100.0, "color": "g", "nameCrop": crop, "hpCrop": crop}
        for s in ("ally_left", "ally_right", "opp_left", "opp_right")
    }
    return {"t": t, "startT": t, "fieldCrop": crop, "plates": plates}


def _session(tmp_path: Path) -> LiveCaptureSession:
    session = LiveCaptureSession(_reg(), MatchStore(tmp_path / "matches"))
    session.ally_six = list(ALLY_SIX)
    session.foe_six = list(FOE_SIX)
    session.match_id = "test-live-match"
    session.phase = "battle"
    return session


def test_message_segment_reaches_the_record_and_ends_the_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Before the fix `parse_message_event(..., opp_roster=...)` raised TypeError on every
    # message segment, so no event and no result ever reached the record.
    monkeypatch.setattr(live_capture, "run_winrt_ocr_batch", _fake_ocr("勝負に負けた！"))
    session = _session(tmp_path)
    session._process_turn_boundary(_snap(1.0))  # noqa: SLF001
    assert len(session.turns) == 1
    session.msg_tr.segments.append((5.0, 5.0, np.zeros((40, 400, 3), dtype=np.uint8)))
    session._process_battle_segments()  # noqa: SLF001
    assert session.result == "lose"
    saved = session.store.get("test-live-match")
    assert saved is not None
    assert saved["outcome"] == 0.0
    assert any(ev.get("kind") == "match-end" for ev in session.turns[-1]["events"])


def test_jobs_run_in_order_on_one_worker_and_finish_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(live_capture, "run_winrt_ocr_batch", _fake_ocr(""))
    session = _session(tmp_path)
    for k in range(3):
        session._submit("boundary", _snap(float(k)))  # noqa: SLF001
    session.drain()
    assert [t["turn"] for t in session.turns] == [1, 2, 3]
    assert [t["selectTime"] for t in session.turns] == [0.0, 1.0, 2.0]
    match = session.finish()
    assert match is not None and len(match["decisions"]) == 3
    assert session.phase == "finished"


def test_rebuilding_keeps_analysis_saved_in_between(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live_capture, "run_winrt_ocr_batch", _fake_ocr(""))
    session = _session(tmp_path)
    session._process_turn_boundary(_snap(1.0))  # noqa: SLF001

    def add_analysis(match: dict) -> None:
        match["decisions"][0]["analysis"] = {"winRate": 0.61}
        match["decisions"][0]["searchValue"] = 0.61

    session.store.update("test-live-match", add_analysis)
    session._process_turn_boundary(_snap(2.0))  # noqa: SLF001
    saved = session.store.get("test-live-match")
    assert saved["decisions"][0]["analysis"] == {"winRate": 0.61}
    assert len(saved["decisions"]) == 2


def test_vlm_is_off_unless_asked_for(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-sent")
    session = LiveCaptureSession(_reg(), MatchStore(tmp_path / "matches"))
    assert session.use_vlm is False
    status = session.configure()
    assert session.vlm is None
    assert status["vlmEnabled"] is False
    session.configure(use_vlm=True)
    assert session.vlm is not None
    assert "sk-test-not-sent" not in repr(session.vlm)


def test_match_store_update_missing_and_create(tmp_path: Path) -> None:
    store = MatchStore(tmp_path / "m")
    with pytest.raises(KeyError):
        store.update("nope", lambda m: m)
    made = store.update("new-1", lambda m: m, create={"id": "new-1", "x": 1})
    assert made == {"id": "new-1", "x": 1}
    store.update("new-1", lambda m: m.update(x=2))
    assert store.get("new-1")["x"] == 2


def test_decode_reads_the_image_pipe_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # The bytes come over HTTP: ffmpeg must not pick a demuxer (concat, HLS) that can open files.
    seen: dict = {}

    def fake_run(cmd, **kw):  # noqa: ANN001, ANN003, ANN202
        seen["cmd"], seen["kw"] = cmd, kw
        return subprocess.CompletedProcess(cmd, 0, stdout=bytes(1920 * 1080 * 3), stderr=b"")

    monkeypatch.setattr(live_capture.subprocess, "run", fake_run)
    frame = decode_image_rgb(b"PNG-bytes")
    assert frame.shape == (1080, 1920, 3)
    cmd = seen["cmd"]
    i = cmd.index("-i")
    assert cmd[cmd.index("-f") + 1] == "image2pipe" and cmd.index("-f") < i
    assert cmd[cmd.index("-protocol_whitelist") + 1] == "pipe" and cmd.index("-protocol_whitelist") < i
    assert seen["kw"].get("timeout")


def test_rebuilding_keeps_a_cts_override_and_its_belief(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Before the follow-up fix the next turn's rebuild dropped the match-level CTS keys.
    monkeypatch.setattr(live_capture, "run_winrt_ocr_batch", _fake_ocr(""))
    session = _session(tmp_path)
    session._process_turn_boundary(_snap(1.0))  # noqa: SLF001

    def add_override(match: dict) -> None:
        match["ctsOverrides"] = {"gengar": {"item": "focussash"}}
        match["ctsBelief"] = {"gengar": {"p": 1.0}}
        match["decisions"][0]["ctsBelief"] = {"gengar": {"p": 1.0}}

    session.store.update("test-live-match", add_override)
    session._process_turn_boundary(_snap(2.0))  # noqa: SLF001
    saved = session.store.get("test-live-match")
    assert saved["ctsOverrides"] == {"gengar": {"item": "focussash"}}
    assert saved["ctsBelief"] == {"gengar": {"p": 1.0}}
    assert saved["decisions"][0]["ctsBelief"] == {"gengar": {"p": 1.0}}


def test_a_missing_port_stops_the_capture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Before the follow-up fix the worker logged the error and kept taking frames.
    from pokeuraou.engine_client import EngineUnavailable

    def no_port(*args: object, **kwargs: object) -> None:
        raise EngineUnavailable("no exe")

    monkeypatch.setattr(live_capture, "run_winrt_ocr_batch", _fake_ocr(""))
    session = _session(tmp_path)
    session.active = True
    monkeypatch.setattr(session, "_process_turn_boundary", no_port)
    session._submit("boundary", _snap(1.0))  # noqa: SLF001
    session.drain()
    status = session.status()
    assert status["active"] is False
    assert status["portError"] == "no exe"
    import numpy as np

    with pytest.raises(EngineUnavailable):
        session.ingest_frame(np.zeros((1080, 1920, 3), dtype=np.uint8), 5.0)
    # A new start tries the port again instead of reporting active with a port error.
    started = session.configure()
    assert started.get("portError") is None
    assert session.status()["portError"] is None
