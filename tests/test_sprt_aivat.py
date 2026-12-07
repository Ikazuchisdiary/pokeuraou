"""Phase 2-B: the normal GSPRT on AIVAT-corrected pairs (`sprt.NormalSprt`), how a match's
records are read for it (`PairTail(aivat=True)`), the shadow and the driven stop
(`StopWhenDecided`, `time_match.Monitor`), a resume, and `tools/sprt_replay.py --aivat`.

- the live test fed pair by pair is the replay's whole path (`llr_normal_path`), burn-in
  included: zero through pair 30, so the earliest stop is pair 31;
- a corrected score is never clamped, and one game in both seats is exactly a half;
- a shadow test never stops a run; an AIVAT-driven one stops where its shadow decided,
  and the trinomial decision (what `tools/promote.py` reads) stays the raw pairs';
- a resumed run replays to the same state and refuses another registration.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pokeuraou import sprt

from ._harness import load_tool

# ------------------------------------------------------------------ the normal test


def test_the_live_test_is_the_replays_path_burn_in_included() -> None:
    rng = np.random.default_rng(3)
    scores = rng.normal(0.53, 0.3, size=300)  # unclamped, as corrected pairs are
    path = sprt.llr_normal_path(scores, 0.0, 10.0)
    test = sprt.NormalSprt(0.0, 10.0)
    for k, x in enumerate(scores):
        test.add(float(x))
        assert test.llr == pytest.approx(path[k], rel=1e-9, abs=1e-12)
    assert sprt.AIVAT_BURN_IN == 30
    assert np.all(path[:30] == 0.0) and path[30] != 0.0
    # The formula at the last pair, by hand: population variance, fishtest's LLR_alt2.
    s0, s1 = sprt.expected_score(0.0), sprt.expected_score(10.0)
    n, mean, var = len(scores), scores.mean(), scores.var(ddof=0)
    assert path[-1] == pytest.approx(n * (s1 - s0) * (2 * mean - s0 - s1) / (2 * var), rel=1e-12)
    # Many paths at once are each path alone.
    two = sprt.llr_normal_path(np.stack([scores, scores[::-1]]), 0.0, 10.0)
    np.testing.assert_allclose(two[1], sprt.llr_normal_path(scores[::-1], 0.0, 10.0), rtol=1e-12)


def test_a_run_of_identical_scores_holds_the_ratio_at_zero() -> None:
    test = sprt.NormalSprt(0.0, 10.0, burn=0)
    for _ in range(50):
        test.add(0.75)
    assert test.llr == 0.0 and test.decision is None
    assert np.all(sprt.llr_normal_path(np.full(50, 0.75), 0.0, 10.0, 0) == 0.0)


def test_the_registration_names_what_was_fixed() -> None:
    reg = sprt.NormalSprt(0.0, 10.0, reference_leaf="gen9", samples="exact").registration()
    for key in ("rule", "elo0", "elo1", "alpha", "beta", "bounds", "burnIn", "referenceLeaf",
                "qSource", "samples"):
        assert key in reg
    assert reg["burnIn"] == 30 and reg["referenceLeaf"] == "gen9"


def test_a_corrected_seat_is_never_clamped_and_a_swapped_game_is_a_half() -> None:
    block = {"C": -0.25, "A": -0.05, "A0": -0.02, "A1": -0.03, "CR": 0.0}
    assert sprt.corrected_seat(1.0, True, block) == pytest.approx(1.3)
    assert sprt.corrected_seat(0.0, False, block) == pytest.approx(-0.3)
    # One game in both seats: the tested arm won it at side 0 and lost it at side 1.
    pair = sprt.corrected_pair(0, {0: (1.0, block), 1: (0.0, block)})
    assert pair.raw == 0.5 and pair.corrected == 0.5
    assert pair.cluster["C"] == pytest.approx(-0.5)


# ------------------------------------------------------------------ records


def _line(game: int, seat: int, won: bool, luck: float | None) -> bytes:
    """A record in `write_game`'s layout, ``aivat`` after the provenance tail."""
    outcome = float(won) if seat == 0 else float(not won)
    game_ = {"outcome": outcome, "decisions": [], "provenance": {"seat": f"arm = side {seat}"},
             "gameIndex": game, "seatIndex": seat}
    if luck is not None:
        game_["aivat"] = {"C": luck, "CR": 0.0, "A": 0.0, "A0": 0.0, "A1": 0.0,
                          "status": {"exact": 3, "corrected": 2}}
    return (json.dumps(game_) + "\n").encode()


def _games(count: int, edge: float = 0.08, seed: int = 7) -> list[tuple[int, int, bool, float]]:
    """(game, seat, tested won, luck in side 0's units): the outcome is mostly luck, which
    the correction takes out, plus the tested arm's edge."""
    rng = np.random.default_rng(seed)
    out = []
    for game in range(count):
        for seat in (0, 1):
            luck = float(rng.uniform(-0.45, 0.45))
            side0 = 0.5 + luck + (edge if seat == 0 else -edge) + rng.normal(0, 0.05) > 0.5
            out.append((game, seat, bool(side0) if seat == 0 else not side0, luck))
    return out


def _write(directory: Path, games: list, *, with_aivat: bool = True, files: int = 3) -> None:
    handles = [(directory / f"games-worker{w}.jsonl").open("ab") for w in range(files)]
    try:
        for k, (game, seat, won, luck) in enumerate(games):
            handles[k % files].write(_line(game, seat, won, luck if with_aivat else None))
    finally:
        for handle in handles:
            handle.close()


class _Queue:
    def __init__(self, resolved: set[int]) -> None:
        self._resolved = resolved

    def resolved(self) -> set[int]:
        return set(self._resolved)


def test_the_tail_reads_the_terms_and_refuses_a_record_without_them(tmp_path: Path) -> None:
    _write(tmp_path, _games(5))
    tail = sprt.PairTail(tmp_path, aivat=True)
    tail.poll()
    pair = tail.corrected(0)
    assert pair is not None and pair.raw == tail.pair(0)
    assert pair.status == {"exact": 6, "corrected": 4}
    bare = tmp_path / "bare"
    bare.mkdir()
    _write(bare, _games(2), with_aivat=False)
    sprt.PairTail(bare).poll()  # a plain reading does not need them
    with pytest.raises(ValueError, match="aivat"):
        sprt.PairTail(bare, aivat=True).poll()


def _monitor(directory: Path, drive: str = "trinomial") -> sprt.StopWhenDecided:
    return sprt.StopWhenDecided(directory, sprt.Sprt(0, 10), record=directory / "sprt.json",
                                shadow=sprt.NormalSprt(0, 10, reference_leaf="x"), drive=drive)


def test_a_shadow_never_stops_the_run_and_a_driven_one_stops_where_it_decided(tmp_path: Path) -> None:
    games = _games(1200)
    _write(tmp_path, games)
    resolved = set(range(2 * 1200))
    shadow = _monitor(tmp_path)
    reason = shadow(_Queue(resolved))
    state = shadow.state()
    assert reason is not None and reason.startswith("SPRT(")
    block = state["aivat"]
    assert block["shadowStoppedAtPair"] is not None, "positive control: the corrected test decides"
    assert block["shadowStoppedAtPair"] < state["pairs"], "the correction did not shorten the run"
    assert block["ratio"] < 0.8 and block["coverage"]["exact"] > 0
    driven = _monitor(tmp_path, drive="aivat")
    reason = driven(_Queue(resolved))
    assert reason is not None and reason.startswith("AIVAT normal SPRT")
    dstate = driven.state()
    assert dstate["pairs"] == block["shadowStoppedAtPair"] == dstate["aivat"]["pairs"]
    assert dstate["aivat"]["decision"] == block["decision"]
    # What promote.py reads is the trinomial test's own decision on the raw pairs.
    assert dstate["decision"] == driven.test.decision
    assert dstate["registered"] == sprt.Sprt(0, 10).registration()
    # The trails are the replay's paths.
    raw = [p.raw for p in driven.corrected_pairs]
    cor = [p.corrected for p in driven.corrected_pairs]
    np.testing.assert_allclose(dstate["aivat"]["llrTrail"],
                               np.round(sprt.llr_normal_path(cor, 0, 10), 4), atol=1e-4)
    np.testing.assert_allclose(dstate["llrTrail"],
                               np.round(sprt.llr(sprt.cumulative_counts(raw), 0, 10), 4), atol=1e-4)


def test_a_resumed_run_replays_to_the_same_state_and_keeps_its_registration(tmp_path: Path) -> None:
    games = _games(400, edge=0.0)
    _write(tmp_path, games)
    whole = _monitor(tmp_path)
    whole(_Queue(set(range(800))))
    resumed = _monitor(tmp_path)
    resumed.load_existing(whole.state())
    resumed.consume_existing(set(range(800)))
    for key in ("pairs", "llr", "llrTrail", "decision"):
        assert resumed.state()[key] == whole.state()[key]
        assert resumed.state()["aivat"][key] == whole.state()["aivat"][key]
    other = sprt.StopWhenDecided(tmp_path, sprt.Sprt(0, 10),
                                 shadow=sprt.NormalSprt(0, 10, burn=10, reference_leaf="x"))
    with pytest.raises(ValueError, match="aivat test"):
        other.load_existing(whole.state())
    with pytest.raises(ValueError, match="aivat: registered, now off"):
        sprt.StopWhenDecided(tmp_path, sprt.Sprt(0, 10)).load_existing(whole.state())
    with pytest.raises(ValueError, match="drive"):
        _monitor(tmp_path, drive="aivat").load_existing(whole.state())
    with pytest.raises(ValueError):
        sprt.StopWhenDecided(tmp_path, sprt.Sprt(0, 10), drive="aivat")


def test_the_promotion_gate_reads_the_trinomial_decision_only(tmp_path: Path) -> None:
    """`tools/promote.py` checks the record's top-level decision and registration: an
    AIVAT block that says H1 beside a trinomial test that has not decided passes nothing."""
    promote = load_tool("promote")
    state = {"registered": sprt.Sprt(0, 10).registration(), "decision": None,
             "aivat": {"decision": "H1", "registered": sprt.NormalSprt(0, 10).registration()}}
    record = tmp_path / "sprt.json"
    record.write_bytes(json.dumps(state).encode())
    gate = {"elo0": 0.0, "elo1": 10.0, "alpha": 0.05}
    with pytest.raises(promote.Refused):
        promote.check_gate("value", gate, record)


@pytest.mark.parametrize(("drive", "passes"), [("aivat", False), ("trinomial", True)])
def test_the_promotion_gate_refuses_an_aivat_driven_run(
        tmp_path: Path, drive: str, passes: bool) -> None:
    """Even with a trinomial H1: the AIVAT test chose where the run stopped. A shadow run
    (drive "trinomial") passes on its own decision."""
    promote = load_tool("promote")
    state = {"registered": sprt.Sprt(0, 10).registration(), "decision": "H1",
             "aivat": {"drive": drive, "decision": "H1",
                       "registered": sprt.NormalSprt(0, 10).registration()}}
    record = tmp_path / "sprt.json"
    record.write_bytes(json.dumps(state).encode())
    gate = {"elo0": 0.0, "elo1": 10.0, "alpha": 0.05}
    if passes:
        assert promote.check_gate("value", gate, record) == json.loads(record.read_bytes())
    else:
        with pytest.raises(promote.Refused, match="aivat.drive"):
            promote.check_gate("value", gate, record)


# ------------------------------------------------------------------ time_match


@pytest.fixture(scope="module")
def time_match():  # noqa: ANN201
    return load_tool("time_match")


def _tm_lines(pairs: int, *, edge: float = 0.08, seed: int = 5) -> list[bytes]:
    out = []
    games = _games(pairs, edge=edge, seed=seed)
    for game, seat, won, luck in games:
        # A time match's pair p plays game 0 with the tested condition on side 0.
        out.append((json.dumps({
            "pair": game, "game": seat, "testedSide": seat, "endReason": "wipeout",
            "testedScore": float(won), "seconds": 10.0,
            "moves": [{"seconds": 1.0}], "aivat": {"C": luck, "CR": 0.0, "A": 0.0, "A0": 0.0,
                                                   "A1": 0.0, "status": {"exact": 2},
                                                   "seconds": 0.01},
        }) + "\n").encode())
    return out


def test_the_time_match_monitor_feeds_the_shadow_in_pair_order(time_match, tmp_path: Path) -> None:  # noqa: ANN001
    lines = _tm_lines(600)
    (tmp_path / "games-worker0.jsonl").write_bytes(b"".join(lines[0::2]))
    (tmp_path / "games-worker1.jsonl").write_bytes(b"".join(lines[1::2]))
    shadow = time_match.Monitor(tmp_path, 0, sprt.Sprt(0, 10),
                                shadow=sprt.NormalSprt(0, 10, reference_leaf="x"))
    reason = shadow(_Queue(set(range(600))))
    state = shadow.state()
    assert reason is None or reason.startswith("SPRT(")
    assert state["aivat"]["shadowStoppedAtPair"] is not None
    driven = time_match.Monitor(tmp_path, 0, sprt.Sprt(0, 10),
                                shadow=sprt.NormalSprt(0, 10, reference_leaf="x"), drive="aivat")
    reason = driven(_Queue(set(range(600))))
    assert reason is not None and reason.startswith("AIVAT normal SPRT")
    assert driven.state()["aivat"]["pairs"] == state["aivat"]["shadowStoppedAtPair"]
    assert driven.stopped_at == state["aivat"]["shadowStoppedAtPairIndex"]
    summary = time_match.aivat_summary([json.loads(x) for x in lines], (0.0, 10.0))
    assert summary["pairs"] == 600 and summary["ratio"] < 0.8
    assert summary["cost"]["ofReads"] == pytest.approx(0.01)


def test_the_flags_and_the_settings(time_match) -> None:  # noqa: ANN001
    base = ["--arm", "a:seconds=1,clock=count", "--arm", "b:seconds=2,clock=count", "--out", "x",
            "--pairs", "1"]
    with pytest.raises(SystemExit):
        time_match.parse_args([*base, "--sprt-aivat"])
    with pytest.raises(SystemExit):
        time_match.parse_args([*base, "--aivat", "--aivat-leaf", "other"])
    args = time_match.parse_args([*base, "--sprt", "0", "10", "--sprt-aivat"])
    assert args.aivat
    got = time_match.aivat_settings(args, [Path("v.pt")])
    assert got["drive"] == "aivat" and got["burnIn"] == 30 and got["leaf"] == "tested"
    test = time_match.normal_test(args, [Path("v.pt")])
    assert test is not None and test.registration()["referenceLeaf"] == got["leafName"]
    assert time_match.normal_test(time_match.parse_args(base), [Path("v.pt")]) is None


@pytest.mark.parametrize("drive", ["trinomial", "aivat"])
def test_a_decided_time_match_monitor_ignores_the_pairs_that_arrive_after(
        time_match, tmp_path: Path, drive: str) -> None:  # noqa: ANN001
    lines = _tm_lines(900)
    games = tmp_path / "games-worker0.jsonl"
    games.write_bytes(b"".join(lines[:1200]))
    monitor = time_match.Monitor(tmp_path, 0, sprt.Sprt(0, 10),
                                 shadow=sprt.NormalSprt(0, 10, reference_leaf="x"), drive=drive)
    assert monitor(_Queue(set(range(600)))) is not None, "positive control: the run decides"
    frozen = json.loads(json.dumps(monitor.state()))
    saved = (tmp_path / "sprt.json").read_bytes()
    next_pair = monitor.next
    with games.open("ab") as handle:
        handle.write(b"".join(lines[1200:]))
    assert monitor(_Queue(set(range(900)))) is None
    assert monitor.state() == frozen
    assert monitor.next == next_pair
    monitor.save()
    assert (tmp_path / "sprt.json").read_bytes() == saved


def test_the_summarys_replay_uses_the_runs_alpha_and_beta(
        time_match, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: ANN001
    extra = {"conditions": ["a", "b"], "fallbacks": [0, 0], "memoryStops": 0, "turns": 5,
             "peak": {"rssGb": 1.0, "leastFreeGb": 1.0, "gpuGb": 1.0}}
    parsed = [{**json.loads(x), **extra} for x in _tm_lines(900)]
    (tmp_path / "games-worker0.jsonl").write_bytes(
        "".join(json.dumps(ln) + "\n" for ln in parsed).encode())
    pairs, _left = time_match.timematch.corrected_pair_scores(parsed)
    path = sprt.llr_normal_path([pairs[i].corrected for i in sorted(pairs)], 0.0, 10.0)
    stops = {}
    for rate in (0.2, 0.001):
        got = time_match.aivat_summary(parsed, (0.0, 10.0), alpha=rate, beta=rate)["replay"]
        want = sprt.first_crossing(path, *sprt.bounds(rate, rate))
        assert (got["pairs"], got["decision"], got["llr"]) == (want.pairs, want.decision, want.llr)
        stops[rate] = got["pairs"]
    assert stops[0.001] > stops[0.2], "positive control: the bounds move the stop"
    # `summary` hands the run's rates on to that replay.
    monkeypatch.setattr(time_match.timematch, "move_profile", lambda lines, name: {})
    arm = type("Arm", (), {"name": "a"})()
    monitor = time_match.Monitor(tmp_path, 0, None)
    got = time_match.summary(tmp_path, arm, arm, monitor, {}, aivat=True, bounds=(0.0, 10.0),
                             alpha=0.001, beta=0.001)
    assert got["aivat"]["replay"]["pairs"] == stops[0.001]


# ------------------------------------------------------------------ the replay


def test_the_replay_reads_a_time_match_and_calibrates(tmp_path: Path) -> None:
    replay = load_tool("sprt_replay")
    (tmp_path / "settings.json").write_bytes(b'{"tool": "time_match"}\n')
    (tmp_path / "games-worker0.jsonl").write_bytes(b"".join(_tm_lines(300)))
    out = tmp_path / "report.json"
    replay.main(["--aivat", str(tmp_path), "--bounds", "0", "10", "--bootstrap", "40",
                 "--calibrate", "40", "--calibrate-cap", "400", "--json", str(out)])
    report = json.loads(out.read_bytes())[str(tmp_path)]
    assert report["pairs"] == 300 and report["ratio"] < 0.8
    row = report["replays"][0]
    assert set(row["bootstrap"]) == {"raw", "corrected", "recentred"}
    assert 0.0 <= row["calibration"]["alpha"] <= 1.0 and 0.0 <= row["calibration"]["beta"] <= 1.0


@pytest.mark.parametrize("case", ["no raw variance", "no corrected variance"])
def test_the_replay_handles_zero_variance(
        tmp_path: Path, capsys: pytest.CaptureFixture[str], case: str) -> None:
    """A null of identical conditions splits every pair (no raw variance: the ratio is
    None); a correction that removes every difference leaves a ratio of zero."""
    replay = load_tool("sprt_replay")
    lines = []
    for pair in range(40):
        for game in (0, 1):
            if case == "no raw variance":
                won, luck = game == 0, 0.0
            else:
                # The pair is won or lost whole, and the terms are exactly that excess.
                won = pair % 2 == 0
                luck = (0.5 if won else -0.5) * (1.0 if game == 0 else -1.0)
            lines.append(json.dumps({
                "pair": pair, "game": game, "testedSide": game, "endReason": "wipeout",
                "testedScore": float(won),
                "aivat": {"C": luck, "A": 0.0, "status": {"exact": 1}},
            }) + "\n")
    (tmp_path / "settings.json").write_bytes(b'{"tool": "time_match"}\n')
    (tmp_path / "games-worker0.jsonl").write_bytes("".join(lines).encode())
    out = tmp_path / "report.json"
    replay.main(["--aivat", str(tmp_path), "--bounds", "0", "10", "--bootstrap", "10",
                 "--calibrate", "10", "--calibrate-cap", "100", "--json", str(out)])
    report = json.loads(out.read_bytes())[str(tmp_path)]
    printed = capsys.readouterr().out
    assert report["varCorrected"] == 0.0
    if case == "no raw variance":
        assert report["ratio"] is None
        assert "variance ratio - " in printed and "effective samples x-);" in printed
    else:
        assert report["ratio"] == 0.0
        assert "variance ratio 0.000 " in printed and "effective samples xinf);" in printed

def test_the_calibration_is_near_the_registered_rates_on_normal_pairs() -> None:
    """On well-behaved pairs (normal, the size of corrected ones) the burn-in-30 test's
    realised alpha and beta are near 5%; without a burn-in they are not (IKA-193 §3.3)."""
    replay = load_tool("sprt_replay")
    x = np.random.default_rng(1).normal(0.5, 0.3, size=2000)
    rates = {}
    for burn in (0, 30):
        rates[burn] = replay.calibrate(x, 0.0, 10.0, alpha=0.05, beta=0.05, burn=burn, runs=600,
                                       cap=3000, rng=np.random.default_rng(2))
    assert rates[30]["alpha"] < 0.10 and rates[30]["beta"] < 0.10
    assert rates[0]["alpha"] + rates[0]["beta"] > rates[30]["alpha"] + rates[30]["beta"]


# ------------------------------------------------------------------ match_queue (Part 2)


@pytest.fixture
def pool_file(tmp_path: Path) -> str:
    from .test_poolplay import _variants, _write_pool

    return str(_write_pool(tmp_path / "pool.json", _variants()))


def _queue(monkeypatch, out: Path, pool: str, *argv: str):  # noqa: ANN001, ANN202
    """`match_queue.main` with stand-in servers and workers: (exit code, the `pool_match.py`
    command that wrote the worker config or None, the monitor or None)."""
    import subprocess
    import sys

    from pokeuraou import rustnet

    match_queue = load_tool("match_queue")
    seen: dict = {}

    def fake_run_workers(indices, build, *, monitor, **kwargs) -> int:  # noqa: ANN001, ANN003
        seen["monitor"] = monitor
        return 0

    def fake_config(command, **_kwargs):  # noqa: ANN001, ANN202
        seen["command"] = list(command)
        Path(command[command.index("--rust-config") + 1]).write_bytes(b'{"k": 1}\n')
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(match_queue, "run_workers", fake_run_workers)
    monkeypatch.setattr(rustnet, "server_command", lambda *args, **kwargs: [
        sys.executable, "-c", "print('127.0.0.1:1', flush=True)"])
    monkeypatch.setattr(match_queue.subprocess, "run", fake_config)
    monkeypatch.setattr(sys, "argv", [
        "match_queue.py", "--out", str(out), "--value", "a.pt", "--baseline", "b-s3.pt",
        "--pool", pool, "--hide-bench", "--servers", "1", "--games", "4", *argv, "--"])
    with pytest.raises(SystemExit) as ended:
        match_queue.main()
    return ended.value.code, seen.get("command"), seen.get("monitor")


def _tail(command: list[str]) -> list[str]:
    """The five flags before `--rust-config`, where `match_queue` puts `--aivat`'s."""
    return command[command.index("--rust-config") - 5:command.index("--rust-config")]


def test_match_queue_without_aivat_asks_the_workers_for_nothing_new(monkeypatch, tmp_path: Path,
                                                                    pool_file: str) -> None:  # noqa: ANN001
    code, command, monitor = _queue(monkeypatch, tmp_path / "o", pool_file, "--sprt", "0", "10")
    assert code == 0 and not any(part.startswith("--aivat") for part in command)
    assert monitor.shadow is None and monitor.drive == "trinomial"
    assert "aivat" not in json.loads((tmp_path / "o" / "sprt.json").read_bytes())
    assert '"aivat"' not in (tmp_path / "o" / "run.json").read_bytes().decode()


def test_match_queue_aivat_is_a_shadow_beside_the_trinomial_test(monkeypatch, tmp_path: Path,
                                                                 pool_file: str) -> None:  # noqa: ANN001
    code, command, monitor = _queue(monkeypatch, tmp_path / "o", pool_file, "--sprt", "0", "10", "--aivat")
    assert code == 0
    assert _tail(command) == ["--aivat", "--aivat-samples", "8", "--aivat-chance", "mc"]
    assert isinstance(monitor.shadow, sprt.NormalSprt) and monitor.drive == "trinomial"
    registered = monitor.shadow.registration()
    assert registered["samples"] == 8 and registered["referenceLeaf"] == "b"
    assert registered["burnIn"] == sprt.AIVAT_BURN_IN and registered["qSource"] == "search"
    state = json.loads((tmp_path / "o" / "sprt.json").read_bytes())
    assert state["aivat"]["drive"] == "trinomial" and state["aivat"]["registered"]["samples"] == 8
    manifest = json.loads((tmp_path / "o" / "run.json").read_bytes())
    assert json.dumps(manifest).count('"drive": "shadow"') == 1
    # Without a test the records still carry the terms: no monitor, the workers asked alike.
    code, command, monitor = _queue(monkeypatch, tmp_path / "n", pool_file, "--aivat",
                                    "--aivat-samples", "3", "--aivat-chance", "exact")
    assert code == 0 and monitor is None
    assert "--aivat" in command and command[command.index("--aivat-samples") + 1] == "3"
    assert command[command.index("--aivat-chance") + 1] == "exact"


def test_match_queue_refuses_sprt_aivat_and_promote_refuses_an_aivat_driven_record(
        monkeypatch, tmp_path: Path, pool_file: str) -> None:  # noqa: ANN001
    from pokeuraou import shipped

    # match_queue may not let the AIVAT test drive (sprt.AIVAT_DRIVE_ALLOWED): refused before
    # any worker or record, with or without a registered test.
    for flags in (["--gate", "value"], ["--sprt", "0", "10"], []):
        code, command, monitor = _queue(monkeypatch, tmp_path / "d", pool_file, *flags,
                                        "--sprt-aivat", "--aivat-samples", "4")
        assert code == 2 and command is None and monitor is None, flags
        assert not (tmp_path / "d" / "sprt.json").exists()
    # An AIVAT-driven record (as time_match writes one) still does not pass the gate.
    promote = load_tool("promote")
    elo0, elo1, alpha, beta = shipped.gate_params("value")
    gate = {"elo0": elo0, "elo1": elo1, "alpha": alpha}
    record = tmp_path / "d" / "sprt.json"
    record.parent.mkdir(exist_ok=True)
    driven = sprt.StopWhenDecided(record.parent, sprt.Sprt(elo0, elo1, alpha=alpha, beta=beta),
                                  record=record, shadow=sprt.NormalSprt(elo0, elo1),
                                  drive="aivat")
    driven.save()
    state = json.loads(record.read_bytes())
    assert state["aivat"]["drive"] == "aivat"
    state["decision"] = "H1"
    record.write_bytes(json.dumps(state).encode())
    with pytest.raises(promote.Refused, match="aivat.drive"):
        promote.check_gate("value", gate, record)
    # The control: the same record from a shadow run passes on the trinomial decision.
    code, _, _ = _queue(monkeypatch, tmp_path / "s", pool_file, "--gate", "value", "--aivat")
    shadow_record = tmp_path / "s" / "sprt.json"
    state = json.loads(shadow_record.read_bytes())
    state["decision"] = "H1"
    shadow_record.write_bytes(json.dumps(state).encode())
    assert promote.check_gate("value", gate, shadow_record)["aivat"]["drive"] == "trinomial"


@pytest.mark.parametrize("flags", [
    ["--sprt-aivat"], ["--aivat-samples", "4"], ["--aivat-chance", "exact"],
    ["--aivat", "--aivat-samples", "0"],
])
def test_match_queue_refuses_aivat_flags_without_what_they_need(monkeypatch, tmp_path: Path,
                                                                pool_file: str, flags) -> None:  # noqa: ANN001
    code, command, _ = _queue(monkeypatch, tmp_path / "o", pool_file, *flags)
    assert code == 2 and command is None


def test_match_queue_resume_keeps_the_aivat_registration(monkeypatch, tmp_path: Path,
                                                         pool_file: str) -> None:  # noqa: ANN001
    out = tmp_path / "o"
    code, _, _ = _queue(monkeypatch, out, pool_file, "--sprt", "0", "10", "--aivat")
    assert code == 0
    before = (out / "sprt.json").read_bytes()
    for flags, why in ((["--aivat", "--aivat-samples", "4"], "aivat test"),
                       ([], "aivat: registered, now off")):
        code, command, _ = _queue(monkeypatch, out, pool_file, "--sprt", "0", "10", *flags, "--resume")
        assert why in str(code) and command is None, (flags, code)
        assert (out / "sprt.json").read_bytes() == before
    # --sprt-aivat is refused by the policy guard before the registration is read.
    code, command, _ = _queue(monkeypatch, out, pool_file, "--sprt", "0", "10", "--sprt-aivat",
                              "--resume")
    assert code == 2 and command is None
    assert (out / "sprt.json").read_bytes() == before
    code, command, monitor = _queue(monkeypatch, out, pool_file, "--sprt", "0", "10", "--aivat", "--resume")
    assert code == 0 and monitor.shadow is not None


# ------------------------------------------------------------------ Phase E-1b: the relative
# variance floor and the AIVAT drive policy

S0, S1 = sprt.expected_score(0.0), sprt.expected_score(10.0)


def _near_identical_arms(pairs: int = 40, seed: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Two near-identical arms (the match_queue incident): raw pair scores in {0, 1/2, 1}
    with variance ~0.15, the corrected ones a hair from a half (variance ~1e-6) with a
    tiny downward drift."""
    rng = np.random.default_rng(seed)
    raw = rng.choice(sprt.PAIR_SCORES, size=pairs, p=[0.2, 0.6, 0.2])
    cor = 0.5 - 2e-4 + rng.normal(0.0, 1e-3, size=pairs)
    return raw, cor


def test_a_collapsed_corrected_variance_no_longer_explodes_the_llr() -> None:
    raw, cor = _near_identical_arms()
    assert 0.08 < raw.var() < 0.25 and cor.var() < 5e-6
    # The old test, without the raw variance: one stop's worth of LLR many times over.
    old = sprt.llr_normal_path(cor, 0.0, 10.0)
    assert abs(old[-1]) > 100 and old[-1] < sprt.bounds(0.05, 0.05)[0]
    # The floored test: well inside the bounds, no stop either way.
    new = sprt.llr_normal_path(cor, 0.0, 10.0, raw=raw)
    assert np.all(np.abs(new) < 2)
    assert sprt.first_crossing(new, *sprt.bounds(0.05, 0.05)).decision is None
    # The live test fed pair by pair is the same path, and says the floor engaged.
    live = sprt.NormalSprt(0.0, 10.0)
    for k, (r, c) in enumerate(zip(raw, cor, strict=True)):
        live.add(float(c), raw=float(r))
        assert live.llr == pytest.approx(new[k], rel=1e-9, abs=1e-12)
    assert live.decision is None and live.var_floored
    assert live.var_eff == pytest.approx(sprt.AIVAT_REL_VAR_FLOOR * raw.var(), rel=1e-12)
    assert live.var_raw == pytest.approx(raw.var(), rel=1e-12)
    # By hand: fishtest's LLR_alt2 with the floored variance.
    n, m = len(cor), cor.mean()
    assert new[-1] == pytest.approx(
        n * (S1 - S0) * (2 * m - S0 - S1) / (2 * sprt.AIVAT_REL_VAR_FLOOR * raw.var()), rel=1e-9)
    # Positive control: the same corrected pairs fed without raw scores are the old test.
    bare = sprt.NormalSprt(0.0, 10.0)
    for c in cor:
        bare.add(float(c))
    assert bare.llr == pytest.approx(old[-1], rel=1e-9) and not bare.var_floored
    assert bare.var_raw is None and bare.decision == "H0"
    # A raw score missing for one pair turns the floor off rather than misreading it.
    mixed = sprt.NormalSprt(0.0, 10.0)
    for k, (r, c) in enumerate(zip(raw, cor, strict=True)):
        mixed.add(float(c), raw=None if k == 5 else float(r))
    assert mixed.var_raw is None and mixed.llr == pytest.approx(old[-1], rel=1e-9)


def test_an_exact_cancellation_is_floored_not_held_at_zero() -> None:
    """Corrected pairs all exactly a half: unfloored the ratio is held at zero; floored it
    reads the raw variance's share and the mean's distance from the hypotheses."""
    raw = np.tile([0.0, 0.5, 1.0, 0.5], 10)
    cor = np.full(40, 0.5)
    assert np.all(sprt.llr_normal_path(cor, 0.0, 10.0) == 0.0)
    floored = sprt.llr_normal_path(cor, 0.0, 10.0, raw=raw)
    assert floored[-1] < 0 and abs(floored[-1]) < 2


@pytest.mark.parametrize("ratio", [0.16, 0.25, 0.40, 0.051, 1.0])
def test_the_floor_changes_nothing_in_the_real_regime(ratio: float) -> None:
    var_raw = 0.15
    var_corr = ratio * var_raw
    assert sprt.effective_aivat_variance(var_corr, var_raw) == var_corr
    assert not sprt.aivat_variance_floored(var_corr, var_raw)
    # Bit for bit, on a whole path whose corrected/raw ratio sits in that band.
    rng = np.random.default_rng(int(ratio * 1000))
    raw = rng.choice(sprt.PAIR_SCORES, size=400, p=[0.2, 0.6, 0.2])
    noise = rng.normal(0.0, 1.0, size=400)
    cor = 0.5 + (noise - noise.mean()) / noise.std() * np.sqrt(ratio * raw.var())
    with_raw = sprt.llr_normal_path(cor, 0.0, 10.0, raw=raw)
    without = sprt.llr_normal_path(cor, 0.0, 10.0)
    assert with_raw[-1] == without[-1]


def test_effective_variance_edges() -> None:
    assert sprt.AIVAT_REL_VAR_FLOOR == 0.05
    assert sprt.effective_aivat_variance(1e-6, 0.15) == pytest.approx(0.0075)
    assert sprt.effective_aivat_variance(1e-6) == 1e-6
    assert sprt.effective_aivat_variance(0.0) == sprt.VAR_FLOOR
    for bad in (None, 0.0, -1.0, float("nan"), float("inf")):
        assert sprt.effective_aivat_variance(1e-6, bad) == 1e-6
        assert not sprt.aivat_variance_floored(1e-6, bad)
    assert sprt.effective_aivat_variance(1e-6, 0.15, rel_floor=0.0) == 1e-6
    # The old positional callers of normal_llr are unchanged.
    assert float(sprt.normal_llr(40, 0.49, 1e-6, 0.0, 10.0)) == pytest.approx(
        40 * (S1 - S0) * (2 * 0.49 - S0 - S1) / 2e-6)
    with pytest.raises(ValueError, match="rel_floor"):
        sprt.NormalSprt(0.0, 10.0, rel_floor=1.0)
    with pytest.raises(ValueError, match="shape"):
        sprt.llr_normal_path([0.5, 0.5], 0.0, 10.0, raw=[0.5])


def test_the_registration_and_the_record_name_the_floor(tmp_path: Path) -> None:
    assert sprt.NormalSprt(0.0, 10.0).registration()["relVarFloor"] == sprt.AIVAT_REL_VAR_FLOOR
    games = _games(60, edge=0.0)
    _write(tmp_path, games)
    monitor = _monitor(tmp_path)
    monitor(_Queue(set(range(120))))
    block = monitor.state()["aivat"]
    raw = np.asarray([p.raw for p in monitor.corrected_pairs])
    cor = np.asarray([p.corrected for p in monitor.corrected_pairs])
    # The live test was fed the raw scores, so its path is the floored replay's.
    np.testing.assert_allclose(block["llrTrail"],
                               np.round(sprt.llr_normal_path(cor, 0, 10, raw=raw), 4), atol=1e-4)
    assert block["varRawLive"] == pytest.approx(raw.var(), rel=1e-9)
    assert block["varEff"] == pytest.approx(
        sprt.effective_aivat_variance(cor.var(), raw.var()), rel=1e-9)
    assert block["varFloored"] is False  # this luck-driven synthetic match is the real regime
    stats = sprt.aivat_statistics(monitor.corrected_pairs)
    assert stats["varFloored"] is False and stats["varEff"] == stats["varCorrected"]


def test_the_aivat_drive_policy() -> None:
    assert frozenset({"time_match"}) == sprt.AIVAT_DRIVE_ALLOWED
    with pytest.raises(ValueError, match="only for time_match.*--aivat"):
        sprt.validate_aivat_flags("match_queue", aivat=True, sprt_aivat=True)
    with pytest.raises(ValueError, match="not allowed in match_queue"):
        sprt.validate_aivat_flags("match_queue", aivat=False, sprt_aivat=True, gate="value",
                                  registered=True)
    sprt.validate_aivat_flags("time_match", aivat=True, sprt_aivat=True)
    sprt.validate_aivat_flags("time_match", aivat=False, sprt_aivat=True, registered=True)
    with pytest.raises(ValueError, match="needs --sprt or --gate"):
        sprt.validate_aivat_flags("time_match", aivat=True, sprt_aivat=True, registered=False)
    # The shadow is everywhere's.
    for tool in ("match_queue", "time_match", "pool_match"):
        sprt.validate_aivat_flags(tool, aivat=True, sprt_aivat=False, registered=False)


def test_match_queue_refuses_sprt_aivat_and_keeps_the_shadow(monkeypatch, tmp_path: Path,
                                                             pool_file: str) -> None:  # noqa: ANN001
    import contextlib
    import io

    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        code, command, monitor = _queue(monkeypatch, tmp_path / "r", pool_file, "--sprt", "0",
                                        "10", "--aivat", "--sprt-aivat")
    assert code == 2 and command is None and monitor is None
    assert "--sprt-aivat is not allowed in match_queue" in err.getvalue()
    assert not (tmp_path / "r" / "sprt.json").exists()
    code, command, monitor = _queue(monkeypatch, tmp_path / "s", pool_file, "--sprt", "0", "10",
                                    "--aivat")
    assert code == 0 and "--aivat" in command and monitor.drive == "trinomial"
    assert monitor.shadow is not None


def test_sprt_replay_reads_the_raw_scores_for_the_floor(tmp_path: Path, capsys) -> None:  # noqa: ANN001
    """A queued match of near-identical arms: the replay says the floor engaged, and the
    unfloored replay (--rel-floor 0) is the old explosion."""
    raw, cor = _near_identical_arms(pairs=60)
    lines = []
    for game in range(len(raw)):
        # Seat outcomes giving the raw pair score; the luck C makes the corrected seats
        # average to cor[game]: corrected = raw - (C_side0 - C_side1) / 2.
        won0, won1 = {0.0: (False, False), 0.5: (True, False), 1.0: (True, True)}[float(raw[game])]
        shift = raw[game] - cor[game]
        for seat, won in ((0, won0), (1, won1)):
            line = json.loads(_line(game, seat, won, shift if seat == 0 else -shift))
            lines.append((json.dumps(line) + "\n").encode())
    (tmp_path / "games-worker0.jsonl").write_bytes(b"".join(lines))
    replay = load_tool("sprt_replay")
    out = tmp_path / "r.json"
    replay.main(["--aivat", "--bounds", "0", "10", "--json", str(out), str(tmp_path)])
    printed = capsys.readouterr().out
    assert "ENGAGED" in printed
    report = json.loads(out.read_bytes())[str(tmp_path)]
    assert report["varFloored"] is True
    np.testing.assert_allclose([p for p in (report["rawMean"],)], [raw.mean()], atol=1e-12)
    normal = report["replays"][0]["normal"]
    assert normal["decision"] is None and abs(normal["llr"]) < 2
    replay.main(["--aivat", "--bounds", "0", "10", "--rel-floor", "0", "--json", str(out),
                 str(tmp_path)])
    old = json.loads(out.read_bytes())[str(tmp_path)]["replays"][0]["normal"]
    assert old["decision"] == "H0" and old["pairs"] == sprt.AIVAT_BURN_IN + 1
