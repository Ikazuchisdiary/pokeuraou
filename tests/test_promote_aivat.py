"""`tools/promote.py --allow-aivat`: a calibrated time_match AIVAT-driven H1 passes the gate.

The default stays strict (an AIVAT-driven run is refused; `tests/test_sprt_aivat.py` pins
that). With the flag, every guard has its own refusal here, and the clean record is the
positive control: each refusal changes one thing in it.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from pokeuraou import shipped, sprt

from ._harness import load_tool


@pytest.fixture
def promote():  # noqa: ANN201
    return load_tool("promote")


def _gate() -> dict[str, float]:
    elo0, elo1, alpha, beta = shipped.gate_params("value")
    return {"elo0": elo0, "elo1": elo1, "alpha": alpha, "beta": beta}


def _clean_state() -> dict:
    """The sprt.json of a time_match run the AIVAT test stopped at H1, as `StopWhenDecided`
    writes one (real registrations), with calibrated-looking statistics."""
    g = _gate()
    test = sprt.Sprt(g["elo0"], g["elo1"], alpha=g["alpha"], beta=g["beta"])
    normal = sprt.NormalSprt(g["elo0"], g["elo1"], alpha=g["alpha"], beta=g["beta"])
    registered = json.loads(json.dumps(normal.registration()))
    return {
        "registered": test.registration(),
        "decision": None,
        "pairs": 220,
        "llr": 1.2,
        "aivat": {
            "registered": registered, "drive": "aivat", "decision": "H1",
            "shadowStoppedAtPair": 220, "pairs": 220, "llr": registered["bounds"][1] + 0.1,
            "varFloored": False, "ratio": 0.31,
            "zC": 0.4, "zCResumed": -1.1, "zA0": 1.9, "zA1": -0.7,
            "correctedElo": {"mean": 0.52, "elo": 14.0, "low": 3.1, "high": 24.9},
        },
    }


def _write(directory: Path, state: dict, tool: str | None = "time_match") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "sprt.json"
    record.write_bytes(json.dumps(state).encode())
    if tool is not None:
        (directory / "settings.json").write_bytes(json.dumps({"tool": tool}).encode())
    return record


@pytest.fixture
def world(tmp_path: Path) -> dict[str, Path]:
    registry = tmp_path / "shipped.json"
    shipped.save_shipped(shipped.load_shipped(), registry)
    models = tmp_path / "models"
    models.mkdir()
    cand = tmp_path / "cand"
    cand.mkdir()
    for name in ("a.pt", "b.pt"):
        (cand / name).write_bytes(name.encode())
    return {"registry": registry, "models": models, "cand": cand, "match": tmp_path / "match"}


def _argv(world: dict[str, Path], *extra: str) -> list[str]:
    return ["--kind", "value", "--model", str(world["cand"] / "a.pt"), str(world["cand"] / "b.pt"),
            "--no-check-model", "--shipped-file", str(world["registry"]),
            "--models-dir", str(world["models"]), "--sprt", str(world["match"]), *extra]


def _mutated(edit) -> dict:  # noqa: ANN001
    state = _clean_state()
    edit(state)
    return state


def test_an_aivat_driven_run_is_refused_by_default(promote, world, capsys) -> None:  # noqa: ANN001
    _write(world["match"], _clean_state())
    assert promote.main(_argv(world, "--apply")) == 1
    err = capsys.readouterr().err
    assert "aivat.drive" in err and "--allow-aivat" in err
    assert list(world["models"].iterdir()) == []


def test_allow_aivat_accepts_a_clean_time_match_run(promote, world, capsys) -> None:  # noqa: ANN001
    _write(world["match"], _clean_state())
    assert promote.main(_argv(world, "--allow-aivat", "--apply")) == 0, capsys.readouterr().err
    out = capsys.readouterr().out
    assert "AIVAT-driven H1 accepted" in out and "applied" in out
    assert (world["models"] / "a.pt").exists()
    # The same run without --allow-aivat is the control: it was refused above.


def test_the_audit_lines_name_the_test_the_elo_and_the_bias_z(promote, world, capsys) -> None:  # noqa: ANN001
    _write(world["match"], _clean_state())
    assert promote.main(_argv(world, "--allow-aivat")) == 0
    out = capsys.readouterr().out
    assert "AIVAT normal GSPRT" in out and "not the trinomial test" in out
    assert "H1 after 220 pairs" in out and "LLR" in out
    assert "AIVAT Elo 14.0 [3.1, 24.9]" in out and "variance ratio 0.310" in out
    assert "C +0.40, C resumed -1.10, A0 +1.90, A1 -0.70" in out
    assert "|z| <= 3" in out and "calibration: not run" in out


def test_allow_aivat_leaves_a_shadow_run_on_the_trinomial_gate(promote, world, capsys) -> None:  # noqa: ANN001
    state = _clean_state()
    state["aivat"]["drive"] = "trinomial"
    state["decision"] = "H1"
    _write(world["match"], state, tool=None)
    assert promote.main(_argv(world, "--allow-aivat")) == 0
    out = capsys.readouterr().out
    assert "H1 after 220 pairs" in out and "AIVAT-driven" not in out


@pytest.mark.parametrize(("name", "edit", "why"), [
    ("h0", lambda s: s["aivat"].update(decision="H0"), "decided 'H0'"),
    ("undecided", lambda s: s["aivat"].update(decision=None), "decided None"),
    ("llr below the bound",
     lambda s: s["aivat"].update(llr=s["aivat"]["registered"]["bounds"][1] - 0.5),
     "below its upper bound"),
    ("floor engaged", lambda s: s["aivat"].update(varFloored=True), "variance floor engaged"),
    ("high zC", lambda s: s["aivat"].update(zC=3.4), "C +3.40"),
    ("high negative zA1", lambda s: s["aivat"].update(zA1=-3.01), "A1 -3.01"),
    ("high resumed z", lambda s: s["aivat"].update(zCResumed=4.0), "C resumed +4.00"),
    ("no bias z", lambda s: s["aivat"].update(zC=None, zCResumed=None, zA0=None, zA1=None),
     "no bias z"),
    ("within burn-in", lambda s: s["aivat"].update(pairs=30), "within its burn-in"),
    ("weaker aivat elo0", lambda s: s["aivat"]["registered"].update(elo0=-5.0), "elo0"),
    ("weaker aivat elo1", lambda s: s["aivat"]["registered"].update(elo1=5.0), "elo1"),
    ("weaker aivat alpha", lambda s: s["aivat"]["registered"].update(alpha=0.1), "alpha"),
    ("weaker aivat beta", lambda s: s["aivat"]["registered"].update(beta=0.2), "beta"),
    ("short burn-in", lambda s: s["aivat"]["registered"].update(burnIn=5), "burn-in"),
    ("floor switched off", lambda s: s["aivat"]["registered"].update(relVarFloor=0.0),
     "variance floor"),
    ("weaker trinomial registration", lambda s: s["registered"].update(elo0=-5.0),
     "weaker than the value gate"),
])
def test_allow_aivat_refuses_each_unsafe_record(promote, world, capsys, name, edit, why) -> None:  # noqa: ANN001
    _write(world["match"], _mutated(edit))
    assert promote.main(_argv(world, "--allow-aivat", "--apply")) == 1, name
    assert why in capsys.readouterr().err, name
    assert list(world["models"].iterdir()) == []


def test_allow_aivat_refuses_a_match_queue_run(promote, world, capsys) -> None:  # noqa: ANN001
    # match_queue writes no settings.json "tool": and one that names another tool is refused.
    for tool in (None, "match_queue"):
        _write(world["match"], _clean_state(), tool=tool)
        if tool is None:
            (world["match"] / "settings.json").unlink(missing_ok=True)
        assert promote.main(_argv(world, "--allow-aivat", "--apply")) == 1
        assert "time_match" in capsys.readouterr().err
    assert list(world["models"].iterdir()) == []


def test_the_bias_limit_is_configurable_and_reported(promote, world, capsys) -> None:  # noqa: ANN001
    state = _mutated(lambda s: s["aivat"].update(zC=3.4))
    _write(world["match"], state)
    assert promote.main(_argv(world, "--allow-aivat")) == 1
    assert promote.main(_argv(world, "--allow-aivat", "--max-bias-z", "3.5")) == 0
    assert "|z| <= 3.5" in capsys.readouterr().out
    assert promote.main(_argv(world, "--allow-aivat", "--max-bias-z", "1.5")) == 1


def test_a_run_stopped_for_failures_is_refused_even_with_allow_aivat(promote, world, capsys) -> None:  # noqa: ANN001
    _write(world["match"], _clean_state())
    (world["match"] / "workers.json").write_bytes(
        json.dumps({"stoppedForFailures": "1 worker failed"}).encode())
    assert promote.main(_argv(world, "--allow-aivat")) == 1
    assert "failed workers" in capsys.readouterr().err


def test_the_aivat_only_flags_need_allow_aivat(promote, world) -> None:  # noqa: ANN001
    _write(world["match"], _clean_state())
    for flags in (["--calibrate", "10"], ["--max-bias-z", "2"]):
        with pytest.raises(SystemExit):
            promote.main(_argv(world, *flags))


def test_force_still_skips_the_gate_without_audit(promote, world, capsys) -> None:  # noqa: ANN001
    code = promote.main(["--kind", "value", "--model", str(world["cand"] / "a.pt"),
                         str(world["cand"] / "b.pt"), "--no-check-model", "--force",
                         "--shipped-file", str(world["registry"]),
                         "--models-dir", str(world["models"])])
    assert code == 0
    assert "skipped (--force)" in capsys.readouterr().out


def test_calibration_gate_uses_the_replay_bands(promote, world, monkeypatch, capsys) -> None:  # noqa: ANN001
    """--calibrate N: realised alpha/beta inside 0.2x..1.5x of the registered passes; a
    collapsed (0%) or inflated one is refused. The replay itself is stubbed (it is
    `tools/sprt_replay.py`'s, tested there); the band logic is promote's."""
    import sys

    _write(world["match"], _clean_state())
    results = iter([{"alpha": 0.05, "beta": 0.045}, {"alpha": 0.0, "beta": 0.05},
                    {"alpha": 0.05, "beta": 0.09}])

    class _Pair:
        raw = 0.5
        corrected = 0.5

    sys.path.insert(0, str(promote.ROOT / "tools"))
    try:
        import sprt_replay
    finally:
        sys.path.remove(str(promote.ROOT / "tools"))
    monkeypatch.setattr(sprt_replay, "corrected_pairs", lambda _d: [_Pair(), _Pair(), _Pair()])
    seen = {}

    def fake(cor, elo0, elo1, **kw):  # noqa: ANN001, ANN202
        seen.update(kw)
        return copy.deepcopy(next(results))

    monkeypatch.setattr(sprt_replay, "calibrate", fake)
    assert promote.main(_argv(world, "--allow-aivat", "--calibrate", "2000")) == 0
    out = capsys.readouterr().out
    assert "calibration (2000 paths" in out and "alpha 5.0%" in out
    assert seen["runs"] == 2000 and seen["burn"] == sprt.AIVAT_BURN_IN
    assert promote.main(_argv(world, "--allow-aivat", "--calibrate", "2000")) == 1
    assert "alpha 0.0% outside" in capsys.readouterr().err
    assert promote.main(_argv(world, "--allow-aivat", "--calibrate", "2000")) == 1
    assert "beta 9.0% outside" in capsys.readouterr().err
