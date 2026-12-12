"""Promote a model that passed its adoption gate into `data/models/` and `configs/shipped.json`.

The gate is the SPRT of `configs/shipped.json` for the model's kind (`gates.value`,
`gates.q` or `gates.vpq`), run by `tools/match_queue.py --gate KIND`. A promotion
needs that run's `sprt.json` to say H1 under a test at least as strict as the gate (elo0 and
elo1 no lower, alpha no higher), and the run not to have been stopped by a failed worker
(`workers.json`). A run whose stop the AIVAT test drove (``aivat.drive`` "aivat") is
refused unless `--allow-aivat` governs it (below); a shadow is not.

`--allow-aivat` accepts a `time_match.py --sprt-aivat` run (never a `match_queue` one:
`sprt.AIVAT_DRIVE_ALLOWED`) whose normal GSPRT on the AIVAT-corrected pairs said H1, and
only when all of these hold: `settings.json` names ``tool`` "time_match"; the AIVAT test's
registration is at least as strict as the gate (elo0, elo1 no lower, alpha and beta no
higher) with the burn-in and relative variance floor no weaker than `sprt`'s defaults; the
test read more pairs than its burn-in and its LLR is past the upper bound; the relative
variance floor did not engage (`aivat.varFloored`); every available pair-clustered bias z
(``zC``, ``zCResumed``, ``zA0``, ``zA1``) has |z| <= `--max-bias-z` (default 3). With
`--calibrate N` it also replays N redrawn paths (`sprt_replay.calibrate`, cap 5000) and
needs the realised alpha and beta within 0.2x..1.5x of the registered rates; the
calibration stays off by default so a promotion is not slowed.

    uv run python tools/promote.py --kind value --model a.pt a-s1.pt --name value-mc8 \\
        --sprt data/matches/gate-mc8                # dry run: prints what it would do
    uv run python tools/promote.py ... --apply      # copies and rewrites configs/shipped.json
    uv run python tools/promote.py --kind vpq --regulation regmd \\
        --model vpq-a.pt vpq-b.pt --name vpq-md3 --sprt data/matches/gate-md3 --apply

A promotion always writes ``regulations[<format id>][<kind>]``: `--regulation` (a format id
or an alias such as `regmd` / `M-D`) names it, and without it the registry's
``defaultRegulation``. The regulation must already have an entry (a new regulation's entry
is written by hand, with every key). A native model replaces an ``inherits[<kind>]``
provenance note; a model taken with `--allow-regulation-mismatch` keeps it.

Each model file is read (torch-free, `pokeuraou.ckptinfo`) and must be a checkpoint of
`--kind`, trained on the target regulation's vocabulary, and, for an ensemble, of one
architecture; `--no-check-model` skips that, and `--allow-regulation-mismatch` takes a model
trained on another regulation (one whose vocabulary the target extends, as `q-mc6` under M-D).

`--force` skips the gate (for a registry repair, not a promotion). Nothing is overwritten: a
destination that exists with other bytes stops the promotion.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokeuraou import shipped  # noqa: E402
from pokeuraou.ckptinfo import CheckpointError, CheckpointInfo, inspect_checkpoint  # noqa: E402
from pokeuraou.workqueue import RUN_RECORD  # noqa: E402

KINDS = ("value", "q", "vpq")
#: Kinds shipped as an ensemble list (`NAME.pt`, `NAME-s1.pt`, ...); the rest are one file.
ENSEMBLE_KINDS = ("value", "vpq")
#: Config keys that are training settings, not architecture: an ensemble's seeds may differ.
TRAINING_KEYS = frozenset({
    "seed", "split_seed", "lr", "epochs", "batch_size", "patience", "ema_decay", "swa_from",
    "pct_start", "weight_decay", "keep", "average", "dropout", "encoder_dropout",
    "aux_weight", "aux_targets",
})
#: `--allow-aivat`: the largest |z| a pair-clustered bias test may show (``--max-bias-z``).
MAX_BIAS_Z = 3.0
#: `--calibrate`: realised alpha / beta must lie in [LOW, HIGH] x the registered rate. The
#: lower bound catches a collapsed variance (0% error rates), the upper a miscalibrated test.
CALIBRATION_LOW, CALIBRATION_HIGH = 0.2, 1.5
CALIBRATION_CAP = 5000
BIAS_KEYS = (("zC", "C"), ("zCResumed", "C resumed"), ("zA0", "A0"), ("zA1", "A1"))


class Refused(Exception):
    """The promotion is refused; the message says why."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def destinations(kind: str, models: list[Path], models_dir: Path, name: str | None) -> list[Path]:
    """Where each model goes: `NAME.pt`, then `NAME-s1.pt`, `NAME-s2.pt`... for the seeds of an
    ensemble; the source file names when no name is given."""
    if name is None:
        targets = [models_dir / model.name for model in models]
    else:
        stem = name[:-3] if name.endswith(".pt") else name
        targets = [models_dir / (f"{stem}.pt" if i == 0 else f"{stem}-s{i}.pt")
                   for i in range(len(models))]
    if len({t.name for t in targets}) != len(targets):
        raise Refused(f"two models would land on the same file: {[t.name for t in targets]}")
    return targets


def registry_path(path: Path) -> str:
    """A model path as the registry keeps it: relative to the repository, POSIX separators."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def sprt_record(path: Path) -> Path:
    path = Path(path)
    return path / "sprt.json" if path.is_dir() else path


def _weaker(registered: dict[str, Any], gate: dict[str, Any], keys: tuple[str, ...]) -> list[str]:
    """How `registered` is weaker than `gate`: elo0/elo1 below it, alpha/beta above it."""
    eps = 1e-9
    out = []
    for key in keys:
        if key not in gate:
            continue
        have, want = float(registered[key]), float(gate[key])
        if key in ("elo0", "elo1") and have < want - eps:
            out.append(f"{key} {have:+g} below the gate's {want:+g}")
        if key in ("alpha", "beta") and have > want + eps:
            out.append(f"{key} {have:g} above the gate's {want:g}")
    return out


def _fmt_z(value: Any) -> str:  # noqa: ANN401
    return "-" if value is None else f"{float(value):+.2f}"


def check_aivat_drive(kind: str, gate: dict[str, Any], record_path: Path, state: dict[str, Any],
                      *, max_bias_z: float = MAX_BIAS_Z, calibrate: int = 0) -> list[str]:
    """`--allow-aivat`: whether the AIVAT-driven run `state` passes; `Refused` otherwise.
    Returns the audit lines (what was read and what it said)."""
    from pokeuraou import sprt

    aivat = state["aivat"]
    settings_path = record_path.parent / "settings.json"
    tool = None
    if settings_path.exists():
        tool = json.loads(settings_path.read_bytes().decode("utf-8")).get("tool")
    if tool not in sprt.AIVAT_DRIVE_ALLOWED:
        raise Refused(f"{record_path}: an AIVAT-driven run passes only from "
                      f"{sorted(sprt.AIVAT_DRIVE_ALLOWED)}, settings.json says tool {tool!r}")
    if aivat.get("decision") != "H1":
        raise Refused(f"{record_path}: the AIVAT test decided {aivat.get('decision')!r}, "
                      "not H1 -- the gate was not passed")
    reg = aivat.get("registered") or {}
    try:
        for key in ("elo0", "elo1", "alpha", "beta", "burnIn", "relVarFloor"):
            float(reg[key])
        lower, upper = (float(b) for b in reg["bounds"])
    except (KeyError, TypeError, ValueError) as error:
        raise Refused(f"{record_path}: no registered AIVAT test ({error!r})") from error
    weaker = _weaker(reg, gate, ("elo0", "elo1", "alpha", "beta"))
    if float(reg["burnIn"]) < sprt.AIVAT_BURN_IN:
        weaker.append(f"burn-in {reg['burnIn']} below {sprt.AIVAT_BURN_IN}")
    if float(reg["relVarFloor"]) < sprt.AIVAT_REL_VAR_FLOOR:
        weaker.append(f"relative variance floor {reg['relVarFloor']} below "
                      f"{sprt.AIVAT_REL_VAR_FLOOR}")
    if weaker:
        raise Refused(f"{record_path}: the registered AIVAT test is weaker than the {kind} gate: "
                      + "; ".join(weaker))
    pairs = int(aivat.get("pairs") or 0)
    if pairs <= int(reg["burnIn"]) or pairs < sprt.AIVAT_BURN_IN:
        raise Refused(f"{record_path}: the AIVAT test read {pairs} pairs, within its burn-in "
                      f"({reg['burnIn']})")
    llr = float(aivat.get("llr", 0.0))
    if llr < upper:
        raise Refused(f"{record_path}: AIVAT LLR {llr:+.3f} is below its upper bound {upper:+.3f}")
    if aivat.get("varFloored"):
        raise Refused(f"{record_path}: the relative variance floor engaged (the corrected "
                      "variance collapsed below it); the AIVAT LLR is not trusted")
    zs = {name: aivat.get(key) for key, name in BIAS_KEYS}
    available = {name: float(z) for name, z in zs.items() if z is not None}
    if not available:
        raise Refused(f"{record_path}: no bias z is recorded; the correction is unchecked")
    bad = {name: z for name, z in available.items() if not abs(z) <= max_bias_z}
    if bad:
        raise Refused(f"{record_path}: bias |z| above {max_bias_z:g}: "
                      + ", ".join(f"{name} {z:+.2f}" for name, z in bad.items()))
    elo = aivat.get("correctedElo") or {}
    ratio = aivat.get("ratio")
    lines = [
        f"gate test: AIVAT normal GSPRT (time_match, aivat.drive 'aivat'), not the trinomial "
        f"test; H1 after {pairs} pairs, LLR {llr:+.3f} (bounds {lower:+.3f}, {upper:+.3f}), "
        f"registered ({float(reg['elo0']):+g}, {float(reg['elo1']):+g}) alpha {float(reg['alpha']):g}"
        f" beta {float(reg['beta']):g}, burn-in {reg['burnIn']}, floor {reg['relVarFloor']}",
        f"AIVAT Elo {elo.get('elo')} [{elo.get('low')}, {elo.get('high')}] (95%), variance "
        f"ratio {'-' if ratio is None else f'{float(ratio):.3f}'}, relative variance floor "
        "not engaged",
        "bias z (limit |z| <= " + f"{max_bias_z:g}): "
        + ", ".join(f"{name} {_fmt_z(zs[name])}" for _key, name in BIAS_KEYS),
    ]
    if calibrate > 0:
        lines.append(_calibration(record_path.parent, reg, calibrate))
    else:
        lines.append("calibration: not run (pass --calibrate N, e.g. 2000, to replay it)")
    return lines


def _calibration(directory: Path, reg: dict[str, Any], runs: int) -> str:
    """Replays the run's corrected pairs under H0 and H1 (`sprt_replay.calibrate`); `Refused`
    when a realised error rate leaves [CALIBRATION_LOW, CALIBRATION_HIGH] x the registered."""
    import numpy as np

    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import sprt_replay
    finally:
        sys.path.remove(str(ROOT / "tools"))
    pairs = sprt_replay.corrected_pairs(directory)
    if len(pairs) < 2:
        raise Refused(f"{directory}: {len(pairs)} corrected pair(s) on disk; cannot calibrate")
    raw = np.asarray([p.raw for p in pairs])
    cor = np.asarray([p.corrected for p in pairs])
    alpha, beta = float(reg["alpha"]), float(reg["beta"])
    got = sprt_replay.calibrate(
        cor, float(reg["elo0"]), float(reg["elo1"]), alpha=alpha, beta=beta,
        burn=int(reg["burnIn"]), runs=runs, cap=CALIBRATION_CAP, rng=np.random.default_rng(89),
        raw=raw, rel_floor=float(reg["relVarFloor"]))
    out_of_band = [
        f"{name} {got[name]:.1%} outside {CALIBRATION_LOW:g}x..{CALIBRATION_HIGH:g}x of {want:.1%}"
        for name, want in (("alpha", alpha), ("beta", beta))
        if not CALIBRATION_LOW * want <= got[name] <= CALIBRATION_HIGH * want
    ]
    if out_of_band:
        raise Refused(f"{directory}: AIVAT calibration failed ({runs} paths): "
                      + "; ".join(out_of_band))
    return (f"calibration ({runs} paths of {CALIBRATION_CAP}): alpha {got['alpha']:.1%}, beta "
            f"{got['beta']:.1%} (registered {alpha:.0%} / {beta:.0%}; band "
            f"{CALIBRATION_LOW:g}x..{CALIBRATION_HIGH:g}x)")


def check_gate(kind: str, gate: dict[str, Any], record_path: Path, *, allow_aivat: bool = False,
               max_bias_z: float = MAX_BIAS_Z, calibrate: int = 0,
               audit: list[str] | None = None) -> dict[str, Any]:
    """The `sprt.json` at `record_path`, if it passes `gate`; `Refused` otherwise. An
    AIVAT-driven run passes only with `allow_aivat` and `check_aivat_drive`'s conditions
    (the `audit` list collects what it read)."""
    if not record_path.exists():
        raise Refused(f"no SPRT record at {record_path}")
    state = json.loads(record_path.read_bytes().decode("utf-8"))
    aivat_driven = (state.get("aivat") or {}).get("drive") == "aivat"
    if aivat_driven and not allow_aivat:
        # The run stopped where the AIVAT test said, which is not an approved promotion gate
        # by default: whatever the trinomial test reads at that point does not pass.
        raise Refused(f"{record_path}: the run was stopped by the AIVAT test (aivat.drive "
                      "'aivat'), which is not approved as a promotion gate (a calibrated "
                      "time_match run may pass with --allow-aivat)")
    if not aivat_driven:
        decision = state.get("decision")
        if decision != "H1":
            raise Refused(f"{record_path}: decision {decision!r}, not H1 -- the gate was not "
                          "passed")
    registered = state.get("registered") or {}
    try:
        elo0, elo1 = float(registered["elo0"]), float(registered["elo1"])
        alpha = float(registered["alpha"])
    except (KeyError, TypeError, ValueError) as error:
        raise Refused(f"{record_path}: no registered elo0/elo1/alpha ({error!r})") from error
    weaker = _weaker({"elo0": elo0, "elo1": elo1, "alpha": alpha}, gate, ("elo0", "elo1", "alpha"))
    if weaker:
        raise Refused(f"{record_path}: the registered test is weaker than the {kind} gate: "
                      + "; ".join(weaker))
    run_record = record_path.parent / RUN_RECORD
    if run_record.exists():
        run = json.loads(run_record.read_bytes().decode("utf-8"))
        if run.get("stoppedForFailures"):
            raise Refused(f"{run_record}: the run stopped for failed workers "
                          f"({run['stoppedForFailures']}); its decision is not an answer")
    if aivat_driven:
        lines = check_aivat_drive(kind, gate, record_path, state, max_bias_z=max_bias_z,
                                  calibrate=calibrate)
        if audit is not None:
            audit.extend(lines)
    return state


def architecture(info: CheckpointInfo) -> dict[str, Any]:
    """The checkpoint's config without training settings (`TRAINING_KEYS`)."""
    out: dict[str, Any] = {}
    for key, value in info.config.items():
        out[key] = ({k: v for k, v in value.items() if k not in TRAINING_KEYS}
                    if isinstance(value, dict) else value)
    return out


def check_models(kind: str, models: list[Path], format_id: str,
                 allow_mismatch: bool) -> list[CheckpointInfo]:
    """Each model read as a checkpoint of `kind`; one architecture and vocabulary across an
    ensemble; trained on `format_id` unless `allow_mismatch`."""
    infos: list[CheckpointInfo] = []
    for model in models:
        try:
            info = inspect_checkpoint(model)
        except CheckpointError as error:
            raise Refused(f"{model}: {error}") from error
        if info.kind != kind:
            raise Refused(f"{model} is a {info.kind!r} checkpoint, not {kind!r}")
        if info.regulation != format_id and not allow_mismatch:
            raise Refused(f"{model} was trained on {info.regulation}, not {format_id} "
                          "(pass --allow-regulation-mismatch for a vocabulary the target extends)")
        infos.append(info)
    first = infos[0]
    for info in infos[1:]:
        if info.vocab_fingerprint != first.vocab_fingerprint:
            raise Refused(f"ensemble vocabularies differ: {first.path} {first.vocab_fingerprint}, "
                          f"{info.path} {info.vocab_fingerprint}")
        if architecture(info) != architecture(first):
            raise Refused(f"ensemble architectures differ: {first.path} and {info.path}")
    return infos


def target_format(registry: dict[str, Any], regulation: str | None) -> str:
    """The format id whose ``regulations`` entry the promotion writes."""
    if regulation is None:
        return shipped.default_regulation(registry)
    try:
        fmt = shipped.resolve_format_id(regulation, registry)
    except ValueError as error:
        raise Refused(str(error)) from error
    if fmt not in registry["regulations"]:
        raise Refused(f"the registry has no entry for {fmt}: add regulations[{fmt!r}] by hand "
                      "with every key (value, q, pool, expandedPool) first")
    return fmt


def current_entry(registry: dict[str, Any], kind: str, format_id: str) -> Any:  # noqa: ANN401
    return registry["regulations"][format_id].get(kind)


def plan(args: argparse.Namespace) -> dict[str, Any]:
    """Everything the promotion would do, checked; nothing written."""
    models = [Path(m) for m in args.model]
    missing = [str(m) for m in models if not m.is_file()]
    if missing:
        raise Refused(f"no such model file: {missing}")
    if args.kind not in ENSEMBLE_KINDS and len(models) != 1:
        raise Refused(f"a {args.kind} promotion is one model, got {len(models)}")
    registry = shipped.load_shipped(args.shipped_file)
    format_id = target_format(registry, args.regulation)
    gate_name, gate = args.kind, registry["gates"][args.kind]
    infos = ([] if args.no_check_model
             else check_models(args.kind, models, format_id, args.allow_regulation_mismatch))
    state = None
    audit: list[str] = []
    if args.force:
        verdict = "skipped (--force)"
    else:
        if args.sprt is None:
            raise Refused("--sprt is required unless --force")
        state = check_gate(gate_name, gate, sprt_record(args.sprt), allow_aivat=args.allow_aivat,
                           max_bias_z=args.max_bias_z, calibrate=args.calibrate, audit=audit)
        if audit:
            verdict = f"AIVAT-driven H1 accepted (--allow-aivat), {gate_name} gate"
        else:
            verdict = (f"H1 after {state.get('pairs')} pairs, LLR "
                       f"{float(state.get('llr', 0.0)):+.3f}, registered "
                       f"({state['registered']['elo0']:+g}, {state['registered']['elo1']:+g})"
                       f", {gate_name} gate")
    targets = destinations(args.kind, models, Path(args.models_dir), args.name)
    copies = []
    for source, target in zip(models, targets, strict=True):
        digest = sha256(source)
        same_file = target.exists() and source.resolve() == target.resolve()
        if target.exists() and not same_file:
            existing = sha256(target)
            if existing != digest:
                raise Refused(f"{target} exists with other bytes (sha256 {existing[:16]}...): "
                              "choose another --name")
        copies.append({"source": source, "target": target, "sha256": digest,
                       "copy": not target.exists()})
    paths = [registry_path(c["target"]) for c in copies]
    entry: str | list[str] = paths if args.kind in ENSEMBLE_KINDS else paths[0]
    updated = copy.deepcopy(registry)
    target = updated["regulations"][format_id]
    target[args.kind] = entry
    dropped = None
    inherits = target.get("inherits") or {}
    if args.kind in inherits and not args.allow_regulation_mismatch and not args.no_check_model:
        # A model verified native to this regulation no longer needs the inherited provenance note.
        dropped = inherits.pop(args.kind)
        if not inherits:
            del target["inherits"]
    return {"registry": registry, "updated": updated, "copies": copies, "verdict": verdict,
            "state": state, "format_id": format_id, "infos": infos, "dropped_inherit": dropped,
            "audit": audit}


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    shutil.copy2(source, temporary)
    os.replace(temporary, target)


def apply(args: argparse.Namespace, done: dict[str, Any]) -> None:
    shipped_file = Path(args.shipped_file or shipped.SHIPPED_PATH)
    if args.backup_dir is not None:
        backup = Path(args.backup_dir)
        backup.mkdir(parents=True, exist_ok=True)
        shutil.copy2(shipped_file, backup / f"{shipped_file.stem}.before.json")
        for item in done["copies"]:
            _copy(item["source"], backup / item["target"].name)
    for item in done["copies"]:
        if item["copy"]:
            _copy(item["source"], item["target"])
        if sha256(item["target"]) != item["sha256"]:
            raise Refused(f"{item['target']}: the copy's sha256 differs from its source")
    shipped.save_shipped(done["updated"], shipped_file)


def report(args: argparse.Namespace, done: dict[str, Any]) -> str:
    where = f"regulations[{done['format_id']}]"
    lines = [f"promote {args.kind} ({done['format_id']}, {where}): SPRT {done['verdict']}"]
    lines.extend(f"  {line}" for line in done["audit"])
    if done["dropped_inherit"] is not None:
        lines.append(f"  drops inherits[{args.kind}] ({done['dropped_inherit']}): the model is "
                     "this regulation's own")
    for info in done["infos"]:
        lines.append(f"  checked {Path(info.path).name}: {info.kind}, {info.regulation}, "
                     f"vocab {info.vocab_fingerprint}")
    if args.no_check_model:
        lines.append("  model check skipped (--no-check-model)")
    for item in done["copies"]:
        action = "copy" if item["copy"] else "already there"
        lines.append(f"  {item['source']} -> {item['target']} ({action})")
        lines.append(f"    sha256 {item['sha256']}")
    before = current_entry(done["registry"], args.kind, done["format_id"])
    after = current_entry(done["updated"], args.kind, done["format_id"])
    lines.append(f"  shipped {args.kind}: {json.dumps(before)} -> {json.dumps(after)}")
    if args.backup_dir is not None:
        lines.append(f"  backup: {args.backup_dir}")
    lines.append("  applied" if args.apply else "  dry run: nothing written (pass --apply)")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=KINDS, required=True)
    ap.add_argument("--model", nargs="+", required=True, help="the model file(s) to promote")
    ap.add_argument("--regulation", default=None,
                    help="write under regulations[<format id>] (format id or alias: regmd, M-D); "
                    "default: the registry's defaultRegulation")
    ap.add_argument("--sprt", type=Path, default=None,
                    help="the gate match's directory (or its sprt.json); required unless --force")
    ap.add_argument("--name", default=None,
                    help="destination stem under --models-dir: value-mc8 -> value-mc8.pt, "
                    "value-mc8-s1.pt; default keeps the source file names")
    ap.add_argument("--backup-dir", type=Path, default=None,
                    help="also copy the models and the previous registry here")
    ap.add_argument("--apply", action="store_true",
                    help="copy and rewrite the registry; without it this is a dry run")
    ap.add_argument("--dry-run", action="store_true",
                    help="the default; refuses together with --apply")
    ap.add_argument("--force", action="store_true", help="skip the SPRT gate check")
    ap.add_argument("--allow-aivat", action="store_true",
                    help="accept a time_match run that --sprt-aivat stopped at H1, under the "
                    "guards in the module doc (never a match_queue run)")
    ap.add_argument("--max-bias-z", type=float, default=MAX_BIAS_Z,
                    help="--allow-aivat: the largest |z| of a pair-clustered bias test "
                    "(default %(default)s)")
    ap.add_argument("--calibrate", type=int, default=0, metavar="N",
                    help="--allow-aivat: also replay N redrawn paths under H0 and H1 and require "
                    "the realised alpha/beta near the registered ones (0, the default, skips it)")
    ap.add_argument("--no-check-model", action="store_true",
                    help="do not read the model files as checkpoints of --kind")
    ap.add_argument("--allow-regulation-mismatch", action="store_true",
                    help="accept a model trained on another regulation's vocabulary")
    ap.add_argument("--shipped-file", type=Path, default=None,
                    help="the registry (default configs/shipped.json)")
    ap.add_argument("--models-dir", type=Path, default=ROOT / "data" / "models")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.apply and args.dry_run:
        ap.error("--apply and --dry-run contradict each other")
    if (args.calibrate or args.max_bias_z != MAX_BIAS_Z) and not args.allow_aivat:
        ap.error("--calibrate and --max-bias-z are --allow-aivat's")
    if args.calibrate < 0 or args.max_bias_z <= 0:
        ap.error("--calibrate is at least 0 and --max-bias-z above 0")
    try:
        done = plan(args)
        if args.apply:
            apply(args, done)
    except Refused as error:
        print(f"promote refused: {error}", file=sys.stderr)
        return 1
    print(report(args, done))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
