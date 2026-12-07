"""Promote a model that passed its adoption gate into `data/models/` and `configs/shipped.json`.

The gate is the SPRT of `configs/shipped.json` for the model's kind (`gates.value` or
`gates.q`; a `vpq` model replaces the value net, so it takes `gates.vpq` when the registry
has one and `gates.value` otherwise), run by `tools/match_queue.py --gate KIND`. A promotion
needs that run's `sprt.json` to say H1 under a test at least as strict as the gate (elo0 and
elo1 no lower, alpha no higher), and the run not to have been stopped by a failed worker
(`workers.json`). A run whose stop the AIVAT test drove (``aivat.drive`` "aivat") is
refused; a shadow is not.

    uv run python tools/promote.py --kind value --model a.pt a-s1.pt --name value-mc8 \\
        --sprt data/matches/gate-mc8                # dry run: prints what it would do
    uv run python tools/promote.py ... --apply      # copies and rewrites configs/shipped.json
    uv run python tools/promote.py --kind vpq --regulation regmd \\
        --model vpq-a.pt vpq-b.pt --name vpq-md3 --sprt data/matches/gate-md3 --apply

`--regulation` (a format id or an alias such as `regmd` / `M-D`) writes the entry under
``regulations[<format id>]`` instead of the top level; the registry's own default
regulation is the top level. Each model file is read (torch-free, `pokeuraou.ckptinfo`)
and must be a checkpoint of `--kind`, trained on the target regulation's vocabulary, and,
for an ensemble, of one architecture; `--no-check-model` skips that, and
`--allow-regulation-mismatch` takes a model trained on another regulation (one whose
vocabulary the target extends, as `q-mc6` under M-D).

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
#: The gate a kind falls back to when the registry has none of its own.
GATE_FALLBACK = {"vpq": "value"}
#: Config keys that are training settings, not architecture: an ensemble's seeds may differ.
TRAINING_KEYS = frozenset({
    "seed", "split_seed", "lr", "epochs", "batch_size", "patience", "ema_decay", "swa_from",
    "pct_start", "weight_decay", "keep", "average", "dropout", "encoder_dropout",
    "aux_weight", "aux_targets",
})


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


def gate_for(kind: str, gates: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """``(gate name, gate)`` for `kind`: its own, else its fallback (`GATE_FALLBACK`)."""
    for name in (kind, GATE_FALLBACK.get(kind)):
        if name is not None and name in gates:
            return name, gates[name]
    raise Refused(f"the registry has no {kind!r} gate"
                  + (f" nor a {GATE_FALLBACK[kind]!r} one" if kind in GATE_FALLBACK else ""))


def check_gate(kind: str, gate: dict[str, Any], record_path: Path) -> dict[str, Any]:
    """The `sprt.json` at `record_path`, if it passes `gate`; `Refused` otherwise."""
    if not record_path.exists():
        raise Refused(f"no SPRT record at {record_path}")
    state = json.loads(record_path.read_bytes().decode("utf-8"))
    if (state.get("aivat") or {}).get("drive") == "aivat":
        # The run stopped where the AIVAT test said, which is not an approved promotion gate:
        # whatever the trinomial test reads at that point does not pass. A shadow is fine.
        raise Refused(f"{record_path}: the run was stopped by the AIVAT test (aivat.drive "
                      "'aivat'), which is not approved as a promotion gate")
    decision = state.get("decision")
    if decision != "H1":
        raise Refused(f"{record_path}: decision {decision!r}, not H1 -- the gate was not passed")
    registered = state.get("registered") or {}
    try:
        elo0, elo1 = float(registered["elo0"]), float(registered["elo1"])
        alpha = float(registered["alpha"])
    except (KeyError, TypeError, ValueError) as error:
        raise Refused(f"{record_path}: no registered elo0/elo1/alpha ({error!r})") from error
    eps = 1e-9
    weaker = []
    if elo0 < float(gate["elo0"]) - eps:
        weaker.append(f"elo0 {elo0:+g} below the gate's {float(gate['elo0']):+g}")
    if elo1 < float(gate["elo1"]) - eps:
        weaker.append(f"elo1 {elo1:+g} below the gate's {float(gate['elo1']):+g}")
    if alpha > float(gate["alpha"]) + eps:
        weaker.append(f"alpha {alpha:g} above the gate's {float(gate['alpha']):g}")
    if weaker:
        raise Refused(f"{record_path}: the registered test is weaker than the {kind} gate: "
                      + "; ".join(weaker))
    run_record = record_path.parent / RUN_RECORD
    if run_record.exists():
        run = json.loads(run_record.read_bytes().decode("utf-8"))
        if run.get("stoppedForFailures"):
            raise Refused(f"{run_record}: the run stopped for failed workers "
                          f"({run['stoppedForFailures']}); its decision is not an answer")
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


def target_scope(registry: dict[str, Any], regulation: str | None) -> tuple[str, str | None]:
    """``(format id, regulations key or None for the top level)``."""
    default = str(registry["regulation"])
    if regulation is None:
        fmt = default
    else:
        try:
            fmt = shipped.resolve_format_id(regulation, registry)
        except ValueError as error:
            raise Refused(str(error)) from error
    if fmt == default:
        if fmt in (registry.get("regulations") or {}):
            raise Refused(f"{fmt} is the registry's default and also has an override entry; "
                          "which one a promotion means is ambiguous -- edit by hand")
        return fmt, None
    return fmt, fmt


def current_entry(registry: dict[str, Any], kind: str, scope: str | None) -> Any:  # noqa: ANN401
    if scope is None:
        return registry.get(kind)
    return ((registry.get("regulations") or {}).get(scope) or {}).get(kind)


def plan(args: argparse.Namespace) -> dict[str, Any]:
    """Everything the promotion would do, checked; nothing written."""
    models = [Path(m) for m in args.model]
    missing = [str(m) for m in models if not m.is_file()]
    if missing:
        raise Refused(f"no such model file: {missing}")
    if args.kind not in ENSEMBLE_KINDS and len(models) != 1:
        raise Refused(f"a {args.kind} promotion is one model, got {len(models)}")
    registry = shipped.load_shipped(args.shipped_file)
    format_id, scope = target_scope(registry, args.regulation)
    gate_name, gate = gate_for(args.kind, registry["gates"])
    infos = ([] if args.no_check_model
             else check_models(args.kind, models, format_id, args.allow_regulation_mismatch))
    state = None
    if args.force:
        verdict = "skipped (--force)"
    else:
        if args.sprt is None:
            raise Refused("--sprt is required unless --force")
        state = check_gate(gate_name, gate, sprt_record(args.sprt))
        verdict = (f"H1 after {state.get('pairs')} pairs, LLR {float(state.get('llr', 0.0)):+.3f}, "
                   f"registered ({state['registered']['elo0']:+g}, {state['registered']['elo1']:+g})"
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
    if scope is None:
        updated[args.kind] = entry
    else:
        updated.setdefault("regulations", {}).setdefault(scope, {})[args.kind] = entry
    return {"registry": registry, "updated": updated, "copies": copies, "verdict": verdict,
            "state": state, "format_id": format_id, "scope": scope, "infos": infos,
            "new_entry": scope is not None and scope not in (registry.get("regulations") or {})}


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
    where = (f"regulations[{done['scope']}]" if done["scope"] is not None else "top level")
    lines = [f"promote {args.kind} ({done['format_id']}, {where}): SPRT {done['verdict']}"]
    if done["new_entry"]:
        lines.append(f"  new regulation entry {done['scope']} (other kinds fall back to the defaults)")
    for info in done["infos"]:
        lines.append(f"  checked {Path(info.path).name}: {info.kind}, {info.regulation}, "
                     f"vocab {info.vocab_fingerprint}")
    if args.no_check_model:
        lines.append("  model check skipped (--no-check-model)")
    for item in done["copies"]:
        action = "copy" if item["copy"] else "already there"
        lines.append(f"  {item['source']} -> {item['target']} ({action})")
        lines.append(f"    sha256 {item['sha256']}")
    before = current_entry(done["registry"], args.kind, done["scope"])
    after = current_entry(done["updated"], args.kind, done["scope"])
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
                    "default: the top level")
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
