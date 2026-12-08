"""Writes a teacher's soft targets for every row of an encoded dataset, from several models.

The teacher is the mean of the models' raw logits, and its probability is the sigmoid of
that mean. Averaging logits and not probabilities keeps the identity every value net holds
by construction: each logit is antisymmetric (a position and its mirror get opposite
logits), so their mean is too, and sigmoid(-x) = 1 - sigmoid(x) makes the two
probabilities add up to 1 exactly. A mean of probabilities would keep it as well, but it
would not be the probability of any logit the students are trained against.

The output (``--out``, an ``.npz``) holds, one float32 per row of ``--data`` in its order:

* ``pure``: sigmoid(mean logit), in [0, 1];
* ``blendNN`` for each ``--blend`` a: a x pure + (1 - a) x outcome, e.g. ``blend70`` for 0.7;
* ``mean_logit``: the mean logit itself;
* ``meta_json``: the data and model files (with SHA-256), and on the held-out games of
  ``--split-seed``/``--holdout`` (the split `tools/train_value.py` marks against): the
  spread between the models (per-row standard deviation and pairwise mean absolute
  difference, of logits and of probabilities), each model's log loss, and the log loss of
  the mean of the first K models for K = 1 .. N.

Any key but ``meta_json`` is a target for ``tools/train_value.py --target-file <out>
--target-key <key>``.

    uv run --group learn python tools/make_distill_targets.py \\
        --data data/selfplay-X-encoded.npz --models a.pt b.pt c.pt --out teacher.npz
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokeuraou.atomicfile import replace_atomic  # noqa: E402
from pokeuraou.encode import ENCODING_REVISION, Encoder  # noqa: E402
from pokeuraou.regulation import load_regulation  # noqa: E402
from pokeuraou.value import (  # noqa: E402
    load_dataset,
    load_holdout_pool,
    load_model,
    predict,
    team_pool_split,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sigmoid(x: np.ndarray) -> np.ndarray:
    """float32 sigmoid that stays finite and inside [0, 1] at any logit."""
    x = np.asarray(x, dtype=np.float64)
    return (0.5 * (1.0 + np.tanh(0.5 * x))).astype(np.float32)


def logloss(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def blend_key(alpha: float) -> str:
    """``blend70`` for 0.7; a weight that is not a whole percent keeps its digits."""
    percent = alpha * 100
    if abs(percent - round(percent)) < 1e-9:
        return f"blend{round(percent):02d}"
    return "blend" + f"{alpha:g}".replace(".", "p")


def spread(logits: np.ndarray) -> dict[str, object]:
    """How far apart the models are on these rows. `logits` is (models, rows)."""
    probs = sigmoid(logits)
    out: dict[str, object] = {
        "rows": int(logits.shape[1]),
        "logit_std_mean": float(logits.std(axis=0).mean()) if len(logits) > 1 else 0.0,
        "prob_std_mean": float(probs.std(axis=0).mean()) if len(logits) > 1 else 0.0,
        "pairwise": [],
    }
    for i, j in itertools.combinations(range(len(logits)), 2):
        out["pairwise"].append(
            {
                "models": [i, j],
                "logit_mae": float(np.abs(logits[i] - logits[j]).mean()),
                "prob_mae": float(np.abs(probs[i] - probs[j]).mean()),
            }
        )
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="an encoded .npz (encode_dataset.py)")
    ap.add_argument("--models", type=Path, nargs="+", required=True, help="value models (.pt)")
    ap.add_argument("--out", type=Path, required=True, help="the teacher .npz to write")
    ap.add_argument(
        "--blend", type=float, nargs="*", default=[0.7],
        help="weights a of a x pure + (1 - a) x outcome, each written as blendNN (default 0.7)",
    )
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--split-seed", type=int, default=0, help="held-out games for the report")
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument(
        "--split-method", choices=("hash", "permutation"), default="hash",
        help="as tools/train_value.py --split-method",
    )
    ap.add_argument(
        "--holdout-pool", type=Path, default=None,
        help="report on the games this pool's teams played (a pool file or its name under "
        "data/pool/), in place of --holdout / --split-seed",
    )
    ap.add_argument(
        "--holdout-pool-mode", choices=("any", "both"), default="any",
        help="games where either side, or both sides, is a pool team",
    )
    ap.add_argument("--no-cache", action="store_true", help="as tools/train_value.py --no-cache")
    args = ap.parse_args(argv)
    if any(not 0.0 <= a <= 1.0 for a in args.blend):
        raise SystemExit(f"--blend weights must be in [0, 1], got {args.blend}")
    keys = [blend_key(a) for a in args.blend]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"--blend {args.blend} names the same key twice")

    meta = json.loads(str(np.load(args.data)["meta_json"]))
    revision = meta.get("encoding_revision", 1)
    if revision != ENCODING_REVISION:
        raise SystemExit(
            f"{args.data} was encoded at revision {revision} and this tree encodes at "
            f"{ENCODING_REVISION}; re-run tools/encode_dataset.py"
        )
    encoder = Encoder(load_regulation(meta["format_id"]))
    started = time.perf_counter()
    dataset = load_dataset(args.data, packed=True, cache=not args.no_cache)
    rows = np.arange(len(dataset))
    print(f"{args.data}: {len(dataset):,} rows, {len(np.unique(dataset.game)):,} games", flush=True)
    device = torch.device(args.device)

    logits = np.empty((len(args.models), len(dataset)), dtype=np.float32)
    models = []
    for k, path in enumerate(args.models):
        net, model_meta = load_model(path, encoder)
        net = net.to(device)
        t = time.perf_counter()
        logits[k] = predict(net, dataset, rows, device=device, batch_size=args.batch_size)
        if not np.isfinite(logits[k]).all():
            raise SystemExit(f"{path}: a logit is not finite")
        models.append(
            {
                "path": str(path),
                "sha256": sha256(path),
                "data": model_meta.get("data"),
                "seed": model_meta.get("seed"),
                "split_seed": model_meta.get("split_seed"),
            }
        )
        print(f"  {path}: {time.perf_counter() - t:.1f}s", flush=True)
        del net
        if device.type == "cuda":
            torch.cuda.empty_cache()

    mean_logit = logits.astype(np.float64).mean(axis=0).astype(np.float32)
    pure = sigmoid(mean_logit)
    outcome = dataset.outcome.astype(np.float32)
    targets = {"pure": pure}
    for alpha, key in zip(args.blend, keys, strict=True):
        targets[key] = np.clip(
            (alpha * pure.astype(np.float64) + (1 - alpha) * outcome).astype(np.float32), 0.0, 1.0
        )

    team_report = None
    if args.holdout_pool is None:
        _, val_idx = dataset.split_by_game(args.holdout, args.split_seed, method=args.split_method)
        marked = f"split-method {args.split_method}, split-seed {args.split_seed}"
    else:
        teams, info = load_holdout_pool(args.holdout_pool)
        split = team_pool_split(
            dataset.game, dataset.encoded.species, teams, encoder, mode=args.holdout_pool_mode
        )
        print(f"holdout pool {info['id']}: {info['teams']} teams; {split.describe()}", flush=True)
        if not len(split.val):
            raise SystemExit("--holdout-pool matches no game to report on")
        val_idx = split.val
        team_report = {"pool": info, "rows": split.counts()}
        marked = f"holdout pool {info['id']}, {args.holdout_pool_mode}"
    y = outcome[val_idx]
    held = logits[:, val_idx]
    report = {
        "split_seed": args.split_seed,
        "holdout": args.holdout,
        "split_method": args.split_method if team_report is None else "team-pool",
        **({} if team_report is None else {"team_holdout": team_report}),
        "spread": spread(held),
        "model_logloss": [logloss(sigmoid(held[k]), y) for k in range(len(held))],
        # the mean of the first K models' logits, K = 1 .. N
        "ensemble_logloss": [
            logloss(sigmoid(held[:k].astype(np.float64).mean(axis=0)), y)
            for k in range(1, len(held) + 1)
        ],
        "outcome_rate": float(y.mean()),
    }
    report["targets"] = {
        key: {"mean": float(v.mean()), "holdout_logloss": logloss(v[val_idx], y)}
        for key, v in targets.items()
    }
    out_meta = {
        "data": str(args.data),
        "rows": int(len(dataset)),
        "format_id": meta["format_id"],
        "encoding_revision": revision,
        "models": models,
        "blend": dict(zip(keys, args.blend, strict=True)),
        "teacher": "sigmoid(mean of the models' logits)",
        "holdout_report": report,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(f"{args.out.name}.tmp-{os.getpid()}.npz")
    np.savez(tmp, **targets, mean_logit=mean_logit, meta_json=np.asarray(json.dumps(out_meta)))
    replace_atomic(tmp, args.out)

    print(f"held-out games ({marked}, {len(val_idx):,} rows):")
    sp = report["spread"]
    print(f"  between models: logit std {sp['logit_std_mean']:.4f}, prob std {sp['prob_std_mean']:.4f}")
    for pair in sp["pairwise"]:
        print(
            f"    models {pair['models']}: logit MAE {pair['logit_mae']:.4f}, "
            f"prob MAE {pair['prob_mae']:.4f}"
        )
    for k, (one, ens) in enumerate(
        zip(report["model_logloss"], report["ensemble_logloss"], strict=True), start=1
    ):
        print(f"  K={k}: model {k} log loss {one:.4f}, mean of the first {k}: {ens:.4f}")
    for key, info in report["targets"].items():
        print(f"  {key}: mean {info['mean']:.4f}, log loss against the outcome {info['holdout_logloss']:.4f}")
    print(f"-> {args.out} ({', '.join([*targets, 'mean_logit'])}) in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
