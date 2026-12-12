"""Train a VPQ (`vpq.build_vpq`): the leaf's value and an O(N0 + N1) policy in one net (Milestone 2A-1).

Two kinds of batch share the trunk:

* **Value batches** from an encoded dataset (`--data`, `tools/encode_dataset.py`'s `.npz`): the
  leaf's own loss (`value._batch_loss`: the cross entropy against the outcome or `--target-file`,
  with `--aux-weight` / `--aux-targets` as `tools/train_value.py` takes them).
* **Policy batches** from `q_teach.py`'s shards (`--shards`, with their `feat-*.npz` when the net
  has properties): each view's teaching matrix M is solved once (the port's HiGHS LP, cached in
  `--targets-cache`) for its equilibrium x*, y* and each action's regret, and each side's logits
  are fitted by cross entropy to the dense target ``(1 - lam) x* + lam softmax(-beta regret)``
  (Milestone 0's, `lam` 0.5 and `beta` 100 its sweep's best).
* **Or policy batches from M-SM self-play** (`--policy-data`, `tools/encode_sm_policy.py`'s
  `.npz`, Milestone 2B-2, or `tools/encode_vpq.py`'s `.vpqp`, Phase D-1, read as memory maps):
  each full search's own root equilibrium and regrets, recorded by the game that played them,
  in place of the shards' matrices and their LPs. Exactly one of `--shards` and
  `--policy-data`; the dense target and the loss are the same. Split by the file's
  ``game_id``. A batch is gathered with a few numpy fancy indexes (`policy_arrays`), the next
  one on a worker thread while the current one trains (`Prefetch`).

`--search-value-weight w` fits the value to ``(1 - w) outcome + w v_s`` with ``v_s`` the mean of
the two seats' search values (``searchValue`` and, where recorded, ``foeSearchValue``; both in
side 0's units), on the rows of full searches only (`--search-value-full-only`, the default, when
the dataset records M-SM's ``fullSearch``): KataGo's playout cap, where a fast search's value is
too shallow to teach and its row keeps the outcome alone. Not with `--target-file`.
`--no-search-value-sym` takes ``searchValue`` (side 0's) alone as ``v_s``.

Endgame options, on the rows with at most `--endgame-max-alive` unfainted Pokemon, both sides
together (`value.alive_counts`; default 4): `--endgame-search-weight w'` is those rows' ``w``
(full-search rows only, as above), and `--endgame-loss-weight g` weighs their value cross entropy
``g`` against 1 (a batch's value loss is its weighted mean, `value.endgame_row_weights`; the
auxiliary and policy losses and the held-out scores are not weighted).

Windowing and weighting by game id (every flag optional; unused, the run is the run it was, to
the bit): `--min-game N` trains on games ``>= N`` only; `--game-weight START:END:W` (repeatable;
START or END may be empty, END exclusive, the last range holding a game wins, 1 for the rest, 0
drops the games) weighs the value rows' and the policy views' losses of those games, each batch
loss being a weighted mean (`value._batch_loss`, `policy_loss`) with the weights also scaled to
mean 1 over the training rows; `--search-value-weight-range START:END:W` (repeatable) is
`--search-value-weight`'s ``w`` on those games. A row's ``w`` is, in order of precedence,
`--endgame-search-weight` (endgame rows), the last `--search-value-weight-range` holding its
game, `--search-value-weight`. The split into train and held-out games is made first, on every
game, and none of these flags touch it: the held-out games and their (unweighted) scores are
those of a run without them, and only training shrinks.

Both are split by game, with the same `--holdout` and `--split-seed` (0.15 and 0 by default):
no game gives rows to both sides of a split. `--split-method hash` (the default,
`value.stable_hash_holdout`) holds out the same game ids in both and keeps them as games are
appended; `permutation` is the older split. `--holdout-pool` replaces the game split with a
team-disjoint one (`value.team_pool_split`): validation is the games the pool's teams played,
training the games they did not. A step takes one value batch and, every `--policy-every` steps,
one policy batch weighted
`--policy-weight`; without `--data` an epoch is a pass over the policy batches. `--freeze-trunk`
trains the policy branch alone (the trunk and its value head as they came: a quick probe).

On a CUDA device the value batches run as `value_graph`'s captured step (worker threads gather
each batch into a pinned buffer, one copy, one graph replay) and the policy batches eager between
replays; `--no-cuda-graph` runs every step eager. Each step is the value loss's backward, then
the policy's, one clipping of every gradient and one optimiser step, in both loops.

`--mon-dim`, `--side-dim`, `--head-dim`, `--head-layers` (the trunk's `ValueConfig`) and
`--act-dim`, `--policy-hidden` (the policy branch's `VPQConfig`) size a fresh net; unset, each is
its config's default (or the warm start's). A size a warm start fixes (the trunk's under
`--init-value`, every size under `--init-vpq`) must agree with the file's or the run stops.

Offline-only trunk experiments (`value.ValueConfig`; `rustnet` refuses to export them):
`--trunk-blocks N` (Candidate A: N pre-LN Transformer blocks over the eight Pokemon tokens,
`--trunk-heads`, `--trunk-ffn-mult`) and `--pairwise-relation` (Candidate B: a field FiLM and a
pairwise own x foe relation layer, `--pairwise-dim`). With trunk blocks the policy branch reads
the trunk's tokens without its own attention unless `--policy-attend` says otherwise (the
choice is `VPQConfig.attend`, saved in the file). None of them set: the run is the one before
they existed, bit for bit. `--holdout-pool` gives the team-disjoint held-out set for such an A/B.

`--average ema|swa` (with `--keep last`) writes averaged weights in place of the last epoch's, by
`value.train`'s rules: an EMA of the parameters after every optimiser step (`--ema-decay`), or the
mean of the end-of-epoch parameters from epoch ``ceil(swa_from * epochs)`` (`--swa-from`). Both
loops update the EMA in the same place, after the optimiser and the schedule, outside any graph.
The averaged net's held-out scores go to ``meta["averaged"]``; the last epoch's stay in the history.

    python tools/train_vpq.py --shards <dir>/shards --data data/selfplay-mc-encoded.npz \\
        --init-value data/models/value-mc7.pt --out data/models/vpq-mc1.pt --epochs 30
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

ENCODED = ("species", "ability", "item", "moves", "mon", "mask", "side", "field")

#: The capacity flags: the trunk's (`value.ValueConfig`) and the policy branch's (`vpq.VPQConfig`).
TRUNK_DIMS = ("mon_dim", "side_dim", "head_dim", "head_layers")
POLICY_DIMS = ("act_dim", "policy_hidden")
#: The trunk's offline-only architecture flags (`value.EXPERIMENTAL_DEFAULTS`); set ones join
#: the trunk's config like the capacity flags and must agree with a warm start's.
TRUNK_ARCH = ("trunk_blocks", "trunk_heads", "trunk_ffn_mult", "pairwise_relation", "pairwise_dim")


def log(*parts: Any) -> None:  # noqa: ANN401
    print(time.strftime("%H:%M:%S"), *parts, flush=True)


# --------------------------------------------------------------------------------------
# the policy's targets


def solve_targets(views: Any, reg: Any, cache: Path | None) -> dict[str, list[np.ndarray] | np.ndarray]:  # noqa: ANN401
    """Each view's x*, y*, regrets r0 = v* - M y*, r1 = x* M - v* (clipped at 0) and value, by the
    port's LP; a view whose LP fails keeps the uniform strategies and zero regrets (``ok`` False).
    Read from `cache` when it holds the same views (their count and the matrices' digest)."""
    import hashlib

    from pokeuraou import engine_lp

    digest = hashlib.sha1()
    for cells in views.cells:
        digest.update(np.ascontiguousarray(cells, dtype=np.float32).tobytes())
    key = digest.hexdigest()
    if cache is not None and cache.exists():
        with np.load(cache) as z:
            if str(z["key"]) == key:
                n0 = [len(a) for a in views.acts0]
                n1 = [len(a) for a in views.acts1]
                return {
                    "x": np.split(z["x"], np.cumsum(n0)[:-1]),
                    "y": np.split(z["y"], np.cumsum(n1)[:-1]),
                    "r0": np.split(z["r0"], np.cumsum(n0)[:-1]),
                    "r1": np.split(z["r1"], np.cumsum(n1)[:-1]),
                    "value": z["value"],
                    "ok": z["ok"],
                }
    xs, ys, r0s, r1s = [], [], [], []
    value = np.zeros(len(views), np.float64)
    ok = np.ones(len(views), bool)
    started = time.perf_counter()
    for lo in range(0, len(views), 400):
        mats = [np.asarray(views.cells[i], np.float64) for i in range(lo, min(len(views), lo + 400))]
        for i, (m, got) in enumerate(zip(mats, engine_lp.solve_many(reg, mats), strict=True)):
            if isinstance(got, Exception):
                ok[lo + i] = False
                xs.append(np.full(m.shape[0], 1.0 / m.shape[0]))
                ys.append(np.full(m.shape[1], 1.0 / m.shape[1]))
                r0s.append(np.zeros(m.shape[0]))
                r1s.append(np.zeros(m.shape[1]))
                continue
            x, y, v = np.asarray(got.row_strategy), np.asarray(got.col_strategy), float(got.value)
            xs.append(x)
            ys.append(y)
            r0s.append(np.maximum(v - m @ y, 0.0))
            r1s.append(np.maximum(x @ m - v, 0.0))
            value[lo + i] = v
    log(f"targets: {len(views)} LPs in {time.perf_counter() - started:.0f} s, {int((~ok).sum())} failed")
    if cache is not None:
        import io

        from pokeuraou.atomicfile import write_bytes_atomic

        buffer = io.BytesIO()
        np.savez(
            buffer,
            key=np.asarray(key),
            x=np.concatenate(xs),
            y=np.concatenate(ys),
            r0=np.concatenate(r0s),
            r1=np.concatenate(r1s),
            value=value,
            ok=ok,
        )
        cache.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(cache, buffer.getvalue())
    return {"x": xs, "y": ys, "r0": r0s, "r1": r1s, "value": value, "ok": ok}


class Ragged:
    """The views' rows of a flat array: item ``v`` is ``flat[starts[v]:starts[v + 1]]`` (a view
    of the array, or of its memory map: nothing is copied)."""

    def __init__(self, flat: np.ndarray, starts: np.ndarray) -> None:
        self.flat = flat
        self.starts = starts

    def __len__(self) -> int:
        return len(self.starts) - 1

    def __getitem__(self, v: int) -> np.ndarray:
        return self.flat[self.starts[v] : self.starts[v + 1]]

    def __iter__(self) -> Any:  # noqa: ANN401
        return (self[v] for v in range(len(self)))


class PolicyData:
    """`tools/encode_sm_policy.py`'s views (`.npz`) or `tools/encode_vpq.py`'s (`.vpqp`, read
    as memory maps: nothing is inflated or copied at load), with `q_train.Views`' interface
    (`encoded`, `acts0`, `acts1`, `feats0`, `feats1`, `meta["game"]`, `split`, `duplicates`)
    and the targets `solve_targets` would hand back (``x``, ``y``, ``r0``, ``r1``, ``value``,
    ``ok``). The per-view lists are `Ragged` over the flat arrays; ``counts`` and ``starts``
    (per side) let `policy_arrays` gather a batch in a few numpy calls."""

    def __init__(self, path: Path, encoder: Any, *, features: bool, limit: int | None = None) -> None:  # noqa: ANN401
        from pokeuraou import policy_file
        from pokeuraou.encode import ENCODING_REVISION

        self.mapped = policy_file.is_policy_file(path)
        if self.mapped:
            data = policy_file.read(path, mmap=True)
        else:
            with np.load(path, allow_pickle=False) as z:
                data = {k: z[k] for k in z.files}
        revision = int(data["encoding_revision"])
        if revision != ENCODING_REVISION:
            raise SystemExit(
                f"{path} was encoded at revision {revision}, this encoder is at {ENCODING_REVISION}: "
                "re-run tools/encode_sm_policy.py"
            )
        fingerprint = str(data["vocab_fingerprint"])
        if fingerprint != encoder.vocab.fingerprint():
            raise SystemExit(
                f"{path} was encoded with vocabulary {fingerprint}, this encoder's is "
                f"{encoder.vocab.fingerprint()}: re-run tools/encode_sm_policy.py"
            )
        if features and ("feats0" not in data or "feats1" not in data):
            raise SystemExit(
                f"{path} has no action features (encoded with --no-properties); a VPQ with "
                "--properties reads them: re-encode with --properties, or train --no-properties"
            )
        self.meta_json = json.loads(str(data["meta_json"])) if "meta_json" in data else {}
        n = len(data["game_id"])
        if limit:
            n = min(n, limit)
        if n == 0:
            raise ValueError(f"{path} holds 0 policy views")
        n0 = np.asarray(data["n0"][:n]).astype(np.int64)
        n1 = np.asarray(data["n1"][:n]).astype(np.int64)
        s0 = np.concatenate([[0], np.cumsum(n0)]).astype(np.int64)
        s1 = np.concatenate([[0], np.cumsum(n1)]).astype(np.int64)
        self.counts = (n0, n1)
        self.starts = (s0, s1)
        self.encoded = {name: data[name][:n] for name in ENCODED}
        self.acts0 = Ragged(data["acts0"], s0)
        self.acts1 = Ragged(data["acts1"], s1)
        self.feats0 = Ragged(data["feats0"], s0) if features else None
        self.feats1 = Ragged(data["feats1"], s1) if features else None
        self.meta = {
            "game": np.asarray(data["game_id"][:n]),
            "turn": np.asarray(data["turn"][:n]) if "turn" in data else np.zeros(n, np.int16),
            "shared": np.asarray(data["shared"][:n]),
        }
        self.duplicates = 0
        self.targets = {
            "x": Ragged(data["x"], s0),
            "y": Ragged(data["y"], s1),
            "r0": Ragged(data["r0"], s0),
            "r1": Ragged(data["r1"], s1),
            "value": np.asarray(data["v0"][:n]).astype(np.float64),
            "ok": np.ones(n, bool),
        }

    def __len__(self) -> int:
        return len(self.acts0)

    def split(
        self, holdout: float, seed: int, *, method: str = "hash"
    ) -> tuple[np.ndarray, np.ndarray]:
        """`q_train.Views.split`'s rule on ``game_id``: whole games held out
        (`value.split_views_by_game`)."""
        from pokeuraou.value import split_views_by_game

        return split_views_by_game(self.meta["game"], holdout, seed, method=method)


# --------------------------------------------------------------------------------------
# game ranges: --min-game, --game-weight, --search-value-weight-range


class GameRange(NamedTuple):
    """Games ``start <= game < end`` (``None``: unbounded on that side) and a value for them."""

    start: int | None
    end: int | None
    value: float

    def mask(self, game: np.ndarray) -> np.ndarray:
        out = np.ones(len(game), bool)
        if self.start is not None:
            out &= game >= self.start
        if self.end is not None:
            out &= game < self.end
        return out

    def __str__(self) -> str:
        lo = "-inf" if self.start is None else self.start
        hi = "inf" if self.end is None else self.end
        return f"[{lo},{hi}) -> {self.value:g}"


def parse_game_range(text: str, *, lo: float = 0.0, hi: float | None = None) -> GameRange:
    """``START:END:VALUE`` with START or END empty for no bound (``949999::4.0``: every game
    from 949999 on), END exclusive, VALUE finite in [lo, hi]. Raises `ValueError`."""
    parts = text.split(":")
    if len(parts) != 3:
        raise ValueError(f"{text!r}: want START:END:VALUE (START or END may be empty)")
    try:
        start = int(parts[0]) if parts[0].strip() else None
        end = int(parts[1]) if parts[1].strip() else None
        value = float(parts[2])
    except ValueError:
        raise ValueError(f"{text!r}: START and END are integers, VALUE a number") from None
    if not math.isfinite(value) or value < lo or (hi is not None and value > hi):
        raise ValueError(f"{text!r}: VALUE {parts[2]} outside [{lo:g}, {'inf' if hi is None else f'{hi:g}'}]")
    if start is not None and end is not None and start >= end:
        raise ValueError(f"{text!r}: START {start} is not below END {end}")
    return GameRange(start, end, value)


def _game_weight_arg(text: str) -> GameRange:
    try:
        return parse_game_range(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def _search_range_arg(text: str) -> GameRange:
    try:
        return parse_game_range(text, hi=1.0)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


def range_values(game: np.ndarray, ranges: list[GameRange], default: float) -> np.ndarray:
    """(rows,) float64: `default`, then each range's value on its games, in the order given
    (a later range wins where two overlap)."""
    out = np.full(len(game), default, np.float64)
    for r in ranges:
        out[r.mask(game)] = r.value
    return out


def training_rows(
    game: np.ndarray,
    train: np.ndarray,
    min_game: int | None,
    ranges: list[GameRange],
    unit: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """The training rows left by ``--min-game`` and weight 0, and per-row loss weights.

    `game` is every row's game id and `train` the split's training indices. The split itself
    (`stable_hash_holdout` on the whole file) is made first and never sees these flags, so
    the held-out games are the ones a run without them holds out: only training shrinks.
    Weights are ``None`` (the unweighted loss, computed as it was) unless some range makes
    the training rows differ; otherwise a float32 array over all rows, scaled to mean 1 over
    the rows trained on (the batch loss is a weighted mean, so the scale is cosmetic: it makes
    the logged weights the effective ones). Logs one line per flag that did anything."""
    before = len(train)
    if min_game is not None:
        train = train[game[train] >= min_game]
        log(f"--min-game {min_game}: {unit} train {before} -> {len(train)} (held-out {unit} untouched)")
    if not ranges:
        return train, None
    raw = range_values(game, ranges, 1.0)
    kept = len(train)
    train = train[raw[train] > 0.0]
    if len(train) != kept:
        log(f"--game-weight 0: {unit} train {kept} -> {len(train)}")
    if len(train) == 0:
        raise SystemExit(f"--min-game / --game-weight leave no training {unit}")
    scale = float(raw[train].mean())
    for r in ranges:
        n = int(r.mask(game[train]).sum())
        log(f"--game-weight {r}: {n} of {len(train)} train {unit} in range")
    if float(raw[train].min()) == float(raw[train].max()):
        log(f"game weights: every train {unit[:-1]} weighs the same; the loss stays unweighted")
        return train, None
    weight = (raw / scale).astype(np.float32)
    log(
        f"game weights ({unit}): mean {float(weight[train].mean()):.3f} "
        f"min {float(weight[train].min()):.3f} max {float(weight[train].max()):.3f} over train "
        f"(raw ones divided by their mean {scale:.4f})"
    )
    return train, weight


def blend_dataset(
    dataset: Any,  # noqa: ANN401
    weight: float,
    full_only: bool,
    *,
    sym_search: bool = True,
    alive: np.ndarray | None = None,
    endgame_max_alive: int = 4,
    endgame_search_weight: float | None = None,
    endgame_loss_weight: float = 1.0,
    row_search_weight: np.ndarray | None = None,
) -> tuple[Any, str]:
    """`value.blend_search_targets` on a dataset's columns, and which rows it could mix."""
    from pokeuraou.value import blend_search_targets

    if len(dataset.search_value) != len(dataset):
        raise SystemExit("the dataset carries no search_value to mix in")
    blended = blend_search_targets(
        dataset.outcome,
        dataset.search_value,
        dataset.foe_search_value,
        dataset.full_search,
        alive,
        full_only=full_only,
        sym_search=sym_search,
        search_weight=weight,
        endgame_max_alive=endgame_max_alive,
        endgame_search_weight=endgame_search_weight,
        endgame_loss_weight=endgame_loss_weight,
        row_search_weight=row_search_weight,
    )
    which = "every row with a search value"
    if full_only:
        if len(dataset.full_search) == len(dataset):
            which = "full-search rows"
        else:
            which = "every row with a search value (the dataset records no fullSearch)"
    return blended, which


def search_value_target(dataset: Any, weight: float, full_only: bool) -> tuple[np.ndarray, int, str]:  # noqa: ANN401
    """``(1 - w) outcome + w v_s`` on the rows the playout cap searched in full, the outcome
    elsewhere; with the count of mixed rows and which rows those were.

    ``v_s`` is the mean of ``searchValue`` and ``foeSearchValue`` (`value.td_target`'s second
    choice: symmetric in the seats), both side 0's win probability (`Dataset.foe_search_value`),
    or ``searchValue`` alone where the foe's is NaN or absent. With `full_only` and a dataset
    that records ``fullSearch`` the mix is on full searches' rows only; otherwise on every row
    with a finite ``v_s``."""
    if not 0.0 <= weight <= 1.0:
        raise ValueError(f"--search-value-weight {weight}: in [0, 1]")
    blended, which = blend_dataset(dataset, weight, full_only)
    return blended.target, int(blended.searched.sum()), which


def value_targets(
    dataset: Any, outcome_or_file: np.ndarray, train: np.ndarray, args: argparse.Namespace  # noqa: ANN401
) -> tuple[np.ndarray, np.ndarray | None]:
    """The value rows' targets and loss weights (``None``: unweighted), logged.

    `outcome_or_file` is what the targets are when no search value is mixed in. The counts of
    the log are over the training rows `train`."""
    from pokeuraou.value import alive_counts, endgame_row_weights

    ranges = args.search_value_weight_range or []
    mixing = args.search_value_weight > 0.0 or args.endgame_search_weight is not None or bool(ranges)
    endgame_on = args.endgame_search_weight is not None or args.endgame_loss_weight != 1.0
    alive = alive_counts(dataset) if endgame_on else None
    fitted, weight, endgame = outcome_or_file, None, None
    if alive is not None:
        endgame = alive <= args.endgame_max_alive
        weight = endgame_row_weights(alive, args.endgame_max_alive, args.endgame_loss_weight)
        n_end = int(endgame[train].sum())
        log(
            f"endgame (alive <= {args.endgame_max_alive}): {n_end} of {len(train)} train rows "
            f"({n_end / max(1, len(train)):.1%}); value loss weight {args.endgame_loss_weight}"
        )
    if not mixing:
        return fitted, weight
    per_row = range_values(dataset.game, ranges, args.search_value_weight) if ranges else None
    blended, which = blend_dataset(
        dataset,
        args.search_value_weight,
        args.search_value_full_only,
        sym_search=args.search_value_sym,
        alive=alive,
        endgame_max_alive=args.endgame_max_alive,
        endgame_search_weight=args.endgame_search_weight,
        endgame_loss_weight=args.endgame_loss_weight,
        row_search_weight=per_row,
    )
    fitted = blended.target
    log(
        f"value target: outcome mixed with the search value (w {args.search_value_weight}) "
        f"on {int(blended.searched.sum())} of {len(dataset)} rows ({which}); the rest the outcome"
    )
    searched = int(blended.searched[train].sum())
    moved = np.abs(fitted[train] - dataset.outcome[train])
    log(
        f"search value: {searched} train rows mixed, {int(blended.both_seats[train].sum())} of them "
        f"the two seats' mean (sym {'on' if args.search_value_sym else 'off'}); "
        f"mean |target - outcome| {float(moved.mean()) if len(train) else 0.0:.4f} over train rows"
    )
    for r in ranges:
        in_range = train[r.mask(dataset.game[train])]
        log(
            f"--search-value-weight-range {r}: {len(in_range)} train rows, "
            f"{int(blended.searched[in_range].sum())} mixed"
        )
    if ranges:
        log(
            "search weight precedence per row: --endgame-search-weight (endgame rows) > "
            "the last --search-value-weight-range holding the game > --search-value-weight "
            f"{args.search_value_weight}"
        )
    if args.endgame_search_weight is not None:
        rows = train[endgame[train]]
        plain, _which = blend_dataset(
            dataset, args.search_value_weight, args.search_value_full_only,
            sym_search=args.search_value_sym, row_search_weight=per_row,
        )
        diff = np.abs(fitted[rows] - plain.target[rows])
        log(
            f"endgame search weight {args.endgame_search_weight}: {int(blended.searched[rows].sum())} "
            f"of {len(rows)} endgame train rows mixed; mean |target - target at w "
            f"{'(per row)' if ranges else args.search_value_weight}| "
            f"{float(diff.mean()) if len(rows) else 0.0:.4f} over them"
        )
    return fitted, blended.weight


def dense_target(strategy: Any, regret: Any, valid: Any, lam: float, beta: float) -> Any:  # noqa: ANN401
    """``(1 - lam) x* + lam softmax(-beta regret)`` over the valid actions (Milestone 0's)."""
    import torch

    soft = torch.softmax(torch.where(valid, -beta * regret, torch.full_like(regret, -1e9)), dim=-1)
    return (1.0 - lam) * strategy + lam * soft


def _ragged_rows(starts: np.ndarray, counts: np.ndarray, index: np.ndarray) -> tuple[np.ndarray, ...]:
    """For views `index`: each row's (batch slot, place in its view, place in the flat array)."""
    k = counts[index]
    total = int(k.sum())
    slot = np.repeat(np.arange(len(index)), k)
    place = np.arange(total) - np.repeat(np.cumsum(k) - k, k)
    flat = np.repeat(starts[index], k) + place
    return slot, place, flat, k


def policy_arrays(
    views: Any,  # noqa: ANN401
    targets: dict,
    index: np.ndarray,
    properties: bool,
    weight: np.ndarray | None = None,
) -> dict[str, Any]:
    """`policy_batch`'s arrays in numpy, before the device: the same values whichever road.

    A `PolicyData` (flat arrays and their ``starts``) is gathered with one fancy index per
    array, reading only the batch's rows of a memory map; `q_train.Views` per view, as it was.
    `weight` (per view, ``--game-weight``) adds the batch's ``weight``; without it the key is absent."""
    index = np.asarray(index)
    out: dict[str, Any] = {
        "batch": {name: np.ascontiguousarray(views.encoded[name][index]) for name in ENCODED}
    }
    if weight is not None:
        out["weight"] = np.ascontiguousarray(weight[index], dtype=np.float32)
    ragged = getattr(views, "starts", None) is not None and isinstance(targets.get("x"), Ragged)
    for side, (acts, strat, regret) in enumerate(
        ((views.acts0, targets["x"], targets["r0"]), (views.acts1, targets["y"], targets["r1"]))
    ):
        feats = views.feats0 if side == 0 else views.feats1
        if ragged:
            slot, place, flat, k = _ragged_rows(views.starts[side], views.counts[side], index)
            n = int(k.max())
        else:
            n = max(len(acts[v]) for v in index)
        a = np.full((len(index), n, 2, 7), -1, np.int64)
        s = np.zeros((len(index), n), np.float32)
        r = np.zeros((len(index), n), np.float32)
        ok = np.zeros((len(index), n), bool)
        f = np.zeros((len(index), n, 34), np.float32) if properties else None
        if ragged:
            a[slot, place] = acts.flat[flat]
            s[slot, place] = strat.flat[flat]
            r[slot, place] = regret.flat[flat]
            ok[slot, place] = True
            if f is not None:
                f[slot, place] = feats.flat[flat]
        else:
            for i, v in enumerate(index):
                k = len(acts[v])
                a[i, :k] = acts[v]
                s[i, :k] = strat[v]
                r[i, :k] = regret[v]
                ok[i, :k] = True
                if f is not None:
                    f[i, :k] = feats[v]
        a[..., 0] = np.maximum(a[..., 0], 0)
        a[..., 2:5] = np.maximum(a[..., 2:5], 0)
        out[f"acts{side}"] = a
        out[f"feats{side}"] = f
        out[f"strat{side}"] = s
        out[f"regret{side}"] = r
        out[f"valid{side}"] = ok
    return out


def on_device(arrays: dict[str, Any], device: Any) -> dict[str, Any]:  # noqa: ANN401
    """`policy_arrays`' arrays as tensors on `device`."""
    import torch

    out: dict[str, Any] = {
        "batch": {k: torch.from_numpy(v).to(device) for k, v in arrays["batch"].items()}
    }
    for key, value in arrays.items():
        if key != "batch":
            out[key] = None if value is None else torch.from_numpy(value).to(device)
    return out


def policy_batch(
    views: Any, targets: dict, index: np.ndarray, properties: bool, device: Any
) -> dict[str, Any]:  # noqa: ANN401
    """Padded tensors of the views `index`: the positions, each side's actions (padding: a pass
    by nobody), features, strategy, regret and validity."""
    return on_device(policy_arrays(views, targets, index, properties), device)


class Prefetch:
    """`policy_arrays` of the next batch on one worker thread while the current one trains.

    `take(index, upcoming)` hands back `index`'s arrays (the prefetched ones when `index` is
    the batch asked for last time, by identity) and starts `upcoming`'s. The arrays are the
    ones `policy_arrays` makes on the main thread; only when they are made changes."""

    def __init__(
        self, views: Any, targets: dict, properties: bool, weight: np.ndarray | None = None  # noqa: ANN401
    ) -> None:
        from concurrent.futures import ThreadPoolExecutor

        self.make = lambda index: policy_arrays(views, targets, index, properties, weight)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-prefetch")
        self.pending: tuple[Any, Any] | None = None

    def take(self, index: np.ndarray, upcoming: np.ndarray | None) -> dict[str, Any]:
        if self.pending is not None and self.pending[0] is index:
            arrays = self.pending[1].result()
        else:
            if self.pending is not None:
                self.pending[1].cancel()
            arrays = self.make(index)
        self.pending = None if upcoming is None else (upcoming, self.pool.submit(self.make, upcoming))
        return arrays

    def close(self) -> None:
        self.pending = None
        self.pool.shutdown(wait=True, cancel_futures=True)


def policy_loss(net: Any, pb: dict[str, Any], lam: float, beta: float) -> tuple[Any, Any, Any]:  # noqa: ANN401
    """The mean of both sides' cross entropies to the dense target, and the two sides' logits.

    With ``pb["weight"]`` (per view) each side's mean is the weighted one, the weights divided
    by their batch sum as `value._batch_loss` does, so the loss keeps a mean's scale."""
    import torch

    _v, l0, l1 = net.forward_vp(pb["batch"], pb["acts0"], pb["acts1"], pb["feats0"], pb["feats1"])
    loss = 0.0
    for side, logits in ((0, l0), (1, l1)):
        valid = pb[f"valid{side}"]
        wanted = dense_target(pb[f"strat{side}"], pb[f"regret{side}"], valid, lam, beta)
        logp = torch.log_softmax(logits.masked_fill(~valid, -1e9), dim=-1)
        each = -(wanted * logp).sum(-1)
        weight = pb.get("weight")
        loss = loss + (
            each.mean() if weight is None else (each * weight).sum() / weight.sum().clamp(min=1e-6)
        )
    return loss / 2, l0, l1


def by_size(views: Any, index: np.ndarray, size: int, rng: np.random.Generator) -> list[np.ndarray]:  # noqa: ANN401
    """`index` shuffled and cut into batches of `size`, views of like pools together."""
    order = rng.permutation(index)
    counts = getattr(views, "counts", None)
    if counts is not None:
        total = counts[0][order] + counts[1][order]
    else:
        total = np.array([len(views.acts0[v]) + len(views.acts1[v]) for v in order])
    out = []
    for lo in range(0, len(order), size * 50):
        block = order[lo : lo + size * 50]
        block = block[np.argsort(total[lo : lo + size * 50], kind="stable")]
        out += [block[i : i + size] for i in range(0, len(block), size)]
    rng.shuffle(out)
    return out


class WeightAverage:
    """The EMA or the SWA of a VPQ's parameters (trunk, value head and policy branch), by
    `value._Averages`' rules: EMA after every optimiser step, SWA as the running mean of the
    end-of-epoch weights from epoch ``ceil(swa_from * epochs)`` (counted from 1). Float32, on the
    net's device. Only floating-point parameters are averaged; buffers (the move table) and any
    other state are taken from the live net when `state` builds the averaged state dict, so no
    constant or integer tensor goes through an average. The nets hold LayerNorm, not BatchNorm:
    there are no running statistics to recompute after averaging."""

    def __init__(self, net: Any, kind: str, decay: float, swa_from: float, epochs: int) -> None:  # noqa: ANN401
        import torch

        if kind not in ("ema", "swa"):
            raise ValueError(f"average {kind!r}")
        self.kind = kind
        self.decay = decay
        self.swa_start = max(1, math.ceil(swa_from * epochs))
        named = dict(net.named_parameters())
        self.names = [k for k, p in named.items() if torch.is_floating_point(p)]
        self.params = [named[k] for k in self.names]
        self.ema = [p.detach().clone().float() for p in self.params] if kind == "ema" else None
        self.swa: list | None = None
        self.swa_n = 0

    def step(self) -> None:
        """After an optimiser step: the EMA moves toward the parameters (nothing for SWA)."""
        import torch

        if self.ema is None:
            return
        with torch.no_grad():
            torch._foreach_mul_(self.ema, self.decay)  # noqa: SLF001
            torch._foreach_add_(self.ema, [p.float() for p in self.params], alpha=1.0 - self.decay)  # noqa: SLF001

    def epoch_end(self, epoch: int) -> None:
        """After epoch `epoch` (from 1): the SWA takes in the weights from `swa_start` on."""
        import torch

        if self.kind != "swa" or epoch < self.swa_start:
            return
        with torch.no_grad():
            if self.swa is None:
                self.swa = [p.detach().clone().float() for p in self.params]
            else:
                n = self.swa_n
                torch._foreach_mul_(self.swa, n / (n + 1))  # noqa: SLF001
                torch._foreach_add_(self.swa, [p.float() for p in self.params], alpha=1.0 / (n + 1))  # noqa: SLF001
        self.swa_n += 1

    def state(self, net: Any) -> dict[str, Any]:  # noqa: ANN401
        """`net`'s state dict with the averaged parameters in place of its own."""
        averaged = self.ema if self.kind == "ema" else self.swa
        if averaged is None:
            raise RuntimeError(f"no epoch reached the SWA's start ({self.swa_start})")
        out = {k: v.detach().clone() for k, v in net.state_dict().items()}
        for name, tensor in zip(self.names, averaged, strict=True):
            out[name] = tensor.to(out[name].dtype).clone()
        return out

    def describe(self) -> dict[str, Any]:
        if self.kind == "ema":
            return {"kind": "ema", "emaDecay": self.decay}
        return {"kind": "swa", "swaFrom": self.swa_start, "swaEpochs": self.swa_n}


# --------------------------------------------------------------------------------------


def parse(argv: list[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shards", type=Path, default=None, help="q_teach.py's shards (the policy's views)")
    ap.add_argument(
        "--policy-data",
        type=Path,
        default=None,
        help="M-SM self-play's policy views (in place of --shards): tools/encode_sm_policy.py's "
        ".npz or tools/encode_vpq.py's .vpqp (memory-mapped)",
    )
    ap.add_argument("--data", type=Path, default=None, help="an encoded dataset (the value's rows)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--regulation", default="gen9championsvgc2026regmc")
    ap.add_argument(
        "--init-value", type=Path, default=None, help="the trunk and value head from this value net"
    )
    ap.add_argument(
        "--init-q", type=Path, default=None, help="the action layers from this Q where shapes agree"
    )
    ap.add_argument("--init-vpq", type=Path, default=None, help="every weight from this VPQ (a continuation)")
    ap.add_argument(
        "--grow-mon-inputs",
        default=None,
        metavar="AT",
        help="Phase D-1: a warm start whose per-Pokemon block is narrower than this encoder's "
        "loads widened, the new columns with zero weights (value.grow_mon_inputs), so the net "
        "answers as the file did wherever they are 0. AT is required: `auto` places them by "
        "the file's manifest column names (one or several runs; a legacy file without names is "
        "refused), an integer is the file's per-Pokemon column the new ones go before (checked "
        "against the names when the file has them), `end` after its last (for a file with names, "
        "the names decide, as with `auto`). Without the flag such a file is refused",
    )
    ap.add_argument(
        "--properties",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="the dex's move properties and the port's features (qfeatures)",
    )
    ap.add_argument("--freeze-trunk", action="store_true", help="train the policy branch alone")
    ap.add_argument("--mon-dim", type=int, default=None, help="the trunk's Pokemon width (default 160)")
    ap.add_argument("--side-dim", type=int, default=None, help="the trunk's side width (default 192)")
    ap.add_argument("--head-dim", type=int, default=None, help="the value head's width (default 256)")
    ap.add_argument(
        "--head-layers", type=int, default=None, help="the value head's hidden layers (default 2)"
    )
    ap.add_argument(
        "--trunk-blocks",
        type=int,
        default=None,
        help="offline only (Candidate A): pre-LN Transformer blocks over the Pokemon tokens (default 0)",
    )
    ap.add_argument("--trunk-heads", type=int, default=None, help="the trunk blocks' heads (default 4)")
    ap.add_argument(
        "--trunk-ffn-mult",
        type=float,
        default=None,
        help="the trunk blocks' FFN width / mon_dim (default 2.0)",
    )
    ap.add_argument(
        "--pairwise-relation",
        action="store_true",
        default=None,
        help="offline only (Candidate B): field FiLM and a pairwise own x foe relation layer",
    )
    ap.add_argument("--pairwise-dim", type=int, default=None, help="the pairwise layer's width (default 64)")
    ap.add_argument(
        "--policy-attend",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="the policy branch's own attention round (VPQConfig.attend); "
        "default on, off with --trunk-blocks",
    )
    ap.add_argument("--act-dim", type=int, default=None, help="the policy's action width (default 128)")
    ap.add_argument(
        "--policy-hidden", type=int, default=None, help="the policy head's hidden width (default 128)"
    )
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--batch", type=int, default=1024, help="value rows a batch")
    ap.add_argument("--policy-batch", type=int, default=128, help="views a policy batch")
    ap.add_argument("--policy-weight", type=float, default=1.0)
    ap.add_argument(
        "--policy-every", type=int, default=1, help="a policy batch every this many value batches"
    )
    ap.add_argument("--lam", type=float, default=0.5, help="the dense target's softmax share")
    ap.add_argument("--beta", type=float, default=100.0, help="the softmax's inverse temperature on regrets")
    ap.add_argument("--aux-weight", type=float, default=0.0)
    ap.add_argument("--aux-targets", default="")
    ap.add_argument(
        "--target-file", type=Path, default=None, help="per-row value targets (.npy) in place of outcomes"
    )
    ap.add_argument(
        "--search-value-weight",
        type=float,
        default=0.0,
        help="w: the value's target is (1 - w) outcome + w v_s (the seats' mean search value)",
    )
    ap.add_argument(
        "--search-value-full-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="mix only on full-search rows (the dataset's fullSearch); fast searches keep the "
        "outcome. --no-search-value-full-only: every row with a search value",
    )
    ap.add_argument(
        "--search-value-sym",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="v_s is the mean of the two seats' search values (searchValue where the foe's is "
        "missing). --no-search-value-sym: side 0's searchValue alone",
    )
    ap.add_argument(
        "--endgame-max-alive",
        type=int,
        default=4,
        help="a row is endgame when at most this many Pokemon of both sides are unfainted",
    )
    ap.add_argument(
        "--endgame-search-weight",
        type=float,
        default=None,
        help="the endgame rows' w in place of --search-value-weight (unset: the same w)",
    )
    ap.add_argument(
        "--endgame-loss-weight",
        type=float,
        default=1.0,
        help="the endgame rows' weight in the value cross entropy (others 1; the batch's "
        "weighted mean)",
    )
    ap.add_argument(
        "--search-value-weight-range",
        type=_search_range_arg,
        action="append",
        default=None,
        metavar="START:END:W",
        help="w for the games START <= game < END (either may be empty: 949999::0.75) in place "
        "of --search-value-weight; repeatable, the last range holding a game wins. "
        "--endgame-search-weight still wins on endgame rows",
    )
    ap.add_argument(
        "--game-weight",
        type=_game_weight_arg,
        action="append",
        default=None,
        metavar="START:END:WEIGHT",
        help="loss weight (value rows and policy views alike) for the games START <= game < END "
        "(either may be empty: 949999::4.0); 1 for the rest, 0 drops the games from training; "
        "repeatable, the last range holding a game wins. Batch losses are weighted means, and "
        "the weights are scaled to mean 1 over the training rows; held-out scores are unweighted",
    )
    ap.add_argument(
        "--min-game",
        type=int,
        default=None,
        metavar="N",
        help="train on games with id >= N only. The held-out games are the same as without it "
        "(the split is made first on every game), so held-out scores stay comparable",
    )
    ap.add_argument("--holdout", type=float, default=0.15)
    ap.add_argument("--split-seed", type=int, default=0)
    ap.add_argument(
        "--split-method",
        choices=("hash", "permutation"),
        default="hash",
        help="hash: each game id is held out on its own, so appended games move none; "
        "permutation: the split of earlier runs",
    )
    ap.add_argument(
        "--holdout-pool",
        type=Path,
        default=None,
        help="a pool file (or its name under data/pool/): validate on the games its teams "
        "played and train on none of them, in place of --holdout / --split-seed",
    )
    ap.add_argument(
        "--holdout-pool-mode",
        choices=("any", "both"),
        default="any",
        help="validate on games where either side, or both sides, is a pool team; training "
        "excludes every game with either",
    )
    ap.add_argument("--limit", type=int, default=None, help="views read from the shards at most")
    ap.add_argument("--targets-cache", type=Path, default=None, help="the LP targets, kept between runs")
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--cuda-graph",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="the value batches as one captured CUDA graph (`value_graph`), the policy steps "
        "eager between replays; --no-cuda-graph: every step eager",
    )
    ap.add_argument("--pct-start", type=float, default=0.1, help="OneCycle's warm-up share")
    ap.add_argument(
        "--keep",
        choices=("best", "last"),
        default="last",
        help="best: the epoch of the lowest held-out value log loss (the policy's cross entropy "
        "without --data), stopping after --patience epochs without one",
    )
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument(
        "--average",
        choices=("none", "ema", "swa"),
        default="none",
        help="write averaged weights (with --keep last): ema = a moving average after every "
        "optimiser step, swa = the mean of the end-of-epoch weights from --swa-from on",
    )
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument(
        "--swa-from",
        type=float,
        default=0.5,
        help="the SWA averages the epochs from ceil(swa_from * epochs) (counted from 1)",
    )
    ap.add_argument(
        "--dropout",
        type=float,
        default=None,
        help="the value head's dropout (ValueConfig.dropout); otherwise the trunk's own "
        "(a warm start's, or 0.4 fresh)",
    )
    args = ap.parse_args(argv)
    if (args.shards is None) == (args.policy_data is None):
        ap.error("exactly one of --shards and --policy-data")
    if not 0.0 <= args.search_value_weight <= 1.0:
        ap.error(f"--search-value-weight {args.search_value_weight}: in [0, 1]")
    if args.search_value_weight > 0.0 and args.target_file is not None:
        ap.error("--search-value-weight and --target-file both set the value's target: one of them")
    if args.search_value_weight > 0.0 and args.data is None:
        ap.error("--search-value-weight mixes the value's rows: it needs --data")
    if args.search_value_weight_range:
        if args.target_file is not None:
            ap.error("--search-value-weight-range and --target-file both set the value's target: one of them")
        if args.data is None:
            ap.error("--search-value-weight-range mixes the value's rows: it needs --data")
    if args.min_game is not None and args.min_game < 0:
        ap.error(f"--min-game {args.min_game}: at least 0")
    if args.endgame_search_weight is not None:
        if not 0.0 <= args.endgame_search_weight <= 1.0:
            ap.error(f"--endgame-search-weight {args.endgame_search_weight}: in [0, 1]")
        if args.target_file is not None:
            ap.error("--endgame-search-weight and --target-file both set the value's target: one of them")
        if args.data is None:
            ap.error("--endgame-search-weight mixes the value's rows: it needs --data")
    if not (math.isfinite(args.endgame_loss_weight) and args.endgame_loss_weight > 0.0):
        ap.error(f"--endgame-loss-weight {args.endgame_loss_weight}: above 0")
    if args.endgame_loss_weight != 1.0 and args.data is None:
        ap.error("--endgame-loss-weight weighs the value's rows: it needs --data")
    if args.endgame_max_alive < 0:
        ap.error(f"--endgame-max-alive {args.endgame_max_alive}: at least 0")
    if args.average != "none" and args.keep != "last":
        ap.error("an average is of the weights the schedule ends on: --average needs --keep last")
    if not 0.0 <= args.ema_decay < 1.0:
        ap.error(f"--ema-decay {args.ema_decay}: in [0, 1)")
    if not 0.0 < args.swa_from <= 1.0:
        ap.error(f"--swa-from {args.swa_from}: in (0, 1]")
    if args.dropout is not None and not 0.0 <= args.dropout < 1.0:
        ap.error(f"--dropout {args.dropout}: in [0, 1)")
    for name in TRUNK_DIMS + POLICY_DIMS:
        value = getattr(args, name)
        if value is not None and value < 1:
            ap.error(f"--{name.replace('_', '-')} {value}: at least 1")
    if args.head_layers is not None and args.head_layers < 2:
        ap.error(f"--head-layers {args.head_layers}: the value head has at least 2")
    if args.trunk_blocks is not None and args.trunk_blocks < 0:
        ap.error(f"--trunk-blocks {args.trunk_blocks}: at least 0")
    for name in ("trunk_heads", "pairwise_dim"):
        value = getattr(args, name)
        if value is not None and value < 1:
            ap.error(f"--{name.replace('_', '-')} {value}: at least 1")
    ffn = args.trunk_ffn_mult
    if ffn is not None and not (math.isfinite(ffn) and ffn > 0):
        ap.error(f"--trunk-ffn-mult {args.trunk_ffn_mult}: above 0")
    if args.trunk_heads is not None:
        mon = args.mon_dim if args.mon_dim is not None else 160
        if mon % args.trunk_heads:
            ap.error(f"--trunk-heads {args.trunk_heads}: does not divide the Pokemon width {mon}")
    return args


def _plain(value: Any) -> Any:  # noqa: ANN401
    """A parsed argument as the file's meta keeps it: a path as text, a `GameRange` as a plain list
    (a pickled NamedTuple would name this script's module and not load elsewhere)."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, GameRange):
        return list(value)
    if isinstance(value, list):
        return [_plain(v) for v in value]
    return value


def dims_given(args: argparse.Namespace, names: tuple[str, ...]) -> dict[str, int]:
    """The capacity flags among `names` that were set."""
    return {name: getattr(args, name) for name in names if getattr(args, name) is not None}


def dim_conflicts(given: dict[str, int], config: Any, source: Path) -> list[str]:  # noqa: ANN401
    """Each set flag whose size differs from `config`'s (a warm start's, read from `source`)."""
    return [
        f"--{name.replace('_', '-')} {value} (but {source} has {getattr(config, name)})"
        for name, value in given.items()
        if getattr(config, name) != value
    ]


def main(argv: list[str] | None = None) -> dict[str, Any]:  # noqa: C901, PLR0912, PLR0915
    args = parse(argv)
    import torch
    from q_train import Views

    from pokeuraou import vpq
    from pokeuraou.damage import register_mega_stones
    from pokeuraou.encode import Encoder
    from pokeuraou.regulation import load_regulation
    from pokeuraou.value import (
        ValueConfig,
        _batch_loss,
        aux_target_arrays,
        final_material_targets,
        load_dataset,
        load_holdout_pool,
        parse_aux_targets,
        parse_mon_at,
        team_pool_split,
    )

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    reg = load_regulation(args.regulation)
    register_mega_stones(reg)
    encoder = Encoder(reg)
    trunk_dims = dims_given(args, TRUNK_DIMS + TRUNK_ARCH)
    policy_dims = dims_given(args, POLICY_DIMS)
    if args.policy_attend is not None:
        policy_dims["attend"] = args.policy_attend
    elif trunk_dims.get("trunk_blocks", 0) > 0 and args.init_vpq is None:
        # The trunk's blocks already attend over the tokens the policy reads.
        policy_dims["attend"] = False
    config = vpq.VPQConfig(properties=args.properties, **policy_dims)
    grow_mon = args.grow_mon_inputs is not None
    try:
        grow_at = parse_mon_at(args.grow_mon_inputs)
    except ValueError as error:
        raise SystemExit(str(error)) from None

    # ---- the net
    if args.init_vpq is not None:
        # For this run's vocabulary: a file of a regulation this one extends (M-C under
        # --regulation M-D) or of an older dump of this one loads grown (`vpq.load_vpq`).
        net = vpq.load_vpq(args.init_vpq, "cpu", encoder=encoder, grow_mon=grow_mon, mon_at=grow_at)
        if net.meta.get("vocab_grown_from"):
            log(f"{args.init_vpq}: tables grown from {net.meta['vocab_grown_from']}"
                + (f" ({net.meta['vocab_extended_from']} -> {args.regulation})"
                   if net.meta.get("vocab_extended_from") else ""))
        if net.config.properties != args.properties:
            raise SystemExit(
                f"{args.init_vpq} has properties {net.config.properties}; --properties says otherwise"
            )
        conflicts = dim_conflicts(trunk_dims, net.value_config, args.init_vpq) + dim_conflicts(
            policy_dims, net.config, args.init_vpq
        )
    else:
        net = vpq.bootstrap(
            encoder,
            config,
            value=args.init_value,
            q=args.init_q,
            value_config=ValueConfig(state_inputs=True, bind_inputs=True, **trunk_dims),
            seed=args.seed,
            grow_mon=grow_mon,
            mon_at=grow_at,
        )
        # A warm trunk keeps its own sizes (`vpq.bootstrap` builds it from the value net's).
        conflicts = (
            dim_conflicts(trunk_dims, net.value_config, args.init_value)
            if args.init_value is not None
            else []
        )
    if conflicts:
        raise SystemExit("the warm start fixes these sizes: " + "; ".join(conflicts))
    if getattr(net, "meta", {}).get("mon_inputs_grown_from") is not None:
        source = args.init_vpq or args.init_value
        log(f"{source}: per-Pokemon inputs widened from {net.meta['mon_inputs_grown_from']} columns")
    tc = net.value_config
    log(
        f"net: mon {tc.mon_dim} side {tc.side_dim} head {tc.head_dim} x{tc.head_layers}, "
        f"act {net.config.act_dim} policy_hidden {net.config.policy_hidden}, "
        f"{sum(p.numel() for p in net.parameters())} parameters"
    )
    if tc.trunk_blocks or tc.pairwise_relation:
        log(
            f"offline-only trunk: blocks {tc.trunk_blocks} "
            f"(heads {tc.trunk_heads}, ffn x{tc.trunk_ffn_mult}), "
            f"pairwise {tc.pairwise_relation} (dim {tc.pairwise_dim}), policy attend {net.config.attend}"
        )
    if args.dropout is not None:
        # The trunk's record and its head's Dropout modules (built from the record) alike; a
        # trunk regrown below for the aux heads is built from the same record.
        net.value_config.dropout = args.dropout
        if net.trunk.config is not net.value_config:
            net.trunk.config.dropout = args.dropout
        for module in net.trunk.head:
            if isinstance(module, torch.nn.Dropout):
                module.p = args.dropout
    if args.aux_weight > 0 or args.aux_targets:
        # The trunk's training heads: built fresh beside its weights (a saved net drops them).
        from pokeuraou.value import build

        vc = net.value_config
        vc.aux_weight, vc.aux_targets = args.aux_weight, args.aux_targets
        grown = build(encoder, vc)
        grown.active_feature = net.trunk.active_feature
        grown.load_state_dict(net.trunk.state_dict(), strict=False)
        net.trunk = grown
    net = net.to(device)

    # ---- the policy's views, split by game
    if args.policy_data is not None:
        views = PolicyData(args.policy_data, encoder, features=args.properties, limit=args.limit)
        targets = views.targets
        log(
            f"policy: {args.policy_data} ({views.meta_json.get('games', '?')} games, "
            f"{int(views.meta['shared'].sum())} of {len(views)} views shared)"
        )
    else:
        views = Views(args.shards, args.limit, features=args.properties)
        targets = solve_targets(views, reg, args.targets_cache)
    pool_teams, held_report = None, None
    if args.holdout_pool is not None:
        pool_teams, info = load_holdout_pool(args.holdout_pool)
        held_report = {"pool": info}
        log(f"holdout pool {info['id']}: {info['teams']} teams, sha256 {info['sha256'][:12]}")

    def team_split(game: np.ndarray, species: np.ndarray, name: str, unit: str) -> tuple:
        split = team_pool_split(game, species, pool_teams, encoder, mode=args.holdout_pool_mode)
        log(f"{name}: {split.describe(unit)}")
        if not len(split.train) or not len(split.val):
            raise SystemExit(
                f"--holdout-pool leaves the {name} with {len(split.train)} training and "
                f"{len(split.val)} held-out {unit}"
            )
        held_report[name] = split.counts()
        return split.train, split.val

    if pool_teams is None:
        p_train, p_val = views.split(args.holdout, args.split_seed, method=args.split_method)
        how = f"split by game, {args.split_method}, holdout {args.holdout}, seed {args.split_seed}"
    else:
        p_train, p_val = team_split(views.meta["game"], views.encoded["species"], "policy", "views")
        how = "split by team"
    log(
        f"policy: {len(views)} views, train {len(p_train)} held {len(p_val)} ({how}); "
        f"duplicates dropped {views.duplicates}"
    )
    game_ranges = args.game_weight or []
    p_weight = None
    if args.min_game is not None or game_ranges:
        p_train, p_weight = training_rows(views.meta["game"], p_train, args.min_game, game_ranges, "views")

    # ---- the value's rows, split by game
    dataset = None
    v_train = v_val = np.zeros(0, np.int64)
    fitted = aux = row_weight = game_weight = None
    heads: dict[str, np.ndarray] = {}
    head_weights = dict(parse_aux_targets(args.aux_targets)) if args.aux_targets else {}
    if args.data is not None and not args.freeze_trunk:
        dataset = load_dataset(args.data)
        if pool_teams is None:
            v_train, v_val = dataset.split_by_game(
                args.holdout, args.split_seed, method=args.split_method
            )
        else:
            v_train, v_val = team_split(dataset.game, dataset.encoded.species, "value", "rows")
        if args.min_game is not None or game_ranges:
            v_train, game_weight = training_rows(dataset.game, v_train, args.min_game, game_ranges, "rows")
        fitted = (np.load(args.target_file) if args.target_file else dataset.outcome).astype(np.float32)
        if len(fitted) != len(dataset):
            raise SystemExit(f"--target-file has {len(fitted)} rows, the dataset {len(dataset)}")
        fitted, row_weight = value_targets(dataset, fitted, v_train, args)
        if game_weight is not None:
            row_weight = game_weight if row_weight is None else row_weight * game_weight
        if args.aux_weight > 0:
            aux = final_material_targets(dataset)
        if head_weights:
            heads = aux_target_arrays(dataset, list(head_weights), encoder)
        log(f"value: {len(dataset)} rows, train {len(v_train)} held {len(v_val)}")
    elif args.data is not None:
        log("value: --freeze-trunk trains the policy alone; --data is not read")

    if args.freeze_trunk:
        for p in net.trunk.parameters():
            p.requires_grad_(False)
    params = [p for p in net.parameters() if p.requires_grad]
    value_steps = len(v_train) // args.batch if dataset is not None else 0
    policy_per_epoch = max(1, -(-len(p_train) // args.policy_batch))
    steps = value_steps if value_steps else policy_per_epoch
    optimiser = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, max_lr=args.lr, total_steps=args.epochs * steps + 10, pct_start=args.pct_start
    )
    history = []
    every = max(1, args.policy_every)
    # The epoch's policy batches, the next one's place, the step's number in the epoch, and the
    # policy's summed loss (on the card, read once an epoch).
    state: dict[str, Any] = {"batches": [], "at": 0, "step": 0, "sum": None, "n": 0}
    average = (
        None
        if args.average == "none"
        else WeightAverage(net, args.average, args.ema_decay, args.swa_from, args.epochs)
    )

    prefetch = Prefetch(views, targets, args.properties, p_weight)

    def policy_step() -> None:
        """One policy batch: its weighted loss's gradients added to those the step holds."""
        batches = state["batches"]
        index = batches[state["at"] % len(batches)]
        pb = on_device(prefetch.take(index, batches[(state["at"] + 1) % len(batches)]), device)
        state["at"] += 1
        lp, _l0, _l1 = policy_loss(net, pb, args.lam, args.beta)
        (args.policy_weight * lp).backward()
        state["sum"] = state["sum"] + lp.detach()
        state["n"] += 1

    def finish_step() -> None:
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimiser.step()
        schedule.step()
        if average is not None:
            average.step()

    def value_loss(index: np.ndarray) -> Any:  # noqa: ANN401
        batch = dataset.tensors(index, device)
        f = torch.from_numpy(fitted[index]).to(device)
        w = None if row_weight is None else torch.from_numpy(row_weight[index]).to(device)
        a = None if aux is None else torch.from_numpy(aux[index]).to(device)
        h = {name: torch.from_numpy(heads[name][index]).to(device) for name in head_weights}
        return _batch_loss(net.trunk, batch, f, w, a, h, args.aux_weight, head_weights)

    def eager_epoch(v_order: np.ndarray) -> tuple[float, int]:
        total = torch.zeros((), dtype=torch.float64, device=device)
        seen = 0
        for step in range(steps):
            optimiser.zero_grad(set_to_none=True)
            if value_steps:
                lv = value_loss(v_order[step * args.batch : (step + 1) * args.batch])
                lv.backward()
                total += lv.detach().double() * args.batch
                seen += args.batch
            if not value_steps or step % every == 0:
                policy_step()
            finish_step()
        return float(total), seen

    graph = None
    if dataset is not None and value_steps and args.cuda_graph:
        from pokeuraou import value_graph

        why = value_graph.eligible(device, swap_slots=None, rows=len(v_train), batch_size=args.batch)
        if why is None:
            graph = _graph_runner(
                net,
                dataset,
                args,
                device,
                fitted,
                aux,
                heads,
                head_weights,
                policy_step,
                finish_step,
                params,
                state,
                every,
                row_weight,
            )
        else:
            log(f"eager steps: {why}")

    best: dict[str, Any] | None = None
    best_score = float("inf")
    stale = 0
    for epoch in range(args.epochs):
        net.train()
        if args.freeze_trunk:
            net.trunk.eval()
        started = time.perf_counter()
        state["batches"] = by_size(views, p_train, args.policy_batch, rng)
        state["at"] = state["step"] = state["n"] = 0
        state["sum"] = torch.zeros((), device=device)
        v_order = rng.permutation(v_train) if value_steps else v_train
        replays = 0 if graph is None else graph.replays
        total, seen = eager_epoch(v_order) if graph is None else graph.epoch(v_order)
        stepped = time.perf_counter()
        report = evaluate(net, views, targets, p_val, dataset, v_val, args, device)
        report.update(
            {
                "epoch": epoch + 1,
                "seconds": time.perf_counter() - started,
                "trainSeconds": stepped - started,
                "graphReplays": 0 if graph is None else graph.replays - replays,
                "trainValue": total / max(1, seen),
                "trainPolicy": float(state["sum"]) / max(1, state["n"]),
                "policySteps": state["n"],
            }
        )
        history.append(report)
        if average is not None:
            average.epoch_end(epoch + 1)
        log(
            f"epoch {epoch + 1}/{args.epochs}: train value {report['trainValue']:.4f} policy "
            f"{report['trainPolicy']:.4f} ({state['n']} policy steps) | held policy CE "
            f"{report['policyCE']:.4f} top8 {report['top8']:.3f}"
            + (
                f" value logloss {report['valueLoss']:.4f} AUC {report['valueAuc']:.4f}"
                if "valueLoss" in report
                else ""
            )
            + f" ({report['trainSeconds']:.0f} s training, {report['seconds']:.0f} s"
            + (f", {report['graphReplays']} graph replays)" if graph is not None else ")")
        )
        if args.keep == "best":
            # The held-out value's log loss, or without value rows the policy's cross entropy.
            score = report.get("valueLoss", report["policyCE"])
            if score < best_score - 1e-5:
                best_score, stale = score, 0
                best = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                stale += 1
                if stale >= args.patience:
                    log(f"no better held-out score for {stale} epochs: stopped")
                    break
    if graph is not None:
        graph.close()
    prefetch.close()
    if best is not None:
        net.load_state_dict(best)
        log(f"kept the best epoch's weights (held-out {best_score:.5f})")
    averaged: dict[str, Any] | None = None
    if average is not None:
        net.load_state_dict(average.state(net))
        averaged = average.describe() | evaluate(net, views, targets, p_val, dataset, v_val, args, device)
        log(
            f"averaged ({averaged['kind']}) weights: held policy CE {averaged['policyCE']:.4f} "
            f"top8 {averaged['top8']:.3f}"
            + (
                f" value logloss {averaged['valueLoss']:.4f} AUC {averaged['valueAuc']:.4f}"
                if "valueLoss" in averaged
                else ""
            )
            + (f" (last epoch: policy CE {history[-1]['policyCE']:.4f})" if history else "")
        )
    net = net.cpu()
    if args.aux_weight > 0 or args.aux_targets:
        net.value_config.aux_weight, net.value_config.aux_targets = 0.0, ""
    meta = {
        "args": {k: _plain(v) for k, v in vars(args).items()},
        "history": history,
    }
    if averaged is not None:
        meta["averaged"] = averaged
    if held_report is not None:
        meta["holdout"] = held_report
    vpq.save_vpq(args.out, net, encoder, meta=meta)
    log(f"wrote {args.out}")
    return {"history": history, "averaged": averaged, "out": str(args.out)}


def _graph_runner(  # noqa: PLR0913
    net: Any,  # noqa: ANN401
    dataset: Any,  # noqa: ANN401
    args: argparse.Namespace,
    device: Any,  # noqa: ANN401
    fitted: np.ndarray,
    aux: np.ndarray | None,
    heads: dict[str, np.ndarray],
    head_weights: dict[str, float],
    policy_step: Any,  # noqa: ANN401
    finish_step: Any,  # noqa: ANN401
    params: list,
    state: dict[str, Any],
    every: int,
    row_weight: np.ndarray | None = None,
) -> Any:  # noqa: ANN401
    """The value batches as `value_graph`'s captured step (gather threads, one copy, one replay),
    the policy step and the optimiser after each replay, outside the graph.

    The graph holds the value loss's gradients, unclipped; a policy step's backward adds its
    gradients to them in place, and then every gradient is clipped and the optimiser steps --
    the eager loop's order (value backward, policy backward, clip, step). The parameters the
    value loss never reaches (the policy branch) are set back to no gradient after each step,
    as the eager loop's `zero_grad` leaves them, so AdamW skips them on a step without a policy
    batch in both loops."""
    import torch

    from pokeuraou import value_graph
    from pokeuraou.value import _batch_loss  # noqa: PLC2701

    extras = {"fitted": fitted}
    if row_weight is not None:
        extras["weight"] = row_weight
    if aux is not None:
        extras["aux"] = aux
    for name in head_weights:
        extras["head:" + name] = heads[name]

    def loss_of(batch: dict[str, Any], rows: dict[str, Any]) -> Any:  # noqa: ANN401
        return _batch_loss(
            net.trunk,
            batch,
            rows["fitted"],
            rows.get("weight"),
            rows.get("aux"),
            {name: rows["head:" + name] for name in head_weights},
            args.aux_weight,
            head_weights,
        )

    loose: list | None = None
    checked = {"in place": False}

    def after_step() -> None:
        nonlocal loose
        if loose is None:
            loose = [p for p in params if p.grad is None]
        if state["step"] % every == 0:
            held = None
            if runner.graph is not None and not checked["in place"]:
                held = [(p, p.grad.data_ptr()) for p in params if p.grad is not None]
            policy_step()
            if held is not None:
                # The replay writes the gradients the graph owns; a policy backward that made new
                # ones would leave the optimiser reading tensors the graph never writes again.
                if any(p.grad.data_ptr() != ptr for p, ptr in held):
                    raise RuntimeError("a policy backward replaced a gradient the graph owns")
                checked["in place"] = True
        finish_step()
        for p in loose:
            p.grad = None
        state["step"] += 1

    runner = value_graph.GraphRunner(
        net,
        value_graph.FlatLayout(dataset, args.batch, extras),
        loss_of,
        after_step,
        device=torch.device(device),
        clip=None,
    )
    return runner


def evaluate(
    net: Any,
    views: Any,
    targets: dict,
    p_val: np.ndarray,
    dataset: Any,
    v_val: np.ndarray,  # noqa: ANN401
    args: argparse.Namespace,
    device: Any,
) -> dict[str, float]:  # noqa: ANN401
    """Held-out games: the policy's cross entropy to the dense target and the share of x*'s (and
    y*'s) mass inside each side's 8 highest logits; the value's log loss and AUC on the outcome."""
    import torch

    from pokeuraou.value import auc

    net.eval()
    out: dict[str, float] = {}
    ce, top8, n = 0.0, 0.0, 0
    with torch.no_grad():
        for lo in range(0, len(p_val), args.policy_batch):
            index = p_val[lo : lo + args.policy_batch]
            pb = policy_batch(views, targets, index, args.properties, device)
            loss, l0, l1 = policy_loss(net, pb, args.lam, args.beta)
            ce += float(loss) * len(index)
            for side, logits in ((0, l0), (1, l1)):
                masked = logits.masked_fill(~pb[f"valid{side}"], -1e9)
                k = min(8, masked.shape[1])
                top = masked.topk(k, dim=-1).indices
                top8 += float(torch.gather(pb[f"strat{side}"], 1, top).sum()) / 2
            n += len(index)
        out["policyCE"] = ce / max(1, n)
        out["top8"] = top8 / max(1, n)
        if dataset is not None and len(v_val):
            from pokeuraou.value import predict

            logits = predict(net.trunk, dataset, v_val, device=device, batch_size=8192)
            p = np.clip(1.0 / (1.0 + np.exp(-logits.astype(np.float64))), 1e-6, 1 - 1e-6)
            y = dataset.outcome[v_val].astype(np.float64)
            out["valueLoss"] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
            out["valueAuc"] = float(auc(p, y)) if 0 < y.mean() < 1 else float("nan")
    return out


if __name__ == "__main__":
    main()
