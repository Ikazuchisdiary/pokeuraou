"""One net for the leaf and the expansion prior: Value + an O(N0 + N1) policy (Milestone 2A-1).

M-SM (`rust/src/smmcts.rs`) expands a node by the Q's pairwise matrix (`qhead.QNet`), a game
solved on it (HiGHS) and each side's scores against the other's mix. Milestone 0
(`C:/tmp/smmcts_m0/policy_probe.py`) showed a per-action head on the leaf's own trunk ranks the
pools as well as q-mc6 from k = 8 on, at a third of the forward pass and no LP at all. This
module is that net:

* **The trunk is a `value.ValueNet`** (`self.trunk`), its value head included and untouched: the
  win logit is the leaf's, antisymmetric by construction (``head(o, t) - head(t, o)``), so
  ``forward_value`` is exactly a value net's forward pass and a served `vpq` arm answers the
  leaf's requests on the leaf's own road (`infer_gpu::Slot`).
* **The policy branch** reads the trunk's Pokemon rows (before its pooling, as `qhead.QNet` reads
  them) through one round of attention, a context per side from the two side vectors and the
  field, and each action through `qhead`'s action encoding (`kind`, `target`, `slot_pos`,
  `slot_mlp`, `act_mlp`), with or without the dex's move properties and the port's
  per-candidate features (``properties``). Then one small MLP per action
  (``Linear(act_dim, policy_hidden) -> GELU -> Linear(policy_hidden, 1)``, Milestone 0's head):
  a logit per action of each side, read as that side's policy.
* **Mirror symmetry by construction**: every layer is per Pokemon, per side or a permutation-
  equivariant attention, and side s's context is (own side, other side, field); so the mirrored
  position with the pools exchanged gives ``pol0(mirror s, acts1, acts0) == pol1(s, acts0,
  acts1)``, and ``V(mirror s) = 1 - V(s)``.

The file (`save_vpq` / `load_vpq`) holds ``kind`` "vpq", the regulation, the vocabulary's
fingerprint and table sizes, both configs, the move table (with properties) and the weights.
`load_vpq` grows the trunk's embedding tables onto a vocabulary that only appended ids, in the
file's own regulation or in one whose order extends it (an M-C file onto M-D), as
`value.load_model` does. `bootstrap`
builds one warm: the trunk from a value net (``value-mc*.pt``) and the action layers from a Q
(``q-mc*.pt``) where their shapes agree. `RemoteVP` asks a served `vpq` arm (op ``vp_batch``).
"""

from __future__ import annotations

import contextlib
import json
import socket
import time
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, field
from multiprocessing import shared_memory
from pathlib import Path
from typing import Any

import numpy as np

from .qhead import FEATURE_WIDTH, POSITION_ARRAYS, SLOTS, TARGET_ALLY, TARGET_FOE

KIND = "vpq"


@dataclass(slots=True)
class VPQConfig:
    """The policy branch's sizes. The trunk's are a `value.ValueConfig` beside it."""

    act_dim: int = 128
    #: The per-action head's hidden width (Milestone 0: 128).
    policy_hidden: int = 128
    #: Dropout inside `act_mlp` (training only), as `qhead.QConfig`'s.
    dropout: float = 0.1
    #: True: a move is its id plus the dex's fixed properties (`qhead.move_table`), and an
    #: action reads the port's per-candidate numbers (`qhead.port_features`). False: ids only.
    properties: bool = True
    #: One round of attention over the Pokemon rows before the actions read them (Milestone 0's
    #: P-vtrunk). The Rust server implements the branch with it only. A trunk with its own
    #: Transformer blocks (`ValueConfig.trunk_blocks`, offline only) already attends, so
    #: `tools/train_vpq.py` turns this off for one unless told otherwise (`--policy-attend`).
    attend: bool = True


def _torch() -> Any:  # noqa: ANN401
    import torch

    return torch


def build_vpq(  # noqa: C901, PLR0915
    encoder: Any,  # noqa: ANN401
    config: VPQConfig,
    value_config: Any = None,  # noqa: ANN401 - a value.ValueConfig
    table: np.ndarray | None = None,
) -> Any:  # noqa: ANN401
    """A `VPQNet` over `encoder`'s arrays: `value.build(encoder, value_config)` as its trunk and
    the policy branch on top. With `config.properties` it needs `table` (`qhead.move_table`)."""
    torch = _torch()
    nn = torch.nn
    from .value import ValueConfig, build

    vc = value_config if value_config is not None else ValueConfig(state_inputs=True, bind_inputs=True)
    if config.properties and table is None:
        raise ValueError("a VPQ with properties needs the move table")
    props = int(table.shape[1]) if config.properties and table is not None else 0
    extra = FEATURE_WIDTH if config.properties else 0

    class VPQNet(nn.Module):
        """The leaf's trunk and value head; the Pokemon rows -> attention -> actions -> logits."""

        def __init__(self) -> None:
            super().__init__()
            c = config
            self.config = c
            self.value_config = vc
            self.trunk = build(encoder, vc)
            widths = self.trunk.in_widths
            tc = self.trunk.config
            mon_dim, side_dim, move_dim = tc.mon_dim, tc.side_dim, tc.move_dim
            if props:
                self.register_buffer("move_props", torch.from_numpy(np.asarray(table, dtype=np.float32)))
            if c.attend:
                self.attend = nn.MultiheadAttention(mon_dim, 4, batch_first=True)
                self.attend_norm = nn.LayerNorm(mon_dim)
            self.context = nn.Sequential(
                nn.Linear(2 * side_dim + widths["field"], c.act_dim),
                nn.LayerNorm(c.act_dim),
                nn.GELU(),
            )
            self.kind = nn.Embedding(3, 16)
            self.target = nn.Embedding(3, 8)
            self.slot_pos = nn.Embedding(SLOTS, c.act_dim)
            slot_in = 16 + mon_dim + move_dim + props + 1 + 8 + mon_dim + mon_dim
            self.slot_mlp = nn.Sequential(
                nn.Linear(slot_in, c.act_dim),
                nn.LayerNorm(c.act_dim),
                nn.GELU(),
                nn.Linear(c.act_dim, c.act_dim),
            )
            self.act_mlp = nn.Sequential(
                nn.Linear(2 * c.act_dim + extra, c.act_dim),
                nn.LayerNorm(c.act_dim),
                nn.GELU(),
                nn.Dropout(c.dropout),
                nn.Linear(c.act_dim, c.act_dim),
                nn.LayerNorm(c.act_dim),
                nn.GELU(),
            )
            self.policy_head = nn.Sequential(
                nn.Linear(c.act_dim, c.policy_hidden), nn.GELU(), nn.Linear(c.policy_hidden, 1)
            )

        # ---- the value road: the trunk alone

        def forward_value(self, batch: dict[str, Any]) -> Any:  # noqa: ANN401
            """(B,) the win logit of side 0: the trunk's own forward pass, nothing else."""
            return self.trunk(batch)

        def forward(self, batch: dict[str, Any]) -> Any:  # noqa: ANN401
            return self.trunk(batch)

        # ---- the policy road

        def _value_from(self, sides: Any, batch: dict[str, Any]) -> Any:  # noqa: ANN401
            t = self.trunk
            field_cols = t.columns(batch, "field")
            ours, theirs = sides[:, 0], sides[:, 1]
            forward = t.head(torch.cat([ours, theirs, field_cols], dim=-1))
            mirrored = t.head(torch.cat([theirs, ours, field_cols], dim=-1))
            return (forward - mirrored).squeeze(-1)

        def rows_and_sides(self, batch: dict[str, Any]) -> tuple[Any, Any]:  # noqa: ANN401
            """The trunk's (B, 2, M, mon_dim) Pokemon rows and (B, 2, side_dim) side vectors."""
            sides, mon = self.trunk._sides_and_mons(batch)  # noqa: SLF001
            return mon, sides

        def attended(self, mon: Any, batch: dict[str, Any]) -> Any:  # noqa: ANN401
            if not self.config.attend:
                return mon
            b, s, m, d = mon.shape
            flat = mon.reshape(b, s * m, d)
            here = batch["mask"].reshape(b, s * m) > 0
            att, _w = self.attend(flat, flat, flat, key_padding_mask=~here)
            return self.attend_norm(flat + torch.nan_to_num(att)).reshape(b, s, m, d)

        def encode_actions(self, h: Any, ctx: Any, side: int, acts: Any, feats: Any = None) -> Any:  # noqa: ANN401
            """(B, N, act_dim) for `side`'s actions (B, N, 2, 7), as `qhead.QNet.encode_actions`."""
            b, n = acts.shape[:2]
            zero = torch.zeros(b, 1, h.shape[-1], device=h.device, dtype=h.dtype)

            def rows(of_side: Any, index: Any) -> Any:  # noqa: ANN401
                table_ = torch.cat([of_side, zero], dim=1)  # row M is "nobody"
                safe = torch.where(index < 0, torch.full_like(index, of_side.shape[1]), index)
                flat = safe.reshape(b, -1)
                got = torch.gather(table_, 1, flat.unsqueeze(-1).expand(-1, -1, table_.shape[-1]))
                return got.reshape(*index.shape, table_.shape[-1])

            own = h[:, side]
            foe = h[:, 1 - side]
            kind = acts[..., 0].clamp(min=0)
            actor = rows(own, acts[..., 1])
            move_ids = acts[..., 2].clamp(min=0)
            move = self.trunk.move(move_ids)
            if props:
                move = torch.cat([move, self.move_props[move_ids]], dim=-1)
            mega = acts[..., 3].clamp(min=0).unsqueeze(-1).to(h.dtype)
            tkind = acts[..., 4].clamp(min=0)
            trow = acts[..., 5]
            at_foe = rows(foe, torch.where(tkind == TARGET_FOE, trow, torch.full_like(trow, -1)))
            at_ally = rows(own, torch.where(tkind == TARGET_ALLY, trow, torch.full_like(trow, -1)))
            switch = rows(own, acts[..., 6])
            x = torch.cat(
                [self.kind(kind), actor, move, mega, self.target(tkind), at_foe + at_ally, switch], dim=-1
            )
            slots = self.slot_mlp(x) + self.slot_pos.weight  # (B,N,2,act)
            pair = slots.sum(2)
            parts = [pair, ctx.unsqueeze(1).expand(-1, n, -1)]
            if extra:
                parts.append(feats)
            return self.act_mlp(torch.cat(parts, dim=-1))

        def forward_vp(
            self, batch: dict[str, Any], acts0: Any, acts1: Any, feats0: Any = None, feats1: Any = None
        ) -> tuple[Any, Any, Any]:  # noqa: ANN401
            """(v_logit (B,), pol0 (B, N0), pol1 (B, N1)) in one pass: the trunk once, its value
            head, and each side's actions' logits."""
            mon, sides = self.rows_and_sides(batch)
            v = self._value_from(sides, batch)
            h = self.attended(mon, batch)
            field_cols = self.trunk.columns(batch, "field")
            ctx0 = self.context(torch.cat([sides[:, 0], sides[:, 1], field_cols], dim=-1))
            ctx1 = self.context(torch.cat([sides[:, 1], sides[:, 0], field_cols], dim=-1))
            u = self.encode_actions(h, ctx0, 0, acts0, feats0)
            w = self.encode_actions(h, ctx1, 1, acts1, feats1)
            return v, self.policy_head(u).squeeze(-1), self.policy_head(w).squeeze(-1)

        def forward_aux_vp(
            self, batch: dict[str, Any], acts0: Any, acts1: Any, feats0: Any = None, feats1: Any = None
        ) -> tuple[Any, Any, Any, Any, dict[str, Any]]:  # noqa: ANN401
            """`forward_vp` with the trunk's training heads (`ValueNet.forward_heads`): (v_logit,
            pol0, pol1, aux or None, named aux outputs)."""
            t = self.trunk
            sides, mon = t._sides_and_mons(batch)  # noqa: SLF001
            field_cols = t.columns(batch, "field")
            ours, theirs = sides[:, 0], sides[:, 1]
            last, hidden = t.head[-1], t.head[:-1]
            h_forward = hidden(torch.cat([ours, theirs, field_cols], dim=-1))
            h_mirrored = hidden(torch.cat([theirs, ours, field_cols], dim=-1))
            v = (last(h_forward) - last(h_mirrored)).squeeze(-1)
            aux = t.aux(h_forward) - t.aux(h_mirrored) if hasattr(t, "aux") else None
            named: dict[str, Any] = {}
            if hasattr(t, "aux_heads"):
                from .value import AUX_TARGETS

                for name, head in t.aux_heads.items():
                    kind = AUX_TARGETS[name][0]
                    if kind == "anti":
                        named[name] = head(h_forward) - head(h_mirrored)
                    elif kind == "sym":
                        named[name] = head(h_forward) + head(h_mirrored)
                    elif kind == "side":
                        named[name] = torch.stack([head(h_forward), head(h_mirrored)], dim=1)
                    else:
                        per_side = torch.stack([h_forward, h_mirrored], dim=1)
                        context = per_side.unsqueeze(2).expand(-1, -1, mon.shape[2], -1)
                        named[name] = head(torch.cat([mon, context], dim=-1)).squeeze(-1)
            h = self.attended(mon, batch)
            ctx0 = self.context(torch.cat([ours, theirs, field_cols], dim=-1))
            ctx1 = self.context(torch.cat([theirs, ours, field_cols], dim=-1))
            u = self.encode_actions(h, ctx0, 0, acts0, feats0)
            w = self.encode_actions(h, ctx1, 1, acts1, feats1)
            return v, self.policy_head(u).squeeze(-1), self.policy_head(w).squeeze(-1), aux, named

    return VPQNet()


def is_vpq_file(path: str | Path) -> bool:
    """Whether `path` is a `save_vpq` file (read without torch's weights: the pickle's head)."""
    torch = _torch()
    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    return isinstance(blob, dict) and blob.get("kind") == KIND


def save_vpq(path: str | Path, net: Any, encoder: Any, *, meta: dict[str, Any] | None = None) -> None:  # noqa: ANN401
    """Write `net` (`build_vpq`) with what reads it back: the configs, the regulation, the
    vocabulary's fingerprint, the move table (with properties) and the weights (the trunk's
    training-only heads dropped, as `value.save_model` drops them for use), and the schema-1
    manifest (`ckptinfo.build_manifest`) naming the columns the trunk reads."""
    from .ckptinfo import active_column, build_manifest, encoder_columns
    from .encode import ENCODING_REVISION

    torch = _torch()
    state = {
        k: v.detach().cpu()
        for k, v in net.state_dict().items()
        if not k.startswith(("trunk.aux", "move_props"))
    }
    vc = asdict(net.value_config)
    vc["aux_weight"] = 0.0
    vc["aux_targets"] = ""
    active = int(net.trunk.active_feature)
    columns = encoder_columns(encoder, net.trunk.in_widths)
    blob = {
        "kind": KIND,
        "regulation": encoder.vocab.format_id,
        "vocab_fingerprint": encoder.vocab.fingerprint(),
        # Rows per table, index 0 included: what `load_vpq` cuts a grown vocabulary back to
        # before comparing fingerprints. A file from before this key is read off its tables.
        "vocab_sizes": dict(encoder.vocab.sizes),
        "config": asdict(net.config),
        "value_config": vc,
        "active_feature": active,
        "move_table": None if not net.config.properties else net.move_props.detach().cpu().numpy(),
        "state": state,
        "meta": dict(meta or {}),
        "manifest": build_manifest(
            kind=KIND,
            regulation=encoder.vocab.format_id,
            vocab_fingerprint=encoder.vocab.fingerprint(),
            vocab_sizes=dict(encoder.vocab.sizes),
            encoding_revision=ENCODING_REVISION,
            columns=columns,
            config={"config": asdict(net.config), "value_config": vc},
            active_feature=active_column(columns, active),
        ),
    }
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    torch.save(blob, tmp)
    tmp.replace(out)


def vocab_sizes(blob: dict[str, Any]) -> dict[str, int]:
    """Rows per table (index 0 included) a `save_vpq` file was trained with (`qhead.vocab_sizes`)."""
    from . import qhead

    return qhead.vocab_sizes(blob)


def _padded_move_table(encoder: Any) -> np.ndarray:  # noqa: ANN401
    from . import qhead

    return qhead.padded_move_table(encoder)


def _grown_onto(
    blob: dict[str, Any], encoder: Any, path: str | Path  # noqa: ANN401
) -> tuple[dict[str, Any], Any, dict[str, Any]]:
    """(state, move table, meta) of `blob` for `encoder`'s vocabulary, which extends the file's
    (`qhead.grown_onto`, which a Q loads by too)."""
    from . import qhead

    return qhead.grown_onto(blob, encoder, path)


def load_vpq(  # noqa: C901
    path: str | Path,
    device: str = "cpu",
    *,
    encoder: Any = None,  # noqa: ANN401
    grow_mon: bool = False,
    mon_at: int | str | None = None,
) -> Any:  # noqa: ANN401
    """A saved VPQ in eval mode on `device`, for `encoder`'s vocabulary (the file's own
    regulation's when omitted).

    The same vocabulary loads as saved, the move table the file carries included. A
    vocabulary that only appended ids -- the file's regulation re-dumped, or a regulation whose
    order extends the file's (`encoder` for M-D, an M-C file) -- loads grown (`_grown_onto`)
    with `meta["vocab_grown_from"]` (and `["vocab_extended_from"]` across regulations). Any
    other vocabulary is refused. ``net.vocab_fingerprint`` is the encoder's.

    `grow_mon` (Phase D-1): when the encoder's per-Pokemon block is wider than the file's, the
    trunk's first layer is widened with zero columns (`value.widen_mon_state`, inserted before
    the file's column `mon_at`, default after its last) and ``meta["mon_inputs_grown_from"]``
    is the file's per-Pokemon width; every other weight must fit as it is. Without it a wider
    encoder is refused. A file whose manifest names its columns places the new ones by name
    (`value.mon_insertions`, ``mon_at`` None or `value.AUTO`; an explicit one must agree); the
    active column is looked up by name (`value.resolve_active`).
    """
    torch = _torch()
    from .ckptinfo import manifest_of
    from .encode import Encoder
    from .regulation import load_regulation
    from .value import ValueConfig, mon_insertions, mon_layer_index, resolve_active, widen_mon_state

    blob = torch.load(Path(path), map_location="cpu", weights_only=False)
    if blob.get("kind") != KIND:
        raise ValueError(f"{path} is not a VPQ file (kind {blob.get('kind')!r})")
    manifest = manifest_of(blob)
    if encoder is None:
        encoder = Encoder(load_regulation(blob["regulation"]))
    state, move_table, meta = blob["state"], blob.get("move_table"), blob.get("meta", {})
    if blob["vocab_fingerprint"] != encoder.vocab.fingerprint():
        state, move_table, meta = _grown_onto(blob, encoder, path)
    net = build_vpq(
        encoder, VPQConfig(**blob["config"]), ValueConfig(**blob["value_config"]), move_table
    )
    runs: list[tuple[int, int]] = []
    key = "trunk.mon_mlp.0.weight"
    have = int(state[key].shape[1]) if key in state else None
    want = int(net.state_dict()[key].shape[1])
    if have is not None and have != want:
        if not grow_mon or have > want:
            raise ValueError(
                f"{path}: the trunk's per-Pokemon layer reads {have} columns and this encoder's "
                f"net {want}: the encoder gained or lost a per-Pokemon feature"
                + ("" if have > want else " (load with grow_mon to widen it with zero columns)")
            )
        added = want - have
        mon_width = net.trunk.in_widths["mon"] - added
        old_cols = (manifest["encoding"]["columns"] or {}).get("mon")
        new_cols = list(encoder.mon_names)[: net.trunk.in_widths["mon"]]
        from .value import check_widened_mon_layout

        runs = mon_insertions(old_cols, new_cols, added, mon_at)
        check_widened_mon_layout(net.trunk, new_cols)
        inserts = [(mon_layer_index(net.value_config, mon_width, at), n) for at, n in runs]
        state, _added = widen_mon_state(net, state, inserts=inserts)
        meta = {**(meta or {}), "mon_inputs_grown_from": mon_width}
    stored_active = manifest["active_feature"]
    net.trunk.active_feature = resolve_active(
        blob["active_feature"] if stored_active is None else stored_active, encoder.mon_names, runs
    )
    missing, unexpected = net.load_state_dict(state, strict=False)
    allowed = {"move_props"}
    if unexpected or any(k not in allowed for k in missing):
        raise ValueError(f"{path}: weights do not fit the net (missing {missing}, unexpected {unexpected})")
    net.vocab_fingerprint = encoder.vocab.fingerprint()
    net.meta = meta
    return net.to(device).eval()


def bootstrap(
    encoder: Any,  # noqa: ANN401
    config: VPQConfig,
    *,
    value: str | Path | None = None,
    q: str | Path | None = None,
    value_config: Any = None,  # noqa: ANN401
    seed: int = 0,
    grow_mon: bool = False,
    mon_at: int | str | None = None,
) -> Any:  # noqa: ANN401
    """A fresh VPQ, warm where files are given: the trunk (and its value head) from the value
    net `value`, and the policy branch's layers from the Q `q` (`attend`, `context`, `kind`,
    `target`, `slot_pos`, `slot_mlp`, `act_mlp`) wherever the shapes agree. A layer whose input
    differs only by the properties' columns (a Q with them into a VPQ without) keeps the columns
    the VPQ reads. The policy head is always fresh. `grow_mon` / `mon_at` widen a value net
    narrower in its per-Pokemon block (`value.load_model`)."""
    torch = _torch()
    from . import qhead
    from .value import load_model

    torch.manual_seed(seed)
    vc = value_config
    leaf = None
    if value is not None:
        leaf, leaf_meta = load_model(value, encoder, grow_mon=grow_mon, mon_at=mon_at)
        vc = leaf.config
    table = qhead.move_table(encoder.reg, encoder.vocab) if config.properties else None
    if table is not None:
        rows = encoder.vocab.sizes["move"]
        if table.shape[0] < rows:
            table = np.concatenate([table, np.zeros((rows - table.shape[0], table.shape[1]), np.float32)])
    net = build_vpq(encoder, config, vc, table)
    if leaf is not None:
        state = {k: v for k, v in leaf.state_dict().items() if not k.startswith(("aux", "move_props"))}
        net.trunk.load_state_dict(state, strict=False)
        net.trunk.active_feature = leaf.active_feature
        if leaf_meta.get("mon_inputs_grown_from") is not None:
            net.meta = {"mon_inputs_grown_from": leaf_meta["mon_inputs_grown_from"]}
    if q is not None:
        copy_policy_layers(net, qhead.load_q(q, "cpu"))
    return net


def copy_policy_layers(net: Any, source: Any) -> list[str]:  # noqa: ANN401
    """Copy the action layers of `source` (a `qhead.QNet` or another VPQ) into `net` where the
    names and shapes agree; a first layer whose input is wider by the properties' columns keeps
    the columns `net` reads. The names copied."""
    torch = _torch()
    own = net.state_dict()
    copied = []
    prefixes = (
        "attend.",
        "attend_norm.",
        "context.",
        "kind.",
        "target.",
        "slot_pos.",
        "slot_mlp.",
        "act_mlp.",
        "policy_head.",
    )
    with torch.no_grad():
        for name, tensor in source.state_dict().items():
            if not name.startswith(prefixes) or name not in own:
                continue
            target = own[name]
            if tuple(target.shape) == tuple(tensor.shape):
                target.copy_(tensor)
                copied.append(name)
            elif target.dim() == 2 and tensor.dim() == 2 and target.shape[0] == tensor.shape[0]:
                if name == "act_mlp.0.weight" and tensor.shape[1] == target.shape[1] + FEATURE_WIDTH:
                    target.copy_(tensor[:, : target.shape[1]])
                    copied.append(name)
                elif name == "slot_mlp.0.weight" and tensor.shape[1] > target.shape[1]:
                    cut = tensor.shape[1] - target.shape[1]  # the properties' columns
                    mon = net.trunk.config.mon_dim
                    lo = 16 + mon + net.trunk.config.move_dim
                    target.copy_(torch.cat([tensor[:, :lo], tensor[:, lo + cut :]], dim=1))
                    copied.append(name)
    return copied


def _padded(requests: Sequence[dict[str, np.ndarray]], key: str, dtype: Any) -> np.ndarray:  # noqa: ANN401
    longest = max(len(r[key]) for r in requests)
    first = np.asarray(requests[0][key])
    out = np.zeros((len(requests), longest, *first.shape[1:]), dtype=dtype)
    for n, r in enumerate(requests):
        got = np.asarray(r[key], dtype=dtype)
        out[n, : len(got)] = got
    return out


def vp_outputs(
    net: Any,
    requests: Sequence[dict[str, np.ndarray]],
    device: Any,  # noqa: ANN401
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(V, logits0, logits1) of each request in ONE forward pass: V side 0's win probability,
    the logits each side's policy (float64). A request is `qrank._pool_arrays`' arrays. A padded
    action reads only its own position and itself, so it changes no real logit."""
    torch = _torch()
    if not requests:
        return []
    sizes = [(len(r["acts0"]), len(r["acts1"])) for r in requests]
    batch = {
        name: torch.from_numpy(np.ascontiguousarray(np.concatenate([r[name] for r in requests], axis=0))).to(
            device
        )
        for name in POSITION_ARRAYS
    }
    acts = [torch.from_numpy(_padded(requests, f"acts{s}", np.int64)).to(device) for s in (0, 1)]
    feats: list[Any] = [None, None]
    if net.config.properties:
        feats = [torch.from_numpy(_padded(requests, f"feats{s}", np.float32)).to(device) for s in (0, 1)]
    with torch.no_grad():
        v, p0, p1 = net.forward_vp(batch, acts[0], acts[1], feats[0], feats[1])
        v = torch.sigmoid(v).double().cpu().numpy()
        p0 = p0.double().cpu().numpy()
        p1 = p1.double().cpu().numpy()
    return [(float(v[n]), p0[n, :n0].copy(), p1[n, :n1].copy()) for n, (n0, n1) in enumerate(sizes)]


# --------------------------------------------------------------------------------------
# the served arm


#: One request's shared block: up to `VP_CHUNK` positions, their pools and features, and the
#: answers (one float64 a position and a logit an action).
VP_BUFFER_BYTES = 32 * 1024 * 1024


@dataclass
class RemoteVP:
    """A served `vpq` arm (`--vpq-arm`): op ``vp_batch`` gives each position's V and both
    sides' policy logits in one round trip. The same shared-memory road as `qrank.RemoteQ`."""

    address: str
    model: str
    encoder: Any
    properties: bool = True
    buffer_bytes: int = VP_BUFFER_BYTES
    calls: int = field(default=0, init=False)
    waited: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        self._block = shared_memory.SharedMemory(create=True, size=self.buffer_bytes)
        host, _, port = self.address.rpartition(":")
        self._sock = socket.create_connection((host, int(port)))
        self._file = self._sock.makefile("rwb")
        about = self._ask({"op": "describe_vp", "model": self.model})
        if about["fingerprint"] != self.encoder.vocab.fingerprint():
            raise ValueError(f"the server's VPQ arm {self.model!r} reads another vocabulary")
        self.properties = bool(about["properties"])
        self._files = list(about["files"])
        self._digests = list(about.get("sha256", []))

    def _ask(self, request: dict[str, Any]) -> dict[str, Any]:
        self._file.write((json.dumps(request) + "\n").encode("utf-8"))
        self._file.flush()
        line = self._file.readline()
        if not line:
            raise RuntimeError("the inference server closed the connection")
        reply = json.loads(line)
        if not reply.get("ok"):
            from .inference import request_failed

            raise request_failed(reply, "VP request failed")
        return reply

    def describe(self) -> list[str]:
        return list(self._files)

    def digests(self) -> list[str]:
        return list(self._digests)

    def close(self) -> None:
        try:
            self._file.close()
            self._sock.close()
        finally:
            self._block.close()
            self._block.unlink()

    def server_json(self) -> dict[str, Any]:
        """The arm as the port's M-SM reads a server (`served::Server`)."""
        return {
            "address": self.address,
            "model": self.model,
            "shm": self._block.name,
            "bytes": int(self.buffer_bytes),
        }

    def outputs(self, arrays: Sequence[dict[str, np.ndarray]]) -> list[tuple[float, np.ndarray, np.ndarray]]:
        """(V, logits0, logits1) of each request's arrays (`qrank._pool_arrays`), one round trip."""
        from .qrank import _plan_named  # noqa: PLC2701

        view = self._block.buf
        items: list[dict[str, Any]] = []
        at = 0
        for one in arrays:
            layout, used = _plan_named(one)
            for item in layout:
                item["offset"] = int(item["offset"]) + at
            shape = (len(one["acts0"]), len(one["acts1"]))
            result_offset = (at + used + 63) & ~63
            at = (result_offset + (1 + shape[0] + shape[1]) * 8 + 63) & ~63
            if at > self.buffer_bytes:
                raise RuntimeError(f"VP requests do not fit {self.buffer_bytes} bytes")
            for item in layout:
                array = one[item["name"]]
                target = np.frombuffer(
                    view, dtype=array.dtype, count=array.size, offset=int(item["offset"])
                ).reshape(array.shape)
                np.copyto(target, array)
            items.append({"layout": layout, "shape": list(shape), "result_offset": result_offset})
        sent = time.perf_counter()
        self._ask({"op": "vp_batch", "model": self.model, "shm": self._block.name, "items": items})
        self.waited += time.perf_counter() - sent
        self.calls += 1
        out = []
        for item in items:
            n0, n1 = item["shape"]
            start = int(item["result_offset"])
            got = np.frombuffer(view[start : start + (1 + n0 + n1) * 8], dtype=np.float64).copy()
            out.append((float(got[0]), got[1 : 1 + n0], got[1 + n0 :]))
        return out

    def batched(
        self, reg: Any, asks: Sequence[tuple[Any, Any]]
    ) -> list[tuple[float, np.ndarray, np.ndarray]]:  # noqa: ANN401
        """(V, logits0, logits1) of each (position, pools)."""
        from .qrank import _pool_arrays  # noqa: PLC2701

        return self.outputs(
            [_pool_arrays(reg, self.encoder, pos, pools, self.properties) for pos, pools in asks]
        )


_INSTALLED: dict[str, Any] = {}


def install(model: Any, name: str = "") -> None:  # noqa: ANN401
    """Makes `model` (a `RemoteVP`) the process's VPQ: M-SM's ``prior="vp"`` expands by it."""
    _INSTALLED[name] = model


def installed(name: str = "") -> Any:  # noqa: ANN401
    if name not in _INSTALLED:
        raise RuntimeError("M-SM's vp prior needs a served VPQ arm (vpq.install(RemoteVP(...)))")
    return _INSTALLED[name]


@contextlib.contextmanager
def using(model: Any, name: str = "") -> Iterator[None]:  # noqa: ANN401
    """Temporarily binds `model` as the installed VPQ arm for the duration of a block."""
    had = name in _INSTALLED
    prev = _INSTALLED.get(name)
    _INSTALLED[name] = model
    try:
        yield
    finally:
        if had:
            _INSTALLED[name] = prev
        else:
            _INSTALLED.pop(name, None)


__all__ = [
    "KIND",
    "VPQConfig",
    "RemoteVP",
    "bootstrap",
    "build_vpq",
    "copy_policy_layers",
    "install",
    "installed",
    "is_vpq_file",
    "load_vpq",
    "save_vpq",
    "using",
    "vp_outputs",
]
