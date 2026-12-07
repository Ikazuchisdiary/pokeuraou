"""Phase D-1: a checkpoint loads into a net whose per-Pokemon block is wider (`grow_mon_inputs`).

A future encoder may name two more volatiles (``commanded`` / ``commanding`` land in
``volatile_other`` today). A value net or VPQ trained before that loads with the new columns'
weights at exactly zero, so it answers as before on any input; widening never shrinks, and only
the per-Pokemon first layer may differ in shape.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pokeuraou import qhead, qrank, vpq  # noqa: E402
from pokeuraou.damage import register_mega_stones  # noqa: E402
from pokeuraou.encode import Encoder  # noqa: E402
from pokeuraou.value import (  # noqa: E402
    ValueConfig,
    build,
    grow_mon_inputs,
    load_model,
    mon_layer_index,
    parse_mon_at,
    save_model,
    widen_mon_state,
)

from .test_vpq import _net, _positions  # noqa: E402

EXTRA = 2


class _Wider:
    """`base` with `EXTRA` per-Pokemon columns inserted before column `at` (None: after the
    last, behind the bind columns): the widths a net built for it reads."""

    def __init__(self, base: Encoder, at: int | None) -> None:
        self._base = base
        self._at = at
        names = list(base.mon_names)
        where = len(names) if at is None else at
        self.mon_names = tuple(names[:where] + [f"new_{i}" for i in range(EXTRA)] + names[where:])

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self._base, name)

    def _grown(self, widths: dict[str, int]) -> dict[str, int]:
        out = dict(widths)
        if self._at is None or self._at <= out["mon"]:
            out["mon"] += EXTRA
        return out

    @property
    def widths(self) -> dict[str, int]:
        return self._grown(self._base.widths)

    @property
    def state_widths(self) -> dict[str, int]:
        return self._base.state_widths if self._at is None else self._grown(self._base.state_widths)

    @property
    def base_widths(self) -> dict[str, int]:
        return self._base.base_widths if self._at is None else self._grown(self._base.base_widths)


@pytest.fixture(scope="module")
def encoder(reg):
    register_mega_stones(reg)
    return Encoder(reg)


@pytest.fixture(scope="module")
def requests(reg, encoder):
    out = []
    for pos in _positions(reg, 4):
        pools = (qhead.legal_pool(reg, pos, 0), qhead.legal_pool(reg, pos, 1))
        out.append(qrank._pool_arrays(reg, encoder, pos, pools, True))  # noqa: SLF001
    return out


def _at(encoder: Encoder, where: str) -> int | None:
    """None (append), 0 (before ``is_active``), or the column of ``volatile_other``."""
    if where == "end":
        return None
    if where == "start":
        return 0
    return encoder.mon_names.index("volatile_other")


def _wide(requests: list[dict], at: int | None, fill: float = 0.0) -> list[dict]:
    out = []
    for r in requests:
        mon = r["mon"]
        where = mon.shape[-1] if at is None else at
        new = np.full((*mon.shape[:-1], EXTRA), fill, dtype=mon.dtype)
        out.append({**r, "mon": np.concatenate([mon[..., :where], new, mon[..., where:]], axis=-1)})
    return out


# --------------------------------------------------------------------------------------
# the state dict


def test_grow_mon_inputs_pads_exact_zero_columns() -> None:
    w = torch.arange(12, dtype=torch.float32).reshape(3, 4) + 1
    state = {"trunk.mon_mlp.0.weight": w, "trunk.mon_mlp.0.bias": torch.ones(3)}
    end = grow_mon_inputs(state, 6)
    assert end["trunk.mon_mlp.0.weight"].shape == (3, 6)
    assert torch.equal(end["trunk.mon_mlp.0.weight"][:, :4], w)
    assert torch.count_nonzero(end["trunk.mon_mlp.0.weight"][:, 4:]) == 0
    assert end["trunk.mon_mlp.0.bias"] is state["trunk.mon_mlp.0.bias"]
    mid = grow_mon_inputs(state, 6, at=1)["trunk.mon_mlp.0.weight"]
    assert torch.equal(mid[:, :1], w[:, :1]) and torch.equal(mid[:, 3:], w[:, 1:])
    assert torch.count_nonzero(mid[:, 1:3]) == 0
    same = grow_mon_inputs(state, 4)
    assert torch.equal(same["trunk.mon_mlp.0.weight"], w)
    assert state["trunk.mon_mlp.0.weight"] is w  # not modified


def test_grow_mon_inputs_refuses_a_shrink_and_a_missing_layer() -> None:
    state = {"mon_mlp.0.weight": torch.ones(3, 4)}
    with pytest.raises(ValueError, match="cannot be dropped"):
        grow_mon_inputs(state, 3)
    with pytest.raises(ValueError, match="insert at"):
        grow_mon_inputs(state, 6, at=5)
    with pytest.raises(ValueError, match="per-Pokemon first layers"):
        grow_mon_inputs({"side_mlp.0.weight": torch.ones(3, 4)}, 6)


def test_mon_layer_index_maps_block_columns_to_the_first_layer(encoder) -> None:
    config = ValueConfig(state_inputs=True, bind_inputs=True)
    net = build(encoder, config)
    width = encoder.widths["mon"]
    start = config.species_dim + config.ability_dim + config.item_dim + config.move_dim
    assert mon_layer_index(config, width, 0) == start
    assert mon_layer_index(config, width, width) == net.mon_mlp[0].in_features
    ids = encoder.mon_names.index("locked_move_id")
    # Before the first move id is a place in the layer; between the two ids is not.
    assert mon_layer_index(config, width, ids) == start + ids
    with pytest.raises(ValueError, match="move id"):
        mon_layer_index(config, width, ids + 1)
    # The first bind column comes after both move ids' embeddings.
    bind = encoder.mon_names.index("bind_out")
    assert mon_layer_index(config, width, bind) == start + ids + 2 * config.move_dim


# --------------------------------------------------------------------------------------
# a VPQ


@pytest.mark.parametrize("where", ["end", "volatile", "start"])
@pytest.mark.parametrize("properties", [True, False])
def test_a_narrower_vpq_loads_widened_and_answers_the_same(
    reg, encoder, requests, tmp_path, where, properties
):
    narrow = _net(reg, encoder, properties)
    asked = [r if properties else {k: v for k, v in r.items() if not k.startswith("feats")} for r in requests]
    path = tmp_path / "narrow.pt"
    vpq.save_vpq(path, narrow, encoder)
    at = _at(encoder, where)
    wide_encoder = _Wider(encoder, at)
    with pytest.raises(ValueError, match="per-Pokemon"):
        vpq.load_vpq(path, encoder=wide_encoder)
    wide = vpq.load_vpq(path, encoder=wide_encoder, grow_mon=True, mon_at=at)
    assert wide.trunk._active_feature == wide_encoder.mon_names.index("is_active")  # noqa: SLF001
    assert wide.meta["mon_inputs_grown_from"] == encoder.widths["mon"]
    assert wide.trunk.mon_mlp[0].in_features == narrow.trunk.mon_mlp[0].in_features + EXTRA
    here = vpq.vp_outputs(narrow, asked, "cpu")
    for fill in (0.0, 0.75):  # zero weights: any value of the new columns reads as nothing
        there = vpq.vp_outputs(wide, _wide(asked, at, fill), "cpu")
        for (v, l0, l1), (w, m0, m1) in zip(here, there, strict=True):
            assert abs(v - w) < 1e-7
            assert np.abs(l0 - m0).max() < 1e-6 and np.abs(l1 - m1).max() < 1e-6
    batch = {k: torch.from_numpy(np.concatenate([r[k] for r in asked])) for k in qhead.POSITION_ARRAYS}
    wide_batch = {
        k: torch.from_numpy(np.concatenate([r[k] for r in _wide(asked, at)])) for k in qhead.POSITION_ARRAYS
    }
    with torch.no_grad():
        diff = (narrow.forward_value(batch) - wide.forward_value(wide_batch)).abs().max()
    assert float(diff) < 1e-7
    # The control that can fail: the new columns' weights moved, the answer moves with them.
    with torch.no_grad():
        layer = wide.trunk.mon_mlp[0].weight
        start = (
            layer.shape[1] - EXTRA
            if at is None
            else mon_layer_index(wide.value_config, encoder.widths["mon"], at)
        )
        layer[:, start : start + EXTRA] = torch.randn(layer.shape[0], EXTRA)
        moved = wide.forward_value(
            {**wide_batch, "mon": torch.from_numpy(np.concatenate([r["mon"] for r in _wide(asked, at, 1.0)]))}
        )
        assert float((narrow.forward_value(batch) - moved).abs().max()) > 1e-3


def test_a_wider_vpq_does_not_load_narrowed(reg, encoder, tmp_path) -> None:
    wide_encoder = _Wider(encoder, None)
    torch.manual_seed(0)
    wide = vpq.build_vpq(
        wide_encoder, vpq.VPQConfig(properties=False), ValueConfig(state_inputs=True, bind_inputs=True)
    )
    path = tmp_path / "wide.pt"
    vpq.save_vpq(path, wide, encoder)
    with pytest.raises(ValueError, match="gained or lost"):
        vpq.load_vpq(path, encoder=encoder, grow_mon=True)


def test_only_the_per_pokemon_layer_may_differ(reg, encoder) -> None:
    narrow = _net(reg, encoder, False)
    wide = vpq.build_vpq(
        _Wider(encoder, None),
        vpq.VPQConfig(properties=False),
        ValueConfig(state_inputs=True, bind_inputs=True),
    )
    state = dict(narrow.state_dict())
    grown, added = widen_mon_state(wide, state)
    assert added == EXTRA
    state["trunk.side_mlp.0.weight"] = torch.zeros(3, 3)
    with pytest.raises(ValueError, match="side_mlp.0.weight"):
        widen_mon_state(wide, state)


# --------------------------------------------------------------------------------------
# a value net (train_value.py --init-from, train_vpq.py --init-value)


@pytest.mark.parametrize("where", ["end", "volatile", "start"])
def test_a_narrower_value_net_loads_widened(reg, encoder, requests, tmp_path, where) -> None:
    torch.manual_seed(5)
    config = ValueConfig(state_inputs=True, bind_inputs=True)
    narrow = build(encoder, config).eval()
    with torch.no_grad():
        for module in narrow.modules():
            if isinstance(module, torch.nn.LayerNorm):
                module.bias.add_(0.3 * torch.randn_like(module.bias))
    path = tmp_path / "leaf.pt"
    save_model(path, narrow, narrow.state_dict(), encoder.vocab, config, {}, widths=narrow.in_widths)
    at = _at(encoder, where)
    wide_encoder = _Wider(encoder, at)
    with pytest.raises(ValueError, match="feature widths"):
        load_model(path, wide_encoder)
    wide, meta = load_model(path, wide_encoder, grow_mon=True, mon_at=at)
    assert wide._active_feature == wide_encoder.mon_names.index("is_active")  # noqa: SLF001
    assert meta["mon_inputs_grown_from"] == encoder.widths["mon"]
    batch = {k: torch.from_numpy(np.concatenate([r[k] for r in requests])) for k in qhead.POSITION_ARRAYS}
    wide_batch = {
        k: torch.from_numpy(np.concatenate([r[k] for r in _wide(requests, at)]))
        for k in qhead.POSITION_ARRAYS
    }
    with torch.no_grad():
        assert float((narrow(batch) - wide(wide_batch)).abs().max()) < 1e-7
    # The VPQ's warm start from the value net reads the same way.
    net = vpq.bootstrap(
        wide_encoder, vpq.VPQConfig(properties=False), value=path, grow_mon=True, mon_at=at
    ).eval()
    assert net.meta["mon_inputs_grown_from"] == encoder.widths["mon"]
    with torch.no_grad():
        assert float((narrow(batch) - net.forward_value(wide_batch)).abs().max()) < 1e-7
    # A file whose other widths differ is still refused.
    other = tmp_path / "other.pt"
    save_model(
        other, narrow, narrow.state_dict(), encoder.vocab, config, {}, widths={**narrow.in_widths, "side": 1}
    )
    with pytest.raises(ValueError, match="feature widths"):
        load_model(other, wide_encoder, grow_mon=True)


def test_parse_mon_at_reads_the_flag() -> None:
    """`--grow-mon-inputs`' column: an integer, or None for ``end`` and for no flag."""
    assert parse_mon_at(None) is None
    assert parse_mon_at("end") is None
    assert parse_mon_at("7") == 7
    with pytest.raises(ValueError, match="an integer column or `end`"):
        parse_mon_at("middle")
