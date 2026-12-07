"""Phase E-2a: every checkpoint writer stores a schema-1 manifest (`ckptinfo.build_manifest`),
and `ckptinfo.manifest_of` gives the same shape for a legacy file from its top-level keys."""

from __future__ import annotations

import pickle
import zipfile
from dataclasses import asdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from pokeuraou import vpq  # noqa: E402
from pokeuraou.ckptinfo import (  # noqa: E402
    MANIFEST_SCHEMA,
    CheckpointError,
    build_manifest,
    encoder_columns,
    inspect_checkpoint,
    manifest_of,
)
from pokeuraou.damage import register_mega_stones  # noqa: E402
from pokeuraou.encode import ENCODING_REVISION, Encoder  # noqa: E402
from pokeuraou.value import ValueConfig, build, load_model, save_model  # noqa: E402

SHAPE = {"schema", "kind", "regulation", "encoding", "config", "active_feature"}
ENCODING = {"vocab_fingerprint", "vocab_sizes", "revision", "columns"}


@pytest.fixture(scope="module")
def encoder(reg):
    register_mega_stones(reg)
    return Encoder(reg)


def _zip(path: Path, blob: dict) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{path.stem}/data.pkl", pickle.dumps(blob, protocol=2))
    return path


def test_a_value_file_carries_its_manifest(encoder, tmp_path) -> None:
    config = ValueConfig(state_inputs=True, bind_inputs=True)
    net = build(encoder, config)
    path = tmp_path / "leaf.pt"
    save_model(path, net, net.state_dict(), encoder.vocab, config, {"m": 1},
               widths=net.in_widths, columns=encoder_columns(encoder, net.in_widths))
    blob = torch.load(path, map_location="cpu", weights_only=False)
    manifest = blob["manifest"]
    assert set(manifest) == SHAPE and set(manifest["encoding"]) == ENCODING
    assert manifest["schema"] == MANIFEST_SCHEMA and manifest["kind"] == "value"
    assert manifest["regulation"] == blob["format_id"] == encoder.vocab.format_id
    assert manifest["encoding"]["vocab_fingerprint"] == blob["vocab_fingerprint"]
    assert manifest["encoding"]["vocab_sizes"] == dict(encoder.vocab.sizes)
    assert manifest["encoding"]["revision"] == ENCODING_REVISION
    assert manifest["encoding"]["columns"] == {
        "mon": list(encoder.mon_names), "side": list(encoder.side_names), "field": list(encoder.field_names)
    }
    # The full config: the defaults the top-level `config` elides for older readers are here.
    assert manifest["config"] == {"config": asdict(config), "widths": dict(net.in_widths)}
    assert "aux_targets" not in blob["config"] and "aux_targets" in manifest["config"]["config"]
    assert manifest["active_feature"] == "is_active"
    assert blob["active_feature"] == net.active_feature  # the legacy integer is kept
    info = inspect_checkpoint(path)
    assert info.kind == "value" and info.manifest == manifest_of(blob) == manifest
    assert info.config == {k: blob[k] for k in ("config", "widths", "active_feature")}
    loaded, _meta = load_model(path, encoder)
    assert loaded.active_feature == net.active_feature


def test_a_value_file_without_names_records_the_index(encoder, tmp_path) -> None:
    net = build(encoder, ValueConfig())
    path = tmp_path / "leaf.pt"
    save_model(path, net, net.state_dict(), encoder.vocab, ValueConfig(), {})
    manifest = inspect_checkpoint(path).manifest
    assert manifest["encoding"]["columns"] is None
    assert manifest["active_feature"] == net.active_feature


@pytest.mark.parametrize("properties", [True, False])
def test_a_vpq_file_carries_its_manifest(reg, encoder, tmp_path, properties) -> None:
    from .test_vpq import _net

    net = _net(reg, encoder, properties)
    path = tmp_path / "vpq.pt"
    vpq.save_vpq(path, net, encoder)
    blob = torch.load(path, map_location="cpu", weights_only=False)
    manifest = blob["manifest"]
    assert manifest["kind"] == "vpq" and manifest["regulation"] == blob["regulation"]
    assert manifest["config"] == {"config": blob["config"], "value_config": blob["value_config"]}
    saved_vc = {**asdict(net.value_config), "aux_weight": 0.0, "aux_targets": ""}
    assert manifest["config"]["value_config"] == saved_vc
    assert manifest["encoding"]["columns"]["mon"] == list(encoder.mon_names)[: net.trunk.in_widths["mon"]]
    assert manifest["active_feature"] == "is_active"
    assert inspect_checkpoint(path).manifest == manifest
    back = vpq.load_vpq(path, encoder=encoder)
    assert back.trunk.active_feature == net.trunk.active_feature


LEGACY = {
    "value": {"weights": {}, "config": {"mon_dim": 160}, "format_id": "regX", "vocab_fingerprint": "v1",
              "vocab_sizes": {"species": 3}, "widths": {"mon": 100}, "active_feature": 0, "meta": {}},
    "q": {"state": {}, "config": {"rank": 32}, "regulation": "regX", "vocab_fingerprint": "v1",
          "widths": {"mon": 100}},
    "vpq": {"kind": "vpq", "regulation": "regX", "vocab_fingerprint": "v1", "config": {"act_dim": 128},
            "value_config": {"mon_dim": 160}, "active_feature": 3, "state": {}},
}


@pytest.mark.parametrize("kind", sorted(LEGACY))
def test_a_legacy_file_reads_as_a_synthesised_manifest(tmp_path, kind) -> None:
    blob = LEGACY[kind]
    manifest = manifest_of(blob)
    assert set(manifest) == SHAPE and set(manifest["encoding"]) == ENCODING
    assert manifest["schema"] == MANIFEST_SCHEMA and manifest["kind"] == kind
    assert manifest["regulation"] == "regX"
    assert manifest["encoding"]["vocab_fingerprint"] == "v1"
    assert manifest["encoding"]["columns"] is None and manifest["encoding"]["revision"] is None
    assert manifest["config"] == {k: blob[k] for k in ("config", "value_config", "widths") if k in blob}
    assert manifest["active_feature"] == blob.get("active_feature")
    # `inspect_checkpoint` reads it as it did before manifests existed.
    info = inspect_checkpoint(_zip(tmp_path / f"{kind}.pt", blob))
    old = {k: blob[k] for k in ("config", "value_config", "widths", "active_feature") if k in blob}
    assert (info.kind, info.regulation, info.vocab_fingerprint, info.config) == (kind, "regX", "v1", old)


def test_a_bad_manifest_is_refused(tmp_path) -> None:
    good = build_manifest(kind="vpq", regulation="regX", vocab_fingerprint="v1", config={"config": {}})
    blob = {**LEGACY["vpq"], "manifest": good}
    assert manifest_of(blob)["kind"] == "vpq"
    with pytest.raises(CheckpointError, match="schema"):
        manifest_of({**blob, "manifest": {**good, "schema": 2}})
    with pytest.raises(CheckpointError, match="the file's keys"):
        manifest_of({**LEGACY["value"], "manifest": good})
    with pytest.raises(CheckpointError, match="lacks"):
        inspect_checkpoint(_zip(tmp_path / "m.pt", {**blob, "manifest": {"schema": 1}}))
    with pytest.raises(ValueError, match="kind"):
        build_manifest(kind="leaf", regulation="r", vocab_fingerprint="v", config={})
    with pytest.raises(ValueError, match="not a per-Pokemon column"):
        build_manifest(kind="q", regulation="r", vocab_fingerprint="v", config={},
                       columns={"mon": ["a"]}, active_feature="is_active")
    # S3: strict manifest type validation.
    with pytest.raises(CheckpointError, match="schema"):
        manifest_of({**blob, "manifest": {**good, "schema": True}})
    with pytest.raises(CheckpointError, match="active_feature"):
        manifest_of({**blob, "manifest": {**good, "active_feature": True}})
    with pytest.raises(CheckpointError, match="active_feature"):
        manifest_of({**blob, "manifest": {**good, "active_feature": [1, 2]}})
    with pytest.raises(CheckpointError, match="active_feature"):
        manifest_of({**blob, "manifest": {**good, "active_feature": "nope"}})
    with pytest.raises(CheckpointError, match="columns"):
        bad_enc = {"vocab_fingerprint": "v1", "columns": {"mon": "abc"}}
        manifest_of({**blob, "manifest": {**good, "encoding": bad_enc}})
    with pytest.raises(CheckpointError, match="vocab_fingerprint"):
        manifest_of({**blob, "manifest": {**good, "encoding": {"vocab_fingerprint": "other"}}})


def test_mixed_legacy_and_manifest_ensemble_shares_architecture(tmp_path) -> None:
    """M1: a pre-E-2a file and a schema-1 file with the same architecture match in promote.py."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "promote_tool_m1", Path(__file__).resolve().parents[1] / "tools" / "promote.py",
    )
    assert spec is not None and spec.loader is not None
    promote = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(promote)

    legacy_blob = dict(LEGACY["value"])
    new_blob = {
        **LEGACY["value"],
        "manifest": build_manifest(
            kind="value",
            regulation="regX",
            vocab_fingerprint="v1",
            config={"config": {"mon_dim": 160, "head_layers": 2}, "widths": {"mon": 100}},
            columns={"mon": ["is_active"] + [f"f{i}" for i in range(99)]},
            active_feature="is_active",
        ),
    }
    p_old = _zip(tmp_path / "old.pt", legacy_blob)
    p_new = _zip(tmp_path / "new.pt", new_blob)
    assert promote.architecture(inspect_checkpoint(p_old)) == promote.architecture(inspect_checkpoint(p_new))
