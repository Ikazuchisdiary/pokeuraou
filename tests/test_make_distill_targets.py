"""`tools/make_distill_targets.py`: a teacher from the mean logit of several value models.

- `pure` is the sigmoid of the mean of each model's own `predict` logits: one float32 in
  [0, 1] per row of the data, in its order. `blend70` is 0.7 x pure + 0.3 x outcome, and
  `mean_logit` is written beside them.
- The teacher is antisymmetric: on the mirrored data `mean_logit` is the negation and
  `pure` is 1 - pure (to float32 rounding).
- The meta names each model with its SHA-256 and reports, on the held-out games, the
  spread between the models and the log loss of the mean of the first K, K = 1 .. N.
- `tools/train_value.py --target-file <out> --target-key pure` (and `blend70`) reads the
  file and trains on it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="value function needs the optional learn group")

from pokeuraou.encode import ENCODING_REVISION, Encoder  # noqa: E402
from pokeuraou.regulation import load_regulation, repo_root  # noqa: E402
from pokeuraou.value import (  # noqa: E402
    ValueConfig,
    build,
    load_dataset,
    load_model,
    predict,
    save_dataset,
    save_model,
)
from tests.test_value_graph import MC, mc_dataset  # noqa: E402

CPU = torch.device("cpu")


def _tool(name: str):  # noqa: ANN202
    spec = importlib.util.spec_from_file_location(
        f"{name}_tool_distill", repo_root() / "tools" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def setup(tmp_path_factory):  # noqa: ANN001, ANN201
    """The data, its mirror, and three models of different seeds."""
    tmp = tmp_path_factory.mktemp("distill")
    encoder = Encoder(load_regulation(MC))
    dataset = mc_dataset(encoder)
    meta = {"format_id": MC, "encoding_revision": ENCODING_REVISION}
    data = tmp / "mc-encoded.npz"
    save_dataset(data, dataset, meta)
    mirrored = replace(
        dataset, encoded=dataset.encoded.mirror(), outcome=1.0 - dataset.outcome
    )
    mirror = tmp / "mirror-encoded.npz"
    save_dataset(mirror, mirrored, meta)
    models = []
    for seed in (1, 2, 3):
        config = ValueConfig(state_inputs=True, bind_inputs=True, seed=seed)
        torch.manual_seed(seed)
        net = build(encoder, config).eval()
        with torch.no_grad():  # weights big enough that the logits are not all near 0
            for p in net.head.parameters():
                p.mul_(3.0)
        path = tmp / f"m{seed}.pt"
        save_model(path, net, net.state_dict(), encoder.vocab, config, {"seed": seed},
                   widths=net.in_widths)
        models.append(path)
    return encoder, tmp, data, mirror, models


def _make(data, models, out, *extra):  # noqa: ANN001, ANN002, ANN202
    _tool("make_distill_targets").main(
        ["--data", str(data), "--models", *map(str, models), "--out", str(out),
         "--device", "cpu", "--batch-size", "64", "--holdout", "0.25", *extra]
    )
    with np.load(out) as z:
        return {k: z[k] for k in z.files}


def test_the_teacher_is_the_sigmoid_of_the_mean_logit(setup) -> None:  # noqa: ANN001
    encoder, tmp, data, _mirror, models = setup
    got = _make(data, models, tmp / "teacher.npz")
    assert set(got) == {"pure", "blend70", "mean_logit", "meta_json"}
    dataset = load_dataset(data, packed=True, cache=False)
    rows = np.arange(len(dataset))
    each = [predict(load_model(m, encoder)[0], dataset, rows, device=CPU) for m in models]
    mean = np.mean(np.stack(each).astype(np.float64), axis=0)
    for key in ("pure", "blend70", "mean_logit"):
        assert got[key].dtype == np.float32 and got[key].shape == (len(dataset),), key
    assert np.allclose(got["mean_logit"], mean, atol=1e-6)
    want = 1.0 / (1.0 + np.exp(-mean))
    assert np.allclose(got["pure"], want, atol=1e-6)
    assert got["pure"].min() >= 0.0 and got["pure"].max() <= 1.0
    assert got["pure"].std() > 0.01, "the models should not all answer 0.5"
    assert np.allclose(got["blend70"], 0.7 * got["pure"] + 0.3 * dataset.outcome, atol=1e-6)
    assert ((got["blend70"] >= 0) & (got["blend70"] <= 1)).all()


def test_the_teacher_is_antisymmetric(setup) -> None:  # noqa: ANN001
    _encoder, tmp, data, mirror, models = setup
    a = _make(data, models, tmp / "a.npz")
    b = _make(mirror, models, tmp / "b.npz")
    assert np.allclose(a["mean_logit"], -b["mean_logit"], atol=1e-5)
    assert np.allclose(a["pure"] + b["pure"], 1.0, atol=1e-6)
    # the control: the rows are not all at 0.5, where this holds for any teacher
    assert np.abs(a["pure"] - 0.5).max() > 0.05


def test_the_meta_names_the_models_and_reports_the_ensemble(setup) -> None:  # noqa: ANN001
    _encoder, tmp, data, _mirror, models = setup
    got = _make(data, models, tmp / "m.npz", "--blend", "0.5", "0.7")
    assert {"blend50", "blend70"} <= set(got)
    meta = json.loads(str(got["meta_json"]))
    assert [m["sha256"] for m in meta["models"]] == [
        hashlib.sha256(m.read_bytes()).hexdigest() for m in models
    ]
    report = meta["holdout_report"]
    assert len(report["ensemble_logloss"]) == len(models) == len(report["model_logloss"])
    assert report["ensemble_logloss"][0] == pytest.approx(report["model_logloss"][0])
    assert len(report["spread"]["pairwise"]) == 3 and report["spread"]["logit_std_mean"] > 0


def test_bad_blends_are_refused(setup) -> None:  # noqa: ANN001
    _encoder, tmp, data, _mirror, models = setup
    for bad in (["1.5"], ["0.7", "0.70"]):
        with pytest.raises(SystemExit):
            _make(data, models, tmp / "bad.npz", "--blend", *bad)


@pytest.mark.parametrize("key", ["pure", "blend70"])
def test_train_value_reads_the_teacher(setup, monkeypatch, capsys, key) -> None:  # noqa: ANN001
    _encoder, tmp, data, _mirror, models = setup
    out = tmp / f"for-train-{key}.npz"
    _make(data, models, out)
    capsys.readouterr()
    monkeypatch.setattr(
        sys, "argv",
        ["train_value.py", "--data", str(data), "--target-file", str(out), "--target-key", key,
         "--epochs", "1", "--batch-size", "16", "--device", "cpu", "--no-save",
         "--state-inputs", "--bind-inputs", "--no-cache"],
    )
    _tool("train_value").main()
    printed = capsys.readouterr().out
    assert f"target: {out}[{key}]" in printed and "epoch   1" in printed
