"""Check diagnostics against known projections and the actual relay outputs."""

import random
from dataclasses import replace

import numpy as np
import pytest
import torch

from debug_support import load, rows, same_training
from src.config.settings import ModelProbes
from src.data.volumes import Case
from src.diagnostics.probes import PROBES, Sample, ValidationProbes, measure, register_probe, rms
from src.evaluation import evaluate
from src.management.runner import execute
from src.models import MODELS, build_model
from src.models.common import Prediction
from src.operators import Sampling


@pytest.mark.parametrize("op", [Sampling("F", 3, 2, cutoff=0.8), Sampling("B", 3, 2)])
def test_analytical_relay_scores_and_blanks(op):
    ref = torch.rand(1, 1, 16, 24)
    b, u, v, c = op.bands(ref)
    pred = Prediction(
        b + u + v + c / 2, u, v, c / 2, c, torch.zeros_like(c), torch.full_like(b, 0.5)
    )
    sample = Sample(b, ref, pred, op, False)
    row = measure("ip001", sample)
    assert row["constraint_rms"] < 1e-6
    assert row["xy_rmse"] < 1e-6
    assert row["c1_rmse"] == row["u_rmse"] == row["v_rmse"] == 0
    assert row["c2_rmse"] == row["target_corner_rms"] == rms(c)
    assert row["path_difference_rms"] == rms(c)
    assert row["yx_rmse"] == row["uv_rmse"] == pytest.approx(rms(c))
    assert row["equal_rmse"] == pytest.approx(row["sr_rmse"], abs=1e-6)
    assert row["corner_improvement"] == pytest.approx(0.5)
    assert row["xy_rmse"] == 0 or row["fusion_improvement"] < 0
    assert row["psnr_gain_db"] == pytest.approx(20 * np.log10(row["base_rmse"] / row["sr_rmse"]))
    perfect = measure("ip001", replace(sample, base=ref, pred=replace(pred, image=ref)))
    assert perfect["rmse_improvement"] is None and perfect["psnr_gain_db"] is None


@pytest.mark.parametrize("name", list(MODELS))
def test_model_contract_and_missing_paths(name):
    op = Sampling()
    ref = torch.rand(1, 1, 16, 24)
    b = op.base(ref)
    model = build_model(name, width=4, depth=1).eval()
    if name == "adaptive":
        with torch.no_grad():
            model.gate.layers[-1].bias.fill_(1)
    with torch.inference_mode():
        pred = model(b, op)
        row = measure(name, Sample(b, ref, pred, op, False))
    assert row["sr_rmse"] == rms(pred.image - ref)
    if name in ("ip001", "adaptive", "xy", "yx", "three"):
        assert row["constraint_rms"] < 1e-6
        assert (row["xy_rmse"] is None) == (pred.c1 is None)
        assert (row["yx_rmse"] is None) == (pred.c2 is None)
        assert (row["equal_rmse"] is not None) == (name in ("ip001", "adaptive"))
        if name == "adaptive":
            assert row["weight_mean"] > 0.7 and row["equal_rmse"] != row["sr_rmse"]
    else:
        assert "uv_rmse" not in row


def test_probe_plugin_receives_only_detached_copies_and_cannot_change_rng(
    tmp_path, base, monkeypatch
):
    base["training"] = {"epochs": 2}
    base["model"]["name"] = "direct"
    plain = execute(load(tmp_path, base))
    monkeypatch.setattr("src.diagnostics.probes.PROBES", PROBES.copy())

    @register_probe("direct")
    def extension(sample):
        assert sample.pred.image.device.type == "cpu" and not sample.pred.image.requires_grad
        sample.pred.image.zero_()
        random.random()
        np.random.random()
        torch.rand(2)
        return {"custom_metric": 42.0}

    with pytest.raises(ValueError, match="Duplicate"):
        register_probe("direct")(extension)
    base["debug"] = {"model_probes": {"enabled": True}}
    run = execute(load(tmp_path, base))
    same_training(run, plain)
    assert not (run / "debug/predictions").exists()
    assert [i["custom_metric"] for i in rows(run / "debug/probes/summary.csv")] == ["42.0", "42.0"]


def test_mixed_sources_are_summarized_separately_and_selection_ignores_batch_size(tmp_path):
    model = build_model("ip001", width=4, depth=1)
    image, raw = tmp_path / "image.npy", tmp_path / "raw.npy"
    np.save(image, torch.rand(6, 16, 24).numpy())
    np.save(raw, torch.randn(3, 2, 16, 24, dtype=torch.complex64).numpy())
    cases = [
        Case("a", "val", "T1", image, "npy"),
        Case("b", "val", "T1", raw, "kspace", kspace_path=raw),
    ]

    def sample(batch, count):
        root = tmp_path / f"{batch}-{count}"
        probe = ValidationProbes(root, "ip001", 17, ModelProbes(enabled=True, samples=count))
        evaluate(model, cases, Sampling(), batch, probes=probe.start(1, 1))
        probe.finish()
        return rows(root / "debug/probes/metrics.csv"), rows(root / "debug/probes/summary.csv")

    data, summary = sample(2, 12)
    assert [(s["source"], s["samples"]) for s in summary] == [("image", "6"), ("kspace", "3")]
    for group in summary:
        selected = [r for r in data if r["source"] == group["source"]]
        assert float(group["sr_rmse"]) == pytest.approx(
            np.mean([float(i["sr_rmse"]) for i in selected])
        )
        assert bool(group["target_corner_rms"]) == (group["source"] == "image")

    def selection(batch):
        return [(i["case_number"], i["slice"]) for i in sample(batch, 4)[0]]

    assert selection(1) == selection(4)
    holdout = replace(cases[0], split="test", path=tmp_path / "unavailable.npy")
    with pytest.raises(ValueError, match="standard validation"):
        evaluate(model, [holdout], Sampling(), 2, probes=object())
