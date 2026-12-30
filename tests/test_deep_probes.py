"""Reference checks for gradient angles, frequency budgets and relay fusion diagnostics."""

from dataclasses import replace
from itertools import combinations

import pytest
import torch

from debug_support import load, rows
from src.config.settings import GradientConflict
from src.data.volumes import Case
from src.diagnostics.conflict import GradientConflicts, compare
from src.diagnostics.deep import measure_deep
from src.diagnostics.probes import Sample
from src.management.runner import execute
from src.models import MODELS, build_model
from src.models.common import Prediction
from src.operators import Sampling
from src.training import TrainConfig, loss


@pytest.mark.parametrize("op", [Sampling("F", 3, 2, cutoff=0.75), Sampling("B", 3, 2)])
def test_known_energy_and_path_oracle(op):
    ref = torch.rand(1, 1, 16, 24)
    base, u, v, c = op.bands(ref)
    sr = base + u + v + c / 2
    pred = Prediction(sr, u, v, c / 2, c, c * 0)
    sample = Sample(base, ref, pred, op, False)
    row = measure_deep("ip001", sample, 7)
    assert row["corner_error_fraction"] == pytest.approx(1)
    assert row["u_rms_ratio"] == row["v_rms_ratio"] == 1
    assert row["corner_rms_ratio"] == 0.5
    assert row["corner_cosine"] == pytest.approx(1)
    assert row["c2_rms_ratio"] == 0 and row["c2_cosine"] is None
    assert row["oracle_c1_fraction"] == 1 and row["oracle_rmse"] < 1e-6
    assert row["best_path_rmse"] < 1e-6 and row["path_error_correlation"] is None
    assert row["oracle_gain_db"] > 80
    pred = replace(pred, c1=2 * c, c2=c * 0, image=ref)
    perfect = measure_deep("ip001", replace(sample, pred=pred), 32)
    assert perfect["path_error_correlation"] == pytest.approx(-1)
    assert perfect["corner_error_fraction"] is perfect["corner_ceiling_db"] is None
    assert perfect["residual_cosine"] == pytest.approx(1)


def test_half_energy_means_three_db_and_block_choice_reprojects():
    op = Sampling("B")
    u = torch.tensor([[1.0, -1.0], [1.0, -1.0]]).repeat(1, 1, 4, 4)
    c = torch.tensor([[1.0, -1.0], [-1.0, 1.0]]).repeat(1, 1, 4, 4)
    z = torch.zeros_like(u)
    c1, c2 = c.clone(), c.clone()
    c1[..., :4] = -1
    c2[..., 4:] = -1
    p = Prediction(z, z, z, z, c1, c2)
    ref = u + c
    row = measure_deep("ip001", Sample(z, ref, p, op, False), 4)
    assert row["u_error_fraction"] == row["corner_error_fraction"] == 0.5
    assert row["corner_ceiling_db"] == pytest.approx(3.0103)
    assert row["oracle_c1_fraction"] == 0.5 and row["oracle_rmse"] == 1
    assert row["oracle_gain_db"] == pytest.approx(3.0103)


@pytest.mark.parametrize("name", list(MODELS))
def test_shared_metrics_and_missing_model_branches(name):
    ref = torch.rand(1, 1, 16, 24)
    op = Sampling()
    base = op.base(ref)
    model = build_model(name, width=4, depth=1)
    p = model(base, op)
    row = measure_deep(name, Sample(base, ref, p, op, False), 8)
    assert row["residual_cosine"] is not None and row["residual_correlation"] is not None
    assert sum(v for k, v in row.items() if k.endswith("_error_fraction")) == pytest.approx(1)
    assert ("u_rms_ratio" in row) == (p.u is not None)
    assert (row.get("oracle_rmse") is not None) == (name in ("ip001", "adaptive"))


def test_gradient_comparison_only_on_shared_parameters():
    left = {"trunk": torch.tensor([3.0, 4.0]), "head": torch.tensor([100.0])}
    for right, score in (([3.0, 4.0], 1), ([-3.0, -4.0], -1), ([4.0, -3.0], 0)):
        result = compare(left, {"trunk": torch.tensor(right)})
        assert result["cosine"] == score and result["negative"] == (score < 0)
        assert result["left_norm"] == result["right_norm"] == 5
    assert compare(left, {"other": torch.ones(1)})["status"] == "no_shared_parameters"
    assert compare(left, {"trunk": torch.zeros(2)})["status"] == "zero_norm"
    assert compare(left, {"trunk": torch.tensor([torch.nan, 1.0])})["status"] == "nonfinite"


def test_same_fixed_views_and_independent_objective_gradients(tmp_path, base):
    spec = dict(name="ip001", width=4, depth=1)
    model = build_model(**spec).train()
    for p in model.parameters():
        p.grad = torch.ones_like(p)
    case = Case("first", "train", "T1", tmp_path / "0.npy", "npy")
    config = TrainConfig(auxiliary=0.2, patch=12, train_scales=(4,), random_cutoff=(0.7, 0.9))
    options = GradientConflict(enabled=True, samples=2, interval_epochs=4)
    probe = GradientConflicts(tmp_path, options, spec, [case], Sampling(), config)
    rng = torch.get_rng_state()
    for epoch in range(1, 6):
        probe.sample(model, epoch, 5)
    assert torch.equal(rng, torch.get_rng_state())
    assert model.training and all(torch.all(p.grad == 1) for p in model.parameters())
    root = tmp_path / "debug/gradient_conflict"
    assert [r["epoch"] for r in rows(root / "summary.csv")] == ["1", "4", "5"]
    pairs = [p for p in rows(root / "pairs.csv") if p["epoch"] == "1"]
    assert len(pairs) == 13
    assert [p["task"] for p in pairs if p["kind"] == "loss"] == ["x", "y", "xy", "all"]
    totals = {}
    reconstructions = []
    for task, b in zip(("x", "y", "xy"), probe.batches, strict=True):
        assert b.op.cutoff == 0.8 and b.ref.shape == (2, 1, 12, 12)
        assert max(b.op.sx, b.op.sy) == 4
        pred = model(b.base, b.op, b.spacing)
        value = loss(pred, b.ref, b.targets, config.auxiliary, b.op)
        rec = torch.autograd.grad(
            (pred.image - b.ref).abs().mean(), tuple(model.parameters()), retain_graph=True
        )
        reconstructions.append(torch.cat([g.double().flatten() for g in rec]))
        grads = torch.autograd.grad(value, tuple(model.parameters()))
        totals[task] = torch.cat([g.double().flatten() for g in grads])
    for x, y in combinations(totals, 2):
        item = next(p for p in pairs if p["kind"] == "task" and p["left"] == x and p["right"] == y)
        manual = torch.cosine_similarity(totals[x], totals[y], dim=0)
        assert float(item["cosine"]) == pytest.approx(float(manual))
    rec = sum(reconstructions) / 3
    aux = sum(totals.values()) / 3 - rec
    overall = next(p for p in pairs if p["task"] == "all")
    assert float(overall["cosine"]) == pytest.approx(
        float(torch.cosine_similarity(rec, aux, dim=0)), abs=1e-6
    )
    assert float(overall["right_norm"]) == pytest.approx(float(aux.norm()), rel=1e-5)
    objectives = {
        r["objective"]: float(r["loss"]) for r in rows(root / "objectives.csv") if r["task"] == "xy"
    }
    assert objectives["total"] == pytest.approx(objectives["rec"] + objectives["aux"])
    assert objectives["aux"] == pytest.approx(
        0.2 * sum(objectives[k] for k in ("u", "v", "c1", "c2")) / 4
    )


@pytest.mark.parametrize("name,expected", [("plain", 0), ("three", 1), ("adaptive", 1)])
def test_single_task_and_independent_probes_without_health(tmp_path, base, name, expected):
    base["model"]["name"] = name
    base.update(
        training={"tasks": ["xy"]},
        debug={
            "gradient_conflict": {"enabled": True, "include_components": False},
            "deep_probes": {"enabled": True, "samples": 1},
        },
    )
    root = execute(load(tmp_path, base)) / "debug"
    assert not (root / "health").exists() and not (root / "probes").exists()
    assert len(rows(root / "deep_probes/metrics.csv")) == 1
    path = root / "gradient_conflict/pairs.csv"
    pairs = rows(path) if path.exists() else []
    assert len(pairs) == expected and all(p["kind"] == "loss" for p in pairs)
    assert rows(root / "gradient_conflict/summary.csv")[0]["task_valid"] == "0"
