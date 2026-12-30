"""Real forward call order, activation reductions, and actual optimizer deltas."""

import pytest
import torch
from torch import nn

from debug_support import load, rows
from src.config.settings import Debug
from src.diagnostics.modules import ModuleDiagnostics
from src.management.runner import execute
from src.models import build_model
from src.operators import Sampling
from src.optimization import Optimization, UpdatePolicy
from src.training import tasks


@pytest.mark.parametrize(
    "name,order",
    [
        ("ip001", ["u", "v", "c1", "c2"]),
        ("xy", ["u", "v", "c1"]),
        ("yx", ["u", "v", "c2"]),
        ("adaptive", ["u", "v", "c1", "c2"]),
    ],
)
def test_shared_activation_order_and_detached_measurements(tmp_path, name, order):
    model = build_model(name, width=4, depth=1)
    debug = Debug(activations={"enabled": True, "modules": ["shared", "shared.1", "gate"]})
    monitor = ModuleDiagnostics(tmp_path, model, debug)
    assert monitor.begin_step(3, 2) == (None, None)
    trace, updates = monitor.begin_step(3, 1)
    assert updates is None
    x = torch.randn(2, 1, 16, 24)
    snapshots = []

    def record(module, inputs, output):
        snapshots.append((inputs[0][:1].detach().clone(), output[:1].detach().clone()))

    hook = model.shared[1].register_forward_hook(record)
    for op in tasks(Sampling(), False):
        pred = trace.forward(model, x, op, (1.0, 1.0))
        assert pred.image.requires_grad
    trace.finish()
    hook.remove()
    pred.image.mean().backward()
    assert all(p.grad is not None for p in model.parameters())
    assert not any(m._forward_hooks for m in model.modules())
    data = rows(tmp_path / "debug/activations/metrics.csv")
    trunk = [r for r in data if r["module"] == "shared"]
    assert [r["branch"] for r in trunk] == ["u", "v", *order]
    assert [r["task"] for r in trunk] == ["x", "y"] + ["xy"] * len(order)
    assert [int(r["call"]) for r in trunk] == [1, 1, *range(1, len(order) + 1)]
    assert any(r["branch"] == "gate" for r in data) == (name == "adaptive")
    blocks = [r for r in data if r["module"] == "shared.1"]
    for r, (a, b) in zip(blocks, snapshots, strict=True):
        assert r["samples"] == "1" and r["channels"] == "4"
        assert float(r["mean"]) == pytest.approx(float(b.mean()))
        assert float(r["std"]) == pytest.approx(float(b.std(unbiased=False)))
        assert float(r["rms"]) == pytest.approx(float(b.square().mean().sqrt()))
        assert float(r["channel_var_mean"]) == pytest.approx(
            float(b.var((0, 2, 3), unbiased=False).mean())
        )
        assert float(r["residual_to_input"]) == pytest.approx(float((b - a).norm() / a.norm()))


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Identity()

    def forward(self, x, op, spacing):
        result = self.layer(x)
        if not spacing:
            raise RuntimeError("broken forward")
        return result


def test_nonfinite_counts_and_cleanup_on_failure(tmp_path):
    model = Tiny()
    monitor = ModuleDiagnostics(tmp_path, model, Debug(activations={"enabled": True}))
    trace, _ = monitor.begin_step(1, 1)
    with pytest.raises(RuntimeError, match="broken forward"):
        trace.forward(model, torch.zeros(1, 1), Sampling(), None)
    assert not model.layer._forward_hooks
    trace, _ = monitor.begin_step(1, 1)
    x = torch.tensor([[[[torch.nan, torch.inf, -torch.inf, 1.0]]]])
    assert trace.forward(model, x, Sampling(), (1, 1)) is x
    trace.finish()
    (row,) = rows(tmp_path / "debug/activations/metrics.csv")
    assert row["nan_count"] == "1" and row["inf_count"] == "2" and row["rms"] == ""
    assert rows(tmp_path / "debug/activations/summary.csv")[0]["nonfinite_calls"] == "1"
    assert rows(tmp_path / "debug/activations/nonfinite.csv") == [row]
    with pytest.raises(ValueError, match="No eligible modules"):
        ModuleDiagnostics(
            tmp_path, model, Debug(activations={"enabled": True, "modules": ["xxx*"]})
        )


@pytest.mark.parametrize("mode", ["train", "overfit"])
def test_check_catches_module_name_before_allocating_run(tmp_path, base, mode):
    base["experiment"]["mode"] = mode
    base["debug"] = {"module_updates": {"enabled": True, "modules": ["gate*"]}}
    with pytest.raises(ValueError, match="No eligible modules"):
        execute(load(tmp_path, base), check=True)
    assert not (tmp_path / "runs").exists()


def test_update_before_clipping_and_real_delta_without_health(tmp_path):
    model = nn.Sequential(nn.Linear(1, 1), nn.Linear(1, 1))
    with torch.no_grad():
        model[0].weight.fill_(3)
        model[0].bias.fill_(4)
    model[0].weight.grad = torch.tensor([[6.0]])
    model[0].bias.grad = torch.tensor([8.0])
    monitor = ModuleDiagnostics(tmp_path, model, Debug(module_updates={"enabled": True}))
    trace, updates = monitor.begin_step(1, 1)
    assert trace is None
    policy = UpdatePolicy(torch.device("cpu"), Optimization(gradient_clip=2))
    policy.step(model, torch.optim.SGD(model.parameters(), lr=0.5), updates=updates)
    one, two = rows(tmp_path / "debug/module_updates/metrics.csv")
    assert float(one["weight_norm"]) == 5 and float(one["grad_norm"]) == 10
    assert float(one["update_norm"]) == pytest.approx(1.0)
    assert float(one["relative_update"]) == pytest.approx(0.2)
    assert two["grad_missing"] == "2" and not two["grad_norm"] and float(two["update_norm"]) == 0
    assert not (tmp_path / "debug/health").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_amp_overflow_is_a_skipped_step_without_health(tmp_path):
    model = nn.Sequential(nn.Linear(1, 1)).cuda()
    policy = UpdatePolicy(torch.device("cuda:0"), Optimization(precision="fp16"))
    opts = Debug(module_updates={"enabled": True})
    _, updates = ModuleDiagnostics(tmp_path, model, opts).begin_step(1, 1)
    policy.backward(model(torch.ones(1, 1, device="cuda")).sum())
    model[0].weight.grad.fill_(torch.inf)
    policy.step(model, torch.optim.SGD(model.parameters(), lr=0.5), updates=updates)
    (row,) = rows(tmp_path / "debug/module_updates/metrics.csv")
    assert row["amp_skipped"] == "True" and row["grad_nonfinite"] == "1"
    assert not row["relative_update"] and float(row["update_norm"]) == 0
