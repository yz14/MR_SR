import pytest
import torch

from src.models import MODELS, build_model
from src.models.common import condition, transpose
from src.operators import Sampling
from src.training import batch_loss, initialize_adaptive


@pytest.mark.parametrize("name", MODELS)
def test_backpropagate_all_variants(name):
    model = build_model(name, 4, 1)
    ref = torch.randn(2, 1, 18, 24)
    op = Sampling("F", 3, 2)
    value = batch_loss(model, ref, op.degrade(ref), op, (0.5, 0.7), (slice(None), slice(None)), 0.1)
    value.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert any(p.grad.abs().sum() > 0 for p in model.parameters())


@pytest.mark.parametrize("family", ["F", "B"])
def test_two_stages_use_actual_predictions_and_do_not_change_other_bands(family):
    op = Sampling(family, 3, 2)
    base = op.base(torch.randn(2, 1, 18, 24, dtype=torch.float64))
    model = build_model("adaptive", 6, 1).double()
    # Exercise a nonconstant gate so skipping the last projection fails.
    with torch.no_grad():
        model.gate.layers[-1].weight.normal_()
    inputs = []
    model.shared.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    pred = model(base, op, (0.6, 0.8))
    assert len(inputs) == 4
    assert torch.equal(inputs[0][:, :1], base)
    assert torch.equal(inputs[1], transpose(inputs[0]))
    assert torch.equal(inputs[2][:, :1], (base + pred.u).transpose(-2, -1))
    assert torch.equal(inputs[3][:, :1], base + pred.v)
    assert inputs[0][0, 1, 0, 0].item() == pytest.approx(1.8)
    assert inputs[1][0, 1, 0, 0].item() == pytest.approx(1.6)
    assert pred.weight.std() > 0 and pred.weight.min() >= 0 and pred.weight.max() <= 1
    for actual, wanted in zip(op.bands(pred.image), [base, pred.u, pred.v, pred.corner]):
        assert (actual - wanted).norm() < 1e-10
    mixed = pred.weight * pred.c1 + (1 - pred.weight) * pred.c2
    assert (pred.corner - mixed).norm() > 1e-7
    assert torch.allclose(pred.corner, op.corner(mixed))
    assert torch.allclose(op.degrade(pred.image), op.degrade(base), atol=1e-12)


@pytest.mark.parametrize("op", [Sampling("B", 1, 2), Sampling("F", 3, 1)])
def test_single_axis_bypasses_relay(op):
    model = build_model("adaptive", 4, 1)
    inputs = []
    model.shared.register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    x = torch.randn(1, 1, 24, 24)
    pred = model(op.base(x), op)
    assert len(inputs) == 1 and pred.c1 is None and pred.c2 is None
    assert pred.corner.count_nonzero() == 0
    assert (pred.u if op.sx == 1 else pred.v).count_nonzero() == 0


def test_matched_control_and_warm_start():
    op = Sampling("F")
    x = op.base(torch.randn(1, 1, 24, 24))
    relay = build_model("ip001", 4, 1)
    adaptive = build_model("adaptive", 4, 1)
    direct = build_model("direct", 4, 1)
    assert sum(p.numel() for p in relay.parameters()) == sum(p.numel() for p in direct.parameters())
    initialize_adaptive(adaptive, relay)
    assert torch.equal(relay(x, op).image, adaptive(x, op).image)
    observations = []
    direct.shared.register_forward_pre_hook(lambda module, args: observations.append(args[0]))
    out = direct(x, op)
    f = condition(x, op, (1.0, 1.0))
    assert out.u is None and out.corner is None
    assert len(observations) == 4
    for actual, expected in zip(observations, [f, f.flip(-1), transpose(f), transpose(f).flip(-1)]):
        assert torch.equal(actual, expected)


def test_mean_is_transpose_equivariant_and_unconstrained_ablation_differs():
    model = build_model("ip001", 4, 1)
    op = Sampling("M", 3, 2)
    x = op.lift(op.degrade(torch.randn(1, 1, 18, 24)))
    out = model(x, op, (0.6, 0.8))
    other = model(x.transpose(-2, -1), Sampling("M", 2, 3), (0.8, 0.6))
    assert torch.allclose(out.image, other.image.transpose(-2, -1), atol=1e-6)
    free = model(x, op, (0.6, 0.8), hard=False)
    assert (op.linear.base(free.image) - x).norm() > 1e-3
