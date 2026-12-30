import itertools

import numpy as np
import pytest
import torch

from src.operators import Sampling
from src.pilot import ceiling_db, error_budget, oracle_corner


@pytest.mark.parametrize("family", ["F", "B"])
@pytest.mark.parametrize("sx,sy", [(2, 2), (3, 2), (1, 3), (2, 1), (1, 1)])
def test_signed_projectors_and_sampling(family, sx, sy):
    op = Sampling(family, sx, sy)
    x = torch.randn(2, 1, 30, 24, dtype=torch.float64)
    x[0, 0, 0, 0] = 10
    b, u, v, corner = op.bands(x)
    low = op.degrade(x)
    assert low.shape == (2, 1, 30 // sy, 24 // sx)
    assert low.min() < 0
    assert torch.allclose(op.lift(low), b, atol=1e-12, rtol=0)
    assert torch.allclose(op.px(op.py(x)), b, atol=1e-12, rtol=0)
    assert torch.allclose(op.base(b), b, atol=1e-12, rtol=0)
    assert torch.allclose(b + u + v + corner, x, atol=1e-12, rtol=0)
    for left, right in itertools.combinations((b, u, v, corner), 2):
        assert (left * right).sum().abs() < 1e-10
    assert torch.allclose(op.horizontal(x), u, atol=1e-12, rtol=0)
    assert torch.allclose(op.vertical(x), v, atol=1e-12, rtol=0)
    assert torch.allclose(op.corner(x), corner, atol=1e-12, rtol=0)
    if min(sx, sy) == 1:
        assert op.corner(x).count_nonzero() == 0


def test_cutoff_and_coordinates():
    x = torch.zeros(1, 400, dtype=torch.float64)
    x[0, 0] = 1.0
    op = Sampling("F", 2, 1)
    spectrum = torch.fft.fft(op.px(x)).abs()
    assert (spectrum > 0.5).sum() == 199
    assert spectrum[0, 100] < 1e-12 and spectrum[0, -100] < 1e-12
    assert torch.equal(op.py(x), x)
    assert op.origin == (0, 0)
    block = Sampling("B", 3, 2)
    assert block.origin == (1.0, 0.5)
    ramp = torch.arange(24.0).reshape(4, 6)
    assert torch.equal(block.degrade(ramp), torch.tensor([[4.0, 7.0], [16.0, 19.0]]))
    with pytest.raises(ValueError, match="divisible"):
        block.degrade(torch.ones(5, 5))


@pytest.mark.parametrize("family", ["F", "B"])
def test_impulse_constants_and_spatial_leakage(family):
    op = Sampling(family)
    x = torch.zeros(2, 1, 64, 64, dtype=torch.float64)
    x[0] = 2
    x[1, 0, 31, 32] = 1
    assert (op.lift(op.degrade(x)) - op.base(x)).abs().max() < 1e-12
    assert op.degrade(x)[0].eq(2).all()
    c = op.corner(torch.randn_like(x))
    mixed = torch.rand_like(x) * c
    assert op.base(mixed).norm() > 1e-2
    for band in op.bands(op.corner(mixed))[:3]:
        assert band.norm() < 1e-10


def test_e02_numerical_reference_and_bound():
    op = Sampling()
    i, j = np.indices((64, 64))
    rng = np.random.default_rng(28)
    signals = [(j < 32) * 1.0, ((i + j) % 64 < 32) * 1.0, rng.normal(size=(64, 64))]
    for arr, expected in zip(signals, [0.0, 1.0, 0.3613]):
        x = torch.from_numpy(arr)
        error = x - op.base(x)
        result = error_budget(error, op)
        assert result["q"] == pytest.approx(expected, abs=0.00005)
        assert sum(
            result[k] for k in ("base_fraction", "u_fraction", "v_fraction", "q")
        ) == pytest.approx(1.0)
    assert ceiling_db(0.02) == pytest.approx(0.08774, abs=0.00001)
    assert error_budget(torch.zeros(4, 4), op)["ceiling_db"] == 0


def test_m_is_magnitude_after_filtering_and_not_a_projector():
    x = torch.randn(1, 1, 24, 24, dtype=torch.float64)
    op = Sampling("M")
    assert torch.equal(op.degrade(x), Sampling().degrade(x).abs())
    assert not torch.allclose(op.degrade(x), Sampling("M", phase=2.0).degrade(x))
    with pytest.raises(ValueError, match="nonlinear"):
        op.bands(x)
    with pytest.raises(ValueError):
        error_budget(x, op)


def test_oracle_picks_per_block_and_reprojects_partial_edges():
    op = Sampling("B")
    x = torch.randn(1, 1, 14, 22)
    target = op.corner(x)
    left, right = target.clone(), target.clone()
    left[..., 10:] = 0.0
    right[..., :10] = 0.0
    chosen, wins = oracle_corner(left, right, target, op, 10)
    assert torch.allclose(chosen, target, atol=1e-6)
    assert wins.shape == (1, 1, 2, 3)
    assert wins[..., 0].all() and not wins[..., 1:].any()
