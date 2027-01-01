"""Volume-policy regressions use generated data only. No trained assets required."""

import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.sr import main
from src.checkpoints import CheckpointPolicy, TrainingState
from src.config import ExperimentConfig, load_config
from src.data.volumes import Case, Volume, intensity
from src.diagnostics.probes import ValidationProbes
from src.evaluation import evaluate, predict
from src.experiment import prepare_training
from src.inference import build_policy, restore_policy
from src.inference.fields import adjacent, b6_5, local_mean, window_drop
from src.inference.ip001 import s6_profile
from src.inference.options import Inference
from src.management.preflight import check_training, resolve_cases
from src.models import build_model
from src.operators import Sampling
from src.optimization import Optimization
from src.training import TrainConfig

ROOT = Path(__file__).resolve().parents[1]
SPEC = dict(name="ip001", width=2, depth=1)


def smooth_fixture(tmp_path):
    # Use a known, spatially constant fold 0. The other folds have distinct offsets.
    weights = {}
    for name, width in (("global_dc", 7), ("local", 11)):
        for key, shape in zip("abcd", ((width, 16), (1, 16), (16, 1), (1, 1))):
            weights[f"{name}.{key}"] = torch.zeros(7, *shape)
    weights["global_dc.d"].fill_(-1)
    weights["global_dc.d"][0] = 0.5
    path = tmp_path / "head.pt"
    torch.save(
        dict(signature=dict(kind="smooth", stage=2000), step=2000, net=weights), path
    )
    return dict(
        smooth=True,
        smooth_checkpoint=str(path),
        smooth_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def test_presets_and_legacy_config(base):
    default = load_config(ROOT / "configs/IP-001/baseline.json").settings
    assert (
        default.inference
        == ExperimentConfig.model_validate(base).inference
        == Inference()
    )
    assert build_policy(default.inference, "cpu") is restore_policy({}, "cpu") is None
    cfg = load_config(ROOT / "configs/IP-001/b14.json").settings
    opt = cfg.inference
    assert opt.s6 and opt.smooth and opt.b6_5 and opt.directional_windows and opt.d100
    assert Path(opt.smooth_checkpoint).is_absolute()
    assert cfg.model.spec() == default.model.spec()
    assert cfg.training.batch_size == 8


@pytest.mark.parametrize(
    "opts",
    [
        {"s6": 1},
        {"d100": True},
        {"smooth": True},
        {"b6_5": True},
        {"directional_windows": True},
        {"smooth_sha256": "bad"},
        {"b65": True},
    ],
)
def test_invalid_switches(opts):
    with pytest.raises(ValueError):
        Inference(**opts)


@pytest.mark.parametrize(
    "override",
    [
        {"model": {"name": "adaptive"}},
        {"degradation": {"scale": [4, 4]}},
        {"degradation": {"family": "B"}},
        {"degradation": {"frequency_cutoff": 0.9}},
        {"data": {"central_slices": 18}},
        {"experiment": {"mode": "overfit"}},
    ],
)
def test_unsupported_config(base, override):
    base["inference"] = {"s6": True}
    for key, values in override.items():
        base.setdefault(key, {}).update(values)
    with pytest.raises(ValueError, match="IP-001 inference"):
        ExperimentConfig.model_validate(base)


def test_s6_profile_and_replicated_edges():
    low = torch.arange(1, 19).float().view(18, 1, 1, 1)
    scales, gains = s6_profile(low)
    assert scales.flatten().tolist() == [18, 18, 18, 14.5, 8.25, *range(6, 18), 17.75]
    assert gains.flatten().tolist() == [
        0.25,
        0.25,
        0.25,
        0.375,
        0.625,
        0.75,
        0.75,
        0.8125,
        0.9375,
        0.9375,
        0.8125,
        0.75,
        0.75,
        0.6875,
        0.5625,
        0.5,
        0.5,
        0.5,
    ]
    assert s6_profile(torch.zeros_like(low))[0].min() > 0


@pytest.mark.parametrize("op", [Sampling(), Sampling(sx=1), Sampling(sy=1)])
def test_low_band_and_mean_preservation(op):
    x = torch.rand(18, 1, 16, 32, dtype=torch.float64) * 0.05
    field = op.base(torch.rand_like(x) * 0.06 - 0.01)
    mu = local_mean(x)
    raw = window_drop(field, mu, op, d100=False)
    final = window_drop(field, mu, op, d100=True)
    torch.testing.assert_close(
        final.mean((-2, -1)), raw.mean((-2, -1)), atol=1e-14, rtol=0
    )
    if op == Sampling():
        assert (final - raw).abs().max() > 1e-6
        centered = raw - raw.mean((-2, -1), keepdim=True)
        torch.testing.assert_close(
            final, adjacent(adjacent(centered)) + raw.mean((-2, -1), keepdim=True)
        )
    else:
        assert torch.equal(raw, final)
    correction = b6_5(x, field, mu, x, op) - final
    torch.testing.assert_close(correction, op.base(correction), atol=1e-12, rtol=0)
    negative = -field.abs()
    assert torch.equal(b6_5(x, negative, mu, x, op), adjacent(negative))
    assert torch.count_nonzero(window_drop(negative, mu, op, d100=True)) == 0


def test_smooth_hash_fold_rng_and_units(tmp_path):
    opts = smooth_fixture(tmp_path)
    model = build_model(**SPEC).eval()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    low = torch.rand(18, 1, 128, 128) * 19
    plain = predict(model, low, Sampling(), (1.0, 1.0), 8)
    rng = torch.get_rng_state()
    policy = build_policy(Inference(**opts), "cpu")
    output = predict(model, low, Sampling(), (1.0, 1.0), 8, policy=policy)
    expected = plain + 0.05 * torch.tensor(0.5).tanh() * low.max()
    torch.testing.assert_close(output, expected, atol=3e-6, rtol=1e-6)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())
    opts["smooth_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        build_policy(Inference(**opts), "cpu")


def test_full_policy_observers_and_cli(tmp_path, monkeypatch):
    options = Inference(
        **smooth_fixture(tmp_path),
        s6=True,
        b6_5=True,
        directional_windows=True,
        d100=True,
    )
    policy = build_policy(options, "cpu")
    model = build_model(**SPEC).eval()
    op = Sampling()
    low = torch.rand(18, 1, 128, 128) * torch.linspace(0.02, 2, 18)[:, None, None, None]
    low[:, :, :, 64:] *= 0.01
    volume = Volume(
        torch.rand(18, 1, 256, 256),
        (1.0, 1.0),
        dict(slice_start=0),
        kspace=torch.ones(1),
    )
    monkeypatch.setattr(volume, "observe", lambda op: low)
    monkeypatch.setattr("src.evaluation.load_volume", lambda *a: volume)
    probes = ValidationProbes(tmp_path, "ip001", 28, SimpleNamespace(samples=18)).start(
        1, 1
    )
    captures = []
    preview = SimpleNamespace(
        capture=lambda i, v, o, start, x, y, s: captures.append((start, x, y, s))
    )
    case = Case("a", "val", "T1", tmp_path, "kspace")
    report = evaluate(
        model, [case], op, 8, policy=policy, preview=preview, probes=probes
    )
    assert report["mean"]["fg_nrmse"] > 0
    assert [item[0] for item in captures] == [0, 8, 16]
    peak = intensity(low)
    assert all(scale == peak for *_, scale in captures)
    assert torch.equal(torch.cat([v[1] for v in captures]), op.lift(low / peak))
    scales, _ = s6_profile(low)
    for _, i, sample in probes.reservoir.items:
        assert torch.equal(sample.ref, volume.images[i : i + 1] / scales[i])
    lifted = torch.empty_like(volume.images)
    result = predict(model, low, op, (1.0, 1.0), 8, policy=policy, lifted=lifted)
    assert torch.equal(lifted, op.lift(low / peak))
    assert torch.equal(torch.cat([v[2] for v in captures]), result / peak)
    other = predict(model, low, op, (1.0, 1.0), 5, policy=policy)
    torch.testing.assert_close(result, other, atol=2e-6, rtol=1e-5)
    details = dict(model=SPEC, inference=options.model_dump(), sampling=op.spec())
    torch.save(
        dict(details=details, state_dict=model.state_dict()), tmp_path / "best.pt"
    )
    np.save(tmp_path / "lr.npy", low[:, 0].numpy())
    main(
        [
            "infer",
            "--input",
            str(tmp_path / "lr.npy"),
            "--checkpoint",
            str(tmp_path / "best.pt"),
            "--out",
            str(tmp_path / "out.npy"),
            "--batch-size",
            "8",
        ]
    )
    np.testing.assert_array_equal(np.load(tmp_path / "out.npy"), result[:, 0].numpy())
    with pytest.raises(ValueError, match="full scans"):
        evaluate(model, [case], op, 8, central=18, policy=policy)
    volume.kspace = None
    with pytest.raises(ValueError, match="real k-space"):
        evaluate(model, [case], op, 8, policy=policy)
    with pytest.raises(ValueError, match="18 ordered"):
        predict(model, low[:17], op, (1.0, 1.0), 8, policy=policy)
    with pytest.raises(ValueError, match="hard projection"):
        predict(model, low, op, (1.0, 1.0), 8, hard=False, policy=policy)


def test_checkpoint_signature_both_directions(tmp_path):
    path = tmp_path / "source"
    path.write_bytes(b"fixture")
    cases = [Case(s, s, "T1", path, "kspace") for s in ("train", "val")]

    def setup(options, resume=None):
        train, val, model, rng, info = prepare_training(
            cases, Sampling(), SPEC, TrainConfig(epochs=2), "cpu", inference=options
        )
        policy = CheckpointPolicy(save_last=True, resume_from=resume)
        return TrainingState.create(
            model, rng, info, Optimization(), policy, train, val
        ), policy

    for first, second in [
        (Inference(), Inference(s6=True)),
        (Inference(s6=True), Inference()),
    ]:
        state, policy = setup(first)
        assert ("inference" in state.signature) == first.enabled
        state.history.append({"epoch": 1, "val": {"fg_nrmse": 0.2}})
        state.finish_epoch(1, tmp_path, policy)
        snapshot = tmp_path / "last.pt"
        assert setup(first, snapshot)[0].history == state.history
        with pytest.raises(ValueError, match="inference"):
            setup(second, snapshot)

    options = smooth_fixture(tmp_path)
    state, policy = setup(Inference(**options))
    state.history.append({"epoch": 1, "val": {"fg_nrmse": 0.2}})
    state.finish_epoch(1, tmp_path, policy)
    options["smooth_checkpoint"] = "relocated.pt"
    assert setup(Inference(**options), snapshot)[0].history == state.history
    options["smooth_sha256"] = "1" * 64
    with pytest.raises(ValueError, match="inference"):
        setup(Inference(**options), snapshot)


def test_preflight_real_grid_and_image_guard(tmp_path, base):
    base["training"] = {"batch_size": 8}
    base["inference"] = {"s6": True}
    cfg = ExperimentConfig.model_validate(base)
    with pytest.raises(ValueError, match="real k-space"):
        resolve_cases(cfg)
    path = tmp_path / "scan.npy"
    cases = [
        Case(s, s, "T1", path, "kspace", kspace_path=path) for s in ("train", "val")
    ]
    np.save(path, np.ones((17, 1, 256, 256), dtype="complex64"))
    with pytest.raises(ValueError, match="18 ordered"):
        check_training(cfg, cases)
    np.save(path, np.ones((18, 1, 256, 256), dtype="complex64"))
    check_training(cfg, cases)
    assert not (tmp_path / "runs").exists()
