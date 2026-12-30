"""Small end-to-end checks for configurable training and epoch-boundary recovery."""

import csv
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.sr import main as legacy_main
from src.config import load_config
from src.data.kspace import rss, truncate
from src.experiment import restore
from src.management.runner import execute
from src.operators import Sampling, frequency_limit
from src.training import TrainConfig, tasks, training_input, training_operator


def config(tmp_path, values):
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    return load_config(path, project=tmp_path)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_no_extra_draws_for_legacy_noise():
    clean = torch.rand(12, 1, 6, 8)
    rng = torch.Generator().manual_seed(7)
    old = torch.Generator().manual_seed(7)
    assert training_input(clean, 0.1, rng, probability=0) is clean
    assert training_input(clean, 0, rng) is clean
    peak = clean.abs().amax(dim=(-2, -1), keepdim=True)
    sigma = torch.rand(peak.shape, generator=old) * 0.01 * peak
    expected = clean + sigma * torch.randn(clean.shape, generator=old)
    assert torch.equal(training_input(clean, 0.01, rng), expected)
    assert torch.equal(rng.get_state(), old.get_state())

    noisy = training_input(clean, 0.03, rng, noise_min=0.03, probability=0.5)
    torch.rand(peak.shape, generator=old)
    selected = torch.rand(peak.shape, generator=old) < 0.5
    assert selected.any() and not selected.all()
    expected = clean + (selected * 0.03 * peak) * torch.randn(
        clean.shape, generator=old
    )
    assert torch.equal(noisy, expected)


def test_cutoff_consistent_across_tasks_and_grids():
    op = Sampling("F", 2, 2, cutoff=0.5)
    rng = torch.Generator().manual_seed(8)
    config = TrainConfig(train_scales=(2, 4), random_cutoff=(0.65, 0.9))
    draws = [training_operator(op, config, rng) for _ in range(4)]
    assert len({d.cutoff for d in draws}) == 4
    for d in draws:
        assert 0.65 <= d.cutoff <= 0.9
        assert all(t.cutoff == d.cutoff for t in tasks(d, False))
    assert op.cutoff == 0.5
    assert frequency_limit(100, 0.14) == 7
    # 24 / 2 * 0.5 / 2 = 3. Keep k=2, reject the boundary k=3.
    phase = torch.arange(24, dtype=torch.float64) * (2 * torch.pi / 24)
    keep = (2 * phase).cos().expand(16, -1)
    image = keep + (3 * phase).cos()
    torch.testing.assert_close(op.lift(op.degrade(image)), keep)
    torch.testing.assert_close(sum(op.bands(image)), image)
    torch.testing.assert_close(op.base(op.base(image)), op.base(image))
    x_only = tasks(op, False)[0]
    assert torch.equal(x_only.py(image), image)
    assert torch.isfinite(op.base(image.bfloat16())).all()
    assert "cutoff" not in Sampling().spec()


def test_raw_band_narrows_before_rss_and_preserves_unsampled_axis():
    raw = torch.randn(2, 3, 16, 24, dtype=torch.complex64)
    central = raw[..., :, 6:18].clone()
    torch.testing.assert_close(
        truncate(raw, Sampling("F", 2, 1)), rss(central) / 2**0.5
    )
    central[..., :4] = 0
    central[..., 9:] = 0
    result = truncate(raw, Sampling("F", 2, 1, cutoff=0.5))
    assert result.shape == (2, 1, 16, 12)
    torch.testing.assert_close(result, rss(central) / 2**0.5)


def test_resume_exact_replay_and_legacy_evaluation(tmp_path, base, monkeypatch):
    # Simulate a future model consuming Python and NumPy randomness per epoch.
    from src import experiment

    original_epoch = experiment.train_epoch
    draws = []

    def tracked_epoch(*args):
        draws.append((random.random(), np.random.random()))
        return original_epoch(*args)

    monkeypatch.setattr(experiment, "train_epoch", tracked_epoch)
    before = random.getstate(), np.random.get_state()
    base["model"]["params"].update(kernel_size=5, residual_scale=0.25)
    base.update(
        runtime={"deterministic": True},
        degradation={
            "random_scales": [2, 4],
            "frequency_cutoff": 0.9,
            "random_cutoff": [0.6, 1],
        },
        preprocessing={"patch_size": 12},
        augmentation={"noise_min": 0.003, "noise_max": 0.03, "noise_probability": 0.5},
        training={"epochs": 3, "gradient_clip": 0.01},
        optimizer={"name": "AdamW", "weight_decay": 0.03, "betas": [0.8, 0.99]},
        scheduler={"name": "StepLR", "step_size": 1, "gamma": 0.5},
        checkpoint={"save_interval": 1},
    )
    previous = torch.are_deterministic_algorithms_enabled()
    run = execute(config(tmp_path, base))
    assert torch.are_deterministic_algorithms_enabled() == previous
    original = run / "epoch_0001.pt"
    snapshot = original.read_bytes()
    base["checkpoint"] = {"resume_from": str(original)}
    loaded = config(tmp_path, base)
    assert execute(loaded, check=True) is None
    assert list(run.parent.iterdir()) == [run]
    resumed = execute(loaded)
    assert draws[1:3] == draws[3:]
    assert random.getstate() == before[0]
    np.testing.assert_equal(np.random.get_state(), before[1])
    assert resumed != run and original.read_bytes() == snapshot
    assert not (resumed / "epoch_0002.pt").exists()
    a, b = [checkpoint(folder / "last.pt") for folder in (run, resumed)]
    for key in ("state_dict", "optimizer", "scheduler", "best_weights"):
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
    for key, value in a["rng"].items():
        other = b["rng"][key]
        assert torch.equal(value, other) if torch.is_tensor(value) else value == other
    assert b["details"]["resumed_epoch"] == 1
    assert a["details"]["best_epoch"] == b["details"]["best_epoch"]
    metrics = rows(resumed / "metrics.csv")
    assert [float(row["lr"]) for row in metrics] == [1e-4, 5e-5, 2.5e-5]
    for row, other in zip(rows(run / "metrics.csv"), metrics, strict=True):
        for field in ("loss", "val_fg_nrmse", "val_ssim", "val_psnr_db"):
            assert row[field] == other[field]
    model, details = restore(resumed / "best.pt", "cpu")
    assert (
        model.shared[0].kernel_size == (5, 5) and model.shared[1].residual_scale == 0.25
    )
    assert details["sampling"]["cutoff"] == 0.9
    out = tmp_path / "eval.json"
    legacy_main(
        [
            "eval",
            "--manifest",
            base["data"]["manifest"],
            "--root",
            str(tmp_path),
            "--checkpoint",
            str(resumed / "best.pt"),
            "--out",
            str(out),
        ]
    )
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["sampling"]["cutoff"] == 0.9
    assert report["mean"]["fg_nrmse"] == b["best_report"]["mean"]["fg_nrmse"]
    entry = rows(Path(loaded.settings.experiment.output_root) / "experiments.csv")[-1]
    assert entry["resumed_epoch"] == "1" and entry["optimizer"] == "AdamW"


def test_extend_last_and_preserve_earlier_best(tmp_path, base):
    base.update(
        runtime={"mixed_precision": True},
        optimizer={"name": "SGD", "momentum": 0.9, "nesterov": True, "lr": 1e-20},
        scheduler={"name": "ReduceLROnPlateau", "patience": 0, "factor": 0.5},
        checkpoint={"save_best": False},
    )
    first = execute(config(tmp_path, base))
    assert not (first / "best.pt").exists()
    path = first / "last.pt"
    saved = checkpoint(path)
    assert saved["signature"]["optimization"]["precision"] == "bf16"
    assert saved["optimizer"]["param_groups"][0]["nesterov"]
    base["training"] = {"epochs": 2}
    base["checkpoint"] = {
        "resume_from": str(path.relative_to(first.parents[3])),
        "save_last": False,
        "save_interval": 2,
    }
    run = execute(config(tmp_path, base))
    assert not (run / "last.pt").exists()
    assert (run / "validation.json").read_bytes() == (
        first / "validation.json"
    ).read_bytes()
    assert checkpoint(run / "best.pt")["details"]["best_epoch"] == 1
    state = checkpoint(run / "epoch_0002.pt")
    assert state["scheduler"]["best"] == saved["best_report"]["mean"]["fg_nrmse"]
    assert state["scheduler"]["last_epoch"] == 2
    assert len(state["history"]) == 2


def test_clip_once_after_task_accumulation(tmp_path, base, monkeypatch):
    base.update(
        training={"gradient_clip": 0.001},
        checkpoint={"save_best": False, "save_last": False},
    )
    clip = torch.nn.utils.clip_grad_norm_
    norms = []

    def observed(parameters, limit):
        params = list(parameters)
        assert limit == 0.001
        before = clip(params, limit)
        after = torch.stack([p.grad.norm() for p in params]).norm()
        norms.append((before.item(), after.item()))
        return before

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", observed)
    run = execute(config(tmp_path, base))
    assert len(norms) == 2  # two batches, each with three tasks
    assert all(before > 0.001 >= after - 1e-9 for before, after in norms)
    assert not list(run.glob("*.pt"))
    assert (run / "validation.json").exists()


def test_resume_incompatibilities(tmp_path, base):
    run = execute(config(tmp_path, base))

    def reject(message):
        with pytest.raises(ValueError, match=message):
            execute(config(tmp_path, base), check=True)
        assert list(run.parent.iterdir()) == [run]

    base["checkpoint"] = {"resume_from": "missing.pt"}
    reject("file not found")
    (tmp_path / "missing.pt").write_bytes(b"")
    reject("Cannot read")
    base["checkpoint"]["resume_from"] = str(run / "best.pt")
    reject("last.pt")
    base["checkpoint"]["resume_from"] = str(run / "last.pt")
    reject("must exceed")
    base["training"] = {"epochs": 2}
    for key, value, message in [
        ("model", {"name": "adaptive", "init_checkpoint": "x"}, "mutually exclusive"),
        ("model", {"params": {"depth": 5}}, "model"),
        ("degradation", {"frequency_cutoff": 0.9}, "sampling"),
        ("optimizer", {"name": "AdamW"}, "optimization"),
        ("augmentation", {"noise_max": 0.1}, "train"),
    ]:
        with pytest.raises(ValueError, match=message):
            execute(config(tmp_path, {**base, key: value}), check=True)
    with (tmp_path / "0.npy").open("ab") as stream:
        stream.write(b"changed")
    reject("data")


def test_scheduler_overlays_and_original_index(tmp_path, base):
    base["scheduler"] = {"name": "StepLR", "step_size": 1}
    parent = tmp_path / "base.json"
    parent.write_text(json.dumps(base))
    partial = config(tmp_path, {"extends": "base.json", "scheduler": {"gamma": 0.8}})
    assert partial.settings.optimization().scheduler == {
        "name": "StepLR",
        "step_size": 1,
        "gamma": 0.8,
    }
    cfg = config(
        tmp_path,
        {
            "extends": "base.json",
            "scheduler": {"name": "CosineAnnealingLR", "t_max": 2, "eta_min": 1e-6},
            "training": {"epochs": 3},
        },
    )
    root = Path(cfg.settings.experiment.output_root)
    root.mkdir()
    index = root / "experiments.csv"
    columns = (
        "group,name,run_id,status,model,width,depth,seed,datasets,modality,central_slices,"
        "family,scale,random_scales,swap_axes,tasks,noise_max,auxiliary,epochs,batch_size,"
        "lr,patch_size,parameters,best_epoch,val_fg_nrmse,val_psnr_db,val_ssim,directory"
    )
    with index.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns.split(","))
        writer.writeheader()
        writer.writerow({"group": "原实验", "tasks": "x,y,xy", "lr": 0.1})
    run = execute(cfg)
    first, last = rows(index)
    assert (
        first["group"] == "原实验"
        and first["tasks"] == "x,y,xy"
        and not first["scheduler"]
    )
    assert last["scheduler"] == "CosineAnnealingLR"
    assert [float(x["lr"]) for x in rows(run / "metrics.csv")] == pytest.approx(
        [1e-4, 5.05e-5, 1e-6]
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_fp16_and_scaler_recovery(tmp_path, base):
    base.update(
        runtime={"device": "cuda:0", "mixed_precision": True},
        training={"epochs": 2, "gradient_clip": 0.5},
        checkpoint={"save_interval": 1},
    )
    loaded = config(tmp_path, base)
    execute(loaded, check=True)
    run = execute(loaded)
    base["checkpoint"] = {"resume_from": str(run / "epoch_0001.pt")}
    resumed = execute(config(tmp_path, base))
    a, b = [checkpoint(folder / "last.pt") for folder in (run, resumed)]
    assert a["scaler"]["scale"] > 0 and a["scaler"] == b["scaler"]
    assert b["optimizer"]["state"] and torch.equal(a["rng"]["cuda"], b["rng"]["cuda"])
    assert all(torch.isfinite(tensor).all() for tensor in b["state_dict"].values())
