"""Check actual model inputs, alignment, sampling, IO overlap and replay."""

import base64
import csv
import io
import json
import re
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from src import training
from src.config import load_config
from src.data import online
from src.data.online import OnlinePolicy, observe
from src.data.volumes import Case, Volume
from src.input_preview import InputPreview
from src.management.runner import execute
from src.models import build_model
from src.operators import Sampling
from src.training import TrainConfig, train_epoch


def load(tmp_path, values):
    path = tmp_path / "case.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    return load_config(path, project=tmp_path)


def saved(run):
    return torch.load(run / "last.pt", weights_only=True, map_location="cpu")


def test_real_model_and_loss_receive_the_displayed_pair(tmp_path, monkeypatch):
    data = np.random.default_rng(41).random((6, 16, 24), dtype="f4")
    path = tmp_path / "sensitive.npy"
    np.save(path, data)
    case = Case("private-patient", "train", "T1", path, "npy")
    model = build_model("ip001", 4, 1)
    inputs, refs = [], []
    model.register_forward_pre_hook(lambda _, args: inputs.append(args[0].detach().clone()))
    original = training.loss

    def capture(pred, ref, *args):
        refs.append(ref.clone())
        return original(pred, ref, *args)

    monkeypatch.setattr(training, "loss", capture)
    config = TrainConfig(
        central=2,
        patch=8,
        batch_size=2,
        random_cutoff=(0.6, 0.8),
        noise_min=0.02,
        noise_max=0.02,
        online=OnlinePolicy(flip_x=1, flip_y=1, rotate90=1),
    )
    preview = InputPreview(tmp_path, 10, 28, 1, False)
    train_epoch(
        model,
        torch.optim.Adam(model.parameters()),
        [case],
        Sampling(),
        config,
        torch.Generator().manual_seed(28),
        preview=preview,
    )
    html = (tmp_path / "input_preview.html").read_text(encoding="utf-8")
    text = (tmp_path / "input_preview.json").read_text(encoding="utf-8")
    record = json.loads(text)
    assert record["seen"] == 6 and record["final"]
    assert "private-patient" not in html + text and "sensitive" not in html + text
    assert {pair["slice"] for pair in record["pairs"]} == {2, 3}
    encoded = re.findall(r"base64,([^\"]+)", html)
    assert len(encoded) == 18
    for index, (pair, actual_input, actual_hr) in enumerate(
        zip(preview.pairs, torch.cat(inputs), torch.cat(refs), strict=True)
    ):
        assert torch.equal(pair.pixels[0], actual_input[0])
        assert torch.equal(pair.pixels[1], actual_hr[0])
        info = pair.info
        assert info["geometry"] == ["flip_x", "flip_y", "rotate90"]
        assert info["noise_relative"] == pytest.approx(0.02)
        assert 0.6 <= info["cutoff"] <= 0.8
        assert info["input_hw"] == [8, 8]
        x, y = info["crop_xy"]
        transformed = torch.from_numpy(data[info["slice"]]).flip(-1, -2).rot90()
        expected = transformed[y : y + 8, x : x + 8] / info["normalization"]
        assert torch.equal(expected, pair.pixels[1])
        lo, hi = info["display_range"]
        for row in (0, 1):
            image = Image.open(io.BytesIO(base64.b64decode(encoded[row * 6 + index])))
            decoded = np.asarray(image).astype(float) * (hi - lo) / 255 + lo
            np.testing.assert_allclose(
                decoded, pair.pixels[row].numpy(), atol=(hi - lo) / 510 + 1e-6
            )


def test_geometry_preserves_spacing_and_skips_real_kspace():
    rng = torch.Generator().manual_seed(10)
    image = torch.rand(3, 1, 16, 24)
    field = Volume(image, (0.4, 0.8), {}, image.clone())
    policy = OnlinePolicy(rotate90=1, device="model")
    rotated, ops = policy.prepare(field, torch.device("cpu"), rng)
    assert ops == ("rotate90",)
    assert rotated.spacing == (0.8, 0.4)
    assert torch.equal(rotated.images, image.rot90(dims=(-2, -1)))
    assert torch.equal(rotated.segmentation, rotated.images)
    assert field.spacing == (0.4, 0.8) and field.images is image
    field.kspace = torch.randn(3, 2, 16, 24, dtype=torch.complex64)
    state = rng.get_state()
    raw, ops = policy.prepare(field, torch.device("cuda"), rng)
    assert raw is field and ops == () and torch.equal(rng.get_state(), state)
    op = Sampling(cutoff=0.7)
    obs = observe(raw, op, rng, 1, 0, 0, 1)
    assert torch.equal(obs.low, field.observe(op))
    assert obs.noise is None


def test_preflight_checks_possible_rotations(tmp_path, base):
    base["augmentation"] = {"rotate90_probability": 0.5}
    base["degradation"] = {"scale": [3, 2]}
    base["debug"] = {"input_pairs": 5}
    with pytest.raises(ValueError, match="rotated"):
        execute(load(tmp_path, base), check=True)
    base["degradation"]["scale"] = [2, 2]
    execute(load(tmp_path, base), check=True)
    assert not (tmp_path / "runs").exists()
    # Only the rotated training shape needs to align when probability is one.
    np.save(tmp_path / "0.npy", np.ones((2, 24, 16), dtype="f4"))
    base["augmentation"]["rotate90_probability"] = 1.0
    base["degradation"]["scale"] = [3, 2]
    execute(load(tmp_path, base), check=True)


@pytest.mark.parametrize(
    "field,values",
    [
        ("debug", {"input_pairs": True}),
        ("debug", {"input_pairs": -1}),
        ("debug", {"input_pairs": 65}),
        ("data", {"prefetch": "false"}),
        ("augmentation", {"rotate90_probability": 1.2}),
        ("augmentation", {"flip_x_probability": -0.5}),
        ("preprocessing", {"degradation_device": "invalid"}),
        ("preprocessing", {"chunk_slices": 0}),
    ],
)
def test_input_option_validation(field, values, base, tmp_path):
    base.setdefault(field, {}).update(values)
    with pytest.raises(ValueError):
        load(tmp_path, base)


def test_prefetch_order_bounds_and_read_errors(monkeypatch):
    calls = []
    started = threading.Event()

    def read(case, central):
        calls.append(case)
        assert central == 2
        if case == "b":
            started.set()
        if case == "a":
            raise ValueError("broken input")
        return case

    monkeypatch.setattr(online, "load_volume", read)
    iterator = online.training_volumes(["a", "b", "c"], [2, 1, 0], 2, True)
    assert next(iterator) == (2, "c")
    assert started.wait(timeout=5)
    assert calls == ["c", "b"]
    assert next(iterator) == (1, "b")
    with pytest.raises(ValueError, match="broken input"):
        next(iterator)


def test_debug_prefetch_and_resume_do_not_change_training(tmp_path, base):
    manifest = Path(base["data"]["manifest"])
    with manifest.open("a", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerow(["demo", "train", "other", "T1", "lab", "npy", "3.npy"])
    np.save(tmp_path / "3.npy", np.random.default_rng(123).random((5, 16, 24), dtype="f4"))
    base.update(
        training={"epochs": 2},
        preprocessing={"patch_size": 8},
        augmentation={"noise_probability": 0.5, "noise_max": 0.01, "flip_x_probability": 0.5},
        checkpoint={"save_interval": 1},
    )
    original = execute(load(tmp_path, base))
    assert not list(original.glob("input_preview*"))
    base["debug"] = {"input_pairs": 6}
    base["data"]["prefetch"] = True
    shown = execute(load(tmp_path, base))
    replay = execute(load(tmp_path, base))
    assert (shown / "input_preview.json").read_bytes() == (
        replay / "input_preview.json"
    ).read_bytes()
    assert (shown / "input_preview.html").read_bytes() == (
        replay / "input_preview.html"
    ).read_bytes()
    base["checkpoint"]["resume_from"] = str(original / "epoch_0001.pt")
    resumed = execute(load(tmp_path, base))
    before = saved(original)
    for folder, epoch in [(shown, 1), (resumed, 2)]:
        view = json.loads((folder / "input_preview.json").read_text())
        assert view["epoch"] == epoch and view["seen"] == 21
        assert sorted(p["task"] for p in view["pairs"]) == ["x", "x", "xy", "xy", "y", "y"]
        after = saved(folder)
        torch.testing.assert_close(before["state_dict"], after["state_dict"], atol=0, rtol=0)
        assert torch.equal(before["rng"]["training"], after["rng"]["training"])
        assert [p["loss"] for p in before["history"]] == [p["loss"] for p in after["history"]]
    base["augmentation"]["flip_x_probability"] = 0.8
    with pytest.raises(ValueError, match="train"):
        execute(load(tmp_path, base), check=True)


def test_append_to_second_stage_index(tmp_path, base):
    loaded = load(tmp_path, base)
    first = execute(loaded)
    index = Path(loaded.settings.experiment.output_root) / "experiments.csv"
    with index.open(encoding="utf-8-sig", newline="") as stream:
        fields, data = list(csv.reader(stream))
    cutoff = fields.index("resumed_epoch") + 1
    with index.open("w", encoding="utf-8-sig", newline="") as stream:
        csv.writer(stream).writerows([fields[:cutoff], data[:cutoff]])
    base.update(debug={"input_pairs": 1}, augmentation={"flip_x_probability": 1.0})
    second = execute(load(tmp_path, base))
    with index.open(encoding="utf-8-sig", newline="") as stream:
        old, new = csv.DictReader(stream)
    assert old["run_id"] == first.name and not old["input_pairs"]
    assert new["run_id"] == second.name and new["input_pairs"] == "1"
    assert new["flip_x_probability"] == "1.0"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bounded_gpu_degradation_and_resume(tmp_path, base):
    policy = OnlinePolicy(device="model", chunk_slices=2)
    image = torch.rand((5, 1, 16, 24))
    field = Volume(image, (1, 1), {})
    rng = torch.Generator().manual_seed(99)
    gpu, _ = policy.prepare(field, torch.device("cuda"), rng)
    for family in ("F", "B"):
        op = Sampling(family)
        observed = observe(gpu, op, rng, 2, 0, 0, 1)
        assert observed.low.is_cuda and torch.equal(observed.scale, observed.low.abs().amax())
        torch.testing.assert_close(observed.low.cpu(), field.observe(op))
    base.update(
        runtime={"device": "cuda:0"},
        preprocessing={"chunk_slices": 1, "degradation_device": "model"},
        debug={"input_pairs": 2},
        augmentation={"noise_max": 0.01},
        training={"epochs": 2, "tasks": ["xy"]},
        checkpoint={"save_interval": 1},
    )
    execute(load(tmp_path, base), check=True)
    full = execute(load(tmp_path, base))
    base["checkpoint"]["resume_from"] = str(full / "epoch_0001.pt")
    replay = execute(load(tmp_path, base))
    assert torch.equal(saved(full)["rng"]["cuda"], saved(replay)["rng"]["cuda"])
    assert saved(full)["history"][1]["loss"] == pytest.approx(saved(replay)["history"][1]["loss"])
    info = json.loads((replay / "input_preview.json").read_text())
    assert all(p["degradation_device"] == "cuda:0" and p["noise_sigma"] > 0 for p in info["pairs"])
