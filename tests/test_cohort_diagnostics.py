"""Validation is the reference implementation for all diagnostic comparisons."""

import csv
import math
import random
from dataclasses import replace
from statistics import mean

import numpy as np
import pytest

from debug_support import load, read, rows, same_training
from src.data.volumes import Case, select
from src.diagnostics.cohort import METRICS, select_patients
from src.evaluation import evaluate
from src.experiment import restore
from src.management.preflight import resolve_cases
from src.management.runner import execute
from src.models.ip001 import Relay


def add_case(root, split, who, modality, idx):
    name = f"additional-{split}-{idx}.npy"
    with (root / "cases.csv").open("a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["demo", split, who, modality, "lab", "npy", name])
    np.save(root / name, np.random.default_rng(idx).random((idx, 16, 24), dtype="f4"))


def enable(base):
    base["debug"] = {
        "train_eval": {"enabled": True, "patients": None},
        "evaluation": {"per_patient": True, "baseline": True},
    }


def test_full_patient_pairing_official_metrics_and_no_second_val_forward(
    tmp_path, base, monkeypatch
):
    base["data"]["modality"] = None
    add_case(tmp_path, "train", "patient-0", "T2", 3)
    add_case(tmp_path, "val", "patient-1", "T2", 3)
    add_case(tmp_path, "val", "patient-3", "T1", 4)
    base.update(
        training={"epochs": 3, "batch_size": 5},
        degradation={"frequency_cutoff": 0.7},
        preprocessing={"patch_size": 8},
        augmentation={"noise_max": 0.3, "flip_x_probability": 1.0},
    )
    enable(base)
    base["debug"]["train_eval"]["interval_epochs"] = 3
    cfg = load(tmp_path, base)
    counts = []
    original = Relay.forward

    def track(self, base, *args, **kwargs):
        if not self.training:
            counts.append(tuple(base.shape[-2:]))
        return original(self, base, *args, **kwargs)

    monkeypatch.setattr(Relay, "forward", track)
    import src.diagnostics.cohort as module

    baselines = []
    scoring = module.score

    def count_baselines(*args):
        baselines.append(1)
        return scoring(*args)

    monkeypatch.setattr(module, "score", count_baselines)
    assert execute(cfg, check=True) is None and not (tmp_path / "runs").exists()
    run = execute(cfg)
    assert counts == [(16, 24)] * (3 * 3 + 2 * 2)
    assert len(baselines) == 5
    out = run / "debug/evaluation"
    base_rows = rows(out / "baseline.csv")
    assert len(base_rows) == 5 and {i["modality"] for i in base_rows} == {"T1", "T2"}
    assert all(i["dataset"] == "demo" and float(i["cutoff"]) == 0.7 for i in base_rows)
    assert len(rows(out / "patients.csv")) == 8
    assert len(rows(out / "sequences.csv")) == 13
    assert len(rows(out / "train_selection.csv")) == 2
    summary = rows(out / "summary.csv")
    assert [i["epoch"] for i in summary if i["split"] == "train_eval"] == ["1", "3"]
    history = read(run / "training.json")
    for item in summary:
        epoch = int(item["epoch"])
        sub = [
            i
            for i in rows(out / "patients.csv")
            if i["epoch"] == item["epoch"] and i["split"] == item["split"]
        ]
        assert (
            len(sub)
            == int(item["patients"])
            == sum(int(item[k]) for k in ["improved", "worse", "tied"])
        )
        assert float(item["mae"]) == pytest.approx(mean(float(r["mae"]) for r in sub))
        if item["split"] == "val":
            for key in METRICS:
                if key != "mae":
                    assert float(item[key]) == history["epochs"][epoch - 1]["val"][key]
    settings = cfg.settings
    cases = resolve_cases(settings)
    model, _ = restore(run / "last.pt", "cpu")
    for split in ("val", "train"):
        subset = select(cases, split)
        tag = "train_eval" if split == "train" else split
        diag = next(r for r in summary if r["split"] == tag and r["epoch"] == "3")
        for prefix, net in [("base_", None), ("", model)]:
            report = evaluate(net, subset, settings.degradation.sampling(), 5)
            for k in METRICS:
                if k != "mae":
                    assert float(diag[prefix + k]) == report["mean"][k]
        assert float(diag["delta_fg_nrmse"]) == float(diag["fg_nrmse"]) - float(
            diag["base_fg_nrmse"]
        )
    for file in out.glob("*.csv"):
        assert "patient-" not in file.read_text() and "additional-" not in file.read_text()


def test_fixed_patient_sampling_includes_all_scans_and_rejects_holdout(tmp_path):
    patients = [
        Case(f"priv-{i}", "train", m, tmp_path / "unused", "npy")
        for i in range(8)
        for m in ["T1", "T2"]
    ]
    before = random.getstate()

    def names(cases, seed):
        return sorted(case.subject for _, case in select_patients(cases, seed, 3))

    a = names(patients, 18)
    assert len(a) == 6 and len(set(a)) == 3
    assert a == names(patients[::-1], 18) and a != names(patients, 19)
    assert random.getstate() == before
    with pytest.raises(ValueError, match="training cases"):
        select_patients([replace(patients[0], split="test")], 18, None)


@pytest.mark.parametrize("family", ["F", "B"])
def test_one_toggle_only_and_perfect_baseline(tmp_path, base, family):
    np.save(tmp_path / "1.npy", np.ones((2, 16, 24), dtype="f4"))
    base["degradation"] = {"family": family}
    base["debug"] = {"evaluation": {"baseline": True}}
    root = execute(load(tmp_path, base)) / "debug/evaluation"
    assert not (root / "patients.csv").exists() and not (root / "train_selection.csv").exists()
    (item,) = rows(root / "summary.csv")
    assert item["split"] == "val"
    assert float(item["base_fg_nrmse"]) == 0 and math.isinf(float(item["base_psnr_db"]))
    assert item["fg_nrmse_improvement"] == "" and "nan" not in str(item).lower()
    base["debug"] = {"evaluation": {"per_patient": True}}
    root = execute(load(tmp_path, base)) / "debug/evaluation"
    assert not (root / "baseline.csv").exists()
    assert rows(root / "patients.csv")[0]["delta_ssim"] == ""
    assert rows(root / "summary.csv")[0]["improved"] == ""


@pytest.mark.parametrize(
    "shape,reason", [((2, 8, 8), "ssim_grid"), ((2, 16, 24), "empty_foreground")]
)
def test_unsuitable_training_image_never_breaks_formal_training(tmp_path, base, shape, reason):
    np.save(tmp_path / "0.npy", np.zeros(shape, dtype="f4"))
    plain = execute(load(tmp_path, base))
    enable(base)
    run = execute(load(tmp_path, base))
    same_training(plain, run)
    out = run / "debug/evaluation"
    assert rows(out / "excluded.csv")[0]["reason"] == reason
    assert [r["split"] for r in rows(out / "summary.csv")] == ["val"]


@pytest.mark.parametrize(
    "options",
    [
        {"train_eval": {"interval_epochs": 0}},
        {"train_eval": {"patients": True}},
        {"train_eval": {"patients": 0}},
        {"evaluation": {"per_patient": 1}},
        {"lineage": {"enabled": "false"}},
        {"augmentation_stats": {"low_foreground_fraction": 1.001}},
    ],
)
def test_invalid_options(tmp_path, base, options):
    base["debug"] = options
    with pytest.raises(ValueError):
        load(tmp_path, base)
