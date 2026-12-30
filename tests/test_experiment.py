import csv
import json

import numpy as np
import pytest
import torch

from scripts.sr import main
from src.data.splits import CSV_FIELDS
from src.data.volumes import Case, load_volume, read_manifest, select
from src.evaluation import pilot, predict
from src.experiment import check_holdout, restore
from src.metrics import paired_nrmse, score, summarize
from src.models import build_model
from src.operators import Sampling
from src.probes import line_pairs
from src.training import TrainConfig, train_epoch


@pytest.fixture()
def scans(tmp_path):
    manifest = tmp_path / "manifest.csv"
    rng = np.random.default_rng(28)
    with manifest.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_FIELDS + ["extra"])
        for idx, split in enumerate(["train", "val", "test", "test"]):
            np.save(tmp_path / f"{idx}.npy", rng.random((2, 18, 24)).astype("f4"))
            writer.writerow(["demo", split, idx, "T1", "lab", "npy", f"{idx}.npy", ""])
    return manifest


def test_manifest_leaks_checked_before_modality_filter(scans):
    with scans.open("a", encoding="utf-8") as stream:
        stream.write("demo,test,0,T2,lab,npy,4.npy,\n")
    with pytest.raises(ValueError, match="crosses"):
        read_manifest(scans, scans.parent, "T1")


def test_duplicate_source_and_missing_split(scans):
    cases = read_manifest(scans, scans.parent)
    with pytest.raises(ValueError, match="No cases"):
        select(cases, "ood_test")
    with scans.open("a", encoding="utf-8") as stream:
        stream.write("demo,train,4,T1,lab,npy,0.npy,\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_manifest(scans, scans.parent)


def test_one_step_has_three_tasks_and_full_field_degradation(scans):
    model = build_model("ip001", 4, 1)
    observations = []
    model.register_forward_pre_hook(lambda module, args: observations.append(args))
    cases = select(read_manifest(scans, scans.parent), "train")
    stats = train_epoch(
        model,
        torch.optim.Adam(model.parameters()),
        cases,
        Sampling(),
        TrainConfig(patch=12, batch_size=2),
        torch.Generator().manual_seed(28),
    )
    assert stats["steps"] == 1
    assert [(op.sx, op.sy) for _, op, _ in observations] == [(2, 1), (1, 2), (2, 2)]
    volume = load_volume(cases[0])
    base, op, _ = observations[-1]
    low = op.degrade(volume.images)
    full = op.lift(low / low.abs().max())
    assert any(
        torch.allclose(base[0], image[:, y : y + 12, x : x + 12])
        for image in full
        for x in range(0, 13, 2)
        for y in range(0, 7, 2)
    )


@pytest.mark.parametrize("family", ["B", "F"])
def test_train_pilot_stress_infer_and_compare(tmp_path, scans, family):
    def run(cmd):
        main([str(x) for x in cmd])

    def read(name):
        return json.loads((tmp_path / name).read_text(encoding="utf-8"))

    common = ["--manifest", scans, "--modality", "T1", "--root", tmp_path]
    run(["audit", *common, "--family", family, "--out", tmp_path / "audit.json"])
    assert read("audit.json")["sequences"][0]["lift_max_abs"] < 1e-10
    relay = tmp_path / "ip001" / "best.pt"
    direct = tmp_path / "direct" / "best.pt"
    for name in ("ip001", "direct", "adaptive"):
        init = ["--init", relay] if name == "adaptive" else []
        run(
            [
                "train",
                *common,
                "--model",
                name,
                "--width",
                4,
                "--depth",
                1,
                "--batch-size",
                2,
                "--family",
                family,
                "--out",
                tmp_path / name,
                *init,
            ]
        )
    model, details = restore(relay, "cpu")
    assert details["best_epoch"] == 1
    cases = read_manifest(scans, tmp_path)
    with pytest.raises(ValueError, match="overlaps"):
        check_holdout(details, select(cases, "train"))
    with pytest.raises(ValueError, match="validation"):
        pilot(model, model, select(cases, "test"), Sampling(family), 8, 1)

    for extra in ([], ["--relay", relay]):
        run(
            [
                "pilot",
                *common,
                "--baseline",
                direct,
                "--block",
                7,
                *extra,
                "--out",
                tmp_path / "dev.json",
            ]
        )
        dev = read("dev.json")
        assert dev["development_only"] and 0 <= dev["mean"]["q"] <= 1
        assert ("oracle_psnr_db" in dev["mean"]) == bool(extra)

    for name in ("direct", "ip001"):
        run(
            [
                "eval",
                *common,
                "--checkpoint",
                tmp_path / name / "best.pt",
                "--split",
                "test",
                "--out",
                tmp_path / f"{name}.json",
            ]
        )
    a, b = read("direct.json"), read("ip001.json")
    assert len(a["patients"]) == 2 and "oracle_psnr_db" not in b["mean"]
    run(
        [
            "compare",
            "--reference",
            tmp_path / "direct.json",
            "--candidate",
            tmp_path / "ip001.json",
            "--out",
            tmp_path / "paired.json",
        ]
    )
    paired = read("paired.json")["summary"]
    assert paired["patients"] == 2 and len(paired["ci95"]) == 2
    assert paired["mean_delta"] == pytest.approx(b["mean"]["fg_nrmse"] - a["mean"]["fg_nrmse"])
    a["sampling"]["sx"] = 4
    with pytest.raises(ValueError, match="different"):
        paired_nrmse(a, b, 28)
    with pytest.raises(ValueError, match="eval"):
        paired_nrmse(dev, b, 28)
    run(
        [
            "eval",
            *common,
            "--checkpoint",
            relay,
            "--family",
            "M",
            "--phase",
            1,
            "--unconstrained",
            "--out",
            tmp_path / "stress.json",
        ]
    )
    assert "corner_rmse" not in read("stress.json")["mean"]
    run(["probe", "--checkpoint", relay, "--out", tmp_path / "probe.json"])
    assert "slanted_edge" in read("probe.json")["synthetic"]
    op = Sampling(family)
    high = torch.from_numpy(np.load(tmp_path / "1.npy"))[:, None]
    low = op.degrade(high)
    np.save(tmp_path / "lr.npy", low[:, 0].numpy())
    run(
        [
            "infer",
            "--checkpoint",
            relay,
            "--input",
            tmp_path / "lr.npy",
            "--out",
            tmp_path / "sr.npy",
        ]
    )
    result = torch.from_numpy(np.load(tmp_path / "sr.npy"))[:, None]
    assert torch.allclose(result, predict(model, low, op, (1.0, 1.0), 2), atol=1e-5)
    assert torch.allclose(op.degrade(result), low, atol=1e-5)


def test_metrics_and_patient_weighting():
    ref = torch.rand(2, 1, 16, 16)
    values = score(ref, ref, Sampling())
    assert values["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert values["fg_nrmse"] == 0.0
    rows = [{"subject": k, "metrics": {"value": v}} for k, v in [("a", 2), ("a", 4), ("b", 9)]]
    assert summarize(rows)["mean"]["value"] == 6.0
    assert line_pairs(np.array([0, 1, 0, 1, 0]), [1, 3])["pair_detection_rate"] == 1.0
    assert line_pairs(np.array([0, 1, 1, 1, 0]), [1, 3])["merged_runs"] == 1


def test_dicom_geometry(tmp_path):
    pydicom = pytest.importorskip("pydicom")
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

    uid = generate_uid()
    for index in (1, 0):
        ds = pydicom.Dataset()
        ds.file_meta = pydicom.dataset.FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.SOPClassUID = MRImageStorage
        ds.SOPInstanceUID = generate_uid()
        ds.SeriesInstanceUID = uid
        ds.Rows, ds.Columns = 12, 16
        ds.AcquisitionMatrix = [12, 0, 0, 16]
        ds.PixelSpacing = [0.8, 0.6]
        ds.ImageOrientationPatient = [0, 1, 0, 0, 0, 1]
        ds.ImagePositionPatient = [index, 0, 0]
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.RescaleSlope = 2
        ds.RescaleIntercept = -1
        ds.PixelData = np.full((12, 16), index, dtype=np.uint16).tobytes()
        ds.save_as(tmp_path / f"{1-index}.dcm", enforce_file_format=True)
    data = load_volume(Case("demo", "val", "T1", tmp_path, "dicom_dir"))
    assert data.spacing == (0.6, 0.8)
    assert data.metadata["acquisition_matrix"] == [12, 0, 0, 16]
    assert data.images[:, 0, 0, 0].tolist() == [-1.0, 1.0]
