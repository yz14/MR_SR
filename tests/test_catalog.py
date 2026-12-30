"""Native dataset layout, pairing, source-specific degradation and reproducibility."""

import csv
import json

import h5py
import nibabel as nib
import numpy as np
import pytest
import torch

from scripts.data.organize import main as organize
from scripts.sr import main
from src.data.cache import cache_case
from src.data.catalog import metadata, read_lists
from src.data.conversion import convert_label, dicom_volume
from src.data.ingest import import_csv, index_folder
from src.data.volumes import load_volume, read_datasets
from src.evaluation import evaluate, pilot
from src.metrics import paired_nrmse
from src.models import build_model
from src.operators import Sampling
from src.training import TrainConfig, train_epoch, training_input


def nii(path, array=None, offset=(0, 0, 0)):
    path.parent.mkdir(parents=True, exist_ok=True)
    if array is None:
        array = np.arange(24 * 16 * 3, dtype="int16").reshape(24, 16, 3)
    affine = np.eye(4)
    affine[:3, 3] = offset
    nib.save(nib.Nifti1Image(array, affine), path)
    return path


def make_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        out = csv.writer(stream)
        out.writerow(["split", "subject_id", "format", "modality", "filepath", "seg_filepath"])
        out.writerows(rows)
    return path


def test_append_without_reshuffling_and_cross_dataset_leak_before_filter(tmp_path):
    folder = tmp_path / "A"
    for name in ("p1_T1", "p2_T1", "p3_T1", "p4_T1"):
        nii(folder / "imgs" / f"{name}.nii.gz")
    index_folder(tmp_path, "A")
    files = list((folder / "splits").glob("*.txt"))
    assert {f.name for f in files} == {"train.txt", "valid.txt", "test.txt"}
    before = {f: f.read_bytes() for f in files}
    patient = read_lists(folder)["p1_T1"]
    nii(folder / "imgs" / "p1_FLAIR.nii.gz")
    nii(folder / "imgs" / "p5_T2.nii.gz")
    index_folder(tmp_path, "A", seed=1, split="test")
    assert all(f.read_bytes().startswith(old) for f, old in before.items())
    assert read_lists(folder)["p1_FLAIR"].split == patient.split
    assert read_lists(folder)["p5_T2"].split == "test"
    assert index_folder(tmp_path, "A")["added"] == 0
    nii(tmp_path / "B" / "imgs" / "p5_PD.nii.gz")
    index_folder(tmp_path, "B", split="train")
    with pytest.raises(ValueError, match="crosses"):
        read_datasets(tmp_path, ["A", "B"], "T1")
    with pytest.raises(ValueError, match="Invalid dataset"):
        read_datasets(tmp_path, ["../bad"])


def test_duplicate_and_private_csv_import_with_cropped_mask(tmp_path):
    nii(tmp_path / "image.nii.gz")
    for path in ("first.nii.gz", "second.nii.gz"):
        nii(tmp_path / path, np.ones((12, 9, 2), dtype="uint8"), (3, 4, 1))
    rows = [
        ["val", "local-code", "nifti", "T2", "image.nii.gz", s]
        for s in ("first.nii.gz", "second.nii.gz")
    ]
    manifest = make_csv(tmp_path / "test.csv", rows)
    report = import_csv(manifest, tmp_path, tmp_path, "private", private=True)
    assert report["issues"] == []
    assert report["duplicate_rows"] == [3] and report["added"] == 1
    assert import_csv(manifest, tmp_path, tmp_path, "private", private=True)["existing"] == 1
    case = read_datasets(tmp_path, ["private"])[0]
    assert case.split == "val" and "local-code" not in case.path.name
    assert case.seg_path.name == case.path.name
    volume = load_volume(case)
    assert volume.segmentation.shape == volume.images.shape == (3, 1, 16, 24)
    assert volume.segmentation[1:, :, 4:13, 3:15].all()
    assert volume.segmentation.count_nonzero() == 12 * 9 * 2
    assert (tmp_path / "image.nii.gz").exists()
    bad = nii(tmp_path / "bad.nii.gz", offset=(0.5, 0, 0))
    with pytest.raises(ValueError, match="label_grid_mismatch"):
        convert_label(bad, tmp_path / "output.nii.gz", tmp_path / "image.nii.gz")
    assert not (tmp_path / "output.nii.gz").exists()


def test_clean_cache_and_automatic_invalidation(tmp_path):
    folder = tmp_path / "demo"
    nii(folder / "imgs" / "x_T1.nii.gz")
    nii(folder / "segs" / "x_T1.nii.gz")
    index_folder(tmp_path, "demo")
    case = read_datasets(tmp_path, ["demo"])[0]
    source = load_volume(case, 1)
    assert cache_case(case, load_volume)
    assert not cache_case(case, load_volume)
    assert len(list((folder / "cache").rglob("*.npy"))) == 6
    cached = load_volume(case, 1)
    assert torch.equal(source.images, cached.images)
    assert torch.equal(source.segmentation, cached.segmentation)
    assert torch.equal(cached.images, cached.segmentation)
    assert cached.metadata["slice_start"] == 1
    nii(case.path, np.ones((24, 16, 3), dtype="int16"))
    assert load_volume(case, 1).images.max() == 1.0


def complex_data():
    rng = np.random.default_rng(17)
    return (rng.normal(size=(3, 2, 16, 24)) + 1j * rng.normal(size=(3, 2, 16, 24))).astype(
        "complex64"
    )


def expected_rss(k):
    coils = np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(k, axes=(-2, -1)), norm="ortho"), axes=(-2, -1)
    )
    return np.linalg.norm(coils, axis=1, keepdims=True)


@pytest.mark.parametrize("suffix", ["h5", "npy"])
def test_real_kspace_wins_over_magnitude_preview_and_reconstruction_rss(tmp_path, suffix):
    k = complex_data()
    folder = tmp_path / "raw"
    (folder / "kspace").mkdir(parents=True)
    path = folder / "kspace" / f"s1_T2.{suffix}"
    if suffix == "h5":
        with h5py.File(path, "w") as f:
            f["kspace"] = k
            f["reconstruction_rss"] = np.zeros((3, 16, 24))
    else:
        np.save(path, k)
    nii(folder / "imgs" / "s1_T2.nii.gz", np.zeros((24, 16, 3), dtype="int16"))
    nii(folder / "segs" / "s1_T2.nii.gz")
    index_folder(tmp_path, "raw", split="val")
    cases = read_datasets(tmp_path, ["raw"])
    assert len(cases) == 1 and metadata(folder)["has_kspace"]
    volume = load_volume(cases[0], 1)
    np.testing.assert_allclose(volume.images.numpy(), expected_rss(k[1:2]), atol=2e-6)
    low = volume.observe(Sampling("F", 3, 2))
    expected = expected_rss(k[1:2, :, 4:12, 8:16]) / np.sqrt(6)
    np.testing.assert_allclose(low.numpy(), expected, atol=2e-6)
    assert not torch.allclose(low, Sampling("F", 3, 2).degrade(volume.images))
    with pytest.raises(ValueError, match="nonlinear"):
        pilot(build_model("plain", 4, 1), None, cases, Sampling(), 4, 1)
    with pytest.raises(ValueError, match="Raw k-space"):
        volume.observe(Sampling("B"))


def test_raw_without_preview_and_image_only_data_share_training(tmp_path):
    raw = tmp_path / "raw" / "kspace"
    raw.mkdir(parents=True)
    np.save(raw / "k_T1.npy", complex_data())
    index_folder(tmp_path, "raw", split="train")
    for s in ("a", "b", "c"):
        nii(tmp_path / "img" / "imgs" / f"{s}_T1.nii.gz")
    index_folder(tmp_path, "img")
    output = tmp_path / "run"
    common = ["--datasets-root", str(tmp_path), "--datasets", "raw", "img", "--central", "1"]
    main(
        [
            "train",
            *common,
            "--model",
            "ip001",
            "--width",
            "4",
            "--depth",
            "1",
            "--patch",
            "12",
            "--train-scales",
            "2",
            "4",
            "--out",
            str(output),
        ]
    )
    details = json.loads((output / "training.json").read_text())["details"]
    assert details["datasets"] == ["img", "raw"]
    assert details["train"]["noise_max"] == 0.01
    main(
        [
            "eval",
            *common,
            "--checkpoint",
            str(output / "best.pt"),
            "--out",
            str(output / "test.json"),
        ]
    )
    assert json.loads((output / "test.json").read_text())["sequences"][0]["observation_id"]


def test_training_changes_online_evaluation_stays_fixed(tmp_path):
    nii(tmp_path / "demo" / "imgs" / "p1_T1.nii.gz")
    index_folder(tmp_path, "demo")
    cases = read_datasets(tmp_path, ["demo"])
    volume = load_volume(cases[0])
    low = volume.observe(Sampling())
    assert torch.equal(low, Sampling().degrade(volume.images))
    generator = torch.Generator().manual_seed(41)
    noisy = training_input(low, 0.05, generator)
    assert not torch.equal(noisy, training_input(low, 0.05, generator))
    assert torch.equal(noisy, training_input(low, 0.05, torch.Generator().manual_seed(41)))
    seen = []
    model = build_model("plain", 4, 1)
    model.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
    optimizer = torch.optim.Adam(model.parameters())
    for _ in range(2):
        train_epoch(
            model, optimizer, cases, Sampling(), TrainConfig(noise_max=0.02, central=1), generator
        )
    assert len(seen) == 6 and not torch.equal(seen[2], seen[5])
    first = evaluate(None, cases, Sampling(), 1)
    torch.manual_seed(11)
    other = evaluate(None, cases, Sampling(), 2)
    assert first["sequences"][0]["observation_id"] == other["sequences"][0]["observation_id"]
    assert first["mean"]["psnr_db"] == other["mean"]["psnr_db"]
    for r in (first, other):
        r.update(split="val", action="eval", sampling="F")
    other["sequences"][0]["observation_id"] = "different"
    with pytest.raises(ValueError, match="different"):
        paired_nrmse(first, other, 28)


def test_bad_inventory_and_user_split_overrides(tmp_path):
    nii(tmp_path / "demo" / "segs" / "sub001_T1.nii.gz")
    with pytest.raises(ValueError, match="Orphan"):
        index_folder(tmp_path, "demo")
    nii(tmp_path / "demo" / "imgs" / "sub001_T1.nii.gz")
    lists = tmp_path / "demo" / "splits"
    lists.mkdir()
    (lists / "valid.txt").write_text("imgs/sub001_T1.nii.gz  explicit_id\n")
    organize(["index", "--datasets-root", str(tmp_path), "--name", "demo"])
    assert read_datasets(tmp_path, ["demo"])[0].subject == "explicit_id"
    (lists / "test.txt").write_text("imgs/sub001_T1.nii.gz  explicit_id\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_datasets(tmp_path, ["demo"])


def test_dicom_excludes_projection_and_sorts_physical_coordinates(tmp_path):
    pytest.importorskip("SimpleITK")
    pydicom = pytest.importorskip("pydicom")
    from pydicom.uid import ExplicitVRLittleEndian, MRImageStorage, generate_uid

    uid = generate_uid()
    for i in [1, 0, 2]:
        d = pydicom.Dataset()
        d.file_meta = pydicom.dataset.FileMetaDataset()
        d.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        d.SOPClassUID = MRImageStorage
        d.SOPInstanceUID = generate_uid()
        d.Modality = "MR"
        d.ImageType = (
            ["ORIGINAL", "PRIMARY"] if i < 2 else ["DERIVED", "PRIMARY", "PROJECTION IMAGE"]
        )
        d.SeriesInstanceUID = uid
        d.Rows, d.Columns = 16, 24
        d.PixelSpacing = [0.7, 0.6]
        d.ImageOrientationPatient = [0, 1, 0, 0, 0, 1]
        d.ImagePositionPatient = [i * 2, 0, 0]
        d.SamplesPerPixel = 1
        d.PhotometricInterpretation = "MONOCHROME2"
        d.BitsAllocated = d.BitsStored = 16
        d.HighBit = 15
        d.PixelRepresentation = 0
        d.PixelData = np.full((16, 24), i, dtype=np.uint16).tobytes()
        d.save_as(tmp_path / f"{2-i}.dcm", enforce_file_format=True)
    arr, affine, skipped = dicom_volume(tmp_path)
    assert arr.shape == (24, 16, 2) and skipped == 1
    assert arr[0, 0].tolist() == [0, 1]
    np.testing.assert_allclose(affine[:3, :3], [[0, 0, -2], [-0.6, 0, 0], [0, 0.7, 0]])
