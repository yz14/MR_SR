"""One command per public source, or a verified sequential import of all three."""

import json

import h5py
import nibabel as nib
import numpy as np
import pytest

from scripts.data.prepare_public import main
from src.data.catalog import assignments, metadata, read_lists
from src.data.conversion import read_image
from src.data.splits import load_split_csv
from src.data.volumes import load_volume, read_datasets
from src.paths import local_path


@pytest.fixture
def workspace(tmp_path):
    return local_path(tmp_path, reserve=160)


def _args(root):
    return [
        "--data-root",
        str(root / "raw"),
        "--datasets-root",
        str(root / "datasets"),
        "--report-root",
        str(root / "reports"),
    ]


def _image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.arange(24 * 16 * 3, dtype=np.int16).reshape(24, 16, 3)
    cls = nib.AnalyzeImage if path.suffix == ".img" else nib.Nifti1Image
    files = {"image": nib.FileHolder(filename=str(path))}
    if path.suffix == ".img":
        files["header"] = nib.FileHolder(filename=str(path.with_suffix(".hdr")))
    cls(values, np.diag([1.0, 1.0, 2.0, 1.0])).to_file_map(files)
    return values


def _ixi(root, n, mod="T1"):
    path = root / "raw/ixi" / mod / f"IXI{n:03d}-Guys-0001-{mod}.nii.gz"
    _image(path)
    return path


def _m4(root, n, split, mod="T2"):
    path = root / "raw/m4raw" / ("multicoil_" + split) / f"{n}_{mod}01.h5"
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5:
        h5.create_dataset("kspace", data=np.ones((3, 2, 16, 24), dtype=np.complex64))
    return path


def _oasis(root, n, suffix="MR1"):
    subject = f"OAS1_{n:04d}_{suffix}"
    p = root / "raw/oasis1/disc1" / subject / "PROCESSED/MPRAGE/SUBJ_111"
    path = p / f"{subject}_mpr_n4_anon_sbj_111.img"
    _image(path)
    return path


def _last(root, key):
    folder = max((root / "reports").iterdir())
    return json.loads((folder / f"{key}.json").read_text(encoding="utf-8"))


def test_full_import_and_idempotent_single_dataset_runs(workspace, capsys):
    for n in range(1, 6):
        _ixi(workspace, n)
        _ixi(workspace, n, "PD")
    h5 = _m4(workspace, 1001, "train")
    _m4(workspace, 1001, "train", "FLAIR")
    _m4(workspace, 1002, "val")
    _m4(workspace, 1003, "test")
    source = _oasis(workspace, 1)
    _oasis(workspace, 1, "MR2")
    _image(source.with_name("extra.img"))
    _image(workspace / "raw/oasis1/disc1/RAW/ignored.img")
    _image(workspace / "raw/ixi/T1/._IXI002-Guys-0001-T1.nii.gz")
    args = _args(workspace)
    main([*args, "--dry-run"])
    assert "No IXI files for T2" in capsys.readouterr().out
    assert not (workspace / "reports").exists() and not (workspace / "datasets").exists()
    main(args)
    root = workspace / "datasets"
    names = ["IXI", "M4Raw", "OASIS-1"]
    cases = read_datasets(root, names)
    assert len(cases) == 16
    for name in names:
        assert {p.name for p in (root / name / "splits").iterdir()} == {
            "train.txt",
            "valid.txt",
            "test.txt",
        }
    assert set(assignments(read_lists(root / "IXI").values()).values()) == {"train", "val", "test"}
    assert assignments(read_lists(root / "M4Raw").values()) == {
        "1001": "train",
        "1002": "val",
        "1003": "test",
    }
    assert (root / "M4Raw/kspace").is_dir() and not (root / "M4Raw/imgs").exists()
    raw = next(c for c in cases if c.subject == "1001" and c.modality == "T2")
    assert raw.kspace_path.read_bytes() == h5.read_bytes()
    assert load_volume(raw, central=1).kspace.shape == (1, 2, 16, 24)
    oas = [c for c in cases if c.dataset == "OASIS-1"]
    assert len(oas) == 2 and all(c.subject == "OAS1_0001" and c.split == "test" for c in oas)
    assert all(
        v["source_split"] == "ood_test" for v in metadata(root / "OASIS-1")["cases"].values()
    )
    np.testing.assert_array_equal(
        np.asarray(read_image(oas[0].path).dataobj), np.asarray(read_image(source).dataobj)
    )
    assert _last(workspace, "oasis1")["verified_subjects"] == 1
    before = {f: f.stat().st_mtime_ns for f in root.rglob("*") if f.is_file()}
    for key in ("ixi", "m4raw", "oasis1"):
        main(args, only=key)
        report = _last(workspace, key)
        assert report["added"] == 0 and report["existing"] == report["sequences"]
    assert before == {f: f.stat().st_mtime_ns for f in root.rglob("*") if f.is_file()}


def test_append_preserves_published_patients_and_does_not_touch_legacy_csv(workspace):
    _ixi(workspace, 1)
    _ixi(workspace, 2)
    old = workspace / "splits/ixi_splits.csv"
    old.parent.mkdir()
    old.write_bytes(b"curated")
    main(_args(workspace), only="ixi")
    folder = workspace / "datasets/IXI"
    first = assignments(read_lists(folder).values())
    _ixi(workspace, 1, "T2")
    for n in range(3, 8):
        _ixi(workspace, n)
    main([*_args(workspace), "--datasets", "ixi", "--seed", "107"])
    second = assignments(read_lists(folder).values())
    assert first.items() <= second.items() and len(second) == 7
    assert _last(workspace, "ixi")["added"] == 6
    assert old.read_bytes() == b"curated"


def test_empty_or_unextracted_input_and_cross_split_abort_before_writes(workspace):
    _ixi(workspace, 1)
    folder = workspace / "raw/m4raw"
    folder.mkdir()
    (folder / "multicoil_train.zip").touch()
    args = [*_args(workspace), "--datasets", "ixi", "m4raw"]
    with pytest.raises(SystemExit) as empty:
        main(args)
    assert empty.value.code == 1
    _m4(workspace, 1001, "train")
    _m4(workspace, 1001, "val")
    with pytest.raises(SystemExit) as leaked:
        main(args)
    assert leaked.value.code == 1
    assert not (workspace / "datasets").exists() and not (workspace / "reports").exists()


def test_oasis_4dfp_float_average_keeps_subject_split_and_pixels(workspace):
    _oasis(workspace, 1)
    visit = "OAS1_0129_MR1"
    folder = workspace / "raw/oasis1/disc4" / visit / "PROCESSED/MPRAGE/SUBJ_111"
    folder.mkdir(parents=True)
    path = folder / f"{visit}_mpr_n4_fdcanon_sbj_111.4dfp.img"
    header = path.with_suffix(".hdr")
    values = np.linspace(0, 3313.125, 24 * 16 * 3, dtype="float32").reshape(24, 16, 3)
    image = nib.AnalyzeImage(values, np.eye(4))
    image.to_file_map(
        {
            "image": nib.FileHolder(filename=str(path)),
            "header": nib.FileHolder(filename=str(header)),
        }
    )
    _image(folder / "unrelated.4dfp.img")
    _image(folder / ("._" + path.name))
    main([*_args(workspace), "--dry-run"], only="oasis1")
    assert not (workspace / "datasets").exists()
    main(_args(workspace), only="oasis1")
    cases = read_datasets(workspace / "datasets", ["OASIS-1"])
    assert {case.subject for case in cases} == {"OAS1_0001", "OAS1_0129"}
    assert len(cases) == 2 and all(case.split == "test" for case in cases)
    special = next(case for case in cases if case.subject == "OAS1_0129")
    converted = read_image(special.path)
    np.testing.assert_array_equal(np.asarray(converted.dataobj), values)
    np.testing.assert_allclose(converted.affine, read_image(path).affine)


def test_missing_analyze_pair_and_explicit_oasis_mode(workspace):
    _oasis(workspace, 1)
    _oasis(workspace, 2)
    broken = _oasis(workspace, 3)
    broken.with_suffix(".hdr").unlink()
    with pytest.raises(SystemExit) as absent:
        main(_args(workspace), only="oasis1")
    assert absent.value.code == 1 and not (workspace / "datasets").exists()
    _image(broken)
    main([*_args(workspace), "--oasis1-split-mode", "train_val_test"], only="oasis1")
    cases = read_datasets(workspace / "datasets", ["OASIS-1"])
    assert {c.split for c in cases} == {"train", "val", "test"}
    with pytest.raises(SystemExit) as changed:
        main(_args(workspace), only="oasis1")
    assert changed.value.code == 1


def test_failed_row_report_and_retry(workspace):
    _m4(workspace, 1001, "train")
    bad = _m4(workspace, 1002, "val")
    bad.write_bytes(b"not an HDF5 file")
    with pytest.raises(SystemExit) as exc:
        main(_args(workspace), only="m4raw")
    assert exc.value.code == 1
    report = _last(workspace, "m4raw")
    assert report["added"] == 1 and len(report["issues"]) == 1
    csv = next((workspace / "reports").glob("*/m4raw_splits.csv"))
    row = report["issues"][0]["row"]
    assert load_split_csv(csv)[row - 2].filepath == bad.relative_to(workspace / "raw").as_posix()
    _m4(workspace, 1002, "val")
    main(_args(workspace), only="m4raw")
    retried = _last(workspace, "m4raw")
    assert retried["existing"] == retried["added"] == 1 and retried["issues"] == []
