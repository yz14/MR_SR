"""Manifest validation and one-volume-at-a-time readers. No patient names in logs."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ..operators import Sampling
from .splits import load_split_csv, verify_no_subject_leakage


@dataclass(frozen=True)
class Case:
    subject: str
    split: str
    modality: str
    path: Path
    format: str


def read_manifest(path: Path, root: Path, modality: str | None = None) -> list[Case]:
    """Validate all rows before filtering. A subject must have one stable ID."""
    files, cases = set(), []
    try:
        records = load_split_csv(path)
        verify_no_subject_leakage(records)
    except AssertionError:
        raise ValueError("Subject crosses splits") from None
    except (KeyError, AttributeError) as exc:
        raise ValueError("Missing manifest fields") from exc
    for n, row in enumerate(records, 2):
        if not all((row.dataset, row.subject_id, row.format, row.modality, row.filepath)):
            raise ValueError(f"Empty manifest field at row {n}")
        if row.split not in {"train", "val", "test", "ood_test"}:
            raise ValueError(f"Unknown split at row {n}")
        source = (root / row.filepath).resolve()
        if source in files:
            raise ValueError(f"Duplicate source at row {n}")
        files.add(source)
        if modality is None or row.modality == modality:
            subject = f"{row.dataset}/{row.subject_id}"
            cases.append(Case(subject, row.split, row.modality, source, row.format))
    return cases


def select(cases: list[Case], split: str) -> list[Case]:
    selected = [case for case in cases if case.split == split]
    if not selected:
        raise ValueError(f"No cases for split {split} and selected modality")
    return selected


@dataclass
class Volume:
    images: Tensor  # S, 1, H, W
    spacing: tuple[float, float]
    metadata: dict


def intensity(low: Tensor) -> Tensor:
    """One LR-derived scalar per volume, shared with its HR reference."""
    return low.abs().amax().clamp_min(1e-8)


def _dicom(path: Path):
    import pydicom

    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.is_file())
    slices = []
    for file in files:
        try:
            ds = pydicom.dcmread(file)
        except pydicom.errors.InvalidDicomError:
            continue
        if "PixelData" in ds:
            slices.append(ds)
    if not slices:
        raise ValueError("No DICOM pixel data")
    first = slices[0]
    dy, dx = map(float, first.PixelSpacing)
    axes = np.array(first.ImageOrientationPatient, dtype=float)
    normal = np.cross(axes[:3], axes[3:])
    ordered = []
    for ds in slices:
        if (
            ds.SeriesInstanceUID != first.SeriesInstanceUID
            or (ds.Rows, ds.Columns) != (first.Rows, first.Columns)
            or not np.allclose(ds.PixelSpacing, [dy, dx])
            or not np.allclose(ds.ImageOrientationPatient, axes)
            or int(ds.get("NumberOfFrames", 1)) != 1
            or ds.get("SamplesPerPixel", 1) != 1
        ):
            raise ValueError("Expected a single geometrically consistent, single-frame series")
        position = float(np.dot(ds.ImagePositionPatient, normal))
        pixels = ds.pixel_array.astype(np.float32)
        ordered.append(
            (
                position,
                pixels * float(ds.get("RescaleSlope", 1)) + float(ds.get("RescaleIntercept", 0)),
            )
        )
    ordered.sort(key=lambda pair: pair[0])
    gaps = np.diff([p for p, _ in ordered])
    if np.any(gaps < 1e-4):
        raise ValueError("Duplicate DICOM slice positions")
    matrix = list(map(int, first.get("AcquisitionMatrix", [])))
    meta = {
        "acquisition_matrix": matrix,
        "orientation": axes.tolist(),
        "slice_thickness_mm": float(first.SliceThickness) if "SliceThickness" in first else None,
        "regular_z": bool(not gaps.size or np.allclose(gaps, gaps[0], atol=1e-3)),
    }
    return np.stack([a for _, a in ordered]), (dx, dy), meta


def load_volume(case: Case, central: int | None = None) -> Volume:
    """Keep the native in-plane grid. No resampling or independent HR scaling."""
    if central is not None and central < 1:
        raise ValueError("central slice count must be positive")
    path = case.path
    meta = {}
    spacing = (1.0, 1.0)
    if case.format in {"nifti", "analyze"}:
        import nibabel as nib

        image = nib.load(path)
        if len(image.shape) not in (2, 3, 4) or (len(image.shape) == 4 and image.shape[3] != 1):
            raise ValueError("Expected a single 2D/3D NIfTI or Analyze volume")
        if np.issubdtype(image.get_data_dtype(), np.complexfloating):
            raise ValueError("Expected real-valued reference images")
        zooms = list(map(float, image.header.get_zooms()))
        units = (
            image.header.get_xyzt_units()[0]
            if hasattr(image.header, "get_xyzt_units")
            else "unknown"
        )
        factor = {"meter": 1000.0, "micron": 0.001}.get(units, 1.0)
        spacing = (zooms[0] * factor, zooms[1] * factor)
        meta = {
            "orientation": nib.aff2axcodes(image.affine),
            "source_units": units,
            "affine": image.affine.tolist(),
            "slice_spacing_mm": zooms[2] * factor if len(zooms) > 2 else None,
        }
        arr = image.get_fdata(dtype=np.float32)
        if arr.ndim == 4:
            arr = arr[..., 0]
        arr = arr.T  # X,Y,Z -> S,H,W
    elif case.format in {"dicom_dir", "dicom"}:
        arr, spacing, meta = _dicom(path)
    elif case.format == "npy":
        arr = np.load(path, allow_pickle=False)
        meta["source_units"] = "unit grid"
    elif case.format == "h5":
        import h5py

        with h5py.File(path) as f:
            arr = f["reconstruction_rss"][()]
        meta["source_units"] = "unit grid"
    else:
        raise ValueError(f"Unsupported format: {case.format}")

    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3 or min(arr.shape) < 1 or np.iscomplexobj(arr):
        raise ValueError("Expected real-valued [slices, rows, columns]")
    if not np.all(np.isfinite(spacing)) or min(spacing) <= 0:
        raise ValueError("Invalid in-plane spacing")
    count, h, w = arr.shape
    start = max(0, (count - central) // 2) if central else 0
    if central:
        arr = arr[start : start + central]
    images = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))[:, None]
    if not torch.isfinite(images).all():
        raise ValueError("Non-finite pixel values")
    meta.update(
        shape_shw=[count, h, w],
        spacing_xy=spacing,
        fov_xy=[w * spacing[0], h * spacing[1]],
        slice_start=start,
        slices=len(images),
    )
    return Volume(images, spacing, meta)


def audit(volume: Volume, op: Sampling) -> dict:
    """Numerical grid checks, independent of the visual protocol review."""
    sample = volume.images[len(volume.images) // 2, 0].double()
    low = op.degrade(sample)
    lifted = op.lift(low)
    report = dict(volume.metadata, lr_shape=list(low.shape), origin_xy=op.origin)
    if op.family != "M":
        error = (lifted - op.base(sample)).abs().max().item()
        report["lift_max_abs"] = error
    else:
        report["lift_max_abs"] = None
    return report
