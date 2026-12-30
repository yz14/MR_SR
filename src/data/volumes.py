"""Manifest validation and one-volume-at-a-time readers. No patient names in logs."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from ..operators import Sampling
from .cache import cached_slices
from .catalog import assignments, dataset_path, inventory, metadata, read_lists
from .kspace import kspace_info, read_kspace, rss, truncate
from .splits import load_split_csv, verify_no_subject_leakage


@dataclass(frozen=True)
class Case:
    subject: str
    split: str
    modality: str
    path: Path
    format: str
    seg_path: Path | None = None
    kspace_path: Path | None = None
    dataset: str | None = None
    manifest_dataset: str | None = None

    @property
    def dataset_label(self) -> str:
        # Only the organized dataset field participates in cache lookup.
        return self.dataset or self.manifest_dataset or "CSV"


def read_datasets(root: Path, names: list[str], modality: str | None = None) -> list[Case]:
    """Combine local split lists. Check all subjects before any split/modality filtering."""
    cases, records = [], []
    if not names or len({name.casefold() for name in names}) != len(names):
        raise ValueError("Specify distinct dataset names")
    for name in names:
        folder = dataset_path(root, name)
        entries = read_lists(folder)
        resources = inventory(folder)
        meta = metadata(folder)
        if not entries or entries.keys() != resources.keys():
            raise ValueError("Dataset and split lists differ. Run the dataset index command")
        records.extend(entries.values())
        for key, item in entries.items():
            files = resources[key]
            if folder / item.relative not in files.values():
                raise ValueError("Missing listed resource")
            info = meta.get("cases", {}).get(key, {})
            if (
                info.get("has_seg")
                and "segs" not in files
                or info.get("has_kspace")
                and "kspace" not in files
            ):
                raise ValueError("Previously paired resource missing")
            tokens = key.split("_")
            scan = (
                info.get("modality")
                or meta.get("modality")
                or (tokens[1] if len(tokens) > 1 else "unknown")
            )
            if modality is None or scan == modality:
                path = files.get("imgs") or files["kspace"]
                cases.append(
                    Case(
                        item.subject,
                        item.split,
                        scan,
                        path,
                        "nifti" if "imgs" in files else "kspace",
                        files.get("segs"),
                        files.get("kspace"),
                        name,
                    )
                )
    assignments(records)
    return cases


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
            cases.append(
                Case(
                    subject,
                    row.split,
                    row.modality,
                    source,
                    row.format,
                    manifest_dataset=row.dataset,
                )
            )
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
    segmentation: Tensor | None = None
    kspace: Tensor | None = None

    def observe(self, op: Sampling) -> Tensor:
        if self.kspace is not None:
            return truncate(self.kspace, op)
        return op.degrade(self.images)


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


def load_volume(case: Case, central: int | None = None, *, use_cache: bool = True) -> Volume:
    """Keep the native in-plane grid. No resampling or independent HR scaling."""
    if central is not None and central < 1:
        raise ValueError("central slice count must be positive")
    path = case.path
    meta = {}
    spacing = (1.0, 1.0)
    raw = None
    if case.kspace_path is not None:
        raw, raw_start, raw_count = read_kspace(case.kspace_path, central)
    if use_cache and case.dataset:
        cached = cached_slices(case, central)
        if cached is not None:
            images, mask, grid = cached
            return Volume(images, tuple(grid["spacing_xy"]), grid, mask, raw)
    selection = None
    if case.format == "kspace":
        arr = rss(raw)[:, 0].numpy()
        info = kspace_info(path)
        spacing = tuple(info["spacing"] or (1.0, 1.0))
        meta["source_units"] = info["units"]
    elif case.format in {"nifti", "analyze"}:
        import nibabel as nib

        from .conversion import read_image

        image = read_image(path)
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
        count = image.shape[2] if len(image.shape) > 2 else 1
        start = max(0, (count - central) // 2) if central else 0
        selection = (count, start)
        if raw is not None:
            if (raw_count, *raw.shape[-2:]) != (count, image.shape[1], image.shape[0]):
                raise ValueError("K-space/image shape mismatch")
            # A paired magnitude preview supplies the grid only.
            arr = rss(raw)[:, 0].numpy()
        elif len(image.shape) == 2:
            arr = image.get_fdata(dtype=np.float32).T
        else:
            stop = start + central if central else count
            data = image.dataobj[:, :, start:stop]
            arr = np.asarray(data, dtype=np.float32).reshape(*data.shape[:3]).T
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
    if case.format == "kspace":
        count, start = raw_count, raw_start
    elif selection:
        count, start = selection
    elif central:
        arr = arr[start : start + central]
    mask = None
    if case.seg_path:
        from .conversion import read_image

        label = read_image(case.seg_path)
        if (
            len(label.shape) not in (2, 3)
            or (*label.shape, 1)[:3] != (w, h, count)
            or ("affine" in meta and not np.allclose(label.affine, meta["affine"], atol=0.001))
        ):
            raise ValueError("Segmentation grid mismatch")
        seg = (
            np.asarray(label.dataobj)[..., None]
            if len(label.shape) == 2
            else label.dataobj[:, :, start : start + len(arr)]
        )
        mask = torch.from_numpy(np.require(seg.T, dtype=np.float32, requirements=["C", "W"]))[:, None]
        if not torch.isfinite(mask).all():
            raise ValueError("Non-finite segmentation")
    # A single float32 NIfTI slice can already be contiguous but backed by read-only bytes.
    images = torch.from_numpy(np.require(arr, dtype=np.float32, requirements=["C", "W"]))[:, None]
    if not torch.isfinite(images).all():
        raise ValueError("Non-finite pixel values")
    meta.update(
        shape_shw=[count, h, w],
        spacing_xy=spacing,
        fov_xy=[w * spacing[0], h * spacing[1]],
        slice_start=start,
        slices=len(images),
        dataset=case.dataset,
        has_seg=mask is not None,
        source="complex_kspace" if raw is not None else "image",
    )
    return Volume(images, spacing, meta, mask, raw)


def audit(volume: Volume, op: Sampling) -> dict:
    """Numerical grid checks, independent of the visual protocol review."""
    sample = volume.images[len(volume.images) // 2, 0].double()
    if volume.kspace is not None:
        low = truncate(volume.kspace[len(volume.images) // 2 : len(volume.images) // 2 + 1], op)[
            0, 0
        ]
    else:
        low = op.degrade(sample)
    lifted = op.lift(low)
    report = dict(volume.metadata, lr_shape=list(low.shape), origin_xy=op.origin)
    if op.family != "M" and volume.kspace is None:
        error = (lifted - op.base(sample)).abs().max().item()
        report["lift_max_abs"] = error
    else:
        report["lift_max_abs"] = None
    return report
