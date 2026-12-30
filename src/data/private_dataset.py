"""PyTorch Dataset for private paired MR data (NIfTI or DICOM series + segmentation mask).

Reuses the exact same `degrade_magnitude_slice` operator from `src/data/degradation.py` so
public (IXI / OASIS-1) and private (pelvic_organs / liver_mr / mra_vessel) evaluations share
identical physics degradation and normalization contracts.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .degradation import DegradationConfig, degrade_magnitude_slice

try:
    import torch
    from torch.utils.data import Dataset as TorchDataset
except ImportError:
    torch = None

    class TorchDataset:  # type: ignore[no-redef]
        pass


@dataclass(frozen=True)
class PrivateSliceEntry:
    dataset: str
    split: str
    subject_id: str
    modality: str
    fmt: str  # "nifti" | "dicom_dir"
    image_path: Path
    seg_path: Path | None
    slice_idx: int


def _load_volume_3d(path: Path, fmt: str) -> np.ndarray:
    """Load a 3D volume as (H, W, D) float32 array from NIfTI or a DICOM series directory."""
    if fmt == "nifti":
        import nibabel as nib

        vol = np.squeeze(np.asarray(nib.load(str(path)).dataobj, dtype=np.float32))
        if vol.ndim == 2:
            vol = vol[:, :, None]
        return vol

    if fmt == "dicom_dir":
        try:
            import SimpleITK as sitk

            reader = sitk.ImageSeriesReader()
            names = reader.GetGDCMSeriesFileNames(str(path))
            if not names:
                names = sorted(str(p) for p in path.iterdir() if p.is_file())
            reader.SetFileNames(names)
            img = reader.Execute()
            arr_dhw = sitk.GetArrayFromImage(img).astype(np.float32)
            return np.transpose(arr_dhw, (1, 2, 0))
        except ImportError:
            pass

        import pydicom

        slices = []
        for p in sorted(path.iterdir()):
            if not p.is_file():
                continue
            try:
                ds = pydicom.dcmread(str(p), force=True)
                if not hasattr(ds, "pixel_array"):
                    continue
                ipp = getattr(ds, "ImagePositionPatient", None)
                z = float(ipp[2]) if ipp and len(ipp) >= 3 else float(getattr(ds, "InstanceNumber", 0))
                arr = ds.pixel_array.astype(np.float32)
                slope = float(getattr(ds, "RescaleSlope", 1.0))
                intercept = float(getattr(ds, "RescaleIntercept", 0.0))
                slices.append((z, arr * slope + intercept))
            except Exception:
                continue
        if not slices:
            raise RuntimeError(f"No readable DICOM slices found in {path}")
        slices.sort(key=lambda x: x[0])
        return np.stack([s[1] for s in slices], axis=-1)

    raise ValueError(f"Unsupported format: {fmt}")


def _load_seg_3d(seg_path: Path | None) -> np.ndarray | None:
    if seg_path is None or not seg_path.exists():
        return None
    import nibabel as nib

    vol = np.squeeze(np.asarray(nib.load(str(seg_path)).dataobj))
    if vol.ndim == 2:
        vol = vol[:, :, None]
    return vol.astype(np.int16)


def _get_num_slices_fast(path: Path, fmt: str) -> int:
    if fmt == "nifti":
        import nibabel as nib

        dims = [int(d) for d in nib.load(str(path)).shape if d > 1]
        return dims[2] if len(dims) >= 3 else 1
    if fmt == "dicom_dir":
        return sum(1 for p in path.iterdir() if p.is_file())
    raise ValueError(f"Unsupported format: {fmt}")


class PrivateMRPairedSRDataset(TorchDataset):
    """Unified 2D slice dataset for private paired MR (NIfTI / DICOM + optional segmentation mask)."""

    def __init__(
        self,
        split_csv: str | Path,
        *,
        split: str | tuple[str, ...] = ("train", "val", "test", "ood_test"),
        degradation: DegradationConfig | None = None,
        slice_margin_ratio: float = 0.1,
        max_slices_per_volume: int | None = None,
        require_seg_foreground: bool = False,
        return_torch: bool = True,
    ) -> None:
        self.degradation = degradation or DegradationConfig()
        self.return_torch = return_torch and (torch is not None)
        allowed_splits = {split} if isinstance(split, str) else set(split)

        self.entries: list[PrivateSliceEntry] = []
        with Path(split_csv).open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"] not in allowed_splits:
                    continue
                img_path = Path(row["filepath"])
                if not img_path.exists():
                    continue
                seg_raw = (row.get("seg_filepath") or "").strip()
                seg_path = Path(seg_raw) if seg_raw and Path(seg_raw).exists() else None

                if require_seg_foreground and seg_path is not None:
                    seg_vol = _load_seg_3d(seg_path)
                    indices = (
                        [z for z in range(seg_vol.shape[2]) if np.any(seg_vol[:, :, z] > 0)]
                        if seg_vol is not None
                        else []
                    )
                else:
                    n_slices = _get_num_slices_fast(img_path, row["format"])
                    margin = int(n_slices * slice_margin_ratio) if n_slices >= 10 else 0
                    start = margin
                    end = max(start + 1, n_slices - margin)
                    indices = list(range(start, end))

                if max_slices_per_volume is not None and len(indices) > max_slices_per_volume:
                    step = max(1, len(indices) // max_slices_per_volume)
                    indices = indices[::step][:max_slices_per_volume]

                for idx in indices:
                    self.entries.append(
                        PrivateSliceEntry(
                            dataset=row["dataset"],
                            split=row["split"],
                            subject_id=row["subject_id"],
                            modality=row["modality"],
                            fmt=row["format"],
                            image_path=img_path,
                            seg_path=seg_path,
                            slice_idx=idx,
                        )
                    )

        self._cache_key: Path | None = None
        self._cache_vol: np.ndarray | None = None
        self._cache_seg_key: Path | None = None
        self._cache_seg: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.entries)

    def _get_cached_vol(self, path: Path, fmt: str) -> np.ndarray:
        if self._cache_key != path or self._cache_vol is None:
            self._cache_vol = _load_volume_3d(path, fmt)
            self._cache_key = path
        return self._cache_vol

    def _get_cached_seg(self, seg_path: Path | None) -> np.ndarray | None:
        if seg_path is None:
            return None
        if self._cache_seg_key != seg_path or self._cache_seg is None:
            self._cache_seg = _load_seg_3d(seg_path)
            self._cache_seg_key = seg_path
        return self._cache_seg

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        vol = self._get_cached_vol(entry.image_path, entry.fmt)
        z = min(entry.slice_idx, vol.shape[2] - 1)
        hr_slice = vol[:, :, z]
        out = degrade_magnitude_slice(hr_slice, self.degradation)

        seg_vol = self._get_cached_seg(entry.seg_path)
        if seg_vol is not None and z < seg_vol.shape[2] and seg_vol.shape[:2] == hr_slice.shape:
            seg_slice = seg_vol[:, :, z]
        else:
            seg_slice = np.zeros_like(hr_slice, dtype=np.int16)

        def _wrap_float(arr: np.ndarray) -> Any:
            arr_chw = arr[None, :, :].astype(np.float32)
            return torch.from_numpy(arr_chw) if self.return_torch else arr_chw

        def _wrap_long(arr: np.ndarray) -> Any:
            arr_chw = arr[None, :, :].astype(np.int64)
            return torch.from_numpy(arr_chw) if self.return_torch else arr_chw

        return {
            "lr": _wrap_float(out["lr"]),
            "hr": _wrap_float(out["hr"]),
            "zero_filled": _wrap_float(out["zero_filled"]),
            "kspace_mask": _wrap_float(out["kspace_mask"]),
            "seg": _wrap_long(seg_slice),
            "dataset": entry.dataset,
            "split": entry.split,
            "subject_id": entry.subject_id,
            "modality": entry.modality,
            "slice_idx": z,
        }
