"""Unified PyTorch Dataset for MRI in-plane super-resolution (IXI, M4Raw, OASIS-1)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .degradation import (
    DegradationConfig,
    degrade_complex_kspace,
    degrade_magnitude_slice,
)
from .splits import SplitRecord, load_split_csv

try:
    import torch
    from torch.utils.data import Dataset as TorchDataset
except ImportError:
    torch = None

    class TorchDataset:  # type: ignore[no-redef]
        pass


@dataclass(frozen=True)
class SliceEntry:
    record: SplitRecord
    abs_path: Path
    slice_idx: int


def _get_volume_num_slices(path: Path, fmt: str) -> int:
    if fmt == "h5":
        import h5py

        with h5py.File(path, "r") as f:
            return int(f["kspace"].shape[0])
    if fmt in ("nifti", "analyze"):
        import nibabel as nib

        img = nib.load(str(path))
        shape = [d for d in img.shape if d > 1]
        if len(shape) < 3:
            return 1
        return int(shape[2])
    raise ValueError(f"Unsupported format: {fmt}")


def _load_slice(path: Path, fmt: str, slice_idx: int) -> tuple[np.ndarray, np.ndarray | None]:
    """Return `(payload, optional_hr_rss)` for a single 2D slice."""
    if fmt == "h5":
        import h5py

        with h5py.File(path, "r") as f:
            kspace = np.asarray(f["kspace"][slice_idx], dtype=np.complex64)
            rss = (
                np.asarray(f["reconstruction_rss"][slice_idx], dtype=np.float32)
                if "reconstruction_rss" in f
                else None
            )
        return kspace, rss

    if fmt in ("nifti", "analyze"):
        import nibabel as nib

        img = nib.load(str(path))
        data = np.asarray(img.dataobj)
        vol = np.squeeze(data)
        if vol.ndim == 3:
            slc = np.asarray(vol[:, :, slice_idx], dtype=np.float32)
        elif vol.ndim == 2:
            slc = np.asarray(vol, dtype=np.float32)
        else:
            raise ValueError(f"Unexpected volume shape {data.shape} in {path}")
        return slc, None

    raise ValueError(f"Unsupported format: {fmt}")


class MRIInPlaneSRDataset(TorchDataset):
    """Unified 2D slice dataset for MRI in-plane super-resolution."""

    def __init__(
        self,
        split_csv: str | Path,
        data_root: str | Path,
        *,
        split: str | tuple[str, ...] = "train",
        modalities: tuple[str, ...] | None = None,
        degradation: DegradationConfig | None = None,
        slice_margin_ratio: float = 0.15,
        max_slices_per_volume: int | None = None,
        return_torch: bool = True,
    ) -> None:
        self.data_root = Path(data_root).resolve()
        self.degradation = degradation or DegradationConfig()
        self.return_torch = return_torch and (torch is not None)

        allowed_splits = {split} if isinstance(split, str) else set(split)
        allowed_mods = {m.upper() for m in modalities} if modalities else None

        records = load_split_csv(Path(split_csv))
        self.entries: list[SliceEntry] = []

        for rec in records:
            if rec.split not in allowed_splits:
                continue
            if allowed_mods is not None and rec.modality.upper() not in allowed_mods:
                continue
            abs_path = Path(rec.filepath)
            if not abs_path.is_absolute():
                abs_path = self.data_root / abs_path
            if not abs_path.exists():
                continue

            num_slices = _get_volume_num_slices(abs_path, rec.format)
            margin = int(num_slices * slice_margin_ratio) if num_slices >= 10 else 0
            start = margin
            end = max(start + 1, num_slices - margin)
            indices = list(range(start, end))

            if max_slices_per_volume is not None and len(indices) > max_slices_per_volume:
                step = max(1, len(indices) // max_slices_per_volume)
                indices = indices[::step][:max_slices_per_volume]

            for idx in indices:
                self.entries.append(SliceEntry(record=rec, abs_path=abs_path, slice_idx=idx))

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> dict[str, Any]:
        entry = self.entries[index]
        payload, hr_rss = _load_slice(entry.abs_path, entry.record.format, entry.slice_idx)

        if entry.record.format == "h5":
            out = degrade_complex_kspace(payload, self.degradation, hr_rss_slice=hr_rss)
        else:
            out = degrade_magnitude_slice(payload, self.degradation)

        def _wrap(arr: np.ndarray) -> Any:
            arr_chw = arr[None, :, :].astype(np.float32)
            return torch.from_numpy(arr_chw) if self.return_torch else arr_chw

        return {
            "lr": _wrap(out["lr"]),
            "hr": _wrap(out["hr"]),
            "zero_filled": _wrap(out["zero_filled"]),
            "kspace_mask": _wrap(out["kspace_mask"]),
            "dataset": entry.record.dataset,
            "split": entry.record.split,
            "subject_id": entry.record.subject_id,
            "modality": entry.record.modality,
            "slice_idx": entry.slice_idx,
        }
