"""End-to-end verification of splits, K-space degradations, and Dataset on local samples.

Generates side-by-side PNG comparisons (HR vs 2D k-space Zero-filled vs 1D PE Zero-filled vs Bicubic)
under `data/previews/degradation_*.png` so you can visually verify Gibbs ringing and alignment.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import MRIInPlaneSRDataset
from src.data.degradation import DegradationConfig


def _to_2d_np(tensor_or_arr) -> np.ndarray:
    if hasattr(tensor_or_arr, "detach"):
        arr = tensor_or_arr.detach().cpu().numpy()
    else:
        arr = np.asarray(tensor_or_arr)
    return np.squeeze(arr)


def verify_one_dataset(
    name: str,
    csv_path: Path,
    data_root: Path,
    preview_dir: Path,
    scale: int,
) -> None:
    if not csv_path.exists():
        print(f"[SKIP] {name}: {csv_path} not found")
        return

    modes = [
        ("kspace_2d", DegradationConfig(mode="kspace_2d", scale=scale)),
        ("kspace_1d", DegradationConfig(mode="kspace_1d", scale=scale)),
        ("bicubic", DegradationConfig(mode="bicubic", scale=scale)),
    ]

    samples_by_mode = {}
    for label, cfg in modes:
        ds = MRIInPlaneSRDataset(
            csv_path,
            data_root,
            split=("train", "val", "test", "ood_test"),
            degradation=cfg,
            max_slices_per_volume=3,
        )
        if len(ds) == 0:
            print(f"[WARN] {name} ({label}): 0 slices loaded")
            return
        mid_item = ds[len(ds) // 2]
        samples_by_mode[label] = mid_item
        print(
            f"[OK] {name:<7} | {label:<9} | slices={len(ds):<4} | "
            f"lr={tuple(mid_item['lr'].shape)} | hr={tuple(mid_item['hr'].shape)} | "
            f"zf={tuple(mid_item['zero_filled'].shape)} | subj={mid_item['subject_id']} ({mid_item['modality']})"
        )

    hr = _to_2d_np(samples_by_mode["kspace_2d"]["hr"])
    zf_2d = _to_2d_np(samples_by_mode["kspace_2d"]["zero_filled"])
    zf_1d = _to_2d_np(samples_by_mode["kspace_1d"]["zero_filled"])
    bic = _to_2d_np(samples_by_mode["bicubic"]["zero_filled"])

    preview_dir.mkdir(parents=True, exist_ok=True)
    out_png = preview_dir / f"degradation_{name.lower()}_x{scale}.png"
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), dpi=150)
    panels = [
        (hr, "HR Ground Truth"),
        (zf_2d, f"2D k-space x{scale} ZF"),
        (zf_1d, f"1D PE k-space x{scale} ZF"),
        (bic, f"Bicubic x{scale} Up"),
    ]
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    meta = samples_by_mode["kspace_2d"]
    fig.suptitle(
        f"{name} | {meta['subject_id']} ({meta['modality']}, slice {meta['slice_idx']}) | x{scale} Degradation Check",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"    -> Saved visual check: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify MRI SR splits, degradations, and Dataset.")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "data" / "splits")
    parser.add_argument("--preview-dir", type=Path, default=REPO_ROOT / "data" / "previews")
    parser.add_argument("--scale", type=int, default=4, choices=[2, 4, 8])
    args = parser.parse_args()

    for name, fname in [
        ("IXI", "ixi_splits.csv"),
        ("M4Raw", "m4raw_splits.csv"),
        ("OASIS1", "oasis1_splits.csv"),
    ]:
        verify_one_dataset(
            name,
            args.splits_dir.resolve() / fname,
            args.data_root.resolve(),
            args.preview_dir.resolve(),
            scale=args.scale,
        )


if __name__ == "__main__":
    main()
