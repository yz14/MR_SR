"""End-to-end visual & tensor check for private paired MR datasets (with segmentation overlay).

Usage:
    python scripts/data/verify_private_pipeline.py --splits-dir data/splits --tasks pelvic_organs liver_mr mra_vessel --scale 4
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

from src.data.degradation import DegradationConfig
from src.data.private_dataset import PrivateMRPairedSRDataset


def _to_2d(x) -> np.ndarray:
    arr = x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)
    return np.squeeze(arr)


def verify_task(task: str, csv_path: Path, preview_dir: Path, scale: int) -> None:
    if not csv_path.exists():
        print(f"[SKIP] {task}: {csv_path} not found")
        return

    modes = [
        ("kspace_2d", DegradationConfig(mode="kspace_2d", scale=scale)),
        ("kspace_1d", DegradationConfig(mode="kspace_1d", scale=scale)),
        ("bicubic", DegradationConfig(mode="bicubic", scale=scale)),
    ]

    picked = {}
    for label, cfg in modes:
        ds = PrivateMRPairedSRDataset(
            csv_path,
            degradation=cfg,
            max_slices_per_volume=3,
            require_seg_foreground=False,
        )
        if len(ds) == 0:
            print(f"[WARN] {task} ({label}): 0 slices loaded")
            return
        item = ds[len(ds) // 2]
        picked[label] = item
        seg_fg = int((_to_2d(item["seg"]) > 0).sum())
        print(
            f"[OK] {task:<14} | {label:<9} | slices={len(ds):<5} | "
            f"lr={tuple(item['lr'].shape)} | hr={tuple(item['hr'].shape)} | "
            f"seg_fg_px={seg_fg:<6} | subj={item['subject_id']}"
        )

    hr = _to_2d(picked["kspace_2d"]["hr"])
    seg = _to_2d(picked["kspace_2d"]["seg"])
    zf2d = _to_2d(picked["kspace_2d"]["zero_filled"])
    zf1d = _to_2d(picked["kspace_1d"]["zero_filled"])
    bic = _to_2d(picked["bicubic"]["zero_filled"])

    preview_dir.mkdir(parents=True, exist_ok=True)
    out_png = preview_dir / f"private_{task}_x{scale}.png"
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), dpi=150)

    axes[0].imshow(hr, cmap="gray", vmin=0.0, vmax=1.0)
    if np.any(seg > 0):
        axes[0].contour(seg > 0, colors="red", linewidths=0.8)
        axes[0].set_title("HR + Seg Contour")
    else:
        axes[0].set_title("HR Ground Truth")
    axes[0].axis("off")

    for ax, img, title in [
        (axes[1], zf2d, f"2D k-space x{scale} ZF"),
        (axes[2], zf1d, f"1D PE k-space x{scale} ZF"),
        (axes[3], bic, f"Bicubic x{scale} Up"),
    ]:
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    meta = picked["kspace_2d"]
    fig.suptitle(
        f"Private {task} | {meta['subject_id']} (slice {meta['slice_idx']}) | x{scale} Check",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"    -> Saved visual check: {out_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify private MR paired splits & K-space degradations.")
    parser.add_argument("--splits-dir", type=Path, default=REPO_ROOT / "data" / "splits")
    parser.add_argument("--preview-dir", type=Path, default=REPO_ROOT / "data" / "previews")
    parser.add_argument("--tasks", nargs="+", default=["pelvic_organs", "liver_mr", "mra_vessel"])
    parser.add_argument("--scale", type=int, default=4, choices=[2, 4, 8])
    args = parser.parse_args()

    for task in args.tasks:
        verify_task(
            task,
            args.splits_dir.resolve() / f"private_{task}_splits.csv",
            args.preview_dir.resolve(),
            scale=args.scale,
        )


if __name__ == "__main__":
    main()
