"""Inspect downloaded MRI samples and export quick PNG slice previews.

Usage:
    python scripts/download/inspect_samples.py --data-dir data/raw --preview-dir data/previews
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def _normalize_slice(img2d: np.ndarray) -> np.ndarray:
    arr = np.asarray(img2d, dtype=np.float32)
    nonzero = arr[arr > 0]
    if nonzero.size > 0:
        lo, hi = np.percentile(nonzero, [0.5, 99.5])
    else:
        lo, hi = float(arr.min()), float(arr.max())
    if hi <= lo:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _save_preview(img2d: np.ndarray, title: str, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 5), dpi=150)
    plt.imshow(_normalize_slice(img2d), cmap="gray")
    plt.title(title, fontsize=9)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()


def inspect_nifti_or_analyze(path: Path, preview_dir: Path, tag: str) -> None:
    img = nib.load(str(path))
    data = np.asarray(img.dataobj)
    zooms = tuple(round(float(z), 3) for z in img.header.get_zooms()[:3])
    print(f"[{tag}] {path.name} | shape={data.shape} | dtype={data.dtype} | voxel_mm={zooms}")

    # Pick middle slice along the last spatial axis (squeeze 4th singleton dim if present)
    vol = np.squeeze(data)
    if vol.ndim == 3:
        mid = vol.shape[2] // 2
        slc = np.rot90(vol[:, :, mid])
    elif vol.ndim == 2:
        slc = vol
    else:
        return

    out_png = preview_dir / f"{tag}_{path.stem.replace('.nii', '')}.png"
    _save_preview(slc, f"{tag}: {path.name}\nshape={data.shape}, voxel={zooms} mm", out_png)


def inspect_m4raw_h5(path: Path, preview_dir: Path) -> None:
    try:
        import h5py
    except ImportError:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(
            f"[M4Raw] {path.name} ({size_mb:.2f} MB) | "
            "h5py not installed locally (run `pip install h5py` to inspect kspace/RSS arrays)"
        )
        return

    with h5py.File(path, "r") as f:
        kspace = f["kspace"]
        rss = f["reconstruction_rss"]
        print(
            f"[M4Raw] {path.name} | kspace={kspace.shape} ({kspace.dtype}) | "
            f"rss={rss.shape} ({rss.dtype})"
        )
        mid = rss.shape[0] // 2
        slc = rss[mid]
        k_log = np.log1p(np.abs(kspace[mid, 0]))

        out_png = preview_dir / f"m4raw_{path.stem}.png"
        out_png.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), dpi=150)
        axes[0].imshow(_normalize_slice(slc), cmap="gray")
        axes[0].set_title(f"RSS slice {mid}/{rss.shape[0]}")
        axes[0].axis("off")
        axes[1].imshow(_normalize_slice(k_log), cmap="magma")
        axes[1].set_title(f"Coil-0 log|k-space| {kspace.shape[2:]}")
        axes[1].axis("off")
        fig.suptitle(f"M4Raw: {path.name} | kspace={kspace.shape}", fontsize=10)
        plt.tight_layout()
        plt.savefig(out_png, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect downloaded MRI samples and save PNG previews.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--preview-dir", type=Path, default=REPO_ROOT / "data" / "previews")
    args = parser.parse_args()

    data_dir = args.data_dir.resolve()
    preview_dir = args.preview_dir.resolve()

    print(f"[INFO] Inspecting samples under {data_dir}\n")

    # 1. IXI (.nii.gz)
    for nii in sorted((data_dir / "ixi").rglob("*.nii.gz")) if (data_dir / "ixi").exists() else []:
        inspect_nifti_or_analyze(nii, preview_dir, tag="IXI")

    # 2. M4Raw (.h5)
    for h5 in sorted((data_dir / "m4raw").rglob("*.h5")) if (data_dir / "m4raw").exists() else []:
        inspect_m4raw_h5(h5, preview_dir)

    # 3. OASIS-1 (.img / .nii.gz)
    if (data_dir / "oasis1").exists():
        oasis_imgs = sorted((data_dir / "oasis1").rglob("*.img"))
        # Prefer the processed SUBJ_111 volume first if present
        subj_imgs = [p for p in oasis_imgs if "subj_111" in str(p).lower()]
        targets = (subj_imgs or oasis_imgs)[:3]
        for img_path in targets:
            inspect_nifti_or_analyze(img_path, preview_dir, tag="OASIS1")

    if preview_dir.exists():
        pngs = sorted(preview_dir.glob("*.png"))
        print(f"\n[DONE] Generated {len(pngs)} preview image(s) in {preview_dir}")


if __name__ == "__main__":
    main()
