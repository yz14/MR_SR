"""Unified CLI entrypoint for downloading open-access MRI in-plane SR datasets.

Examples:
    # 1) Local quick preview (1-2 samples per dataset, lightweight):
    python scripts/download/run_download.py --datasets ixi m4raw oasis1 --mode sample --num-samples 2

    # 2) Server full download (supports resume & HF_ENDPOINT mirror):
    python scripts/download/run_download.py --datasets ixi m4raw oasis1 cc359 --mode full --out-dir /data/MR_SR/raw
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running directly as `python scripts/download/run_download.py`
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.download.cc359 import download_cc359
from scripts.download.ixi import download_ixi
from scripts.download.m4raw import download_m4raw
from scripts.download.oasis1 import download_oasis1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download open-access MRI datasets for in-plane super-resolution."
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=["ixi", "m4raw", "oasis1", "cc359"],
        default=["ixi", "m4raw", "oasis1"],
        help="Datasets to download (default: ixi m4raw oasis1).",
    )
    parser.add_argument(
        "--mode",
        choices=["sample", "full"],
        default="sample",
        help="'sample' downloads 1-2 subjects locally; 'full' downloads the full dataset on server.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=2,
        help="Number of subjects/files to fetch in 'sample' mode (default: 2).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw",
        help="Root output directory for raw datasets (default: <repo>/data/raw).",
    )
    parser.add_argument(
        "--ixi-modalities",
        nargs="+",
        default=["T1", "T2"],
        choices=["T1", "T2", "PD"],
        help="IXI modalities to fetch (default: T1 T2; add PD for full benchmark).",
    )
    parser.add_argument(
        "--m4raw-backend",
        choices=["huggingface", "zenodo"],
        default="huggingface",
        help="M4Raw full-download backend (default: huggingface).",
    )
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help="Keep downloaded .tar/.tar.gz archives after extraction in 'full' mode.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Number of concurrent threads for Range chunked / HF downloads (default: 8).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir: Path = args.out_dir.resolve()
    print(f"[INFO] Mode={args.mode} | Datasets={args.datasets} | Workers={args.workers} | Output={out_dir}")

    summary: dict[str, list[Path]] = {}
    for ds in args.datasets:
        if ds == "ixi":
            summary[ds] = download_ixi(
                out_dir,
                mode=args.mode,
                num_samples=args.num_samples,
                modalities=tuple(args.ixi_modalities),
                keep_archive=args.keep_archive,
                workers=args.workers,
            )
        elif ds == "m4raw":
            summary[ds] = download_m4raw(
                out_dir,
                mode=args.mode,
                num_samples=args.num_samples,
                backend=args.m4raw_backend,
                workers=args.workers,
            )
        elif ds == "oasis1":
            summary[ds] = download_oasis1(
                out_dir,
                mode=args.mode,
                num_samples=min(args.num_samples, 1) if args.mode == "sample" else args.num_samples,
                keep_archive=args.keep_archive,
                workers=args.workers,
            )
        elif ds == "cc359":
            summary[ds] = download_cc359(
                out_dir,
                mode=args.mode,
                num_samples=args.num_samples,
            )

    print("\n================ Download Summary ================")
    for ds, items in summary.items():
        print(f"- {ds}: {len(items)} item(s)")
        for item in items[:6]:
            print(f"    {item}")
        if len(items) > 6:
            print(f"    ... (+{len(items) - 6} more)")


if __name__ == "__main__":
    main()
