"""Calgary-Campinas (CC-359) downloader via CONP Portal + DataLad.

Official CONP Portal: https://portal.conp.ca/dataset?id=projects/calgary-campinas
License: CC BY-ND 4.0 (open access, ~90 GB total including 12/32-channel k-space).

Server prerequisites (recommended on Linux):
    pip install datalad
    sudo apt-get install git-annex   # or conda install -c conda-forge git-annex
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from .common import ensure_dir

CONP_DATASET_URL = "https://github.com/conpdatasets/conp-dataset.git"
CC_SUBPATH = "projects/calgary-campinas"


def download_cc359(
    out_dir: Path,
    *,
    mode: str = "sample",
    num_samples: int = 2,
) -> list[Path]:
    """Download Calgary-Campinas (CC-359) using DataLad."""
    if shutil.which("datalad") is None:
        print(
            "[INFO] 'datalad' is not installed in the current environment.\n"
            "       CC-359 (~90 GB) is best fetched on your Linux server via:\n"
            "         pip install datalad && conda install -c conda-forge git-annex\n"
            "         python scripts/download/run_download.py --datasets cc359 --mode full --out-dir /path/to/data"
        )
        return []

    root = ensure_dir(out_dir / "cc359")
    conp_dir = root / "conp-dataset"
    if not conp_dir.exists():
        print(f"\n=== CC-359: installing CONP dataset metadata into {conp_dir} ===")
        subprocess.run(
            ["datalad", "install", CONP_DATASET_URL, str(conp_dir)],
            check=True,
        )

    cc_dir = conp_dir / CC_SUBPATH
    subprocess.run(["datalad", "install", str(cc_dir)], check=True)

    if mode == "sample":
        # Fetch only the first N NIfTI / H5 files discovered in the directory tree
        candidates = sorted(
            [p for p in cc_dir.rglob("*") if p.suffix in (".gz", ".h5", ".nii")]
        )[:num_samples]
        if not candidates:
            print(f"[WARN] No candidate files found under {cc_dir}")
            return []
        print(f"\n=== CC-359: fetching {len(candidates)} sample file(s) via datalad get ===")
        subprocess.run(["datalad", "get", *[str(p) for p in candidates]], check=True)
        return candidates

    if mode == "full":
        print(f"\n=== CC-359: fetching full dataset (~90 GB) via datalad get ===")
        subprocess.run(["datalad", "get", "-r", str(cc_dir)], check=True)
        return [cc_dir]

    raise ValueError(f"Unknown mode: {mode}")
