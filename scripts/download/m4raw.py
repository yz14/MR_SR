"""M4Raw V1.6 downloader (0.3T multi-coil brain MRI k-space, fastMRI-compatible H5).

Official sources:
- Hugging Face (unarchived per-file mirror, v1.6.0): https://huggingface.co/datasets/mylyu/M4Raw_brain
- Zenodo Record 8056074 (full ZIP archives): https://zenodo.org/records/8056074
License: CC BY 4.0 (no registration required).

Tip for servers in mainland China:
    export HF_ENDPOINT=https://hf-mirror.com
"""

from __future__ import annotations

import os
from pathlib import Path

import requests

from .common import download_file, ensure_dir, get_hf_base_url

HF_REPO_ID = "mylyu/M4Raw_brain"
HF_REVISION = "v1.6.0"
ZENODO_RECORD_ID = "8056074"

# Verified small per-file H5 samples (~12-13 MB each) for quick local verification
DEFAULT_SAMPLE_FILES = [
    "multicoil_train/2022061003_T201.h5",
    "multicoil_train/2022061003_FLAIR01.h5",
    "multicoil_train/2022061005_T102.h5",
    "multicoil_val/2022061302_FLAIR01.h5",
]


def _hf_resolve_url(filename: str) -> str:
    base = get_hf_base_url()
    return f"{base}/datasets/{HF_REPO_ID}/resolve/{HF_REVISION}/{filename}"


def download_m4raw(
    out_dir: Path,
    *,
    mode: str = "sample",
    num_samples: int = 2,
    backend: str = "huggingface",
    splits: tuple[str, ...] = ("multicoil_train", "multicoil_val", "multicoil_test"),
    workers: int = 8,
) -> list[Path]:
    """Download M4Raw V1.6 in 'sample' (per-file H5) or 'full' mode.

    Args:
        backend: 'huggingface' (supports selective splits & HF_ENDPOINT mirror)
                 or 'zenodo' (downloads official ZIP archives from Zenodo record 8056074).
    """
    root = ensure_dir(out_dir / "m4raw")
    downloaded: list[Path] = []

    if mode == "sample":
        targets = DEFAULT_SAMPLE_FILES[: max(1, min(num_samples, len(DEFAULT_SAMPLE_FILES)))]
        print(f"\n=== M4Raw V1.6: downloading {len(targets)} sample H5 file(s) from Hugging Face ===")
        for rel_path in targets:
            dest = root / rel_path
            url = _hf_resolve_url(rel_path)
            downloaded.append(download_file(url, dest, workers=1))
        return downloaded

    if mode != "full":
        raise ValueError(f"Unknown mode: {mode}")

    if backend == "huggingface":
        from huggingface_hub import snapshot_download

        allow_patterns = [f"{s}/**" for s in splits] + ["metadata/**", "README.md"]
        print(f"\n=== M4Raw V1.6: full snapshot download via huggingface_hub ({splits}, workers={workers}) ===")
        local_dir = snapshot_download(
            repo_id=HF_REPO_ID,
            repo_type="dataset",
            revision=HF_REVISION,
            local_dir=str(root),
            allow_patterns=allow_patterns,
            max_workers=workers,
            endpoint=os.environ.get("HF_ENDPOINT"),
        )
        downloaded.append(Path(local_dir))
    elif backend == "zenodo":
        print(f"\n=== M4Raw V1.6: fetching Zenodo record {ZENODO_RECORD_ID} file list (workers={workers}) ===")
        api_url = f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}"
        resp = requests.get(api_url, timeout=30)
        resp.raise_for_status()
        files = resp.json().get("files", [])
        for item in files:
            fname = item["key"]
            file_url = item["links"]["self"]
            checksum = item.get("checksum", "")
            md5 = checksum.split(":", 1)[1] if checksum.startswith("md5:") else None
            downloaded.append(download_file(file_url, root / fname, expected_md5=md5, workers=workers))
    else:
        raise ValueError(f"Unsupported backend: {backend}. Use 'huggingface' or 'zenodo'.")

    return downloaded
