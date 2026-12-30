"""OASIS-1 Cross-Sectional Brain MRI downloader.

Official source: https://sites.wustl.edu/oasisbrains/home/oasis-1/
Direct HTTP archives: https://download.nrg.wustl.edu/data/oasis_cross-sectional_disc{1..12}.tar.gz
No registration required for direct disc downloads.
"""

from __future__ import annotations

from pathlib import Path

from .common import (
    download_file,
    ensure_dir,
    extract_tar_archive,
    stream_extract_tar_samples,
)

OASIS1_BASE_URL = "https://download.nrg.wustl.edu/data"
OASIS1_TOTAL_DISCS = 12


def _oasis1_subject_key(member_name: str) -> str | None:
    # Archive entries look like: disc1/OAS1_0001_MR1/RAW/...
    parts = Path(member_name).parts
    for part in parts:
        if part.startswith("OAS1_"):
            return part
    return None


def _oasis1_sample_filter(member_name: str) -> bool:
    """In sample mode, only keep the core PROCESSED/MPRAGE/SUBJ_111 or RAW T1 files to stay lightweight."""
    lower = member_name.lower()
    if lower.endswith((".img", ".hdr", ".nii", ".nii.gz", ".txt")):
        return "/processed/mprage/subj_111/" in lower or "/raw/" in lower
    return False


def download_oasis1(
    out_dir: Path,
    *,
    mode: str = "sample",
    num_samples: int = 1,
    discs: tuple[int, ...] | None = None,
    keep_archive: bool = False,
    workers: int = 8,
) -> list[Path]:
    """Download OASIS-1 in 'sample' (streaming disc1) or 'full' (disc1..disc12) mode."""
    root = ensure_dir(out_dir / "oasis1")
    downloaded: list[Path] = []

    if mode == "sample":
        url = f"{OASIS1_BASE_URL}/oasis_cross-sectional_disc1.tar.gz"
        print(f"\n=== OASIS-1: streaming first {num_samples} subject(s) from disc1 ===")
        files = stream_extract_tar_samples(
            url,
            root,
            tar_mode="r|gz",
            max_groups=num_samples,
            group_key_fn=_oasis1_subject_key,
            file_filter_fn=_oasis1_sample_filter,
        )
        downloaded.extend(files)
        return downloaded

    if mode != "full":
        raise ValueError(f"Unknown mode: {mode}")

    target_discs = discs if discs is not None else tuple(range(1, OASIS1_TOTAL_DISCS + 1))
    for disc_idx in target_discs:
        fname = f"oasis_cross-sectional_disc{disc_idx}.tar.gz"
        url = f"{OASIS1_BASE_URL}/{fname}"
        print(f"\n=== OASIS-1: downloading {fname} (workers={workers}) ===")
        archive_path = download_file(url, root / fname, workers=workers)
        print(f"[EXTRACT] Extracting {fname} -> {root}")
        extract_tar_archive(archive_path, root)
        if not keep_archive:
            archive_path.unlink(missing_ok=True)
        downloaded.append(root / f"disc{disc_idx}")

    return downloaded
