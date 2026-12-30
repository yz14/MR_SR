"""IXI Dataset downloader (T1w, T2w, PDw NIfTI + demographic table).

Official source: https://brain-development.org/ixi-dataset/
License: CC BY-SA 3.0 (no registration required).
"""

from __future__ import annotations

from pathlib import Path

from .common import (
    download_file,
    ensure_dir,
    extract_tar_archive,
    stream_extract_tar_samples,
)

IXI_BASE_URL = "https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI"

IXI_MODALITY_URLS = {
    "T1": f"{IXI_BASE_URL}/IXI-T1.tar",
    "T2": f"{IXI_BASE_URL}/IXI-T2.tar",
    "PD": f"{IXI_BASE_URL}/IXI-PD.tar",
}
IXI_DEMOGRAPHICS_URL = f"{IXI_BASE_URL}/IXI.xls"


def _ixi_subject_key(member_name: str) -> str | None:
    name = Path(member_name).name
    if not name.endswith(".nii.gz"):
        return None
    # Example: IXI002-Guys-0828-T1.nii.gz -> IXI002
    return name.split("-", 1)[0]


def download_ixi(
    out_dir: Path,
    *,
    mode: str = "sample",
    num_samples: int = 2,
    modalities: tuple[str, ...] = ("T1", "T2"),
    keep_archive: bool = False,
    workers: int = 8,
) -> list[Path]:
    """Download IXI dataset in 'sample' (streaming) or 'full' mode."""
    root = ensure_dir(out_dir / "ixi")
    downloaded: list[Path] = []

    # Always fetch lightweight demographics spreadsheet (~150 KB)
    demo_path = download_file(IXI_DEMOGRAPHICS_URL, root / "IXI.xls", workers=1)
    downloaded.append(demo_path)

    for mod in modalities:
        mod_upper = mod.upper()
        if mod_upper not in IXI_MODALITY_URLS:
            raise ValueError(f"Unsupported IXI modality: {mod}. Choose from {list(IXI_MODALITY_URLS)}")
        url = IXI_MODALITY_URLS[mod_upper]
        mod_dir = ensure_dir(root / mod_upper)

        if mode == "sample":
            print(f"\n=== IXI {mod_upper}: streaming first {num_samples} subject(s) ===")
            files = stream_extract_tar_samples(
                url,
                mod_dir,
                tar_mode="r|",
                max_groups=num_samples,
                group_key_fn=_ixi_subject_key,
                file_filter_fn=lambda n: n.endswith(".nii.gz"),
            )
            downloaded.extend(files)
        elif mode == "full":
            print(f"\n=== IXI {mod_upper}: downloading full archive (workers={workers}) ===")
            archive_path = download_file(url, root / f"IXI-{mod_upper}.tar", workers=workers)
            print(f"[EXTRACT] Extracting {archive_path.name} -> {mod_dir}")
            extract_tar_archive(archive_path, mod_dir)
            if not keep_archive:
                archive_path.unlink(missing_ok=True)
            downloaded.append(mod_dir)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    return downloaded
