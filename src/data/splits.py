"""Subject-level train/val/test split builders with zero-leakage guarantees.

Strictly splits by subject_id (never by 2D slice):
- IXI: groups by subject ID (e.g. IXI002), stratified by scanner site (Guys/HH/IOP).
- M4Raw V1.6: respects official disjoint subject cohorts (multicoil_train / multicoil_val / multicoil_test).
- OASIS-1: selects averaged SUBJ_111 volumes, including the .4dfp.img variant,
  defaulting all subjects to `ood_test` (external clinical evaluation) or optional train/val/test.
"""

from __future__ import annotations

import csv
import random
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

CSV_FIELDS = ["dataset", "split", "subject_id", "modality", "site", "format", "filepath"]
OASIS_AVERAGE_SUFFIXES = ("_sbj_111.img", "_sbj_111.4dfp.img")


@dataclass(frozen=True)
class SplitRecord:
    dataset: str
    split: str  # train | val | test | ood_test
    subject_id: str
    modality: str
    site: str
    format: str  # nifti | h5 | analyze
    filepath: str  # POSIX relative path to data_root (or absolute if outside)


def _rel_posix(path: Path, data_root: Path) -> str:
    try:
        return path.resolve().relative_to(data_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _assign_subject_splits(
    subject_ids: list[str],
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, str]:
    """Deterministically assign subject IDs to train/val/test without overlap."""
    ids = sorted(set(subject_ids))
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    if n == 0:
        return {}
    if n == 1:
        return {ids[0]: "train"}
    if n == 2:
        return {ids[0]: "train", ids[1]: "val"}

    r_train, r_val, _ = ratios
    n_train = max(1, int(round(n * r_train)))
    n_val = max(1, int(round(n * r_val)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    mapping: dict[str, str] = {}
    for i, sid in enumerate(ids):
        if i < n_train:
            mapping[sid] = "train"
        elif i < n_train + n_val:
            mapping[sid] = "val"
        else:
            mapping[sid] = "test"
    return mapping


def build_ixi_splits(
    data_root: Path,
    *,
    modalities: tuple[str, ...] = ("T1", "T2", "PD"),
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> list[SplitRecord]:
    """Scan `<data_root>/ixi/<MOD>/*.nii.gz` and split strictly by subject_id (stratified by site)."""
    ixi_dir = data_root / "ixi"
    if not ixi_dir.exists():
        return []

    pattern = re.compile(r"^(IXI\d+)-([A-Za-z]+)-\d+-([A-Za-z0-9]+)\.nii\.gz$")
    subject_site: dict[str, str] = {}
    discovered: list[tuple[str, str, str, Path]] = []

    for mod in modalities:
        mod_dir = ixi_dir / mod
        if not mod_dir.exists():
            continue
        for fpath in sorted(mod_dir.rglob("*.nii.gz")):
            if fpath.name.startswith("._"):
                continue
            m = pattern.match(fpath.name)
            if m:
                sid, site, file_mod = m.group(1), m.group(2), m.group(3)
            else:
                sid = fpath.name.split("-", 1)[0]
                site = "unknown"
                file_mod = mod
            subject_site.setdefault(sid, site)
            discovered.append((sid, file_mod, site, fpath))

    by_site: dict[str, list[str]] = defaultdict(list)
    for sid, site in subject_site.items():
        by_site[site].append(sid)

    subject_split: dict[str, str] = {}
    for site, sids in sorted(by_site.items()):
        if len(sids) < 3 and len(by_site) > 1:
            subject_split = _assign_subject_splits(list(subject_site.keys()), ratios=ratios, seed=seed)
            break
        subject_split.update(_assign_subject_splits(sids, ratios=ratios, seed=seed))

    records = [
        SplitRecord(
            dataset="ixi",
            split=subject_split[sid],
            subject_id=sid,
            modality=file_mod,
            site=site,
            format="nifti",
            filepath=_rel_posix(fpath, data_root),
        )
        for sid, file_mod, site, fpath in discovered
    ]
    verify_no_subject_leakage(records)
    return records


def build_m4raw_splits(data_root: Path) -> list[SplitRecord]:
    """Scan `<data_root>/m4raw/multicoil_{train,val,test}/*.h5` respecting official subject splits."""
    m4_dir = data_root / "m4raw"
    if not m4_dir.exists():
        return []

    split_map = {
        "multicoil_train": "train",
        "multicoil_val": "val",
        "multicoil_test": "test",
    }
    fname_re = re.compile(r"^(\d+)_([A-Za-z0-9]+?)(\d{2})\.h5$")
    records: list[SplitRecord] = []

    for folder, split_name in split_map.items():
        sub_dir = m4_dir / folder
        if not sub_dir.exists():
            continue
        for fpath in sorted(sub_dir.rglob("*.h5")):
            if fpath.name.startswith("._"):
                continue
            m = fname_re.match(fpath.name)
            if m:
                sid, modality = m.group(1), m.group(2)
            else:
                parts = fpath.stem.split("_", 1)
                sid = parts[0]
                modality = parts[1] if len(parts) > 1 else "unknown"
            records.append(
                SplitRecord(
                    dataset="m4raw",
                    split=split_name,
                    subject_id=sid,
                    modality=modality,
                    site="0.3T_M4Raw",
                    format="h5",
                    filepath=_rel_posix(fpath, data_root),
                )
            )

    verify_no_subject_leakage(records)
    return records


def build_oasis1_splits(
    data_root: Path,
    *,
    ood_only: bool = True,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> list[SplitRecord]:
    """Scan both filename variants of the native-grid SUBJ_111 averages."""
    oasis_dir = data_root / "oasis1"
    if not oasis_dir.exists():
        return []

    subj_files: list[tuple[str, Path]] = []
    for fpath in sorted(oasis_dir.rglob("*.img")):
        lower = fpath.as_posix().lower()
        if (
            "/processed/mprage/subj_111/" not in lower
            or not lower.endswith(OASIS_AVERAGE_SUFFIXES)
            or fpath.name.startswith("._")
        ):
            continue
        m = re.search(r"(OAS1_\d+)", fpath.name)
        sid = m.group(1) if m else fpath.stem
        subj_files.append((sid, fpath))

    if ood_only:
        subject_split = {sid: "ood_test" for sid, _ in subj_files}
    else:
        subject_split = _assign_subject_splits([sid for sid, _ in subj_files], ratios=ratios, seed=seed)

    records = [
        SplitRecord(
            dataset="oasis1",
            split=subject_split[sid],
            subject_id=sid,
            modality="T1",
            site="WUSTL_1.5T",
            format="analyze",
            filepath=_rel_posix(fpath, data_root),
        )
        for sid, fpath in subj_files
    ]
    verify_no_subject_leakage(records)
    return records


def verify_no_subject_leakage(records: Iterable[SplitRecord]) -> None:
    """Assert that within each dataset, no subject_id appears in more than one split."""
    by_ds_split: dict[tuple[str, str], set[str]] = defaultdict(set)
    datasets: set[str] = set()
    for r in records:
        datasets.add(r.dataset)
        by_ds_split[(r.dataset, r.split)].add(r.subject_id)

    for ds in datasets:
        splits = [sp for (d, sp) in by_ds_split if d == ds]
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                s1, s2 = splits[i], splits[j]
                overlap = by_ds_split[(ds, s1)] & by_ds_split[(ds, s2)]
                if overlap:
                    raise AssertionError(
                        f"Subject-level leakage detected in {ds} between {s1} and {s2}: {sorted(overlap)[:5]}"
                    )


def save_split_csv(records: list[SplitRecord], out_csv: Path) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))
    return out_csv


def load_split_csv(csv_path: Path) -> list[SplitRecord]:
    records: list[SplitRecord] = []
    with csv_path.open("r", newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            # Private manifests may carry additional audit and segmentation fields.
            records.append(SplitRecord(**{key: row[key].strip() for key in CSV_FIELDS}))
    return records
