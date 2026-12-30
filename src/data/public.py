"""Plan one public dataset from extracted downloads, then use the standard CSV importer."""

from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from .catalog import assignments, dataset_path, metadata, read_lists
from .ingest import import_csv
from .splits import (
    SplitRecord,
    build_ixi_splits,
    build_m4raw_splits,
    build_oasis1_splits,
    save_split_csv,
    verify_no_subject_leakage,
)
from .volumes import read_datasets

NAMES = {"ixi": "IXI", "m4raw": "M4Raw", "oasis1": "OASIS-1"}
LAYOUTS = {
    "ixi": "{T1,T2,PD}/**/*.nii.gz",
    "m4raw": "multicoil_{train,val,test}/**/*.h5",
    "oasis1": "**/PROCESSED/MPRAGE/SUBJ_111/*_sbj_111[.4dfp].img (+ matching .hdr)",
}


@dataclass
class Plan:
    key: str
    records: list[SplitRecord]
    summary: dict

    @property
    def name(self) -> str:
        return NAMES[self.key]


def _scan(key: str, raw: Path, seed: int, oasis_mode: str) -> list[SplitRecord]:
    if key == "ixi":
        records = build_ixi_splits(raw, seed=seed)
    elif key == "m4raw":
        records = build_m4raw_splits(raw)
    elif key == "oasis1":
        records = build_oasis1_splits(raw, seed=seed, ood_only=oasis_mode == "ood_only")
    else:
        raise ValueError(f"Unknown dataset: {key}")
    if not records:
        raise ValueError(
            f"No usable files under {raw / key}. Expected {LAYOUTS[key]}. "
            "Check the download location and extract any remaining archives first."
        )
    return records


def _preserve_splits(key: str, folder: Path, records: list[SplitRecord], oasis_mode: str) -> int:
    """Pin established patients when the pool grows. Never override the official M4Raw split."""
    existing = read_lists(folder)
    fixed = assignments(existing.values())
    if not fixed:
        return 0
    if key == "oasis1":
        sources = {v.get("source_split") for v in metadata(folder).get("cases", {}).values()}
        if (
            oasis_mode == "ood_only" and (set(fixed.values()) != {"test"} or sources - {"ood_test"})
        ) or (oasis_mode != "ood_only" and "ood_test" in sources):
            raise ValueError("OASIS-1 split mode changed. Use a separate --datasets-root.")
    pinned = set()
    for index, row in enumerate(records):
        prior = fixed.get(row.subject_id)
        if prior is None or prior == ("test" if row.split == "ood_test" else row.split):
            continue
        if key == "m4raw":
            raise ValueError("Official M4Raw split conflicts with the existing dataset.")
        records[index] = replace(row, split=prior)
        pinned.add(row.subject_id)
    return len(pinned)


def plan_dataset(
    key: str, raw: Path, root: Path, *, seed: int = 42, oasis_mode: str = "ood_only"
) -> Plan:
    """Read only filenames, existing lists and minimal metadata. Do not open any pixels."""
    name = NAMES[key]
    folder = dataset_path(root, name)
    records = _scan(key, raw, seed, oasis_mode)
    pinned = _preserve_splits(key, folder, records, oasis_mode)
    verify_no_subject_leakage(records)
    warnings = []
    by_split = Counter(r.split for r in records)
    modalities = Counter(r.modality for r in records)
    if key == "ixi":
        missing = sorted({"T1", "T2", "PD"} - modalities.keys())
        if missing:
            warnings.append(f"No IXI files for {', '.join(missing)}")
    if key == "m4raw":
        missing = sorted({"train", "val", "test"} - by_split.keys())
        if missing:
            warnings.append(f"No M4Raw files for {', '.join(missing)}. Check for unextracted ZIPs.")
    if key == "oasis1":
        absent = sum(not (raw / r.filepath).with_suffix(".hdr").is_file() for r in records)
        if absent:
            raise ValueError(f"OASIS-1 has {absent} selected .img files without a .hdr companion.")
    if pinned:
        warnings.append(
            f"Kept prior assignments for {pinned} subjects differing from a fresh split."
        )
    summary = dict(
        dataset=name,
        sequences=len(records),
        subjects=len({r.subject_id for r in records}),
        subjects_by_split={
            s: len({r.subject_id for r in records if r.split == s}) for s in sorted(by_split)
        },
        sequences_by_split=by_split,
        modalities=modalities,
        source_bytes=sum((raw / r.filepath).stat().st_size for r in records),
        warnings=warnings,
    )
    return Plan(key, records, summary)


def import_plan(plan: Plan, raw: Path, root: Path, reports: Path, workers: int) -> dict:
    """Keep the exact input rows next to the report, independent of legacy manifests."""
    manifest = reports / f"{plan.key}_splits.csv"
    save_split_csv(plan.records, manifest)
    result = import_csv(manifest, raw, root, plan.name, workers=workers)
    if not result["issues"]:
        cases = read_datasets(root, [plan.name])
        result["verified_sequences"] = len(cases)
        result["verified_subjects"] = len({case.subject for case in cases})
    return result
