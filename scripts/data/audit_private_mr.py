"""Audit private clinical MR datasets (in-plane spacing, slice thickness, matrix, modality)
and generate subject-level train/val/test (or ood_test) CSV manifests.

Usage:
    python scripts/data/audit_private_mr.py --meddata-root F:\MedData --tasks pelvic_organs liver_mr mra_vessel
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.private_adapter import (
    AUDIT_CSV_FIELDS,
    PRIVATE_CSV_FIELDS,
    build_private_splits,
    discover_private_task,
    inspect_case_geometry,
    save_rows_csv,
)


def _fmt_pcts(values: list[float]) -> str:
    if not values:
        return "-"
    arr = np.asarray(values, dtype=np.float64)
    p10, p50, p90 = np.percentile(arr, [10, 50, 90])
    return f"min={arr.min():.2f} | p10={p10:.2f} | med={p50:.2f} | p90={p90:.2f} | max={arr.max():.2f}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit private paired MR datasets (NIfTI/DICOM + seg) and build subject-level splits."
    )
    parser.add_argument(
        "--meddata-root",
        type=Path,
        required=True,
        help="Root directory of nas_pull downloads (e.g., F:\\MedData).",
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["pelvic_organs", "liver_mr", "mra_vessel"],
        help="Task subdirectories under --meddata-root to audit.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "splits",
        help="Output directory for audit CSV and subject-level split CSVs.",
    )
    parser.add_argument(
        "--split-mode",
        choices=["train_val_test", "ood_only"],
        default="train_val_test",
        help="Use 'ood_only' if treating private data purely as external clinical test sets.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    med_root = args.meddata_root.resolve()
    out_dir = args.out_dir.resolve()
    all_audit_rows: list[dict[str, object]] = []

    print(f"[INFO] Auditing private MR tasks under {med_root}\n")

    for task in args.tasks:
        task_dir = med_root / task
        if not task_dir.exists():
            print(f"[SKIP] {task}: directory not found ({task_dir})")
            continue

        cases = discover_private_task(task_dir, task_name=task)
        if not cases:
            print(f"[WARN] {task}: 0 paired/image cases found under {task_dir}")
            continue

        geos = [inspect_case_geometry(c) for c in cases]

        fmt_cnt = Counter(c.fmt for c in cases)
        mod_cnt = Counter((g.dicom_modality or "MR") for g in geos)
        paired_cnt = sum(1 for c in cases if c.seg_path is not None)
        sr_ready_cnt = sum(1 for g in geos if g.inplane_sr_ready)
        inplanes = [g.inplane_mm for g in geos if g.inplane_mm is not None]
        dzs = [g.dz_mm for g in geos if g.dz_mm is not None]
        shapes = Counter((g.nx, g.ny) for g in geos if g.nx and g.ny)
        top_shapes = ", ".join(f"{w}x{h}({n})" for (w, h), n in shapes.most_common(4))

        print(f"=== {task} ===")
        print(f"  Cases      : {len(cases)} total | paired_seg={paired_cnt} | formats={dict(fmt_cnt)}")
        print(f"  Modalities : {dict(mod_cnt)} | inplane_SR_ready={sr_ready_cnt}/{len(cases)}")
        print(f"  Top Matrix : {top_shapes or '-'}")
        print(f"  In-plane mm: {_fmt_pcts(inplanes)}")
        print(f"  Slice dz mm: {_fmt_pcts(dzs)}")

        non_mr = [c.case_key for c, g in zip(cases, geos) if g.dicom_modality and g.dicom_modality.upper() != "MR"]
        if non_mr:
            print(f"  [WARN] Found {len(non_mr)} non-MR case(s), auto-excluded from MR splits: {non_mr[:5]}")

        for c, g in zip(cases, geos):
            all_audit_rows.append(
                {
                    "task": task,
                    "subject_id": c.subject_id,
                    "case_key": c.case_key,
                    "format": c.fmt,
                    "dicom_modality": g.dicom_modality,
                    "series_desc": g.series_desc,
                    "nx": g.nx,
                    "ny": g.ny,
                    "nz": g.nz,
                    "dx_mm": g.dx_mm,
                    "dy_mm": g.dy_mm,
                    "dz_mm": g.dz_mm,
                    "inplane_mm": g.inplane_mm,
                    "anisotropy_ratio": g.anisotropy_ratio,
                    "inplane_sr_ready": g.inplane_sr_ready,
                    "filepath": c.image_path.resolve().as_posix(),
                    "seg_filepath": c.seg_path.resolve().as_posix() if c.seg_path else "",
                    "note": g.note,
                }
            )

        split_rows = build_private_splits(
            cases,
            geos,
            ood_only=(args.split_mode == "ood_only"),
            seed=args.seed,
            only_mr=True,
        )
        split_csv = save_rows_csv(split_rows, PRIVATE_CSV_FIELDS, out_dir / f"private_{task}_splits.csv")
        by_sp = Counter(r["split"] for r in split_rows)
        print(f"  Splits CSV : {split_csv.name} ({dict(by_sp)})\n")

    if all_audit_rows:
        audit_csv = save_rows_csv(all_audit_rows, AUDIT_CSV_FIELDS, out_dir / "private_audit_report.csv")
        print(f"[DONE] Saved detailed geometry audit to {audit_csv}")


if __name__ == "__main__":
    main()
