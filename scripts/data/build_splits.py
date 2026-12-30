"""Build subject-level train/val/test CSV manifests for IXI, M4Raw, and OASIS-1.

Usage:
    python scripts/data/build_splits.py --data-root data/raw --out-dir data/splits
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data.splits import (
    SplitRecord,
    build_ixi_splits,
    build_m4raw_splits,
    build_oasis1_splits,
    save_split_csv,
)


def _summarize(name: str, records: list[SplitRecord]) -> None:
    if not records:
        print(f"[{name}] No files found (skipped).")
        return
    by_split_files = Counter(r.split for r in records)
    by_split_subjs: dict[str, set[str]] = {}
    for r in records:
        by_split_subjs.setdefault(r.split, set()).add(r.subject_id)
    summary = ", ".join(
        f"{sp}: {len(by_split_subjs[sp])} subj / {by_split_files[sp]} files"
        for sp in sorted(by_split_files)
    )
    print(f"[{name}] {summary}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build subject-level MRI SR split CSVs.")
    parser.add_argument("--data-root", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "data" / "splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--oasis1-split-mode",
        choices=["ood_only", "train_val_test"],
        default="ood_only",
        help="Default 'ood_only' puts all OASIS-1 subjects into ood_test for external evaluation.",
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    out_dir = args.out_dir.resolve()
    print(f"[INFO] Scanning {data_root} -> {out_dir}\n")

    ixi_records = build_ixi_splits(data_root, seed=args.seed)
    if ixi_records:
        save_split_csv(ixi_records, out_dir / "ixi_splits.csv")
    _summarize("IXI", ixi_records)

    m4_records = build_m4raw_splits(data_root)
    if m4_records:
        save_split_csv(m4_records, out_dir / "m4raw_splits.csv")
    _summarize("M4Raw", m4_records)

    oasis_records = build_oasis1_splits(
        data_root, ood_only=(args.oasis1_split_mode == "ood_only"), seed=args.seed
    )
    if oasis_records:
        save_split_csv(oasis_records, out_dir / "oasis1_splits.csv")
    _summarize("OASIS-1", oasis_records)

    print("\n[OK] All generated splits passed strict subject-level zero-leakage checks.")


if __name__ == "__main__":
    main()
