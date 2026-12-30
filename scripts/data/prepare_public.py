"""Prepare extracted public MRI downloads for the project's datasets/ reader."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.public import NAMES, import_plan, plan_dataset
from src.data.volumes import read_datasets
from src.paths import local_path

PROJECT = Path(__file__).resolve().parents[2]


def _parser(only):
    parser = argparse.ArgumentParser(description=__doc__)
    if not only:
        parser.add_argument("--datasets", nargs="+", choices=NAMES, default=list(NAMES))
    parser.add_argument(
        "--data-root",
        type=Path,
        default=PROJECT / "data/raw",
        help="parent of ixi/, m4raw/ and oasis1/",
    )
    parser.add_argument("--datasets-root", type=Path, default=PROJECT / "datasets")
    parser.add_argument("--report-root", type=Path, default=PROJECT / "runs/organize")
    parser.add_argument("--workers", type=int, default=2, help="parallel files within one dataset")
    parser.add_argument(
        "--dry-run",
        "--check",
        action="store_true",
        help="scan and summarize only, without writing any outputs",
    )
    if only != "m4raw":
        parser.add_argument("--seed", type=int, default=42, help="subject split seed (default 42)")
    if only in (None, "oasis1"):
        parser.add_argument(
            "--oasis1-split-mode",
            choices=("ood_only", "train_val_test"),
            default="ood_only",
            help="default: reserve OASIS-1 for external testing",
        )
    return parser


def _describe(plan):
    stats = plan.summary
    print(
        f"[{plan.name}] {stats['subjects']} subjects, {stats['sequences']} sequences, "
        f"{stats['source_bytes'] / (1024**3):.2f} GiB source files"
    )
    for key in ("subjects_by_split", "sequences_by_split", "modalities"):
        print(f"  {key} = {dict(stats[key])}")
    for message in stats["warnings"]:
        print(f"  WARNING: {message}")


def main(argv=None, *, only=None):
    parser = _parser(only)
    args = parser.parse_args(argv)
    keys = [only] if only else args.datasets
    if len(keys) != len(set(keys)) or args.workers < 1:
        parser.error("Specify distinct datasets and a positive --workers value")
    raw, root = args.data_root.resolve(), args.datasets_root.resolve()
    reports = args.report_root.resolve() / datetime.now().strftime("public_%Y%m%d_%H%M%S_%f")
    targets = [(root / NAMES[key]).resolve() for key in keys]
    if reports.is_relative_to(raw) or any(
        target.is_relative_to(raw) or raw.is_relative_to(target) for target in targets
    ):
        parser.error("Keep generated files separate from the raw data")
    raw = local_path(raw, reserve=150)
    reports = local_path(reports, reserve=24)
    seed = getattr(args, "seed", 42)
    mode = getattr(args, "oasis1_split_mode", "ood_only")
    print(f"Source: {raw}\nDestination: {root}")
    plans = []
    for key in keys:
        try:
            plan = plan_dataset(key, raw, root, seed=seed, oasis_mode=mode)
        except (AssertionError, OSError, ValueError) as exc:
            parser.exit(1, f"[{NAMES[key]}] Scan failed: {exc}\n")
        _describe(plan)
        plans.append(plan)
    if args.dry_run:
        print("Scan complete. No files written. File contents will be checked during import.")
        return

    reports.mkdir(parents=True)
    print(f"Reports: {reports}", flush=True)
    failed = False
    for plan in plans:
        report = dict(plan.summary, workers=args.workers)
        if plan.key != "m4raw":
            report["seed"] = seed
        if plan.key == "oasis1":
            report["oasis1_split_mode"] = mode
        try:
            result = import_plan(plan, raw, root, reports, args.workers)
            report.update(result)
            failed |= bool(result["issues"])
            print(
                f"[{plan.name}] added={result['added']}, existing={result['existing']}, "
                f"issues={len(result['issues'])}",
                flush=True,
            )
        except (OSError, ValueError, KeyError) as exc:
            report["error"] = str(exc)
            print(f"[{plan.name}] Import failed: {exc}", file=sys.stderr)
            failed = True
        (reports / f"{plan.key}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    if failed:
        parser.exit(1, f"Check the JSON reports and corresponding CSV rows in {reports}\n")
    if len(plans) > 1:
        try:
            read_datasets(root, [p.name for p in plans])
        except ValueError as exc:
            parser.exit(1, f"Combined dataset check failed: {exc}\n")
    print("Verified: " + ", ".join(p.name for p in plans))


if __name__ == "__main__":
    main()
