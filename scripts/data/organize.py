"""Create, extend and verify the per-dataset layout without touching source files."""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.data.cache import cache_case
from src.data.ingest import import_csv, index_folder
from src.data.volumes import load_volume, read_datasets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    ingest = commands.add_parser("import", help="convert a split CSV into a named dataset")
    ingest.add_argument("--manifest", type=Path, required=True)
    ingest.add_argument("--source-root", type=Path, default=Path("data/raw"))
    ingest.add_argument("--name", required=True)
    ingest.add_argument(
        "--private",
        action="store_true",
        help="replace source patient identifiers with stable tokens",
    )
    ingest.add_argument("--workers", type=int, default=1)
    ingest.add_argument("--report", type=Path)
    index = commands.add_parser("index", help="pair hand-placed files and append missing entries")
    index.add_argument("--name", required=True)
    index.add_argument("--seed", type=int, default=28)
    index.add_argument(
        "--new-split", choices=("train", "valid", "test"), help="override split for unseen patients"
    )
    check = commands.add_parser("check", help="validate and combine split lists read-only")
    cache = commands.add_parser("cache", help="make optional clean HR and label slice caches")
    for command in (ingest, index, check, cache):
        command.add_argument("--datasets-root", type=Path, default=Path("datasets"))
    for command in (check, cache):
        command.add_argument("--datasets", nargs="+", required=True)
    args = parser.parse_args(argv)
    if args.action == "import":
        result = import_csv(
            args.manifest,
            args.source_root,
            args.datasets_root,
            args.name,
            private=args.private or args.manifest.name.startswith("private_"),
            workers=args.workers,
        )
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    elif args.action == "index":
        result = index_folder(
            args.datasets_root,
            args.name,
            args.seed,
            "val" if args.new_split == "valid" else args.new_split,
        )
    else:
        cases = read_datasets(args.datasets_root, args.datasets)
        result = dict(
            cases=len(cases),
            subjects=len({c.subject for c in cases}),
            splits=Counter(c.split for c in cases),
            labels=sum(c.seg_path is not None for c in cases),
            kspace=sum(c.kspace_path is not None for c in cases),
        )
        if args.action == "cache":
            result["cached"] = sum(cache_case(case, load_volume) for case in cases)
    print(json.dumps(result, ensure_ascii=False))
    if result.get("issues"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
