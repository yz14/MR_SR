"""Download runs/ or a selected run from gpu, retaining paths relative to runs/."""

import argparse
import sys
from pathlib import Path

from scripts.server_transfer import HOST, REMOTE_PROJECT, parts, transfer
from src.paths import local_path

PROJECT = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest",
        type=Path,
        default=PROJECT / "runs/from_gpu",
        help="local results root (default: runs/from_gpu/)",
    )
    parser.add_argument(
        "--run", default="", help="subdirectory relative to server runs/, e.g. IP-001/deep"
    )
    parser.add_argument(
        "--skip-checkpoints", action="store_true", help="omit .pt, .pth and .ckpt files"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing different local files, without deleting local extras",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="compare only, without writing files"
    )
    args = parser.parse_args(argv)
    run = args.run.replace("\\", "/").rstrip("/")
    if args.run and not run:
        parser.error("--run must be relative to runs/")
    if run:
        parts(run)
    dest = args.dest.expanduser().resolve()
    protected = ("src", "scripts", "configs", "data", "datasets", "docs", "tests", ".git")
    if dest in (PROJECT, PROJECT / "runs") or any(
        dest.is_relative_to(PROJECT / name) for name in protected
    ):
        parser.error("Choose a separate results directory for --dest, e.g. runs/from_gpu")
    print(f"Download: {HOST}:{REMOTE_PROJECT}/runs/{run} -> {dest / run}", flush=True)
    transfer(
        local_path(dest, reserve=240),
        upload=False,
        dry_run=args.dry_run,
        run=run,
        skip_checkpoints=args.skip_checkpoints,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError) as exc:
        sys.exit(f"Download failed: {exc}")
