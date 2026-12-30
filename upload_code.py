"""Upload the project's Python sources to gpu over the configured OpenSSH alias."""

import argparse
import sys
from pathlib import Path

from scripts.server_transfer import HOST, REMOTE_PROJECT, transfer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        action="store_true",
        help="also add or replace experiment JSON and schema under configs/",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="compare only, without writing files"
    )
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parent
    print(f"Upload: {root} -> {HOST}:{REMOTE_PROJECT}", flush=True)
    if args.configs:
        print(
            "Includes experiment JSON and schema. Same-name server configs are in scope.",
            flush=True,
        )
    transfer(root, upload=True, dry_run=args.dry_run, configs=args.configs)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, EOFError) as exc:
        sys.exit(f"Upload failed: {exc}")
