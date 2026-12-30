"""Train one named SR experiment from JSON. See configs/README.md."""

import argparse
import json
import sys
from pathlib import Path

from src.config import load_config
from src.management.runner import execute


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="从 JSON 配置启动 MR_SR 训练和验证")
    parser.add_argument(
        "--config", type=Path, required=True, help="完整配置或单层继承的 JSON 文件"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--show", action="store_true", help="打印完整有效配置，不加载数据"
    )
    modes.add_argument(
        "--check",
        action="store_true",
        help="核对数据、设备和模型，执行小型前向与反向检查",
    )
    args = parser.parse_args(argv)
    try:
        loaded = load_config(args.config)
        if args.show:
            print(
                json.dumps(loaded.settings.model_dump(), ensure_ascii=False, indent=2)
            )
            return
        execute(loaded, check=args.check)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    # Optional isolated readers installed by this project's local smoke setup.
    # Existing packages in the active Python environment retain precedence.
    readers = Path(__file__).resolve().parent / ".venv" / "smoke"
    if readers.is_dir():
        sys.path.append(str(readers))
    main()
