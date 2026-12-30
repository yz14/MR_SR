"""Project files and diagnostic artifacts on long Windows paths."""

import os
from pathlib import Path


def local_path(path: Path, *, reserve: int = 0) -> Path:
    """Use extended absolute paths for long Windows runs, including their saved inputs."""
    resolved = path.resolve()
    value = str(resolved)
    if (
        os.name == "nt"
        and len(value) + reserve > 250
        and not value.startswith("\\\\?\\")
    ):
        if value.startswith("\\\\"):
            value = "UNC\\" + value[2:]
        return Path("\\\\?\\" + value)
    return resolved
