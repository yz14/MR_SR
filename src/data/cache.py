"""Optional clean slice cache. The stochastic LR observation never enters this module."""

import json
from pathlib import Path

import numpy as np
import torch

from .catalog import stem


def _folder(case) -> Path:
    return case.path.parent.parent / "cache" / stem(case.path)


def _signature(case) -> dict:
    signature = {}
    for name, path in (("image", case.path), ("seg", case.seg_path), ("kspace", case.kspace_path)):
        if path is not None:
            stat = path.stat()
            signature[name] = [path.name, stat.st_size, stat.st_mtime_ns]
    return signature


def _index(case) -> dict | None:
    path = _folder(case) / "index.json"
    if path.is_file():
        meta = json.loads(path.read_text(encoding="utf-8"))
        if meta["source"] == _signature(case):
            return meta["grid"]
    return None


def cache_case(case, loader) -> bool:
    if not case.dataset:
        raise ValueError("Cache only organized cases")
    if _index(case) is not None:
        return False
    volume = loader(case, use_cache=False)
    folder = _folder(case)
    for kind, stack in (("imgs", volume.images), ("segs", volume.segmentation)):
        if stack is None:
            continue
        (folder / kind).mkdir(parents=True, exist_ok=True)
        for z, image in enumerate(stack):
            np.save(folder / kind / f"{z:05d}.npy", image[0].numpy(), allow_pickle=False)
    temp = folder / "index.tmp"
    temp.write_text(
        json.dumps({"source": _signature(case), "grid": volume.metadata}), encoding="utf-8"
    )
    temp.replace(folder / "index.json")
    return True


def cached_slices(case, central):
    grid = _index(case)
    if grid is None:
        return None
    count = grid["shape_shw"][0]
    start = max(0, (count - central) // 2) if central else 0
    end = min(count, start + central) if central else count

    def stack(kind):
        folder = _folder(case) / kind
        return torch.from_numpy(
            np.stack(
                [np.load(folder / f"{z:05d}.npy", allow_pickle=False) for z in range(start, end)]
            )
        )[:, None]

    images = stack("imgs")
    labels = stack("segs") if case.seg_path else None
    grid.update(slice_start=start, slices=end - start)
    return images, labels, grid
