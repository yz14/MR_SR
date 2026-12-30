"""Copy or convert the legacy split CSVs. Source filenames never enter output reports."""

import csv
import filecmp
import hashlib
import re
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np

from .catalog import (
    Entry,
    assignments,
    dataset_path,
    inventory,
    metadata,
    new_assignments,
    publish,
    read_lists,
)
from .conversion import convert_image, convert_label, grid_info, read_image
from .kspace import kspace_info


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()[:20]


def _prepare(folder: Path, item: Entry, image: Path, label: Path | None, info: dict) -> dict:
    raw = info["has_kspace"]
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        primary = Path(tmp) / ("raw" + image.suffix if raw else "image.nii.gz")
        if raw:
            info.update(kspace_info(image))
            shutil.copyfile(image, primary)
        else:
            info.update(convert_image(image, primary))
        outputs = [(primary, folder / item.relative)]
        if label:
            seg = Path(tmp) / "mask.nii.gz"
            if raw:
                s, _, h, w = info["kspace_shape"]
                mask = read_image(label)
                if len(mask.shape) not in (2, 3) or (*mask.shape, 1)[:3] != (w, h, s):
                    raise ValueError("label_grid_mismatch")
                nib.save(mask, seg)
            else:
                info.update(convert_label(label, seg, primary))
            outputs.append((seg, folder / "segs" / f"{item.stem}.nii.gz"))
        for source, target in outputs:
            if target.exists():
                # A stopped import can leave already converted files before publishing its batch.
                if not filecmp.cmp(source, target, shallow=False) and not (
                    target.name.endswith(".nii.gz") and _same_volume(source, target)
                ):
                    raise ValueError("unindexed_destination_exists")
            target.parent.mkdir(parents=True, exist_ok=True)
        for source, target in outputs:
            if not target.exists():
                source.rename(target)
    return info


def _same_volume(a: Path | None, b: Path | None) -> bool:
    if a == b:
        return True
    if a is None or b is None:
        return False
    x, y = read_image(a), read_image(b)
    return (
        x.shape == y.shape
        and np.allclose(x.affine, y.affine, atol=0.001)
        and np.array_equal(np.asarray(x.dataobj), np.asarray(y.dataobj))
    )


def import_csv(
    manifest: Path,
    source_root: Path,
    root: Path,
    name: str,
    *,
    private: bool = False,
    workers: int = 1,
) -> dict:
    folder = dataset_path(root, name)
    existing = read_lists(folder)
    prior = metadata(folder).get("cases", {})
    work = {}
    duplicates = []
    skipped = 0
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        for n, row in enumerate(csv.DictReader(stream), 2):
            subject = row["subject_id"].strip()
            split = row["split"].strip()
            modality = row["modality"].strip()
            if (
                not subject
                or not row["filepath"].strip()
                or not modality
                or split not in ("train", "val", "valid", "test", "ood_test")
            ):
                raise ValueError(f"Invalid manifest row {n}")
            if private:
                subject = "p" + digest(subject)
            if not re.fullmatch(r"[\w.-]+", subject):
                raise ValueError(f"Invalid subject token at row {n}")
            image = (source_root / row["filepath"]).resolve()
            label = (
                (source_root / row["seg_filepath"]).resolve() if row.get("seg_filepath") else None
            )
            raw = row["format"] in ("h5", "kspace", "complex_npy")
            if raw and image.suffix not in (".h5", ".npy"):
                raise ValueError(f"Expected .h5 or .npy k-space at row {n}")
            key = digest(Path(row["filepath"]).as_posix())
            slug = re.sub(r"[^\w-]+", "-", modality)
            stem = f"{subject}_{slug}_{key}"
            rel = f"kspace/{stem}{image.suffix}" if raw else f"imgs/{stem}.nii.gz"
            item = Entry(rel, subject, {"valid": "val", "ood_test": "test"}.get(split, split))
            info = dict(
                modality=modality,
                has_kspace=raw,
                has_seg=bool(label),
                source_split=split,
                source_label=digest(row.get("seg_filepath", "")),
            )
            if image in work:
                _, first, _, previous, _ = work[image]
                if first != item or not _same_volume(previous, label):
                    raise ValueError(f"Conflicting duplicate source at row {n}")
                duplicates.append(n)
                continue
            work[image] = (n, item, image, label, info)
    assignments([*existing.values(), *(t[1] for t in work.values())])
    pending = []
    for task in work.values():
        n, item, _, _, info = task
        if item.stem in existing:
            if (
                existing[item.stem] != item
                or not (folder / item.relative).is_file()
                or any(prior[item.stem].get(k) != v for k, v in info.items())
                or (info["has_seg"] and not (folder / "segs" / f"{item.stem}.nii.gz").is_file())
            ):
                raise ValueError(f"Changed existing case at row {n}")
            skipped += 1
        else:
            pending.append(task)
    folder.mkdir(parents=True, exist_ok=True)

    def prepare(task):
        n, item, image, label, info = task
        try:
            return item, _prepare(folder, item, image, label, info), None
        except Exception as exc:
            reason = (
                str(exc)
                if isinstance(exc, ValueError) and re.fullmatch("[a-z_]+", str(exc))
                else type(exc).__name__
            )
            return item, None, {"row": n, "reason": reason}

    errors = []
    added = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        batch = {}
        for index, (item, info, error) in enumerate(pool.map(prepare, pending), 1):
            if error:
                errors.append(error)
            else:
                batch[item] = info
            if index % 25 == 0 or index == len(pending):
                publish(folder, list(batch), {e.stem: meta for e, meta in batch.items()})
                added += len(batch)
                batch.clear()
                print(
                    f"{name} {index}/{len(pending)}, accepted={added}, issues={len(errors)}",
                    flush=True,
                )
    return dict(
        dataset=name, added=added, existing=skipped, duplicate_rows=duplicates, issues=errors
    )


def index_folder(root: Path, name: str, seed: int = 28, split: str | None = None) -> dict:
    """Index manually supplied resources, preserving user-edited patient lists."""
    folder = dataset_path(root, name)
    groups = inventory(folder)
    existing = read_lists(folder)
    if not groups or existing.keys() - groups.keys():
        raise ValueError("Empty dataset or missing listed cases")
    meta = metadata(folder)
    prior = meta.get("cases", {})
    subjects = {
        key: existing[key].subject if key in existing else key.split("_")[0] for key in groups
    }
    if not all(subjects.values()):
        raise ValueError("Missing subject prefix")
    mapping = new_assignments(existing, list(subjects.values()), seed)
    if split:
        for subject in set(subjects.values()) - assignments(existing.values()).keys():
            mapping[subject] = split
    details = {}
    additions = []
    for key, files in groups.items():
        case = prior.get(key, {}).copy()
        if key in existing:
            if folder / existing[key].relative not in files.values():
                raise ValueError("Missing listed resource")
        else:
            primary = files.get("kspace") or files["imgs"]
            additions.append(
                Entry(primary.relative_to(folder).as_posix(), subjects[key], mapping[subjects[key]])
            )
        tokens = key.split("_")
        case.setdefault(
            "modality", meta.get("modality") or (tokens[1] if len(tokens) > 1 else "unknown")
        )
        case.update(has_seg="segs" in files, has_kspace="kspace" in files)
        if case["has_kspace"]:
            case.update(kspace_info(files["kspace"]))
        if "imgs" in files:
            image = read_image(files["imgs"])
            case.update(grid_info(image))
        if case["has_kspace"]:
            s, _, h, w = case["kspace_shape"]
            if "imgs" in files and (*image.shape, 1)[:3] != (w, h, s):
                raise ValueError("K-space/image shape mismatch")
        if case["has_seg"]:
            label = read_image(files["segs"])
            if "imgs" in files:
                if label.shape != image.shape or not np.allclose(
                    label.affine, image.affine, atol=0.001
                ):
                    raise ValueError("Segmentation grid mismatch")
            elif (*label.shape, 1)[:3] != (w, h, s):
                raise ValueError("K-space/segmentation shape mismatch")
        details[key] = case
    publish(folder, additions, details)
    return {"dataset": name, "added": len(additions), "existing": len(existing)}
