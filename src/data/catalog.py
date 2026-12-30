"""Dataset-local, append-only patient splits and same-stem resource discovery."""

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from .splits import _assign_subject_splits

LISTS = {"train": "train.txt", "val": "valid.txt", "test": "test.txt"}
TYPES = {"imgs": (".nii.gz",), "segs": (".nii.gz",), "kspace": (".h5", ".npy")}


@dataclass(frozen=True)
class Entry:
    relative: str
    subject: str
    split: str

    @property
    def stem(self) -> str:
        return stem(Path(self.relative))


def stem(path: Path) -> str:
    return path.name.removesuffix(".nii.gz") if path.name.endswith(".nii.gz") else path.stem


def dataset_path(root: Path, name: str) -> Path:
    folder = root / name
    if (
        not name
        or name in (".", "..")
        or Path(name).name != name
        or folder.resolve().parent != root.resolve()
    ):
        raise ValueError("Invalid dataset name")
    # A long experiment root plus the stable private case token can exceed MAX_PATH.
    if os.name == "nt" and len(str(folder.absolute())) > 160:
        path = str(folder.resolve())
        if not path.startswith("\\\\?\\"):
            path = "UNC\\" + path[2:] if path.startswith("\\\\") else path
            return Path("\\\\?\\" + path)
    return folder


def inventory(folder: Path) -> dict[str, dict[str, Path]]:
    groups = {}
    for kind, extensions in TYPES.items():
        for path in sorted((folder / kind).glob("*")):
            if not path.name.endswith(extensions):
                continue
            if not path.is_file() or not path.resolve().is_relative_to(folder.resolve()):
                raise ValueError("Invalid dataset resource")
            key = stem(path)
            if not key or re.search(r"\s", key):
                raise ValueError("Case stems must be nonempty and contain no whitespace")
            group = groups.setdefault(key, {})
            if kind in group:
                raise ValueError("Ambiguous resources for the same case")
            group[kind] = path
    if any(not ("imgs" in g or "kspace" in g) for g in groups.values()):
        raise ValueError("Orphan segmentation without image or k-space")
    return groups


def read_lists(folder: Path) -> dict[str, Entry]:
    entries = {}
    for split, filename in LISTS.items():
        path = folder / "splits" / filename
        if not path.exists():
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            parts = line.split()
            if len(parts) != 2:
                raise ValueError(f"Expected path and subject at {filename}:{n}")
            rel, subject = parts
            rel = rel.replace("\\", "/")
            kind, _, file = rel.partition("/")
            if kind not in ("imgs", "kspace") or "/" in file or not file.endswith(TYPES[kind]):
                raise ValueError(f"Invalid path at {filename}:{n}")
            entry = Entry(rel, subject, split)
            if entry.stem in entries:
                raise ValueError("Duplicate case in split files")
            entries[entry.stem] = entry
    assignments(entries.values())
    return entries


def assignments(entries) -> dict[str, str]:
    patients = {}
    for item in entries:
        if patients.setdefault(item.subject, item.split) != item.split:
            raise ValueError("Subject crosses splits, possibly across datasets")
    return patients


def metadata(folder: Path) -> dict:
    path = folder / "meta.json"
    return json.loads(path.read_text(encoding="utf-8-sig")) if path.exists() else {}


def publish(folder: Path, additions: list[Entry], details: dict) -> None:
    """Validate before appending. Existing rows never move, even after adding subjects."""
    existing = read_lists(folder)
    entries = {**existing}
    for item in additions:
        if item.stem in entries and entries[item.stem] != item:
            raise ValueError("Refusing to change an existing split entry")
        entries[item.stem] = item
    patients = assignments(entries.values())
    meta = metadata(folder)
    cases = {**meta.get("cases", {}), **details}
    if entries.keys() != cases.keys():
        raise ValueError("Split and metadata case sets differ")
    meta.update(
        version=1,
        name=folder.name,
        cases=cases,
        subjects=len(patients),
        modalities=sorted({c["modality"] for c in cases.values()}),
        has_seg=any(c["has_seg"] for c in cases.values()),
        has_kspace=any(c["has_kspace"] for c in cases.values()),
    )
    (folder / "splits").mkdir(parents=True, exist_ok=True)
    for split, filename in LISTS.items():
        path = folder / "splits" / filename
        rows = [
            f"{r.relative}\t{r.subject}\n"
            for k, r in entries.items()
            if k not in existing and r.split == split
        ]
        if rows or not path.exists():
            old = path.read_bytes() if path.exists() else b""
            if old and not old.endswith(b"\n"):
                old += b"\n"
            _replace(path, old + "".join(rows).encode())
    _replace(
        folder / "meta.json",
        (json.dumps(meta, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode(),
    )


def _replace(path: Path, data: bytes) -> None:
    if path.exists() and path.read_bytes() == data:
        return
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def new_assignments(existing: dict[str, Entry], subjects: list[str], seed: int) -> dict[str, str]:
    fixed = assignments(existing.values())
    unseen = sorted(set(subjects) - fixed.keys())
    return {**fixed, **_assign_subject_splits(unseen, seed=seed)}
