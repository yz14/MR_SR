"""Private NAS clinical MR paired-data discovery, header geometry audit, and subject-level splits.

Supports both:
- `nas_pull` task directories containing `manifest.csv` (e.g., F:\\MedData\\pelvic_organs)
- Generic paired directory trees (`dcm_nii` / `nii` / `dcm` + `seg`)

Handles both NIfTI (`.nii.gz` / `.nii`) and DICOM series directories (via `pydicom` or `SimpleITK`)
with header-only geometry inspection (no full-volume pixel read during audit).
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .splits import _assign_subject_splits

PRIVATE_CSV_FIELDS = [
    "dataset",
    "split",
    "subject_id",
    "modality",
    "site",
    "format",
    "filepath",
    "seg_filepath",
    "inplane_mm",
    "slice_thickness_mm",
    "shape",
]

AUDIT_CSV_FIELDS = [
    "task",
    "subject_id",
    "case_key",
    "format",
    "dicom_modality",
    "series_desc",
    "nx",
    "ny",
    "nz",
    "dx_mm",
    "dy_mm",
    "dz_mm",
    "inplane_mm",
    "anisotropy_ratio",
    "inplane_sr_ready",
    "filepath",
    "seg_filepath",
    "note",
]


@dataclass(frozen=True)
class PrivateCasePair:
    task: str
    subject_id: str
    case_key: str
    fmt: str  # "nifti" | "dicom_dir"
    image_path: Path
    seg_path: Path | None
    modality: str = "MR"
    site: str = "private_nas"


@dataclass
class GeometryInfo:
    nx: int | None = None
    ny: int | None = None
    nz: int | None = None
    dx_mm: float | None = None
    dy_mm: float | None = None
    dz_mm: float | None = None
    dicom_modality: str = ""
    series_desc: str = ""
    note: str = ""

    @property
    def inplane_mm(self) -> float | None:
        if self.dx_mm is not None and self.dy_mm is not None:
            return round(0.5 * (self.dx_mm + self.dy_mm), 4)
        return None

    @property
    def anisotropy_ratio(self) -> float | None:
        ip = self.inplane_mm
        if ip and self.dz_mm and ip > 0:
            return round(self.dz_mm / ip, 2)
        return None

    @property
    def inplane_sr_ready(self) -> bool:
        """Flag cases well-suited for in-plane SR (MR modality, matrix >= 224, in-plane <= 1.25 mm)."""
        if self.dicom_modality and self.dicom_modality.upper() != "MR":
            return False
        if self.nx is None or self.ny is None or self.inplane_mm is None:
            return False
        return min(self.nx, self.ny) >= 224 and self.inplane_mm <= 1.25


def _strip_nii_ext(name: str) -> str:
    lower = name.lower()
    if lower.endswith(".nii.gz"):
        return name[:-7]
    if lower.endswith(".nii"):
        return name[:-4]
    return Path(name).stem


def _normalize_case_key(name: str) -> str:
    stem = _strip_nii_ext(name)
    for suffix in ("-seg", "_seg", "-label", "_label", "-mask", "_mask"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def _infer_subject_id(case_key: str, path: Path) -> str:
    """Extract a stable subject_id from clinical naming patterns without merging distinct patients.

    Handles common hospital NAS conventions:
    - Site + Patient + Study + Series: e.g. `CE027001-2502054791-0-9868` -> `CE027001-2502054791`
    - Site + Patient + RPID + Series:  e.g. `TX027001-2713012434-RPID-5_pz_tz` -> `TX027001-2713012434`
    - Patient + DICOM UID:             e.g. `1546571_1.2.840.113619...` or `XH1017398_1.2.392...` -> `1546571` / `XH1017398`
    """
    # Pattern 1: SITE-PATIENT-... (avoid collapsing all cases from the same site code!)
    m_site_pat = re.match(r"^([A-Za-z]{1,6}\d{3,10}-[A-Za-z0-9]{4,20})(?:[-_]|$)", case_key)
    if m_site_pat:
        return m_site_pat.group(1)
    # Pattern 2: PATIENT_1.2.840... (patient prefix followed by DICOM UID or study tag)
    m_pat_uid = re.match(r"^([A-Za-z]{0,6}\d{4,15})_", case_key)
    if m_pat_uid:
        return m_pat_uid.group(1)
    # Pattern 3: Generic hyphen-delimited with 3+ parts (keep first two as site-patient)
    parts = case_key.split("-")
    if len(parts) >= 3 and len(parts[0]) >= 2 and len(parts[1]) >= 3:
        return f"{parts[0]}-{parts[1]}"
    tok = re.split(r"[-_]", case_key)[0]
    if len(tok) >= 4:
        return tok
    return case_key or path.parent.name


def _is_dicom_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    for child in path.iterdir():
        if child.is_file():
            suf = child.suffix.lower()
            if suf in (".dcm", ".ima"):
                return True
            if suf == "" and re.match(r"^[Ii]?\d{4,}$", child.name):
                return True
    return False


def _discover_from_manifest(task_dir: Path, task_name: str) -> list[PrivateCasePair]:
    """Read nas_pull manifest.csv if present in task_dir."""
    manifest = task_dir / "manifest.csv"
    if not manifest.exists():
        return []

    pairs: list[PrivateCasePair] = []
    seen_keys: set[str] = set()
    with manifest.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return []
        fields_lower = {c.lower(): c for c in reader.fieldnames}
        img_col = next(
            (
                fields_lower[k]
                for k in ("image_path", "img_path", "local_image", "image", "dicom_dir", "img")
                if k in fields_lower
            ),
            None,
        )
        seg_col = next(
            (
                fields_lower[k]
                for k in ("label_path", "seg_path", "local_label", "mask_path", "labels", "label", "seg")
                if k in fields_lower
            ),
            None,
        )
        key_col = next(
            (fields_lower[k] for k in ("case", "key", "case_key", "case_id", "series_id") if k in fields_lower),
            None,
        )
        source_col = fields_lower.get("source")
        if not img_col:
            return []

        for row in reader:
            raw_img = (row.get(img_col) or "").strip()
            if not raw_img:
                continue
            img_path = Path(raw_img)
            if not img_path.is_absolute():
                img_path = (task_dir / img_path).resolve()
            if not img_path.exists():
                continue

            seg_path: Path | None = None
            raw_seg = (row.get(seg_col) or "").strip() if seg_col else ""
            if raw_seg:
                for cand in re.split(r"[;|]", raw_seg):
                    cand = cand.strip()
                    if not cand:
                        continue
                    sp = Path(cand)
                    if not sp.is_absolute():
                        sp = (task_dir / sp).resolve()
                    if sp.exists():
                        seg_path = sp
                        break

            fmt = "dicom_dir" if img_path.is_dir() else "nifti"
            case_key = (row.get(key_col) or "").strip() if key_col else ""
            if not case_key:
                case_key = _normalize_case_key(img_path.name)
            if case_key in seen_keys:
                continue
            seen_keys.add(case_key)

            site = (row.get(source_col) or "").strip() if source_col else "private_nas"
            pairs.append(
                PrivateCasePair(
                    task=task_name,
                    subject_id=_infer_subject_id(case_key, img_path),
                    case_key=case_key,
                    fmt=fmt,
                    image_path=img_path,
                    seg_path=seg_path,
                    site=site or "private_nas",
                )
            )
    return pairs


def discover_private_task(task_dir: Path, task_name: str | None = None) -> list[PrivateCasePair]:
    """Discover paired private MR cases (NIfTI or DICOM dir + seg) under `task_dir`."""
    task_dir = task_dir.resolve()
    tname = task_name or task_dir.name
    if not task_dir.exists():
        return []

    manifest_pairs = _discover_from_manifest(task_dir, tname)
    if manifest_pairs:
        return manifest_pairs

    seg_by_key: dict[str, Path] = {}
    nii_img_by_key: dict[str, Path] = {}
    dcm_dir_by_key: dict[str, Path] = {}

    for p in sorted(task_dir.rglob("*")):
        lower_parts = [part.lower() for part in p.parts]
        if p.is_file() and (p.name.lower().endswith(".nii.gz") or p.name.lower().endswith(".nii")):
            key = _normalize_case_key(p.name)
            is_seg = (
                any(tag in lower_parts[:-1] for tag in ("seg", "seg_nii", "mask", "masks", "label", "labels"))
                or any(p.name.lower().endswith(s) for s in ("-seg.nii.gz", "_seg.nii.gz", "-label.nii.gz", "_label.nii.gz"))
            )
            if is_seg:
                seg_by_key.setdefault(key, p)
            else:
                nii_img_by_key.setdefault(key, p)
        elif p.is_dir() and _is_dicom_dir(p):
            key = _normalize_case_key(p.name)
            dcm_dir_by_key.setdefault(key, p)

    pairs: list[PrivateCasePair] = []
    all_keys = sorted(set(nii_img_by_key) | set(dcm_dir_by_key))
    for key in all_keys:
        if key in nii_img_by_key:
            img_path = nii_img_by_key[key]
            fmt = "nifti"
        else:
            img_path = dcm_dir_by_key[key]
            fmt = "dicom_dir"
        seg_path = seg_by_key.get(key)
        pairs.append(
            PrivateCasePair(
                task=tname,
                subject_id=_infer_subject_id(key, img_path),
                case_key=key,
                fmt=fmt,
                image_path=img_path,
                seg_path=seg_path,
            )
        )
    return pairs


def inspect_case_geometry(case: PrivateCasePair) -> GeometryInfo:
    """Fast header-only inspection of spatial shape and voxel spacing (in-plane mm & slice thickness mm)."""
    if case.fmt == "nifti":
        try:
            import nibabel as nib

            img = nib.load(str(case.image_path))
            dims = [int(d) for d in img.shape if d > 1]
            zooms = [float(z) for z in img.header.get_zooms()[:3]]
            nx = dims[0] if len(dims) > 0 else None
            ny = dims[1] if len(dims) > 1 else None
            nz = dims[2] if len(dims) > 2 else 1
            return GeometryInfo(
                nx=nx,
                ny=ny,
                nz=nz,
                dx_mm=round(zooms[0], 4) if len(zooms) > 0 else None,
                dy_mm=round(zooms[1], 4) if len(zooms) > 1 else None,
                dz_mm=round(zooms[2], 4) if len(zooms) > 2 else None,
                dicom_modality="MR",
            )
        except Exception as exc:
            return GeometryInfo(note=f"nifti_error: {exc}")

    if case.fmt == "dicom_dir":
        dcm_files = sorted([p for p in case.image_path.iterdir() if p.is_file()])
        if not dcm_files:
            return GeometryInfo(note="empty_dicom_dir")

        try:
            import pydicom

            ds0 = pydicom.dcmread(str(dcm_files[0]), stop_before_pixels=True, force=True)
            ps = getattr(ds0, "PixelSpacing", None)
            dx = float(ps[0]) if ps and len(ps) >= 2 else None
            dy = float(ps[1]) if ps and len(ps) >= 2 else None
            dz = None
            for attr in ("SpacingBetweenSlices", "SliceThickness"):
                val = getattr(ds0, attr, None)
                if val is not None:
                    try:
                        dz = float(val)
                        break
                    except (TypeError, ValueError):
                        pass
            rows = int(getattr(ds0, "Rows", 0)) or None
            cols = int(getattr(ds0, "Columns", 0)) or None
            mod = str(getattr(ds0, "Modality", "")).strip()
            desc = str(getattr(ds0, "SeriesDescription", "")).strip()
            return GeometryInfo(
                nx=cols,
                ny=rows,
                nz=len(dcm_files),
                dx_mm=round(dx, 4) if dx is not None else None,
                dy_mm=round(dy, 4) if dy is not None else None,
                dz_mm=round(dz, 4) if dz is not None else None,
                dicom_modality=mod,
                series_desc=desc,
            )
        except ImportError:
            pass
        except Exception as exc:
            return GeometryInfo(note=f"pydicom_error: {exc}")

        try:
            import SimpleITK as sitk

            reader = sitk.ImageFileReader()
            reader.SetFileName(str(dcm_files[0]))
            reader.LoadPrivateTagsOff()
            reader.ReadImageInformation()
            sp = reader.GetSpacing()
            sz = reader.GetSize()
            mod = reader.GetMetaData("0008|0060").strip() if reader.HasMetaDataKey("0008|0060") else ""
            desc = reader.GetMetaData("0008|103e").strip() if reader.HasMetaDataKey("0008|103e") else ""
            return GeometryInfo(
                nx=int(sz[0]),
                ny=int(sz[1]),
                nz=len(dcm_files),
                dx_mm=round(float(sp[0]), 4),
                dy_mm=round(float(sp[1]), 4),
                dz_mm=round(float(sp[2]), 4) if len(sp) > 2 else None,
                dicom_modality=mod,
                series_desc=desc,
            )
        except Exception as exc:
            return GeometryInfo(note=f"dicom_reader_missing_or_error: {exc}")

    return GeometryInfo(note=f"unknown_format: {case.fmt}")


def build_private_splits(
    cases: list[PrivateCasePair],
    geometries: list[GeometryInfo],
    *,
    ood_only: bool = False,
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
    only_mr: bool = True,
) -> list[dict[str, str]]:
    """Build subject-level split rows with zero-leakage assertion."""
    filtered: list[tuple[PrivateCasePair, GeometryInfo]] = []
    for case, geo in zip(cases, geometries):
        if only_mr and geo.dicom_modality and geo.dicom_modality.upper() != "MR":
            continue
        filtered.append((case, geo))

    sids = [c.subject_id for c, _ in filtered]
    if ood_only:
        subj_map = {sid: "ood_test" for sid in set(sids)}
    else:
        subj_map = _assign_subject_splits(sids, ratios=ratios, seed=seed)

    split_sets: dict[str, set[str]] = defaultdict(set)
    for sid, sp in subj_map.items():
        split_sets[sp].add(sid)
    split_names = list(split_sets)
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            overlap = split_sets[split_names[i]] & split_sets[split_names[j]]
            assert not overlap, f"Subject leakage detected: {sorted(overlap)[:5]}"

    rows: list[dict[str, str]] = []
    for case, geo in filtered:
        shape_str = f"{geo.nx}x{geo.ny}x{geo.nz}" if geo.nx and geo.ny and geo.nz else ""
        rows.append(
            {
                "dataset": case.task,
                "split": subj_map[case.subject_id],
                "subject_id": case.subject_id,
                "modality": geo.dicom_modality or case.modality,
                "site": case.site,
                "format": case.fmt,
                "filepath": case.image_path.resolve().as_posix(),
                "seg_filepath": case.seg_path.resolve().as_posix() if case.seg_path else "",
                "inplane_mm": "" if geo.inplane_mm is None else str(geo.inplane_mm),
                "slice_thickness_mm": "" if geo.dz_mm is None else str(geo.dz_mm),
                "shape": shape_str,
            }
        )
    return rows


def save_rows_csv(rows: Iterable[dict[str, object]], fieldnames: list[str], out_csv: Path) -> Path:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out_csv
