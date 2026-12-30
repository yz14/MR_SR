"""One-time conversion to native-grid NIfTI. Never interpolate labels or image pixels."""

import gzip
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np

from .splits import OASIS_AVERAGE_SUFFIXES


def read_image(path: Path):
    # nib.load converts Windows extended paths to POSIX separators, breaking long paths.
    if str(path).startswith("\\\\?\\") and path.name.endswith(".nii.gz"):
        return nib.Nifti1Image.from_file_map({"image": nib.FileHolder(filename=str(path))})
    if str(path).startswith("\\\\?\\") and path.name.lower().endswith(OASIS_AVERAGE_SUFFIXES):
        # Match nib.load's reader for OASIS-1 Analyze pairs, including an optional .mat.
        return nib.Spm2AnalyzeImage.from_file_map(
            {
                kind: nib.FileHolder(filename=str(path.with_suffix(ext)))
                for kind, ext in nib.Spm2AnalyzeImage.files_types
            }
        )
    return nib.load(path)


def write_nifti(data: np.ndarray, affine: np.ndarray, path: Path) -> None:
    image = nib.Nifti1Image(data, affine, dtype=data.dtype)
    image.header.set_xyzt_units("mm")
    with gzip.open(path, "wb", compresslevel=1) as stream:
        image.to_file_map({"image": nib.FileHolder(fileobj=stream)})


def dicom_volume(folder: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """Decode a single regular series in physical slice order, excluding derived projections."""
    import pydicom
    import SimpleITK as sitk

    tags = (
        "ImageType",
        "SeriesInstanceUID",
        "ImageOrientationPatient",
        "ImagePositionPatient",
        "Rows",
        "Columns",
        "PixelSpacing",
        "NumberOfFrames",
        "SliceThickness",
    )
    slices = []
    excluded = 0
    for path in folder.iterdir():
        if not path.is_file():
            continue
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=tags)
        except pydicom.errors.InvalidDicomError:
            if path.suffix.lower() in (".dcm", ".ima"):
                raise ValueError("invalid_dicom") from None
            continue
        if "Rows" not in ds:
            continue
        if "PROJECTION IMAGE" in ds.get("ImageType", []):
            excluded += 1
            continue
        if int(ds.get("NumberOfFrames", 1)) != 1:
            raise ValueError("multi_frame")
        axes = np.asarray(ds.ImageOrientationPatient, dtype=float).reshape(2, 3)
        spacing = np.asarray(ds.PixelSpacing, dtype=float)
        if not slices:
            first = ds
            orientation = axes
            dy, dx = spacing
            normal = np.cross(*axes)
        if (
            first.SeriesInstanceUID != ds.SeriesInstanceUID
            or (first.Rows, first.Columns) != (ds.Rows, ds.Columns)
            or not np.allclose(axes, orientation, atol=1e-5)
            or not np.allclose(spacing, [dy, dx])
        ):
            raise ValueError("mixed_series")
        position = np.asarray(ds.ImagePositionPatient, dtype=float)
        slices.append((float(position @ normal), position, str(path)))
    if not slices:
        raise ValueError("no_dicom_slices")
    slices.sort(key=lambda s: s[0])
    positions = np.stack([s[1] for s in slices])
    step = (
        (positions[-1] - positions[0]) / (len(slices) - 1)
        if len(slices) > 1
        else normal * float(first.SliceThickness)
    )
    expected = positions[0] + np.arange(len(slices))[:, None] * step
    if step @ normal <= 0 or np.max(abs(expected - positions)) > 0.03:
        raise ValueError("irregular_slice_positions")
    reader = sitk.ImageSeriesReader()
    reader.SetNumberOfWorkUnits(1)
    reader.SetFileNames([s[2] for s in slices])
    array = sitk.GetArrayFromImage(reader.Execute())
    if array.shape != (len(slices), first.Rows, first.Columns):
        raise ValueError("unexpected_decoded_shape")
    affine = np.eye(4)
    affine[:3, :3] = np.stack([orientation[0] * dx, orientation[1] * dy, step], axis=1)
    affine[:3, 3] = positions[0]
    affine[:2] *= -1  # DICOM LPS to NIfTI RAS
    return array.T, affine, excluded


def grid_info(image) -> dict:
    if len(image.shape) not in (2, 3) or min(image.shape) <= 0:
        raise ValueError("invalid_image_shape")
    spacing = np.array(image.header.get_zooms(), dtype=float)
    if not np.all(np.isfinite(spacing)) or min(spacing) <= 0 or not np.isfinite(image.affine).all():
        raise ValueError("invalid_grid")
    return {
        "shape": list(image.shape),
        "spacing": spacing.tolist(),
        "units": image.header.get_xyzt_units()[0],
    }


def convert_image(source: Path, dest: Path) -> dict:
    info = {}
    if source.is_dir():
        # Some legacy manifests label a folder containing a single NIfTI as DICOM.
        niftis = list(source.glob("*.nii.gz"))
        if len(niftis) == 1 and not any(
            p.suffix.lower() in (".dcm", ".ima") for p in source.iterdir()
        ):
            source = niftis[0]
        elif niftis:
            raise ValueError("ambiguous_image_directory")
    if source.is_dir():
        pixels, affine, count = dicom_volume(source)
        write_nifti(pixels, affine, dest)
        info["excluded_projections"] = count
    elif source.name.lower().endswith(".nii.gz"):
        shutil.copyfile(source, dest)
    else:
        image = read_image(source)
        if len(image.shape) == 4 and image.shape[3] == 1:
            image = nib.funcs.squeeze_image(image)
        output = nib.Nifti1Image.from_image(image)
        if str(dest).startswith("\\\\?\\") and dest.name.endswith(".nii.gz"):
            output.to_file_map({"image": nib.FileHolder(filename=str(dest))})
        else:
            nib.save(output, dest)
    return {**info, **grid_info(read_image(dest))}


def convert_label(source: Path, dest: Path, reference: Path) -> dict:
    """A cropped mask is accepted only at an integer translation with matching voxel axes."""
    label, image = read_image(source), read_image(reference)
    if label.shape == image.shape and np.allclose(label.affine, image.affine, atol=1e-3):
        if source.name.lower().endswith(".nii.gz"):
            shutil.copyfile(source, dest)
        else:
            nib.save(label, dest)
        return {}
    if len(label.shape) != 3 or len(image.shape) != 3:
        raise ValueError("label_grid_mismatch")
    transform = np.linalg.solve(image.affine, label.affine)
    start = np.rint(transform[:3, 3]).astype(int)
    stop = start + label.shape
    # Bound the displacement over the entire mask, not just at the origin.
    drift = abs(transform[:3, :3] - np.eye(3)) @ np.array(label.shape) + abs(
        transform[:3, 3] - start
    )
    if np.max(drift) > 0.02 or min(start) < 0 or np.any(stop > image.shape):
        raise ValueError("label_grid_mismatch")
    mask = np.asarray(label.dataobj)
    full = np.zeros(image.shape, dtype=mask.dtype)
    full[tuple(slice(i, j) for i, j in zip(start, stop))] = mask
    write_nifti(full, image.affine, dest)
    return {"label_extent_xyz": [start.tolist(), stop.tolist()]}
