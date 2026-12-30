"""Centered complex k-space, stored as [slice, coil, row, column]."""

from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import torch
from torch import Tensor

from ..operators import Sampling, frequency_limit


def kspace_shape(shape, dtype) -> tuple[int, int, int, int]:
    if (
        not np.issubdtype(dtype, np.complexfloating)
        or len(shape) not in (2, 3, 4)
        or min(shape) < 1
    ):
        raise ValueError("invalid_complex_kspace")
    if len(shape) == 2:
        return (1, 1, *shape)
    if len(shape) == 3:
        return (shape[0], 1, *shape[1:])
    return tuple(shape)


def _spacing(stream, shape):
    if "ismrmrd_header" not in stream:
        return None
    try:
        header = ElementTree.fromstring(stream["ismrmrd_header"][()])
        for space in ("reconSpace", "encodedSpace"):
            geometry = header.find(".//{*}" + space)
            if geometry is None:
                continue
            matrix = [int(geometry.findtext("{*}matrixSize/{*}" + a)) for a in "xy"]
            fov = [float(geometry.findtext("{*}fieldOfView_mm/{*}" + a)) for a in "xy"]
            if matrix == [shape[-1], shape[-2]] and min(fov) > 0 and np.isfinite(fov).all():
                return [v / n for v, n in zip(fov, matrix)]
    except (ValueError, TypeError, ElementTree.ParseError):
        return None
    return None


def kspace_info(path: Path) -> dict:
    spacing = None
    if path.suffix == ".h5":
        import h5py

        with h5py.File(path) as stream:
            data = stream["kspace"]
            shape = kspace_shape(data.shape, data.dtype)
            spacing = _spacing(stream, shape)
    else:
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = kspace_shape(data.shape, data.dtype)
    return {
        "kspace_shape": list(shape),
        "spacing": spacing,
        "units": "mm" if spacing else "unknown",
    }


def read_kspace(path: Path, central: int | None) -> tuple[Tensor, int, int]:
    def read(data):
        slices, coils, h, w = kspace_shape(data.shape, data.dtype)
        start = max(0, (slices - central) // 2) if central else 0
        end = min(slices, start + central) if central else slices
        source = data[()] if data.ndim == 2 else data[start:end]
        array = np.array(source, dtype=np.complex64, copy=True).reshape(-1, coils, h, w)
        if not np.isfinite(array).all():
            raise ValueError("Non-finite k-space")
        return torch.from_numpy(array), start, slices

    if path.suffix == ".h5":
        import h5py

        with h5py.File(path) as stream:
            return read(stream["kspace"])
    return read(np.load(path, mmap_mode="r", allow_pickle=False))


def rss(kspace: Tensor) -> Tensor:
    """Centered orthonormal inverse FFT per coil, then root sum of squares."""
    dims = (-2, -1)
    shifted = torch.fft.ifftshift(kspace, dim=dims)
    coils = torch.fft.fftshift(torch.fft.ifft2(shifted, norm="ortho"), dim=dims)
    return torch.linalg.vector_norm(coils, dim=1, keepdim=True)


def truncate(kspace: Tensor, op: Sampling) -> Tensor:
    """Crop the actual complex central rectangle before combining coils."""
    if op.family == "B" or op.phase:
        raise ValueError("Raw k-space requires Fourier sampling without synthetic phase")
    h, w = kspace.shape[-2:]
    if h % op.sy or w % op.sx:
        raise ValueError("K-space dimensions must be divisible by the requested scales")
    rows, cols = h // op.sy, w // op.sx
    y, x = h // 2 - rows // 2, w // 2 - cols // 2
    cropped = kspace[..., y : y + rows, x : x + cols]
    if op.cutoff != 1:
        # Preserve the LR matrix and FOV. Only narrow the acquired band on sampled axes.
        def passband(n, step):
            k = torch.arange(n, device=kspace.device) - n // 2
            if step == 1:
                return torch.ones_like(k, dtype=torch.bool)
            return k.abs() < frequency_limit(n, op.cutoff)

        cropped = cropped * (passband(rows, op.sy)[:, None] & passband(cols, op.sx))
    return rss(cropped) / (op.sx * op.sy) ** 0.5
