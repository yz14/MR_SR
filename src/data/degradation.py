"""Physics-consistent MRI in-plane super-resolution degradation operators.

Supports:
1. True complex multi-coil k-space truncation (e.g., M4Raw / fastMRI):
   - 2D center truncation (`kspace_2d`)
   - 1D phase-encoding truncation (`kspace_1d`, last axis per fastMRI / M4Raw Brain contract)
   Produces both:
   - `zero_filled`: same spatial size as HR (H, W), preserving realistic Gibbs ringing
   - `lr`: downsampled spatial size (H//s, W//s) for 2D or (H, W//s) for 1D, for Upsample-based SR nets
2. Magnitude-image simulated k-space truncation (e.g., IXI / OASIS-1 / HCP):
   - FFT2 -> fftshift -> 2D or 1D center truncation -> IFFT2 -> abs
3. Optional apodization window (`hann` / `hamming`) for Gibbs ringing ablation studies.
4. Classic `bicubic` downsampling baseline for fair comparison with legacy vision SR papers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from PIL import Image

DegradationMode = Literal["kspace_2d", "kspace_1d", "bicubic"]
WindowType = Literal["none", "hann", "hamming"]


@dataclass(frozen=True)
class DegradationConfig:
    mode: DegradationMode = "kspace_2d"
    scale: int = 4
    window: WindowType = "none"
    # Phase-encoding axis for 1D truncation on a 2D (H, W) slice.
    # M4Raw Brain & fastMRI store k-space as [..., freq_encode, phase_encode], so pe_axis = -1 (width).
    pe_axis: int = -1
    # Percentile clipping for robust [0, 1] normalization
    norm_low_pct: float = 0.5
    norm_high_pct: float = 99.5


def normalize_slice_percentile(
    img: np.ndarray,
    low_pct: float = 0.5,
    high_pct: float = 99.5,
    eps: float = 1e-8,
) -> tuple[np.ndarray, float, float]:
    """Robustly normalize a 2D real image to [0, 1] using nonzero intensity percentiles."""
    arr = np.asarray(img, dtype=np.float32)
    nonzero = arr[arr > 0]
    if nonzero.size >= 16:
        lo, hi = np.percentile(nonzero, [low_pct, high_pct])
    else:
        lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < eps:
        return np.zeros_like(arr, dtype=np.float32), float(lo), float(hi)
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    return norm, float(lo), float(hi)


def _center_bounds(length: int, scale: int) -> tuple[int, int, int]:
    """Return (start, end, crop_len) for centered truncation by factor `scale`."""
    if scale < 1:
        raise ValueError(f"scale must be >= 1, got {scale}")
    crop_len = max(1, length // scale)
    start = (length - crop_len) // 2
    end = start + crop_len
    return start, end, crop_len


def _make_1d_window(length: int, window: WindowType) -> np.ndarray:
    if window == "none":
        return np.ones(length, dtype=np.float32)
    if window == "hann":
        return np.hanning(length).astype(np.float32)
    if window == "hamming":
        return np.hamming(length).astype(np.float32)
    raise ValueError(f"Unsupported window: {window}")


def _build_kspace_mask(
    height: int,
    width: int,
    *,
    mode: Literal["kspace_2d", "kspace_1d"],
    scale: int,
    pe_axis: int = -1,
    window: WindowType = "none",
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Build centered k-space mask (H, W) and crop box (h0, h1, w0, w1)."""
    mask = np.zeros((height, width), dtype=np.float32)
    if mode == "kspace_2d":
        h0, h1, hc = _center_bounds(height, scale)
        w0, w1, wc = _center_bounds(width, scale)
        win_h = _make_1d_window(hc, window)[:, None]
        win_w = _make_1d_window(wc, window)[None, :]
        mask[h0:h1, w0:w1] = win_h * win_w
        return mask, (h0, h1, w0, w1)

    if mode == "kspace_1d":
        axis = pe_axis % 2
        if axis == 1:
            h0, h1 = 0, height
            w0, w1, wc = _center_bounds(width, scale)
            mask[:, w0:w1] = _make_1d_window(wc, window)[None, :]
        else:
            h0, h1, hc = _center_bounds(height, scale)
            w0, w1 = 0, width
            mask[h0:h1, :] = _make_1d_window(hc, window)[:, None]
        return mask, (h0, h1, w0, w1)

    raise ValueError(f"Expected kspace_2d or kspace_1d, got {mode}")


def _fft2c(img: np.ndarray) -> np.ndarray:
    """Centered orthonormal 2D FFT along the last two axes."""
    return np.fft.fftshift(
        np.fft.fft2(np.fft.ifftshift(img, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )


def _ifft2c(kspace: np.ndarray) -> np.ndarray:
    """Centered orthonormal 2D IFFT along the last two axes."""
    return np.fft.fftshift(
        np.fft.ifft2(np.fft.ifftshift(kspace, axes=(-2, -1)), axes=(-2, -1), norm="ortho"),
        axes=(-2, -1),
    )


def _rss(coil_imgs: np.ndarray, coil_axis: int = 0) -> np.ndarray:
    """Root-sum-of-squares coil combination."""
    return np.sqrt(np.sum(np.abs(coil_imgs) ** 2, axis=coil_axis)).astype(np.float32)


def _bicubic_resize(img2d: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    pil_img = Image.fromarray(img2d.astype(np.float32), mode="F")
    resized = pil_img.resize((out_w, out_h), resample=Image.Resampling.BICUBIC)
    return np.asarray(resized, dtype=np.float32)


def degrade_complex_kspace(
    kspace_slice: np.ndarray,
    config: DegradationConfig,
    hr_rss_slice: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Degrade a true multi-coil complex k-space slice `[C, H, W]` (e.g., M4Raw / fastMRI)."""
    ks = np.asarray(kspace_slice)
    if ks.ndim == 2:
        ks = ks[None, :, :]
    if ks.ndim != 3:
        raise ValueError(f"Expected kspace_slice shape (C, H, W) or (H, W), got {ks.shape}")

    _, height, width = ks.shape

    if hr_rss_slice is None:
        hr_raw = _rss(_ifft2c(ks), coil_axis=0)
    else:
        hr_raw = np.asarray(hr_rss_slice, dtype=np.float32)

    hr_norm, lo, hi = normalize_slice_percentile(
        hr_raw, config.norm_low_pct, config.norm_high_pct
    )
    denom = max(hi - lo, 1e-8)

    if config.mode == "bicubic":
        lr_h, lr_w = max(1, height // config.scale), max(1, width // config.scale)
        lr_norm = np.clip(_bicubic_resize(hr_norm, lr_h, lr_w), 0.0, 1.0)
        zf_norm = np.clip(_bicubic_resize(lr_norm, height, width), 0.0, 1.0)
        mask = np.ones((height, width), dtype=np.float32)
        return {
            "hr": hr_norm,
            "lr": lr_norm,
            "zero_filled": zf_norm,
            "kspace_mask": mask,
        }

    mask, (h0, h1, w0, w1) = _build_kspace_mask(
        height,
        width,
        mode=config.mode,
        scale=config.scale,
        pe_axis=config.pe_axis,
        window=config.window,
    )

    ks_masked = ks * mask[None, :, :]
    zf_raw = _rss(_ifft2c(ks_masked), coil_axis=0)

    ks_cropped = ks_masked[:, h0:h1, w0:w1]
    area_ratio = np.sqrt((ks_cropped.shape[-2] * ks_cropped.shape[-1]) / float(height * width))
    lr_raw = _rss(_ifft2c(ks_cropped), coil_axis=0) * float(area_ratio)

    zf_norm = np.clip((zf_raw - lo) / denom, 0.0, 1.0).astype(np.float32)
    lr_norm = np.clip((lr_raw - lo) / denom, 0.0, 1.0).astype(np.float32)

    return {
        "hr": hr_norm,
        "lr": lr_norm,
        "zero_filled": zf_norm,
        "kspace_mask": mask,
    }


def degrade_magnitude_slice(
    hr_slice: np.ndarray,
    config: DegradationConfig,
) -> dict[str, np.ndarray]:
    """Degrade a 2D magnitude MRI slice `[H, W]` (e.g., IXI / OASIS-1 / HCP)."""
    arr = np.asarray(hr_slice, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D slice (H, W), got {arr.shape}")

    height, width = arr.shape
    hr_norm, _, _ = normalize_slice_percentile(
        arr, config.norm_low_pct, config.norm_high_pct
    )

    if config.mode == "bicubic":
        lr_h, lr_w = max(1, height // config.scale), max(1, width // config.scale)
        lr_norm = np.clip(_bicubic_resize(hr_norm, lr_h, lr_w), 0.0, 1.0)
        zf_norm = np.clip(_bicubic_resize(lr_norm, height, width), 0.0, 1.0)
        mask = np.ones((height, width), dtype=np.float32)
        return {
            "hr": hr_norm,
            "lr": lr_norm,
            "zero_filled": zf_norm,
            "kspace_mask": mask,
        }

    mask, (h0, h1, w0, w1) = _build_kspace_mask(
        height,
        width,
        mode=config.mode,
        scale=config.scale,
        pe_axis=config.pe_axis,
        window=config.window,
    )

    ks = _fft2c(hr_norm)
    ks_masked = ks * mask
    zf_norm = np.clip(np.abs(_ifft2c(ks_masked)), 0.0, 1.0).astype(np.float32)

    ks_cropped = ks_masked[h0:h1, w0:w1]
    area_ratio = np.sqrt((ks_cropped.shape[0] * ks_cropped.shape[1]) / float(height * width))
    lr_norm = np.clip(np.abs(_ifft2c(ks_cropped)) * float(area_ratio), 0.0, 1.0).astype(np.float32)

    return {
        "hr": hr_norm,
        "lr": lr_norm,
        "zero_filled": zf_norm,
        "kspace_mask": mask,
    }
