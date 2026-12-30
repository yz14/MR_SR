"""MRI in-plane super-resolution data degradation, subject-level splits, and PyTorch Dataset."""

from .degradation import (
    DegradationConfig,
    degrade_complex_kspace,
    degrade_magnitude_slice,
    normalize_slice_percentile,
)
from .splits import (
    SplitRecord,
    build_ixi_splits,
    build_m4raw_splits,
    build_oasis1_splits,
    load_split_csv,
    save_split_csv,
    verify_no_subject_leakage,
)

__all__ = [
    "DegradationConfig",
    "degrade_complex_kspace",
    "degrade_magnitude_slice",
    "normalize_slice_percentile",
    "SplitRecord",
    "build_ixi_splits",
    "build_m4raw_splits",
    "build_oasis1_splits",
    "load_split_csv",
    "save_split_csv",
    "verify_no_subject_leakage",
]
