import csv

import numpy as np
import pytest
import torch

from src.data.splits import CSV_FIELDS


@pytest.fixture(autouse=True)
def deterministic():
    torch.set_num_threads(1)
    torch.manual_seed(28)


@pytest.fixture()
def base(tmp_path):
    manifest = tmp_path / "cases.csv"
    with manifest.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_FIELDS)
        for i, split in enumerate(("train", "val", "test")):
            file = f"{i}.npy"
            writer.writerow(["demo", split, f"patient-{i}", "T1", "lab", "npy", file])
            # If training or --check touches the holdout, this test must fail.
            if split != "test":
                np.save(
                    tmp_path / file,
                    np.random.default_rng(i).random((2, 16, 24)).astype("f4"),
                )
    return {
        "experiment": {
            "group": "IP-001",
            "name": "demo",
            "output_root": str(tmp_path / "runs"),
        },
        "data": {"manifest": str(manifest), "root": str(tmp_path), "modality": "T1"},
        "model": {"name": "ip001", "params": {"width": 4, "depth": 1}},
    }
