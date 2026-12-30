"""Branch cuts are dictated by the snapshot index, not the parent's last epoch."""

import hashlib
from zipfile import ZipFile

from debug_support import load, read, rows, same_training
from src.management.runner import execute


def test_branch_resume_trace_and_source_archive(tmp_path, base):
    base.update(
        training={"epochs": 4},
        checkpoint={"save_interval": 1},
        debug={
            "health": {"enabled": True},
            "train_eval": {"enabled": True},
            "evaluation": {"baseline": True, "per_patient": True},
            "augmentation_stats": {"enabled": True},
            "model_probes": {"enabled": True, "interval_epochs": 1},
            "lineage": {"enabled": True, "snapshot_source": True},
        },
    )
    run = execute(load(tmp_path, base))
    trace = read(run / "lineage.json")
    assert trace["resumed_from"] == 0 and len(trace["segments"]) == 1
    assert trace["segments"][0]["last"] == 4
    assert (
        trace["segments"][0]["source_sha256"]
        == hashlib.sha256((run / "source.zip").read_bytes()).hexdigest()
    )
    with ZipFile(run / "source.zip") as archive:
        assert "main.py" in archive.namelist() and "src/diagnostics/cohort.py" in archive.namelist()
        assert all(
            s == "main.py" or s.startswith("src/") and s.endswith(".py") for s in archive.namelist()
        )
    snapshot = run / "epoch_0001.pt"
    base["checkpoint"]["resume_from"] = str(snapshot)
    base["debug"]["lineage"]["snapshot_source"] = False
    base["experiment"]["name"] = "branch"
    branch = execute(load(tmp_path, base))
    same_training(run, branch)
    tr = read(branch / "lineage.json")
    assert tr["parent"]["linked"] and tr["parent"]["run_id"] == run.name
    assert tr["parent"]["sha256"] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
    assert tr["config_changes"]["experiment.name"]["after"] == "branch"
    assert tr["config_changes"]["debug.lineage.snapshot_source"]["before"] is True
    assert tr["config_changes"]["checkpoint.resume_from"] == {"changed": True}
    assert not (branch / "source.zip").exists()
    assert (branch / tr["parent"]["directory"]).resolve() == run.resolve()
    base["checkpoint"]["resume_from"] = str(branch / "epoch_0002.pt")
    resumed = execute(load(tmp_path, base))
    same_training(run, resumed)
    tr = read(resumed / "lineage.json")
    assert [s["first"] for s in tr["segments"]] == [1, 2, 3]
    assert [s["last"] for s in tr["segments"]] == [1, 2, 4]
    assert [(resumed / s["directory"]).resolve() for s in tr["segments"]] == [
        p.resolve() for p in (run, branch, resumed)
    ]
    for name, expected in (("evaluation", 2), ("probes", 1), ("health", 1), ("augmentation", 6)):
        history = rows(resumed / f"debug/history/{name}.csv")
        assert len(history) == 4 * expected
        for row in history:
            epoch = int(row["epoch"])
            assert row["run_id"] == {1: run, 2: branch, 3: resumed, 4: resumed}[epoch].name
    assert len(rows(resumed / "debug/evaluation/summary.csv")) == 4
    assert read(run / "lineage.json") == trace
    assert not tr["warnings"]


def test_missing_or_unverified_parent_never_imports_unrelated_diagnostics(tmp_path, base):
    base["training"] = {"epochs": 2}
    base["debug"] = {"health": {"enabled": True}}
    initial = execute(load(tmp_path, base))
    assert not (initial / "lineage.json").exists()
    base["debug"]["lineage"] = {"enabled": True}
    base["training"]["epochs"] = 3
    base["checkpoint"] = {"resume_from": str(initial / "last.pt"), "save_interval": 1}
    run = execute(load(tmp_path, base))
    tr = read(run / "lineage.json")
    assert tr["warnings"] and not tr["parent"]["linked"]
    assert [r["epoch"] for r in rows(run / "debug/history/health.csv")] == ["3"]
    # A copied file can be a perfectly valid checkpoint from another run.
    copied = run / "epoch_0003.pt"
    copied.write_bytes((initial / "last.pt").read_bytes())
    base["checkpoint"]["resume_from"] = str(copied)
    branch = execute(load(tmp_path, base))
    same_training(run, branch)
    assert not read(branch / "lineage.json")["parent"]["linked"]
    assert [r["epoch"] for r in rows(branch / "debug/history/health.csv")] == ["3"]
