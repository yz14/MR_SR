"""Trace a managed run without putting diagnostic data into training snapshots."""

import csv
import hashlib
import json
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from ..config.settings import PROJECT
from ..experiment import write_report
from ..paths import local_path
from .records import python_sources


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _changes(old, new, prefix=""):
    """Flatten settings. Avoid replicating file paths in the trace."""
    out = {}
    for key in sorted(old.keys() | new.keys()):
        field = prefix + key
        before, after = old.get(key), new.get(key)
        if isinstance(before, dict) and isinstance(after, dict):
            out.update(_changes(before, after, field + "."))
        elif before != after:
            if key in (
                "resume_from",
                "init_checkpoint",
                "output_root",
                "manifest",
                "datasets_root",
                "root",
            ):
                out[field] = {"changed": True}
            else:
                out[field] = {"before": before, "after": after}
    return out


def _read_table(path, run_id, unit, through):
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [
            dict(row, run_id=row.get("run_id", run_id))
            for row in csv.DictReader(stream, strict=True)
            if int(row[unit]) <= through
        ]


def _location(directory, start):
    try:
        return Path(os.path.relpath(directory, start)).as_posix()
    except ValueError:  # Different Windows drives.
        return directory.as_posix()


class RunLineage:
    """Link only a matching checkpoint and cut off every later parent observation."""

    def __init__(self, run, cfg):
        self.run = local_path(run, reserve=64)
        self.cfg = cfg
        self.mode = cfg.experiment.mode
        self.unit = "step" if self.mode == "overfit" else "epoch"
        env = _load(run / "environment.json")
        self.parent = None
        self.segment = dict(
            run_id=run.name,
            directory=".",
            first=None,
            last=None,
            code_sha256=env["code_sha256"],
            git_commit=env["git_commit"],
            git_dirty=env["git_dirty"],
            config_sha256=digest(run / "config_resolved.json"),
        )
        self.data = dict(
            version=1,
            mode=self.mode,
            unit=self.unit,
            run_id=run.name,
            segments=[],
            checkpoints={},
            warnings=[],
        )
        if cfg.debug.lineage.snapshot_source:
            path = run / "source.zip"
            with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
                for file in python_sources():
                    if not file.is_symlink() and file.resolve().is_relative_to(PROJECT):
                        archive.write(file, file.relative_to(PROJECT).as_posix())
            self.segment["source_sha256"] = digest(path)

    def _write(self):
        path = self.run / "lineage.json"
        tmp = path.with_suffix(".json.tmp")
        write_report(tmp, self.data)
        tmp.replace(path)

    def _warn(self, reason):
        self.data["warnings"].append(reason)
        print(f"Lineage: {reason}", flush=True)

    def start(self, completed):
        self.completed = completed
        self.segment["first"] = completed + 1
        self.data["resumed_from"] = completed
        origin = self.cfg.checkpoint.resume_from or self.cfg.model.init_checkpoint
        if origin:
            path = Path(origin)
            source = (
                path.parent.parent
                if path.parent.name == "overfit"
                and (path.parent.parent / "config_resolved.json").is_file()
                else path.parent
            )
            record = dict(
                kind="resume" if completed else "warm_start",
                checkpoint=path.name,
                sha256=digest(path),
                run_id=source.name,
                directory=_location(source, self.run),
                linked=False,
            )
            self.data["parent"] = record
            try:
                self._link(source, record)
            except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError):
                self._warn(
                    "Parent metadata unavailable or incompatible. Earlier diagnostics are omitted."
                )
        self.data["segments"].append(self.segment)
        self._write()

    def _link(self, source, record):
        config = source / "config_resolved.json"
        self.data["config_changes"] = _changes(_load(config), self.cfg.model_dump(mode="json"))
        if not self.completed:
            return
        trace = _load(source / "lineage.json")
        entry = trace["checkpoints"][record["checkpoint"]]
        if (
            trace["version"] != 1
            or trace["mode"] != self.mode
            or entry["sha256"] != record["sha256"]
            or entry["index"] != self.completed
            or digest(config) != trace["segments"][-1]["config_sha256"]
        ):
            raise ValueError("Parent metadata mismatch")
        chain = []
        for old in trace["segments"]:
            if old["first"] > self.completed:
                break
            location = _location(source / old["directory"], self.run)
            chain.append(dict(old, directory=location, last=min(old["last"], self.completed)))
        if not chain or chain[-1]["last"] != self.completed:
            raise ValueError("Incomplete trace")
        self.parent = source
        self.data["segments"] = chain
        record.update(run_id=trace["run_id"], linked=True)
        if chain[0]["first"] > 1:
            self._warn("The parent trace covers only part of the earlier training history.")

    def advance(self, index, folder, policy):
        self.segment["last"] = index
        for filename, due in (
            ("last.pt", policy.save_last),
            (f"epoch_{index:04d}.pt", policy.save_interval and index % policy.save_interval == 0),
        ):
            if due:
                self.data["checkpoints"][filename] = {
                    "index": index,
                    "sha256": digest(folder / filename),
                }
        self._write()

    def finish(self):
        if not self.completed:
            return
        tables = (
            {"overfit": "overfit/metrics.csv", "health_steps": "debug/health/steps.csv"}
            if self.mode == "overfit"
            else {
                "health": "debug/health/epochs.csv",
                "probes": "debug/probes/summary.csv",
                "deep_probes": "debug/deep_probes/summary.csv",
                "evaluation": "debug/evaluation/summary.csv",
                "augmentation": "debug/augmentation/epochs.csv",
            }
        )
        for name in ("activations", "module_updates", "gradient_conflict"):
            tables[name] = f"debug/{name}/summary.csv"
        root = self.run / "debug" / "history"
        root.mkdir(parents=True, exist_ok=True)
        for name, relative in tables.items():
            previous = []
            if self.parent is not None:
                path = self.parent / "debug" / "history" / (name + ".csv")
                if not path.is_file():
                    path = self.parent / relative
                try:
                    previous = _read_table(
                        path, self.data["parent"]["run_id"], self.unit, self.completed
                    )
                except (OSError, ValueError, TypeError, KeyError, csv.Error):
                    self._warn(f"Skipped invalid parent table {name}")
            current = _read_table(
                self.run / relative, self.run.name, self.unit, self.segment["last"]
            )
            if self.mode == "overfit" and previous and int(previous[-1]["step"]) == self.completed:
                current = [r for r in current if int(r["step"]) > self.completed]
            rows = previous + current
            if rows:
                fields = dict.fromkeys(k for row in rows for k in row)
                with (root / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(fields))
                    writer.writeheader()
                    writer.writerows(rows)
        self._write()
