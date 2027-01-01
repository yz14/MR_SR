"""Execute validated experiments with the same training loop as the original CLI."""

import random
import sys
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from ..config import LoadedConfig
from ..experiment import fit, write_report
from ..optimization import deterministic_scope
from .preflight import check_device, check_training, resolve_cases
from .records import allocate, epoch_report, index_run, snapshot


class _Tee:
    def __init__(self, stream):
        self.console, self.stream = sys.stdout, stream

    def write(self, text: str) -> int:
        self.console.write(text)
        return self.stream.write(text)

    def flush(self) -> None:
        self.console.flush()
        self.stream.flush()


def execute(loaded: LoadedConfig, *, check: bool = False) -> Path | None:
    # Keep Python and NumPy transforms reproducible without saving the caller's
    # unrelated random streams in snapshots or leaking resumed states to it.
    seed = loaded.settings.experiment.seed
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        random.seed(seed)
        np.random.seed(np.random.SeedSequence(seed).generate_state(4))
        with deterministic_scope(loaded.settings.runtime.deterministic):
            return _execute(loaded, check=check)
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def _execute(loaded: LoadedConfig, *, check: bool) -> Path | None:
    cfg = loaded.settings
    torch.set_num_threads(cfg.runtime.threads)
    check_device(cfg.runtime.device)
    cases = resolve_cases(cfg)
    overfit = cfg.experiment.mode == "overfit"
    if overfit:
        from ..diagnostics.overfit import run_overfit
    if check:
        if overfit:
            run_overfit(cfg, cases, output=None)
        else:
            check_training(cfg, cases)
        return None

    run = allocate(cfg)
    print(f"Run directory: {run}", flush=True)
    state = {"status": "running", "started_at": datetime.now(timezone.utc).isoformat()}
    if overfit:
        state["mode"] = "overfit"
    write_report(run / "status.json", state)
    metrics = {}
    with (
        (run / "training.log").open("w", encoding="utf-8") as log,
        redirect_stdout(_Tee(log)),
    ):
        try:
            snapshot(run, loaded, cases)
            trace = None
            if cfg.debug.lineage.enabled:
                from .lineage import RunLineage

                trace = RunLineage(run, cfg)
            if overfit:
                metrics = run_overfit(cfg, cases, run, trace=trace)
                state["status"] = "completed"
                return run
            init = (
                Path(cfg.model.init_checkpoint) if cfg.model.init_checkpoint else None
            )
            fit(
                cases,
                cfg.degradation.sampling(),
                cfg.model.spec(),
                cfg.train_config(),
                run,
                cfg.runtime.device,
                init,
                cfg.optimization(),
                cfg.checkpoint.policy(),
                cfg.data.prefetch,
                cfg.debug.input_pairs,
                cfg.debug,
                trace,
                cfg.inference,
            )
            metrics = epoch_report(run, cfg.optimizer.lr)
            state["status"] = "completed"
            print(
                f"Best epoch {metrics['best_epoch']}, val_fg_nrmse={metrics['val_fg_nrmse']:.6f}"
            )
        except (Exception, KeyboardInterrupt) as exc:
            state["status"] = (
                "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            )
            state["error_type"] = type(exc).__name__
            print(f"Run {state['status']} ({state['error_type']})")
            raise
        finally:
            state["finished_at"] = datetime.now(timezone.utc).isoformat()
            write_report(run / "status.json", {**state, **metrics})
            if not overfit:
                try:
                    index_run(run, cfg, state["status"], metrics)
                except (OSError, ValueError) as exc:
                    # A locked spreadsheet must not hide a training exception.
                    if state["status"] == "completed":
                        raise
                    print(f"Could not update experiments.csv: {exc}", file=sys.stderr)
    return run
