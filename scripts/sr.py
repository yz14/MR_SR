"""Run from the repository root with python -m scripts.sr --help."""

import argparse
import json
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch

from src.data.volumes import audit, load_volume, read_datasets, read_manifest, select
from src.evaluation import evaluate, patient_key, pilot, predict
from src.experiment import check_holdout, fit, restore, write_report
from src.metrics import paired_nrmse
from src.models import MODELS
from src.operators import Sampling
from src.probes import probe
from src.training import TrainConfig


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="In-plane SR experiments")
    commands = root.add_subparsers(dest="action", required=True)
    train = commands.add_parser("train", help="train on train, select on val")
    check = commands.add_parser("audit", help="inspect grid and round-trip error")
    dev = commands.add_parser("pilot", help="development-only upper bound and path oracle")
    test = commands.add_parser("eval", help="score a frozen model or the lifted input")
    infer = commands.add_parser("infer", help="reconstruct an LR .npy file without HR")
    probe_cmd = commands.add_parser("probe", help="measure synthetic edge and line responses")
    compare = commands.add_parser("compare", help="pair two eval reports by patient")
    compare.add_argument("--reference", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--seed", type=int, default=28)
    compare.add_argument("--out", type=Path, required=True)
    for command in (train, check, dev, test, infer, probe_cmd):
        command.add_argument(
            "--out",
            type=Path,
            required=True,
            help="run directory for train, .npy for infer, JSON otherwise",
        )
        command.add_argument(
            "--family", choices=("F", "B", "M"), help="default from checkpoint or F"
        )
        command.add_argument("--scale", type=int, nargs=2, metavar=("SX", "SY"))
        command.add_argument("--phase", type=float, default=0.0, help="M smooth phase amplitude")
        command.add_argument("--threads", type=int, default=1)
    for command in (train, check, dev, test):
        sources = command.add_mutually_exclusive_group(required=True)
        sources.add_argument("--manifest", type=Path, help="legacy CSV input")
        sources.add_argument("--datasets", nargs="+", help="dataset directories to combine")
        command.add_argument("--datasets-root", type=Path, default=Path("datasets"))
        command.add_argument("--root", type=Path, default=Path("data/raw"))
        command.add_argument("--modality", help="use one sequence, e.g. T1")
        command.add_argument("--central", type=int, help="only N central slices, for smoke tests")
    for command in (train, dev, test, infer, probe_cmd):
        command.add_argument("--device", default="cpu")
    for command in (train, dev, test, infer):
        command.add_argument("--batch-size", type=int, default=1)
    for command in (test, infer, probe_cmd):
        command.add_argument(
            "--checkpoint",
            type=Path,
            required=command is infer,
            help="omit for the no-training lift baseline",
        )
        command.add_argument(
            "--unconstrained",
            action="store_true",
            help="bypass learned residual projections (M stress test)",
        )
    check.add_argument(
        "--split", choices=("train", "valid", "val", "test", "ood_test"), default="train"
    )
    test.add_argument("--split", choices=("valid", "val", "test", "ood_test"), default="val")
    train.add_argument("--model", choices=MODELS, default="ip001")
    train.add_argument("--width", type=int, default=32)
    train.add_argument("--depth", type=int, default=4)
    train.add_argument("--epochs", type=int, default=1)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--seed", type=int, default=28)
    train.add_argument(
        "--noise-max",
        type=float,
        help="max LR noise sigma relative to slice peak (datasets: .01, CSV: 0)",
    )
    geometry = train.add_mutually_exclusive_group()
    geometry.add_argument(
        "--train-scales",
        type=int,
        nargs="+",
        default=(),
        help="draw one isotropic scale per volume",
    )
    geometry.add_argument(
        "--swap-axes", action="store_true", help="randomly transpose anisotropic scales"
    )
    train.add_argument("--patch", type=int, help="aligned square training crop after degradation")
    train.add_argument("--auxiliary", type=float, default=0.1)
    train.add_argument("--dual-only", action="store_true", help="ablate single-axis augmentation")
    train.add_argument("--init", type=Path, help="mean checkpoint for adaptive warm-start")
    dev.add_argument("--baseline", type=Path, required=True)
    dev.add_argument("--relay", type=Path, help="omit to measure just the baseline error budget")
    dev.add_argument("--block", type=int, default=16)
    infer.add_argument("--input", type=Path, required=True)
    infer.add_argument(
        "--spacing", type=float, nargs=2, default=(1.0, 1.0), metavar=("HR_DX", "HR_DY")
    )
    probe_cmd.add_argument("--pixel-mm", type=float, default=0.6)
    return root


def infer_array(args, model, op, policy=None):
    if args.input.resolve() == args.out.resolve() or args.out.suffix != ".npy":
        raise ValueError("Use a separate .npy output file")
    array = np.load(args.input, allow_pickle=False)
    if np.iscomplexobj(array) or array.ndim not in (2, 3) or min(array.shape) < 1:
        raise ValueError("Expected real-valued LR [H,W] or [S,H,W]")
    if min(args.spacing) <= 0:
        raise ValueError("Spacing must be positive")
    low = torch.from_numpy(array.astype(np.float32)).reshape(-1, 1, *array.shape[-2:])
    output = predict(
        model, low, op, tuple(args.spacing), args.batch_size, hard=not args.unconstrained,
        policy=policy,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, output[0, 0].numpy() if array.ndim == 2 else output[:, 0].numpy())


def main(argv=None) -> None:
    args = parser().parse_args(argv)
    if args.action == "compare":
        a, b = (
            json.loads(path.read_text(encoding="utf-8"))
            for path in (args.reference, args.candidate)
        )
        report = paired_nrmse(a, b, args.seed)
        write_report(args.out, report)
        print(json.dumps(report["summary"]))
        return
    torch.set_num_threads(args.threads)
    if getattr(args, "batch_size", 1) < 1:
        raise ValueError("Batch size must be positive")
    action = args.action
    if hasattr(args, "manifest"):
        cases = (
            read_datasets(args.datasets_root, args.datasets, args.modality)
            if args.datasets
            else read_manifest(args.manifest, args.root, args.modality)
        )
    details = {}
    model = None
    if action == "pilot":
        model, details = restore(args.baseline, args.device)
        if details["model"]["name"] not in ("plain", "direct"):
            raise ValueError("Pilot requires a plain or direct baseline")
    elif getattr(args, "checkpoint", None):
        model, details = restore(args.checkpoint, args.device)
    trained = details.get("sampling", asdict(Sampling()))
    sx, sy = args.scale or (trained["sx"], trained["sy"])
    family = args.family or trained["family"]
    cutoff = trained.get("cutoff", 1.0) if family == "F" else 1.0
    op = Sampling(family, sx, sy, args.phase, cutoff)
    if action == "train":
        if args.noise_max is None:
            args.noise_max = 0.01 if args.datasets else 0.0
        args.train_scales = tuple(args.train_scales)
        config = TrainConfig(
            **{f.name: vars(args)[f.name] for f in fields(TrainConfig) if f.name in vars(args)}
        )
        spec = dict(name=args.model, width=args.width, depth=args.depth)
        fit(cases, op, spec, config, args.out, args.device, args.init)
        return
    if action in ("infer", "eval"):
        from src.inference import restore_policy

        policy = restore_policy(details, args.device)
    if action == "infer":
        infer_array(args, model, op, policy)
        return

    report = {
        "sampling": op.spec(),
        "origin_xy": op.origin,
        "checkpoint": details,
        "action": action,
        "threads": args.threads,
    }
    if action in ("eval", "pilot", "audit"):
        split = getattr(args, "split", "val")
        if split == "valid":
            split = "val"
        selected = select(cases, split)
        report.update(
            split=split, central=args.central, modality=args.modality, datasets=args.datasets
        )
        if details:
            check_holdout(details, selected)
    if action != "audit":
        report.update(device=args.device, batch_size=getattr(args, "batch_size", 1))
    if action == "audit":
        report["sequences"] = [
            dict(
                subject=patient_key(case.subject),
                modality=case.modality,
                **audit(load_volume(case, args.central), op),
            )
            for case in selected
        ]
    elif action == "pilot":
        relay = None
        if args.relay:
            relay, info = restore(args.relay, args.device)
            check_holdout(info, selected)
            if info["sampling"] != details["sampling"]:
                raise ValueError("Use checkpoints from the same degradation for the pilot")
            report["relay"] = info
        report.update(block=args.block, development_only=True)
        report.update(pilot(model, relay, selected, op, args.block, args.batch_size, args.central))
    elif action == "eval":
        report["hard"] = not args.unconstrained
        report.update(
            evaluate(
                model, selected, op, args.batch_size, args.central,
                hard=report["hard"], policy=policy,
            )
        )
    elif action == "probe":
        report.update(pixel_mm=args.pixel_mm, hard=not args.unconstrained)
        report["synthetic"] = probe(model, op, args.pixel_mm, report["hard"])
    write_report(args.out, report)
    print(json.dumps(report.get("mean", {"output": str(args.out)}), ensure_ascii=False))


if __name__ == "__main__":
    main()
