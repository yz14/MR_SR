"""Zero-dependency network & speed check for open-access MRI SR dataset sources.

Measures latency (TTFB) and real streaming download speed (first N MB) for each
official dataset source, checks disk space and proxy env vars, and recommends
the fastest server download command.

Usage:
    python scripts/download/check_network.py
    python scripts/download/check_network.py --probe-mb 4 --timeout 15
    HF_ENDPOINT=<your-mirror-url> python scripts/download/check_network.py
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

USER_AGENT = "MR-SR-Network-Check/1.0"
CHUNK_SIZE = 128 * 1024  # 128 KB

M4RAW_SAMPLE_REL = "datasets/mylyu/M4Raw_brain/resolve/v1.6.0/multicoil_train/2022061003_T201.h5"


@dataclass
class ProbeTarget:
    name: str
    dataset: str
    url: str
    approx_full_gb: float
    is_zenodo_api: bool = False


def build_targets(hf_mirror: str | None = None) -> list[ProbeTarget]:
    targets = [
        ProbeTarget(
            name="IXI (Imperial UK)",
            dataset="ixi",
            url="https://biomedic.doc.ic.ac.uk/brain-development/downloads/IXI/IXI-T1.tar",
            approx_full_gb=15.0,
        ),
        ProbeTarget(
            name="M4Raw (HuggingFace Official)",
            dataset="m4raw_hf",
            url=f"https://huggingface.co/{M4RAW_SAMPLE_REL}",
            approx_full_gb=28.0,
        ),
    ]

    mirror = (hf_mirror or os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/")
    if mirror and mirror != "https://huggingface.co":
        targets.append(
            ProbeTarget(
                name="M4Raw (Custom HF_ENDPOINT)",
                dataset="m4raw_hf_mirror",
                url=f"{mirror}/{M4RAW_SAMPLE_REL}",
                approx_full_gb=28.0,
            )
        )

    targets.extend(
        [
            ProbeTarget(
                name="M4Raw (Zenodo Official)",
                dataset="m4raw_zenodo",
                url="https://zenodo.org/api/records/8056074",
                approx_full_gb=28.0,
                is_zenodo_api=True,
            ),
            ProbeTarget(
                name="OASIS-1 (WUSTL Direct)",
                dataset="oasis1",
                url="https://download.nrg.wustl.edu/data/oasis_cross-sectional_disc1.tar.gz",
                approx_full_gb=18.0,
            ),
            ProbeTarget(
                name="CC-359 (GitHub CONP)",
                dataset="cc359",
                url="https://github.com/conpdatasets/conp-dataset",
                approx_full_gb=90.0,
            ),
        ]
    )
    return targets


@dataclass
class ProbeResult:
    target: ProbeTarget
    ok: bool
    status: str
    ttfb_ms: float | None = None
    speed_mb_s: float | None = None
    bytes_read: int = 0
    error: str = ""


def _resolve_zenodo_first_file(api_url: str, timeout: int) -> str:
    req = urllib.request.Request(api_url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    files = data.get("files", [])
    if not files:
        raise RuntimeError("No files found in Zenodo record 8056074")
    return files[0]["links"]["self"]


def probe_target(target: ProbeTarget, probe_bytes: int, timeout: int) -> ProbeResult:
    url = target.url
    try:
        if target.is_zenodo_api:
            url = _resolve_zenodo_first_file(url, timeout=timeout)

        headers = {"User-Agent": USER_AGENT}
        if target.dataset != "cc359":
            headers["Range"] = f"bytes=0-{probe_bytes - 1}"

        req = urllib.request.Request(url, headers=headers)
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ttfb_ms = (time.perf_counter() - t0) * 1000.0
            code = getattr(resp, "status", 200)

            t_dl_start = time.perf_counter()
            total = 0
            while total < probe_bytes:
                chunk = resp.read(min(CHUNK_SIZE, probe_bytes - total))
                if not chunk:
                    break
                total += len(chunk)
            elapsed = max(time.perf_counter() - t_dl_start, 1e-6)

        speed_mb_s = (total / (1024 * 1024)) / elapsed if total > 0 else 0.0
        return ProbeResult(
            target=target,
            ok=True,
            status=f"HTTP {code}",
            ttfb_ms=ttfb_ms,
            speed_mb_s=speed_mb_s,
            bytes_read=total,
        )
    except urllib.error.HTTPError as e:
        return ProbeResult(target=target, ok=False, status=f"HTTP {e.code}", error=str(e.reason))
    except Exception as e:
        return ProbeResult(target=target, ok=False, status="FAIL", error=f"{type(e).__name__}: {e}")


def format_eta(approx_gb: float, speed_mb_s: float | None) -> str:
    if not speed_mb_s or speed_mb_s <= 0.01:
        return "-"
    secs = (approx_gb * 1024.0) / speed_mb_s
    if secs < 60:
        return f"~{secs:.0f}s"
    mins = secs / 60.0
    if mins < 60:
        return f"~{mins:.0f}m"
    return f"~{mins / 60.0:.1f}h"


def print_environment(check_dir: Path) -> None:
    usage = shutil.disk_usage(check_dir)
    free_gb = usage.free / (1024**3)
    total_gb = usage.total / (1024**3)
    proxies = {
        k: os.environ[k]
        for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "HF_ENDPOINT")
        if os.environ.get(k)
    }
    print("================ Environment Check ================")
    print(f"Directory : {check_dir.resolve()}")
    print(f"Disk Free : {free_gb:.1f} GB / {total_gb:.1f} GB")
    print(f"Proxies   : {proxies if proxies else 'None'}")
    print(f"DataLad   : {'Installed' if shutil.which('datalad') else 'Not installed'}")
    print()


def print_recommendations(results: list[ProbeResult], custom_mirror: str | None) -> None:
    by_ds = {r.target.dataset: r for r in results}
    print("\n================ Recommendation ================")

    m4_candidates = [
        ("huggingface", None, by_ds.get("m4raw_hf")),
        ("huggingface", custom_mirror, by_ds.get("m4raw_hf_mirror")),
        ("zenodo", None, by_ds.get("m4raw_zenodo")),
    ]
    valid_m4 = [c for c in m4_candidates if c[2] and c[2].ok and (c[2].speed_mb_s or 0) > 0]
    valid_m4.sort(key=lambda c: c[2].speed_mb_s or 0.0, reverse=True)

    enabled_datasets: list[str] = []
    if by_ds["ixi"].ok:
        enabled_datasets.append("ixi")
    else:
        print(f"[WARN] IXI unreachable ({by_ds['ixi'].error}); check proxy or firewall.")

    m4_backend = "huggingface"
    chosen_endpoint: str | None = None
    if valid_m4:
        m4_backend, chosen_endpoint, best_r = valid_m4[0]
        enabled_datasets.append("m4raw")
        print(
            f"[OK]   Fastest M4Raw source: {best_r.target.name} "
            f"({best_r.speed_mb_s:.2f} MB/s)"
        )
    else:
        print("[WARN] All M4Raw sources failed; consider setting HF_ENDPOINT or proxy.")

    if by_ds["oasis1"].ok:
        enabled_datasets.append("oasis1")
    else:
        print(f"[WARN] OASIS-1 unreachable ({by_ds['oasis1'].error}).")

    if enabled_datasets:
        print("\nSuggested command for tmux:")
        if chosen_endpoint:
            print(f"  export HF_ENDPOINT={chosen_endpoint}")
        cmd = (
            f"  python -u scripts/download/run_download.py "
            f"--datasets {' '.join(enabled_datasets)} "
            f"--mode full --ixi-modalities T1 T2 PD "
            f"--m4raw-backend {m4_backend} --out-dir ./data/raw"
        )
        print(cmd)


def main() -> None:
    parser = argparse.ArgumentParser(description="Test server connectivity & download speed for MRI datasets.")
    parser.add_argument("--probe-mb", type=float, default=2.0, help="MB to stream per source (default: 2.0).")
    parser.add_argument("--timeout", type=int, default=15, help="Per-request timeout in seconds (default: 15).")
    parser.add_argument("--dir", type=Path, default=Path("."), help="Directory to check free disk space.")
    parser.add_argument(
        "--hf-mirror",
        type=str,
        default=None,
        help="Optional custom Hugging Face mirror base URL to benchmark alongside official HF.",
    )
    args = parser.parse_args()

    print_environment(args.dir)
    custom_mirror = (args.hf_mirror or os.environ.get("HF_ENDPOINT") or "").strip().rstrip("/") or None
    targets = build_targets(hf_mirror=custom_mirror)
    probe_bytes = max(int(args.probe_mb * 1024 * 1024), 256 * 1024)

    print(f"Probing {len(targets)} endpoints ({args.probe_mb:.1f} MB streaming test each)...\n")
    results: list[ProbeResult] = []
    header = f"{'Source':<30} | {'Status':<10} | {'TTFB':>8} | {'Speed':>11} | {'Est. Full':>9}"
    print(header)
    print("-" * len(header))

    for target in targets:
        res = probe_target(target, probe_bytes=probe_bytes, timeout=args.timeout)
        results.append(res)
        ttfb_str = f"{res.ttfb_ms:.0f} ms" if res.ttfb_ms is not None else "-"
        if target.dataset == "cc359":
            spd_str = "(HTML)" if res.ok else "-"
            eta_str = "DataLad" if res.ok else "-"
        else:
            spd_str = f"{res.speed_mb_s:.2f} MB/s" if res.speed_mb_s is not None else "-"
            eta_str = format_eta(target.approx_full_gb, res.speed_mb_s)
        print(f"{target.name:<30} | {res.status:<10} | {ttfb_str:>8} | {spd_str:>11} | {eta_str:>9}")
        if not res.ok:
            print(f"   -> {res.error}")

    print_recommendations(results, custom_mirror=custom_mirror)


if __name__ == "__main__":
    main()
