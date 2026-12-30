"""Shared HTTP download (single-stream & multi-threaded Range), resume, retry, and streaming tar helpers."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Iterable

import requests
from tqdm import tqdm

DEFAULT_TIMEOUT = 30
DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MB stream buffer
DEFAULT_RANGE_PART_MB = 16  # 16 MB per Range task for dynamic multi-threaded download
DEFAULT_USER_AGENT = "MR-SR-Dataset-Downloader/1.1"


def ensure_dir(path: Path) -> Path:
    """Create directory if missing and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def verify_md5(file_path: Path, expected_md5: str) -> bool:
    """Return True if file MD5 matches expected_md5 (case-insensitive)."""
    h = hashlib.md5()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(DEFAULT_CHUNK_SIZE), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_md5.lower()


def _probe_range_support(
    url: str, headers: dict[str, str], timeout: int
) -> tuple[bool, int | None]:
    """Probe whether server supports HTTP 206 Range and return total file size."""
    probe_headers = dict(headers)
    probe_headers["Range"] = "bytes=0-0"
    try:
        with requests.get(
            url, headers=probe_headers, stream=True, timeout=timeout, allow_redirects=True
        ) as resp:
            if resp.status_code == 206:
                content_range = resp.headers.get("Content-Range", "")
                if "/" in content_range:
                    total_str = content_range.rsplit("/", 1)[-1].strip()
                    if total_str.isdigit():
                        return True, int(total_str)
    except Exception:
        pass
    return False, None


def _download_range_chunk(
    url: str,
    start: int,
    end: int,
    chunk_path: Path,
    *,
    headers: dict[str, str],
    retries: int,
    timeout: int,
    pbar: tqdm,
    pbar_lock: threading.Lock,
) -> Path:
    """Download a single [start, end] byte range into chunk_path with retries."""
    expected_len = end - start + 1
    if chunk_path.exists() and chunk_path.stat().st_size == expected_len:
        return chunk_path

    tmp_path = chunk_path.with_suffix(".tmp")
    for attempt in range(1, retries + 1):
        written = 0
        try:
            req_headers = dict(headers)
            req_headers["Range"] = f"bytes={start}-{end}"
            with requests.get(
                url,
                headers=req_headers,
                stream=True,
                timeout=timeout,
                allow_redirects=True,
            ) as resp:
                if resp.status_code != 206:
                    raise RuntimeError(f"Expected HTTP 206 for range {start}-{end}, got {resp.status_code}")
                with tmp_path.open("wb") as f:
                    for buf in resp.iter_content(chunk_size=256 * 1024):
                        if buf:
                            f.write(buf)
                            n = len(buf)
                            written += n
                            with pbar_lock:
                                pbar.update(n)

            if written != expected_len:
                raise IOError(f"Incomplete chunk {chunk_path.name}: got {written}/{expected_len} bytes")

            tmp_path.replace(chunk_path)
            return chunk_path
        except Exception as exc:
            if written > 0:
                with pbar_lock:
                    pbar.update(-written)
            tmp_path.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"Chunk {chunk_path.name} ({start}-{end}) failed: {exc}") from exc
            time.sleep(min(2 * attempt, 10))

    return chunk_path


def _download_file_multithreaded(
    url: str,
    dest: Path,
    total_size: int,
    *,
    workers: int,
    expected_md5: str | None,
    retries: int,
    timeout: int,
    headers: dict[str, str],
    part_mb: int = DEFAULT_RANGE_PART_MB,
) -> Path:
    """Download a large file using multi-threaded HTTP Range chunks with per-chunk resume."""
    chunks_dir = ensure_dir(dest.with_suffix(dest.suffix + ".chunks"))
    part_bytes = part_mb * 1024 * 1024

    ranges: list[tuple[int, int, int, Path]] = []
    idx = 0
    pos = 0
    while pos < total_size:
        end = min(pos + part_bytes - 1, total_size - 1)
        chunk_path = chunks_dir / f"chunk_{idx:05d}.bin"
        ranges.append((idx, pos, end, chunk_path))
        pos = end + 1
        idx += 1

    already_done_bytes = 0
    pending: list[tuple[int, int, int, Path]] = []
    for item in ranges:
        _, s, e, cpath = item
        expected_len = e - s + 1
        if cpath.exists() and cpath.stat().st_size == expected_len:
            already_done_bytes += expected_len
        else:
            pending.append(item)

    pbar_lock = threading.Lock()
    print(
        f"[MULTI] {dest.name}: {total_size / (1024**3):.2f} GB | "
        f"{len(ranges)} chunks ({part_mb} MB) | workers={workers} | "
        f"resumed={already_done_bytes / (1024**2):.1f} MB"
    )

    with tqdm(
        total=total_size,
        initial=already_done_bytes,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        desc=f"{dest.name} (x{workers})",
    ) as pbar:
        if pending:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        _download_range_chunk,
                        url,
                        s,
                        e,
                        cpath,
                        headers=headers,
                        retries=retries,
                        timeout=timeout,
                        pbar=pbar,
                        pbar_lock=pbar_lock,
                    )
                    for _, s, e, cpath in pending
                ]
                for fut in as_completed(futures):
                    fut.result()

    # Merge chunks sequentially into .part then atomically rename to dest
    part_path = dest.with_suffix(dest.suffix + ".part")
    print(f"[MERGE] Assembling {len(ranges)} chunks -> {dest.name}")
    with part_path.open("wb") as out_f:
        for _, _, _, cpath in ranges:
            with cpath.open("rb") as in_f:
                shutil.copyfileobj(in_f, out_f, length=4 * 1024 * 1024)

    if expected_md5 and not verify_md5(part_path, expected_md5):
        part_path.unlink(missing_ok=True)
        shutil.rmtree(chunks_dir, ignore_errors=True)
        raise ValueError(f"MD5 verification failed for {dest.name}")

    part_path.replace(dest)
    shutil.rmtree(chunks_dir, ignore_errors=True)
    return dest


def download_file(
    url: str,
    dest: Path,
    *,
    expected_md5: str | None = None,
    retries: int = 4,
    timeout: int = DEFAULT_TIMEOUT,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    headers: dict[str, str] | None = None,
    workers: int = 8,
) -> Path:
    """Download a file with multi-threaded Range acceleration (if supported) or single-stream resume."""
    ensure_dir(dest.parent)
    if dest.exists():
        if expected_md5 is None or verify_md5(dest, expected_md5):
            print(f"[SKIP] Already exists: {dest}")
            return dest
        print(f"[WARN] MD5 mismatch on existing file, re-downloading: {dest}")
        dest.unlink()

    req_headers = {"User-Agent": DEFAULT_USER_AGENT}
    if headers:
        req_headers.update(headers)

    if workers > 1:
        supports_range, total_size = _probe_range_support(url, req_headers, timeout=timeout)
        if supports_range and total_size is not None and total_size >= DEFAULT_RANGE_PART_MB * 1024 * 1024:
            return _download_file_multithreaded(
                url,
                dest,
                total_size,
                workers=workers,
                expected_md5=expected_md5,
                retries=retries,
                timeout=timeout,
                headers=req_headers,
            )

    part_path = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, retries + 1):
        try:
            existing_size = part_path.stat().st_size if part_path.exists() else 0
            attempt_headers = dict(req_headers)
            if existing_size > 0:
                attempt_headers["Range"] = f"bytes={existing_size}-"

            with requests.get(
                url,
                headers=attempt_headers,
                stream=True,
                timeout=timeout,
                allow_redirects=True,
            ) as resp:
                if resp.status_code == 416:
                    part_path.replace(dest)
                    return dest
                resp.raise_for_status()

                if resp.status_code == 200 and existing_size > 0:
                    existing_size = 0
                    mode = "wb"
                else:
                    mode = "ab" if existing_size > 0 else "wb"

                content_length = resp.headers.get("Content-Length")
                total_size = (
                    existing_size + int(content_length)
                    if content_length and content_length.isdigit()
                    else None
                )

                with (
                    part_path.open(mode) as f,
                    tqdm(
                        total=total_size,
                        initial=existing_size,
                        unit="B",
                        unit_scale=True,
                        unit_divisor=1024,
                        desc=dest.name,
                    ) as pbar,
                ):
                    for chunk in resp.iter_content(chunk_size=chunk_size):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))

            if expected_md5 and not verify_md5(part_path, expected_md5):
                part_path.unlink(missing_ok=True)
                raise ValueError(f"MD5 verification failed for {dest.name}")

            part_path.replace(dest)
            return dest

        except Exception as exc:
            print(f"[WARN] Attempt {attempt}/{retries} failed for {url}: {exc}")
            if attempt == retries:
                raise
            time.sleep(min(2 * attempt, 10))

    return dest


def _safe_extract_member(
    tf: tarfile.TarFile, member: tarfile.TarInfo, dest_dir: Path
) -> Path | None:
    """Safely extract a single regular file member without path traversal."""
    if not member.isfile():
        return None
    rel_parts = [p for p in Path(member.name).parts if p not in ("", ".", "..", "/")]
    if not rel_parts:
        return None
    target = dest_dir.joinpath(*rel_parts)
    ensure_dir(target.parent)
    src = tf.extractfile(member)
    if src is None:
        return None
    with src, target.open("wb") as dst:
        while True:
            buf = src.read(DEFAULT_CHUNK_SIZE)
            if not buf:
                break
            dst.write(buf)
    return target


def stream_extract_tar_samples(
    url: str,
    dest_dir: Path,
    *,
    tar_mode: str = "r|",
    max_groups: int = 2,
    group_key_fn: Callable[[str], str | None],
    file_filter_fn: Callable[[str], bool] | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> list[Path]:
    """Stream an HTTP .tar or .tar.gz archive and extract only the first N groups."""
    ensure_dir(dest_dir)
    extracted: list[Path] = []
    seen_groups: list[str] = []

    headers = {"User-Agent": DEFAULT_USER_AGENT}
    with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        resp.raw.decode_content = False
        with tarfile.open(fileobj=resp.raw, mode=tar_mode) as tf:
            for member in tf:
                if not member.isfile():
                    continue
                if file_filter_fn is not None and not file_filter_fn(member.name):
                    continue
                group = group_key_fn(member.name)
                if group is None:
                    continue
                if group not in seen_groups:
                    if len(seen_groups) >= max_groups:
                        break
                    seen_groups.append(group)

                out_path = _safe_extract_member(tf, member, dest_dir)
                if out_path is not None:
                    extracted.append(out_path)
                    print(f"[SAMPLE] Extracted ({group}): {out_path.name}")

    return extracted


def extract_tar_archive(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a full local .tar or .tar.gz archive."""
    ensure_dir(dest_dir)
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            _safe_extract_member(tf, member, dest_dir)


def get_hf_base_url() -> str:
    """Return Hugging Face base URL, respecting HF_ENDPOINT mirror if set."""
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    return endpoint


def write_manifest(dest_dir: Path, lines: Iterable[str], filename: str = "manifest.txt") -> Path:
    """Save a simple text manifest listing downloaded files."""
    manifest = dest_dir / filename
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest
