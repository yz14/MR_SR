"""Shared streaming file transfer over an existing OpenSSH host alias.

This module also runs in memory under the remote system Python. Keep it stdlib-only.
Only the receiver creates files. JSON is used for the manifest, file data is binary.
"""

import hashlib
import json
import os
import re
import shlex
import stat
import subprocess
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

HOST = "gpu"
REMOTE_PROJECT = "/home/sdyfy/projects/yzhen/MR_SR"
CHUNK = 1024 * 1024
SKIP_DIRS = {
    "__pycache__",
    "venv",
    "node_modules",
    "datasets",
    "runs",
    "docs",
    "logs",
    "results",
    "outputs",
    "checkpoints",
    "cache",
}


def parts(name):
    """Use portable relative paths, including when the receiver is on Windows."""
    items = name.split("/")
    for item in items:
        if (
            not item
            or item.endswith((".", " "))
            or re.search(r'[\x00-\x1f\\:*?"<>|]', item)
            or re.match(r"(?i)^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)", item)
        ):
            raise ValueError(f"Unsafe or non-portable relative path: {name!r}")
    return items


def code_allowed(name, configs):
    items = parts(name)
    if name == "main.py":
        return True
    if len(items) < 2 or any(p.startswith(".") or p.lower() in SKIP_DIRS for p in items):
        return False
    if items[0] in ("src", "scripts"):
        return name.endswith(".py") and name != "scripts/server_transfer.py"
    return configs and items[0] == "configs" and name.endswith(".json")


def _linked(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def checked(root, name):
    path = root
    for component in parts(name):
        path = path / component
        if _linked(path):
            raise ValueError(f"Refusing a symlink or junction: {path}")
    return path


def _walk(folder, *, code):
    for entry in sorted(folder.iterdir()):
        if code and (entry.name.startswith(".") or entry.name.lower() in SKIP_DIRS):
            continue
        if _linked(entry):
            print(f"Skipping link: {entry}", file=sys.stderr)
        elif entry.is_dir():
            yield from _walk(entry, code=code)
        elif entry.is_file():
            yield entry


def code_files(root, configs):
    main = checked(root, "main.py")
    if not main.is_file() or not checked(root, "src").is_dir():
        raise ValueError("Expected main.py and src/ at the project root")
    yield main
    for dirname in ("src", "scripts", "configs") if configs else ("src", "scripts"):
        folder = checked(root, dirname)
        for path in _walk(folder, code=True):
            name = path.relative_to(root).as_posix()
            if not code_allowed(name, configs):
                continue
            if dirname == "configs" and name != "configs/experiment.schema.json":
                obj = json.loads(path.read_text(encoding="utf-8-sig"))
                if not isinstance(obj, dict) or not ("experiment" in obj or "extends" in obj):
                    print(f"Skipping non-experiment JSON: {name}", file=sys.stderr)
                    continue
            yield path


def result_allowed(name, run, skip_checkpoints):
    parts(name)
    if run and not name.startswith(run + "/"):
        return False
    if name.lower().endswith((".tmp", ".lock", ".part")):
        return False
    return not (skip_checkpoints and name.lower().endswith((".pt", ".pth", ".ckpt")))


def result_files(root, run, skip_checkpoints):
    if _linked(root):
        raise ValueError(f"Refusing linked results root: {root}")
    folder = checked(root, run) if run else root
    if not folder.is_dir():
        raise ValueError(f"No such result directory: {folder}. Check experiment.output_root.")
    for path in _walk(folder, code=False):
        if result_allowed(path.relative_to(root).as_posix(), run, skip_checkpoints):
            yield path


def _digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while data := stream.read(CHUNK):
            digest.update(data)
    return digest.hexdigest()


def _manifest(root, files):
    items = {}
    for file in files:
        name = file.relative_to(root).as_posix()
        parts(name)
        size = file.stat().st_size
        items[name] = [size, _digest(file)]
    return items


def _write(out, message):
    out.write(json.dumps(message, separators=(",", ":")).encode("ascii") + b"\n")
    out.flush()


def _read(stream):
    line = stream.readline()
    if not line:
        raise EOFError("Transfer interrupted. Check the SSH error above.")
    return json.loads(line)


def _show(changes, manifest, dry_run):
    for name, action in changes.items():
        if dry_run or action == "replace":
            print(f"  {action:7} {name}")
    size = sum(manifest[name][0] for name in changes)
    replacements = sum(action == "replace" for action in changes.values())
    print(
        f"{'Preview' if dry_run else 'Plan'}: {len(changes)} files, "
        f"{size:,} bytes, {len(manifest)-len(changes)} unchanged",
        flush=True,
    )
    if changes:
        print(f"  Add {len(changes) - replacements}, replace {replacements}", flush=True)


def _copy(stream, out, size):
    digest = hashlib.sha256()
    while size:
        data = stream.read(min(CHUNK, size))
        if not data:
            raise EOFError("Incomplete file. Retry the transfer.")
        out.write(data)
        digest.update(data)
        size -= len(data)
    return digest.hexdigest()


def send(root, files, stream, out, *, dry_run, local):
    manifest = _manifest(root, files)
    _write(out, manifest)
    changes = _read(stream)
    if changes is None:
        return
    if not isinstance(changes, dict) or not changes.keys() <= manifest.keys():
        raise ValueError("Invalid file selection from receiver")
    if local:
        _show(changes, manifest, dry_run)
    if dry_run:
        return
    for name in changes:
        size, digest = manifest[name]
        source = checked(root, name)
        with source.open("rb") as handle:
            if _copy(handle, out, size) != digest or handle.read(1):
                raise ValueError(f"Source changed during transfer: {name}. Retry.")
    _write(out, "complete")


def _changes(root, manifest, allowed):
    if _linked(root):
        raise ValueError(f"Refusing linked destination: {root}")
    seen, changes = set(), {}
    for name, (size, digest) in manifest.items():
        if (
            not allowed(name)
            or type(size) is not int
            or size < 0
            or not re.fullmatch("[a-f0-9]{64}", digest)
        ):
            raise ValueError(f"Rejected manifest entry: {name!r}")
        if os.path.normcase(name) in seen:
            raise ValueError(f"Duplicate destination: {name}")
        seen.add(os.path.normcase(name))
        target = checked(root, name)
        if not target.exists():
            changes[name] = "add"
        elif not target.is_file():
            raise ValueError(f"Expected a file: {target}")
        elif target.stat().st_size != size or _digest(target) != digest:
            changes[name] = "replace"
    return changes


def _install(temp, target, replace):
    if replace:
        os.replace(temp, target)
    elif os.name == "nt":
        os.rename(temp, target)  # Windows rename fails if the destination now exists.
    else:
        # Do not clobber a file another process created after the preview.
        os.link(temp, target)


def _stage(stream, target, item, action, cleanup):
    size, expected = item
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".mr-sr-", delete=False) as f:
        temp = Path(f.name)
        cleanup.callback(temp.unlink, missing_ok=True)
        digest = _copy(stream, f, size)
    if digest != expected:
        raise ValueError(f"SHA-256 mismatch: {target.name}")
    if action == "replace":
        temp.chmod(stat.S_IMODE(target.stat().st_mode) & 0o777)
    return temp


def receive(root, allowed, stream, out, *, dry_run, local, overwrite):
    manifest = _read(stream)
    changes = _changes(root, manifest, allowed)
    if local:
        _show(changes, manifest, dry_run)
    if not dry_run and not overwrite and "replace" in changes.values():
        _write(out, None)
        raise ValueError("Local files differ. Select a new --dest or explicitly use --overwrite.")
    _write(out, changes)
    if dry_run:
        return
    pending = []
    with ExitStack() as cleanup:
        for index, (name, action) in enumerate(changes.items(), 1):
            target = checked(root, name)
            if local:
                # Completed downloads remain available if a later large file is interrupted.
                size = manifest[name][0]
                if index == 1 or index % 100 == 0 or size > 64 * CHUNK:
                    print(f"[{index}/{len(changes)}] {name} ({size:,} bytes)", flush=True)
                with ExitStack() as single:
                    temp = _stage(stream, target, manifest[name], action, single)
                    _install(temp, checked(root, name), action == "replace")
            else:
                temp = _stage(stream, target, manifest[name], action, cleanup)
                pending.append((temp, name))
        if _read(stream) != "complete":
            raise ValueError("Missing end of transfer")
        # A broken upload must not leave a partially transferred Python package.
        for temp, name in pending:
            _install(temp, checked(root, name), True)


def _remote():
    stream, out = sys.stdin.buffer, sys.stdout.buffer
    options = _read(stream)
    root = Path(REMOTE_PROJECT)
    if _linked(root) or not root.is_dir():
        raise ValueError(f"Expected an existing project directory: {root}")
    if options["upload"]:
        receive(
            root,
            lambda name: code_allowed(name, options["configs"]),
            stream,
            out,
            dry_run=options["dry_run"],
            local=False,
            overwrite=True,
        )
    else:
        root = root / "runs"
        files = result_files(root, options["run"], options["skip_checkpoints"])
        send(root, files, stream, out, dry_run=options["dry_run"], local=False)


def ssh_command():
    # ssh passes the final argument to the remote POSIX shell. All user paths travel as JSON.
    helper = Path(__file__).read_text(encoding="utf-8")
    return [
        "ssh",
        "-T",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=20",
        HOST,
        "python3 -I -B -c " + shlex.quote(helper),
    ]


def transfer(
    root, *, upload, dry_run=False, configs=False, run="", skip_checkpoints=False, overwrite=False
):
    if run:
        parts(run)
    options = dict(
        upload=upload, dry_run=dry_run, configs=configs, run=run, skip_checkpoints=skip_checkpoints
    )
    with subprocess.Popen(ssh_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as peer:
        stream, out = peer.stdout, peer.stdin
        _write(out, options)
        if upload:
            send(root, code_files(root, configs), stream, out, dry_run=dry_run, local=True)
        else:
            receive(
                root,
                lambda name: result_allowed(name, run, skip_checkpoints),
                stream,
                out,
                dry_run=dry_run,
                local=True,
                overwrite=overwrite,
            )
        out.close()
        if peer.wait():
            raise OSError(f"SSH transfer failed (exit {peer.returncode})")
    print("No files written." if dry_run else "Transfer complete.")


if __name__ == "__main__":
    try:
        _remote()
    except (OSError, EOFError, ValueError) as exc:
        sys.exit(f"Server: {exc}")
