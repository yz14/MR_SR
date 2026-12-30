"""Exercise both sides of the real transfer protocol with an isolated local peer."""

import hashlib
import io
import json
import shlex
import sys
from pathlib import Path

import pytest

import download_results
import upload_code
from scripts import server_transfer as sync
from src.paths import local_path


def put(root, name, content=b"test"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


@pytest.fixture
def peer(tmp_path, monkeypatch):
    """Replace ssh with a Python subprocess. Never connect to the configured host."""
    root = local_path(tmp_path, reserve=160)
    server = root / "server test"
    server.mkdir()
    args = sync.ssh_command()
    assert args[0] == "ssh" and args[-2] == "gpu"
    python, *options, source = shlex.split(args[-1])
    assert python == "python3"
    original = f'REMOTE_PROJECT = "{sync.REMOTE_PROJECT}"'
    assert source.count(original) == 1
    source = source.replace(original, f"REMOTE_PROJECT = {str(server)!r}")
    monkeypatch.setattr(sync, "ssh_command", lambda: [sys.executable, *options, source])
    return root, server


def test_upload_only_code_and_opt_in_experiments(peer, monkeypatch, capsys):
    root, remote = peer
    local = root / "local"
    monkeypatch.setattr(upload_code, "__file__", str(local / "upload_code.py"))
    selected = ["main.py", "src/data/load.py", "src/models/net.py", "scripts/data/prepare.py"]
    protected = [
        "README.md",
        "notes.py",
        "upload_code.py",
        "download_results.py",
        "scripts/server_transfer.py",
        "docs/example.py",
        "runs/example.py",
        "datasets/case.py",
        "data/raw/work.py",
        "scripts/examples.txt",
        "scripts/results/example.py",
        "src/__pycache__/x.py",
        "src/a.csv",
        "src/train.pt",
        "scripts/.venv/secret.py",
        "tests/test_x.py",
        "configs/README.md",
        "configs/results/metrics.json",
        "configs/IP-001/metrics.json",
        "runs/checkpoint.pt",
    ]
    for name in selected + protected:
        put(local, name, b"new")
        put(remote, name, b"old")
    put(local, "configs/IP-001/metrics.json", b'{"loss":1}')
    cfg = "configs/IP-001/train.json"
    put(local, cfg, b'{"experiment":{"name":"train"}}')
    put(remote, cfg, b'{"server_only":1}')
    put(local, "configs/experiment.schema.json", b"{}")
    put(remote, "src/remote_only.py", b"preserve")
    upload_code.main(["--dry-run", "--configs"])
    assert all((remote / f).read_bytes() == b"old" for f in selected)
    assert not (remote / "configs/experiment.schema.json").exists()
    upload_code.main([])
    assert all((remote / f).read_bytes() == b"new" for f in selected)
    assert (remote / cfg).read_bytes() == b'{"server_only":1}'
    upload_code.main(["--configs"])
    assert (remote / cfg).read_bytes() == (local / cfg).read_bytes()
    assert (remote / "configs/experiment.schema.json").is_file()
    assert all((remote / f).read_bytes() == b"old" for f in protected)
    assert (remote / "src/remote_only.py").read_bytes() == b"preserve"
    capsys.readouterr()
    upload_code.main(["--configs"])
    assert "0 files, 0 bytes, 6 unchanged" in capsys.readouterr().out


def test_download_scoped_and_all_binary_conflicts_and_retry(peer, capsys):
    root, server = peer
    out = root / "local results"
    prefix = "IP-001/模型 A/epoch_01"
    results = server / "runs"
    data = {
        f"{prefix}/debug/loss.csv": b"a,b\r\n1,2\r\n",
        f"{prefix}/last.pt": bytes(range(256)) * 9000,
        f"{prefix}/debug/example.png": b"\x89PNG\x00\n",
        f"{prefix}/empty.txt": b"",
        "other/metrics.csv": b"abc",
    }
    for name, content in data.items():
        put(results, name, content)
    put(results, f"{prefix}/last.pt.tmp")
    put(server, "data/private.txt")
    args = ["--dest", str(out)]
    selection = [*args, "--run", r"IP-001\模型 A"]
    download_results.main([*selection, "--dry-run"])
    assert not out.exists()
    download_results.main([*selection, "--skip-checkpoints"])
    assert not (out / f"{prefix}/last.pt").exists()
    assert not (out / "other").exists()
    assert (out / f"{prefix}/empty.txt").read_bytes() == b""
    put(out, f"{prefix}/debug/loss.csv", b"local")
    put(out, "only-local.csv", b"keep")
    with pytest.raises(ValueError, match="--overwrite"):
        download_results.main(args)
    assert not (out / "other").exists()
    assert (out / f"{prefix}/debug/loss.csv").read_bytes() == b"local"
    download_results.main([*args, "--overwrite"])
    assert all((out / f).read_bytes() == v == (results / f).read_bytes() for f, v in data.items())
    assert not (out / f"{prefix}/last.pt.tmp").exists()
    assert not (out / "data").exists()
    assert (out / "only-local.csv").read_bytes() == b"keep"
    capsys.readouterr()
    download_results.main(args)
    assert "0 files, 0 bytes, 5 unchanged" in capsys.readouterr().out


@pytest.mark.parametrize(
    "path", ["../x", "/absolute", "..", r"D:\x", "x:y", "a/./b", "a//b", "CON", "x. "]
)
def test_reject_paths_before_ssh(path, monkeypatch):
    monkeypatch.setattr(sync, "ssh_command", lambda: pytest.fail("unexpected SSH"))
    with pytest.raises(ValueError):
        download_results.main(["--run", path])


def _record(data):
    return [len(data), hashlib.sha256(data).hexdigest()]


def _receive(root, manifest, payload):
    stream = io.BytesIO(json.dumps(manifest).encode() + b"\n" + payload)
    sync.receive(
        root,
        lambda name: sync.code_allowed(name, True),
        stream,
        io.BytesIO(),
        dry_run=False,
        local=False,
        overwrite=True,
    )


def test_bad_manifest_cannot_reach_any_server_output(tmp_path):
    for name in [
        "runs/metrics.csv",
        "runs/train.py",
        "docs/x.py",
        "src/weights.pt",
        "../main.py",
        "src/../results.csv",
        "datasets/main.py",
        "data/test.py",
        "scripts/demo.txt",
    ]:
        with pytest.raises(ValueError):
            _receive(tmp_path, {name: _record(b"x")}, b'x"complete"\n')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "payload,error", [(b"goodx", EOFError), (b"goodxxxx", ValueError), (b"goodsafe", EOFError)]
)
def test_incomplete_code_batch_never_replaces_prior_files(tmp_path, payload, error):
    original = put(tmp_path, "main.py", b"keep")
    with pytest.raises(error):
        _receive(tmp_path, {"main.py": _record(b"good"), "src/x.py": _record(b"safe")}, payload)
    assert original.read_bytes() == b"keep"
    assert not (tmp_path / "src/x.py").exists()
    assert not list(tmp_path.rglob(".mr-sr-*"))


def test_target_link_is_not_followed(tmp_path, monkeypatch):
    # Simulate a junction without requesting OS-level symlink privileges.
    linked = tmp_path / "src"
    monkeypatch.setattr(sync, "_linked", lambda p: p == linked)
    with pytest.raises(ValueError, match="symlink"):
        _receive(tmp_path, {"src/net.py": _record(b"x")}, b'x"complete"\n')
    assert not linked.exists()


def test_interrupted_download_keeps_verified_files_and_prior_checkpoint(tmp_path):
    put(tmp_path, "last.pt", b"previous")
    manifest = {"data.csv": _record(b"ok"), "last.pt": _record(b"complete")}
    stream = io.BytesIO(json.dumps(manifest).encode() + b"\nokpartial")
    with pytest.raises(EOFError):
        sync.receive(
            tmp_path,
            lambda name: True,
            stream,
            io.BytesIO(),
            dry_run=False,
            local=True,
            overwrite=True,
        )
    assert (tmp_path / "data.csv").read_bytes() == b"ok"
    assert (tmp_path / "last.pt").read_bytes() == b"previous"
    assert not list(tmp_path.glob(".mr-sr-*"))


def test_destination_inside_source_rejected(monkeypatch):
    monkeypatch.setattr(sync, "ssh_command", lambda: pytest.fail("unexpected SSH"))
    with pytest.raises(SystemExit):
        download_results.main(["--dest", str(Path(download_results.PROJECT) / "src")])
