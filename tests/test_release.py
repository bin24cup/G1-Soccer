"""Asset-free checks suitable for a public CI runner."""

import hashlib
import io
import urllib.error
import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "packs", ROOT / "scripts/download_assets.py"
)
packs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packs)


def read(name):
    return json.loads((ROOT / name).read_text())


def test_bundle_paths():
    bundle = read("weights/manifest.yaml")
    pack = read("configs/release.json")["play"]
    assets = bundle["assets"]
    assert {
        a["path"]: a["sha256"]
        for a in assets.values()
        if a["path"].startswith("weights/")
    } == {k: v for k, v in pack["files"].items() if k.startswith("weights/")}
    for asset in assets.values():
        if asset["path"].startswith("configs/"):
            assert packs.digest(ROOT / asset["path"]) == asset["sha256"]
    sprint = read("configs/policies/sprint.json")
    assert sprint["base_sha256"] == assets["interactive_dribble"]["source_sha256"]
    assert sprint["dt_s"] == bundle["control_dt"] == 0.02
    train = read("configs/train_assets.json")["files"]
    cfg = read("configs/training/dribble.json")
    assert train[cfg["initial_checkpoint"]] == cfg["initial_checkpoint_sha256"]
    assert read(assets["interactive_shot_config"]["path"])["reference_pairs"] in train


def test_installer(tmp_path):
    archive = tmp_path / "pack.zip"
    target = "weights/walk/walk.pt"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(target, b"example")
    manifest = dict(
        files={target: hashlib.sha256(b"example").hexdigest()},
        name=archive.name,
        sha256=packs.digest(archive),
    )
    packs.install(tmp_path, manifest, tmp_path)
    assert (tmp_path / target).read_bytes() == b"example"
    (tmp_path / target).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Local file changed"):
        packs.install(tmp_path, manifest, tmp_path)
    with pytest.raises(ValueError, match="Bad SHA256"):
        packs.install(tmp_path, dict(manifest, sha256="bad"), tmp_path, force=True)
    assert (tmp_path / target).read_bytes() == b"changed"
    with pytest.raises(ValueError, match="Invalid asset path"):
        packs.install(
            tmp_path, dict(manifest, files={"weights/../../bad": "bad"}), tmp_path
        )


def test_unlisted_zip_entry(tmp_path):
    archive = tmp_path / "pack.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../escape", b"example")
    manifest = dict(
        files={"weights/file": "sha"}, name=archive.name, sha256=packs.digest(archive)
    )
    with pytest.raises(ValueError, match="Unexpected ZIP"):
        packs.install(tmp_path, manifest, tmp_path)


def test_release_allowlist():
    release = read("configs/release.json")
    license_file = "licenses/eNSD-LICENSE.txt"
    assert set(release) == {"play"}
    info = release["play"]
    assert info["name"] == f"g1-soccer-policies-{packs.TAG}.zip"
    assert set(info["files"]) == {
        "weights/walk/walk.pt",
        "weights/dribble/actor.pt",
        "weights/dribble/sprint.pt",
        "weights/shoot/shoot.pt",
        "weights/motion/motion.pt",
        "weights/motion/velocity_contract.pt",
        license_file,
    }
    assert info["files"][license_file] == packs.digest(ROOT / license_file)


def test_github_download_and_offline_recheck(tmp_path, monkeypatch):
    content = b"example"
    path = "weights/shoot/shoot.pt"
    archive = tmp_path / "fixture.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(path, content)
    name = "g1-soccer-policies-v1.zip"
    manifest = dict(name=name, files={path: hashlib.sha256(content).hexdigest()},
                    sha256=packs.digest(archive))
    calls = []

    def run(args, **kwargs):
        assert args[:8] == ["gh", "release", "download", "v1", "--repo",
                             "bin24cup/G1-Soccer", "--pattern", name]
        assert args[8] == "--dir"
        calls.append(args)
        (Path(args[9]) / name).write_bytes(archive.read_bytes())
        return packs.subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(packs.urllib.request, "urlopen", unavailable)
    monkeypatch.setattr(packs.shutil, "which", lambda name: "/usr/bin/gh")
    monkeypatch.setattr(packs.subprocess, "run", run)
    packs.install(tmp_path, manifest)
    packs.install(tmp_path, manifest)
    assert (tmp_path / path).read_bytes() == content
    assert len(calls) == 1


def unavailable(url, timeout):
    raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)


def test_public_release_needs_no_credentials(tmp_path, monkeypatch):
    def download(url, timeout):
        assert url == "https://github.com/bin24cup/G1-Soccer/releases/download/v1/test.zip"
        return io.BytesIO(b"public file")

    monkeypatch.setattr(packs.urllib.request, "urlopen", download)
    monkeypatch.setattr(packs.shutil, "which", lambda name: None)
    archive = packs.fetch_release("test.zip", tmp_path)
    assert archive.read_bytes() == b"public file"


def test_missing_cli_gives_offline_instructions(tmp_path, monkeypatch):
    monkeypatch.setattr(packs.urllib.request, "urlopen", unavailable)
    monkeypatch.setattr(packs.shutil, "which", lambda name: None)
    with pytest.raises(OSError, match="--directory"):
        packs.fetch_release("test.zip", tmp_path)
