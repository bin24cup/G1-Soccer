"""Verify a release pack before installing the exact files in its manifest."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


REPO = "bin24cup/G1-Soccer"
TAG = "v1"


def fetch_release(name, temp):
    url = f"https://github.com/{REPO}/releases/download/{TAG}/{name}"
    archive = Path(temp) / name
    try:
        with urllib.request.urlopen(url, timeout=90) as src, archive.open("wb") as dest:
            shutil.copyfileobj(src, dest)
        return archive
    except urllib.error.HTTPError as exc:
        # Keep authenticated access for an owner testing a private release.
        if exc.code not in (401, 403, 404) or not shutil.which("gh"):
            raise OSError(
                f"GitHub returned HTTP {exc.code}. Download {url} and use --directory."
            ) from exc
    result = subprocess.run(
        ["gh", "release", "download", TAG, "--repo", REPO, "--pattern", name,
         "--dir", str(temp)],
        env={**os.environ, "GH_HOST": "github.com", "GH_PROMPT_DISABLED": "1"},
    )
    if result.returncode:
        raise OSError(
            f"Cannot download {name}. Check 'gh auth status' and your read access "
            f"to {REPO}, or supply --directory."
        )
    return Path(temp) / name


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def install(root, manifest, directory=None, base_url=None, force=False):
    root = root.resolve()
    files = manifest["files"]
    destinations = {}
    for rel, sha in files.items():
        target = (root / rel).resolve()
        if (
            target != root / rel
            or not target.is_relative_to(root)
            or Path(rel).as_posix() != rel
            or (rel != "licenses/eNSD-LICENSE.txt" and
                (not Path(rel).parts or Path(rel).parts[0] not in ("weights", "data")))
        ):
            raise ValueError(f"Invalid asset path {rel}")
        if target.is_file():
            if digest(target) == sha:
                continue
            if not force:
                raise ValueError(
                    f"Local file changed: {rel}. Back up and use --force to replace."
                )
        destinations[rel] = target
    name = manifest["name"]
    if not name or Path(name).name != name or not name.endswith(".zip"):
        raise ValueError("Invalid archive name")
    if not destinations:
        print(f"{name} verified ({len(files)} files)")
        return
    with tempfile.TemporaryDirectory(dir=root) as temp:
        if directory:
            archive = directory / name
        elif base_url:
            archive = Path(temp) / name
            with (
                urllib.request.urlopen(
                    base_url.rstrip("/") + "/" + name, timeout=90
                ) as response,
                archive.open("wb") as out,
            ):
                shutil.copyfileobj(response, out)
        else:
            archive = fetch_release(name, temp)
        if digest(archive) != manifest["sha256"]:
            raise ValueError(f"Bad SHA256 for {name}")
        with zipfile.ZipFile(archive) as z:
            if sorted(z.namelist()) != sorted(files):
                raise ValueError("Unexpected ZIP contents")
            for rel in destinations:
                tmp = Path(temp) / rel
                tmp.parent.mkdir(parents=True, exist_ok=True)
                with z.open(rel) as src, tmp.open("wb") as out:
                    shutil.copyfileobj(src, out)
                if digest(tmp) != files[rel]:
                    raise ValueError(f"Bad SHA256 for {rel}")
        for rel, target in destinations.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(Path(temp) / rel, target)
    print(f"{name} installed and verified ({len(files)} files)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--directory", type=Path, help="Local directory holding release ZIP files"
    )
    group.add_argument(
        "--base-url", default=None, help="Trusted release asset URL prefix"
    )
    parser.add_argument(
        "--force", action="store_true", help="Replace locally modified assets"
    )
    a = parser.parse_args()
    release = json.loads((ROOT / "configs/release.json").read_text())
    install(ROOT, release["play"], a.directory, a.base_url or os.getenv("G1_ASSET_URL"), a.force)
    print("Ready. Run python scripts/play.py --task soccer")
    print("Optional backflip reference: see docs/datasets.md.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        raise SystemExit(str(e))
