"""Verify a release pack before installing the exact files in its manifest."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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
            or Path(rel).parts[0] not in ("weights", "data")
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
            raise FileNotFoundError(
                f"Missing {name}. Supply --directory /path/to/packs or --base-url URL. See docs/installation.md."
            )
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
        "--training",
        action="store_true",
        help="Also install the optional training pack",
    )
    parser.add_argument(
        "--force", action="store_true", help="Replace locally modified assets"
    )
    a = parser.parse_args()
    for name in ["play", "train"] if a.training else ["play"]:
        info = json.loads((ROOT / f"configs/{name}_assets.json").read_text())
        install(
            ROOT, info, a.directory, a.base_url or os.getenv("G1_ASSET_URL"), a.force
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        raise SystemExit(str(e))
