"""Verify a release pack before installing the exact files in its manifest."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


REPO = "bin24cup/G1-Soccer"
TAG = "v1.0.0"


def fetch_release(name, temp):
    if not shutil.which("gh"):
        raise FileNotFoundError(
            "Install GitHub CLI and run 'gh auth login', or download the ZIP "
            f"from https://github.com/{REPO}/releases/tag/{TAG} and use --directory."
        )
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
        "--training",
        action="store_true",
        help="Also install the processed eNSD references",
    )
    parser.add_argument(
        "--force", action="store_true", help="Replace locally modified assets"
    )
    a = parser.parse_args()
    release = json.loads((ROOT / "configs/release.json").read_text())
    for name in ["play", "train"] if a.training else ["play"]:
        info = release[name]
        if a.directory and not (a.directory / info["name"]).is_file():
            # Only a local, separately authorized archive can opt into legacy data.
            old = json.loads((ROOT / f"configs/{name}_assets.json").read_text())
            if (a.directory / old["name"]).is_file():
                info = old
        install(ROOT, info, a.directory, a.base_url or os.getenv("G1_ASSET_URL"), a.force)
    print("Ready. Run python scripts/play.py --task shoot or --task walk.")



if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as e:
        raise SystemExit(str(e))
