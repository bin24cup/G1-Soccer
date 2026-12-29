"""Resolve explicit policy bundles and verify all runtime assets."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import yaml


@lru_cache(maxsize=8)
def load_bundle(root, bundle=None):
    root = Path(root).resolve()
    path = Path(bundle or os.environ.get("G1_SOCCER_BUNDLE", "weights/manifest.yaml"))
    path = path if path.is_absolute() else root / path
    data = yaml.safe_load(path.read_text())
    if data.get("schema") != 1:
        raise ValueError("Unsupported bundle schema")
    for key, item in data["assets"].items():
        target = (root / item["path"]).resolve()
        if not target.is_relative_to(root) or target.is_relative_to(root / "_archive"):
            raise ValueError(
                f"Active asset must be inside the working repository: {key}"
            )
        if item.get("kind") == "directory":
            if not target.is_dir():
                raise FileNotFoundError(target)
        else:
            if not target.is_file():
                raise FileNotFoundError(target)
            with target.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != item["sha256"]:
                raise ValueError(f"Asset SHA256 mismatch: {key}")
    return data


def asset_path(root, key):
    root = Path(root).resolve()
    return root / load_bundle(root)["assets"][key]["path"]
