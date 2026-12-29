"""Resolve explicit policy bundles and verify all runtime assets."""

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import yaml


DRIBBLE = {"interactive_dribble"}
MOTION = {"motion", "velocity_contract", "celebration_clip"}


def select_task(root, task):
    assets = load_bundle(root)["assets"].keys()
    full = DRIBBLE | {"sprint_actor"}
    if task is None:
        task = "soccer" if full <= assets else "shoot"
    required = {"soccer": full, "motion": MOTION, "dribble": DRIBBLE}.get(task, set())
    if required - assets:
        if required - assets == {"celebration_clip"}:
            raise SystemExit("Run python scripts/prepare_backflip.py --input /path/to/flip_360_001__A415.csv")
        raise SystemExit(
            f"Missing {task} assets: {', '.join(sorted(required - assets))}. "
            "Run python scripts/download_assets.py. See docs/assets.md."
        )
    if task == "soccer" and not MOTION <= assets:
        print("Backflip unavailable. Walk, dribble, sprint and shoot are enabled. See docs/datasets.md.")
    return task


@lru_cache(maxsize=8)
def load_bundle(root, bundle=None):
    root = Path(root).resolve()
    path = Path(bundle or os.environ.get("G1_SOCCER_BUNDLE", "weights/manifest.yaml"))
    path = path if path.is_absolute() else root / path
    data = yaml.safe_load(path.read_text())
    if data.get("schema") != 1:
        raise ValueError("Unsupported bundle schema")
    for key, item in list(data["assets"].items()):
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
                if key in DRIBBLE | MOTION | {"sprint_actor"}:
                    del data["assets"][key]
                    continue
                raise FileNotFoundError(f"Missing {target}. Run python scripts/download_assets.py")
            with target.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            valid = {item["sha256"]}
            if key == "celebration_clip" and "local_sha256" in item:
                valid.add(item["local_sha256"])
            if digest not in valid:
                raise ValueError(f"Asset SHA256 mismatch: {key}")
    return data


def asset_path(root, key):
    root = Path(root).resolve()
    assets = load_bundle(root)["assets"]
    if key not in assets:
        raise FileNotFoundError(f"Missing {key}. See docs/assets.md.")
    return root / assets[key]["path"]
