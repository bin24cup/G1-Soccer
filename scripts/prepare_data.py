"""Check the selected task's local files before constructing CPU AMP batches."""

import argparse
import json

from download_assets import ROOT, digest


def check(task):
    assets = json.loads((ROOT / "configs/train_assets.json").read_text())["files"]
    for job in ["shoot", "dribble"] if task == "all" else [task]:
        for rel, sha in assets.items():
            if job == "shoot" and "/shoot/" not in rel:
                continue
            if job == "dribble" and "/shoot/" in rel:
                continue
            path = ROOT / rel
            if not path.is_file():
                hint = (
                    "Run scripts/prepare_ensd.py with a local eNSD checkout. See docs/datasets.md."
                    if "amp50_v1/" in rel
                    else "Requires separately authorized dribble files. See docs/assets.md."
                )
                raise SystemExit(f"Missing {rel}. {hint}")
            if digest(path) != sha:
                if path.name != "manifest.json":
                    raise SystemExit(f"Training file SHA256 mismatch for {rel}")
                # Rebuilt metadata omits the original validation/test inventories.
                # The actual NPZ is still verified separately against the pinned SHA.
                meta = json.loads(path.read_text())
                features = "amp_pairs.npz" if job == "shoot" else "train_windows.npz"
                entry = meta.get("files", {}).get("train", {})
                if (
                    meta.get("schema") != "g1-ensd-local-v1"
                    or entry.get("path") != features
                    or entry.get("sha256")
                    != assets[str(path.with_name(features).relative_to(ROOT))]
                ):
                    raise SystemExit(f"Invalid rebuilt manifest for {rel}")
        from g1_soccer.data.prepare import prepare

        prepare(job)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["dribble", "shoot", "all"], default="shoot")
    check(p.parse_args().task)
