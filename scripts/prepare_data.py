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
                    "Prepare external eNSD features locally. See docs/datasets.md."
                    if "amp50_v1/" in rel else
                    "Requires separately authorized dribble files. See docs/assets.md."
                )
                raise SystemExit(f"Missing {rel}. {hint}")
            if digest(path) != sha:
                raise SystemExit(f"Training file SHA256 mismatch for {rel}")
        from g1_soccer.data.prepare import prepare

        prepare(job)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=["dribble", "shoot", "all"], default="shoot")
    check(p.parse_args().task)
