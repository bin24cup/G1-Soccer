"""Train one G1 skill. Use --check for CPU preflight without updates."""

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from prepare_data import ROOT, check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--task", required=True, choices=["walk", "dribble", "shoot", "motion"]
    )
    p.add_argument("--check", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--library",
        type=Path,
        help="Motion only. Local G1 NPZ directory or trusted compact library",
    )
    p.add_argument(
        "--foundation",
        type=Path,
        help="Motion only. Continue from a trusted full foundation checkpoint",
    )
    a = p.parse_args()
    if a.task != "motion" and (a.library or a.foundation):
        p.error("--library and --foundation require --task motion")
    if a.task in ("dribble", "shoot"):
        check(a.task)
        if a.check:
            return
    if not a.check:
        import torch

        if not torch.cuda.is_available():
            raise SystemExit("Training requires CUDA.")
    out = (
        a.output
        or ROOT / "runs/training" / a.task / datetime.now().strftime("%Y%m%d_%H%M%S")
    ).resolve()
    if not a.check and out.exists():
        raise SystemExit(f"Use a new run folder: {out}")
    if a.task == "walk":
        from g1_soccer.training.walk.train import run

        return run(ROOT, out, check=a.check)
    if a.task == "motion":
        from g1_soccer.training.motion.train import run

        return run(ROOT, out, check=a.check, library=a.library, foundation=a.foundation)
    if a.task == "dribble":
        args = [
            "dribble.interactive_train",
            "--mode",
            "train",
            "--approved",
            "--output",
            str(out),
        ]
    else:
        out.mkdir(parents=True)
        shutil.copyfile(
            ROOT / "configs/training/shoot_ppo_amp_ensd.json", out / "config.json"
        )
        args = ["shoot.screened_train", "--run", str(out)]
    subprocess.run(
        [sys.executable, "-m", "g1_soccer.training." + args[0], *args[1:]],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
