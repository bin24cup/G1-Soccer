"""Launch a PPO + AMP run. Use --check for data and network checks without updates."""

import argparse
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from prepare_data import ROOT, check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=["dribble", "shoot"])
    p.add_argument("--check", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    check(a.task)
    if a.check:
        return
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("Training requires CUDA.")
    out = (
        a.output
        or ROOT / "runs/training" / a.task / datetime.now().strftime("%Y%m%d_%H%M%S")
    ).resolve()
    if out.exists():
        raise SystemExit(f"Use a new run folder: {out}")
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
