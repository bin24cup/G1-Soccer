"""Keyboard playback of the integrated task or one skill."""

import argparse
import os
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--task",
        choices=["soccer", "walk", "dribble", "shoot", "motion"],
        help="Default: soccer with dribble and sprint installed, otherwise shoot.",
    )
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument(
        "--smoke-steps",
        type=int,
        default=0,
        help="Hidden GLFW window with a finite step budget",
    )
    p.add_argument("--screenshot")
    p.add_argument("--seed", type=int, default=20261118)
    a = p.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from pathlib import Path

    from g1_soccer.utils.assets import select_task
    from g1_soccer.visualization.dribble import main as play

    a.task = select_task(Path(__file__).resolve().parents[1], a.task)

    task = {"soccer": "course", "shoot": "shot"}.get(a.task, a.task)
    sys.argv = [
        sys.argv[0],
        "--presentation",
        task,
        "--device",
        a.device,
        "--seed",
        str(a.seed),
        "--smoke-steps",
        str(a.smoke_steps),
    ]
    if a.screenshot:
        sys.argv += ["--screenshot", a.screenshot]
    play()


if __name__ == "__main__":
    main()
