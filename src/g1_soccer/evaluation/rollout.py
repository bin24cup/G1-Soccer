"""Closed-loop checks using commands only. All movement comes from the physics simulation."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from g1_soccer.controllers.checkpoints import load_dribble
from g1_soccer.controllers.course import SoccerCourse
from g1_soccer.controllers.sprint import ShiftDrive
from g1_soccer.utils.assets import DRIBBLE, asset_path, load_bundle, select_task

ROOT = Path(__file__).resolve().parents[3]
DURATION = {"soccer": 2650, "walk": 200, "dribble": 260, "shoot": 570, "motion": 630}


class Attack:
    """Simple waypoint driver for the ten-pole course, not a learned planner."""

    path = np.array(
        [
            [-8, -0.45],
            [-6.65, -0.70],
            [-5, -1.54],
            [-3.78, -1.97],
            [-2.82, -1.65],
            [-0.30, 0.44],
            [0.29, 0.57],
            [1.54, 0.07],
            [2.73, -0.54],
            [3.81, -0.11],
            [5, 0.1],
        ]
    )

    def __init__(self):
        self.start = self.shot = self.flip = self.recovered = None
        self.last = -100
        self.side = 0
        self.yaw = -2.8
        self.result = None

    def commands(self, c, t, task):
        keys = ""
        sprint = False
        if task != "soccer":
            self.yaw = 0
            if task == "walk" and 12 <= t < 160:
                keys = "W"
            if task == "dribble":
                if t == 0:
                    c.request_dribble()
                if c.mode == "dribble":
                    keys = "W"
                    sprint = 100 <= t < 165
            if task == "motion" and t == 0:
                c.request_flip()
            if task == "shoot" and t == 15 and c.request():
                self.shot = t
        else:
            if t < 103:
                keys = next(
                    k
                    for end, k in [
                        (19, ""),
                        (48, "W"),
                        (62, "WA"),
                        (81, "W"),
                        (92, "D"),
                        (103, ""),
                    ]
                    if t < end
                )
            if t == 103:
                c.request_dribble()
            if c.mode == "approach":
                self.yaw = max(-18, self.yaw - 0.45)
            if c.mode == "dribble" and self.shot is None:
                if self.start is None:
                    self.start = t
                x, y = c.ball.root_link_pos_w[0, :2].cpu().numpy()
                if x >= 3.44 and c.request():
                    self.shot = t
                elif t - self.start > 10:
                    target = np.interp(x + 1.09, self.path[:, 0], self.path[:, 1])
                    angle = math.degrees(math.atan2(target - y, 1.09))
                    if t - self.last >= 20:
                        self.side = (
                            1
                            if angle - self.yaw > 20
                            else -1
                            if angle - self.yaw < -20
                            else 0
                        )
                        self.last = t
                    limit = 11 if x > -4.8 else 28
                    target_yaw = np.clip(angle - self.side * 45, -limit, limit)
                    self.yaw += np.clip(target_yaw - self.yaw, -0.86, 0.86)
                    keys = "W" + (
                        "A" if self.side > 0 else "D" if self.side < 0 else ""
                    )
                    sprint = t - self.start > 65 and x < -5.25
        if self.shot is not None and self.flip is None and c.mode == "walk":
            if self.recovered is None:
                self.recovered = t
                self.result = c.last_result
            if (
                task == "soccer"
                and c.flip is not None
                and "goal and" in (self.result or "")
                and t >= self.recovered + 32
            ):
                self.flip = t
                c.request_flip()
        yaw = math.radians(self.yaw)
        direction = None
        if keys:
            angle = yaw + math.atan2(
                int("A" in keys) - int("D" in keys), int("W" in keys) - int("S" in keys)
            )
            direction = np.array([math.cos(angle), math.sin(angle)])
        return direction, np.array([math.cos(yaw), math.sin(yaw)]), sprint


@torch.inference_mode()
def run(task, device, seed, steps, video=None):
    torch.set_num_threads(1)
    layout = json.loads(
        asset_path(
            ROOT, "shot_layout" if task == "shoot" else "course_layout"
        ).read_text()
    )
    layout.update(json.loads((ROOT / "configs/envs/starts.json").read_text())[task])
    assets = load_bundle(ROOT)["assets"].keys()
    checkpoint = asset_path(ROOT, "interactive_dribble") if DRIBBLE <= assets else None
    net, _, _, stage, precision = load_dribble(ROOT, checkpoint, device)
    c = SoccerCourse(
        ROOT,
        net,
        seed,
        device,
        stage,
        0.04,
        asset_path(ROOT, "walk"),
        asset_path(ROOT, "interactive_shot"),
        asset_path(ROOT, "interactive_shot_config"),
        layout=layout,
        precision_control=precision,
        sprint=ShiftDrive(ROOT, device) if checkpoint and "sprint_actor" in assets else None,
    )
    env = c.env
    recorder = None
    try:
        env.cfg.episode_length_s = 3600
        env.event_manager.get_term_cfg("reset_soccer").params["spawn"] = layout
        env.reset(seed=seed)
        c.reset_control()
        if video:
            from g1_soccer.visualization.record import Recorder

            recorder = Recorder(env, layout, video)
        driver = Attack()
        modes = []
        fault = None
        start = c.robot.root_link_pos_w[0, :2].cpu().numpy().copy()
        for t in range(steps):
            direction, heading, sprint = driver.commands(c, t, task)
            term, trunc, fault = c.step(direction, heading, shift=sprint)
            if not modes or modes[-1] != c.mode:
                modes.append(c.mode)
                print(t, c.mode, flush=True)
            finite = bool(
                torch.isfinite(env.sim.data.qpos).all()
                & torch.isfinite(env.sim.data.qvel).all()
            )
            if not finite:
                fault = "non-finite state"
            if fault or bool(term[0] | trunc[0]):
                fault = fault or "episode terminated"
                break
            if recorder:
                recorder.step(c, t)
            if task == "motion" and c.mode == "walk" and c.last_result:
                break
            if driver.flip and c.mode == "walk" and t - driver.flip > 310:
                break
            if driver.recovered and not driver.flip and t - driver.recovered > 40:
                break
        return dict(
            task=task,
            device=device,
            seed=seed,
            steps=t + 1,
            modes=modes,
            finite=finite,
            fault=fault,
            displacement_m=round(
                float(
                    np.linalg.norm(c.robot.root_link_pos_w[0, :2].cpu().numpy() - start)
                ),
                3,
            ),
            shot_result=driver.result,
            last_result=c.last_result,
            status=c.status,
        )
    finally:
        if recorder:
            recorder.close()
        env.close()


def main(record=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=list(DURATION))
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    parser.add_argument("--output", type=Path)
    a = parser.parse_args()
    a.task = select_task(ROOT, a.task)
    if a.steps is not None and a.steps < 1:
        parser.error("steps must be positive")
    output = a.output or ROOT / "runs" / ("videos" if record else "evaluation") / (
        a.task + (".mp4" if record else ".json")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    result = run(
        a.task,
        a.device,
        a.seed,
        a.steps or DURATION[a.task],
        output if record else None,
    )
    report = json.dumps(result, indent=2, ensure_ascii=False)
    print(report)
    output.with_suffix(".json").write_text(report + "\n")
    if result["fault"]:
        raise SystemExit(1)
