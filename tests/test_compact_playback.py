import json
from pathlib import Path

import numpy as np
import torch

from g1_soccer.controllers.sprint import ShiftDrive
from g1_soccer.visualization.dribble import sample_kickoff

ROOT = Path(__file__).resolve().parents[1]


def test_course_kickoff_varies_without_moving_midfield_or_shot_practice():
    layout = json.loads((ROOT / "configs/playback/compact_10_course.json").read_text())
    shot = json.loads((ROOT / "configs/playback/compact_10_shot.json").read_text())
    rng = np.random.default_rng(19)
    assert sample_kickoff(shot, rng) is shot
    assert layout["poles"] == shot["poles"]
    poles = np.array(layout["poles"])
    assert poles.shape == (10, 2)
    xmin, xmax = layout["pitch_x_limits"]
    np.testing.assert_allclose(poles.max(0) + poles.min(0), [xmin + xmax, 0.0])
    scenes = [sample_kickoff(layout, rng) for _ in range(100)]
    robot = np.array([s["robot"] for s in scenes])
    ball = np.array([s["ball"] for s in scenes])
    assert np.ptp(robot[:, 1]) > 2 and np.ptp(ball[:, 1]) > 2
    assert np.all((robot[:, 0] > xmin) & (robot[:, 0] < ball[:, 0]))
    assert np.all((ball[:, 0] < poles[:, 0].min() - 3.0) & (np.abs(ball[:, 1]) < 2))
    assert np.all(np.abs(ball[:, 1] - robot[:, 1]) <= 0.22)


def test_sprint_deceleration_keeps_steering_limited_until_after_release():
    drive = ShiftDrive.__new__(ShiftDrive)
    drive.config = json.loads((ROOT / "configs/policies/sprint.json").read_text())
    drive.play_config = dict(drive.config, rise_s=0.66, release_s=0.66)
    drive.g = torch.zeros(1)
    drive.turn_load = torch.zeros_like(drive.g)
    f = torch.tensor([[1.0, 0.0]])
    for _ in range(35):
        drive.update(True, f, f)
    torch.testing.assert_close(drive.g, torch.tensor([0.85]))
    for _ in range(12):
        drive.update(False, f, f)
    assert 0 < drive.g.item() < 0.85
    for _ in range(17):
        drive.update(False, f, f)
    assert drive.g.item() == 0 and drive.turn_scale.item() < 1
    for _ in range(40):
        drive.update(False, f, f)
    assert drive.turn_scale.item() == 1
    drive.update(True, f, f)
    drive.reset()
    assert drive.g.item() == 0 and drive.turn_scale.item() == 1


def test_released_robot_and_ball():
    import pytest

    from g1_soccer.envs.dribble import JOINT_NAMES, ball_spec

    assert (
        tuple(json.loads((ROOT / "assets/robots/g1_joints.json").read_text()))
        == JOINT_NAMES
    )
    model = ball_spec().compile()
    assert model.geom("ball_collision").size[0] == pytest.approx(0.11)
    assert model.body("ball").mass[0] == pytest.approx(0.43)
