from types import SimpleNamespace

import numpy as np
import torch

from g1_soccer.controllers.course import SoccerCourse
from g1_soccer.controllers.precision_drive import PrecisionDrive
from g1_soccer.training.dribble.interactive_env import Intent


def approach(ball):
    c = SoccerCourse.__new__(SoccerCourse)
    c.dt = 0.02
    c.mode = "approach"
    c.mode_s = 0.0
    c.drive = PrecisionDrive(0.02, 90)
    c.last_target = np.zeros(29)
    c.command = np.zeros(3)
    c.robot = SimpleNamespace(
        root_link_pos_w=torch.zeros(1, 3),
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        root_link_lin_vel_w=torch.zeros(1, 3),
    )
    c.ball = SimpleNamespace(root_link_pos_w=torch.tensor([[*ball, 0.11]]))
    c.env = SimpleNamespace(
        device="cpu", direction=torch.tensor([[1.0, 0.0]]), intent=Intent(1, "cpu")
    )
    c.mean, c.scale = torch.zeros(29), torch.ones(29)
    c.walk_step = lambda: "walk"
    # No goal or standing predicate available to Q.
    return c


def test_q_closes_gap_with_zero_yaw():
    for xy in ((1.5, 0.0), (-1.5, 0.0), (0.0, 1.5), (0.0, -1.5)):
        c = approach(xy)
        assert c.walk_or_approach(None, [-1.0, 0.0]) == "walk"
        assert np.dot(c.command[:2], xy) > 0
        assert c.command[2] == 0.0


def test_near_q_retains_line_and_waits_for_input():
    for xy in ((0.57, 0.0), (-0.64, 0.0), (0.0, 0.64), (0.0, -0.64)):
        c = approach(xy)
        assert c.walk_or_approach(None, [0.0, -1.0]) == "walk"
        assert c.mode == "dribble" and c.drive.waiting
        torch.testing.assert_close(c.env.direction, torch.tensor([xy]).sign())
        assert c.env.intent.stop.item()
        assert not c.command.any()
