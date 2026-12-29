from types import SimpleNamespace

import numpy as np
import pytest
import torch

from g1_soccer.controllers.course import SoccerCourse


def shot_request_scene(distance, mode="dribble"):
    scene = SoccerCourse.__new__(SoccerCourse)
    scene.mode = mode
    scene.goal = np.array([8.0, 0.0])
    scene.poles = np.empty((0, 2))
    scene.ball = SimpleNamespace(
        root_link_pos_w=torch.tensor([[8.0 - distance, 0.0, 0.11]]),
        root_link_lin_vel_w=torch.zeros(1, 3),
    )
    scene.robot = SimpleNamespace(root_link_lin_vel_w=torch.zeros(1, 3))
    scene.enter_shot_setup = lambda: setattr(scene, "mode", "prepare")
    return scene


@pytest.mark.parametrize("distance", [2.0, 3.6, 6.0])
@pytest.mark.parametrize("mode", ["walk", "approach", "dribble"])
def test_clear_shot_is_allowed_inside_and_outside_markings(distance, mode):
    scene = shot_request_scene(distance, mode)
    assert scene.request()
    assert scene.mode == "prepare"


@pytest.mark.parametrize("distance", [0.0, -1.0])
def test_ball_must_be_before_goal_line(distance):
    scene = shot_request_scene(distance)
    assert not scene.request()
    assert scene.mode == "dribble"


def test_distant_shot_still_requires_clear_lane():
    scene = shot_request_scene(6.0)
    scene.poles = np.array([[4.0, 0.0]])
    assert not scene.request()
    assert scene.mode == "dribble"


def setup_scene(yaw_deg=0.0):
    scene = shot_request_scene(6.0)
    del scene.enter_shot_setup
    scene.dt = 0.02
    scene.return_mode = "dribble"
    scene.sprint = scene.last_target = None
    scene.command = np.zeros(3)
    scene.position_integral = np.zeros(2)
    scene.shot_setup = np.array([0.325, 0.0])
    scene.entry = dict(ball_forward_m=(0.27, 0.42), ball_lateral_m=(-0.16, 0.16))
    scene.robot.root_link_pos_w = torch.tensor([[1.63, 0.08, 0.75]])
    angle = np.deg2rad(yaw_deg) / 2
    scene.robot.root_link_quat_w = torch.tensor(
        [[np.cos(angle), 0.0, 0.0, np.sin(angle)]]
    )
    scene.robot.root_link_lin_vel_b = scene.robot.root_link_ang_vel_b = torch.zeros(
        1, 3
    )
    scene.supported = lambda: True
    scene.enter_shot_setup()
    return scene


def test_eight_cm_offset_drives_correction_without_forcing_a_shot():
    scene = setup_scene()
    leads = []
    for tick in range(110):
        scene.mode_s += scene.dt
        ready, _, _ = scene.setup_command()
        assert not ready
        leads.append(scene.shot_lead)
    assert leads[40] == pytest.approx(0.062)
    assert leads[-1] < 0.027
    assert max(abs(np.diff(leads))) < 0.001
    assert scene.command[1] < -0.15
    assert not scene.request()  # repeated E must not restart the approach
    assert scene.aligned_s > 2.0
    scene.kick_s = 1.0
    scene.enter_shot_setup()
    assert scene.aligned_s == 0.0 and scene.kick_s is None


def test_stance_releases_for_turn_and_still_requires_support():
    scene = setup_scene(6.0)
    scene.robot.root_link_pos_w[0, :2] = torch.tensor([1.675, 0.0])
    scene.stance_mix = 1.0
    scene.mode_s = 1.9
    for _ in range(14):
        assert not scene.setup_command()[0]
    assert scene.stance_mix == 0.0
    scene.robot.root_link_quat_w[0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    scene.supported = lambda: False
    for _ in range(16):
        assert not scene.setup_command()[0]
    scene.supported = lambda: True
    assert scene.setup_command()[0]


def test_moving_recovery_needs_release_follow_through_and_double_support():
    scene = setup_scene()
    scene.mode = "shoot"
    scene.env = SimpleNamespace()
    scene.robot.root_link_lin_vel_w[0, 0] = 0.4
    scene.robot.root_link_lin_vel_b[0, 0] = 0.4
    scene.recovery_entry = np.zeros(3)
    scene.shot_agent = SimpleNamespace(policy=lambda obs: SimpleNamespace(mean=None))
    flag = torch.tensor([False])
    info = dict(success=flag, goal=flag, shot=flag, new_shot=flag, fall=flag)
    scene.shot = SimpleNamespace(
        recording=True,
        observation=lambda: None,
        step=lambda action: (None, None, flag, flag, info),
    )
    scene.mode_s = 2.0
    scene.step(None, None)
    assert scene.mode == "shoot"
    scene.kick_s = scene.mode_s
    scene.mode_s += 1.0
    scene.step(None, None)
    assert scene.mode == "shoot"
    scene.supported = lambda: False
    scene.mode_s += 0.2
    scene.step(None, None)
    assert scene.mode == "shoot"
    scene.supported = lambda: True
    scene.step(None, None)
    assert scene.mode == "recover"
    assert not scene.shot.recording
    assert scene.recovery_entry[0] == pytest.approx(0.36)
