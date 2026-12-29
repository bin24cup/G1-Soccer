import math

import torch

from g1_soccer.controllers.precision_drive import PrecisionDrive
from g1_soccer.envs.dribble import JOINT_NAMES
from g1_soccer.training.dribble.interactive_env import Intent


def test_reverse_turn_tracks_shortest_arc_and_does_not_reset_hold():
    drive = PrecisionDrive(0.02, 90)
    drive.start(torch.zeros(2, 29))
    intent = Intent(2, "cpu")
    intent.update(intent.direction, intent.direction)
    requested = torch.tensor([[-1.0, 0.0], [0.0, -1.0]])
    for _ in range(130):
        previous = intent.direction
        vector, facing = drive.steer(previous, requested, torch.ones(2))
        intent.update(vector, facing)
        assert torch.all(
            (intent.direction * previous).sum(-1) > math.cos(math.radians(1.81))
        )
        torch.testing.assert_close(intent.heading, intent.direction)
        torch.testing.assert_close(intent.turn, torch.zeros(2))
    torch.testing.assert_close(intent.direction, requested, atol=1.0e-5, rtol=0.0)


def test_release_cancels_turn_and_repress_does_not_replay_an_old_key():
    drive = PrecisionDrive(0.02, 90)
    drive.start(torch.zeros(1, 29))
    speed = torch.ones(1)
    initial = torch.tensor([[1.0, 0.0]])
    left = torch.tensor([[0.0, 1.0]])
    for _ in range(30):
        drive.steer(initial, initial, speed)
    moved, _ = drive.steer(initial, left, speed)
    vector, facing = drive.steer(moved, torch.zeros_like(left), speed)
    torch.testing.assert_close(vector, torch.zeros_like(left))
    torch.testing.assert_close(facing, moved)
    vector, _ = drive.steer(facing, -left, speed)
    torch.testing.assert_close(vector, initial)


def test_damping_preserves_legs_and_does_not_accumulate_on_idle():
    drive = PrecisionDrive(0.02, 90)
    anchor = torch.full((1, 29), 0.2)
    assert drive.waiting
    drive.start(anchor)
    assert not drive.waiting
    original = anchor.clone()
    anchor.zero_()
    target = original + 0.5
    result = drive.targets(target, torch.ones_like(target))
    for i, name in enumerate(JOINT_NAMES):
        gain = 0.42 if "elbow" in name else 0.90
        expected = 0.2 + gain * 0.5 - 0.015 if i >= 15 else 0.7
        assert abs(float(result[0, i]) - expected) < 1.0e-6
    torch.testing.assert_close(drive.targets(original, anchor), original)
    torch.testing.assert_close(target, original + 0.5)


def test_steering_opens_per_ball_and_has_a_bounded_fallback():
    drive = PrecisionDrive(0.02, 90)
    drive.start(torch.zeros(2, 29))
    start = torch.tensor([[1.0, 0.0]]).repeat(2, 1)
    left = torch.tensor([[0.0, 1.0]]).repeat(2, 1)
    speed = torch.tensor([0.0, 0.3])
    direction, _ = drive.steer(start, left, speed)
    assert direction[0, 1] == 0 and direction[1, 1] > 0
    for _ in range(80):
        direction, _ = drive.steer(direction, left, speed)
    assert direction[0, 1] > 0
    drive.reset()
    assert drive.waiting
