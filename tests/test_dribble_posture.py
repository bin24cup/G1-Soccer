import math

import numpy as np
import torch

from g1_soccer.controllers.handoff import CourseHandoff
from g1_soccer.controllers.precision_drive import PrecisionDrive
from g1_soccer.training.dribble.posture import blend, exit_angle, penalties
from g1_soccer.training.dribble.precision import horizontal_vector


def test_penalty_deadband_and_bounds():
    normal = torch.tensor([[4.0, 15.0, 10.0, 3.0, 20.0], [3.0, -3.0, 39.0, 3.0, 4.0]])
    assert not penalties(normal, torch.tensor([0.0, 1.0]), torch.zeros(2)).any()
    for stop in torch.linspace(0.0, 1.0, 11):
        cost = penalties(normal * 1000, stop, torch.zeros(2))
        assert torch.all((cost > 0) & (cost <= 0.30001))
        assert torch.all(penalties(normal * 1000, stop, torch.ones(2)) <= 0.201 * cost)


def test_applied_heading_wrap():
    a, b = (horizontal_vector(torch.tensor([math.radians(v)])) for v in (179.0, -179.0))
    assert abs(exit_angle(a, b).rad2deg().item() - 2.0) < 0.001


def test_batched_handoff_with_different_start_times():
    gen = torch.Generator().manual_seed(1)
    start, velocity = torch.randn(2, 4, 29, generator=gen)
    velocity.clamp_(-1, 1)
    goal = torch.randn(4, 29, generator=gen)
    t = torch.tensor([0.0, 0.02, 0.06, 0.12])
    out = blend(start, velocity, goal, t)
    for i in range(len(t)):
        ref = CourseHandoff(0.02)
        ref.velocity = velocity[i].numpy()
        ref.previous = start[i].numpy()
        ref.begin(ref.previous, PrecisionDrive.entry_seconds, blend=True)
        for _ in range(round(t[i].item() / 0.02) + 1):
            expected = ref.apply(goal[i].numpy())[0]
        np.testing.assert_allclose(out[i].numpy(), expected, atol=1.0e-6)


def test_per_environment_drive_clock():
    drive = PrecisionDrive(0.02, 90.0)
    drive.start(torch.zeros(2, 29))
    drive.elapsed = torch.tensor([0.0, 1.0])
    direction = torch.tensor([[1.0, 0.0], [1.0, 0.0]])
    request = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    drive.first_roll[1] = 0.1
    _, v = drive.steer(direction, request, torch.zeros(2))
    torch.testing.assert_close(
        exit_angle(direction, v).rad2deg(), torch.tensor([0.0, 1.8])
    )
