import json
from pathlib import Path

import torch

from g1_soccer.training.dribble.sprint_proposal import next_fraction, speed_terms

CFG = json.loads(
    (Path(__file__).resolve().parents[1] / "configs/policies/sprint.json").read_text()
)


def test_ramp_release_and_turns():
    z = torch.zeros(3)
    move = torch.ones(3, dtype=torch.bool)
    err = torch.tensor([0.0, 37.5, 90.0])
    g = z
    for _ in range(20):
        g = next_fraction(g, move, move, err, CFG)
    torch.testing.assert_close(g, torch.tensor([1.0, 0.5, 0.0]))
    assert not next_fraction(g, move, ~move, z, CFG).any()
    for _ in range(12):
        g = next_fraction(g, ~move, move, z, CFG)
    assert not g.any()


def test_unpressed_reward_unchanged_and_a_loose_kick_loses():
    # Rest, slow run, matched dribble, launch, loose ball, side drift, lagging body.
    forward = torch.tensor([0.0, 0.60, 1.20, 2.0, 1.20, 1.20, 1.20])
    ones = torch.ones_like(forward)
    distance = torch.tensor([0.32, 0.32, 0.32, 0.32, 1.3, 0.32, 0.32])
    sideways = torch.zeros_like(forward)
    sideways[5] = 0.5
    body = forward.clone()
    body[-1] = 0.25
    base = {
        k: ones * 0.5
        for k in (
            "direction",
            "control",
            "progress",
            "separation",
            "excess_speed",
            "tilt",
        )
    }
    for f in (0.0, 1.0):
        result = speed_terms(
            base, ones * f, ones, forward, sideways, distance, body, 1.20, CFG
        )
        if f == 0.0:
            for k, v in base.items():
                assert torch.equal(result[k], v)
            assert not result["sprint_follow"].any()
        else:
            rewards = sum(result.values())
            assert rewards.argmax().item() == 2
            assert rewards[2] > rewards[1] > rewards[4]
