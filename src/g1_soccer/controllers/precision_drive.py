"""Run the precision dribble Actor from native walking in a shared scene."""

import math

import torch

from g1_soccer.envs.dribble import JOINT_NAMES
from g1_soccer.training.dribble.precision import turn_toward

ARM_START = JOINT_NAMES.index("left_shoulder_pitch_joint")
ARM_GAINS = tuple(
    0.42 if name.endswith("_elbow_joint") else 0.90 for name in JOINT_NAMES[ARM_START:]
)


class PrecisionDrive:
    """Shape commands and physical targets. Never edit the simulated pose."""

    entry_seconds = 0.08

    def __init__(self, dt, turn_rate_deg_s):
        self.dt = dt
        self.max_step = math.radians(turn_rate_deg_s) * dt
        self.reset()

    def reset(self):
        self.anchor = None
        self.elapsed = 0.0

    @property
    def waiting(self):
        return self.anchor is None

    def start(self, previous_target):
        # Only the arm offsets use the last physical walk command as a reference.
        self.anchor = previous_target[..., ARM_START:].clone()
        self.gains = previous_target.new_tensor(ARM_GAINS)
        self.first_roll = previous_target.new_full(previous_target.shape[:-1], 1.8)

    def steer(self, previous, requested, ball_speed, *, turn_scale=1.0):
        # The precision checkpoint learned to steer with the target heading
        # aligned to the ball command. Zero WASD is always an immediate stop.
        active = requested.square().sum(-1, keepdim=True) > 1.0e-12
        # Start by closing the gap along the approach line. Open steering as
        # the ball rolls, with a time fallback if it stays trapped. No key queue.
        self.first_roll = torch.where(
            ball_speed > 0.18, self.first_roll.clamp(max=self.elapsed), self.first_roll
        )
        fraction = ((self.elapsed - self.first_roll + 0.25) / 0.70).clamp(0.0, 1.0)
        self.elapsed += self.dt
        direction = turn_toward(
            previous, requested, self.max_step * turn_scale * fraction
        )
        heading = torch.where(active, direction, previous)
        return torch.where(active, direction, torch.zeros_like(direction)), heading

    def targets(self, physical, joint_velocity):
        # Preserve fast leg/waist feedback. Apply damping only to the arms,
        # before blending, so the first command still matches the walker.
        arms = physical[..., ARM_START:]
        velocity = joint_velocity[..., ARM_START:].clamp(-9.0, 9.0)
        corrected = self.anchor + self.gains * (arms - self.anchor) - 0.015 * velocity
        return torch.cat((physical[..., :ARM_START], corrected), dim=-1)
