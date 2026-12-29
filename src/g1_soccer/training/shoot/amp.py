"""Shot-specific AMP feature contract. Does not use dribble's discriminator."""

import numpy as np
import torch
from torch import nn

from g1_soccer.envs.dribble import JOINT_NAMES


class ShotPrior(nn.Module):
    def __init__(self, path, device="cpu"):
        super().__init__()
        with np.load(path, allow_pickle=False) as z:
            if tuple(z["joint_names"].tolist()) != JOINT_NAMES:
                raise ValueError("Joint order mismatch")
            if not np.isclose(z["dt"][0], 0.02):
                raise ValueError("Expert time step mismatch")
            pairs = torch.tensor(z["pairs"], device=device)
        assert pairs.ndim == 2 and pairs.shape[1] == 116 and torch.isfinite(pairs).all()
        features = pairs.reshape(-1, 58)
        self.register_buffer("expert_pairs", pairs)
        self.register_buffer("mean", features.mean(0))
        self.register_buffer("std", features.std(0).clamp_min(0.05))
        self.discriminator = nn.Sequential(
            nn.Linear(116, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        ).to(device)

    def normalize(self, pairs):
        return ((pairs.reshape(-1, 2, 58) - self.mean) / self.std).reshape(-1, 116)

    def forward(self, pairs):
        return self.discriminator(self.normalize(pairs)).squeeze(-1)

    def sample(self, n):
        return self.expert_pairs[
            torch.randint(len(self.expert_pairs), (n,), device=self.expert_pairs.device)
        ]

    def loss(self, policy_pairs, gradient_penalty=10.0):
        expert = self.sample(len(policy_pairs)).detach().requires_grad_(True)
        real = self(expert)
        fake = self(policy_pairs.detach())
        grad = torch.autograd.grad(real.sum(), expert, create_graph=True)[0]
        return (
            0.5 * ((real - 1).square().mean() + (fake + 1).square().mean())
            + gradient_penalty * grad.square().sum(-1).mean()
        )

    @torch.no_grad()
    def style_reward(self, pairs):
        return 0.5 * (1 - 0.25 * (self(pairs) - 1).square()).clamp_min(0)
