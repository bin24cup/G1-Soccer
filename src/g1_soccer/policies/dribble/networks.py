from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn


class RunningNormalizer(nn.Module):
    def __init__(self, size: int, epsilon: float = 1e-8) -> None:
        super().__init__()
        self.epsilon = epsilon
        self.register_buffer("count", torch.ones(1))
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("std", torch.ones(size))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return ((value - self.mean) / self.std.clamp_min(self.epsilon)).clamp(
            -10.0, 10.0
        )

    @torch.no_grad()
    def update(self, value: torch.Tensor) -> None:
        """Merge a batch into the checkpoint-compatible running moments."""
        value = value.detach().reshape(-1, self.mean.numel()).to(self.mean.dtype)
        if value.numel() == 0:
            return
        old_count = self.count.to(torch.float64)
        new_count = torch.tensor(
            float(value.shape[0]), device=value.device, dtype=torch.float64
        )
        batch_mean = value.mean(0)
        batch_var = value.var(0, unbiased=False)
        total = old_count + new_count
        delta = batch_mean - self.mean
        mean = self.mean + delta * (new_count / total).to(self.mean.dtype)
        old_var = self.std.square()
        m2 = old_var * old_count.to(old_var.dtype) + batch_var * new_count.to(
            batch_var.dtype
        )
        m2 += delta.square() * (old_count * new_count / total).to(delta.dtype)
        self.mean.copy_(mean)
        self.std.copy_((m2 / total.to(m2.dtype)).clamp_min(self.epsilon).sqrt())
        self.count.copy_(total.to(self.count.dtype))


class DribbleActor(nn.Module):
    def __init__(self, observation_dim: int = 246, action_dim: int = 29) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(observation_dim, 1024), nn.ReLU(), nn.Linear(1024, 512), nn.ReLU()
        )
        self.mean = nn.Linear(512, action_dim)
        self.logstd = nn.Parameter(torch.zeros(action_dim))

    def forward(self, observation: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.net(observation)
        return self.mean(hidden), self.logstd.expand(observation.shape[0], -1)


class DribbleCritic(nn.Module):
    def __init__(self, observation_dim: int = 246) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(observation_dim, 1024), nn.ReLU(), nn.Linear(1024, 512), nn.ReLU()
        )
        self.out = nn.Linear(512, 1)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.out(self.net(observation)).squeeze(-1)


class DribbleDiscriminator(nn.Module):
    def __init__(self, observation_dim: int = 2100) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(observation_dim, 1024), nn.ReLU(), nn.Linear(1024, 512), nn.ReLU()
        )
        self.out = nn.Linear(512, 1)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return self.out(self.net(observation)).squeeze(-1)


@dataclass
class DribbleNetworks:
    actor: DribbleActor
    critic: DribbleCritic
    discriminator: DribbleDiscriminator
    observation_normalizer: RunningNormalizer
    action_normalizer: RunningNormalizer
    discriminator_normalizer: RunningNormalizer


def load_ported_networks(
    path, device: torch.device | str = "cpu"
) -> tuple[DribbleNetworks, dict]:
    payload = torch.load(path, map_location=device, weights_only=False)
    state = payload["state_dict"]
    networks = DribbleNetworks(
        actor=DribbleActor(payload["observation_dim"], payload["action_dim"]).to(
            device
        ),
        critic=DribbleCritic(payload["observation_dim"]).to(device),
        discriminator=DribbleDiscriminator(payload["discriminator_observation_dim"]).to(
            device
        ),
        observation_normalizer=RunningNormalizer(payload["observation_dim"]).to(device),
        action_normalizer=RunningNormalizer(payload["action_dim"]).to(device),
        discriminator_normalizer=RunningNormalizer(
            payload["discriminator_observation_dim"]
        ).to(device),
    )
    groups = {
        "actor": networks.actor,
        "critic": networks.critic,
        "discriminator": networks.discriminator,
        "normalizers.observation": networks.observation_normalizer,
        "normalizers.action": networks.action_normalizer,
        "normalizers.discriminator": networks.discriminator_normalizer,
    }
    consumed: set[str] = set()
    for prefix, module in groups.items():
        sub = {
            key[len(prefix) + 1 :]: value
            for key, value in state.items()
            if key.startswith(prefix + ".")
        }
        result = module.load_state_dict(sub, strict=True)
        if result.missing_keys or result.unexpected_keys:
            raise RuntimeError(f"Strict load failed for {prefix}: {result}")
        consumed.update(prefix + "." + key for key in sub)
    if consumed != set(state):
        raise RuntimeError(
            f"Unconsumed ported tensors: {sorted(set(state) - consumed)}"
        )
    return networks, payload
