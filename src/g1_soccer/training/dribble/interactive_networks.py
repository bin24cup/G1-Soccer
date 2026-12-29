"""Versioned input expansion; old policy is read-only, optimizer state is not reused."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from g1_soccer.policies.dribble.dribbleamp_expert import DribbleAmpExpertSampler
from g1_soccer.policies.dribble.networks import (
    DribbleActor,
    DribbleCritic,
    DribbleDiscriminator,
    DribbleNetworks,
    RunningNormalizer,
)
from g1_soccer.training.dribble.interactive_env import OBS_DIM


def initialize(path, device):
    state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["schema"] == "g1-direction-ppo-amp-v1"
    old = state["networks"]
    net = DribbleNetworks(
        DribbleActor(OBS_DIM),
        DribbleCritic(OBS_DIM),
        DribbleDiscriminator(),
        RunningNormalizer(OBS_DIM),
        RunningNormalizer(29),
        RunningNormalizer(2100),
    )
    for name in ["actor", "critic"]:
        target = getattr(net, name)
        sd = {k: v.clone() for k, v in old[name].items()}
        w = sd["net.0.weight"]
        sd["net.0.weight"] = torch.cat(
            [w, torch.zeros(w.shape[0], OBS_DIM - w.shape[1])], 1
        )
        target.load_state_dict(sd)
    net.critic.out.reset_parameters()
    with torch.no_grad():
        for key in ["mean", "std"]:
            getattr(net.observation_normalizer, key)[:246].copy_(
                old["observation_normalizer"][key]
            )
        net.observation_normalizer.count.copy_(old["observation_normalizer"]["count"])
    net.action_normalizer.load_state_dict(old["action_normalizer"])
    for k, m in vars(net).items():
        m.to(device)
        if "normalizer" in k:
            m.requires_grad_(False)
    return net


class ExpertSampler:
    def __init__(self, root, device, control_dt, human_fraction=0.5):
        self.device = device
        self.human_fraction = human_fraction
        folder = Path(root) / "data/processed/dribble/expert_novice_amp50_v1"
        manifest = json.loads((folder / "manifest.json").read_text())
        file = folder / "train_windows.npz"
        assert (
            hashlib.sha256(file.read_bytes()).hexdigest()
            == manifest["files"]["train"]["sha256"]
        )
        with np.load(file, allow_pickle=False) as z:
            assert np.isclose(z["dt"][0], control_dt) and int(z["history"][0]) == 10
            self.human = torch.tensor(z["windows"], device=device)
            clips = z["clip_ids"]
            assert all(str(c).startswith(("player5_", "player6_")) for c in clips)
        _, inverse, counts = np.unique(clips, return_inverse=True, return_counts=True)
        self.prob = torch.tensor(
            1.0 / counts[inverse], device=device, dtype=torch.float32
        )
        self.old = DribbleAmpExpertSampler(root, device, control_dt)
        self.old.weights = torch.tensor([0.5, 0.5], device=device)

    @torch.no_grad()
    def sample(self, n):
        nh = int(round(n * self.human_fraction))
        human = (
            self.human[torch.multinomial(self.prob, nh, replacement=True)]
            if nh
            else self.human[:0]
        )
        result = torch.cat([human, self.old.sample(n - nh)], 0)
        return result[torch.randperm(n, device=self.device)]
