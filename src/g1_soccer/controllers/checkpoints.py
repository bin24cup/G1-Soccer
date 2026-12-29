"""Frozen dribble policy loader shared by desktop and headless playback."""

import torch

from g1_soccer.policies.dribble.networks import (
    DribbleActor,
    DribbleCritic,
    RunningNormalizer,
    g1_action_adapter,
    load_ported_networks,
)
from g1_soccer.training.dribble import interactive_env
from g1_soccer.utils.assets import asset_path


def load_dribble(root, checkpoint, device):
    if checkpoint is None:
        return g1_action_adapter(device), True, None, 0, None
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    interactive = saved["schema"] == "g1-interactive-ppo-amp-v2"
    if not interactive and saved["schema"] != "g1-direction-ppo-amp-v1":
        raise ValueError("Unsupported dribble checkpoint schema")
    net, _ = load_ported_networks(asset_path(root, "dribble"), device)
    if interactive:
        net.actor = DribbleActor(interactive_env.OBS_DIM).to(device)
        net.critic = DribbleCritic(interactive_env.OBS_DIM).to(device)
        net.observation_normalizer = RunningNormalizer(interactive_env.OBS_DIM).to(
            device
        )
    for name, module in vars(net).items():
        module.load_state_dict(saved["networks"][name], strict=True)
        module.eval().requires_grad_(False)
    return (
        net,
        interactive,
        saved["iteration"],
        saved["stage"] if interactive else 3,
        saved.get("config", {}).get("precision_control") if interactive else None,
    )
