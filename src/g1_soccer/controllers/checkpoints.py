"""Load just the actor and normalizers used for dribble inference."""

from types import SimpleNamespace

import torch

from g1_soccer.policies.dribble.networks import (
    DribbleActor,
    RunningNormalizer,
    g1_action_adapter,
)
from g1_soccer.training.dribble import interactive_env


def load_dribble(root, checkpoint, device):
    if checkpoint is None:
        return g1_action_adapter(device), True, None, 0, None
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    interactive = saved["schema"] in ("g1-interactive-ppo-amp-v2", "g1-dribble-inference-v1")
    if not interactive and saved["schema"] != "g1-direction-ppo-amp-v1":
        raise ValueError("Unsupported dribble checkpoint schema")
    dim = interactive_env.OBS_DIM if interactive else 246
    net = SimpleNamespace(
        actor=DribbleActor(dim),
        observation_normalizer=RunningNormalizer(dim),
        action_normalizer=RunningNormalizer(29),
    )
    for name, module in vars(net).items():
        module.load_state_dict(saved["networks"][name], strict=True)
        module.to(device).eval().requires_grad_(False)
    return (
        net,
        interactive,
        saved["iteration"],
        saved["stage"] if interactive else 3,
        saved.get("config", {}).get("precision_control") if interactive else None,
    )
