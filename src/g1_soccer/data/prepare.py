"""Construct real AMP batches from checked release files without running an optimizer."""

import json
from pathlib import Path

import torch

from g1_soccer.utils.assets import load_bundle

ROOT = Path(__file__).resolve().parents[3]


@torch.no_grad()
def prepare(task):
    from g1_soccer.policies.dribble.networks import g1_action_adapter
    from g1_soccer.training.dribble.interactive_networks import (
        ExpertSampler,
        initialize,
    )
    from g1_soccer.training.shoot.amp import ShotPrior
    from g1_soccer.utils.assets import asset_path

    load_bundle(ROOT)
    if task == "dribble":
        from g1_soccer.training.dribble import interactive_train  # noqa: F401

        cfg = json.loads((ROOT / "configs/training/dribble.json").read_text())
        net = initialize(ROOT / cfg["initial_checkpoint"], "cpu")
        features = ExpertSampler(
            ROOT,
            torch.device("cpu"),
            cfg["control_dt"],
            cfg["human_reference_fraction"],
        )
        batch = features.sample(8)
        result = net.discriminator(batch)
        print(
            f"Dribble AMP: {len(features.human)} human windows + walk/run, batch {list(batch.shape)}"
        )
    elif task == "shoot":
        from g1_soccer.training.shoot.screened_train import Agent

        cfg = json.loads(asset_path(ROOT, "interactive_shot_config").read_text())
        targets = g1_action_adapter().action_normalizer
        if targets.std.shape != (29,) or not (targets.std > 0).all():
            raise ValueError("Unexpected G1 joint ranges")
        agent = Agent(cfg["actor_hidden"], cfg["critic_hidden"])
        prior = ShotPrior(ROOT / cfg["reference_pairs"])
        batch = prior.sample(8)
        result = prior(batch)
        print(
            f"Shot AMP: {len(prior.expert_pairs)} pairs, batch {list(batch.shape)}, actor {agent.actor[0].in_features} inputs"
        )
    else:
        raise ValueError(task)
    if not torch.isfinite(result).all():
        raise ValueError("Nonfinite discriminator output")
