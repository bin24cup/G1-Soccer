import math

import torch
import torch.nn.functional as F


def clipped_policy_loss(
    new_log_prob: torch.Tensor,
    old_log_prob: torch.Tensor,
    advantage: torch.Tensor,
    ratio_clip: float = 0.2,
):
    ratio = torch.exp(new_log_prob - old_log_prob)
    clipped = ratio.clamp(1 - ratio_clip, 1 + ratio_clip)
    return -torch.minimum(ratio * advantage, clipped * advantage).mean()


def discriminator_loss(expert_logits: torch.Tensor, policy_logits: torch.Tensor):
    return 0.5 * (F.softplus(-expert_logits).mean() + F.softplus(policy_logits).mean())


def gaussian_log_prob(
    action: torch.Tensor, mean: torch.Tensor, logstd: torch.Tensor
) -> torch.Tensor:
    return (
        -0.5
        * (
            ((action - mean) / logstd.exp()).square()
            + 2 * logstd
            + math.log(2 * math.pi)
        )
    ).sum(-1)
