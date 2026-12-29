"""Approved sprint fraction and reward formulas, shared by training and tests."""

import torch


def next_fraction(prev, shift, moving, request_error_deg, cfg):
    """Use pre-limiter turn error. Releasing WASD cancels a burst immediately."""
    lo, hi = cfg["full_speed_turn_deg"], cfg["normal_speed_turn_deg"]
    demand = ((hi - request_error_deg.abs()) / (hi - lo)).clamp(0.0, 1.0) * shift
    step = (demand - prev).clamp(
        -cfg["dt_s"] / cfg["release_s"], cfg["dt_s"] / cfg["rise_s"]
    )
    value = (prev + step).clamp(0.0, 1.0)
    value = torch.where(value < 1.0e-6, 0.0, value)
    return torch.where(moving, value, 0.0)


def speed_terms(base, g, strength, forward, lateral, distance, body_forward, high, cfg):
    """Replace affected precision terms only, using m, s and signed projections.

    base holds PrecisionControl.reward outputs. Use the same heading for robot
    and ball. Distance is ball to nearest ankle, measured in the ground plane.
    """
    normal = cfg["normal_speed_mps"]
    ceiling = normal + (high - normal) * g
    target = 0.30 + (ceiling - 0.30) * strength
    reach = cfg["normal_reach_m"] + (cfg["sprint_reach_m"] - cfg["normal_reach_m"]) * g
    error = (distance - reach).clamp_min(0.0)
    close = torch.exp(-(error / 0.24).square())
    speed = torch.sqrt(forward.square() + lateral.square())
    terms = dict(
        direction=2.0
        * close
        * torch.exp(
            -((forward - target) / (0.23 + 0.11 * g)).square()
            - (lateral / (0.18 + 0.06 * g)).square()
        )
        * (speed / 0.18).clamp(0.0, 1.0),
        progress=0.45 * close * torch.minimum(forward.clamp_min(0.0), target),
        control=0.65 * close,
        separation=-1.8 * error.clamp_max(1.5),
        excess_speed=-0.8 * (speed - ceiling - 0.15).clamp(0.0, 2.0).square(),
    )
    result = dict(base)
    for k, v in terms.items():
        result[k] = torch.where(g > 0, v, base[k])
    # Reward the robot keeping up with the ball, not a single fast kick.
    result["sprint_follow"] = (
        0.30
        * g
        * close
        * torch.exp(-((body_forward - target) / 0.40).square())
        * (forward / target.clamp_min(0.30)).clamp(0.0, 1.0)
    )
    return result
