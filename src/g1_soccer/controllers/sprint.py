"""Optional Shift Actor paired with the exact frozen ordinary dribbler."""

import torch

from g1_soccer.policies.dribble.networks import DribbleActor
from g1_soccer.training.dribble.sprint import advance, mix
from g1_soccer.utils.assets import asset_path, load_bundle


class ShiftDrive:
    # Playback limits only. Retain both frozen Actors and their observation scales.
    max_fraction = 0.85
    full_turn_scale = 0.38
    turn_recovery_s = 1.55

    def __init__(self, root, device):
        bundle = load_bundle(root)
        assets = bundle["assets"]
        saved = torch.load(
            asset_path(root, "sprint_actor"), map_location="cpu", weights_only=True
        )
        self.config = saved["sprint"]
        self.iteration = saved["iteration"]
        if (
            saved["schema"] != "g1-shift-actor-v1"
            or self.iteration != assets["sprint_actor"]["iteration"]
            or self.config["base_sha256"] != assets["interactive_dribble"].get("source_sha256", assets["interactive_dribble"]["sha256"])
            or self.config["dt_s"] != bundle["control_dt"]
        ):
            raise ValueError("Incompatible Shift Actor and ordinary dribbler")
        self.actor = DribbleActor(253)
        self.actor.load_state_dict(saved["actor"], strict=True)
        self.actor.to(device).eval().requires_grad_(False)
        self.g = torch.zeros(1, device=device)
        self.turn_load = torch.zeros_like(self.g)
        self.play_config = dict(self.config, rise_s=0.66, release_s=0.66)

    def reset(self):
        self.g.zero_()
        self.turn_load.zero_()

    def update(self, shift, direction, request):
        # Use the requested turn before PrecisionDrive limits the heading rate.
        self.g = advance(self.g, shift, direction, request, self.play_config).clamp_max(
            self.max_fraction
        )
        # The body is still moving fast as the ordinary Actor takes over.
        # Restore steering authority more slowly than the sprint mix decays.
        decay = self.config["dt_s"] / self.turn_recovery_s
        self.turn_load = torch.maximum(self.g, self.turn_load - decay)

    @property
    def turn_scale(self):
        return 1.0 - (1.0 - self.full_turn_scale) * (self.turn_load / self.max_fraction)

    def action(self, observation, ordinary):
        fast, _ = self.actor(torch.cat((observation, self.g[:, None]), dim=-1))
        return mix(ordinary, fast, self.g)
