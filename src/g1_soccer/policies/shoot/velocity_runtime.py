"""Strict, dependency-light inference for the user's trained Stage07 velocity interface."""

from __future__ import annotations

import re
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F

from g1_soccer.policies.shoot.observation_builder import quaternion_matrix_wxyz


def linear_layers(state, prefix, expected_input, expected_output, device):
    found = sorted(
        (int(m.group(1)), key)
        for key in state
        for m in [re.fullmatch(re.escape(prefix) + r"(\d+)\.weight", key)]
        if m
    )
    if not found or [i for i, _ in found] != list(range(0, 2 * len(found), 2)):
        raise ValueError(f"Unexpected MLP layer indices: {prefix}")
    layers = []
    width = expected_input
    used = set()
    for i, key in found:
        bias = f"{prefix}{i}.bias"
        w, b = state[key], state[bias]
        if w.ndim != 2 or w.shape[1] != width or b.shape != (w.shape[0],):
            raise ValueError(f"Layer shape mismatch: {key}")
        if not torch.isfinite(w).all() or not torch.isfinite(b).all():
            raise ValueError("Nonfinite checkpoint weights")
        layers.append(
            (
                w.detach().to(device, dtype=torch.float32),
                b.detach().to(device, dtype=torch.float32),
            )
        )
        width = w.shape[0]
        used.update((key, bias))
    if width != expected_output:
        raise ValueError(f"Wrong MLP output: {width}")
    return layers, used


def mlp(x, layers, activation):
    for index, (w, b) in enumerate(layers):
        x = F.linear(x, w, b)
        if index + 1 < len(layers):
            x = activation(x)
    return x


class VelocityRuntime:
    def __init__(self, path, joint_names, action_scales, device):
        if not path.is_file():
            raise FileNotFoundError(
                f"Independent positioning needs the trained Stage07 checkpoint: {path}"
            )
        p = torch.load(path, map_location="cpu", weights_only=True)
        for key in (
            "velocity_encoder",
            "shared_decoder",
            "default_joint_pose",
            "joint_names",
            "command_normalizer",
            "config",
        ):
            if key not in p:
                raise ValueError(f"Missing velocity checkpoint field: {key}")
        if tuple(p["joint_names"]) != tuple(joint_names):
            raise ValueError(
                "Velocity checkpoint joint order differs from AMP environment"
            )
        self.device = device
        self.history_length = int(p["config"]["policy"]["history"])
        if self.history_length != 10:
            raise ValueError("Expected trained 10-frame Stage07 history")
        self.default = torch.as_tensor(
            p["default_joint_pose"], dtype=torch.float32, device=device
        ).reshape(-1)
        self.action_scale = torch.as_tensor(
            action_scales, dtype=torch.float32, device=device
        )
        self.obs_scale = torch.as_tensor(
            p["shared_decoder"]["scale"], dtype=torch.float32, device=device
        )
        if (
            self.default.shape != (29,)
            or self.action_scale.shape != (29,)
            or self.obs_scale.shape != (930,)
        ):
            raise ValueError("Velocity default/scale dimensions disagree")
        if not all(
            bool(torch.isfinite(x).all())
            for x in (self.default, self.action_scale, self.obs_scale)
        ) or bool((self.action_scale <= 0).any()):
            raise ValueError("Invalid velocity observation/action scales")
        self.encoder, used = linear_layers(
            p["velocity_encoder"], "network.", 933, 32, device
        )
        if (
            used != set(p["velocity_encoder"])
            or len(self.encoder) != 3
            or [x[0].shape[0] for x in self.encoder[:-1]] != [256, 256]
        ):
            raise ValueError("Unsupported velocity encoder architecture")
        self.decoder, used = linear_layers(
            p["shared_decoder"], "mlp.net.", 962, 29, device
        )
        if used | {"scale"} != set(p["shared_decoder"]):
            raise ValueError("Unconsumed decoder tensors")
        if [x[0].shape[0] for x in self.decoder[:-1]] != list(
            p["config"]["policy"]["decoder_hidden"]
        ):
            raise ValueError("Decoder hidden layers differ from saved config")
        self.low = torch.as_tensor(
            p["command_normalizer"]["low"], dtype=torch.float32, device=device
        )
        self.high = torch.as_tensor(
            p["command_normalizer"]["high"], dtype=torch.float32, device=device
        )
        if (
            self.low.shape != (3,)
            or self.high.shape != (3,)
            or bool((self.low >= self.high).any())
        ):
            raise ValueError("Invalid saved velocity command ranges")
        self.history = [deque(maxlen=10) for _ in range(5)]
        self.metadata = {
            "path": str(path),
            "iteration": p.get("iteration"),
            "source_stage05_iteration": p.get("source_stage05_iteration"),
            "source_stage06_iteration": p.get("source_stage06_iteration"),
            "history_layout": "term-major, oldest-to-newest, first observation backfilled",
            "encoder_shapes": [list(w.shape) for w, _ in self.encoder],
            "decoder_shapes": [list(w.shape) for w, _ in self.decoder],
            "action_scale": self.action_scale.cpu().tolist(),
            "default_joint_pose": self.default.cpu().tolist(),
            "note": "Uses trained velocity encoder and frozen shared decoder; no world model rollout, no actuator replacement, no retraining.",
        }

    @torch.inference_mode()
    def observe(self, state, previous_physical_target):
        rotation = quaternion_matrix_wxyz(state["pelvis_quat"])

        def t(x):
            return torch.as_tensor(x, dtype=torch.float32, device=self.device)

        terms = [
            t(state["joint_pos"]) - self.default,
            t(state["joint_vel"]),
            t(state["ang_vel_b"]),
            t(rotation.T @ np.array([0.0, 0.0, -1.0])),
            (t(previous_physical_target) - self.default) / self.action_scale,
        ]
        for history, term in zip(self.history, terms):
            if not history:
                history.extend(term.clone() for _ in range(10))
            else:
                history.append(term.clone())
        self.observation = torch.cat([torch.cat(tuple(h)) for h in self.history])[None]
        if self.observation.shape != (1, 930) or not bool(
            torch.isfinite(self.observation).all()
        ):
            raise ValueError("Invalid velocity observation history")

    @torch.inference_mode()
    def act(self, command):
        cmd = torch.as_tensor(command, dtype=torch.float32, device=self.device).reshape(
            1, 3
        )
        cmd = torch.maximum(torch.minimum(cmd, self.high), self.low)
        normalized = 2 * (cmd - self.low) / (self.high - self.low) - 1
        z = torch.tanh(
            mlp(torch.cat((normalized, self.observation), -1), self.encoder, F.elu)
        )
        raw = mlp(
            torch.cat((z, self.observation * self.obs_scale), -1), self.decoder, F.silu
        )[0]
        target = self.default + self.action_scale * raw
        if not bool(torch.isfinite(target).all()):
            raise FloatingPointError("Nonfinite positioning target")
        return target.cpu().numpy()
