"""SuperMimic policy in the existing scene, without constructing a second env."""

from __future__ import annotations

import numpy as np
import torch

from g1_soccer.utils.assets import asset_path


class Celebration:
    def __init__(self, root, clip, device):
        from mjlab.asset_zoo.robots import G1_ACTION_SCALE
        from supermimic.envs.mdp.motion_library import MotionLibrary
        from supermimic.envs.tracking_env_cfg import TRACKED_BODIES
        from supermimic.eval.benchmark import load_policy_from_checkpoint

        from g1_soccer.envs.dribble import JOINT_NAMES
        from g1_soccer.policies.shoot.velocity_runtime import VelocityRuntime

        self.device = device
        self.policy, self.cfg = load_policy_from_checkpoint(
            asset_path(root, "motion"), device
        )
        import re

        scales = []
        for name in JOINT_NAMES:
            values = [
                float(v) for k, v in G1_ACTION_SCALE.items() if re.fullmatch(k, name)
            ]
            if len(values) != 1:
                raise ValueError(f"Ambiguous action scale: {name}")
            scales.append(values[0])
        self.history = VelocityRuntime(
            asset_path(root, "velocity_contract"), JOINT_NAMES, scales, device
        )
        # Stage07 is only a saved decoder/default-pose contract, not a velocity controller.
        contract = torch.load(
            asset_path(root, "velocity_contract"), map_location="cpu", weights_only=True
        )
        for k, v in self.policy.decoder.state_dict().items():
            if not torch.equal(v.cpu(), contract["shared_decoder"][k]):
                raise ValueError("Stage06 and Stage07 decoder contracts differ")
        self.lib = MotionLibrary(
            [str(clip)],
            TRACKED_BODIES,
            self.history.default,
            device=device,
            compact=False,
        )
        self.anchor = TRACKED_BODIES.index("torso_link")
        self.count = int(self.lib.clip_len[0])
        self.k = int(self.cfg["env"]["future_frames"])
        self.anchor_obs = bool(self.cfg["env"].get("anchor_obs", False))
        with np.load(clip) as f:
            if "fps" in f and not np.isclose(
                float(np.asarray(f["fps"]).reshape(-1)[0]), 50
            ):
                raise ValueError("Celebration requires 50Hz NPZ")
        self.active = False

    def reset(self, state):
        from supermimic.kinematics.rotations import (
            quat_apply,
            quat_inv,
            quat_mul,
            yaw_quat,
        )

        self.history.history = [type(h)(maxlen=10) for h in self.history.history]
        ref = self.lib.ref(torch.tensor([0], device=self.device))
        actual = torch.tensor(state["pelvis_quat"], device=self.device)[None]
        self.align = quat_mul(yaw_quat(actual), quat_inv(yaw_quat(ref.root_quat_w)))
        actual_pos = torch.tensor(state["pelvis_pos"], device=self.device)[None]
        self.shift = actual_pos - quat_apply(self.align, ref.root_pos_w)
        self.shift[:, 2] = (
            0  # Ground plane is fixed; only align horizontal position and yaw.
        )
        self.active = True

    @torch.inference_mode()
    def act(self, state, last_target, index):
        from supermimic.kinematics.rotations import quat_apply, quat_mul
        from supermimic.world_model.heads import anchor_relative_obs

        if not self.active:
            raise RuntimeError("Celebration not initialized")
        self.history.observe(state, last_target)
        frame = torch.tensor([min(index, self.count - 1)], device=self.device)
        goal = self.lib.goal_window(frame, self.k).clone()
        # Yaw alignment leaves heading-local features invariant; translate height.
        goal.view(1, self.k, 68)[:, :, 67] += self.shift[:, 2, None]
        if self.anchor_obs:
            b = self.lib.bodies(frame)
            refpos = quat_apply(self.align, b.pos_w[:, self.anchor]) + self.shift
            refq = quat_mul(self.align, b.quat_w[:, self.anchor])
            pos = torch.as_tensor(state["torso_pos"], device=self.device)[None]
            q = torch.as_tensor(state["torso_quat"], device=self.device)[None]
            goal = torch.cat((goal, anchor_relative_obs(pos, q, refpos, refq)), -1)
        raw = self.policy(self.history.observation, goal)[0]
        return (self.history.default + self.history.action_scale * raw).cpu().numpy()
