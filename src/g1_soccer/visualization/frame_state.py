"""One host transfer per control tick for the HUD, trace and MuJoCo renderer."""

import numpy as np
import torch


class FrameState:
    def __init__(self, env, data):
        self.env = env
        self.fields = []
        start = 19
        for name in ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "xfrc_applied"):
            dst = getattr(data, name)
            if dst.size:
                self.fields.append((name, dst, slice(start, start + dst.size)))
                start += dst.size

    def read(self, interactive, sprint, done=None):
        e = self.env
        r, b = e.scene["robot"].data, e.scene["ball"].data
        zero = e.direction.new_zeros(1)
        parts = [
            r.root_link_pose_w[0],
            b.root_link_pos_w[0],
            r.root_link_lin_vel_w[0, :2],
            b.root_link_lin_vel_w[0, :2],
            e.direction[0],
            e.intent.stop.float() if interactive else zero,
            sprint.g if sprint is not None else zero,
            done.float() if done is not None else zero,
        ]
        parts.extend(
            getattr(e.sim.data, name)[0].reshape(-1) for name, _, _ in self.fields
        )
        self.raw = torch.cat(parts).cpu().numpy()
        self.robot, self.quat, self.ball = self.raw[:3], self.raw[3:7], self.raw[7:10]
        self.body_speed = float(np.linalg.norm(self.raw[10:12]))
        self.velocity, self.direction = self.raw[12:14], self.raw[14:16]
        self.stop, self.g, self.done = (
            bool(self.raw[16]),
            float(self.raw[17]),
            bool(self.raw[18]),
        )

    def render(self):
        for _, dst, span in self.fields:
            dst[:] = self.raw[span].reshape(dst.shape)
