"""Sample the original DribbleAMP G1 expert motions on the control time grid."""

from __future__ import annotations

import pickle
from pathlib import Path

import torch

from g1_soccer.envs.dribble import (
    DISC_HISTORY,
    MJLAB_KEY_BODY_NAMES,
    discriminator_frames,
    quat_mul,
)


class _PrimitiveUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"Unexpected pickle global: {module}.{name}")


def _slerp(a: torch.Tensor, b: torch.Tensor, fraction: torch.Tensor) -> torch.Tensor:
    dot = (a * b).sum(-1, keepdim=True)
    b = torch.where(dot < 0, -b, b)
    dot = dot.abs().clamp(0, 1)
    angle = torch.acos(dot)
    sin_angle = torch.sin(angle)
    u = fraction.unsqueeze(-1)
    interpolated = (
        torch.sin((1 - u) * angle) * a + torch.sin(u * angle) * b
    ) / sin_angle.clamp_min(1e-8)
    linear = (1 - u) * a + u * b
    result = torch.where(sin_angle < 1e-5, linear, interpolated)
    return result / result.norm(dim=-1, keepdim=True).clamp_min(1e-8)


class DribbleAmpExpertSampler:
    def __init__(self, root: Path, device: torch.device, control_dt: float):
        from supermimic.data.motion_convert import load_g1_model
        from supermimic.kinematics.g1_fk import G1Kinematics
        from supermimic.kinematics.rotations import quat_from_rotvec, rotvec_from_quat

        self.device, self.control_dt = device, control_dt
        self.root = Path(root)
        self.weights = torch.tensor([0.5, 0.5], device=device)
        self.motions = []
        folder = root / "data/raw/dribbleamp"
        for name in ("g1_walk.pkl", "g1_run.pkl"):
            path = folder / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing original AMP expert file: {path}")
            with path.open("rb") as stream:
                data = _PrimitiveUnpickler(stream).load()
            frames = torch.as_tensor(data["frames"], dtype=torch.float32, device=device)
            fps = float(data["fps"])
            if (
                frames.ndim != 2
                or frames.shape[1] != 35
                or frames.shape[0] < 2
                or fps <= 0
            ):
                raise ValueError(
                    f"Unexpected motion shape or FPS in {path}: {tuple(frames.shape)}, {fps}"
                )
            quat = quat_from_rotvec(frames[:, 3:6])
            delta = quat_mul(
                quat[1:], torch.cat((quat[:-1, :1], -quat[:-1, 1:]), dim=-1)
            )
            lin = (frames[1:, :3] - frames[:-1, :3]) * fps
            ang = rotvec_from_quat(delta) * fps
            lin, ang = torch.cat((lin, lin[-1:])), torch.cat((ang, ang[-1:]))
            self.motions.append(
                {
                    "name": name,
                    "frames": frames,
                    "quat": quat,
                    "fps": fps,
                    "loop": int(data["loop_mode"]),
                    "lin": lin,
                    "ang": ang,
                }
            )
            print(
                f"[INFO] AMP expert {name}: frames={len(frames)} fps={fps:g} weight={float(self.weights[len(self.motions) - 1])}",
                flush=True,
            )
        self.fk = G1Kinematics(load_g1_model(), device=device, dtype=torch.float32)
        self.key_ids = self.fk.body_indices(MJLAB_KEY_BODY_NAMES)
        self.torso_id = int(self.fk.body_indices(("torso_link",))[0])

    @torch.no_grad()
    def sample(self, count: int) -> torch.Tensor:
        from supermimic.kinematics.rotations import quat_apply, quat_apply_inverse

        choices = torch.multinomial(self.weights, count, replacement=True)
        output = torch.empty((count, DISC_HISTORY * 210), device=self.device)
        offsets = (
            torch.arange(DISC_HISTORY - 1, -1, -1, device=self.device) * self.control_dt
        )
        for index, motion in enumerate(self.motions):
            selection = (choices == index).nonzero(as_tuple=False).flatten()
            if not selection.numel():
                continue
            frames, fps = motion["frames"], motion["fps"]
            length = (len(frames) - 1) / fps
            end = torch.rand(len(selection), device=self.device) * length
            time = end[:, None] - offsets[None, :]
            if motion["loop"] == 1:
                cycles = torch.floor(time / length)
                phase = time / length - cycles
            else:
                cycles = torch.zeros_like(time)
                phase = (time / length).clamp(0, 1)
            frame_float = phase * (len(frames) - 1)
            i0 = frame_float.long().clamp(0, len(frames) - 1)
            i1 = (i0 + 1).clamp(max=len(frames) - 1)
            blend = frame_float - i0
            root_pos = torch.lerp(frames[i0, :3], frames[i1, :3], blend[..., None])
            delta = frames[-1, :3] - frames[0, :3]
            delta = torch.cat((delta[:2], torch.zeros_like(delta[2:])))
            root_pos = root_pos + cycles[..., None] * delta
            root_quat = _slerp(motion["quat"][i0], motion["quat"][i1], blend)
            joints = torch.lerp(frames[i0, 6:], frames[i1, 6:], blend[..., None])
            lin, ang = motion["lin"][i0], motion["ang"][i0]
            flat_pos, flat_q = root_pos.reshape(-1, 3), root_quat.reshape(-1, 4)
            flat_joints, flat_lin, flat_ang = (
                joints.reshape(-1, 29),
                lin.reshape(-1, 3),
                ang.reshape(-1, 3),
            )
            qpos = torch.cat((flat_pos, flat_q, flat_joints), -1)
            qvel = torch.cat(
                (
                    flat_lin,
                    quat_apply_inverse(flat_q, flat_ang),
                    torch.zeros_like(flat_joints),
                ),
                -1,
            )
            kin = self.fk(qpos, qvel)
            bodies = kin["pos"].reshape(len(selection), DISC_HISTORY, -1, 3)
            quats = kin["quat"].reshape(len(selection), DISC_HISTORY, -1, 4)
            torso, torso_quat = bodies[:, :, self.torso_id], quats[:, :, self.torso_id]
            offset = torch.zeros_like(torso)
            offset[..., 0], offset[..., 2] = 0.015, 0.43
            head = torso + quat_apply(torso_quat, offset)
            selected = bodies[:, :, self.key_ids]
            keys = torch.stack(
                (
                    selected[:, :, 0],
                    selected[:, :, 1],
                    head,
                    selected[:, :, 2],
                    selected[:, :, 3],
                ),
                dim=2,
            )
            output[selection] = discriminator_frames(
                root_pos, root_quat, lin, ang, joints, keys
            ).flatten(1)
        return output
