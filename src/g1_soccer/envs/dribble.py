from __future__ import annotations

"""Real MJLab G1+football environment and DribbleAMP tensor contracts."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

ACTION_DIM = 29
CHAR_OBS_DIM, TASK_OBS_DIM, ACTOR_OBS_DIM = 237, 9, 246
DISC_FRAME_DIM, DISC_HISTORY, DISC_OBS_DIM = 210, 10, 2100
JOINT_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
KEY_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "head_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)
MJLAB_KEY_BODY_NAMES = (
    "left_ankle_roll_link",
    "right_ankle_roll_link",
    "left_wrist_yaw_link",
    "right_wrist_yaw_link",
)


@dataclass(frozen=True)
class G1SoccerDribbleAmpSpec:
    registry_name: str = "G1Soccer-Dribble-AMP-v0"
    control_dt: float = 0.02
    action_dim: int = ACTION_DIM
    task_observation_dim: int = TASK_OBS_DIM
    includes: tuple[str, ...] = (
        "g1",
        "football",
        "flat_ground",
        "commands",
        "reset_events",
        "rewards",
        "terminations",
        "contacts",
    )

    def validate(self) -> None:
        if (self.action_dim, self.task_observation_dim) != (ACTION_DIM, TASK_OBS_DIM):
            raise ValueError(
                "DribbleAMP contract must remain 29-action/9-task-observation"
            )


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        -1,
    )


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    t = 2.0 * torch.cross(q[..., 1:], v, dim=-1)
    return v + q[..., :1] * t + torch.cross(q[..., 1:], t, dim=-1)


def heading_inverse(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    half = -0.5 * yaw
    zero = torch.zeros_like(half)
    return torch.stack((torch.cos(half), zero, zero, torch.sin(half)), -1)


def tan_norm(q: torch.Tensor) -> torch.Tensor:
    """Exact MimicKit layout: rotated +X followed by rotated +Z (wxyz input)."""
    x = torch.zeros((*q.shape[:-1], 3), device=q.device, dtype=q.dtype)
    x[..., 0] = 1
    z = torch.zeros_like(x)
    z[..., 2] = 1
    return torch.cat((quat_rotate(q, x), quat_rotate(q, z)), -1)


def joint_local_quaternions(joint_pos: torch.Tensor) -> torch.Tensor:
    axes = []
    for name in JOINT_NAMES:
        axes.append(
            (1.0, 0.0, 0.0)
            if "roll" in name
            else ((0.0, 0.0, 1.0) if "yaw" in name else (0.0, 1.0, 0.0))
        )
    axis = torch.tensor(axes, device=joint_pos.device, dtype=joint_pos.dtype)
    axis = axis.expand(*joint_pos.shape[:-1], -1, -1)
    half = joint_pos * 0.5
    hinge = torch.cat(
        (torch.cos(half)[..., None], axis * torch.sin(half)[..., None]), -1
    )
    identity = torch.zeros(
        (*joint_pos.shape[:-1], 1, 4), device=joint_pos.device, dtype=joint_pos.dtype
    )
    identity[..., 0, 0] = 1
    # Original DribbleAMP g1.xml has a fixed head_link immediately after the
    # 12 leg and 3 waist joints.  MimicKit emits one identity rotation for that
    # fixed body.  MJLab folds the head geometry into torso_link, so insert the
    # missing identity at the exact original slot.
    return torch.cat((hinge[..., :15, :], identity, hinge[..., 15:, :]), -2)


def robot_state(env: ManagerBasedRlEnv) -> tuple[torch.Tensor, ...]:
    robot = env.scene["robot"]
    if tuple(robot.joint_names) != JOINT_NAMES:
        raise RuntimeError(
            f"G1 joint-order mismatch; expected {JOINT_NAMES}, got {tuple(robot.joint_names)}"
        )
    body_ids, names = robot.find_bodies(MJLAB_KEY_BODY_NAMES, preserve_order=True)
    if tuple(names) != MJLAB_KEY_BODY_NAMES:
        raise RuntimeError(f"G1 key-body mismatch: {names}")
    poses = robot.data.body_link_pose_w[:, body_ids]
    torso_ids, torso_names = robot.find_bodies(("torso_link",), preserve_order=True)
    if tuple(torso_names) != ("torso_link",):
        raise RuntimeError("MJLab G1 lacks torso_link")
    torso = robot.data.body_link_pose_w[:, torso_ids[0]]
    # This MJLab G1 attaches the head geoms to torso_link instead of exposing the
    # separate head_link used by DribbleAMP.  Its head collision center is z=0.43
    # in the torso frame, so reconstruct the equivalent virtual key point.
    head_offset = torch.zeros(
        robot.data.root_link_pos_w.shape, device=robot.data.root_link_pos_w.device
    )
    head_offset[:, 0] = 0.015
    head_offset[:, 2] = 0.43
    head = torso[:, :3] + quat_rotate(torso[:, 3:7], head_offset)
    key_pos = torch.stack(
        (poses[:, 0, :3], poses[:, 1, :3], head, poses[:, 2, :3], poses[:, 3, :3]),
        dim=1,
    )
    return (
        robot.data.root_link_pos_w,
        robot.data.root_link_quat_w,
        robot.data.root_link_lin_vel_w,
        robot.data.root_link_ang_vel_w,
        robot.data.joint_pos,
        robot.data.joint_vel,
        key_pos,
    )


def character_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
    pos, quat, lin, ang, q, qd, key = robot_state(env)
    hi = heading_inverse(quat)
    j6 = tan_norm(joint_local_quaternions(q)).flatten(1)
    key_local = quat_rotate(
        hi[:, None].expand(-1, len(KEY_BODY_NAMES), -1), key - pos[:, None]
    ).flatten(1)
    # MimicKit's get_dof_vel returns the 29 actuated hinge velocities.  Root
    # velocities are already represented by the preceding two terms.
    dof_vel = qd
    out = torch.cat(
        (
            pos[:, 2:3],
            tan_norm(quat_mul(hi, quat)),
            quat_rotate(hi, lin),
            quat_rotate(hi, ang),
            j6,
            dof_vel,
            key_local,
        ),
        -1,
    )
    if out.shape[-1] != CHAR_OBS_DIM:
        raise RuntimeError(f"character observation {out.shape[-1]} != {CHAR_OBS_DIM}")
    return out


def update_commands(env: ManagerBasedRlEnv) -> None:
    step = int(env.common_step_counter)
    if getattr(env, "_soccer_command_update_step", -1) == step:
        return
    env._soccer_command_update_step = step
    if not hasattr(env, "_soccer_target_dir"):
        env._soccer_target_dir = torch.zeros(env.num_envs, 2, device=env.device)
        env._soccer_target_speed = torch.zeros(env.num_envs, device=env.device)
        env._soccer_next_change = torch.zeros(
            env.num_envs, dtype=torch.long, device=env.device
        )
    due = env._soccer_next_change <= step
    if due.any():
        n = int(due.sum())
        phase = getattr(env, "_soccer_phase", getattr(env.cfg, "_soccer_phase", "D1"))
        angle_limit = {"D1": 0.12, "D2": math.pi, "D3": math.pi}[phase]
        lo, hi = {"D1": (0.25, 1.5), "D2": (0.0, 3.0), "D3": (0.0, 4.0)}[phase]
        a = (torch.rand(n, device=env.device) * 2 - 1) * angle_limit
        env._soccer_target_dir[due] = torch.stack((torch.cos(a), torch.sin(a)), -1)
        env._soccer_target_speed[due] = lo + (hi - lo) * torch.rand(
            n, device=env.device
        )
        env._soccer_next_change[due] = step + torch.randint(
            int(4 / env.step_dt), int(7 / env.step_dt) + 1, (n,), device=env.device
        )


def task_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
    update_commands(env)
    robot, ball = env.scene["robot"], env.scene["ball"]
    pos, quat = robot.data.root_link_pos_w, robot.data.root_link_quat_w
    hi = heading_inverse(quat)
    local_pos = quat_rotate(hi, ball.data.root_link_pos_w - pos)
    local_vel = quat_rotate(hi, ball.data.root_link_lin_vel_w)
    target3 = torch.cat(
        (env._soccer_target_dir, torch.zeros(env.num_envs, 1, device=env.device)), -1
    )
    out = torch.cat(
        (
            local_pos,
            local_vel,
            quat_rotate(hi, target3)[:, :2],
            env._soccer_target_speed[:, None],
        ),
        -1,
    )
    if out.shape[-1] != TASK_OBS_DIM:
        raise RuntimeError(f"task observation {out.shape[-1]} != 9")
    return out


def actor_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
    out = torch.cat((character_observation(env), task_observation(env)), -1)
    if out.shape[-1] != ACTOR_OBS_DIM:
        raise RuntimeError(f"actor observation {out.shape[-1]} != 246")
    return out


def discriminator_frames(
    root_pos: torch.Tensor,
    root_quat: torch.Tensor,
    root_lin: torch.Tensor,
    root_ang: torch.Tensor,
    joint_pos: torch.Tensor,
    key_pos: torch.Tensor,
) -> torch.Tensor:
    """Chronological (..., H, state) -> (..., H, 210), matching AMPEnv."""
    ref_pos, ref_quat = root_pos[..., -1, :], root_quat[..., -1, :]
    h = root_pos.shape[-2]
    heading = (
        heading_inverse(ref_quat).unsqueeze(-2).expand(*root_quat.shape[:-2], h, 4)
    )
    pos = quat_rotate(heading, root_pos - ref_pos.unsqueeze(-2))
    pos[..., 2] = root_pos[..., 2]
    rot = tan_norm(quat_mul(heading, root_quat))
    joints = tan_norm(joint_local_quaternions(joint_pos)).flatten(-2)
    key_heading = heading.unsqueeze(-2).expand(
        *heading.shape[:-1], len(KEY_BODY_NAMES), 4
    )
    key = quat_rotate(key_heading, key_pos - root_pos.unsqueeze(-2)).flatten(-2)
    out = torch.cat(
        (
            pos,
            rot,
            joints,
            key,
            quat_rotate(heading, root_lin),
            quat_rotate(heading, root_ang),
        ),
        -1,
    )
    if out.shape[-1] != DISC_FRAME_DIM:
        raise RuntimeError(f"disc frame {out.shape[-1]} != 210")
    return out


def current_discriminator_frame(env: ManagerBasedRlEnv) -> torch.Tensor:
    pos, quat, lin, ang, q, _, key = robot_state(env)
    return discriminator_frames(
        pos[:, None],
        quat[:, None],
        lin[:, None],
        ang[:, None],
        q[:, None],
        key[:, None],
    ).squeeze(1)


def soccer_task_reward(env: ManagerBasedRlEnv) -> torch.Tensor:
    update_commands(env)
    robot, ball = env.scene["robot"], env.scene["ball"]
    vel = ball.data.root_link_lin_vel_w[:, :2]
    speed = torch.linalg.vector_norm(vel, dim=-1)
    r_speed = torch.exp(-0.2 * (env._soccer_target_speed - speed).square())
    r_dir = (
        ((vel / speed[:, None].clamp_min(1e-6)) * env._soccer_target_dir)
        .sum(-1)
        .clamp_min(0)
    )
    d2 = (
        (ball.data.root_link_pos_w[:, :2] - robot.data.root_link_pos_w[:, :2])
        .square()
        .sum(-1)
    )
    return 0.3 * r_speed + 0.5 * r_dir + 0.2 * torch.exp(-0.1 * d2)


def reset_soccer(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None) -> None:
    from mjlab.envs.mdp.events import resolve_env_ids

    ids = resolve_env_ids(env, env_ids)
    robot, ball = env.scene["robot"], env.scene["ball"]
    origins = env.scene.env_origins[ids]
    rs = robot.data.default_root_state[ids].clone()
    rs[:, :3] += origins
    rs[:, :2] += 0.05 * torch.randn(len(ids), 2, device=env.device)
    robot.write_root_state_to_sim(rs, env_ids=ids)
    robot.write_joint_state_to_sim(
        robot.data.default_joint_pos[ids],
        robot.data.default_joint_vel[ids],
        env_ids=ids,
    )
    lim = {"D1": 0.15, "D2": 0.65, "D3": math.pi}[env._soccer_phase]
    angle = (torch.rand(len(ids), device=env.device) * 2 - 1) * lim
    dist = 0.8 + 0.7 * torch.rand(len(ids), device=env.device)
    bs = ball.data.default_root_state[ids].clone()
    bs[:, :3] += origins
    bs[:, 0] += dist * torch.cos(angle)
    bs[:, 1] += dist * torch.sin(angle)
    bs[:, 2] = origins[:, 2] + 0.115
    if env._soccer_phase == "D3":
        bs[:, :2] += 0.2 * torch.randn(len(ids), 2, device=env.device)
        bs[:, 7:9] = 0.35 * torch.randn(len(ids), 2, device=env.device)
    ball.write_root_state_to_sim(bs, env_ids=ids)
    env._soccer_next_change[ids] = 0
    env._soccer_command_update_step = -1


def ball_too_far(env: ManagerBasedRlEnv) -> torch.Tensor:
    r, b = env.scene["robot"], env.scene["ball"]
    return (
        torch.linalg.vector_norm(
            b.data.root_link_pos_w[:, :2] - r.data.root_link_pos_w[:, :2], dim=-1
        )
        > 6
    )


def ball_spec():
    import mujoco

    path = Path(__file__).resolve().parents[3] / "assets/objects/football.xml"
    return mujoco.MjSpec.from_string(path.read_text())


def make_dribble_env_cfg(
    *,
    num_envs: int,
    seed: int,
    phase: str,
    action_mean: torch.Tensor,
    action_std: torch.Tensor,
):
    from mjlab.asset_zoo.robots import get_g1_robot_cfg
    from mjlab.entity import EntityCfg
    from mjlab.envs import ManagerBasedRlEnvCfg, mdp
    from mjlab.envs.mdp.actions import JointPositionActionCfg
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.managers.observation_manager import (
        ObservationGroupCfg,
        ObservationTermCfg,
    )
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.termination_manager import TerminationTermCfg
    from mjlab.scene import SceneCfg
    from mjlab.sim import MujocoCfg, SimulationCfg
    from mjlab.terrains import TerrainEntityCfg
    from mjlab.viewer import ViewerConfig

    phase = phase.upper()
    if phase not in {"D1", "D2", "D3"}:
        raise ValueError(f"invalid phase {phase}")
    if action_mean.numel() != ACTION_DIM or action_std.numel() != ACTION_DIM:
        raise ValueError("action normalizer must be 29-D")
    robot = get_g1_robot_cfg()
    robot.init_state = EntityCfg.InitialStateCfg(
        pos=(0, 0, 0.8),
        joint_pos={".*": 0.0, ".*_elbow_joint": 1.57},
        joint_vel={".*": 0.0},
    )
    scale = {n: float(action_std[i]) for i, n in enumerate(JOINT_NAMES)}
    offset = {n: float(action_mean[i]) for i, n in enumerate(JOINT_NAMES)}
    obs = {"dribbleamp": ObservationTermCfg(func=actor_observation)}
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            num_envs=num_envs,
            env_spacing=8.0,
            terrain=TerrainEntityCfg(terrain_type="plane"),
            entities={
                "robot": robot,
                "ball": EntityCfg(
                    spec_fn=ball_spec,
                    init_state=EntityCfg.InitialStateCfg(pos=(1, 0, 0.115)),
                ),
            },
            extent=4.0,
        ),
        observations={
            "actor": ObservationGroupCfg(
                terms=obs, concatenate_terms=True, enable_corruption=False
            ),
            "critic": ObservationGroupCfg(
                terms={**obs}, concatenate_terms=True, enable_corruption=False
            ),
        },
        actions={
            "joint_position": JointPositionActionCfg(
                entity_name="robot",
                actuator_names=JOINT_NAMES,
                scale=scale,
                offset=offset,
                use_default_offset=False,
            )
        },
        events={"reset_soccer": EventTermCfg(func=reset_soccer, mode="reset")},
        rewards={"soccer_task": RewardTermCfg(func=soccer_task_reward, weight=1.0)},
        terminations={
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "fell": TerminationTermCfg(
                func=mdp.bad_orientation, params={"limit_angle": math.radians(70)}
            ),
            "ball_too_far": TerminationTermCfg(func=ball_too_far),
        },
        sim=SimulationCfg(
            mujoco=MujocoCfg(timestep=0.002, ccd_iterations=50),
            contact_sensor_maxmatch=128,
            njmax=600,
        ),
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="torso_link",
            distance=4.5,
        ),
        decimation=10,
        episode_length_s=20.0,
        seed=seed,
        scale_rewards_by_dt=False,
    )
