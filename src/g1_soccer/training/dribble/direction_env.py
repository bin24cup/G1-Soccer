"""Direction-command task; isolated from historical evaluation environments."""

import math

import torch

from g1_soccer.envs.dribble import (
    character_observation,
    discriminator_frames,
    heading_inverse,
    make_dribble_env_cfg,
    quat_rotate,
    robot_state,
)
from g1_soccer.policies.shoot.rolling_contact import install_rolling_contact


def observation(env):
    if not hasattr(env, "direction"):
        env.direction = torch.zeros(env.num_envs, 2, device=env.device)
        env.direction[:, 0] = 1
    r, b = env.scene["robot"].data, env.scene["ball"].data
    hi = heading_inverse(r.root_link_quat_w)
    command = torch.cat(
        (env.direction, torch.zeros(env.num_envs, 1, device=env.device)), -1
    )
    # Keep pretrained 246-D ABI. Final speed channel is a constant context only.
    task = torch.cat(
        (
            quat_rotate(hi, b.root_link_pos_w - r.root_link_pos_w),
            quat_rotate(hi, b.root_link_lin_vel_w),
            quat_rotate(hi, command)[:, :2],
            torch.full((env.num_envs, 1), 0.6, device=env.device),
        ),
        -1,
    )
    return torch.cat((character_observation(env), task), -1)


def reward_terms(
    velocity, direction, distance, approach, speed_ema, previous_ema, action_delta
):
    speed = velocity.norm(dim=-1)
    cosine = (velocity * direction).sum(-1) / speed.clamp_min(1e-6)
    moving = (speed / 0.15).clamp(0, 1)
    close = torch.exp(-2 * (distance - 0.8).clamp_min(0).square())
    forward = (velocity * direction).sum(-1)
    lateral = (
        velocity[:, 0] * direction[:, 1] - velocity[:, 1] * direction[:, 0]
    ).abs()
    terms = dict(
        direction=2.5 * cosine.clamp_min(0).pow(4) * moving * close,
        progress=0.5 * forward.clamp(0, 1.5) * close,
        off_axis=-0.8 * lateral.clamp(max=2) * close,
        backwards=-1.2 * (-forward).clamp(0, 2) * close,
        approach=0.4 * approach.clamp(-1, 1) * (distance > 0.8),
        separation=-0.4 * (distance - 1.2).clamp(0, 3),
        excessive_speed=-0.15 * (speed - 1.5).clamp_min(0).square(),
        speed_change=-0.05 * ((speed_ema - previous_ema) / 0.02).square().clamp(max=10),
        action_change=-0.02 * action_delta.square().mean(-1),
    )
    return terms


def reward(env):
    r, b = env.scene["robot"].data, env.scene["ball"].data
    delta = b.root_link_pos_w[:, :2] - r.root_link_pos_w[:, :2]
    distance = delta.norm(dim=-1)
    approach = (
        r.root_link_lin_vel_w[:, :2] * delta / distance[:, None].clamp_min(1e-6)
    ).sum(-1)
    velocity = b.root_link_lin_vel_w[:, :2]
    prev = env.speed_ema.clone()
    env.speed_ema.mul_(0.9).add_(velocity.norm(dim=-1), alpha=0.1)
    parts = reward_terms(
        velocity,
        env.direction,
        distance,
        approach,
        env.speed_ema,
        prev,
        env.action_now - env.action_previous,
    )
    height = b.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    grounded = (height <= 0.20).float()
    parts["direction"] *= grounded
    parts["progress"] *= grounded
    parts["airborne_ball"] = -0.5 * (height - 0.20).clamp(0, 1)
    if not hasattr(env, "foot_ids"):
        env.foot_ids = env.scene["robot"].find_bodies(
            ("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True
        )[0]
    feet_height = (
        r.body_link_pos_w[:, env.foot_ids, 2] - env.scene.env_origins[:, None, 2]
    )
    feet_speed = r.body_link_lin_vel_w[:, env.foot_ids, :2].square().sum(-1)
    # Low-height approximation, not a measured foot-contact force sensor.
    parts["foot_sliding"] = -0.03 * (
        (feet_height < 0.12) * feet_speed.clamp(max=4)
    ).sum(-1)
    tilt_z = 1 - 2 * r.root_link_quat_w[:, 1:3].square().sum(-1)
    parts["tilt"] = -0.3 * (1 - tilt_z).clamp_min(0)
    limits = r.soft_joint_pos_limits
    parts["joint_limits"] = -0.2 * (
        (limits[..., 0] - r.joint_pos).clamp_min(0)
        + (r.joint_pos - limits[..., 1]).clamp_min(0)
    ).sum(-1)
    env.reward_components = parts
    return sum(parts.values())


def reset(env, env_ids, spawn=None):
    from mjlab.envs.mdp.events import resolve_env_ids

    ids = resolve_env_ids(env, env_ids)
    r, b = env.scene["robot"], env.scene["ball"]
    origins = env.scene.env_origins[ids]
    rs = r.data.default_root_state[ids].clone()
    rs[:, :3] += origins
    rs[:, :2] += 0.03 * torch.randn(len(ids), 2, device=env.device)
    yaw = (torch.rand(len(ids), device=env.device) * 2 - 1) * math.pi
    if spawn is not None:
        rs[:, :2] = origins[:, :2] + rs.new_tensor(spawn["robot"])
        dx, dy = (b - a for a, b in zip(spawn["robot"], spawn["ball"], strict=True))
        yaw.fill_(math.atan2(dy, dx))
    rs[:, 3:7] = 0
    rs[:, 3] = torch.cos(yaw / 2)
    rs[:, 6] = torch.sin(yaw / 2)
    r.write_root_state_to_sim(rs, env_ids=ids)
    r.write_joint_state_to_sim(
        r.data.default_joint_pos[ids], r.data.default_joint_vel[ids], env_ids=ids
    )
    spread = (0.15, 0.5, 1.0, math.pi)[env.stage]
    bearing = yaw + (torch.rand(len(ids), device=env.device) * 2 - 1) * spread
    distance = 0.65 + torch.rand(len(ids), device=env.device) * (
        0.3 if env.stage < 3 else 0.65
    )
    bs = b.data.default_root_state[ids].clone()
    # Set relative to robot exactly once; don't add ball default x=1 twice.
    bs[:, :2] = rs[:, :2] + distance[:, None] * torch.stack(
        (bearing.cos(), bearing.sin()), -1
    )
    if spawn is not None:
        bs[:, :2] = origins[:, :2] + bs.new_tensor(spawn["ball"])
    bs[:, 2] = origins[:, 2] + 0.115
    bs[:, 7:] = 0
    b.write_root_state_to_sim(bs, env_ids=ids)
    env.direction[ids] = torch.stack((yaw.cos(), yaw.sin()), -1)
    env.next_change[ids] = int(env.common_step_counter) + torch.randint(
        200, 351, (len(ids),), device=env.device
    )
    env.speed_ema[ids] = 0
    env.action_now[ids] = 0
    env.action_previous[ids] = 0


def commands(env):
    due = env.next_change <= int(env.common_step_counter)
    # Avoid host synchronization for command scheduling.
    angle = torch.atan2(env.direction[:, 1], env.direction[:, 0])
    turn = (torch.rand(env.num_envs, device=env.device) * 2 - 1) * (
        0.12,
        0.52,
        1.57,
        math.pi,
    )[env.stage]
    new = angle + turn
    env.direction = torch.where(
        due[:, None], torch.stack((new.cos(), new.sin()), -1), env.direction
    )
    env.next_change = torch.where(
        due,
        int(env.common_step_counter)
        + torch.randint(200, 351, (env.num_envs,), device=env.device),
        env.next_change,
    )


class MotionHistory:
    """Raw world histories re-expressed in the latest root heading, as expert data."""

    def __init__(self, env):
        self.env = env
        self.fields = [
            v[:, None].repeat(1, 10, *([1] * (v.ndim - 1))) for v in self.current()
        ]

    def current(self):
        p, q, v, w, j, _, k = robot_state(self.env)
        return p, q, v, w, j, k

    def append(self):
        self.fields = [
            torch.cat((h[:, 1:], v[:, None]), 1)
            for h, v in zip(self.fields, self.current())
        ]

    def reset(self, ids):
        for h, v in zip(self.fields, self.current()):
            h[ids] = v[ids, None]

    def features(self):
        return discriminator_frames(*self.fields).flatten(1)


def create_env(
    net,
    count,
    seed,
    device,
    stage=0,
    *,
    rolling_friction=0.00625,
    contact_capacity=None,
):
    from mjlab.envs import ManagerBasedRlEnv

    cfg = make_dribble_env_cfg(
        num_envs=count,
        seed=seed,
        phase="D1",
        action_mean=net.action_normalizer.mean.cpu(),
        action_std=net.action_normalizer.std.cpu(),
    )
    cfg.sim.nconmax = contact_capacity
    cfg.auto_reset = False
    cfg.episode_length_s = 12
    cfg.events["reset_soccer"].func = reset
    cfg.rewards["soccer_task"].func = reward
    cfg.observations["actor"].terms["dribbleamp"].func = observation
    cfg.observations["critic"].terms["dribbleamp"].func = observation
    install_rolling_contact(cfg.scene, rolling_friction)
    env = ManagerBasedRlEnv(cfg, device=str(device))
    env.stage = stage
    env.direction = torch.zeros(count, 2, device=device)
    env.next_change = torch.zeros(count, dtype=torch.long, device=device)
    env.speed_ema = torch.zeros(count, device=device)
    env.action_now = torch.zeros(count, 29, device=device)
    env.action_previous = env.action_now.clone()
    env.reset(seed=seed)
    return env
