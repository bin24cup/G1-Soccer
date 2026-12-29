"""Explicit keyboard-intent dribbling; independent of the frozen direction task."""

import math

import torch

from g1_soccer.envs.dribble import heading_inverse, make_dribble_env_cfg, quat_rotate
from g1_soccer.policies.shoot.rolling_contact import install_rolling_contact
from g1_soccer.training.dribble import direction_env as base
from g1_soccer.training.dribble.precision import PrecisionControl

OBS_DIM = 252


class Intent:
    """Shared train/deploy control intent. Inputs are horizontal WORLD vectors."""

    def __init__(self, n, device):
        self.direction = torch.zeros(n, 2, device=device)
        self.direction[:, 0] = 1
        self.heading = self.direction.clone()
        self.hold = torch.zeros(n, device=device)
        self.strength = self.hold.clone()
        self.stop = torch.ones(n, device=device, dtype=torch.bool)
        self.turn = self.hold.clone()

    def reset(self, ids, direction):
        self.direction[ids] = direction
        self.heading[ids] = direction
        self.hold[ids] = 0
        self.strength[ids] = 0
        self.stop[ids] = True
        self.turn[ids] = 0

    def update(self, world_input, heading, dt=0.02):
        magnitude = world_input.norm(dim=-1)
        active = magnitude > 1e-6
        unit = world_input / magnitude[:, None].clamp_min(1e-6)
        cosine = (unit * self.direction).sum(-1).clamp(-1, 1)
        changed = active & ((cosine < math.cos(math.radians(30))) | self.stop)
        self.hold = torch.where(
            active,
            torch.where(changed, torch.zeros_like(self.hold), self.hold) + dt,
            torch.zeros_like(self.hold),
        ).clamp(max=1.0)
        self.turn = torch.where(changed, (1 - cosine) / 2, self.turn * 0.90)
        self.direction = torch.where(active[:, None], unit, self.direction)
        self.heading = heading / heading.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        self.stop = ~active
        self.strength = torch.where(
            active,
            (0.25 + 0.75 * self.hold) * (1 - 0.7 * self.turn),
            torch.zeros_like(self.hold),
        )


def observation(env):
    old = base.observation(env)
    if not hasattr(env, "intent"):
        return torch.cat([old, torch.zeros(len(old), 6, device=old.device)], -1)
    x = env.intent
    r = env.scene["robot"].data
    v = torch.cat([x.heading, torch.zeros(len(old), 1, device=old.device)], -1)
    h = quat_rotate(heading_inverse(r.root_link_quat_w), v)[:, :2]
    return torch.cat(
        [
            old,
            x.strength[:, None],
            x.stop[:, None].float(),
            h,
            x.hold[:, None],
            x.turn[:, None],
        ],
        -1,
    )


def reward_terms(
    ball_velocity,
    body_velocity,
    distance,
    direction,
    strength,
    stop,
    turn,
    approach,
    heading_cos,
):
    speed = ball_velocity.norm(dim=-1)
    forward = (ball_velocity * direction).sum(-1)
    side = abs(
        ball_velocity[:, 0] * direction[:, 1] - ball_velocity[:, 1] * direction[:, 0]
    )
    radius = 0.45 + 0.5 * strength
    close = torch.exp(-4 * (distance - radius).clamp_min(0).square())
    move = (~stop).float()
    brake = turn.clamp(0, 1)
    moving = (speed / 0.15).clamp(0, 1)
    cosine = forward / speed.clamp_min(1e-6)
    upper = 0.45 + 1.25 * strength
    return dict(
        direction=2.0
        * move
        * (1 - 0.8 * brake)
        * cosine.clamp_min(0).pow(4)
        * moving
        * close,
        progress=0.6 * move * forward.clamp(0, 1.5) * close,
        off_axis=-0.7 * move * (1 - 0.8 * brake) * side.clamp(max=2),
        backwards=-0.7 * move * (1 - 0.8 * brake) * (-forward).clamp(0, 2),
        control=0.5 * close,
        separation=-1.2 * (distance - radius).clamp(0, 3),
        approach=0.4 * approach.clamp(-1, 1) * (distance > 0.8),
        excessive_speed=-0.5 * (speed - upper).clamp_min(0).square(),
        brake=-0.3 * brake * speed.square(),
        stop_ball=2.0 * stop * torch.exp(-8 * speed.square()) * close,
        stop_body=0.8 * stop * torch.exp(-8 * body_velocity.square().sum(-1)) * close,
        stop_drift=-0.5 * stop * speed.square(),
        heading=0.15 * heading_cos * close,
    )


def stability_terms(env, ball_velocity, body_velocity, distance, approach, heading_cos):
    x = env.intent
    speed = ball_velocity.norm(dim=-1)
    body_speed = body_velocity.norm(dim=-1)
    forward = (ball_velocity * x.direction).sum(-1)
    lateral = (
        ball_velocity[:, 0] * x.direction[:, 1]
        - ball_velocity[:, 1] * x.direction[:, 0]
    ).abs()
    target = (0.30 + 0.90 * x.strength) * (1 - 0.65 * x.turn)
    close = torch.exp(-((distance - 0.24).clamp_min(0) / 0.32).square())
    move = ~x.stop
    stable = x.stop & (speed < 0.15) & (body_speed < 0.10) & (distance < 0.60)
    env.stop_ticks.copy_(torch.where(stable, env.stop_ticks + 1, 0))
    completed = (env.stop_ticks >= 25) & ~env.stop_paid
    env.stop_paid.copy_(x.stop & (env.stop_paid | completed))
    return dict(
        direction=2.0
        * move
        * close
        * torch.exp(-((forward - target) / 0.44).square() - (lateral / 0.30).square())
        * (speed / 0.18).clamp(0, 1),
        progress=0.45 * move * close * torch.minimum(forward.clamp_min(0), target),
        sideways=-0.7 * move * (1 - 0.65 * x.turn) * lateral.clamp(max=2),
        control=0.55 * close,
        separation=-1.4 * (distance - 0.55).clamp(0, 3),
        approach=0.45 * approach.clamp(-1, 1) * (distance > 0.52),
        excess_speed=-0.65 * move * (speed - target - 0.30).clamp_min(0).square(),
        stop_ball=1.5 * x.stop * close * torch.exp(-5 * speed.square()),
        stop_body=1.5 * x.stop * close * torch.exp(-8 * body_speed.square()),
        stop_motion=-(speed.square() + body_speed.square()) * x.stop,
        stop_hold=0.8 * stable,
        stop_completed=4.0 * completed,
        heading=0.12 * heading_cos * close,
    )


def reward(env):
    r = env.scene["robot"].data
    b = env.scene["ball"].data
    x = env.intent
    delta = b.root_link_pos_w[:, :2] - r.root_link_pos_w[:, :2]
    rootdist = delta.norm(dim=-1)
    if not hasattr(env, "foot_ids"):
        env.foot_ids = env.scene["robot"].find_bodies(
            ("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True
        )[0]
    distance = (
        (b.root_link_pos_w[:, None, :2] - r.body_link_pos_w[:, env.foot_ids, :2])
        .norm(dim=-1)
        .min(-1)
        .values
    )
    approach = (
        r.root_link_lin_vel_w[:, :2] * delta / rootdist[:, None].clamp_min(1e-6)
    ).sum(-1)
    heading = quat_rotate(
        heading_inverse(r.root_link_quat_w),
        torch.cat([x.heading, torch.zeros(len(delta), 1, device=delta.device)], -1),
    )[:, 0]
    if env.stability_training:
        p = stability_terms(
            env,
            b.root_link_lin_vel_w[:, :2],
            r.root_link_lin_vel_w[:, :2],
            distance,
            approach,
            heading,
        )
    else:
        p = reward_terms(
            b.root_link_lin_vel_w[:, :2],
            r.root_link_lin_vel_w[:, :2],
            distance,
            env.direction,
            x.strength,
            x.stop,
            x.turn,
            approach,
            heading,
        )
    if env.precision is not None:
        p = env.precision.reward(env, p, distance)
    height = b.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    p["direction"] *= height < 0.2
    p["progress"] *= height < 0.2
    p["ball_height"] = -0.5 * (height - 0.2).clamp(0, 1)
    tilt = 1 - 2 * r.root_link_quat_w[:, 1:3].square().sum(-1)
    p["tilt"] = -0.5 * (1 - tilt).clamp_min(0)
    p["action_change"] = -0.02 * (env.action_now - env.action_previous).square().mean(
        -1
    )
    feetheight = (
        r.body_link_pos_w[:, env.foot_ids, 2] - env.scene.env_origins[:, None, 2]
    )
    if env.precision is None:
        support = feetheight < 0.10
        slip_weight = 0.03
    else:
        support = torch.stack(
            [
                env.scene[f"precision_{side}_ground"].data.force[:, 0, 2].abs() > 10.0
                for side in ("left", "right")
            ],
            dim=-1,
        )
        slip_weight = env.precision.config["foot_slip_weight"]
    p["foot_sliding"] = -slip_weight * (
        support
        * r.body_link_lin_vel_w[:, env.foot_ids, :2].square().sum(-1).clamp(max=4)
    ).sum(-1)
    limits = r.soft_joint_pos_limits
    p["joint_limits"] = -0.2 * (
        (limits[..., 0] - r.joint_pos).clamp_min(0)
        + (r.joint_pos - limits[..., 1]).clamp_min(0)
    ).sum(-1)
    env.reward_components = p
    return sum(p.values())


def reset(env, env_ids, spawn=None):
    base.reset(env, env_ids, spawn)
    if hasattr(env, "intent"):
        from mjlab.envs.mdp.events import resolve_env_ids

        ids = resolve_env_ids(env, env_ids)
        env.intent.reset(ids, env.direction[ids])
        env.input_vector[ids] = env.direction[ids]
        env.input_heading[ids] = env.direction[ids]
        env.next_change[ids] = int(env.common_step_counter) + 50
        if env.stability_training:
            env.stop_ticks[ids] = 0
            env.stop_paid[ids] = False
            env.start_heading[ids] = env.direction[ids]
            env.command_family[ids] = torch.randint(
                0, 4, (len(ids),), device=env.device
            )
            env.command_switch_tick[ids] = torch.randint(
                100, 201, (len(ids),), device=env.device
            )
            env.command_sign[ids] = (
                2 * torch.randint(0, 2, (len(ids),), device=env.device) - 1
            )
        if env.precision is not None:
            env.precision.reset(ids, env.direction[ids])


def keyboard_commands(env):
    tick = env.episode_length_buf
    family = env.command_family
    since = tick - env.command_switch_tick
    turned = (since >= 0) & (since % 160 < 80)
    angle = torch.where(family == 2, math.pi / 6, math.pi / 2)
    angle = angle * env.command_sign * turned * (family >= 2)
    home = env.start_heading
    along = (
        home * angle.cos()[:, None]
        + torch.stack((-home[:, 1], home[:, 0]), -1) * angle.sin()[:, None]
    )
    releasing = (family == 1) & (since >= 0) & (since % 220 < 100)
    env.input_vector.copy_(along * (~releasing)[:, None])
    env.input_heading.copy_(home)


def commands(env):
    tick = int(env.common_step_counter)
    if env.last_command_tick == tick:
        return
    env.last_command_tick = tick
    if env.precision is not None:
        if not env.manual_commands:
            env.precision.sample(env)
        env.precision.update(env.intent, env.input_vector, env.input_heading)
        env.direction.copy_(env.intent.direction)
        return
    if not env.manual_commands and env.stability_training:
        keyboard_commands(env)
    elif not env.manual_commands:
        due = env.next_change <= tick
        old = torch.atan2(env.direction[:, 1], env.direction[:, 0])
        span = (0.52, math.pi / 2, math.pi, math.pi)[env.stage]
        angle = old + (torch.rand(env.num_envs, device=env.device) * 2 - 1) * span
        direction = torch.stack([angle.cos(), angle.sin()], -1)
        stop = torch.rand(env.num_envs, device=env.device) < 0.25
        direction = torch.where(stop[:, None], torch.zeros_like(direction), direction)
        # Mix short taps and long holds; keep short and long command durations explicit.
        short = torch.randint(5, 16, (env.num_envs,), device=env.device)
        long = torch.randint(50, 151, (env.num_envs,), device=env.device)
        duration = torch.where(
            torch.rand(env.num_envs, device=env.device)
            < (0.0 if env.stage == 0 else 0.5),
            short,
            long,
        )
        env.input_vector = torch.where(due[:, None], direction, env.input_vector)
        yaw = angle + (torch.rand_like(angle) - 0.5) * (0.2 if env.stage == 0 else 1.0)
        env.input_heading = torch.where(
            due[:, None], torch.stack([yaw.cos(), yaw.sin()], -1), env.input_heading
        )
        env.next_change = torch.where(due, tick + duration, env.next_change)
    env.intent.update(env.input_vector, env.input_heading)
    env.direction.copy_(env.intent.direction)


class MotionHistory(base.MotionHistory):
    def __init__(self, env):
        super().__init__(env)
        self.age = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    def append(self):
        super().append()
        self.age += 1

    def reset(self, ids):
        super().reset(ids)
        self.age[ids] = 0

    @property
    def valid(self):
        return self.age >= 10


def create_env(
    net,
    count,
    seed,
    device,
    stage=0,
    *,
    rolling_friction=0.00625,
    contact_capacity=None,
    stability_training=False,
    precision_control=None,
    configure=None,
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
    if precision_control is not None:
        if not stability_training:
            raise ValueError("Precision control requires the stability reward base")
        from mjlab.sensor import ContactMatch, ContactSensorCfg

        cfg.scene.sensors += tuple(
            ContactSensorCfg(
                name=f"precision_{side}_ground",
                primary=ContactMatch(
                    mode="body", pattern=f"{side}_ankle_roll_link", entity="robot"
                ),
                secondary=ContactMatch(mode="body", pattern="terrain"),
                fields=("found", "force"),
                reduce="netforce",
                global_frame=True,
                num_slots=1,
            )
            for side in ("left", "right")
        )
    install_rolling_contact(cfg.scene, rolling_friction)
    if configure is not None:
        configure(cfg)
    env = ManagerBasedRlEnv(cfg, device=str(device))
    env.stage = stage
    env.direction = torch.zeros(count, 2, device=device)
    env.next_change = torch.zeros(count, dtype=torch.long, device=device)
    env.speed_ema = torch.zeros(count, device=device)
    env.action_now = torch.zeros(count, 29, device=device)
    env.action_previous = env.action_now.clone()
    env.intent = Intent(count, device)
    env.input_vector = env.direction.clone()
    env.input_heading = env.direction.clone()
    env.last_command_tick = -1
    env.manual_commands = False
    env.stability_training = stability_training
    env.precision = (
        PrecisionControl(env, precision_control)
        if precision_control is not None
        else None
    )
    if stability_training:
        env.start_heading = env.direction.clone()
        env.command_family = torch.zeros(count, device=device, dtype=torch.long)
        env.command_switch_tick = torch.zeros_like(env.command_family)
        env.command_sign = torch.zeros_like(env.command_family)
        env.stop_ticks = torch.zeros_like(env.command_family)
        env.stop_paid = torch.zeros(count, device=device, dtype=torch.bool)
    env.reset(seed=seed)
    return env
