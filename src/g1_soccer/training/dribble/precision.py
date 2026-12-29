"""Command and reward for low-speed, close-control dribbling."""

import math

import torch

from g1_soccer.envs.dribble import heading_inverse, quat_rotate

CASE_NAMES = (
    "straight",
    "left_10",
    "right_20",
    "alternate_30",
    "fine_steering",
    "stop",
    "stop_restart",
    "long_arc",
)


def horizontal_vector(angle):
    return torch.stack((angle.cos(), angle.sin()), dim=-1)


def turn_toward(current, target, max_step):
    dot = (current * target).sum(-1)
    cross = current[:, 0] * target[:, 1] - current[:, 1] * target[:, 0]
    step = torch.atan2(cross, dot).clamp(-max_step, max_step)
    rotation = horizontal_vector(step)
    return (
        current * rotation[:, :1]
        + torch.stack((-current[:, 1], current[:, 0]), -1) * rotation[:, 1:]
    )


class PrecisionControl:
    """Shared direction handling for training, validation and keyboard playback."""

    def __init__(self, env, config):
        self.config = config
        self.dt = env.step_dt
        self.direction = torch.zeros_like(env.direction)
        self.heading = torch.zeros_like(env.direction)
        self.request_angle = torch.zeros(env.num_envs, device=env.device)
        self.next_tick = torch.zeros_like(env.next_change)
        self.family = torch.zeros_like(env.next_change)
        self.active = torch.ones_like(env.next_change, dtype=torch.bool)
        self.previous_velocity = torch.zeros_like(env.direction)
        self.acceleration = torch.zeros_like(env.direction)

    def reset(self, ids, direction):
        self.direction[ids] = direction
        self.heading[ids] = direction
        self.request_angle[ids] = torch.atan2(direction[:, 1], direction[:, 0])
        self.next_tick[ids] = torch.randint(75, 151, (len(ids),), device=ids.device)
        self.family[ids] = torch.randint(0, 5, (len(ids),), device=ids.device)
        self.active[ids] = True
        self.previous_velocity[ids] = 0.0
        self.acceleration[ids] = 0.0

    def sample(self, env):
        tick = env.episode_length_buf
        due = tick >= self.next_tick
        device, count = env.device, env.num_envs
        # Keep rolling from the reached support and ball states at each switch.
        # Families cover straight running, 10/20/30 degree changes and stop/restart.
        steer = self.family.clamp(max=3)
        delta = torch.deg2rad(
            steer * 10.0 * (2 * torch.randint(0, 2, (count,), device=device) - 1)
        )
        self.request_angle.add_(delta * due * self.active)
        stopping_family = self.family == 4
        self.active.logical_xor_(stopping_family & due)
        moving_duration = torch.randint(28, 76, (count,), device=device)
        stop_duration = torch.randint(38, 71, (count,), device=device)
        self.next_tick.copy_(
            torch.where(
                due,
                tick + torch.where(self.active, moving_duration, stop_duration),
                self.next_tick,
            )
        )
        requested = horizontal_vector(self.request_angle)
        env.input_vector.copy_(requested * self.active[:, None])
        env.input_heading.copy_(requested)

    def update(self, intent, requested, camera_heading):
        active = requested.square().sum(-1) > 1.0e-12
        max_step = math.radians(self.config["turn_rate_deg_s"]) * self.dt
        self.direction.copy_(
            torch.where(
                active[:, None],
                turn_toward(self.direction, requested, max_step),
                self.direction,
            )
        )
        self.heading.copy_(turn_toward(self.heading, camera_heading, max_step))
        intent.update(self.direction * active[:, None], self.heading, dt=self.dt)

    def reward(self, env, base, distance):
        robot = env.scene["robot"].data
        ball = env.scene["ball"].data
        body_velocity = robot.root_link_lin_vel_w[:, :2]
        ball_velocity = ball.root_link_lin_vel_w[:, :2]
        raw_acceleration = (body_velocity - self.previous_velocity) / self.dt
        self.acceleration.lerp_(raw_acceleration, 0.25)
        self.previous_velocity.copy_(body_velocity)
        world_acceleration = torch.cat(
            (self.acceleration, torch.zeros_like(distance[:, None])), -1
        )
        lateral_acceleration = quat_rotate(
            heading_inverse(robot.root_link_quat_w), world_acceleration
        )[:, 1].abs()
        pitch_roll_rate = robot.root_link_ang_vel_b[:, :2].norm(dim=-1)

        cfg = self.config
        intent = env.intent
        move = ~intent.stop
        low, high = cfg["ball_speed_mps"]
        target = low + (high - low) * intent.strength
        forward = (ball_velocity * intent.direction).sum(-1)
        lateral = (
            ball_velocity[:, 0] * intent.direction[:, 1]
            - ball_velocity[:, 1] * intent.direction[:, 0]
        ).abs()
        speed = ball_velocity.norm(dim=-1)
        reach_error = (distance - cfg["control_distance_m"]).clamp_min(0.0)
        close = torch.exp(-(reach_error / 0.24).square())
        base.update(
            direction=2.0
            * move
            * close
            * torch.exp(
                -((forward - target) / 0.23).square() - (lateral / 0.18).square()
            )
            * (speed / 0.18).clamp(0.0, 1.0),
            progress=0.45
            * move
            * close
            * torch.minimum(forward.clamp_min(0.0), target),
            control=0.65 * close,
            separation=-1.8 * reach_error.clamp_max(1.5),
            excess_speed=-0.8 * move * (speed - high - 0.15).clamp(0.0, 2.0).square(),
            lateral_acceleration=-cfg["lateral_acc_weight"]
            * ((lateral_acceleration - 1.1) / 2.5).clamp(0.0, 2.0).square(),
            trunk_rate=-cfg["trunk_rate_weight"]
            * ((pitch_roll_rate - 0.45) / 1.25).clamp(0.0, 2.0).square(),
        )
        return base


def validation_command(group, start, tick):
    """Eight fixed 12-second sequences with bounded individual steering requests."""
    offset = torch.zeros_like(start)
    offset[group == 1] = 10.0 if (tick // 65) % 2 else 0.0
    offset[group == 2] = -20.0 if (tick // 75) % 2 else 0.0
    offset[group == 3] = 30.0 if (tick // 60) % 2 else 0.0
    offset[group == 4] = (
        (0.0, 10.0, 0.0, -10.0)[(tick // 22) % 4] if tick >= 75 else 0.0
    )
    offset[group == 7] = (0.0, 15.0, 30.0, 45.0, 60.0, 45.0, 30.0, 15.0)[
        min(tick // 70, 7)
    ]
    stop = ((group == 5) & (tick >= 300)) | (
        (group == 6) & (tick >= 200) & (tick < 270)
    )
    direction = horizontal_vector(start + torch.deg2rad(offset))
    return direction * (~stop)[:, None], direction, ~stop
