"""Posture shaping outside the unchanged 252-channel dribbling policy."""

import math

import torch

from g1_soccer.controllers.precision_drive import ARM_START, PrecisionDrive
from g1_soccer.envs.dribble import JOINT_NAMES
from g1_soccer.training.dribble import interactive_env as task
from g1_soccer.training.dribble.precision import horizontal_vector


def exit_angle(a, b):
    return torch.atan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(-1))


def roll(q):
    w, x, y, z = q.unbind(-1)
    return torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))


def posture_values(r, torso, heading):
    """Roll, pitch, heading error, head offset, pelvis roll in degrees and cm."""
    pose = r.body_link_pose_w[:, torso]
    q = pose[:, 3:7]
    w, x, y, z = q.unbind(-1)
    pitch = torch.asin((2 * (w * y - z * x)).clamp(-1, 1))
    facing = torch.stack((1 - 2 * (y * y + z * z), 2 * (w * z + x * y)), dim=-1)
    yaw = exit_angle(heading, facing)
    up = 2 * torch.stack((x * z + w * y, y * z - w * x), -1)
    head = pose[:, :2] + 0.43 * up - r.root_link_pos_w[:, :2]
    lateral = 100 * (head[:, 1] * heading[:, 0] - head[:, 0] * heading[:, 1])
    return torch.stack(
        (
            roll(q).rad2deg(),
            pitch.rad2deg(),
            yaw.rad2deg(),
            lateral,
            roll(r.root_link_quat_w).rad2deg(),
        ),
        -1,
    )


def blend(start, velocity, goal, t):
    u = (t[:, None] / PrecisionDrive.entry_seconds).clamp(0.0, 1.0)
    weight = u**3 * (10 - 15 * u + 6 * u * u)
    out = start - velocity * 0.06 * torch.expm1(-t[:, None] / 0.06)
    return (1 - weight) * out + weight * goal


def penalties(filtered, stop, turn):
    lean, pitch, yaw, head, root = filtered.unbind(-1)

    def cost(outside, s, w):
        d = outside.clamp_min(0).square()
        return w * d / (d + s * s)

    return (
        cost(lean.abs() - 4 + stop, 6, 0.12)
        + cost(head.abs() - 3, 5, 0.06)
        + cost(torch.maximum(-3 * stop - pitch, pitch - 15 + 5 * stop), 10, 0.08)
        + (1 - stop) * (1 - turn) * cost(yaw.abs() - 10, 15, 0.04)
        + stop * cost(root.abs() - 4, 7, 0.04)
    ) * (1 - 0.8 * turn)


def configure(cfg):
    # The trainer builds exactly one 252-D observation after each command.
    # The two stale pre-command manager observations are never consumed.
    cfg.observations = {}
    cfg.events["reset_soccer"].func = reset


def reset(env, env_ids, spawn=None):
    if not hasattr(env, "posture"):
        task.reset(env, env_ids, spawn)
        return
    from mjlab.envs.mdp.events import resolve_env_ids

    env.posture.reset(resolve_env_ids(env, env_ids))


class Posture:
    def __init__(self, env, net, bank, cfg):
        self.env, self.bank = env, bank
        self.r = env.scene["robot"].data
        self.b = env.scene["ball"].data
        self.torso = env.scene["robot"].find_bodies("torso_link")[0][0]
        self.dt = env.step_dt
        self.mean, self.std = net.action_normalizer.mean, net.action_normalizer.std
        term = env.action_manager.get_term("joint_position")
        assert tuple(term.target_names) == JOINT_NAMES and term.cfg.clip is None
        assert torch.allclose(term.scale, self.std.expand_as(term.scale))
        assert torch.allclose(term.offset, self.mean.expand_as(term.offset))
        assert self.dt == 0.02 and torch.all(self.std > 0)
        self.start = torch.zeros_like(env.action_now)
        self.velocity = torch.zeros_like(self.start)
        self.drive = PrecisionDrive(
            self.dt, cfg["precision_control"]["turn_rate_deg_s"]
        )
        self.drive.start(self.start)
        self.drive.elapsed = torch.zeros_like(env.speed_ema)
        self.filtered = self.start.new_zeros((env.num_envs, 5))
        self.turn = torch.zeros_like(env.speed_ema)
        self.stop = torch.zeros_like(self.turn)
        self.weights = self.turn.new_tensor(cfg["posture"]["family_fractions"]).cumsum(
            0
        )
        self.period = torch.zeros_like(env.next_change)
        self.pause = self.period.clone()
        self.angle = self.turn.clone()
        self.origin = self.turn.clone()
        self.time = self.turn.clone()
        self.last_tick = -1
        env.posture = self
        env.reset()

    def reset(self, ids):
        e, b = self.env, self.bank
        idx = torch.randint(len(b["yaw"]), (len(ids),), device=e.device)
        for key, field in [("robot", "root"), ("ball", "ball")]:
            full = b[field][idx]
            full[:, :3] += e.scene.env_origins[ids]
            e.scene[key].write_root_state_to_sim(full, env_ids=ids)
        e.scene["robot"].write_joint_state_to_sim(
            b["q"][idx], b["qd"][idx], env_ids=ids
        )
        self.start[ids] = b["start"][idx]
        self.velocity[ids] = b["velocity"][idx]
        self.drive.anchor[ids] = self.start[ids, ARM_START:]
        self.drive.first_roll[ids] = 1.8
        self.drive.elapsed[ids] = 0.0
        self.filtered[ids] = self.turn[ids] = self.stop[ids] = 0.0
        self.origin[ids] = b["yaw"][idx]
        e.direction[ids] = horizontal_vector(self.origin[ids])
        e.intent.reset(ids, e.direction[ids])
        e.precision.reset(ids, e.direction[ids])
        e.precision.previous_velocity[ids] = b["root"][idx, 7:9]
        e.stop_ticks[ids] = 0
        e.stop_paid[ids] = False
        e.action_now[ids] = e.action_previous[ids] = 0.0
        u = torch.rand(6, len(ids), device=e.device)
        family = torch.bucketize(u[0], self.weights).clamp_max(4)
        e.command_family[ids] = family
        e.command_switch_tick[ids] = torch.where(
            family == 4, u[1] * 4, 86 + u[1] * 60
        ).long()
        self.pause[ids] = (25 + 226 * u[2]).long()
        self.period[ids] = torch.where(
            family == 1, 32 + 50 * u[3], 145 + 50 * u[3]
        ).long()
        delta = torch.where(family == 1, 10 + 20 * u[4], 45 + 135 * u[4])
        self.angle[ids] = torch.deg2rad(delta * torch.where(u[5] < 0.5, -1.0, 1.0))

    def commands(self):
        e = self.env
        if self.last_tick == e.common_step_counter:
            return
        self.last_tick = e.common_step_counter
        age, f = e.episode_length_buf - e.command_switch_tick, e.command_family
        change = (
            ((age // self.period) % 2 == 0)
            & (age >= 0)
            & ((f == 1) | (f == 3) | (f == 4))
        )
        stop = (f == 2) & (age >= 0) & (age % (self.pause + 95) < self.pause)
        req = horizontal_vector(self.origin + change * self.angle) * (~stop[:, None])
        self.apply_request(req, stop)

    def apply_request(self, req, stop):
        e = self.env
        self.time.copy_(self.drive.elapsed)
        v, h = self.drive.steer(
            e.direction, req, self.b.root_link_lin_vel_w[:, :2].norm(dim=-1)
        )
        rate = exit_angle(e.direction, h).abs() / (self.dt * math.radians(60))
        residual = exit_angle(h, req).abs() / math.radians(30)
        strength = torch.maximum(rate, residual).clamp_max(1.0)
        self.turn = torch.maximum(
            (self.turn - self.dt / 0.4).clamp_min(0), torch.where(stop, 0.0, strength)
        )
        self.stop = (
            self.stop + torch.where(stop, self.dt / 0.5, -self.dt / 0.5)
        ).clamp(0.0, 1.0)
        e.input_vector.copy_(v)
        e.input_heading.copy_(h)
        # Match SoccerCourse: command already steered, bypass a second limiter.
        e.intent.update(v, h, dt=self.dt)
        e.direction.copy_(e.intent.direction)

    def actions(self, normalized):
        desired = normalized * self.std + self.mean
        mapped = self.drive.targets(desired, self.r.joint_vel)
        physical = blend(self.start, self.velocity, mapped, self.time)
        return (physical - self.mean) / self.std

    def shaping(self, fraction):
        raw = posture_values(self.r, self.torso, self.env.direction)
        diff = raw - self.filtered
        diff[:, 2] = (diff[:, 2] + 180).remainder(360) - 180
        self.filtered.add_(diff, alpha=1 - math.exp(-self.dt / 0.2))
        self.filtered[:, 2] = (self.filtered[:, 2] + 180).remainder(360) - 180
        cost = penalties(self.filtered, self.stop, self.turn)
        scale = ((self.time - 0.4) / 0.4).clamp(0.0, 1.0) * fraction
        return -cost * scale
