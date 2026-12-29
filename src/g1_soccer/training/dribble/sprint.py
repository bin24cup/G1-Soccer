"""The 253rd input is appended after the unchanged 252-D normalization."""

import torch

from g1_soccer.policies.dribble.networks import DribbleActor, DribbleCritic
from g1_soccer.training.dribble import posture
from g1_soccer.training.dribble.precision import PrecisionControl, horizontal_vector
from g1_soccer.training.dribble.sprint_proposal import next_fraction, speed_terms


def expand(module, cls):
    state = module.state_dict()
    assert state["net.0.weight"].shape == (1024, 252)
    state["net.0.weight"] = torch.nn.functional.pad(state["net.0.weight"], (0, 1))
    return_module = cls(253).to(state["net.0.weight"].device)
    return_module.load_state_dict(state)
    return return_module


def add_branch(net):
    net.base_actor = net.actor.eval().requires_grad_(False)
    net.actor = expand(net.base_actor, DribbleActor)
    net.critic = expand(net.critic, DribbleCritic)
    net.discriminator.train().requires_grad_(True)
    for m in (
        net.observation_normalizer,
        net.action_normalizer,
        net.discriminator_normalizer,
    ):
        m.eval().requires_grad_(False)


def mix(base, fast, g):
    w = g[:, None]
    return torch.where(w == 0, base, torch.lerp(base, fast, w))


def advance(g, shift, direction, request, cfg):
    return next_fraction(
        g,
        shift,
        request.square().sum(-1) > 1.0e-12,
        posture.exit_angle(direction, request).rad2deg(),
        cfg,
    )


def features(net, observation, g):
    return torch.cat((net.observation_normalizer(observation), g[:, None]), -1)


class SprintControl(PrecisionControl):
    def reward(self, env, base, distance):
        terms = super().reward(env, base, distance)
        d, x = env.posture, env.intent
        d.near = distance <= d.cfg["advance"]["near_m"]
        v = d.b.root_link_lin_vel_w[:, :2]
        forward = (x.direction * v).sum(-1)
        side = v[:, 0] * x.direction[:, 1] - v[:, 1] * x.direction[:, 0]
        body = (d.r.root_link_lin_vel_w[:, :2] * x.direction).sum(-1)
        return speed_terms(
            terms, d.g, x.strength, forward, side, distance, body, d.high, d.cfg
        )


class Sprint(posture.Posture):
    def __init__(self, env, net, bank, cfg):
        self.cfg = cfg["sprint"]
        self.high = self.cfg["speed_curriculum_mps"][0]
        self.g = torch.zeros_like(env.speed_ema)
        self.burst_start = torch.zeros_like(env.next_change)
        env.precision = SprintControl(env, cfg["precision_control"])
        super().__init__(env, net, bank, cfg)

    def reset(self, ids):
        super().reset(ids)
        e = self.env
        self.g[ids] = 0.0
        u = torch.rand(5, len(ids), device=e.device)
        self.burst_start[ids] = (u[0] * 70).long()
        e.command_switch_tick[ids] = (120 + u[1] * 60).long()
        self.period[ids] = (65 + 50 * u[2]).long()
        self.pause[ids] = (25 + 45 * u[3]).long()
        deg = torch.where(e.command_family[ids] == 2, 10 + 20 * u[4], 65 + 115 * u[4])
        self.angle[ids] = self.angle[ids].sign() * torch.deg2rad(deg)

    def commands(self):
        e = self.env
        if self.last_tick == e.common_step_counter:
            return
        self.last_tick = e.common_step_counter
        t, f = e.episode_length_buf, e.command_family
        age = t - e.command_switch_tick
        change = (age >= 0) & ((age // self.period) % 2 == 0) & ((f == 2) | (f == 3))
        stop = (f == 4) & (age >= 0) & (age % (self.pause + 140) < self.pause)
        req = horizontal_vector(self.origin + change * self.angle) * (~stop[:, None])
        elapsed = t - self.burst_start
        shift = (elapsed >= 0) & (
            (f != 1) | (elapsed % (self.pause + self.period) < self.pause)
        )
        self.g = advance(self.g, shift, e.direction, req, self.cfg)
        self.apply_request(req, stop)
