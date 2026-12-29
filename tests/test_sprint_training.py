from types import SimpleNamespace

import torch

from g1_soccer.policies.dribble.networks import (
    DribbleActor,
    DribbleCritic,
    RunningNormalizer,
)
from g1_soccer.training.dribble.sprint import add_branch, features, mix


def test_extra_signal_and_base_stay_independent():
    net = SimpleNamespace(
        actor=DribbleActor(252),
        critic=DribbleCritic(252),
        observation_normalizer=RunningNormalizer(252),
        action_normalizer=RunningNormalizer(29),
        discriminator_normalizer=RunningNormalizer(2100),
        discriminator=torch.nn.Linear(3, 1),
    )
    x = torch.randn(4, 252)
    old = net.actor(x)[0].detach()
    original = {k: v.detach().clone() for k, v in net.actor.state_dict().items()}
    add_branch(net)
    g = torch.tensor([0.0, 0.0, 0.5, 1.0])
    z = features(net, x, g)
    assert torch.equal(z[:, :252], x) and torch.equal(z[:, -1], g)
    assert not net.actor.net[0].weight[:, 252].count_nonzero()
    torch.testing.assert_close(net.actor(z)[0], old)
    opt = torch.optim.Adam(net.actor.parameters(), lr=2.5e-6)
    fast = net.actor(z)[0]
    fast.retain_grad()
    mix(net.base_actor(x)[0], fast, g).sum().backward()
    opt.step()
    assert not fast.grad[:2].count_nonzero()
    assert net.actor.net[0].weight[:, 252].count_nonzero()
    assert torch.equal(mix(net.base_actor(x)[0], net.actor(z)[0], g)[:2], old[:2])
    for k, v in net.base_actor.state_dict().items():
        assert torch.equal(v, original[k])
