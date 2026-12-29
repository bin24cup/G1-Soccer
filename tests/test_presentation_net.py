import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
import torch

from g1_soccer.envs.field import install_field
from g1_soccer.training.shoot.environment import goal_crossing
from g1_soccer.visualization.arena import arena_spec
from g1_soccer.visualization.goal_net import GoalNet

ROOT = Path(__file__).resolve().parents[1]


def test_live_scoring_preserves_original_training_gate():
    before = torch.tensor(
        [[7.9, 1.2, 1.4], [7.9, 1.6, 0.6], [7.9, 0.1, 2.1], [7.9, 0.0, 0.2]]
    )
    after = before + torch.tensor([0.2, 0.0, 0.0])
    goal = torch.tensor([[8.0, 0.0, 0.0]])
    normal = torch.tensor([[1.0, 0.0]])
    assert goal_crossing(before, after, goal, normal).tolist() == [
        False,
        False,
        False,
        True,
    ]
    assert goal_crossing(before, after, goal, normal, 1.5, 2.0).tolist() == [
        True,
        False,
        False,
        True,
    ]


def test_back_net_local_wave_and_reset():
    layout = json.loads((ROOT / "configs/playback/compact_10_course.json").read_text())
    assert (layout["goal_half_width_m"], layout["goal_height_m"]) == (1.5, 2.0)
    scene = SimpleNamespace(spec_fn=None)
    install_field(scene, layout)
    spec = mj.MjSpec.from_string("""<mujoco><asset><material name="robot/black"/><material name="robot/silver"/></asset>
    <worldbody><light/><light/><geom name="terrain" type="plane" size="0 0 .01"/>
    <geom name="ball/ball_collision" size=".11"/></worldbody></mujoco>""")
    scene.spec_fn(spec)
    m = arena_spec(spec, layout)
    net = GoalNet(m, layout)
    q = m.qpos0.copy()
    rest = m.geom_pos[net.ids].copy()
    for dx in [0.03, 0.15, 0.24, 0.21, 0.17, 0.11, 0.03, 0]:
        q[net.index] = dx
        net.step(q, np.array([8.9 + dx, -0.5, 0.3]))
    assert np.any(np.abs(net.disp) > 0.01)
    assert np.all(net.disp[:, [0, -1]] == 0) and np.all(net.disp[-1] == 0)
    assert np.isfinite(m.geom_quat[net.ids]).all()
    assert not np.array_equal(rest, m.geom_pos[net.ids])
    for _ in range(125):
        net.step(q, np.array([8.5, -0.5, 0.11]))
    assert np.array_equal(rest, m.geom_pos[net.ids])
