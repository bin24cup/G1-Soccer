from __future__ import annotations

import copy
import hashlib
from dataclasses import asdict
from pathlib import Path

import torch

from g1_soccer.utils.assets import asset_path


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def park_ball(env, env_ids):
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ball = env.scene["ball"]
    s = ball.data.default_root_state[env_ids].clone()
    s[:, :3] = env.scene.env_origins[env_ids] + torch.tensor(
        [4.0, 4.0, 0.115], device=env.device
    )
    s[:, 7:] = 0
    ball.write_root_state_to_sim(s, env_ids=env_ids)


def config(root, n, seed=42, play=False, baseline=False):
    from g1_soccer.envs.dribble import make_dribble_env_cfg
    from g1_soccer.policies.dribble.networks import load_ported_networks
    from g1_soccer.policies.shoot.rolling_contact import install_rolling_contact

    root = Path(root)
    amp, _ = load_ported_networks(asset_path(root, "dribble"), "cpu")
    fixed = make_dribble_env_cfg(
        num_envs=n,
        seed=seed,
        phase="D1",
        action_mean=amp.action_normalizer.mean,
        action_std=amp.action_normalizer.std,
    )
    install_rolling_contact(fixed.scene, 0.005)
    if baseline:
        return fixed
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
    from mjlab.tasks.velocity.config.g1.rl_cfg import unitree_g1_ppo_runner_cfg

    native = unitree_g1_flat_env_cfg(play=play)
    # Read native standing pose before reusing fixed physical entities.
    native_reset_pose = copy.deepcopy(native.scene.entities["robot"].init_state)
    mechanical_before = asdict(fixed.scene.entities["robot"].articulation)
    fixed.scene.entities["robot"].init_state = native_reset_pose
    native_sensors = tuple(native.scene.sensors or ())
    # Existing soccer scene/ball/terrain/executor stay intact; only add task sensors.
    old = tuple(fixed.scene.sensors or ())
    names = {s.name for s in old}
    if any(s.name in names for s in native_sensors):
        raise ValueError("Sensor names collide; inspect scene before training")
    fixed.scene.sensors = old + native_sensors
    native.scene = fixed.scene
    native.sim = fixed.sim
    native.decimation = fixed.decimation
    native.viewer = fixed.viewer
    native.seed = seed
    native.auto_reset = not play
    # Do not apply upstream mass/COM/friction/encoder-bias randomization.
    # Keep only its robot reset events; external pushes are off for this baseline.
    native.events = {k: v for k, v in native.events.items() if v.mode == "reset"}
    native.events["park_soccer_ball"] = EventTermCfg(func=park_ball, mode="reset")
    native.curriculum.pop("terrain_levels", None)
    if asdict(native.scene.entities["robot"].articulation) != mechanical_before:
        raise RuntimeError("Actuator configuration changed")
    agent = unitree_g1_ppo_runner_cfg()
    agent.seed = seed
    # Explicitly retain the prior saved PPO hyperparameters.
    agent.num_steps_per_env = 24
    agent.save_interval = 100
    agent.actor.obs_normalization = True
    agent.critic.obs_normalization = True
    agent.algorithm.learning_rate = 0.001
    agent.algorithm.schedule = "adaptive"
    agent.algorithm.entropy_coef = 0.01
    agent.algorithm.desired_kl = 0.01
    agent.algorithm.num_learning_epochs = 5
    agent.algorithm.num_mini_batches = 4
    agent.algorithm.gamma = 0.99
    agent.algorithm.lam = 0.95
    agent.algorithm.clip_param = 0.2
    agent.logger = "tensorboard"
    agent.upload_model = False
    return native, agent
