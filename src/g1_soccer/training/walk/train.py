"""Native MJLab velocity PPO on the soccer robot with the ball parked."""

import json
from dataclasses import asdict

import torch

from g1_soccer.envs.walk.task import config


def run(root, output, *, check):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

    opts = json.loads((root / "configs/training/walk.json").read_text())
    seed = opts["seed"]
    torch.manual_seed(seed)
    device = "cpu" if check else "cuda:0"
    cfg, agent = config(root, 1 if check else opts["num_envs"], seed)
    agent.max_iterations = opts["iterations"]
    agent.save_interval = opts["save_interval"]
    env = ManagerBasedRlEnv(cfg, device=device)
    try:
        env._soccer_phase = "D1"
        wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
        if not check:
            output.mkdir(parents=True, exist_ok=False)
            (output / "agent.json").write_text(json.dumps(asdict(agent), indent=2))
            (output / "settings.json").write_text(json.dumps(opts, indent=2))
        runner = VelocityOnPolicyRunner(
            wrapped, asdict(agent), None if check else str(output), device=device
        )
        if check:
            with torch.inference_mode():
                obs = wrapped.get_observations()
                action = runner.get_inference_policy(device=device)(obs)
                if action.shape != (1, 29) or not torch.isfinite(action).all():
                    raise ValueError("Invalid G1 walking action")
                print(
                    "Walk PPO:",
                    {k: list(v.shape) for k, v in obs.items()},
                    "->",
                    list(action.shape),
                    "without updates",
                )
            return
        try:
            runner.learn(
                num_learning_iterations=agent.max_iterations, init_at_random_ep_len=True
            )
        except KeyboardInterrupt:
            runner.save(str(output / "interrupted.pt"))
            raise
        runner.save(str(output / "final.pt"))
    finally:
        env.close()
