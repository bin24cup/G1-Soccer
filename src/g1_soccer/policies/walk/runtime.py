"""Native RSL-RL observation/action contract; no second physics environment."""

from __future__ import annotations

from dataclasses import asdict

import torch


class JointBridge:
    def __init__(self, names, canonical, scale, offset, device):
        if len(names) != 29 or len(set(names)) != 29 or set(names) != set(canonical):
            raise ValueError(
                "Native joint targets do not match canonical 29-joint contract"
            )
        self.indices = torch.tensor([canonical.index(n) for n in names], device=device)
        self.scale = (
            torch.as_tensor(scale, device=device, dtype=torch.float32)
            .expand(1, 29)
            .clone()
        )
        self.offset = (
            torch.as_tensor(offset, device=device, dtype=torch.float32)
            .expand(1, 29)
            .clone()
        )
        if (
            not torch.isfinite(self.scale).all()
            or not torch.isfinite(self.offset).all()
            or (self.scale <= 0).any()
        ):
            raise ValueError("Invalid native action affine transform")

    def physical(self, raw):
        if raw.shape != (1, 29) or not torch.isfinite(raw).all():
            raise ValueError("Invalid native actor output")
        result = torch.empty_like(raw)
        result[:, self.indices] = raw * self.scale + self.offset
        return result

    def raw(self, target):
        if target.shape != (1, 29) or not torch.isfinite(target).all():
            raise ValueError("Invalid physical target")
        return (target[:, self.indices] - self.offset) / self.scale


class NativeWalker:
    def __init__(self, env, checkpoint, device, *, actor_only=False):
        from mjlab.rl import RslRlVecEnvWrapper
        from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

        from g1_soccer.envs.dribble import JOINT_NAMES

        class AlreadyResetWrapper(RslRlVecEnvWrapper):
            # Native wrapper normally resets its environment in __init__. This
            # inference-only wrapper deliberately preserves the ONE existing reset.
            def __init__(self, e):
                self.env = e
                self.clip_actions = None
                self.num_envs = e.num_envs
                self.device = torch.device(e.device)
                self.max_episode_length = e.max_episode_length
                self.num_actions = e.action_manager.total_action_dim

        self.env = env
        self.wrapper = AlreadyResetWrapper(env)
        self.runner = VelocityOnPolicyRunner(
            self.wrapper, asdict(env._native_agent_cfg), None, device=device
        )
        self.runner.load(
            str(checkpoint.resolve()), load_cfg={"actor": True} if actor_only else None
        )
        self.policy = self.runner.get_inference_policy(device=device)
        terms = env.action_manager.active_terms
        if len(terms) != 1:
            raise ValueError("Native adapter expects one joint-position action term")
        term = env.action_manager.get_term(terms[0])
        if term.cfg.clip is not None:
            raise ValueError(
                "Native action clipping requires explicit compatibility review"
            )
        scale, offset = term.scale, term.offset
        if env.num_envs > 1:
            # Parallel native stands must share a single physical affine map.
            if not (torch.all(scale == scale[:1]) and torch.all(offset == offset[:1])):
                raise ValueError(
                    "Heterogeneous walk scales need per-environment transport"
                )
            scale, offset = scale[:1], offset[:1]
        self.bridge = JointBridge(
            term.target_names, list(JOINT_NAMES), scale, offset, device
        )
        self.contract = {
            "native_joint_order": list(term.target_names),
            "canonical_joint_order": list(JOINT_NAMES),
            "native_scale": self.bridge.scale.cpu().tolist(),
            "native_offset": self.bridge.offset.cpu().tolist(),
            "checkpoint": str(checkpoint),
            "normalization": "Loaded by native RSL-RL runner, never manually approximated",
            "action_history": "One native ActionManager records inverse-mapped physical targets from every controller",
            "extra_resets": 0,
        }

    @torch.no_grad()
    def target(self, command, *, run=None):
        term = self.env.command_manager.get_term("twist")
        term.vel_command_b[:] = command
        term.is_heading_env[:] = False
        term.is_world_env[:] = False
        term.is_forward_env[:] = False
        term.is_standing_env[:] = command.norm(dim=-1) < 0.05
        obs = self.wrapper.get_observations()
        raw = self.policy(obs)
        if run is not None:
            raw = run.mix(obs, raw)
        return self.bridge.physical(raw)[0].cpu().numpy()


def execute_native(env, native, target):
    # All policies supply radians first; raw normalization is merely the final
    # affine transport into unchanged position actuators. No inverse-action clamp.
    return env.step(native.bridge.raw(target))
