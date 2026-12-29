"""Screened-reference shooting trainer with explicit validation/save cadence."""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from torch.utils.tensorboard import SummaryWriter

from g1_soccer.policies.dribble.networks import load_ported_networks
from g1_soccer.training.console_log import (
    format_iteration,
    format_validation,
    rewind_progress,
    write_progress,
)
from g1_soccer.training.dribble.interactive_train import gae, restore_rng, rng_state
from g1_soccer.training.shoot.amp import ShotPrior
from g1_soccer.training.shoot.environment import COLLECTORS, ShotEnv
from g1_soccer.utils.assets import asset_path

ROOT = Path(__file__).resolve().parents[4]


class Agent(nn.Module):
    def __init__(self, actor_hidden=(512, 256, 128), critic_hidden=(512, 256, 128)):
        super().__init__()

        def mlp(hidden, out):
            layers = []
            widths = (248, *hidden)
            for inputs, outputs in zip(widths, widths[1:]):
                layers.extend((nn.Linear(inputs, outputs), nn.ELU()))
            return nn.Sequential(*layers, nn.Linear(widths[-1], out))

        self.actor = mlp(actor_hidden, 29)
        self.critic = mlp(critic_hidden, 1)
        self.logstd = nn.Parameter(torch.full((29,), -0.7))
        self.register_buffer("mean", torch.zeros(248))
        self.register_buffer("var", torch.ones(248))
        self.register_buffer("count", torch.tensor(1e-4))

    def norm(self, x):
        return ((x - self.mean) / (self.var + 1e-5).sqrt()).clamp(-10, 10)

    def policy(self, x):
        return Normal(self.actor(self.norm(x)), self.logstd.clamp(-5, 0).exp())

    def value(self, x):
        return self.critic(self.norm(x)).squeeze(-1)

    @torch.no_grad()
    def update_norm(self, x):
        n = len(x)
        delta = x.mean(0) - self.mean
        total = self.count + n
        self.var.copy_(
            (
                self.var * self.count
                + x.var(0, unbiased=False) * n
                + delta.square() * self.count * n / total
            )
            / total
        )
        self.mean.add_(delta * n / total)
        self.count.copy_(total)


@torch.no_grad()
def initialize_standing_actor(agent, source_state):
    old = Agent()
    old.load_state_dict(source_state)
    old_layers = list(old.actor[::2])
    new_layers = list(agent.actor[::2])
    for old_layer, new_layer in zip(old_layers, new_layers, strict=True):
        m, n = old_layer.weight.shape
        if new_layer.in_features < n or new_layer.out_features < m:
            raise ValueError(
                "Standing policy initialization requires preserving the original layer blocks"
            )
        new_layer.weight[:m, :n].copy_(old_layer.weight)
        new_layer.weight[:m, n:].zero_()
        new_layer.bias[:m].copy_(old_layer.bias)
    for key in ("mean", "var", "count"):
        getattr(agent, key).copy_(getattr(old, key))
    generator = torch.Generator().manual_seed(118)
    observations = old.mean + old.var.sqrt() * torch.randn(
        256, 248, generator=generator
    )
    expected = old.policy(observations).mean
    actual = agent.policy(observations).mean
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
    return float((actual - expected).abs().max())


def save(path, agent, prior, opts, i, stage, streak, config):
    temp = path.with_suffix(".tmp")
    torch.save(
        dict(
            schema="g1-shot-ppo-amp-v1",
            agent=agent.state_dict(),
            prior=prior.state_dict(),
            optimizers=[o.state_dict() for o in opts],
            iteration=i,
            stage=stage,
            streak=streak,
            rng=rng_state(),
            config=config,
            completed_samples=i * config["num_envs"] * 32,
            resume_semantics="Weights/Adam/RNG/curriculum restored; physical state and on-policy rollout rebuilt",
        ),
        temp,
    )
    os.replace(temp, path)


@torch.no_grad()
def evaluate(
    agent,
    base,
    stage,
    count=128,
    config=None,
    seed=842001,
    sample_actions=False,
    collector="original",
):
    rng = rng_state()
    env = None
    try:
        env = ShotEnv(
            base, count, seed=seed, stage=stage, config=config, collector=collector
        )
        obs = env.observation()
        alive = torch.ones(count, device="cuda", dtype=torch.bool)
        success = alive & False
        goal = success.clone()
        contact = success.clone()
        shot = success.clone()
        fall = success.clone()
        form_keys = (
            "nonfoot_ground",
            "nonfoot_ball",
            "low_pelvis",
            "new_follow_through",
            "new_settled",
        )
        form_events = (
            {key: success.clone() for key in form_keys} if env.form is not None else {}
        )
        for _ in range(400):
            distribution = agent.policy(obs)
            action = distribution.sample() if sample_actions else distribution.mean
            obs, _, term, trunc, info = env.step(action.clamp(-1, 1))
            success |= alive & info["success"]
            goal |= alive & info["goal"]
            contact |= alive & info["first_touch"]
            shot |= alive & info["new_shot"]
            fall |= alive & info["fall"]
            for key, seen in form_events.items():
                seen |= alive & info[key]
            alive &= ~(term | trunc)
            if not alive.any():
                break
            ids = (term | trunc).nonzero().flatten()
            if len(ids):
                obs = env.reset(ids)
        result = dict(
            stage=stage,
            count=count,
            success=int(success.sum()),
            goals=int(goal.sum()),
            success_rate=float(success.float().mean()),
            contact=int(contact.sum()),
            shots=int(shot.sum()),
            falls=int(fall.sum()),
            seed=seed,
        )
        if form_events:
            result["collision_free_cases"] = count - result["falls"]
            result.update({key: int(seen.sum()) for key, seen in form_events.items()})
        return result
    finally:
        if env:
            env.close()
        restore_rng(rng)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--probe", type=int, default=0)
    p.add_argument("--micro", type=int, default=32768)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--collector", choices=COLLECTORS, default="original")
    a = p.parse_args()
    out = a.run
    out.mkdir(parents=True, exist_ok=True)
    c = json.loads((out / "config.json").read_text())
    torch.manual_seed(c["seed"])
    np.random.seed(c["seed"])
    random.seed(c["seed"])
    torch.set_num_threads(8)
    shot_config = c if c.get("contact_curriculum") else None
    base, _ = load_ported_networks(asset_path(ROOT, "dribble"), "cuda:0")
    for m in vars(base).values():
        m.requires_grad_(False)
    default_hidden = (512, 256, 128)
    agent = Agent(
        c.get("actor_hidden", default_hidden), c.get("critic_hidden", default_hidden)
    )
    if (
        shot_config is not None
        and c.get("standing_checkpoint") is not None
        and not a.resume
    ):
        standing = torch.load(
            ROOT / c["standing_checkpoint"], map_location="cpu", weights_only=False
        )
        if (
            standing["schema"] != "g1-shot-ppo-amp-v1"
            or standing["iteration"] != c["standing_iteration"]
        ):
            raise ValueError("Unexpected standing initialization checkpoint")
        difference = initialize_standing_actor(agent, standing["agent"])
        with torch.no_grad():
            agent.logstd.copy_(
                (c["initial_exploration_rad"] / base.action_normalizer.std.cpu())
                .clamp(0.08, 0.4)
                .log()
            )
        print(
            "INITIAL_ACTOR",
            json.dumps(
                dict(
                    source_iteration=c["standing_iteration"],
                    max_mean_error=difference,
                    actor_parameters=sum(p.numel() for p in agent.actor.parameters())
                    + agent.logstd.numel(),
                    critic_parameters=sum(p.numel() for p in agent.critic.parameters()),
                )
            ),
            flush=True,
        )
        del standing
    agent = agent.cuda()
    prior = ShotPrior(ROOT / c["reference_pairs"], "cuda:0")
    opts = [
        torch.optim.Adam(
            list(agent.actor.parameters()) + [agent.logstd], lr=c["learning_rate"]
        ),
        torch.optim.Adam(agent.critic.parameters(), lr=c["learning_rate"]),
        torch.optim.Adam(prior.parameters(), lr=c["amp_learning_rate"]),
    ]
    start = stage = streak = 0
    initial_policy = c.get("initial_policy")
    if initial_policy and not a.resume:
        path = ROOT / initial_policy["path"]
        import hashlib

        with path.open("rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        if sha != initial_policy["sha256"]:
            raise ValueError("Shooting policy fingerprint changed")
        s = torch.load(path, map_location="cpu", weights_only=True)
        start = s["validation"]["iteration"]
        stage = s["validation"]["stage"]
        if start != initial_policy["iteration"]:
            raise ValueError("Unexpected shooting source iteration")
        agent.load_state_dict(s["agent"], strict=True)
        print(
            "INITIAL_ACTOR",
            json.dumps(
                dict(source=str(path), iteration=start, stage=stage, optimizer_steps=0)
            ),
            flush=True,
        )
        del s
    if a.resume:
        s = torch.load(out / "latest.pt", map_location="cuda", weights_only=False)
        assert s["schema"] == "g1-shot-ppo-amp-v1" and s["config"] == c
        agent.load_state_dict(s["agent"])
        prior.load_state_dict(s["prior"])
        for o, state in zip(opts, s["optimizers"]):
            o.load_state_dict(state)
        # RNG byte tensors must be on CPU when restoring.
        s["rng"]["torch"] = s["rng"]["torch"].cpu()
        s["rng"]["cuda"] = [x.cpu() for x in s["rng"]["cuda"]]
        restore_rng(s["rng"])
        start = s["iteration"]
        stage = s["stage"]
        streak = s["streak"]
        for name in ("metrics", "validation"):
            f = out / (name + ".jsonl")
            if f.exists():
                rows = f.read_text().splitlines()
                kept = [r for r in rows if json.loads(r)["iteration"] <= start]
                discard = [r for r in rows if json.loads(r)["iteration"] > start]
                if discard:
                    (out / (name + f".uncommitted_{time.time_ns()}.jsonl")).write_text(
                        "\n".join(discard) + "\n"
                    )
                f.write_text("\n".join(kept) + ("\n" if kept else ""))
        rewind_progress(out, start)
    env = ShotEnv(
        base,
        c["num_envs"],
        seed=c["seed"],
        stage=stage,
        config=shot_config,
        collector=a.collector,
    )
    rolling = c.get("rolling_friction")
    observed_contact = (out / "actual_contact.json").exists()
    if rolling is not None:
        from g1_soccer.policies.shoot.contact_audit import (
            compiled_ball_ground,
            warp_ball_ground_contacts,
        )
        from g1_soccer.policies.shoot.rolling_contact import (
            verify_compiled_rolling,
            verify_contact_snapshot,
        )

        compiled = verify_compiled_rolling(env.env.sim.mj_model, rolling)
        (out / "compiled_contact.json").write_text(json.dumps(compiled, indent=2))
        ball_ground = compiled_ball_ground(env.env)
    reuse_observation = a.collector != "original"
    if env.form is not None and not a.resume and not initial_policy:
        with torch.no_grad():
            action = env.env.action_manager.get_term("joint_position")
            neutral = env.env.scene["robot"].data.default_joint_pos[
                0, action.target_ids
            ]
            agent.actor[-1].weight.zero_()
            offset = action.offset.reshape(-1, 29)[0]
            scale = action.scale.reshape(-1, 29)[0]
            agent.actor[-1].bias.copy_(((neutral - offset) / scale).clamp(-1, 1))
            agent.logstd.copy_(
                (c["initial_exploration_rad"] / base.action_normalizer.std)
                .clamp(0.08, 0.4)
                .log()
            )
        print(
            "INITIAL_ACTOR",
            json.dumps(
                dict(
                    source="native_neutral_pose",
                    references=c["reference_pairs"],
                    actor_parameters=sum(p.numel() for p in agent.actor.parameters())
                    + agent.logstd.numel(),
                )
            ),
            flush=True,
        )
    writer = (
        None
        if a.check
        else SummaryWriter(
            str(out / "tensorboard"), purge_step=start + 1 if start else None
        )
    )
    n = c["num_envs"]
    T = c["rollout_steps"]
    B = n * T
    assert B * c["max_iterations"] == c["total_sample_budget"]
    buffers = {
        k: torch.empty((T, n, *shape), device="cuda", dtype=dtype)
        for k, shape, dtype in [
            ("obs", (248,), torch.float32),
            ("action", (29,), torch.float32),
            ("logp", (), torch.float32),
            ("value", (), torch.float32),
            ("next", (), torch.float32),
            ("reward", (), torch.float32),
            ("term", (), torch.bool),
            ("done", (), torch.bool),
            ("amp", (116,), torch.float32),
        ]
    }
    last = start
    extra_keys = (
        (
            "nonfoot_ground",
            "nonfoot_ball",
            "low_pelvis",
            "new_follow_through",
            "new_settled",
        )
        if env.form is not None
        else ()
    )
    event_keys = ("first_touch", "new_shot", "new_goal", "fall") + extra_keys
    style_weight = c.get("amp_style_weight", 0.15)
    if not a.resume and not a.check:
        save(out / "latest.pt", agent, prior, opts, start, stage, streak, c)
        os.link(out / "latest.pt", out / "initial.pt")
    try:
        for i in range(
            start + 1,
            min(c["max_iterations"], start + a.probe) + 1
            if a.probe
            else c["max_iterations"] + 1,
        ):
            if (out / "STOP").exists():
                break
            tic = time.perf_counter()
            events = torch.zeros(len(event_keys), device="cuda", dtype=torch.long)
            with torch.no_grad():
                obs = env.observation() if reuse_observation else None
                for t in range(T):
                    if not reuse_observation:
                        obs = env.observation()
                    prev = env.amp_features()
                    dist = agent.policy(obs)
                    action = dist.sample()
                    nextobs, task, term, trunc, info = env.step(action.clamp(-1, 1))
                    if rolling is not None and not observed_contact and t == 10:
                        snapshot = warp_ball_ground_contacts(
                            env.env, ball_ground, t * env.env.step_dt
                        )
                        observed_contact = verify_contact_snapshot(snapshot, rolling)
                        if observed_contact:
                            (out / "actual_contact.json").write_text(
                                json.dumps(snapshot, indent=2)
                            )
                    current = env.amp_features()
                    pair = torch.cat((prev, current), -1)
                    events += torch.stack([info[k].sum() for k in event_keys])
                    style = prior.style_reward(pair)
                    if shot_config is not None:
                        # AMP state concatenates 29 positions and 29 velocities, legs first.
                        leg_speed = current[:, 29:41].abs().mean(dim=-1)
                        style *= (leg_speed / 0.5).clamp(0, 1)
                    if env.form is not None:
                        style *= info["amp_active"]
                    for k, v in dict(
                        obs=obs,
                        action=action,
                        logp=dist.log_prob(action).sum(-1),
                        value=agent.value(obs),
                        next=agent.value(nextobs),
                        reward=(1 - style_weight) * task + style_weight * style,
                        term=term,
                        done=term | trunc,
                        amp=pair,
                    ).items():
                        buffers[k][t].copy_(v)
                    ids = (term | trunc).nonzero().flatten()
                    obs = env.reset(ids) if len(ids) else nextobs
                adv, ret = gae(
                    buffers["reward"],
                    buffers["value"],
                    buffers["next"],
                    buffers["term"],
                    buffers["done"],
                )
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            torch.cuda.synchronize()
            rollout_seconds = time.perf_counter() - tic
            flat = {k: v.flatten(0, 1) for k, v in buffers.items()}
            adv = adv.flatten()
            ret = ret.flatten()
            actor_active = True
            kls = []
            if a.check:
                ids = slice(0, a.micro)
                dist = agent.policy(flat["obs"][ids])
                loss = -(dist.log_prob(flat["action"][ids]).sum(-1) * adv[ids]).mean()
                loss += (agent.value(flat["obs"][ids]) - ret[ids]).square().mean()
                (loss + prior.loss(flat["amp"][:2048])).backward()
                assert all(
                    torch.isfinite(x.grad).all()
                    for group in (agent, prior)
                    for x in group.parameters()
                    if x.grad is not None
                )
                assert all(not opt.state for opt in opts)
                sample_seconds = time.perf_counter() - tic
                validation = evaluate(
                    agent, base, 0, c["validation_cases"], config=shot_config
                )
                exploration = evaluate(
                    agent,
                    base,
                    0,
                    c["validation_cases"],
                    config=shot_config,
                    sample_actions=True,
                )
                print(
                    "ZERO_UPDATE_CHECK",
                    json.dumps(
                        dict(
                            rollout_transitions=B,
                            backward_microbatch=a.micro,
                            sample_plus_one_backward_s=sample_seconds,
                            initial_events=events.tolist(),
                            co_resident_validation=validation,
                            exploration=exploration,
                            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                            expert_pairs=len(prior.expert_pairs),
                            optimizer_updates=0,
                        )
                    ),
                    flush=True,
                )
                return
            for epoch in range(c["ppo_epochs"]):
                order = torch.randperm(B, device="cuda")
                for ids in order.split(c["effective_minibatch"]):
                    opts[0].zero_grad(set_to_none=True)
                    opts[1].zero_grad(set_to_none=True)
                    kl = 0.0
                    for sub in ids.split(a.micro):
                        weight = len(sub) / len(ids)
                        dist = agent.policy(flat["obs"][sub])
                        lp = dist.log_prob(flat["action"][sub]).sum(-1)
                        ratio = (lp - flat["logp"][sub]).exp()
                        if actor_active:
                            loss = (
                                -torch.minimum(
                                    ratio * adv[sub], ratio.clamp(0.8, 1.2) * adv[sub]
                                ).mean()
                                - 0.005 * dist.entropy().sum(-1).mean()
                            )
                            (loss * weight).backward()
                        vl = (agent.value(flat["obs"][sub]) - ret[sub]).square().mean()
                        (vl * weight).backward()
                        kl += (
                            float(
                                ((ratio - 1) - (lp - flat["logp"][sub])).detach().mean()
                            )
                            * weight
                        )
                    if actor_active:
                        nn.utils.clip_grad_norm_(
                            list(agent.actor.parameters()) + [agent.logstd],
                            1,
                            error_if_nonfinite=True,
                        )
                        opts[0].step()
                    nn.utils.clip_grad_norm_(
                        agent.critic.parameters(), 1, error_if_nonfinite=True
                    )
                    opts[1].step()
                    kls.append(kl)
                    if kl > 0.03:
                        actor_active = False
            for _ in range(c.get("amp_updates_per_round", 4)):
                ids = torch.randint(B, (2048,), device="cuda")
                opts[2].zero_grad(set_to_none=True)
                dl = prior.loss(flat["amp"][ids])
                dl.backward()
                nn.utils.clip_grad_norm_(prior.parameters(), 1, error_if_nonfinite=True)
                opts[2].step()
            # Statistics change only after the entire on-policy PPO update.
            agent.update_norm(flat["obs"])
            avgkl = float(np.mean(kls))
            for o in opts[:2]:
                for g in o.param_groups:
                    if avgkl > 0.02:
                        g["lr"] = max(1e-5, g["lr"] / 1.5)
                    elif avgkl < 0.005:
                        g["lr"] = min(c.get("max_learning_rate", 3e-4), g["lr"] * 1.5)
            last = i
            record = dict(
                iteration=i,
                completed_samples=i * B,
                stage=stage,
                seconds=time.perf_counter() - tic,
                rollout_seconds=rollout_seconds,
                collector=a.collector,
                reward=float(buffers["reward"].mean()),
                kl=avgkl,
                disc_loss=float(dl),
                microbatch=a.micro,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
                adam_steps=[
                    max(int(s["step"]) for s in o.state.values()) if o.state else 0
                    for o in opts
                ],
            )
            record.update(
                zip(
                    ("contacts", "shots", "goals", "falls") + extra_keys,
                    events.tolist(),
                )
            )
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            for k in ("reward", "kl", "disc_loss", "seconds"):
                writer.add_scalar("train/" + k, record[k], i)
            write_progress(
                out, format_iteration(record, c["max_iterations"], transitions=B)
            )
            if i % c["validation_interval"] == 0 or (a.probe and i == start + a.probe):
                count = c.get("validation_cases", 128)
                write_progress(out, f"第 {i:,} 轮 | 开始验证 {count:,} 例")
                result = evaluate(
                    agent, base, stage, count, config=shot_config, collector=a.collector
                )
                result["iteration"] = i
                with (out / "validation.jsonl").open("a") as f:
                    f.write(json.dumps(result) + "\n")
                write_progress(out, format_validation(result))
                writer.add_scalar("validation/success_rate", result["success_rate"], i)
                if shot_config is not None:
                    for metric in ("contact", "shots", "goals", "falls") + extra_keys:
                        writer.add_scalar("validation/" + metric, result[metric], i)
                    best = out / f"best_stage{stage}.pt"
                    existing = (
                        torch.load(best, map_location="cpu", weights_only=True)[
                            "validation"
                        ]
                        if best.exists()
                        else {}
                    )
                    if env.form is None:
                        keys = ("success", "goals", "shots", "contact")
                    else:
                        keys = (
                            "success",
                            "new_settled",
                            "new_follow_through",
                            "shots",
                            "collision_free_cases",
                            "goals",
                        )
                    if tuple(result[k] for k in keys) > tuple(
                        existing.get(k, -1) for k in keys
                    ):
                        tmp = best.with_suffix(".tmp")
                        torch.save(
                            dict(agent=agent.state_dict(), validation=result), tmp
                        )
                        tmp.replace(best)
                streak = streak + 1 if result["success_rate"] >= 0.8 else 0
                if stage == 0 and streak >= 2:
                    stage = 1
                    env.stage = 1
                    streak = 0
                    env.reset()
            if (
                i % c["save_interval"] == 0
                or i == start + 1
                or (a.probe and i == start + a.probe)
            ):
                save(out / "latest.pt", agent, prior, opts, i, stage, streak, c)
                if i % c["milestone_interval"] == 0:
                    os.link(out / "latest.pt", out / f"model_{i:05d}.pt")
        save(out / "latest.pt", agent, prior, opts, last, stage, streak, c)
        if (
            shot_config is not None
            and last == c["max_iterations"]
            and not (out / "STOP").exists()
        ):
            best = out / f"best_stage{stage}.pt"
            if not best.is_file():
                best = out / f"best_stage{stage - 1}.pt"
            selected = torch.load(best, map_location="cpu", weights_only=True)
            agent.load_state_dict(selected["agent"])
            result = evaluate(
                agent,
                base,
                stage,
                c["final_test_cases"],
                config=shot_config,
                seed=842991,
            )
            result.update(
                selected_iteration=selected["validation"]["iteration"],
                selected_validation_stage=selected["validation"]["stage"],
            )
            (out / "final_test.json").write_text(json.dumps(result, indent=2) + "\n")
        (out / ("probe_complete.json" if a.probe else "status.json")).write_text(
            json.dumps(
                dict(
                    iteration=last,
                    completed=last == c["max_iterations"],
                    stopped=(out / "STOP").exists(),
                    optimizer_steps=record["adam_steps"] if last > start else None,
                )
            )
        )
    finally:
        if writer is not None:
            writer.close()
        env.close()


if __name__ == "__main__":
    try:
        main()
    except (torch.OutOfMemoryError, RuntimeError) as exc:
        if isinstance(exc, torch.OutOfMemoryError) or (
            "out of memory" in str(exc).lower() and "cuda" in str(exc).lower()
        ):
            print("SHOOT_CUDA_OOM: " + str(exc), flush=True)
            sys.exit(86)
        raise
