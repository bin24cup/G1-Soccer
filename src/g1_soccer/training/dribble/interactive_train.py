"""Isolated PPO+AMP direction training. Probes are bounded; long runs need --approved."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import torch

from g1_soccer.policies.shoot.contact_audit import (
    compiled_ball_ground,
    warp_ball_ground_contacts,
)
from g1_soccer.policies.shoot.rolling_contact import (
    verify_compiled_rolling,
    verify_contact_snapshot,
)
from g1_soccer.training.console_log import (
    format_iteration,
    format_validation,
    rewind_progress,
    write_progress,
)
from g1_soccer.training.dribble import interactive_env as task
from g1_soccer.training.dribble.interactive_networks import ExpertSampler, initialize
from g1_soccer.training.dribble.interactive_validation import evaluate
from g1_soccer.training.dribble.trainer import (
    clipped_policy_loss,
    discriminator_loss,
    gaussian_log_prob,
)


def gae(rewards, values, next_values, terminated, done, gamma=0.99, lam=0.95):
    adv = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (~terminated[t]) * next_values[t] - values[t]
        carry = delta + gamma * lam * (~done[t]) * carry
        adv[t] = carry
    return adv, adv + values


def rng_state():
    return dict(
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all(),
        numpy=np.random.get_state(),
        python=random.getstate(),
    )


def restore_rng(s):
    torch.set_rng_state(s["torch"])
    torch.cuda.set_rng_state_all(s["cuda"])
    np.random.set_state(s["numpy"])
    random.setstate(s["python"])


def completed_samples(config, iteration):
    return (
        int(config.get("sample_offset", 0))
        + iteration * config["num_envs"] * config["rollout_steps"]
    )


def cadence_due(config, iteration, name, legacy_interval):
    interval = config.get(name + "_interval_samples")
    if interval is None:
        return iteration % legacy_interval == 0
    return (
        completed_samples(config, iteration - 1) // interval
        < completed_samples(config, iteration) // interval
    )


def check_sample_budget(config, limit):
    budget = config.get("total_sample_budget")
    if budget is not None and completed_samples(config, limit) > budget:
        raise ValueError(
            "Requested iterations exceed the fixed cumulative sample budget"
        )


def save(
    path,
    net,
    opts,
    iteration,
    stage,
    config,
    best,
    expert_cache,
    *,
    sprint_schedule=None,
):
    payload = dict(
        schema=config.get("checkpoint_schema", "g1-interactive-ppo-amp-v2"),
        iteration=iteration,
        stage=stage,
        config=config,
        best=best,
        completed_samples=completed_samples(config, iteration),
        networks={k: v.state_dict() for k, v in vars(net).items()},
        optimizers={k: v.state_dict() for k, v in opts.items()},
        rng=rng_state(),
        expert_cache=expert_cache,
        validation_streak=config.get("_validation_streak", 0),
        resume_semantics="Weights/Adam/normalizers/RNG/expert cache restored; simulation and on-policy rollout rebuilt.",
    )
    if sprint_schedule is not None:
        payload["sprint_schedule"] = sprint_schedule
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    if path.name == "latest.pt" and path.exists():
        backup = path.with_name("previous.tmp")
        if backup.exists():
            backup.unlink()
        os.link(path, backup)
        backup.replace(path.with_name("previous.pt"))
    temp.replace(path)


def load(path, net, opts, device):
    p = torch.load(path, map_location="cpu", weights_only=False)
    if p["schema"] != "g1-interactive-ppo-amp-v2":
        raise ValueError("Wrong checkpoint schema")
    for k, v in vars(net).items():
        v.load_state_dict(p["networks"][k], strict=True)
    for k, v in opts.items():
        v.load_state_dict(p["optimizers"][k])
    return p


def run(args):
    config = json.loads(args.config.read_text())
    if args.mode == "train" and not args.approved:
        raise SystemExit(
            "Long training requires explicit --approved after user decision."
        )
    if args.mode == "probe" and not 1 <= args.iterations <= 64:
        raise SystemExit("Probe limited to 1..64 optimizer iterations.")
    count = args.num_envs or config["num_envs"]
    micro = args.microbatch or config["microbatch"]
    config["num_envs"] = count
    limit = args.iterations if args.mode == "probe" else config["iterations"]
    check_sample_budget(config, limit)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=args.resume is not None)
    device = torch.device("cuda:0")
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    random.seed(config["seed"])
    torch.backends.cuda.matmul.allow_tf32 = True
    checkpoint = ROOT / config["initial_checkpoint"]
    sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if sha != config["initial_checkpoint_sha256"]:
        raise ValueError("Initialization checkpoint fingerprint changed")
    net = initialize(checkpoint, device)
    # Keep pretrained feature scaling constant for all PPO rollout/update pairs.
    for k, v in vars(net).items():
        if "normalizer" in k:
            v.requires_grad_(False)
    opts = {
        k: torch.optim.Adam(
            getattr(net, k).parameters(), lr=config[k + "_lr"], eps=1e-5
        )
        for k in ("actor", "critic", "discriminator")
    }
    recovered = load(args.resume, net, opts, device) if args.resume else None
    if recovered:
        old = recovered["config"]
        for key in config:
            if key.startswith("_"):
                continue
            if config[key] != old[key]:
                raise ValueError(f"Resume configuration differs: {key}")
    stage = int(recovered["stage"]) if recovered else 0
    promotion_streak = int(recovered.get("validation_streak", 0)) if recovered else 0
    stage_iterations = (
        int(recovered["config"].get("_stage_iterations", 0)) if recovered else 0
    )
    start = int(recovered["iteration"]) if recovered else 0
    if recovered and "completed_samples" in recovered:
        if recovered["completed_samples"] != completed_samples(config, start):
            raise ValueError(
                "Checkpoint cumulative sample count does not match configuration"
            )
    if recovered and (out / "metrics.jsonl").exists():
        rows = (out / "metrics.jsonl").read_text().splitlines()
        committed = [r for r in rows if json.loads(r)["iteration"] <= start]
        uncommitted = [r for r in rows if json.loads(r)["iteration"] > start]
        if uncommitted:
            (out / f"rolled_back_metrics_{time.time_ns()}.jsonl").write_text(
                "\n".join(uncommitted) + "\n"
            )
            (out / "metrics.jsonl").write_text("\n".join(committed) + "\n")
    if recovered:
        rewind_progress(out, start)
    best = recovered["best"] if recovered else [-1.0] * 4
    rolling = config.get("rolling_friction", 0.00625)
    precision = config.get("precision_control")
    env_parameters = dict(
        rolling_friction=rolling,
        contact_capacity=config.get("contact_capacity"),
        stability_training=config.get("stability_training", False),
        precision_control=precision,
    )
    env = task.create_env(net, count, config["seed"], device, stage, **env_parameters)
    contact = verify_compiled_rolling(env.sim.mj_model, rolling)
    geom = compiled_ball_ground(env)
    (out / "compiled_contact.json").write_text(json.dumps(contact, indent=2))
    expert = ExpertSampler(
        ROOT, device, env.step_dt, config["human_reference_fraction"]
    )
    cache_size = config["expert_cache_size"]
    if recovered:
        cache = recovered["expert_cache"].to(device)
    else:
        cache = torch.cat(
            [
                expert.sample(min(1024, cache_size - i))
                for i in range(0, cache_size, 1024)
            ]
        )
    assert cache.shape == (cache_size, 2100) and torch.isfinite(cache).all()
    if not recovered:
        with torch.no_grad():
            net.discriminator_normalizer.mean.copy_(cache.mean(0))
            net.discriminator_normalizer.std.copy_(cache.std(0).clamp_min(0.05))
    if recovered:
        restore_rng(recovered["rng"])
    history = task.MotionHistory(env)
    effective = dict(
        config,
        num_envs=count,
        microbatch=micro,
        mode=args.mode,
        probe_iterations=args.iterations,
        checkpoint_sha256=sha,
        expert_cache_actual=cache_size,
    )
    (out / "configuration.json").write_text(json.dumps(effective, indent=2))
    save(out / "latest.pt", net, opts, start, stage, config, best, cache)
    initial = next(net.actor.parameters()).detach().clone()
    writer = None
    if args.mode == "train":
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(out / "tensorboard"), flush_secs=10)
    warmup = 2
    timings = []
    observed_contact = False
    if start >= limit and (out / "actual_contact.json").exists():
        observed_contact = verify_contact_snapshot(
            json.loads((out / "actual_contact.json").read_text()), rolling
        )
    torch.cuda.reset_peak_memory_stats()
    final_iteration = start
    # Reuse contiguous rollout storage; stacking a list of 2100-D AMP histories
    # otherwise doubles several GiB at the rollout/update boundary.
    shapes = dict(
        obs=(task.OBS_DIM,),
        latent=(29,),
        lp=(),
        value=(),
        next_value=(),
        reward=(),
        term=(),
        done=(),
        disc=(2100,),
        disc_valid=(),
    )
    buffers = {
        key: torch.empty(
            (config["rollout_steps"], count, *shape),
            device=device,
            dtype=torch.bool
            if key in ("term", "done", "disc_valid")
            else torch.float32,
        )
        for key, shape in shapes.items()
    }
    try:
        baseline = out / "precision_baseline.json"
        if (
            precision
            and args.mode == "train"
            and start == config["continuation_iteration"]
            and not baseline.exists()
        ):
            write_progress(out, f"第 {start:,} 轮 | 小角度带球冻结基线开始验证")
            reference = evaluate(net, device, stage, **env_parameters)
            reference["iteration"] = start
            temporary = baseline.with_suffix(".tmp")
            temporary.write_text(json.dumps(reference, indent=2))
            temporary.replace(baseline)
            write_progress(
                out,
                format_validation(reference)
                + f" | 贴脚时间 {reference['retained_fraction']:.1%}",
            )
        for iteration in range(start + 1, limit + 1):
            if (out / "STOP").exists():
                break
            torch.cuda.synchronize()
            begin = time.perf_counter()
            task_total = style_total = 0.0
            if precision:
                falls = torch.zeros((), device=device, dtype=torch.long)
            for step in range(config["rollout_steps"]):
                with torch.no_grad():
                    task.commands(env)
                    obs = task.observation(env)
                    norm = net.observation_normalizer(obs)
                    mean, logstd = net.actor(norm)
                    logstd = logstd.clamp(-5, -0.5)
                    latent = mean + torch.randn_like(mean) * logstd.exp()
                    # Store unbounded Gaussian sample/logp; clipping is the environment action map.
                    action = latent.clamp(-1, 1)
                    lp = gaussian_log_prob(latent, mean, logstd)
                    value = net.critic(norm)
                    env.action_previous = env.action_now
                    env.action_now = action
                    next_obs, r, term, trunc, _ = env.step(action)
                    history.append()
                    disc = history.features()
                    disc_valid = history.valid.clone()
                    logits = net.discriminator(net.discriminator_normalizer(disc))
                    style = (
                        torch.nn.functional.softplus(logits).clamp(max=5.0)
                        * disc_valid
                        * torch.where(
                            env.intent.stop, 0.05, 1.0 - 0.7 * env.intent.turn
                        )
                    )
                    # No cross-episode AMP history and no reset-state timeout bootstrap.
                    task.commands(env)
                    next_value = net.critic(
                        net.observation_normalizer(task.observation(env))
                    )
                    total = r + config["style_weight"] * style - 2.0 * term
                    if precision:
                        fell = env.termination_manager.get_term("fell")
                        total -= precision["fall_cost"] * fell
                        falls += fell.sum()
                    for key, v in dict(
                        obs=obs,
                        latent=latent,
                        lp=lp,
                        value=value,
                        next_value=next_value,
                        reward=total,
                        term=term,
                        done=term | trunc,
                        disc=disc,
                        disc_valid=disc_valid,
                    ).items():
                        buffers[key][step].copy_(v)
                    ids = (term | trunc).nonzero().flatten()
                    if len(ids):
                        env.reset(env_ids=ids)
                        history.reset(ids)
                    task_total += r.mean()
                    style_total += style.mean()
                    if not observed_contact and step == 10:
                        snapshot = warp_ball_ground_contacts(env, geom, step * 0.02)
                        observed_contact = verify_contact_snapshot(snapshot, rolling)
                        if observed_contact:
                            (out / "actual_contact.json").write_text(
                                json.dumps(snapshot, indent=2)
                            )
            rollout_end = time.perf_counter()
            b = buffers
            adv, returns = gae(
                b["reward"], b["value"], b["next_value"], b["term"], b["done"]
            )
            flat = {k: v.flatten(0, 1) for k, v in b.items()}
            adv = adv.flatten()
            adv = (adv - adv.mean()) / adv.std().clamp_min(1e-6)
            returns = returns.flatten()
            n = len(adv)
            batch = config["effective_minibatch"]
            max_kl = 0.0
            last = {}
            actor_stopped = False
            for epoch in range(config["ppo_epochs"]):
                for idx in torch.randperm(n, device=device).split(batch):
                    opts["actor"].zero_grad(set_to_none=True)
                    opts["critic"].zero_grad(set_to_none=True)
                    kl = 0.0
                    for sub in idx.split(micro):
                        norm = net.observation_normalizer(flat["obs"][sub])
                        mean, ls = net.actor(norm)
                        ls = ls.clamp(-5, -0.5)
                        lp = gaussian_log_prob(flat["latent"][sub], mean, ls)
                        actor = clipped_policy_loss(lp, flat["lp"][sub], adv[sub])
                        actor += 0.1 * (mean.abs() - 1).clamp_min(0).square().mean()
                        critic = 0.5 * (net.critic(norm) - returns[sub]).square().mean()
                        weight = len(sub) / len(idx)
                        if not actor_stopped:
                            (actor * weight).backward()
                        (critic * weight).backward()
                        with torch.no_grad():
                            ratio = lp - flat["lp"][sub]
                            kl += float((ratio.exp() - 1 - ratio).mean()) * weight
                    if not actor_stopped and kl > config["target_kl"] * 1.5:
                        actor_stopped = True
                        for group in opts["actor"].param_groups:
                            group["lr"] = max(1e-6, group["lr"] * 0.5)
                    for key in ("critic",) if actor_stopped else ("actor", "critic"):
                        torch.nn.utils.clip_grad_norm_(
                            getattr(net, key).parameters(), 1.0, error_if_nonfinite=True
                        )
                        opts[key].step()
                    last.update(
                        actor_loss=float(actor.detach()),
                        critic_loss=float(critic.detach()),
                    )
                    max_kl = max(max_kl, kl)
            valid_ids = flat["disc_valid"].nonzero().flatten()
            for _ in range(config["discriminator_updates"] if len(valid_ids) else 0):
                opts["discriminator"].zero_grad(set_to_none=True)
                db = config["discriminator_batch"]
                pi = valid_ids[torch.randint(len(valid_ids), (db,), device=device)]
                ei = torch.randint(len(cache), (db,), device=device)
                for offset in range(0, db, micro):
                    ps = pi[offset : offset + micro]
                    es = ei[offset : offset + micro]
                    fake = net.discriminator_normalizer(flat["disc"][ps]).detach()
                    real = (
                        net.discriminator_normalizer(cache[es])
                        .detach()
                        .requires_grad_(True)
                    )
                    fl = net.discriminator(fake)
                    rl = net.discriminator(real)
                    gp = (
                        torch.autograd.grad(rl.sum(), real, create_graph=True)[0]
                        .square()
                        .sum(-1)
                        .mean()
                    )
                    loss = (
                        discriminator_loss(rl, fl)
                        + config["gradient_penalty"] * gp
                        + 0.01 * net.discriminator.out.weight.square().sum()
                    )
                    (loss * len(ps) / db).backward()
                torch.nn.utils.clip_grad_norm_(
                    net.discriminator.parameters(), 10.0, error_if_nonfinite=True
                )
                opts["discriminator"].step()
                last["discriminator_loss"] = float(loss.detach())
            assert all(
                torch.isfinite(p).all()
                for k in opts
                for p in getattr(net, k).parameters()
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            final_iteration = iteration
            stage_iterations += 1
            config["_stage_iterations"] = stage_iterations
            record = dict(
                iteration=iteration,
                stage=stage,
                seconds=elapsed,
                rollout_seconds=rollout_end - begin,
                transitions=n,
                transitions_per_second=n / elapsed,
                task=float(task_total) / config["rollout_steps"],
                style=float(style_total) / config["rollout_steps"],
                max_kl=max_kl,
                **last,
            )
            record["completed_samples"] = completed_samples(config, iteration)
            if "total_sample_budget" in config:
                record["remaining_samples"] = (
                    config["total_sample_budget"] - record["completed_samples"]
                )
            record["actor_lr"] = opts["actor"].param_groups[0]["lr"]
            record["actor_kl_stop"] = actor_stopped
            if precision:
                record["falls"] = int(falls)
            if args.mode == "train" and iteration == start + 1:
                save(
                    out / "latest.pt", net, opts, iteration, stage, config, best, cache
                )
                verified_start = dict(
                    iteration=iteration,
                    mode="train",
                    num_envs=count,
                    microbatch=micro,
                    completed_samples=completed_samples(config, iteration),
                    source_checkpoint_sha256=sha,
                    actual_contact_verified=observed_contact,
                    actor_parameter_change_l2=float(
                        (next(net.actor.parameters()).detach() - initial).norm()
                    ),
                    adam_steps={
                        key: max(int(s["step"]) for s in opt.state.values())
                        if opt.state
                        else 0
                        for key, opt in opts.items()
                    },
                    committed_checkpoint="latest.pt",
                )
                (out / f"start_verified_{iteration:06d}.json").write_text(
                    json.dumps(verified_start, indent=2)
                )
            with (out / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            write_progress(out, format_iteration(record, limit))
            if writer:
                for key, value in record.items():
                    writer.add_scalar("train/" + key, value, iteration)
                for key, value in env.reward_components.items():
                    writer.add_scalar("reward/" + key, float(value.mean()), iteration)
            if iteration - start > warmup:
                timings.append(elapsed)
            if (
                args.mode == "train"
                and cadence_due(
                    config, iteration, "validation", config["validation_interval"]
                )
            ) or (args.mode == "probe" and args.validate_probe and iteration == limit):
                write_progress(out, f"第 {iteration:,} 轮 | 开始验证")
                validation = evaluate(net, device, stage, **env_parameters)
                validation["iteration"] = iteration
                validation["completed_samples"] = completed_samples(config, iteration)
                if writer:
                    writer.add_scalar(
                        "validation/pass_fraction",
                        validation["pass_fraction"],
                        iteration,
                    )
                    writer.add_scalar(
                        "validation/mean_angle_deg",
                        validation["mean_angle_deg"],
                        iteration,
                    )
                with (out / "validation.jsonl").open("a") as f:
                    f.write(json.dumps(validation) + "\n")
                details = (
                    (
                        f" | 贴脚时间 {validation['retained_fraction']:.1%}"
                        f" | 目标球速 {validation['ball_speed_band_fraction']:.1%}"
                        f" | 上身角速度 RMS {validation['trunk_rate_rms_rad_s']:.3f} rad/s"
                    )
                    if precision
                    else ""
                )
                write_progress(out, format_validation(validation) + details)
                score = validation["pass_fraction"]
                if precision:
                    score -= validation["falls"] / validation["count"]
                    score += 0.001 * (
                        validation["ball_speed_band_fraction"]
                        + 0.5 / (1.0 + validation["trunk_rate_rms_rad_s"])
                    )
                if score > best[stage]:
                    best[stage] = score
                    save(
                        out / f"best_stage{stage}.pt",
                        net,
                        opts,
                        iteration,
                        stage,
                        config,
                        best,
                        cache,
                    )
                promotion_streak = (
                    promotion_streak + 1 if validation["pass_fraction"] >= 0.8 else 0
                )
                if (
                    not precision
                    and args.mode == "train"
                    and stage < 3
                    and promotion_streak >= 2
                ):
                    stage += 1
                    env.stage = stage
                    env.reset()
                    history = task.MotionHistory(env)
                    promotion_streak = 0
                    stage_iterations = 0
                    config["_stage_iterations"] = 0
                config["_validation_streak"] = promotion_streak
            if cadence_due(config, iteration, "save", config["save_interval"]):
                save(
                    out / "latest.pt", net, opts, iteration, stage, config, best, cache
                )
                if cadence_due(
                    config, iteration, "milestone", config["milestone_interval"]
                ):
                    save(
                        out / f"iteration_{iteration:06d}.pt",
                        net,
                        opts,
                        iteration,
                        stage,
                        config,
                        best,
                        cache,
                    )
            del flat
        assert observed_contact, "No actual condim=6 ball-ground contact verified"
        save(out / "latest.pt", net, opts, final_iteration, stage, config, best, cache)
        # Verify optimizer/RNG/cache presence and state loading, not just file existence.
        load(out / "latest.pt", net, opts, device)
        adam = {
            k: max(int(s["step"]) for s in opt.state.values()) if opt.state else 0
            for k, opt in opts.items()
        }
        result = dict(
            completed_iterations=final_iteration - start,
            mode=args.mode,
            formal_training_started=args.mode == "train",
            completed_samples=completed_samples(config, final_iteration),
            actual_contact_verified=observed_contact,
            adam_steps=adam,
            checkpoint_restore_verified=True,
            actor_parameter_change_l2=float(
                (next(net.actor.parameters()).detach() - initial).norm()
            ),
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
            measured_iterations=len(timings),
            mean_seconds=float(np.mean(timings)) if timings else None,
            median_seconds=float(np.median(timings)) if timings else None,
            checkpoint_source_unchanged=hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest()
            == sha,
        )
        (out / "result.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result), flush=True)
        if (
            args.mode == "train"
            and final_iteration == limit
            and not (out / "STOP").exists()
        ):
            heldout = [
                evaluate(
                    net,
                    device,
                    stage if precision else 3,
                    seed=seed,
                    count=320,
                    **env_parameters,
                )
                for seed in (943001,)
            ]
            (out / "final_heldout.json").write_text(json.dumps(heldout, indent=2))
    finally:
        if writer:
            writer.close()
        env.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config", type=Path, default=ROOT / "configs/training/dribble.json"
    )
    p.add_argument("--mode", choices=("probe", "train"), required=True)
    p.add_argument("--approved", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--num-envs", type=int)
    p.add_argument("--microbatch", type=int)
    p.add_argument("--iterations", type=int, default=6)
    p.add_argument("--resume", type=Path)
    p.add_argument(
        "--validate-probe",
        action="store_true",
        help="Exercise validation while the full training scene and rollout remain resident",
    )
    args = p.parse_args()
    try:
        run(args)
    except RuntimeError as exc:
        message = str(exc).lower()
        if isinstance(exc, torch.OutOfMemoryError) or (
            "cuda" in message
            and ("out of memory" in message or "out_of_memory" in message)
        ):
            print("INTERACTIVE_TRAIN_CUDA_OOM", flush=True)
            raise SystemExit(86)
        raise


if __name__ == "__main__":
    main()
