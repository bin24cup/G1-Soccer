"""Fixed command families for interactive dribbling; not a shot success evaluation."""

import math

import torch

from g1_soccer.training.dribble import interactive_env as task
from g1_soccer.training.dribble.precision import CASE_NAMES, validation_command


@torch.no_grad()
def evaluate(net, device, stage, seed=842001, count=320, **env_parameters):
    # Lazy import avoids a cycle with the trainer that owns checkpoint RNG helpers.
    from g1_soccer.training.dribble.interactive_train import restore_rng, rng_state

    rng = rng_state()
    env = None
    try:
        env = task.create_env(net, count, seed, device, stage, **env_parameters)
        env.manual_commands = True
        precision = env.precision is not None
        group = torch.arange(count, device=device) % 8
        start = torch.atan2(env.direction[:, 1], env.direction[:, 0])
        alive = torch.ones(count, dtype=torch.bool, device=device)
        falls = torch.zeros_like(alive)
        ball_lost = torch.zeros_like(alive)
        close = torch.zeros(count, device=device)
        total = close.clone()
        error = close.clone()
        active_count = close.clone()
        moving_count = close.clone()
        progress = close.clone()
        stop_hold = close.clone()
        errors = []
        stop_deadline = torch.zeros(count, device=device, dtype=torch.bool)
        small_turn_ok = torch.ones(count, device=device, dtype=torch.bool)
        if precision:
            moving_live = close.clone()
            live_steps = close.clone()
            in_speed_band = close.clone()
            speed_sum = close.clone()
            trunk_rate_square_sum = close.clone()
            speed_low, speed_high = env.precision.config["ball_speed_mps"]
        for k in range(600):
            if precision:
                env.input_vector, env.input_heading, active = validation_command(
                    group, start, k
                )
            else:
                angle = start.clone()
                active = torch.ones(count, dtype=torch.bool, device=device)
                angle += torch.where(
                    group == 1,
                    torch.full_like(start, math.radians(30) if (k // 75) % 2 else 0),
                    0,
                )
                angle += torch.where(
                    group == 2,
                    torch.full_like(start, math.pi / 2 if (k // 100) % 2 else 0),
                    0,
                )
                angle += torch.where(
                    group == 3, torch.full_like(start, math.pi if k >= 200 else 0), 0
                )
                angle += torch.where(
                    group == 4,
                    torch.full_like(
                        start, math.pi / 2 if (k // 20) % 2 else -math.pi / 2
                    ),
                    0,
                )
                active &= ~((group == 4) & (k % 20 >= 10))
                active &= ~((group == 5) & (k >= 200))
                active &= ~((group == 6) & (k % 120 >= 90))
                active &= ~((group == 7) & (k >= 300))
                env.input_vector = (
                    torch.stack([angle.cos(), angle.sin()], -1) * active[:, None]
                )
                heading = start + torch.where(
                    group == 7, torch.full_like(start, 0.4), torch.zeros_like(start)
                )
                env.input_heading = torch.stack([heading.cos(), heading.sin()], -1)
            task.commands(env)
            mean, _ = net.actor(net.observation_normalizer(task.observation(env)))
            env.action_previous = env.action_now
            env.action_now = mean.clamp(-1, 1)
            _, _, term, trunc, _ = env.step(env.action_now)
            r = env.scene["robot"].data
            b = env.scene["ball"].data
            distance = (
                (
                    b.root_link_pos_w[:, None, :2]
                    - r.body_link_pos_w[:, env.foot_ids, :2]
                )
                .norm(dim=-1)
                .min(-1)
                .values
            )
            speed = b.root_link_lin_vel_w[:, :2].norm(dim=-1)
            body = r.root_link_lin_vel_w[:, :2].norm(dim=-1)
            cos = (b.root_link_lin_vel_w[:, :2] * env.direction).sum(
                -1
            ) / speed.clamp_min(1e-6)
            err = torch.rad2deg(torch.acos(cos.clamp(-1, 1)))
            err = torch.where(speed >= 0.05, err, torch.full_like(err, 90.0))
            if k >= 50:
                controlled = distance < (
                    0.5 if precision else 0.6 + 0.4 * env.intent.strength
                )
                total += 1
                close += alive & controlled
                if precision:
                    moving = active & alive
                    moving_live += moving
                    live_steps += alive
                    speed_sum += torch.where(moving, speed, 0.0)
                    in_speed_band += (
                        moving & (speed >= speed_low) & (speed <= speed_high)
                    )
                    trunk_rate_square_sum += torch.where(
                        alive, r.root_link_ang_vel_b[:, :2].square().sum(-1), 0.0
                    )
                valid = active & (env.intent.turn < 0.2)
                active_count += valid
                error += torch.where(
                    valid, torch.where(alive, err, torch.full_like(err, 180.0)), 0
                )
                moving_count += alive & valid & (speed >= 0.05)
                progress += torch.where(
                    alive & active,
                    (b.root_link_lin_vel_w[:, :2] * env.direction).sum(-1) * 0.02,
                    0,
                )
                stopped = (
                    (speed < 0.15)
                    & (body < 0.10)
                    & (distance < (0.5 if precision else 0.6))
                    & alive
                )
                stop_hold = torch.where(
                    (~active) & stopped, stop_hold + 0.02, torch.zeros_like(stop_hold)
                )
                errors.append(
                    torch.where(
                        valid,
                        torch.where(alive, err, torch.full_like(err, 180.0)),
                        torch.full_like(err, float("nan")),
                    ).cpu()
                )
                if precision:
                    if k == 374:
                        stop_deadline[group == 5] = stop_hold[group == 5] >= 0.5
                    if k == 269:
                        stop_deadline[group == 6] = stop_hold[group == 6] >= 0.5
                else:
                    if k == 274:
                        stop_deadline[group == 5] = stop_hold[group == 5] >= 0.5
                    if k == 374:
                        stop_deadline[group == 7] = stop_hold[group == 7] >= 0.5
                    if k >= 75 and k % 75 == 30:
                        small_turn_ok[group == 1] &= (err[group == 1] <= 20) & (
                            speed[group == 1] > 0.05
                        )
            if precision:
                falls |= alive & env.termination_manager.get_term("fell")
                ball_lost |= alive & env.termination_manager.get_term("ball_too_far")
            alive &= ~term
            ids = (term | trunc).nonzero().flatten()
            if len(ids):
                env.reset(env_ids=ids)
        average = error / active_count.clamp_min(1)
        moving = moving_count / active_count.clamp_min(1)
        stack = torch.stack(errors)
        median = torch.nanquantile(stack, 0.5, dim=0).to(device)
        p95 = torch.nanquantile(stack, 0.95, dim=0).to(device)
        passed = (
            alive
            & (close / total >= 0.9)
            & (median <= 15)
            & (p95 <= 35)
            & (moving >= 0.7)
            & (progress > 0.1)
            & small_turn_ok
        )
        if precision:
            passed &= ((group != 5) | ((stop_hold >= 0.5) & stop_deadline)) & (
                (group != 6) | stop_deadline
            )
            controlled_time = close / total.clamp_min(1.0)
            groups = {}
            for g, name in enumerate(CASE_NAMES):
                mask = group == g
                groups[name] = dict(
                    count=int(mask.sum()),
                    passed=int(passed[mask].sum()),
                    falls=int(falls[mask].sum()),
                    retained_fraction=float(controlled_time[mask].mean()),
                    direction_error_deg=float(average[mask].mean()),
                )
            return dict(
                stage=stage,
                seed=seed,
                count=count,
                success=int(passed.sum()),
                pass_fraction=float(passed.float().mean()),
                mean_angle_deg=float(average.mean()),
                survived=int(alive.sum()),
                falls=int(falls.sum()),
                ball_lost=int(ball_lost.sum()),
                retained_fraction=float(controlled_time.mean()),
                families=groups,
                mean_ball_speed_mps=float(
                    speed_sum.sum() / moving_live.sum().clamp_min(1)
                ),
                ball_speed_band_fraction=float(
                    in_speed_band.sum() / moving_live.sum().clamp_min(1)
                ),
                trunk_rate_rms_rad_s=float(
                    (trunk_rate_square_sum.sum() / live_steps.sum().clamp_min(1)).sqrt()
                ),
                protocol="precision_dribble_v1",
                criteria="No termination; foot-ball distance <0.50m for >=90%; direction median<=15deg and p95<=35deg; moving fraction>=70%; progress>.1m; stop holds 0.5s",
            )
        stop_cases = (group == 5) | (group == 7)
        passed &= (~stop_cases) | ((stop_hold >= 0.5) & stop_deadline)
        families = (
            [0, 1, 5]
            if stage == 0
            else [0, 1, 2, 4, 5]
            if stage == 1
            else list(range(7))
            if stage == 2
            else list(range(8))
        )
        selected = torch.zeros(count, device=device, dtype=torch.bool)
        for g in families:
            selected |= group == g
        stats = {
            str(g): {
                "count": int((group == g).sum()),
                "passed": int(passed[group == g].sum()),
                "mean_direction_error_deg": float(average[group == g].mean()),
            }
            for g in range(8)
        }
        return {
            "stage": stage,
            "seed": seed,
            "count": count,
            "passed": int(passed[selected].sum()),
            "evaluated_for_promotion": int(selected.sum()),
            "pass_fraction": float(passed[selected].float().mean()),
            "mean_angle_deg": float(average.mean()),
            "survived": int(alive.sum()),
            "families": stats,
            "promotion_families": families,
            "handover_preparation_only": True,
            "actual_shot_switch_tested": False,
            "criteria": "survive; controlled >=90%; moving direction median<=15deg and p95<=35deg; moving fraction>=70%; progress>.1m; stop cases stable0.5s by release+1.5s and at end; small-turn direction<=20deg by0.6s",
        }
    finally:
        if env is not None:
            env.close()
        restore_rng(rng)
