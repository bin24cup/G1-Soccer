"""Independent shot-task prototype; no optimizer or changes to dribble modules."""

import math

import torch

from g1_soccer.envs.dribble import (
    JOINT_NAMES,
    character_observation,
    heading_inverse,
    make_dribble_env_cfg,
    quat_rotate,
)
from g1_soccer.policies.shoot.rolling_contact import install_rolling_contact
from g1_soccer.training.dribble import direction_env as dribble

COLLECTORS = ("original", "trim", "compact")


def use_kinematic_forward(sim):
    import mujoco_warp as mjw
    import warp as wp

    # The shot task reads positions and link velocities here. Constraint
    # forces for support and collisions come from each real physics step.
    with wp.ScopedDevice(sim.wp_device):
        with wp.ScopedCapture() as capture:
            mjw.kinematics(sim.wp_model, sim.wp_data)
            mjw.com_pos(sim.wp_model, sim.wp_data)
            mjw.com_vel(sim.wp_model, sim.wp_data)
    graph = capture.graph

    def forward():
        with wp.ScopedDevice(sim.wp_device):
            wp.capture_launch(graph)

    sim.forward = forward


def goal_crossing(previous, current, origin, forward, half_width=1.0, max_height=0.4):
    """Interpolate crossing point, rather than judging end-of-step position."""
    a = ((previous[:, :2] - origin[:, :2]) * forward).sum(-1)
    b = ((current[:, :2] - origin[:, :2]) * forward).sum(-1)
    t = (-a / (b - a).clamp_min(1e-8)).clamp(0, 1)
    crossing = previous + t[:, None] * (current - previous)
    side = torch.stack((-forward[:, 1], forward[:, 0]), -1)
    lateral = ((crossing[:, :2] - origin[:, :2]) * side).sum(-1).abs()
    return (
        (a < 0)
        & (b >= 0)
        & (lateral <= half_width)
        & (crossing[:, 2] >= origin[:, 2])
        & (crossing[:, 2] <= origin[:, 2] + max_height)
    )


class ShotEnv:
    """PPO-facing API: reset -> obs; step -> obs, reward, terminated, truncated, info.

    Stages 0/1 implement still-ball/random approach. Stage 2 requires a validated
    dribble-state bank and is intentionally not silently replaced by random poses.
    Contact detection accumulates geometric foot-ball contacts across physics substeps.
    """

    def __init__(
        self,
        net,
        count=16,
        seed=20261118,
        device="cuda:0",
        stage=0,
        config=None,
        collector="original",
        *,
        rolling_friction=None,
        contact_capacity=None,
    ):
        if stage not in (0, 1):
            raise ValueError("Stage 2 requires a validated full-state handover bank")
        from mjlab.envs import ManagerBasedRlEnv

        self.config = config
        self.form = config.get("shot_form") if config is not None else None
        mean, scale = net.action_normalizer.mean.cpu(), net.action_normalizer.std.cpu()
        cfg = make_dribble_env_cfg(
            num_envs=count, seed=seed, phase="D1", action_mean=mean, action_std=scale
        )
        settings = config or {}
        cfg.sim.nconmax = (
            contact_capacity
            if contact_capacity is not None
            else settings.get("contact_capacity")
        )
        cfg.auto_reset = False
        cfg.episode_length_s = 8
        if self.form is not None:
            from mjlab.asset_zoo.robots.unitree_g1.g1_constants import HOME_KEYFRAME

            cfg.scene.entities["robot"].init_state = HOME_KEYFRAME
        if config is not None:
            cfg.actions["joint_position"].preserve_order = True
        cfg.events["reset_soccer"].func = dribble.reset
        if collector == "original":
            cfg.rewards["soccer_task"].func = dribble.reward
            cfg.observations["actor"].terms["dribbleamp"].func = dribble.observation
            cfg.observations["critic"].terms["dribbleamp"].func = dribble.observation
        else:
            # ShotEnv computes the observation and reward consumed by PPO.
            cfg.rewards = {}
            cfg.observations = {}
        # A successful shot must be allowed to leave the dribble radius.
        del cfg.terminations["ball_too_far"]
        if rolling_friction is None:
            rolling_friction = settings.get("rolling_friction", 0.00625)
        install_rolling_contact(cfg.scene, rolling_friction)
        self.env = ManagerBasedRlEnv(cfg, device=device)
        e = self.env
        e.stage = 0
        e.direction = torch.zeros(count, 2, device=device)
        e.next_change = torch.zeros(count, dtype=torch.long, device=device)
        e.speed_ema = torch.zeros(count, device=device)
        e.action_now = torch.zeros(count, 29, device=device)
        e.action_previous = e.action_now.clone()
        self.action_transport = None
        self.recording = True
        self._bind_tracking(e, count, device, stage, config)
        if collector == "compact":
            use_kinematic_forward(e.sim)
        self.reset()

    @classmethod
    def attach(cls, env, stage, config, action_mean, action_scale, action_transport):
        """Use the trained shot observation and tracker in an already-running scene."""
        self = cls.__new__(cls)
        self.env = env
        self.config = config
        self.form = config.get("shot_form")
        self.action_transport = action_transport
        self.recording = False
        self._bind_tracking(
            env, env.num_envs, env.device, stage, config, (action_mean, action_scale)
        )
        return self

    def _bind_tracking(self, e, count, device, stage, config, action_parameters=None):
        self.stage = stage
        self.device = device
        self.num_envs = count
        self.goal = torch.zeros(count, 3, device=device)
        self.forward = torch.zeros(count, 2, device=device)
        self.goal_normal = None
        self.touched = torch.zeros(count, dtype=torch.bool, device=device)
        self.scored = self.touched.clone()
        self.shot = self.touched.clone()
        self.recovery = torch.zeros(count, device=device)
        self.steps = torch.zeros(count, dtype=torch.long, device=device)
        self.previous_ball = torch.zeros(count, 3, device=device)
        if config is not None:
            robot = e.scene["robot"]
            if action_parameters is None:
                action = e.action_manager.get_term("joint_position")
                if tuple(action.target_names) != JOINT_NAMES:
                    raise ValueError(
                        "Shooting action target order differs from the G1 contract"
                    )
                ids, mean, scale = action.target_ids, action.offset, action.scale
            else:
                ids, names = robot.find_joints(JOINT_NAMES, preserve_order=True)
                if tuple(names) != JOINT_NAMES:
                    raise ValueError(
                        "Attached robot joint order differs from the G1 contract"
                    )
                mean, scale = action_parameters
            self.foot_ids = robot.find_bodies(
                ("left_ankle_roll_link", "right_ankle_roll_link"), preserve_order=True
            )[0]
            limits = robot.data.joint_pos_limits[:, ids]
            self.action_lower = ((limits[..., 0] - mean) / scale).clamp_min(-1)
            self.action_upper = ((limits[..., 1] - mean) / scale).clamp_max(1)
            self.best_ball_speed = torch.zeros(count, device=device)
        model = e.sim.mj_model
        import mujoco

        self.ball_geoms = e.scene["ball"].data.indexing.geom_ids.to(device)
        self.foot_geoms = torch.tensor(
            [
                i
                for i in range(model.ngeom)
                if any(
                    n
                    in (
                        mujoco.mj_id2name(
                            model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[i])
                        )
                        or ""
                    )
                    for n in ("left_ankle_roll_link", "right_ankle_roll_link")
                )
            ],
            device=device,
        )
        assert self.foot_geoms.numel() > 0
        self.contacts = torch.zeros(count, dtype=torch.bool, device=device)
        native_step = e.sim.step
        if self.form is not None:
            from g1_soccer.training.shoot.contacts import ShotContacts

            self.contact_audit = ShotContacts(
                e.sim, count, device, self.form["support_force_n"]
            )
            self.strike_age = torch.zeros_like(self.steps)
            self.strike_leg = torch.zeros_like(self.steps)
            self.strike_origin = torch.zeros_like(self.recovery)
            self.followed_through = torch.zeros_like(self.shot)
            self.settle_ticks = torch.zeros_like(self.steps)
            self.settled_once = torch.zeros_like(self.shot)
            self.required_settle_ticks = math.ceil(
                self.form["stable_seconds"] / e.step_dt
            )
            self.follow_window = math.ceil(self.form["follow_seconds"] / e.step_dt)

            def step_and_record():
                native_step()
                if self.recording:
                    self.contact_audit.record_substep()
        else:

            def step_and_record():
                native_step()
                if self.recording:
                    self.contacts.logical_or_(self.foot_contact())

        e.sim.step = step_and_record

    def start_live(self, goal, forward, goal_normal=None):
        self.goal.copy_(goal)
        self.forward.copy_(forward)
        self.goal_normal = goal_normal
        self._initialize_attempt(slice(None))
        self.recording = True

    def reset(self, ids=None):
        e = self.env
        if ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        e.reset(env_ids=ids)
        r = e.scene["robot"].data
        # Small standing-pose perturbation; no arbitrary/fallen starting poses.
        q = (
            r.joint_pos[ids].clone()
            + (torch.rand(len(ids), 29, device=self.device) - 0.5) * 0.06
        )
        e.scene["robot"].write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
        forward = e.direction[ids]
        side = torch.stack((-forward[:, 1], forward[:, 0]), -1)
        b = e.scene["ball"].data
        state = torch.cat(
            (
                b.root_link_pos_w[ids],
                b.root_link_quat_w[ids],
                b.root_link_lin_vel_w[ids],
                b.root_link_ang_vel_w[ids],
            ),
            -1,
        )
        distance = 0.4 + torch.rand(len(ids), device=self.device) * (
            0.12 if self.stage == 0 else 0.35
        )
        lateral = 0.10 + (torch.rand(len(ids), device=self.device) - 0.5) * (
            0.08 if self.stage == 0 else 0.4
        )
        if self.config is not None:
            stage_cfg = self.config[f"stage{self.stage}"]
            lo, hi = stage_cfg["ball_forward_m"]
            distance = lo + (hi - lo) * torch.rand_like(distance)
            lo, hi = stage_cfg["ball_lateral_m"]
            lateral = lo + (hi - lo) * torch.rand_like(lateral)
        state[:, :2] = (
            r.root_link_pos_w[ids, :2]
            + forward * distance[:, None]
            + side * lateral[:, None]
        )
        state[:, 7:] = 0
        if self.stage == 1:
            state[:, 7:9] = (torch.rand(len(ids), 2, device=self.device) - 0.5) * 0.4
        e.scene["ball"].write_root_state_to_sim(state, env_ids=ids)
        # Refresh derived kinematics after writing reset state.
        e.sim.forward()
        e.scene.update(dt=0.0)
        angle = torch.atan2(forward[:, 1], forward[:, 0]) + (
            torch.rand(len(ids), device=self.device) - 0.5
        ) * (math.radians(10) if self.stage == 0 else math.radians(50))
        goal_lo, goal_hi = 3.0, 10.0
        if self.config is not None:
            lo, hi = stage_cfg["goal_yaw_deg"]
            angle = torch.atan2(forward[:, 1], forward[:, 0]) + torch.deg2rad(
                lo + (hi - lo) * torch.rand_like(angle)
            )
            goal_lo, goal_hi = stage_cfg["goal_distance_m"]
            self.best_ball_speed[ids] = 0
        self.forward[ids] = torch.stack((angle.cos(), angle.sin()), -1)
        self.goal[ids, :2] = state[:, :2] + self.forward[ids] * (
            goal_lo + (goal_hi - goal_lo) * torch.rand(len(ids), 1, device=self.device)
        )
        self.goal[ids, 2] = e.scene.env_origins[ids, 2]
        self._initialize_attempt(ids)
        return self.observation()

    def _initialize_attempt(self, ids):
        self.touched[ids] = False
        self.scored[ids] = False
        self.shot[ids] = False
        self.recovery[ids] = 0
        self.steps[ids] = 0
        if self.config is not None:
            self.best_ball_speed[ids] = 0
        if self.form is not None:
            self.strike_age[ids] = 0
            self.strike_leg[ids] = 0
            self.strike_origin[ids] = 0
            self.followed_through[ids] = False
            self.settle_ticks[ids] = 0
            self.settled_once[ids] = False
        self.previous_ball[ids] = self.env.scene["ball"].data.root_link_pos_w[ids]

    def observation(self):
        e = self.env
        r = e.scene["robot"].data
        b = e.scene["ball"].data
        hi = heading_inverse(r.root_link_quat_w)
        fields = [
            character_observation(e),
            quat_rotate(hi, b.root_link_pos_w - r.root_link_pos_w),
            quat_rotate(hi, b.root_link_lin_vel_w),
            quat_rotate(hi, self.goal - r.root_link_pos_w),
            self.shot[:, None].float(),
            (self.steps.float() * 0.02 / 8)[:, None],
        ]
        return torch.cat(fields, -1)  # 248; not the 246-D dribble actor ABI.

    def amp_features(self):
        r = self.env.scene["robot"].data
        return torch.cat((r.joint_pos, r.joint_vel), -1)

    def foot_distance(self, ball_position):
        feet = self.env.scene["robot"].data.body_link_pos_w[:, self.foot_ids, :2]
        return (feet - ball_position[:, None, :2]).norm(dim=-1).amin(dim=-1)

    def foot_contact(self):
        e = self.env
        c = e.sim.data.contact
        n = int(e.sim.data.nacon[0])
        g = c.geom[:n]
        world = c.worldid[:n].long()
        hit = (
            (
                torch.isin(g[:, 0], self.ball_geoms)
                & torch.isin(g[:, 1], self.foot_geoms)
            )
            | (
                torch.isin(g[:, 1], self.ball_geoms)
                & torch.isin(g[:, 0], self.foot_geoms)
            )
        ) & (c.dist[:n] <= 0)
        counts = torch.zeros(self.num_envs, device=self.device)
        counts.scatter_add_(
            0, world[hit], torch.ones_like(world[hit], dtype=counts.dtype)
        )
        return counts > 0

    def step(self, action):
        e = self.env
        e.action_previous = e.action_now
        e.action_now = (
            action.clamp(self.action_lower, self.action_upper)
            if self.config is not None
            else action.clamp(-1, 1)
        )
        if self.config is not None:
            previous_approach = self.foot_distance(self.previous_ball)
        self.contacts.zero_()
        if self.form is not None:
            self.contact_audit.reset_step()
        execution = (
            e.action_now
            if self.action_transport is None
            else self.action_transport(e.action_now)
        )
        _, _, terminated, truncated, _ = e.step(execution)
        self.steps += 1
        r = e.scene["robot"].data
        b = e.scene["ball"].data
        touch = self.contacts.clone()
        if self.form is not None:
            nonfoot_ground, nonfoot_ball = (self.contact_audit.invalid != 0).unbind(
                dim=1
            )
            pelvis_height = r.root_link_pos_w[:, 2] - e.scene.env_origins[:, 2]
            too_low = pelvis_height < self.form["min_pelvis_m"]
            terminated = terminated | nonfoot_ground | nonfoot_ball | too_low
            touch = (self.contact_audit.any_touch != 0).any(dim=1) & ~terminated
        first_touch = touch & ~self.touched
        self.touched |= touch
        v = b.root_link_lin_vel_w[:, :2]
        forward_speed = (v * self.forward).sum(-1)
        new_shot = touch & (forward_speed > 1.0) & ~self.shot
        if self.form is not None:
            supported = (self.contact_audit.supported_touch != 0) & ~terminated[:, None]
            new_shot &= supported.any(dim=1)
            previous_shot = self.shot.clone()
        self.shot |= new_shot
        crossed = goal_crossing(
            self.previous_ball,
            b.root_link_pos_w,
            self.goal,
            self.forward if self.goal_normal is None else self.goal_normal,
            **getattr(self, "live_goal_size", {}),
        )
        new_goal = crossed & self.shot & ~self.scored
        if self.form is not None:
            new_goal &= ~terminated
        self.scored |= new_goal
        upright = 1 - 2 * r.root_link_quat_w[:, 1:3].square().sum(-1)
        stable = (
            (upright > 0.94)
            & (r.root_link_lin_vel_w.norm(dim=-1) < 0.4)
            & (r.root_link_ang_vel_w.norm(dim=-1) < 0.6)
        )
        if self.form is None:
            self.recovery = torch.where(
                self.shot & stable,
                self.recovery + 0.02,
                torch.zeros_like(self.recovery),
            )
        else:
            self.strike_leg = torch.where(
                new_shot, supported[:, 1].long(), self.strike_leg
            )
            ankles = r.body_link_pos_w[:, self.foot_ids, :2]
            strike_ankle = ankles.gather(
                1, self.strike_leg[:, None, None].expand(-1, 1, 2)
            ).squeeze(1)
            ankle_progress = (
                (strike_ankle - e.scene.env_origins[:, :2]) * self.forward
            ).sum(dim=-1)
            self.strike_origin = torch.where(
                new_shot, ankle_progress, self.strike_origin
            )
            self.strike_age += previous_shot.long()
            new_follow = (
                previous_shot
                & ~self.followed_through
                & ~terminated
                & (self.strike_age <= self.follow_window)
            )
            new_follow &= (
                ankle_progress - self.strike_origin >= self.form["follow_distance_m"]
            )
            self.followed_through |= new_follow
            stable &= (self.contact_audit.both_supported != 0) & ~terminated
            stable &= (
                r.root_link_lin_vel_w.norm(dim=-1) < self.form["stable_linear_m_s"]
            )
            stable &= (
                r.root_link_ang_vel_w.norm(dim=-1) < self.form["stable_angular_rad_s"]
            )
            self.settle_ticks = torch.where(
                self.followed_through & stable, self.settle_ticks + 1, 0
            )
            self.recovery = self.settle_ticks.float() * e.step_dt
        behind = b.root_link_pos_w[:, :2] - 0.45 * self.forward
        distance = (r.root_link_pos_w[:, :2] - behind).norm(dim=-1)
        approach = torch.exp(-3 * distance.square()) * (~self.shot)
        lateral = (v[:, 0] * self.forward[:, 1] - v[:, 1] * self.forward[:, 0]).abs()
        success = self.scored & (self.recovery >= 0.5)
        if self.form is not None:
            settled = self.settle_ticks >= self.required_settle_ticks
            new_settled = settled & ~self.settled_once
            self.settled_once |= settled
            success = self.scored & settled & ~terminated
        if self.config is None:
            reward = (
                approach
                + new_shot.float() * forward_speed.clamp(0, 12)
                + 20 * new_goal.float()
            )
            reward += self.shot.float() * (
                0.3 * upright - 0.1 * r.root_link_lin_vel_w.square().sum(-1)
            )
            reward -= (
                0.02 * (e.action_now - e.action_previous).square().mean(-1)
                + 0.2 * (1 - upright)
                + 0.1 * lateral * self.shot
            )
        else:
            near = self.foot_distance(b.root_link_pos_w)
            progress = (previous_approach - near).clamp(-0.15, 0.15) * (~self.shot)
            to_goal = self.goal[:, :2] - self.previous_ball[:, :2]
            aim = to_goal / to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            shot_speed = (v * aim).sum(-1).clamp(0, 6) * touch
            if self.form is not None:
                shot_speed *= supported.any(dim=1)
            faster = torch.maximum(shot_speed, self.best_ball_speed)
            reward = (
                4 * progress + 0.3 * first_touch + 1.5 * (faster - self.best_ball_speed)
            )
            if self.form is None:
                reward += 2 * new_shot + 20 * new_goal + 2 * success
            else:
                reward += 2 * new_shot + new_follow + 2 * new_settled + 20 * success
                if self.config.get("recovery_reward"):
                    # Keep clean goals valuable and train deceleration only after the kick follows through.
                    recovering = self.followed_through & ~terminated
                    linear = r.root_link_lin_vel_w.norm(dim=-1)
                    angular = r.root_link_ang_vel_w.norm(dim=-1)
                    motion = (linear / 0.20).square() + (angular / 0.50).square()
                    reward += 8 * new_goal + 2 * new_settled
                    reward += recovering * (0.12 * stable - 0.05 * motion.clamp(max=6))
            reward -= 0.02 * (e.action_now - e.action_previous).square().mean(
                -1
            ) + 0.1 * (1 - upright)
            self.best_ball_speed.copy_(faster)
        reward -= 5 * terminated.float()
        if self.form is not None:
            reward -= 5 * (nonfoot_ground | nonfoot_ball | too_low).float()
        fell = terminated.clone()
        terminated = terminated | success
        self.previous_ball.copy_(b.root_link_pos_w)
        info = dict(
            contact=touch,
            shot=self.shot.clone(),
            goal=self.scored.clone(),
            success=success,
            first_touch=first_touch,
            new_shot=new_shot,
            new_goal=new_goal,
            fall=fell,
            recovery_s=self.recovery.clone(),
            amp_reward_included=False,
        )
        if self.form is not None:
            info.update(
                nonfoot_ground=nonfoot_ground,
                nonfoot_ball=nonfoot_ball,
                low_pelvis=too_low,
                new_follow_through=new_follow,
                new_settled=new_settled,
                amp_active=(~self.shot | (self.strike_age <= self.follow_window))
                & ~fell,
            )
        return self.observation(), reward, terminated, truncated, info

    def close(self):
        self.env.close()
