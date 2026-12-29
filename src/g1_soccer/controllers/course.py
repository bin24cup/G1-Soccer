"""One live MuJoCo Warp scene for walking, dribbling, shooting and backflip."""

import json
import math
import re

import numpy as np
import torch

from g1_soccer.controllers.handoff import CourseHandoff
from g1_soccer.controllers.precision_drive import PrecisionDrive
from g1_soccer.envs.dribble import JOINT_NAMES
from g1_soccer.envs.field import POLE_RADIUS, install_field, segment_distance
from g1_soccer.envs.walk.task import config as native_walk_config
from g1_soccer.policies.motion.runtime import Celebration
from g1_soccer.policies.shoot.setpiece_geometry import wrap
from g1_soccer.policies.walk.runtime import NativeWalker
from g1_soccer.training.dribble import interactive_env
from g1_soccer.training.shoot.environment import ShotEnv, goal_crossing
from g1_soccer.training.shoot.screened_train import Agent
from g1_soccer.utils.assets import MOTION, asset_path, load_bundle
from g1_soccer.utils.state import state_numpy


class SoccerCourse:
    run = None

    def __init__(
        self,
        root,
        net,
        seed,
        device,
        dribble_stage,
        rolling_friction,
        walk_checkpoint,
        shot_checkpoint,
        shot_configuration,
        layout=None,
        *,
        precision_control=None,
        sprint=None,
    ):
        self.sprint = sprint
        self.precision_control = precision_control
        self.layout = (
            json.loads((asset_path(root, "course_layout")).read_text())
            if layout is None
            else layout
        )
        configuration = json.loads(shot_configuration.read_text())
        checkpoint = torch.load(shot_checkpoint, map_location="cpu", weights_only=True)
        metadata = checkpoint.get("validation", checkpoint)
        self.shot_iteration = metadata["iteration"]
        shot_stage = metadata["stage"]
        self.entry = configuration[f"stage{shot_stage}"]
        self.shot_setup = np.array(
            [sum(self.entry[key]) / 2 for key in ("ball_forward_m", "ball_lateral_m")]
        )
        if shot_stage == 0:
            self.shot_setup[0] = 0.325
        self.shot_agent = (
            Agent(configuration["actor_hidden"], configuration["critic_hidden"])
            .to(device)
            .eval()
        )
        self.shot_agent.load_state_dict(checkpoint["agent"], strict=True)
        native, agent_config = native_walk_config(root, 1, seed, play=True)
        from mjlab.asset_zoo.robots.unitree_g1.g1_constants import HOME_KEYFRAME
        from mjlab.sensor import ContactMatch, ContactSensorCfg

        def configure(cfg):
            cfg.actions = native.actions
            cfg.commands = native.commands
            # Playback never evaluates the training critic. Its height scan,
            # air-time and self-contact history run at every physics substep.
            cfg.observations = {"actor": native.observations["actor"]}
            agent_config.obs_groups["critic"] = ("actor",)
            cfg.scene.entities["robot"].init_state = native.scene.entities[
                "robot"
            ].init_state
            cfg.rewards = {}
            cfg.terminations.pop("ball_too_far")
            bad_orientation = cfg.terminations["fell"].func

            def unexpected_orientation(env, **params):
                tilted = bad_orientation(env, **params)
                if getattr(env, "course_flipping", False):
                    height = env.scene["robot"].data.root_link_pos_w[:, 2]
                    return tilted & (height < 0.38)
                return tilted

            cfg.terminations["fell"].func = unexpected_orientation
            cfg.events["reset_soccer"].params["spawn"] = self.layout
            unused = {"foot_height_scan", "feet_ground_contact", "self_collision"}
            cfg.scene.sensors = tuple(
                s for s in native.scene.sensors if s.name not in unused
            ) + tuple(
                ContactSensorCfg(
                    name=f"course_{side}_support",
                    primary=ContactMatch(
                        mode="body", pattern=f"{side}_ankle_roll_link", entity="robot"
                    ),
                    secondary=ContactMatch(mode="body", pattern="terrain"),
                    fields=("found", "force"),
                    reduce="netforce",
                    global_frame=True,
                    num_slots=1,
                )
                for side in ("left", "right")
            )
            twist = cfg.commands["twist"]
            twist.resampling_time_range = (1e6, 1e6)
            twist.heading_command = False
            twist.ranges.heading = None
            twist.rel_heading_envs = twist.rel_world_envs = twist.rel_standing_envs = (
                twist.rel_forward_envs
            ) = 0.0
            field = dict(self.layout, shot_distance_m=self.entry["goal_distance_m"])
            install_field(cfg.scene, field)

        self.env = interactive_env.create_env(
            net,
            1,
            seed,
            device,
            dribble_stage,
            rolling_friction=rolling_friction,
            contact_capacity=512,
            configure=configure,
        )
        env = self.env
        try:
            env.manual_commands = True
            env._native_agent_cfg = agent_config
            self.walker = NativeWalker(env, walk_checkpoint, device, actor_only=True)
            self.run = None
            self.actor = net.actor
            self.normalizer = net.observation_normalizer
            self.mean = net.action_normalizer.mean.to(device)
            self.scale = net.action_normalizer.std.to(device)
            self.robot = env.scene["robot"].data
            self.ball = env.scene["ball"].data
            self.joint_ids = env.scene["robot"].find_joints(
                JOINT_NAMES, preserve_order=True
            )[0]
            self.torso_id = env.scene["robot"].find_bodies("torso_link")[0][0]
            self.home = np.array(
                [
                    next(
                        (
                            value
                            for pattern, value in reversed(
                                tuple(HOME_KEYFRAME.joint_pos.items())
                            )
                            if re.fullmatch(pattern, name)
                        ),
                        0.0,
                    )
                    for name in JOINT_NAMES
                ]
            )
            walk_home = self.robot.default_joint_pos[0, self.joint_ids].cpu().numpy()
            self.shot_pose_offset = 0.55 * (self.home - walk_home)
            self.goal = np.asarray(self.layout["goal"], dtype=float)
            self.poles = np.asarray(self.layout["poles"], dtype=float).reshape(-1, 2)
            self.goal_tensor = torch.tensor(
                [[*self.goal, 0.0]], device=device, dtype=torch.float32
            )
            self.goal_normal = self.goal_tensor.new_tensor([[1.0, 0.0]])
            self.shot = ShotEnv.attach(
                env, shot_stage, configuration, self.mean, self.scale, self.transport
            )
            self.shot.live_goal_size = dict(
                half_width=self.layout.get("goal_half_width_m", 1.0),
                max_height=self.layout.get("goal_height_m", 0.4),
            )
            self.flip = None
            if MOTION <= load_bundle(root)["assets"].keys():
                self.flip = Celebration(root, asset_path(root, "celebration_clip"), device)
                self.flip_home = (
                    self.flip.lib.ref(torch.zeros(1, device=device, dtype=torch.long))
                    .joint_pos[0]
                    .cpu()
                    .numpy()
                )
            self.dt = env.step_dt
            self.reset_control()
        except Exception:
            env.close()
            raise

    def reset_control(self):
        if self.run is not None:
            self.run.braking = False
        if self.sprint is not None:
            self.sprint.reset()
        self.mode = "walk"
        self.env.course_flipping = False
        self.status = "PPO walk | E shoot"
        if self.actor is not None:
            self.status += " | Q dribble"
        if self.flip is not None:
            self.status += " | R backflip"
        self.last_result = None
        self.return_mode = "walk"
        self.pending_flip = False
        self.shot.recording = False
        self.transition = CourseHandoff(self.dt)
        self.drive = (
            PrecisionDrive(self.dt, self.precision_control["turn_rate_deg_s"])
            if self.precision_control is not None
            else None
        )
        self.last_target = None
        self.command = np.zeros(3)
        self.position_integral = np.zeros(2)
        self.stance_mix = 0.0
        self.recovery_entry = np.zeros(3)
        self.kick_s = None
        self.ready_s = self.mode_s = 0.0
        self.detour = None
        self.flip_pitch = self.flip_rotation = 0.0
        self.flip_frame = 0
        self.flip_spot = None

    def transport(self, normalized):
        physical_target = normalized * self.scale + self.mean
        return self.apply_target(physical_target[0].cpu().numpy())

    def apply_target(self, physical_target):
        target, _ = self.transition.apply(physical_target)
        self.last_target = target
        # The handoff already returned host targets. Check them here rather
        # than synchronizing the GPU again immediately after copying them.
        if target.shape != (29,) or not np.isfinite(target).all():
            raise ValueError("Invalid physical target")
        tensor = torch.from_numpy(target[None]).to(self.env.device, non_blocking=True)
        bridge = self.walker.bridge
        return (tensor[:, bridge.indices] - bridge.offset) / bridge.scale

    def change_mode(self, mode, duration=None, *, blend=False):
        if duration and self.last_target is not None:
            self.transition.begin(self.last_target, duration, blend=blend)
        if mode != "dribble" and self.sprint is not None:
            self.sprint.reset()
        self.mode = mode
        self.mode_s = 0.0
        self.ready_s = 0.0

    def request(self):
        if self.mode not in ("walk", "dribble", "approach"):
            return False
        ball = self.ball.root_link_pos_w[0, :2].cpu().numpy()
        # The training distance only marks the recommended zone on the pitch.
        if ball[0] >= self.goal[0]:
            self.status = "Shot requires the ball to be before the goal line"
            return False
        if any(
            segment_distance(ball, self.goal, pole) < POLE_RADIUS + 0.17
            for pole in self.poles
        ):
            self.status = "Shot lane blocked by a pole"
            return False
        self.return_mode = "dribble" if self.mode == "dribble" else "walk"
        self.last_result = None
        ball_speed = float(self.ball.root_link_lin_vel_w[0, :2].norm())
        if self.mode == "dribble" and (
            ball_speed > 0.18
            or float(self.robot.root_link_lin_vel_w[0, :2].norm()) > 0.24
        ):
            self.brake_for_rolling_ball = ball_speed > 0.30
            if ball_speed > 0.60:
                self.brake_limit = 0.52
            elif self.brake_for_rolling_ball:
                self.brake_limit = 0.36
            else:
                self.brake_limit = 0.32
            self.change_mode("shot_brake")
            self.status = "Dribble braking for shot"
        else:
            self.enter_shot_setup()
        return True

    def enter_shot_setup(self):
        velocity = self.robot.root_link_lin_vel_b[0, :2].cpu().numpy()
        yaw_rate = float(self.robot.root_link_ang_vel_b[0, 2])
        self.command[:] = np.clip(
            np.r_[velocity, yaw_rate], [-0.35, -0.25, -0.65], [0.35, 0.25, 0.65]
        )
        self.position_integral[:] = 0.0
        self.stance_mix = 0.0
        self.aligned_s = 0.0
        self.kick_s = None
        self.detour = None
        self.change_mode(
            "prepare",
            0.38 if np.linalg.norm(velocity) > 0.36 else 0.22,
            blend=self.return_mode == "dribble",
        )
        self.status = "PPO aiming and setting shot stance"

    def request_dribble(self):
        if self.actor is None:
            return False
        if self.mode != "walk":
            return False
        self.detour = None
        self.last_result = None
        # Approach keeps using the same walking Actor and its velocity ramp.
        self.change_mode("approach", 0.25 if self.drive is None else None)
        self.status = "PPO approaching ball for dribble"
        return True

    def request_flip(self):
        if self.flip is None:
            return False
        if self.mode in ("flip_prep", "flip", "land"):
            return False
        if self.mode in ("shot_brake", "prepare", "shoot", "recover"):
            self.pending_flip = True
            return True
        self.pending_flip = False
        self.last_result = None
        self.flip_spot = None
        self.change_mode("flip_prep", 0.30)
        self.status = "PPO braking for backflip"
        return True

    def finish_skill(self, result):
        self.last_result = result
        self.status = result
        self.command[:] = 0.0
        self.change_mode("walk", 0.35)
        if self.pending_flip:
            self.request_flip()
            self.status = result + " | preparing queued backflip"

    def supported(self):
        return all(
            float(self.env.scene[f"course_{side}_support"].data.force[0, 0, 2].abs())
            >= 15.0
            for side in ("left", "right")
        )

    def standing(self, speed=0.13, angular=0.45, tilt=15.0):
        q = self.robot.root_link_quat_w[0].cpu().numpy()
        return (
            float(self.robot.root_link_lin_vel_w[0, :2].norm()) < speed
            and float(self.robot.root_link_ang_vel_b[0].norm()) < angular
            and 1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2) > math.cos(math.radians(tilt))
            and self.supported()
        )

    def update_walk(self, velocity, yaw_error=None):
        steer = 0.0
        if yaw_error is not None:
            yaw_rate = float(self.robot.root_link_ang_vel_b[0, 2])
            steer = np.clip(1.8 * yaw_error - 0.22 * yaw_rate, -0.85, 0.85)
        rate = np.array([1.2, 0.8, 1.8]) * self.dt
        lower = -rate
        if self.run is not None and self.mode in ("walk", "approach"):
            lower[0] = -self.run.deceleration(self.command[0], velocity[0]) * self.dt
        self.command += np.clip(np.r_[velocity, steer] - self.command, lower, rate)

    def walk_step(self, offset=None):
        cmd = torch.as_tensor(self.command[None], dtype=torch.float32).to(
            self.env.device, non_blocking=True
        )
        runner = self.run if self.mode in ("walk", "approach") else None
        target = (
            self.walker.target(cmd, run=runner) if runner else self.walker.target(cmd)
        )
        if offset is not None:
            target = target + offset
        _, _, term, trunc, _ = self.env.step(self.apply_target(target))
        return term, trunc, None

    def walk_or_approach(self, direction, heading, shift=False):
        robot = self.robot.root_link_pos_w[0, :2].cpu().numpy()
        q = self.robot.root_link_quat_w[0].cpu().numpy()
        yaw = math.atan2(
            2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)
        )
        c, s = math.cos(yaw), math.sin(yaw)
        to_body = np.array([[c, s], [-s, c]])
        if self.mode == "approach":
            # Q only closes the distance, without choosing a side of the ball
            # from the goal, turning the torso, or changing the camera.
            ball = self.ball.root_link_pos_w[0, :2].cpu().numpy()
            delta = ball - robot
            distance = float(np.linalg.norm(delta))
            line = delta / distance if distance > 1.0e-5 else np.array([c, s])
            radius = 0.50 if self.drive is not None else 0.69
            remaining = max(0.0, distance - radius)
            measured = to_body @ self.robot.root_link_lin_vel_w[0, :2].cpu().numpy()
            local_line = to_body @ line
            velocity = 1.5 * remaining * local_line - 0.36 * measured
            # The native walker has a larger dead zone in strafe and reverse.
            # Bring the command to zero inside the policy's trained reach.
            arrival = 0.08 if local_line[0] > 0.7 else 0.16
            if remaining <= arrival:
                velocity[:] = 0.0
            self.update_walk(np.clip(velocity, [-0.45, -0.38], [0.75, 0.38]))
            self.status = f"PPO approach | ball {distance:.2f} m"
            if (
                remaining <= arrival
                and self.last_target is not None
                and np.linalg.norm(self.command[:2]) < 0.08
                and abs(self.command[2]) < 0.08
            ):
                last = torch.as_tensor(self.last_target[None], device=self.env.device)
                self.env.action_now = ((last - self.mean) / self.scale).clamp(-1.0, 1.0)
                self.env.action_previous = self.env.action_now.clone()
                forward = self.env.direction.new_tensor(line[None])
                self.env.intent.reset(slice(None), forward)
                self.env.direction.copy_(forward)
                self.command[:] = 0.0
                if self.drive is not None:
                    self.change_mode("dribble")
                    self.drive.reset()
                else:
                    self.change_mode(
                        "dribble", 0.22 if direction is not None else 0.42, blend=True
                    )
                self.status = "WASD dribble | E shoot"
                return self.dribble_step(None, line)
            if self.mode_s >= 18.0:
                self.finish_skill("Approach timed out | walk closer and press Q")
            return self.walk_step()
        limit = (
            self.run.limit(shift, direction, heading) if self.run is not None else 0.75
        )
        velocity = (
            np.zeros(2)
            if direction is None
            else to_body @ (np.asarray(direction) * limit)
        )
        yaw_error = (
            0.0 if direction is None else wrap(math.atan2(heading[1], heading[0]) - yaw)
        )
        if abs(yaw_error) > 0.9:
            velocity *= 0.30
        self.update_walk(np.clip(velocity, [-0.45, -0.38], [limit, 0.38]), yaw_error)
        return self.walk_step()

    def flip_step(self):
        env = self.env
        state = state_numpy(env, self.joint_ids, self.torso_id)
        if self.mode == "flip_prep":
            robot = state["pelvis_pos"][:2]
            hazards = np.vstack((state["ball_pos"][:2], self.poles, self.goal))
            clearance = np.array([0.65, *([0.85] * len(self.poles)), 0.95])
            if self.flip_spot is None and np.any(
                np.linalg.norm(hazards - robot, axis=1) < clearance
            ):
                xmin, xmax = self.layout.get("pitch_x_limits", (-10.0, 10.0))
                for distance in (1.0, 1.5):
                    angles = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
                    candidates = robot + distance * np.stack(
                        (np.cos(angles), np.sin(angles)), axis=1
                    )
                    for target in candidates:
                        if (
                            xmin + 0.35 <= target[0] <= xmax - 0.35
                            and abs(target[1]) < 4.5
                            and np.all(
                                np.linalg.norm(hazards - target, axis=1)
                                > clearance + 0.20
                            )
                            and all(
                                segment_distance(robot, target, point) > 0.32
                                for point in hazards
                            )
                        ):
                            self.flip_spot = target
                            break
                    if self.flip_spot is not None:
                        break
                if self.flip_spot is None:
                    self.finish_skill("No clear area for backflip")
                    return self.walk_step()
            if self.flip_spot is not None and self.mode_s < 10.0:
                error = self.flip_spot - robot
                if np.linalg.norm(error) > 0.11:
                    q = state["pelvis_quat"]
                    yaw = math.atan2(
                        2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)
                    )
                    c, s = math.cos(yaw), math.sin(yaw)
                    velocity = np.array([[c, s], [-s, c]]) @ (1.5 * error)
                    self.update_walk(np.clip(velocity, -0.35, 0.35), 0.0)
                    self.status = "PPO moving to clear floor for backflip"
                    return self.walk_step()
            if np.any(np.linalg.norm(hazards - robot, axis=1) < clearance):
                self.finish_skill("Backflip clearance timed out")
                return self.walk_step()
            self.update_walk(np.zeros(2), 0.0)
            error = np.sqrt(np.mean((state["joint_pos"] - self.flip_home) ** 2))
            self.status = f"PPO backflip setup | pose {error:.2f} rad"
            self.ready_s = (
                self.ready_s + self.dt
                if (self.standing(0.12, 0.30) and error < 0.4)
                else 0.0
            )
            if self.ready_s >= 0.16 and not self.transition.active:
                self.flip.reset(state)
                self.flip_frame = 0
                self.flip_rotation = 0.0
                self.flip_pitch = self.sagittal_angle(state["pelvis_quat"])
                self.change_mode("flip", 0.45)
                self.status = "SuperMimic backflip"
                return self.flip_step()
            elif self.mode_s >= 12.0:
                self.finish_skill("Backflip stance timed out")
            return self.walk_step()
        if self.mode == "land":
            self.ready_s = self.ready_s + self.dt if self.standing() else 0.0
            if self.ready_s >= 0.4:
                degrees = abs(math.degrees(self.flip_rotation))
                result = (
                    "Backflip landed" if degrees >= 315.0 else "Backflip incomplete"
                )
                self.finish_skill(f"{result} | rotation {degrees:.0f} deg")
            elif self.mode_s >= 4.0:
                self.finish_skill("Backflip landing did not settle")
            return self.walk_step()

        angle = self.sagittal_angle(state["pelvis_quat"])
        self.flip_rotation += wrap(angle - self.flip_pitch)
        self.flip_pitch = angle
        target = self.flip.act(state, self.last_target, self.flip_frame)
        env.course_flipping = self.flip_frame < self.flip.count - 1
        try:
            _, _, term, trunc, _ = env.step(self.apply_target(target))
        finally:
            env.course_flipping = False
        self.flip_frame += 1
        height = float(self.robot.root_link_pos_w[0, 2])
        if height < 0.30:
            return term, trunc, "backflip: pelvis too low"
        if self.flip_frame >= self.flip.count:
            self.command[:] = 0.0
            self.change_mode("land", 0.32)
            self.status = "PPO stabilizing landing"
        return term, trunc, None

    @staticmethod
    def sagittal_angle(q):
        return math.atan2(
            2.0 * (q[0] * q[2] - q[1] * q[3]), 1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2)
        )

    def setup_command(self):
        robot_xy = self.robot.root_link_pos_w[0, :2].cpu().numpy()
        ball_xy = self.ball.root_link_pos_w[0, :2].cpu().numpy()
        q = self.robot.root_link_quat_w[0].cpu().numpy()
        yaw = math.atan2(
            2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)
        )
        c, s = math.cos(yaw), math.sin(yaw)
        to_body = np.array([[c, s], [-s, c]])
        direction = self.goal - ball_xy
        direction /= max(np.linalg.norm(direction), 1.0e-6)
        desired_yaw = math.atan2(direction[1], direction[0])
        yaw_error = wrap(desired_yaw - yaw)
        dx, dy = to_body @ (ball_xy - robot_xy)
        forward = self.entry["ball_forward_m"]
        lateral = self.entry["ball_lateral_m"]
        target_gap, target_side = self.shot_setup
        left = np.array([-direction[1], direction[0]])
        measured_v = to_body @ self.robot.root_link_lin_vel_w[0, :2].cpu().numpy()
        # The shot pose inhibits small turning steps. If the initial approach
        # has not lined up, let the walker finish the turn before settling.
        in_range = 0.24 < dx < 0.49 and abs(yaw_error) < math.radians(10)
        near = (
            in_range
            and abs(dy - target_side) < 0.065
            and np.linalg.norm(measured_v) < 0.27
            and (self.mode_s <= 0.9 or abs(yaw_error) <= math.radians(4.0))
        )
        desired_mix = (
            float(np.clip((0.074 - abs(dy - target_side)) / 0.034, 0.0, 1.0))
            if near
            else 0.0
        )
        self.stance_mix += float(
            np.clip(desired_mix - self.stance_mix, -4.0 * self.dt, 3.5 * self.dt)
        )
        # Leave room for the forward weight shift as the kicking stance comes in.
        approach_gap = target_gap + 0.045 * (1.0 - self.stance_mix)
        # Leave lateral room while approaching, then move the target inside
        # the stance window. Do not require the stance itself to be active.
        if in_range and abs(dy - target_side) < 0.15:
            self.aligned_s += self.dt
        lead = 0.062 * (1.0 - 0.7 * np.clip((self.aligned_s - 0.90) / 1.1, 0.0, 1.0))
        self.shot_lead = float(lead)
        target = ball_xy - approach_gap * direction - (target_side - lead) * left
        # The earlier handover routed around the ball before approaching the back.
        close_side = float((robot_xy - ball_xy) @ direction) > -0.13
        if close_side and segment_distance(robot_xy, target, ball_xy) < 0.30:
            if self.detour is None:
                self.detour = 1.0 if float((robot_xy - ball_xy) @ left) >= 0 else -1.0
            target = ball_xy - 0.53 * direction + 0.65 * self.detour * left

        world_error = target - robot_xy
        xy_error = to_body @ world_error
        position_error = np.linalg.norm(world_error)
        travel_yaw = (
            wrap(math.atan2(world_error[1], world_error[0]) - yaw)
            if position_error > 0.65
            else yaw_error
        )
        if position_error < 0.22:
            self.position_integral = np.clip(
                self.position_integral + world_error * self.dt, -0.20, 0.20
            )
        else:
            self.position_integral[:] = 0.0
        velocity = np.clip(
            2.35 * xy_error
            + 1.25 * (to_body @ self.position_integral)
            - 0.65 * measured_v,
            [-0.40, -0.31],
            [0.53, 0.31],
        )
        if abs(xy_error[1]) > 0.025 and abs(measured_v[1]) < 0.09:
            velocity[1] = math.copysign(max(0.18, abs(velocity[1])), xy_error[1])
        if abs(travel_yaw) > 0.65:
            velocity *= 0.5
        yaw_rate = float(self.robot.root_link_ang_vel_b[0, 2])
        relaxed = self.mode_s >= 1.8
        pose_ready = (
            forward[0] <= dx <= forward[1]
            and abs(dx - target_gap) <= (0.045 if relaxed else 0.032)
            and lateral[0] <= dy <= lateral[1]
            and abs(dy - target_side) <= (0.044 if relaxed else 0.027)
            and abs(yaw_error) <= math.radians(4.0 if relaxed else 3.5)
        )
        steer = np.clip(2.4 * travel_yaw - 0.32 * yaw_rate, -0.90, 0.90)
        if abs(travel_yaw) < math.radians(1.8):
            steer = 0.0
        rate = np.array([1.35, 1.10, 2.1]) * self.dt
        self.command += np.clip(np.r_[velocity, steer] - self.command, -rate, rate)
        ready = (
            self.stance_mix >= 0.70
            and pose_ready
            and np.linalg.norm(measured_v) <= 0.15
            and float(self.robot.root_link_ang_vel_b[0].norm()) <= 0.55
            and float(self.ball.root_link_lin_vel_w[0, :2].norm()) <= 0.09
            and 1 - 2 * (q[1] ** 2 + q[2] ** 2) >= math.cos(math.radians(15))
            and self.supported()
        )
        return ready, direction, (float(dx), float(dy), math.degrees(yaw_error))

    def step(self, direction, heading, *, shift=False):
        env = self.env
        self.mode_s += self.dt
        if self.mode in ("walk", "approach"):
            return self.walk_or_approach(direction, heading, shift=shift)
        if self.mode in ("flip_prep", "flip", "land"):
            return self.flip_step()
        if self.mode == "shot_brake":
            ball_speed = float(self.ball.root_link_lin_vel_w[0, :2].norm())
            if self.mode_s < self.brake_limit:
                if self.brake_for_rolling_ball:
                    ready = (
                        self.mode_s >= 0.08
                        and ball_speed <= 0.22
                        and self.standing(0.27, 0.90, 13.0)
                    )
                else:
                    ready = (
                        ball_speed <= 0.18
                        and float(self.robot.root_link_lin_vel_w[0, :2].norm()) <= 0.24
                    )
                if not ready:
                    return self.dribble_step(None, heading)
            self.enter_shot_setup()
        if self.mode == "prepare":
            if self.mode_s >= 10.0:
                self.change_mode(
                    self.return_mode, 0.35, blend=self.return_mode == "dribble"
                )
                self.status = "Setup timed out | E to try again"
                if self.pending_flip:
                    self.request_flip()
                return self.step(None, heading)
            ready, shot_direction, (dx, dy, yaw) = self.setup_command()
            actual = self.robot.joint_pos[0, self.joint_ids].cpu().numpy()
            pose_error = float(np.sqrt(np.mean((actual - self.home) ** 2)))
            ready = bool(ready and pose_error < 0.17 and not self.transition.active)
            self.setup_sample = dict(
                forward_m=round(dx, 4),
                lateral_m=round(dy, 4),
                aim_deg=round(yaw, 2),
                lead_m=round(self.shot_lead, 4),
                stance_mix=round(self.stance_mix, 3),
                pose_rms_rad=round(pose_error, 4),
                ready=ready,
            )
            self.status = (
                f"PPO shot setup | ball {dx:.2f}, {dy:+.2f} m | aim {yaw:+.1f} deg"
            )
            self.ready_s = self.ready_s + self.dt if ready else 0.0
            if self.ready_s >= 0.08 - 1.0e-8:
                self.shot.start_live(
                    self.goal_tensor,
                    torch.as_tensor(
                        shot_direction[None], device=env.device, dtype=torch.float32
                    ),
                    self.goal_normal,
                )
                self.change_mode("shoot", 0.14, blend=True)
                return self.step(None, heading)
            return self.walk_step(self.stance_mix * self.shot_pose_offset)
        if self.mode == "recover":
            remaining = max(0.0, 1 - self.mode_s / 0.9)
            self.command[:] = self.recovery_entry * remaining
            offset = remaining * self.shot_pose_offset
            term, trunc, _ = self.walk_step(offset=offset)
            ball_position = self.ball.root_link_pos_w
            self.shot.scored |= goal_crossing(
                self.shot.previous_ball,
                ball_position,
                self.goal_tensor,
                self.goal_normal,
                **self.shot.live_goal_size,
            )
            self.shot.previous_ball.copy_(ball_position)
            scored = bool(self.shot.scored[0])
            steady = self.standing()
            self.ready_s = (
                self.ready_s + self.dt if steady and not self.transition.active else 0.0
            )
            self.status = (
                "Goal | PPO taking over" if scored else "Shot in play | PPO taking over"
            )
            reason = None
            if bool(term[0] | trunc[0]):
                reason = "goal; recovery failed" if scored else "shot recovery failed"
                return term, trunc, reason
            elif self.ready_s >= 0.28 - 1.0e-8 and (
                scored
                or float(ball_position[0, 0]) > self.goal[0]
                or float(self.ball.root_link_lin_vel_w[0, :2].norm()) < 0.12
            ):
                reason = (
                    "goal and PPO stopped" if scored else "shot went wide | PPO stopped"
                )
            elif self.mode_s >= 4.0:
                if not steady:
                    return term, trunc, "PPO takeover did not settle"
                reason = (
                    "goal and PPO stopped" if scored else "shot finished without goal"
                )
            if reason:
                self.finish_skill(reason)
            return term, trunc, None

        if self.mode == "shoot":
            action = self.shot_agent.policy(self.shot.observation()).mean
            _, _, term, trunc, info = self.shot.step(action)
            self.status = (
                "Goal + stable"
                if bool(info["success"][0])
                else "Goal | settling"
                if bool(info["goal"][0])
                else "Shot released"
                if bool(info["shot"][0])
                else "Shooting"
            )
            if bool(info["new_shot"][0]):
                self.kick_s = self.mode_s
            if bool(info["fall"][0]):
                reasons = [
                    name
                    for name in ("nonfoot_ground", "nonfoot_ball", "low_pelvis")
                    if name in info and bool(info[name][0])
                ]
                self.shot.recording = False
                return term, trunc, "shot: " + ", ".join(reasons or ["fall"])
            # Shot success is an evaluation flag. Only a physical termination
            # ends live play, and PPO takes over once the kick has settled.
            term = term & ~info["success"]
            since_kick = self.mode_s - self.kick_s if self.kick_s is not None else 0.0
            steady = self.standing(0.20, 0.50)
            if since_kick >= 2.4:
                # Some misses keep taking small steps. Catch a supported,
                # upright moment and decelerate from the measured gait.
                steady = self.standing(0.36, 0.95, 10.0)
            self.ready_s = (
                self.ready_s + self.dt if steady and since_kick >= 0.50 else 0.0
            )
            # After follow-through the shot policy can keep stepping. Hand
            # that gait to the walker in double support, then brake in recover.
            transfer = since_kick >= 1.15 and self.standing(0.48, 1.20, 10.0)
            if (
                transfer
                or self.ready_s >= (0.12 if since_kick >= 2.4 else 0.36) - 1.0e-8
                or (self.mode_s >= 8.0 and steady)
            ):
                self.shot.recording = False
                velocity = self.robot.root_link_lin_vel_b[0, :2].cpu().numpy()
                yaw_rate = float(self.robot.root_link_ang_vel_b[0, 2])
                self.recovery_entry[:] = np.clip(
                    np.r_[velocity, yaw_rate], [-0.36, -0.30, -0.5], [0.36, 0.30, 0.5]
                )
                self.change_mode("recover", 0.42 if transfer else 0.9)
                return term, trunc, None
            if self.mode_s >= 8.0:
                self.shot.recording = False
                return term, trunc, "shot policy did not settle"
            return term, trunc, None

        return self.dribble_step(direction, heading, shift=shift)

    def dribble_step(self, direction, heading, *, shift=False):
        env = self.env
        if self.drive is not None:
            if self.drive.waiting:
                if direction is None:
                    # An expired E setup can leave a nonzero positioning command.
                    self.command[:] = 0.0
                    self.status = "Ready | WASD dribble | E shoot"
                    return self.walk_step()
                previous = torch.as_tensor(self.last_target[None], device=env.device)
                self.drive.start(previous)
                self.transition.begin(
                    self.last_target, self.drive.entry_seconds, blend=True
                )
                self.status = "WASD dribble | E shoot"
            requested = torch.zeros_like(env.direction)
            if direction is not None:
                requested[0].copy_(
                    torch.as_tensor(direction, dtype=requested.dtype), non_blocking=True
                )
            speed = self.ball.root_link_lin_vel_w[:, :2].norm(dim=-1)
            if self.sprint is not None:
                self.sprint.update(shift, env.direction, requested)
            turn_scale = self.sprint.turn_scale if self.sprint is not None else 1.0
            vector, facing = self.drive.steer(
                env.direction, requested, speed, turn_scale=turn_scale
            )
            env.input_vector.copy_(vector)
            env.input_heading.copy_(facing)
        elif (
            direction is not None
            and self.transition.blending
            and self.transition.duration - self.transition.time > 0.22
        ):
            # A fresh key press during the slower idle entry must not hold back
            # the first step. Begin the shorter bridge at the target just sent.
            self.transition.begin(self.last_target, 0.22, blend=True)
        if self.drive is None:
            env.input_heading[0] = torch.as_tensor(
                heading, device=env.device, dtype=torch.float32
            )
            if direction is None:
                env.input_vector.zero_()
            else:
                env.input_vector[0] = torch.as_tensor(
                    direction, device=env.device, dtype=torch.float32
                )
        interactive_env.commands(env)
        obs = self.normalizer(interactive_env.observation(env))
        action, _ = self.actor(obs)
        if self.sprint is not None:
            action = self.sprint.action(obs, action)
        env.action_previous = env.action_now
        env.action_now = action.clamp(-1.0, 1.0)
        if self.drive is None:
            raw = self.transport(env.action_now)
        else:
            physical = env.action_now * self.scale + self.mean
            physical = self.drive.targets(
                physical, self.robot.joint_vel[:, self.joint_ids]
            )
            raw = self.apply_target(physical[0].cpu().numpy())
        _, _, term, trunc, _ = env.step(raw)
        return term, trunc, None
