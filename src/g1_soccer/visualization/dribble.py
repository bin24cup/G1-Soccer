"""Keyboard playground: native MuJoCo rendering, original MJLab/Warp physics."""

import argparse
import copy
import json
import math
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from tempfile import mkdtemp
from zoneinfo import ZoneInfo

import glfw
import mujoco
import numpy as np
import torch
from mjlab.viewer.model_sync import (
    VIEWER_MODEL_FIELDS,
    disable_model_sameframe_shortcuts,
    sync_model_fields,
)

from g1_soccer.controllers.checkpoints import load_dribble
from g1_soccer.policies.shoot.rolling_contact import verify_compiled_rolling
from g1_soccer.training.dribble import direction_env, interactive_env
from g1_soccer.utils.assets import DRIBBLE, asset_path, load_bundle
from g1_soccer.visualization.frame_state import FrameState
from g1_soccer.visualization.playback_clock import PlaybackClock

ROOT = Path(__file__).resolve().parents[3]


def sample_kickoff(layout, rng):
    """Randomize only the interactive course, keeping fixed tests reproducible."""
    if not layout or "kickoff" not in layout:
        return layout
    cfg = layout["kickoff"]
    x = layout["pitch_x_limits"][0] + rng.uniform(*cfg["back_margin_m"])
    y = rng.uniform(*cfg["lateral_m"])
    ball = [
        x + rng.uniform(*cfg["forward_gap_m"]),
        y + rng.uniform(*cfg["side_offset_m"]),
    ]
    return dict(layout, robot=[x, y], ball=ball)


def key_direction(forward, left, azimuth):
    """MuJoCo azimuth is the camera viewing direction on the world XY plane."""
    a = math.radians(azimuth)
    v = np.array(
        [
            forward * math.cos(a) - left * math.sin(a),
            forward * math.sin(a) + left * math.cos(a),
        ]
    )
    return v / np.linalg.norm(v) if np.linalg.norm(v) else None


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seed", type=int, default=20261118)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument(
        "--rolling-friction",
        type=float,
        default=0.04,
        help="Ball-ground rolling friction in metres (default: 0.04)",
    )
    parser.add_argument(
        "--smoke-steps",
        type=int,
        default=0,
        help="Finite scripted inference/render check; no training",
    )
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument(
        "--log",
        type=Path,
        help="Append playback and failure diagnostics to a JSONL file",
    )
    parser.add_argument(
        "--shot-checkpoint",
        type=Path,
        help="Enable the slalom, shooting and backflip course",
    )
    parser.add_argument(
        "--shot-config",
        type=Path,
        help="Training configuration for the shooting checkpoint",
    )
    parser.add_argument(
        "--walk-checkpoint",
        type=Path,
        help="PPO weights for walking and skill positioning",
    )
    parser.add_argument(
        "--presentation",
        choices=("course", "shot", "walk", "dribble", "motion"),
        help="Load the frozen presentation lineup and scene",
    )
    args = parser.parse_args()
    layout = None
    kickoff_rng = np.random.default_rng(args.seed if args.smoke_steps else None)
    if args.presentation:
        if any(
            (
                args.checkpoint,
                args.shot_checkpoint,
                args.shot_config,
                args.walk_checkpoint,
            )
        ):
            parser.error(
                "The presentation uses a fixed policy lineup. Remove the checkpoint overrides."
            )
        if DRIBBLE <= load_bundle(ROOT)["assets"].keys():
            args.checkpoint = asset_path(ROOT, "interactive_dribble")
        args.shot_checkpoint = asset_path(ROOT, "interactive_shot")
        args.shot_config = asset_path(ROOT, "interactive_shot_config")
        layout = json.loads(
            asset_path(
                ROOT, "shot_layout" if args.presentation == "shot" else "course_layout"
            ).read_text()
        )
        if args.presentation == "course":
            layout = sample_kickoff(layout, kickoff_rng)
        elif args.presentation in ("walk", "motion", "dribble"):
            layout.update(
                json.loads((ROOT / "configs/envs/starts.json").read_text())[
                    args.presentation
                ]
            )
    if bool(args.shot_checkpoint) != bool(args.shot_config):
        parser.error("--shot-checkpoint and --shot-config must be supplied together")
    if args.device == "cpu":
        torch.set_num_threads(1)
    checkpoint = args.checkpoint
    if checkpoint is None and not args.presentation:
        checkpoint = asset_path(ROOT, "interactive_dribble")
    net, interactive, iteration, stage, precision = load_dribble(
        ROOT, checkpoint, args.device
    )
    sprint = None
    if args.presentation and checkpoint and "sprint_actor" in load_bundle(ROOT)["assets"]:
        from g1_soccer.controllers.sprint import ShiftDrive

        sprint = ShiftDrive(ROOT, args.device)
        print(f"Shift sprint: {sprint.iteration} | ordinary: {iteration}", flush=True)
    if args.shot_checkpoint and not interactive:
        parser.error("The slalom requires an interactive dribble checkpoint")
    task = interactive_env if interactive else direction_env
    print(
        f"Frozen checkpoint: {checkpoint}\nIteration: {iteration}; optimizer updates: 0"
        if checkpoint else "G1 walk + shoot | SPACE to start | WASD move | E shoot",
        flush=True,
    )
    if not glfw.init():
        raise RuntimeError(
            "Cannot open desktop display. Run this launcher in your local graphical session."
        )
    if args.smoke_steps:
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
    title = (
        "G1 SOCCER | Walk and shoot"
        if args.shot_checkpoint
        else f"G1 SOCCER | Dribble Playground {iteration}"
    )
    window = glfw.create_window(1280, 800, title, None, None)
    if not window:
        glfw.terminate()
        raise RuntimeError("GLFW window creation failed")
    glfw.make_context_current(window)
    glfw.swap_interval(0)
    env = None
    context = None
    log = None
    try:
        if args.presentation and args.log is None:
            sessions = ROOT / "runs/evaluation/interactive"
            sessions.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
            args.log = (
                Path(mkdtemp(prefix=f"{stamp}_{args.presentation}_", dir=sessions))
                / "events.jsonl"
            )
        if args.log is not None:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            log = args.log.open("a", encoding="utf-8", buffering=1)
            if args.presentation:
                print(f"Playback log: {args.log}", flush=True)
        session_id = time.time_ns()

        def report(event, **fields):
            payload = dict(event=event, **fields)
            print(json.dumps(payload), flush=True)
            if log is not None:
                log.write(json.dumps(dict(session_id=session_id, **payload)) + "\n")

        course = None
        if args.shot_checkpoint:
            from g1_soccer.controllers.course import SoccerCourse

            course = SoccerCourse(
                ROOT,
                net,
                args.seed,
                args.device,
                stage,
                args.rolling_friction,
                args.walk_checkpoint or asset_path(ROOT, "walk"),
                args.shot_checkpoint,
                args.shot_config,
                layout=layout,
                precision_control=precision,
                sprint=sprint,
            )
            if args.presentation == "dribble":
                course.request_dribble()
            if args.presentation == "motion":
                course.request_flip()
            env = course.env
        else:
            env_options = dict(
                rolling_friction=args.rolling_friction, contact_capacity=512
            )
            if precision is not None:
                env_options.update(stability_training=True, precision_control=precision)
            env = task.create_env(
                net, 1, args.seed, args.device, stage=stage, **env_options
            )
        contact = verify_compiled_rolling(env.sim.mj_model, args.rolling_friction)
        if interactive:
            env.manual_commands = True
        # A playground does not end every 12 seconds. Physical failure terms remain active.
        env.cfg.episode_length_s = 3600
        arena = bool(layout and layout.get("arena"))
        if arena:
            from g1_soccer.visualization.arena import build_arena

            model = build_arena(env, layout)
        else:
            model = copy.copy(env.sim.mj_model)
        goal_net = None
        if arena and layout.get("net_depth_m"):
            from g1_soccer.visualization.goal_net import GoalNet

            goal_net = GoalNet(model, layout)
        disable_model_sameframe_shortcuts(model)
        data = mujoco.MjData(model)
        scene = mujoco.MjvScene(model, maxgeom=10000)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        option = mujoco.MjvOption()
        option.geomgroup[:] = env.cfg.viewer.geom_group
        camera = mujoco.MjvCamera()
        camera.distance = 4.8
        camera.elevation = -25

        def recenter_camera():
            q = env.scene["robot"].data.root_link_quat_w[0].cpu().numpy()
            # Looking along body +X places MuJoCo's camera behind the robot.
            camera.azimuth = math.degrees(
                math.atan2(
                    2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)
                )
            )

        recenter_camera()
        start_paused = interactive and not args.smoke_steps
        prompt = {
            "course": "Press Q to approach the ball",
            "shot": "Press E to take the shot",
        }.get(args.presentation, "Press SPACE to start")
        if course is not None and course.run is not None:
            prompt = "SPACE to start  |  W + SHIFT to run  |  Q to approach ball"
        state = dict(
            paused=start_paused,
            finished=False,
            reset=False,
            cursor=None,
            status=prompt if start_paused else "READY",
            resets=0,
            mouse_captured=not interactive and not bool(args.smoke_steps),
            drag_buttons=set(),
            skill_request=None,
        )
        reset_key = "BACKSPACE" if course is not None else "R"
        skill_keys = {}
        if course is not None:
            skill_keys = {
                glfw.KEY_E: ("shot", course.request),
            }
            if course.actor is not None:
                skill_keys[glfw.KEY_Q] = ("dribble", course.request_dribble)
            if course.flip is not None:
                skill_keys[glfw.KEY_R] = ("backflip", course.request_flip)

        def capture_mouse(enabled):
            state["mouse_captured"] = enabled
            state["cursor"] = None
            state["drag_buttons"].clear()
            glfw.set_input_mode(
                window,
                glfw.CURSOR,
                glfw.CURSOR_DISABLED if enabled else glfw.CURSOR_NORMAL,
            )
            if glfw.raw_mouse_motion_supported():
                glfw.set_input_mode(window, glfw.RAW_MOUSE_MOTION, glfw.FALSE)

        capture_mouse(state["mouse_captured"])

        direction_keys = {
            glfw.KEY_W: "W",
            glfw.KEY_S: "S",
            glfw.KEY_A: "A",
            glfw.KEY_D: "D",
            glfw.KEY_LEFT_SHIFT: "LeftShift",
            glfw.KEY_RIGHT_SHIFT: "RightShift",
        }

        def input_event(event, **fields):
            if log is not None:
                log.write(
                    json.dumps(
                        dict(
                            event=event,
                            session_id=session_id,
                            step=steps,
                            elapsed_ms=round(
                                1000 * (time.perf_counter() - trace_started)
                            ),
                            **fields,
                        )
                    )
                    + "\n"
                )

        def key_callback(win, key, scan, action, mods):
            if key in direction_keys and action in (glfw.PRESS, glfw.RELEASE):
                input_event(
                    "movement_key",
                    key=direction_keys[key],
                    down=action == glfw.PRESS,
                    focused=bool(glfw.get_window_attrib(win, glfw.FOCUSED)),
                )
            if action != glfw.PRESS:
                return
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            elif key == glfw.KEY_SPACE and not state["finished"]:
                state["paused"] = not state["paused"]
                if state["status"] == prompt:
                    state["status"] = "READY"
            elif key == (glfw.KEY_BACKSPACE if course is not None else glfw.KEY_R):
                state["reset"] = True
            elif key in skill_keys and not state["finished"]:
                state["paused"] = False
                state["skill_request"] = skill_keys[key]
            elif key == glfw.KEY_TAB:
                capture_mouse(not state["mouse_captured"])
            elif key == glfw.KEY_F:
                recenter_camera()
            elif key == glfw.KEY_LEFT:
                camera.azimuth += 10.0
            elif key == glfw.KEY_RIGHT:
                camera.azimuth -= 10.0

        def mouse_button_callback(win, button, action, _mods):
            if button not in (glfw.MOUSE_BUTTON_LEFT, glfw.MOUSE_BUTTON_RIGHT):
                return
            if action == glfw.PRESS:
                state["drag_buttons"].add(button)
                state["cursor"] = glfw.get_cursor_pos(win)
            elif action == glfw.RELEASE:
                state["drag_buttons"].discard(button)

        def focus_callback(_win, focused):
            input_event("window_focus", focused=bool(focused))
            if not focused:
                if sprint is not None:
                    sprint.reset()
                state["cursor"] = None
                state["drag_buttons"].clear()

        def cursor_callback(win, x, y):
            previous = state["cursor"]
            dragging = state["mouse_captured"] or state["drag_buttons"]
            if (
                previous is not None
                and dragging
                and glfw.get_window_attrib(win, glfw.FOCUSED)
            ):
                camera.azimuth -= (x - previous[0]) * 0.25
                camera.elevation = np.clip(
                    camera.elevation - (y - previous[1]) * 0.2, -75, -8
                )
            state["cursor"] = (x, y)

        def scroll_callback(win, x, y):
            camera.distance = float(
                np.clip(camera.distance * math.exp(-y * 0.12), 2, 12)
            )

        glfw.set_key_callback(window, key_callback)
        glfw.set_mouse_button_callback(window, mouse_button_callback)
        glfw.set_window_focus_callback(window, focus_callback)
        glfw.set_cursor_pos_callback(window, cursor_callback)
        glfw.set_scroll_callback(window, scroll_callback)
        steps = 0
        episode_start = 0
        announced = False
        dt = env.step_dt
        frame = FrameState(env, data)
        frame.read(interactive, sprint)
        trace_started = time.perf_counter()
        clock = PlaybackClock(dt, trace_started)
        was_paused = True
        recent = deque(maxlen=round(3.0 / dt))
        shot_requested_at = None
        last_input = None
        while not glfw.window_should_close(window):
            glfw.poll_events()
            if glfw.window_should_close(window):
                break
            if state["reset"]:
                if layout and "kickoff" in layout and args.presentation == "course":
                    layout = sample_kickoff(layout, kickoff_rng)
                    env.event_manager.get_term_cfg("reset_soccer").params["spawn"] = (
                        layout
                    )
                    course.layout = layout
                env.reset()
                if goal_net is not None:
                    goal_net.reset()
                if course is not None:
                    course.reset_control()
                    if args.presentation == "dribble":
                        course.request_dribble()
                    if args.presentation == "motion":
                        course.request_flip()
                recenter_camera()
                state["cursor"] = None
                state.update(
                    reset=False,
                    finished=False,
                    status="RESET",
                    skill_request=None,
                    resets=state["resets"] + 1,
                )
                recent.clear()
                last_input = None
                if log is not None:
                    report(
                        "reset",
                        step=steps,
                        spawn={k: layout[k] for k in ("robot", "ball")}
                        if layout
                        else None,
                    )
                shot_requested_at = None
                episode_start = steps
                frame.read(interactive, sprint)
                was_paused = True
            if state["skill_request"] is not None:
                name, request = state["skill_request"]
                state["skill_request"] = None
                accepted = request()
                if name == "shot" and accepted:
                    shot_requested_at = steps
                report(
                    "skill_requested",
                    skill=name,
                    accepted=accepted,
                    step=steps,
                    phase=course.mode,
                    status=course.status,
                )
            focused = glfw.get_window_attrib(window, glfw.FOCUSED)
            pressed = lambda k: bool(focused and glfw.get_key(window, k) == glfw.PRESS)
            shift = sprint is not None and (
                pressed(glfw.KEY_LEFT_SHIFT) or pressed(glfw.KEY_RIGHT_SHIFT)
            )
            forward = int(pressed(glfw.KEY_W)) - int(pressed(glfw.KEY_S))
            left = int(pressed(glfw.KEY_A)) - int(pressed(glfw.KEY_D))
            now = time.perf_counter()
            if was_paused and not state["paused"]:
                clock.restart(now, steps)
            was_paused = state["paused"]
            if not args.smoke_steps and not was_paused and now < clock.deadline(steps):
                glfw.wait_events_timeout(min(0.010, clock.deadline(steps) - now))
                continue
            # Advance the 50 Hz policy on its own schedule. Bound catch-up work so
            # a slow display does not make keyboard polling stall indefinitely.
            for _ in range(1 if args.smoke_steps else 3):
                if state["paused"] or (
                    not args.smoke_steps and now < clock.deadline(steps)
                ):
                    break
                if args.smoke_steps:
                    forward, left = 1, 0
                    if course is not None and course.run is not None:
                        shift = 40 <= steps < 225
                    elif steps in (25, 50, 75):
                        camera.azimuth -= 15
                command = key_direction(forward, left, camera.azimuth)
                # Q keeps the operator's camera and screen-relative controls.
                input_state = (forward, left, float(camera.azimuth), shift)
                if log is not None and course is not None and input_state != last_input:
                    log.write(
                        json.dumps(
                            dict(
                                event="controls",
                                session_id=session_id,
                                step=steps,
                                forward=forward,
                                left=left,
                                camera_deg=input_state[2],
                                shift=shift,
                                focused=bool(focused),
                            )
                        )
                        + "\n"
                    )
                    last_input = input_state
                course_end = None
                if course is not None:
                    previous_mode = course.mode
                    previous_kick = course.kick_s
                    terminated, truncated, course_end = course.step(
                        command, key_direction(1, 0, camera.azimuth), shift=shift
                    )
                    if previous_kick is None and course.kick_s is not None:
                        report(
                            "shot_released", step=steps, shoot_s=round(course.kick_s, 3)
                        )
                    if course.mode != previous_mode:
                        timing = {}
                        if shot_requested_at is not None:
                            elapsed = round((steps + 1 - shot_requested_at) * dt, 3)
                            timing["since_request_s"] = elapsed
                            if course.mode == "shoot":
                                timing["setup_s"] = elapsed
                            if course.mode not in (
                                "shot_brake",
                                "prepare",
                                "shoot",
                                "recover",
                            ):
                                shot_requested_at = None
                        report(
                            "course_phase",
                            step=steps,
                            phase=course.mode,
                            status=course.status,
                            **timing,
                        )
                else:
                    if not interactive and command is not None:
                        env.direction[0] = torch.as_tensor(
                            command, device=env.device, dtype=torch.float32
                        )
                    if interactive:
                        env.input_heading[0] = torch.as_tensor(
                            key_direction(1, 0, camera.azimuth),
                            device=env.device,
                            dtype=torch.float32,
                        )
                        if command is None:
                            env.input_vector.zero_()
                        else:
                            env.input_vector[0] = torch.as_tensor(
                                command, device=env.device, dtype=torch.float32
                            )
                        task.commands(env)
                    mean, _ = net.actor(
                        net.observation_normalizer(task.observation(env))
                    )
                    action = mean.clamp(-1, 1)
                    if not torch.isfinite(action).all():
                        raise RuntimeError("Non-finite policy output")
                    env.action_previous = env.action_now
                    env.action_now = action
                    _, _, terminated, truncated, _ = env.step(action)
                steps += 1
                frame.read(interactive, sprint, terminated | truncated)
                if goal_net is not None:
                    frame.render()
                    goal_net.step(data.qpos, frame.ball)
                now = time.perf_counter()
                if log is not None:
                    q = frame.quat.tolist()
                    tilt = math.degrees(
                        math.acos(
                            max(-1.0, min(1.0, 1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2)))
                        )
                    )
                    robot_xy = frame.robot[:2]
                    ball_xy = frame.ball[:2]
                    pole_gap = (
                        float(np.linalg.norm(course.poles - robot_xy, axis=1).min())
                        if course is not None and len(course.poles)
                        else None
                    )
                    recent.append(
                        dict(
                            step=steps,
                            wall_s=round(now - trace_started, 3),
                            phase=course.mode if course is not None else "dribble",
                            keys=dict(forward=forward, left=left, shift=shift),
                            sprint_mix=frame.g,
                            focused=bool(focused),
                            camera_deg=input_state[2],
                            robot_xy=robot_xy.tolist(),
                            ball_xy=ball_xy.tolist(),
                            nearest_pole_center_m=pole_gap,
                            requested_direction=command.tolist()
                            if command is not None
                            else None,
                            applied_direction=frame.direction.tolist(),
                            stop=frame.stop if interactive else None,
                            ball_mps=float(np.linalg.norm(frame.velocity)),
                            body_mps=frame.body_speed,
                            tilt_deg=tilt,
                        )
                    )
                    if (
                        course is not None
                        and shot_requested_at is not None
                        and (steps - shot_requested_at) % 15 == 0
                    ):
                        setup = course.setup_sample if course.mode == "prepare" else {}
                        log.write(
                            json.dumps(
                                dict(
                                    event="shot_progress",
                                    session_id=session_id,
                                    **recent[-1],
                                    **setup,
                                    double_support=course.supported(),
                                    angular_rad_s=round(
                                        float(
                                            course.robot.root_link_ang_vel_b[0].norm()
                                        ),
                                        3,
                                    ),
                                )
                            )
                            + "\n"
                        )
                if course_end or frame.done:
                    manager = env.termination_manager
                    reasons = (
                        [course_end]
                        if course_end
                        else [
                            name
                            for name in manager.active_terms
                            if bool(manager.get_term(name)[0])
                        ]
                    )
                    reason = " + ".join(reasons) or "Episode ended"
                    state.update(
                        paused=True,
                        finished=True,
                        status=f"{reason} - press {reset_key} then SPACE",
                    )
                    report(
                        "episode_end",
                        reasons=reasons,
                        control_steps=steps,
                        episode_sim_s=round((steps - episode_start) * dt, 3),
                        recent_steps=len(recent),
                        real_time_factor=round(clock.rate or 0.0, 3),
                    )
                    if log is not None:
                        trace_event = "shot_trace" if course_end else "failure_trace"
                        log.write(
                            json.dumps(
                                dict(
                                    event=trace_event,
                                    session_id=session_id,
                                    samples=list(recent),
                                )
                            )
                            + "\n"
                        )
                    clock.frame = now - 1.0
                    break
            now = time.perf_counter()
            if (
                not state["paused"]
                and not args.smoke_steps
                and clock.measure(now, steps)
            ):
                if log is not None:
                    log.write(
                        json.dumps(
                            dict(
                                event="timing",
                                step=steps,
                                session_id=session_id,
                                real_time_factor=round(clock.rate, 4),
                                fps=round(clock.fps, 1),
                            )
                        )
                        + "\n"
                    )
            if not args.smoke_steps and not clock.should_draw(
                now, steps, state["paused"]
            ):
                if state["paused"]:
                    glfw.wait_events_timeout(0.01)
                continue
            clock.frame = now
            frame.render()
            sync_model_fields(
                model, env.sim.model, env.sim.expanded_fields & VIEWER_MODEL_FIELDS, 0
            )
            mujoco.mj_forward(
                model, data
            )  # Render kinematics only; Warp owns integration.
            robot, ball, velocity = frame.robot, frame.ball, frame.velocity
            body_speed, direction = frame.body_speed, frame.direction
            if interactive and (
                frame.stop or (course is not None and course.mode != "dribble")
            ):
                direction = np.zeros_like(direction)
            camera.lookat[:] = robot + np.array([0, 0, 0.15])
            mujoco.mjv_updateScene(
                model, data, option, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene
            )
            for vector, color in (
                (direction, [0.15, 1, 0.45, 1]),
                (velocity, [0.2, 0.6, 1, 1]),
            ):
                start = ball + np.array([0, 0, 0.16])
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(
                    geom,
                    mujoco.mjtGeom.mjGEOM_ARROW,
                    np.zeros(3),
                    np.zeros(3),
                    np.eye(3).ravel(),
                    np.array(color),
                )
                mujoco.mjv_connector(
                    geom,
                    mujoco.mjtGeom.mjGEOM_ARROW,
                    0.022,
                    start,
                    start + np.r_[vector * 0.8, 0],
                )
                scene.ngeom += 1
            width, height = glfw.get_framebuffer_size(window)
            if width <= 0 or height <= 0:
                time.sleep(0.02)
                continue
            viewport = mujoco.MjrRect(0, 0, width, height)
            mujoco.mjr_render(viewport, scene, context)
            title = (
                "G1 SOCCER  /  SLALOM + SHOT + BACKFLIP"
                if course is not None
                else "G1 SOCCER  /  DRIBBLE PLAYGROUND"
            )
            if args.presentation == "shot":
                title = "G1 SOCCER  /  SHOOTING PRACTICE"
            status = "PAUSED" if state["paused"] else "LIVE"
            rate_text = (
                f"  |  {clock.rate:.2f}x real time  |  {clock.fps:.0f} fps"
                if clock.rate is not None and not state["paused"]
                else ""
            )
            message = (
                course.status
                if course is not None and not state["paused"]
                else state["status"]
            )
            active = (
                course.mode.upper() if course is not None else f"policy {iteration}"
            )
            if course is not None and course.run is not None and course.mode == "walk":
                active += f"  |  Run {course.run.iteration}  |  Target {course.command[0]:.2f} m/s"
            if sprint is not None and course.mode == "dribble":
                active += f"  |  Sprint {frame.g:.0%}"
            details = (
                f"{status}  |  {active}  |  sim {steps * dt:.1f}s{rate_text}\n"
                f"Ball {np.linalg.norm(velocity):.2f} m/s  |  body {body_speed:.2f} m/s  |  distance {np.linalg.norm(ball[:2] - robot[:2]):.2f} m\n"
                f"Green: commanded direction   Blue: ball velocity"
                f"{'   Gold lines: 3-5 m shot area' if course is not None else ''}\n"
                f"Rolling friction {contact['rolling_coefficient']:.5g} m   |   {message}"
            )
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                viewport,
                title,
                details,
                context,
            )
            controls = (
                "W A S D    Ball direction   |   Release to request stop"
                if interactive
                else "W A S D    Screen-relative ball direction"
            )
            if course is not None:
                controls = "WASD  Move    E  Shoot"
                if course.actor is not None:
                    controls += "    Q  Dribble"
                if course.flip is not None:
                    controls += "    R  Backflip"
                if sprint is not None:
                    controls += "    SHIFT  Sprint"
            mujoco.mjr_overlay(
                mujoco.mjtFont.mjFONT_NORMAL,
                mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                viewport,
                f"{controls}\nDrag / arrows  Rotate    Wheel  Zoom    F  Rear view\n"
                f"TAB  Mouse look    SPACE  Pause    {reset_key}  Reset    ESC  Exit",
                "",
                context,
            )
            if args.screenshot and args.smoke_steps and steps >= args.smoke_steps:
                from PIL import Image

                rgb = np.empty((height, width, 3), dtype=np.uint8)
                mujoco.mjr_readPixels(rgb, None, viewport, context)
                args.screenshot.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(np.flipud(rgb)).save(args.screenshot)
            glfw.swap_buffers(window)
            clock.rendered += 1
            if not announced:
                extra = (
                    dict(
                        shot_iteration=course.shot_iteration,
                        poles=course.layout["poles"],
                        layout_source=course.layout.get("source"),
                        initial_policy=course.mode,
                    )
                    if course is not None
                    else {}
                )
                if args.presentation:
                    extra["presentation"] = args.presentation
                    extra["spawn"] = {k: layout[k] for k in ("robot", "ball")}
                if sprint is not None:
                    extra["sprint_iteration"] = sprint.iteration
                if course is not None and course.run is not None:
                    extra["run_iteration"] = course.run.iteration
                    extra["run_limit_mps"] = course.run.high
                report(
                    "ready",
                    iteration=iteration,
                    stage=stage,
                    device=args.device,
                    seed=args.seed,
                    checkpoint=str(checkpoint),
                    ball_ground_friction=contact["friction"],
                    optimizer_updates=0,
                    **extra,
                )
                announced = True
            if args.smoke_steps and steps >= args.smoke_steps:
                finite_state = bool(
                    torch.isfinite(env.sim.data.qpos).all()
                    and torch.isfinite(env.sim.data.qvel).all()
                )
                print(
                    json.dumps(
                        dict(
                            smoke_steps=steps,
                            checkpoint_iteration=iteration,
                            optimizer_updates=0,
                            finite_state=finite_state,
                            status=state["status"],
                        )
                    ),
                    flush=True,
                )
                if not finite_state:
                    raise RuntimeError("Non-finite playback state")
                break
            if args.smoke_steps and state["paused"]:
                raise RuntimeError("Smoke rollout terminated before completion")
    finally:
        if log is not None:
            log.close()
        if context:
            context.free()
        if env is not None:
            env.close()
        glfw.destroy_window(window)
        glfw.terminate()


if __name__ == "__main__":
    main()
