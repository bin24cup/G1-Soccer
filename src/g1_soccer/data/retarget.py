"""Offline CPU joint-centre calibration and continuous G1 retargeting, no training."""

from __future__ import annotations

import hashlib
import json
import xml.etree.ElementTree as ET
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares, minimize
from scipy.signal import butter, sosfiltfilt
from scipy.sparse import diags, eye
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


@lru_cache(maxsize=1)
def make_model():
    # Resolve the pinned MJLab assets without importing a training stack per worker.
    package = Path(find_spec("mjlab").origin).parent
    source = package / "asset_zoo/robots/unitree_g1/xmls/g1.xml"
    xml = ET.parse(source).getroot()
    compiler = xml.find("compiler")
    compiler.set("meshdir", str(source.parent / compiler.get("meshdir", "")))
    ET.SubElement(
        xml.find("worldbody"),
        "geom",
        name="preview_floor",
        type="plane",
        size="12 12 .1",
        group="0",
    )
    model = mujoco.MjModel.from_xml_string(ET.tostring(xml, encoding="unicode"))
    if (model.nq, model.nbody) != (36, 31):
        raise ValueError("Expected G1 model with 29 joints and 30 bodies")
    return model


C = np.diag([1.0, -1.0, -1.0])
FPS = 120.0
PAIRS = {
    "rh": (0, 1),
    "rk": (1, 2),
    "ra": (2, 3),
    "lh": (0, 4),
    "lk": (4, 5),
    "la": (5, 6),
    "rs": (7, 8),
    "re": (8, 9),
    "rw": (9, 10),
    "ls": (11, 12),
    "le": (12, 13),
    "lw": (13, 14),
}


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def lowpass(x, hz=7):
    return sosfiltfilt(butter(3, hz, fs=FPS, output="sos"), x, axis=0)


def load(player, clip, src):
    p = src / f"MotionData/Player{player}/S{clip:02d}.txt"
    raw = np.loadtxt(p, delimiter=",").reshape(-1, 21, 16)
    r = (
        Rotation.from_quat(raw[:, :, 6:10].reshape(-1, 4)[:, [1, 2, 3, 0]])
        .as_matrix()
        .reshape(-1, 21, 3, 3)
    )
    return raw, raw[:, :, :3], r


@lru_cache(maxsize=4)
def calibrate(player, src):
    # S21 excluded from fitting; used as motion holdout.
    src = [load(player, s, src) for s in [25, 29]]
    p = np.concatenate([a[1] for a in src])
    r = np.concatenate([a[2] for a in src])
    offsets = {}
    stats = {}
    for name, (a, b) in PAIRS.items():
        A = np.concatenate([r[:, a], -r[:, b]], axis=2).reshape(-1, 6)
        y = (p[:, b] - p[:, a]).ravel()
        init = np.linalg.lstsq(A, y, rcond=None)[0]
        fit = least_squares(
            lambda x, A=A, y=y: A @ x - y,
            init,
            jac=lambda x, A=A: A,
            loss="soft_l1",
            f_scale=0.01,
            max_nfev=40,
        ).x
        offsets[name] = fit
        stats[name] = {
            "parent": a + 1,
            "child": b + 1,
            "offsets_m": fit.tolist(),
            "condition_number": float(np.linalg.cond(A)),
            "fit_axis_rmse_m": float(np.sqrt(np.mean((A @ fit - y) ** 2))),
        }
    return offsets, stats


def reconstruct(p, r, offsets):
    joints = {}
    errs = {}
    for name, (a, b) in PAIRS.items():
        v = offsets[name]
        a1 = p[:, a] + np.einsum("nij,j->ni", r[:, a], v[:3])
        b1 = p[:, b] + np.einsum("nij,j->ni", r[:, b], v[3:])
        joints[name] = lowpass((a1 + b1) / 2 @ C)
        errs[name] = float(np.sqrt(np.mean((a1 - b1) ** 2)))
    return joints, errs


def smooth_rot(r):
    q = Rotation.from_matrix(r).as_quat()
    for k in range(1, len(q)):
        if q[k] @ q[k - 1] < 0:
            q[k] *= -1
    return Rotation.from_quat(unit(lowpass(q, 6))).as_matrix()


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def solve(player, clip, out, smoothing, src):
    source_path = src / f"MotionData/Player{player}/S{clip:02d}.txt"
    if 9 <= clip <= 12:
        label = "direct_shot"
        confirmed = True
        label_source = "S09–S12 direct shot in both README sections"
    else:
        label = {
            0: "long_dribble",
            1: "straight_dribble_candidate",
            2: "short_dribble_candidate",
        }[(clip - 21) // 4]
        confirmed = 21 <= clip <= 24
        label_source = "S21 long agrees in both README sections; S25 straight/S29 short follows eye section and trajectory inspection, conflicts with motion section"
    offsets, cal = calibrate(player, src)
    raw, p, r = load(player, clip, src)
    j, holdout = reconstruct(p, r, offsets)
    # Full source orientations and calibrated hip axis preserve pelvis lean and heading.
    yloc = unit(offsets["lh"][:3] - offsets["rh"][:3])
    up = np.median(np.einsum("nji,nj->ni", r[:, 0], p[:, 7] - p[:, 0]), axis=0)
    zloc = unit(up - yloc * (up @ yloc))
    xloc = unit(np.cross(yloc, zloc))
    zloc = np.cross(xloc, yloc)
    basis = np.column_stack([xloc, yloc, zloc])
    rootR = smooth_rot(C @ r[:, 0] @ basis)
    ych = unit(j["ls"] - j["rs"])
    zch = unit((j["ls"] + j["rs"]) / 2 - (j["lh"] + j["rh"]) / 2)
    xch = unit(np.cross(ych, zch))
    ych = unit(np.cross(zch, xch))
    chestR = smooth_rot(np.stack([xch, ych, zch], axis=-1))
    model = make_model()
    d = mujoco.MjData(model)
    d.qpos[:] = 0
    d.qpos[2] = 0.78
    d.qpos[3] = 1
    mujoco.mj_forward(model, d)
    bid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n)
    names = [
        "right_knee_link",
        "right_ankle_roll_link",
        "left_knee_link",
        "left_ankle_roll_link",
        "right_elbow_link",
        "right_wrist_yaw_link",
        "left_elbow_link",
        "left_wrist_yaw_link",
    ]
    bids = [bid(n) for n in names]
    neutral = d.xpos.copy() - d.qpos[:3]
    dofnames = [model.joint(i).name for i in range(1, model.njnt)]
    thigh = np.mean(
        [
            np.linalg.norm(
                neutral[bid(s + "_knee_link")] - neutral[bid(s + "_hip_roll_link")]
            )
            for s in ["left", "right"]
        ]
    )
    shin = np.mean(
        [
            np.linalg.norm(
                neutral[bid(s + "_ankle_roll_link")] - neutral[bid(s + "_knee_link")]
            )
            for s in ["left", "right"]
        ]
    )
    hleg = np.median(
        [
            np.linalg.norm(j[s + "k"] - j[s + "h"], axis=1)
            + np.linalg.norm(j[s + "a"] - j[s + "k"], axis=1)
            for s in ["l", "r"]
        ]
    )
    scale = (thigh + shin) / hleg
    root = lowpass(p[:, 0] @ C, 5) * scale
    origin = root[0, :2].copy()
    root[:, :2] -= origin
    # Ground in ankle coordinates, using low-height samples; estimated, not contact labels.
    floor = np.percentile(np.r_[j["ra"][:, 2], j["la"][:, 2]], 5)
    root[:, 2] -= floor * scale
    root[:, 2] += 0.04
    targets = np.zeros((len(raw), 8, 3))
    footR = []
    for s, side, ki, ai, ei, wi, footid in [
        ("r", "right", 0, 1, 4, 5, 3),
        ("l", "left", 2, 3, 6, 7, 6),
    ]:
        h = root + np.einsum("nij,j->ni", rootR, neutral[bid(side + "_hip_roll_link")])
        targets[:, ki] = h + thigh * unit(j[s + "k"] - j[s + "h"])
        targets[:, ai] = targets[:, ki] + shin * unit(j[s + "a"] - j[s + "k"])
        shoulder = root + np.einsum(
            "nij,j->ni", chestR, neutral[bid(side + "_shoulder_roll_link")]
        )
        ul = np.linalg.norm(
            neutral[bid(side + "_elbow_link")]
            - neutral[bid(side + "_shoulder_roll_link")]
        )
        ll = np.linalg.norm(
            neutral[bid(side + "_wrist_yaw_link")] - neutral[bid(side + "_elbow_link")]
        )
        targets[:, ei] = shoulder + ul * unit(j[s + "e"] - j[s + "s"])
        targets[:, wi] = targets[:, ei] + ll * unit(j[s + "w"] - j[s + "e"])
        # Calibrate foot orientation from low ankle-height samples, preserve foot rotations.
        rr = C @ r[:, footid]
        low = j[s + "a"][:, 2] < np.percentile(j[s + "a"][:, 2], 25)
        yaw = np.arctan2(rootR[:, 1, 0], rootR[:, 0, 0])
        flat = Rotation.from_euler("z", yaw[:, None]).as_matrix()
        corr = (
            Rotation.from_matrix(np.transpose(rr[low], (0, 2, 1)) @ flat[low])
            .mean()
            .as_matrix()
        )
        footR.append(smooth_rot(rr @ corr))
    # Global vertical offset only; never snap individual frames to the ground.
    offset = 0.045 - np.percentile(targets[:, [1, 3], 2], 3)
    root[:, 2] += offset
    targets[:, :, 2] += offset
    limits = model.jnt_range[1:]
    lower = limits[:, 0] + 0.015
    upper = limits[:, 1] - 0.015
    # Keep knee flexion nonnegative; otherwise fully straight poses flip IK branches.
    for i, n in enumerate(dofnames):
        if "knee" in n:
            lower[i] = 0.015
    q = np.zeros(29)
    for i, n in enumerate(dofnames):
        if "knee" in n:
            q[i] = 0.3
        if "hip_pitch" in n:
            q[i] = -0.15
        if "elbow" in n:
            q[i] = 0.6
    q = np.clip(q, lower, upper)
    x = np.r_[0.0, q]
    poses = []
    errs = []
    optstat = []
    obids = [bids[1], bids[3], bid("torso_link")]
    pw = np.array([1.4, 3.0, 1.4, 3.0, 0.9, 0.9, 0.9, 0.9])
    ow = [0.16, 0.16, 0.18]
    neutral_q = q.copy()
    corners = np.array(
        [
            [-0.055, -0.028, -0.036],
            [-0.055, 0.028, -0.036],
            [0.132, -0.028, -0.036],
            [0.132, 0.028, -0.036],
        ]
    )
    for t in range(len(raw)):
        prev = x.copy()
        orients = [footR[0][t], footR[1][t], chestR[t]]

        def update(v, t=t):
            d.qpos[:3] = root[t]
            d.qpos[2] += v[0]
            d.qpos[3:7] = Rotation.from_matrix(rootR[t]).as_quat()[[3, 0, 1, 2]]
            d.qpos[7:] = v[1:]
            mujoco.mj_kinematics(model, d)
            mujoco.mj_comPos(model, d)

        def fun(v, t=t, orients=orients, prev=prev):
            update(v)
            res = [((d.xpos[bids] - targets[t]) * pw[:, None]).ravel()]
            for b, R, w in zip(obids, orients, ow):
                res.append(((d.xmat[b].reshape(3, 3) - R).T * w).ravel())
            for b in obids[:2]:
                world = d.xpos[b] + corners @ d.xmat[b].reshape(3, 3).T
                res.append(6.0 * np.minimum(world[:, 2] - 0.001, 0))
            res.extend(
                [
                    0.045 * (v - prev),
                    0.015 * (v[1:] - neutral_q),
                    np.array([0.5 * v[0]]),
                ]
            )
            return np.concatenate(res)

        def jac(v):
            update(v)
            rows = []
            for b, w in zip(bids, pw):
                jp = np.zeros((3, model.nv))
                jr = np.zeros_like(jp)
                mujoco.mj_jacBody(model, d, jp, jr, b)
                rows.append(np.column_stack([jp[:, 2], jp[:, 6:]]) * w)
            for b, w in zip(obids, ow):
                jp = np.zeros((3, model.nv))
                jr = np.zeros_like(jp)
                mujoco.mj_jacBody(model, d, jp, jr, b)
                jr = np.column_stack([jr[:, 2], jr[:, 6:]])
                for axis in d.xmat[b].reshape(3, 3).T:
                    rows.append(-skew(axis) @ jr * w)
            for b in obids[:2]:
                world = d.xpos[b] + corners @ d.xmat[b].reshape(3, 3).T
                for point in world:
                    jp = np.zeros((3, model.nv))
                    jr = np.zeros_like(jp)
                    mujoco.mj_jac(model, d, jp, jr, point, b)
                    rows.append(
                        (
                            np.r_[jp[2, 2], jp[2, 6:]]
                            * (6.0 if point[2] < 0.001 else 0.0)
                        )[None]
                    )
            rows.extend(
                [
                    0.045 * np.eye(30),
                    np.column_stack([np.zeros(29), 0.015 * np.eye(29)]),
                    np.r_[0.5, np.zeros(29)][None],
                ]
            )
            return np.vstack(rows)

        if t == 0:
            fd = np.column_stack(
                [
                    (fun(x + np.eye(30)[i] * 1e-6) - fun(x - np.eye(30)[i] * 1e-6))
                    / (2e-6)
                    for i in range(30)
                ]
            )
            jacerr = float(np.max(abs(fd - jac(x))))
            assert jacerr < 1e-5, jacerr
        sol = least_squares(
            fun,
            x,
            jac=jac,
            bounds=(np.r_[-0.14, lower], np.r_[0.14, upper]),
            max_nfev=40 if t == 0 else 20,
            ftol=1e-6,
            xtol=1e-6,
            gtol=1e-6,
        )
        x = sol.x
        update(x)
        poses.append(d.qpos.copy())
        errs.append(np.linalg.norm(d.xpos[bids] - targets[t], axis=1))
        optstat.append(sol.status)

    poses = np.array(poses)
    before = poses.copy()
    # Offline minimum-acceleration fit, all frames, no decimation before solving.
    # Lambda controls the sequence acceleration penalty; original timebase remains provisional.
    n = len(poses)
    D = diags(
        [np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)],
        [0, 1, 2],
        shape=(n - 2, n),
        format="csc",
    )
    A = eye(n, format="csc") + smoothing * (D.T @ D)
    sm = spsolve(A, poses[:, 7:])
    poses[:, 7:] = np.clip(sm, lower, upper)
    poses[:, 2] = spsolve(A, poses[:, 2])
    # Enforce smooth nonpenetration after temporal fitting; geometric, not dynamics.
    clear = []
    foot_geoms = [
        g
        for g in range(model.ngeom)
        if "foot" in (model.geom(g).name or "") and model.geom_group[g] == 3
    ]
    for pose in poses:
        d.qpos[:] = pose
        mujoco.mj_forward(model, d)
        clear.append(
            min(
                d.geom_xpos[g, 2]
                - abs(d.geom_xmat[g].reshape(3, 3)[2, 2]) * model.geom_size[g, 1]
                - model.geom_size[g, 0]
                for g in foot_geoms
            )
        )
    clear = np.array(clear)
    bound = 0.002 - clear
    H = eye(n, format="csc") + 80 * (D.T @ D)
    correction = minimize(
        lambda y: float(y @ (H @ y)),
        np.maximum(bound, 0),
        jac=lambda y: 2 * (H @ y),
        bounds=list(zip(bound, np.full(n, 0.3))),
        method="L-BFGS-B",
        options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-8},
    )
    assert correction.success, correction.message
    poses[:, 2] += correction.x
    maxstep = float(np.max(abs(np.diff(poses[:, 7:], axis=0))))
    beforestep = float(np.max(abs(np.diff(before[:, 7:], axis=0))))
    np.savez_compressed(
        out / f"player{player}_s{clip}.npz", qpos=poses, assumed_fps=FPS
    )
    report = {
        "player": player,
        "clip": clip,
        "source_frames": n,
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "label": label,
        "label_confirmed": confirmed,
        "label_source": label_source,
        "fps_confirmed": False,
        "assumed_fps": FPS,
        "calibration_clips": [25, 29],
        "holdout_clip": clip if clip not in [25, 29] else None,
        "calibration": cal,
        "joint_coincidence_axis_rmse_m": holdout,
        "smoothing_lambda": smoothing,
        "scale": float(scale),
        "analytic_jacobian_max_error": jacerr,
        "minimum_foot_capsule_clearance_m": float(np.min(clear + correction.x)),
        "max_postfit_vertical_correction_m": float(np.max(abs(correction.x))),
        "mean_ik_target_error_m": float(np.mean(errs)),
        "max_ik_target_error_m": float(np.max(errs)),
        "max_joint_step_before_rad": beforestep,
        "max_joint_step_after_rad": maxstep,
        "ik_nonconverged_frames": int(np.sum(np.array(optstat) == 0)),
        "policy_optimizer_updates": 0,
        "physics_steps": 0,
        "training_ready": False,
    }
    (out / f"player{player}_s{clip}_report.json").write_text(
        json.dumps(report, indent=2)
    )
    return report
