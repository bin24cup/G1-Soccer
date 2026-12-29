"""Compute AMP features from the selected retargeted G1 clips."""

import json

import mujoco
import numpy as np
import torch
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, Slerp

from g1_soccer.data.retarget import make_model
from g1_soccer.envs.dribble import JOINT_NAMES, discriminator_frames

GATES = {
    "expert_score_min_exclusive": 2.5,
    "max_joint_speed_rad_s": 12.0,
    "max_joint_acceleration_rad_s2": 300.0,
    "max_base_tilt_deg": 50.0,
    "max_self_penetration_m": 0.02,
    "min_foot_clearance_m": -0.002,
    "max_low_foot_speed_m_s": 0.6,
    "low_foot_height_m": 0.025,
    "min_valid_window_count": 30,
    "max_mean_ik_error_m": 0.025,
    "max_window_near_limit_fraction": 0.6,
}


def native_features(model, poses):
    d = mujoco.MjData(model)
    keys = []
    clear = []
    selfdepth = []
    feet = []
    ids = [
        model.body(n).id
        for n in [
            "left_ankle_roll_link",
            "right_ankle_roll_link",
            "left_wrist_yaw_link",
            "right_wrist_yaw_link",
        ]
    ]
    torso = model.body("torso_link").id
    fg = [
        g
        for g in range(model.ngeom)
        if "foot" in (model.geom(g).name or "") and model.geom_group[g] == 3
    ]
    for row in poses:
        d.qpos[:] = row
        mujoco.mj_forward(model, d)
        head = d.xpos[torso] + d.xmat[torso].reshape(3, 3) @ np.array([0.015, 0, 0.43])
        keys.append(
            np.stack(
                [d.xpos[ids[0]], d.xpos[ids[1]], head, d.xpos[ids[2]], d.xpos[ids[3]]]
            )
        )
        heights = [
            d.geom_xpos[g, 2]
            - abs(d.geom_xmat[g].reshape(3, 3)[2, 2]) * model.geom_size[g, 1]
            - model.geom_size[g, 0]
            for g in fg
        ]
        clear.append(min(heights))
        feet.append(d.xpos[ids[:2]].copy())
        depths = [
            -float(d.contact[k].dist)
            for k in range(d.ncon)
            if model.geom_bodyid[d.contact[k].geom1] > 0
            and model.geom_bodyid[d.contact[k].geom2] > 0
        ]
        selfdepth.append(max([0.0] + depths))
    return np.array(keys), np.array(clear), np.array(selfdepth), np.array(feet)


def dribble_windows(model, path):
    report = json.loads(path.with_name(path.stem + "_report.json").read_text())
    if report["mean_ik_target_error_m"] > GATES["max_mean_ik_error_m"]:
        raise ValueError(f"Retarget error too high for {path.stem}")
    with np.load(path) as z:
        raw = z["qpos"].copy()
    old = np.arange(len(raw)) / 120.0
    t = np.arange(int(np.floor(old[-1] * 50)) + 1) / 50
    interp = PchipInterpolator(old, raw[:, 7:], axis=0)
    q = interp(t)
    qd = interp.derivative()(t)
    qdd = interp.derivative(2)(t)
    pos = PchipInterpolator(old, raw[:, :3], axis=0)(t)
    lin = np.gradient(pos, 0.02, axis=0)
    rr = Slerp(old, Rotation.from_quat(raw[:, 3:7][:, [1, 2, 3, 0]]))(t)
    quat = rr.as_quat()[:, [3, 0, 1, 2]]
    ang = np.zeros_like(lin)
    ang[:-1] = (rr[1:] * rr[:-1].inv()).as_rotvec() / 0.02
    ang[-1] = ang[-2]
    poses = np.column_stack([pos, quat, q])
    key, clear, depth, feet = native_features(model, poses)
    feetvel = np.linalg.norm(np.gradient(feet[:, :, :2], 0.02, axis=0), axis=-1)
    slip = (
        (feet[:, :, 2] < GATES["low_foot_height_m"] + 0.036)
        & (feetvel > GATES["max_low_foot_speed_m_s"])
    ).any(1)
    tilt = np.degrees(np.arccos(np.clip(rr.as_matrix()[:, 2, 2], -1, 1)))
    limits = model.jnt_range[1:]
    near = ((q - limits[:, 0] < 0.025) | (limits[:, 1] - q < 0.025)).any(1)
    reasons = {
        "joint_speed": abs(qd).max(1) > 12,
        "joint_acceleration": abs(qdd).max(1) > 300,
        "base_tilt": tilt > 50,
        "self_penetration": depth > 0.02,
        "foot_penetration": clear < -0.002,
        "gross_low_foot_slip_proxy": slip,
        "joint_limits": ((q < limits[:, 0] - 1e-5) | (q > limits[:, 1] + 1e-5)).any(1),
    }
    bad = np.logical_or.reduce(list(reasons.values()))
    ends = np.arange(9, len(t))
    keep = np.array(
        [
            not bad[e - 9 : e + 1].any() and near[e - 9 : e + 1].mean() <= 0.6
            for e in ends
        ]
    )
    chosen = ends[keep]
    if len(chosen) < 30:
        raise ValueError("too_few_valid_contiguous_windows")
    ix = chosen[:, None] + np.arange(-9, 1)[None, :]
    tensor = lambda a: torch.tensor(a[ix], dtype=torch.float32)
    feat = (
        discriminator_frames(
            tensor(pos), tensor(quat), tensor(lin), tensor(ang), tensor(q), tensor(key)
        )
        .flatten(1)
        .numpy()
    )
    assert feat.shape == (len(chosen), 2100) and np.isfinite(feat).all()

    return feat, chosen - 9


def shot_pairs(model, path, peak_frame):
    limits = model.jnt_range[1:]
    clip_id = path.stem
    with np.load(path, allow_pickle=False) as data:
        poses = data["qpos"]
    source_fps = 120.0
    peak_time = peak_frame / source_fps
    rules = {
        "seconds_before_swing_peak": 0.60,
        "seconds_after_swing_peak": 0.42,
        "max_joint_speed_rad_s": 20.0,
        "max_joint_acceleration_rad_s2": 600.0,
        "min_pairs_per_clip": 20,
    }
    source_time = np.arange(len(poses)) / source_fps
    time = np.arange(int(np.floor(source_time[-1] * 50)) + 1) / 50
    spline = PchipInterpolator(source_time, poses[:, 7:], axis=0)
    qpos, qvel = spline(time), spline.derivative()(time)
    qacc = np.gradient(qvel, 0.02, axis=0)
    in_window = (time >= peak_time - rules["seconds_before_swing_peak"]) & (
        time <= peak_time + rules["seconds_after_swing_peak"]
    )
    invalid = ~np.isfinite(np.c_[qpos, qvel, qacc]).all(axis=1)
    invalid |= ((qpos < limits[:, 0] - 1e-5) | (qpos > limits[:, 1] + 1e-5)).any(axis=1)
    invalid |= np.abs(qvel).max(axis=1) > rules["max_joint_speed_rad_s"]
    invalid |= np.abs(qacc).max(axis=1) > rules["max_joint_acceleration_rad_s2"]
    eligible = in_window & ~invalid
    starts = np.flatnonzero(eligible[:-1] & eligible[1:])
    if len(starts) < rules["min_pairs_per_clip"] or not np.any(
        np.abs(time[starts] - peak_time) < 0.06
    ):
        raise ValueError(f"Insufficient nearby valid shot pairs for {clip_id}")
    features = np.c_[qpos, qvel].astype(np.float32)

    return np.c_[features[starts], features[starts + 1]], starts


def export(task, work, folder, selected):
    model = make_model()
    if tuple(model.joint(i).name for i in range(1, model.njnt)) != JOINT_NAMES:
        raise ValueError("Unexpected G1 joint order")
    chunks = []
    ids = []
    starts = []
    for key, info in selected.items():
        path = work / (key + ".npz")
        if task == "shoot":
            x, ix = shot_pairs(model, path, info["peak_frame"])
        else:
            x, ix = dribble_windows(model, path)
        chunks.append(x)
        ids.extend([key] * len(ix))
        starts.extend(ix.tolist())
    data = np.concatenate(chunks).astype("f4")
    if not np.isfinite(data).all():
        raise ValueError("Non-finite AMP data")
    if task == "shoot":
        path = folder / "amp_pairs.npz"
        np.savez_compressed(
            path,
            pairs=data,
            clip_ids=ids,
            start_indices=starts,
            joint_names=JOINT_NAMES,
            dt=np.array([0.02]),
        )
    else:
        path = folder / "train_windows.npz"
        np.savez_compressed(
            path,
            windows=data,
            clip_ids=ids,
            start_indices=starts,
            dt=np.array([0.02]),
            history=np.array([10]),
        )
    return path, len(ids)
