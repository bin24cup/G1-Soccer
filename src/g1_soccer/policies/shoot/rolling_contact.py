"""Opt-in ball/ground-only rolling resistance experiment, fixed through handover."""

from __future__ import annotations

import numpy as np


def install_rolling_contact(scene_cfg, rolling):
    if not np.isfinite(rolling) or rolling <= 0:
        raise ValueError("Rolling resistance must be positive")
    previous = scene_cfg.spec_fn

    def edit(spec):
        if previous is not None:
            previous(spec)
        import mujoco

        balls = [g for g in spec.geoms if g.name.split("/")[-1] == "ball_collision"]
        planes = [g for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE]
        if len(balls) != 1 or len(planes) != 1:
            raise ValueError(
                "Expected one football collision geom and one ground plane"
            )
        ball, ground = balls[0], planes[0]
        for pair in spec.pairs:
            if {pair.geomname1, pair.geomname2} == {ball.name, ground.name}:
                raise ValueError(
                    "Existing explicit ball-ground pair; refusing to silently replace it"
                )
        if not np.allclose(ball.solref, ground.solref) or not np.allclose(
            ball.solimp, ground.solimp
        ):
            raise ValueError(
                "Ball and ground solver parameters differ; inspect before defining this controlled experiment"
            )
        # Preserve the old effective sliding friction. Zero torsional friction
        # isolates rolling from spin resistance (backend may impose a tiny floor).
        if ball.priority > ground.priority:
            sliding = float(ball.friction[0])
        elif ground.priority > ball.priority:
            sliding = float(ground.friction[0])
        else:
            sliding = max(float(ball.friction[0]), float(ground.friction[0]))
        spec.add_pair(
            name="ball_ground_rolling_experiment",
            geomname1=ball.name,
            geomname2=ground.name,
            condim=6,
            friction=[sliding, sliding, 0.0, float(rolling), float(rolling)],
            solref=list(ball.solref),
            solimp=list(ball.solimp),
        )

    scene_cfg.spec_fn = edit


def verify_compiled_rolling(model, rolling):
    import mujoco

    i = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_PAIR, "ball_ground_rolling_experiment"
    )
    if (
        i < 0
        or int(model.pair_dim[i]) != 6
        or not np.allclose(model.pair_friction[i, 3:], rolling)
    ):
        raise RuntimeError("Compiled rolling contact pair missing or incorrect")
    return {
        "pair_id": int(i),
        "condim": int(model.pair_dim[i]),
        "friction": model.pair_friction[i].tolist(),
        "geom_ids": [int(model.pair_geom1[i]), int(model.pair_geom2[i])],
        "rolling_coefficient": float(rolling),
        "torsional_requested": 0.0,
        "compiled_verified": True,
        "note": "Only this explicit ball-ground pair changed. Rolling friction coefficients have units of length in MuJoCo; 0.005 is an experimental value, not a calibrated real pitch.",
    }


def verify_contact_snapshot(snapshot, rolling):
    hits = snapshot.get("ball_ground_contacts", []) if snapshot.get("available") else []
    for hit in hits:
        if hit["condim"] != 6 or not np.allclose(
            hit["friction_tangent1_tangent2_spin_roll1_roll2"][3:],
            rolling,
            rtol=1e-5,
            atol=1e-8,
        ):
            raise RuntimeError(
                f"Actual Warp ball-ground rolling contact differs from request: {hit}"
            )
    return bool(hits)
