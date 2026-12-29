"""Read compiled geometry and actual Warp contact records, without changing them."""

from __future__ import annotations

import numpy as np


def compiled_ball_ground(env):
    import mujoco

    model = env.sim.mj_model
    balls = env.scene["ball"].data.indexing.geom_ids.cpu().numpy().tolist()
    planes = np.flatnonzero(
        model.geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE)
    ).tolist()
    ids = balls + planes
    geoms = []
    for i in ids:
        geoms.append(
            {
                "id": i,
                "name": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i),
                "role": "ball" if i in balls else "ground_plane",
                "condim": int(model.geom_condim[i]),
                "priority": int(model.geom_priority[i]),
                "friction_sliding_torsional_rolling": model.geom_friction[i].tolist(),
                "solmix": float(model.geom_solmix[i]),
                "solref": model.geom_solref[i].tolist(),
                "solimp": model.geom_solimp[i].tolist(),
            }
        )
    pairs = []
    for i in range(model.npair):
        a, b = int(model.pair_geom1[i]), int(model.pair_geom2[i])
        if (a in balls and b in planes) or (b in balls and a in planes):
            pairs.append(
                {
                    "geom_ids": [a, b],
                    "condim": int(model.pair_dim[i]),
                    "friction": model.pair_friction[i].tolist(),
                }
            )
    ball_dofs = env.scene["ball"].data.indexing.free_joint_v_adr.cpu().numpy()
    return {
        "ball_geom_ids": balls,
        "plane_geom_ids": planes,
        "geoms": geoms,
        "explicit_ball_ground_pairs": pairs,
        "ball_free_joint_damping": model.dof_damping[ball_dofs].tolist(),
        "note": "Compiled geom coefficients are not automatically the effective coefficients of a contact.",
    }


def warp_ball_ground_contacts(env, compiled, time_s):
    try:
        data = env.sim.data
        count = int(data.nacon[0].item())
        contacts = data.contact
        pairs = contacts.geom[:count].detach().cpu().numpy()
        dimensions = contacts.dim[:count].detach().cpu().numpy()
        friction = contacts.friction[:count].detach().cpu().numpy()
        mask = [
            (
                (
                    int(a) in compiled["ball_geom_ids"]
                    and int(b) in compiled["plane_geom_ids"]
                )
                or (
                    int(b) in compiled["ball_geom_ids"]
                    and int(a) in compiled["plane_geom_ids"]
                )
            )
            for a, b in pairs
        ]
        hits = [
            {
                "geom_ids": [int(x) for x in pairs[i]],
                "condim": int(dimensions[i]),
                "friction_tangent1_tangent2_spin_roll1_roll2": friction[i].tolist(),
            }
            for i, keep in enumerate(mask)
            if keep
        ]
        return {
            "time_s": time_s,
            "available": True,
            "detected_contact_count": count,
            "ball_ground_contacts": hits,
            "note": "Read from actual Warp contact buffer at this sampled final physics substep.",
        }
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError) as exc:
        return {
            "time_s": time_s,
            "available": False,
            "reason": f"{type(exc).__name__}: {exc}",
            "note": "Effective contact data unavailable; do not infer effective friction from geom settings alone.",
        }
