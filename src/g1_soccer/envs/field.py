import numpy as np

POLE_RADIUS = 0.18


def segment_distance(a, b, p):
    d = b - a
    t = np.clip((p - a) @ d / max(d @ d, 1e-09), 0, 1)
    return np.linalg.norm(a + t * d - p)


def install_field(scene, case):
    previous = scene.spec_fn

    def edit(spec):
        import mujoco

        if previous:
            previous(spec)

        def box(name, pos, size, color, collision=False):
            return spec.worldbody.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=pos,
                size=size,
                rgba=color,
                contype=int(collision),
                conaffinity=int(collision),
            )

        xmin, xmax = case.get("pitch_x_limits", (-10.0, 10.0))
        middle, half_length = (xmin + xmax) / 2, (xmax - xmin) / 2
        box(
            "pitch_visual",
            [middle, 0, 0],
            [half_length, 5, 0.001],
            [0.1, 0.35, 0.12, 1],
        )
        for y in [-5, 5]:
            box(
                "pitch_sideline_" + str(y),
                [middle, y, 0.002],
                [half_length, 0.025, 0.001],
                [1, 1, 1, 1],
            )
        for x in (xmin, xmax):
            box(
                "pitch_endline_" + str(x),
                [x, 0, 0.002],
                [0.025, 5, 0.001],
                [1, 1, 1, 1],
            )
        box("pitch_halfway", [middle, 0, 0.002], [0.025, 5, 0.001], [1, 1, 1, 1])
        goal_x, goal_y = case["goal"]
        half_width = case.get("goal_half_width_m", 1.5)
        height = case.get("goal_height_m", 1.4)
        for distance in case.get("shot_distance_m", ()):
            box(
                f"shot_zone_{distance}",
                [goal_x - distance, goal_y, 0.003],
                [0.022, half_width, 0.001],
                [0.92, 0.73, 0.19, 1],
            )
        if case.get("net_depth_m"):
            # Regulation-style small-sided frame. Dimensions are clear inside the posts.
            depth = case["net_depth_m"]
            tube = 0.045
            for sign in (-1, 1):
                spec.worldbody.add_geom(
                    name=f"goal_upright_{sign}",
                    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                    pos=[goal_x, goal_y + sign * (half_width + tube), height / 2],
                    size=[tube, height / 2, 0],
                    rgba=[1, 1, 1, 1],
                )
            spec.worldbody.add_geom(
                name="goal_crossbar",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                pos=[goal_x, goal_y, height + tube],
                size=[tube, half_width + tube, 0],
                zaxis=[0, 1, 0],
                rgba=[1, 1, 1, 1],
            )
            # One spring mode shared by the ball and net. Leave a clearance to avoid friction with the
            # side catch panels. The gaps are smaller than the ball radius.
            body = spec.worldbody.add_body(
                name="net_back", pos=[goal_x + depth, goal_y, height / 2]
            )
            body.add_joint(
                type=mujoco.mjtJoint.mjJNT_SLIDE,
                name="net_stroke",
                axis=[1, 0, 0],
                stiffness=[62.0, 0, 0],
                damping=[5.2, 0, 0],
                limited=1,
                range=[-0.09, 0.69],
            )
            body.add_geom(
                name="catch_back",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.011, half_width - 0.025, height / 2 - 0.025],
                mass=0.23,
                rgba=[0.0, 0.0, 0.0, 0.0],
                friction=[0.25, 0.001, 0.0001],
                solref=[0.017, 1.1],
            )
            for key in spec.keys:
                if len(key.qpos):
                    key.qpos = list(key.qpos) + [0.0]
            length = (depth + 0.7) * 0.5
            for sign in (-1, 1):
                box(
                    f"catch_side_{sign}",
                    [goal_x + length, goal_y + sign * (half_width + 0.01), height / 2],
                    [length, 0.01, height / 2],
                    [0, 0, 0, 0],
                    True,
                )
            box(
                "catch_roof",
                [goal_x + length, goal_y, height + 0.01],
                [length, half_width, 0.01],
                [0, 0, 0, 0],
                True,
            )
        else:
            for y in (goal_y - half_width, goal_y + half_width):
                box(
                    "goal_post_" + str(y),
                    [goal_x, y, height / 2],
                    [0.06, 0.06, height / 2],
                    [1, 1, 1, 1],
                    True,
                )
            box(
                "goal_crossbar",
                [goal_x, goal_y, height],
                [0.06, half_width + 0.06, 0.06],
                [1, 1, 1, 1],
                True,
            )
        for i, point in enumerate(case["poles"]):
            spec.worldbody.add_geom(
                name=f"defender_pole_{i}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=[*point, 0.65],
                size=[0.18, 0.65, 0],
                rgba=[0.5, 0.22, 0.08, 1],
                contype=1,
                conaffinity=1,
            )
        spec.stat.extent = half_length

    scene.spec_fn = edit
