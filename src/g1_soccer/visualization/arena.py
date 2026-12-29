"""Presentation-only stadium. Kinematics come from MJLab, never from this copy."""

import math

import mujoco as mj
import numpy as np


def build_arena(env, layout):
    model = arena_spec(env.scene.spec.copy(), layout)
    src = env.sim.mj_model
    assert (model.nq, model.nv, model.nu, model.nbody) == (
        src.nq,
        src.nv,
        src.nu,
        src.nbody,
    )
    assert all(model.joint(i).name == src.joint(i).name for i in range(src.njnt))
    return model


def arena_spec(s, layout):
    G = mj.mjtGeom
    white = (0.96, 0.98, 1)
    ink = (0.048, 0.104, 0.17)
    mint = (0.13, 0.85, 0.72)
    metal = (0.24, 0.34, 0.41)

    def geom(kind, p, size, color, **kw):
        return s.worldbody.add_geom(
            type=kind,
            pos=p,
            size=size,
            contype=0,
            conaffinity=0,
            group=1,
            rgba=[*color, 1],
            **kw,
        )

    def box(p, size, color, **kw):
        return geom(G.mjGEOM_BOX, p, size, color, **kw)

    def cylinder(p, r, h, color):
        return geom(G.mjGEOM_CYLINDER, p, [r, h, 0], color)

    def rod(a, b, r, color):
        a, b = np.array(a), np.array(b)
        return geom(
            G.mjGEOM_CYLINDER,
            (a + b) / 2,
            [r, np.linalg.norm(a - b) / 2, 0],
            color,
            zaxis=b - a,
        )

    def surface(name, kind, w, h):
        s.add_texture(
            name=name,
            type=kind,
            builtin=mj.mjtBuiltin.mjBUILTIN_FLAT,
            rgb1=[1, 1, 1],
            width=w,
            height=h,
        )
        mat = s.add_material(name=name, specular=0.04, shininess=0.08)
        mat.textures[1] = name
        return mat

    def ring(x, y, r, start=0, span=2 * math.pi):
        n = int(96 * span / (2 * math.pi))
        for t in np.linspace(start, start + span, n, endpoint=False) + span / (2 * n):
            box(
                [x + r * math.cos(t), y + r * math.sin(t), 0.0024],
                [0.021, r * math.tan(span / (2 * n)) + 0.002, 0.0008],
                white,
                quat=[math.cos(t / 2), 0, 0, math.sin(t / 2)],
            )

    def stripe(x, y, w, h, color=white):
        box([x, y, 0.0024], [w, h, 0.0008], color)

    xmin, xmax = layout["pitch_x_limits"]
    mid = (xmin + xmax) / 2
    half = (xmax - xmin) / 2
    fence = half + 2.0
    s.add_texture(
        name="daylight",
        type=mj.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mj.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.18, 0.46, 0.8],
        rgb2=[0.86, 0.94, 1],
        width=512,
        height=3072,
    )
    s.geom("pitch_visual").rgba[3] = 0
    s.geom("terrain").material = ""
    s.geom("terrain").rgba = [0.11, 0.19, 0.23, 1]
    mat = surface("turf", mj.mjtTexture.mjTEXTURE_2D, 512, 512)
    mat.texuniform = True
    mat.texrepeat = [0.48, 0.48]
    for i in range(16):
        x = xmin + (i + 0.5) * (xmax - xmin) / 16
        box(
            [x, 0, -0.002],
            [(xmax - xmin) / 32, 5, 0.003],
            (0.137, 0.505, 0.328) if i % 2 else (0.118, 0.459, 0.296),
            material="turf",
        )
    for sign in (-1, 1):
        box(
            [mid, sign * 5.62, -0.002],
            [half, 0.62, 0.003],
            (0.10, 0.38, 0.27),
            material="turf",
        )
        x = xmin if sign < 0 else xmax
        box(
            [x + sign * 1.0, 0, -0.002],
            [1.0, 6.24, 0.003],
            (0.10, 0.38, 0.27),
            material="turf",
        )
        for sy in (-1, 1):
            stripe(x - sign * 1.48, sy * 2.68, 1.48, 0.022)
            stripe(x - sign * 0.57, sy * 2.04, 0.57, 0.019)
            ring(
                x,
                sy * 5,
                0.41,
                math.pi
                if sign > 0 and sy > 0
                else math.pi / 2
                if sign > 0
                else -math.pi / 2
                if sy > 0
                else 0,
                math.pi / 2,
            )
        stripe(x - sign * 2.96, 0, 0.023, 2.7)
        stripe(x - sign * 1.14, 0, 0.019, 2.04)
        cylinder([x - sign * 2.22, 0, 0.002], 0.056, 0.0014, white)
    ring(mid, 0, 1.64)
    cylinder([mid, 0, 0.002], 0.075, 0.0016, white)
    for i, (x, y) in enumerate(layout["poles"]):
        s.geom(f"defender_pole_{i}").rgba = [1, 0.26, 0.043, 1]
        for z, h, c in [
            (0.049, 0.049, ink),
            (0.18, 0.024, white),
            (1.056, 0.054, white),
            (1.189, 0.026, white),
            (1.284, 0.017, ink),
        ]:
            cylinder([x, y, z], 0.181, h, c)
    from .goal_net import add_net

    add_net(s, layout, rod)
    # Low perimeter boards, open rails, turquoise accents and raked bleachers.
    for side in (-1, 1):
        for end in (False, True):
            length = 6.24 if end else fence

            def panel(u, z, a, b, c, col, offset=0):
                if end:
                    return box([mid + side * (fence + offset), u, z], [b, a, c], col)
                return box([mid + u, side * (6.24 + offset), z], [a, b, c], col)

            panel(0, 0.27, length, 0.055, 0.27, ink)
            panel(0, 0.52, length, 0.058, 0.016, mint)
            panel(0, 0.06, length, 0.061, 0.015, metal)
            for z in (0.61, 0.86, 1.11, 1.36):
                panel(0, z, length, 0.02, 0.016, metal)
            posts = np.linspace(-length, length, 7 if end else round(fence) + 1)
            for u in posts:
                panel(u, 0.95, 0.03, 0.034, 0.44, ink)
            for i, u in enumerate(posts[:-1]):
                if i % 3 == 0:
                    for j in range(3):
                        panel(
                            u + 0.74 + 0.17 * j,
                            0.29,
                            0.052,
                            0.006,
                            0.094,
                            mint if j != 1 else white,
                            -0.057,
                        )
                else:
                    panel(u + 1.0, 0.28, 0.80, 0.006, 0.026, (0.13, 0.3, 0.41), -0.057)
            for i in range(5):
                panel(
                    0,
                    0.26 + i * 0.195,
                    length,
                    0.36,
                    0.26 + i * 0.195,
                    (0.23, 0.34, 0.41),
                    1.2 + i * 0.72,
                )
                for j in range(-int(length) + 1, int(length), 3):
                    panel(
                        j + 0.3,
                        0.65 + 0.39 * i,
                        1.29,
                        0.18,
                        0.109,
                        (0.12, 0.35, 0.46) if (i + j) % 4 else (0.25, 0.60, 0.62),
                        1.2 + i * 0.72,
                    )
            panel(0, 2.8, length, 0.092, 0.48, ink, 4.68)
            panel(0, 3.28, length, 0.16, 0.044, mint, 4.68)
    # Close the corners with stepped perimeter walls and a distant skyline.
    for sign in (-1, 1):
        for sy in (-1, 1):
            p = mid + sign * (fence + 2.4)
            box([p, sy * 8.6, 1.06], [2.35, 2.35, 1.06], (0.16, 0.26, 0.33))
            for i in range(4):
                box(
                    [p, sy * 8.6, 2.1 + 0.22 * i],
                    [2.35 - 0.25 * i, 2.35 - 0.25 * i, 0.107],
                    (0.19, 0.32, 0.39),
                )
    rng = np.random.default_rng(96)
    for angle in np.linspace(0, 2 * math.pi, 64, endpoint=False):
        height = rng.uniform(3.0, 10.0)
        x, y = mid + 29 * math.cos(angle), 29 * math.sin(angle)
        box([x, y, height / 2 - 1], [1.85, 1.8, height / 2 + 1], (0.39, 0.52, 0.62))
    for x in (xmin + 2, xmax - 2):
        for y in (-9, 9):
            cylinder([x, y, 3.3], 0.075, 3.3, metal)
            box([x, y, 6.67], [0.93, 0.115, 0.4], ink)
            for j in range(-2, 3):
                for z in (6.49, 6.85):
                    box(
                        [x + j * 0.35, y - math.copysign(0.12, y), z],
                        [0.15, 0.04, 0.135],
                        white,
                    )
    surface("football", mj.mjtTexture.mjTEXTURE_CUBE, 128, 768)
    ball = s.geom("ball/ball_collision")
    ball.material = "football"
    ball.rgba = [1, 1, 1, 1]
    m = s.compile()

    def pixels(name):
        idx = m.texture(name).id
        w, h = m.tex_width[idx], m.tex_height[idx]
        start = m.tex_adr[idx]
        return m.tex_data[start : start + int(w * h * 3)].reshape(h, w, 3)

    grass = pixels("turf")
    rng = np.random.default_rng(510)
    grass[:] = np.clip(rng.normal(231, 16, (*grass.shape[:2], 1)), 157, 255)
    # Icosahedral directions give twelve dark leather panels on a rotating white ball.
    tile = pixels("football")
    n = tile.shape[1]
    u, v = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    one = np.ones_like(u)
    dirs = np.vstack(
        [
            np.stack(vec, axis=-1)
            for vec in [
                (one, -v, -u),
                (-one, -v, u),
                (u, one, v),
                (u, -one, -v),
                (u, -v, one),
                (-u, -v, -one),
            ]
        ]
    )
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    phi = (math.sqrt(5.0) + 1) / 2
    vertices = np.array(
        [
            np.roll([0, a, b * phi], i)
            for a in [-1, 1]
            for b in [-1, 1]
            for i in range(3)
        ]
    )
    scores = np.sort(dirs @ vertices.T, axis=2)
    tile[:] = [254, 253, 243]
    tile[(scores[:, :, -1] - scores[:, :, -2]) > 0.414] = [17, 34, 57]
    tile[(scores[:, :, -1] - scores[:, :, -2]) < 0.013] = [168, 176, 184]
    m.material("robot/silver").rgba[:3] = [0.87, 0.9, 0.94]
    m.material("robot/black").rgba[:3] = [0.12, 0.15, 0.19]
    m.vis.headlight.ambient[:] = [0.42, 0.46, 0.52]
    m.vis.headlight.diffuse[:] = [0.22, 0.22, 0.21]
    m.light_pos[0] = [mid - 5, -4, 12]
    m.light_dir[0] = [0.42, 0.31, -0.85]
    m.light_diffuse[0] = [0.64, 0.61, 0.55]
    m.light_specular[0] = [0.16, 0.16, 0.16]
    m.light_active[1:] = 0
    m.vis.quality.shadowsize = 4096
    m.vis.quality.offsamples = 4
    m.vis.map.shadowclip = 1.68
    m.vis.map.znear = 0.002
    m.vis.map.zfar = 6.0
    m.vis.map.fogstart = 1.25
    m.vis.map.fogend = 3.4
    m.vis.rgba.fog[:] = [0.76, 0.86, 0.96, 1]
    m.vis.rgba.haze[:] = [0.8, 0.88, 0.95, 1]
    return m
