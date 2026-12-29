"""Visual net with local waves driven by the Warp spring and ball, at the control rate."""

import numpy as np


def grid(layout):
    x, y = layout["goal"]
    w, h = layout["goal_half_width_m"], layout["goal_height_m"]
    depth = layout["net_depth_m"]
    ny, nz = round(2 * w / 0.10), round(h / 0.10)
    Y, Z = np.meshgrid(np.linspace(y - w, y + w, ny + 1), np.linspace(0.018, h, nz + 1))
    vertices = np.stack((np.full_like(Y, x + depth), Y, Z), -1)
    indices = np.arange(vertices.size // 3).reshape(Y.shape)
    a = np.r_[indices[:, :-1].ravel(), indices[:-1].ravel()]
    b = np.r_[indices[:, 1:].ravel(), indices[1:].ravel()]
    return vertices, a, b


def add_net(spec, layout, rod):
    x, y = layout["goal"]
    w, h = layout["goal_half_width_m"], layout["goal_height_m"]
    back = x + layout["net_depth_m"]
    white = (0.98, 0.99, 1.0)
    net = (0.84, 0.94, 0.99)
    for sign in (-1, 1):
        v = y + sign * w
        rod([x, v, h], [back, v, h], 0.026, white)
        rod([back, v, 0], [back, v, h], 0.023, white)
        rod([x, v, 0.019], [back, v, 0.019], 0.02, white)
        rod([back, v, 0.01], [x + 0.04, v, h * 0.46], 0.016, white)
        for z in np.linspace(0.018, h, 21)[1:-1]:
            rod([x, v, z], [back, v, z], 0.004, net)
        for xx in np.linspace(x, back, 11)[1:-1]:
            rod([xx, v, 0], [xx, v, h], 0.004, net)
    for v in np.linspace(y - w, y + w, 31)[1:-1]:
        rod([x, v, h], [back, v, h], 0.004, net)
    for xx in np.linspace(x, back, 11)[1:]:
        rod([xx, y - w, h], [xx, y + w, h], 0.004 if xx < back else 0.017, white)
    vertices, a, b = grid(layout)
    flat = vertices.reshape(-1, 3)
    for i, (u, v) in enumerate(zip(a, b)):
        strand = rod(flat[u], flat[v], 0.0045, net)
        strand.name = "cord_" + str(i)


class GoalNet:
    """Damped membrane. Only the normal stroke feeds back into the actual ball dynamics."""

    def __init__(self, model, layout):
        self.m = model
        self.index = int(model.joint("net_stroke").qposadr[0])
        self.base, self.a, self.b = grid(layout)
        self.ids = np.array(
            [model.geom("cord_" + str(i)).id for i in range(len(self.a))]
        )
        self.m.geom_sameframe[self.ids] = 0
        self.impact = self.base[0, 0, 1:].copy()
        self.reset()

    def reset(self):
        self.disp = np.zeros(self.base.shape[:2])
        self.speed = self.disp.copy()
        self.last = 0.0
        self.active = 0
        self.update_geometry()

    def step(self, qpos, ball):
        stroke = float(qpos[self.index])
        if abs(stroke) < 1.0e-5 and not self.active:
            return
        if stroke > self.last + 0.0001 and ball[0] > self.base[0, 0, 0] - 0.21:
            self.impact = ball[1:].copy()
            self.active = 110
        self.active = max(self.active - 1, 0)
        if not self.active and abs(stroke) < 0.0001:
            self.reset()
            return
        # 10 cm grid, four 5 ms substeps. Sides and top fixed, weighted free bottom edge.
        radius2 = np.sum((self.base[:, :, 1:] - self.impact) ** 2, axis=2)
        influence = np.exp(-radius2 / (2 * 0.17**2))
        u = self.disp
        v = self.speed
        for sub in range(4):
            drive = self.last + (stroke - self.last) * (sub + 1) / 4
            pad = np.pad(u, 1, mode="edge")
            lap = (
                pad[1:-1, :-2] + pad[1:-1, 2:] + pad[:-2, 1:-1] + pad[2:, 1:-1] - 4 * u
            )
            v += 0.005 * (2450 * lap - 7.2 * v - 19 * u)
            u += 0.005 * v
            u += (drive - u) * influence * 0.76
            v *= 1 - 0.65 * influence
            u[:, [0, -1]] = 0.0
            u[-1] = 0.0
            v[:, [0, -1]] = 0.0
            v[-1] = 0.0
        self.last = stroke
        self.update_geometry()

    def update_geometry(self):
        xyz = self.base.copy()
        xyz[:, :, 0] += self.disp
        xyz = xyz.reshape(-1, 3)
        a, b = xyz[self.a], xyz[self.b]
        delta = b - a
        length = np.linalg.norm(delta, axis=1)
        # Shortest rotation from cylinder z to the direction of this segment.
        q = np.stack(
            (length + delta[:, 2], -delta[:, 1], delta[:, 0], np.zeros_like(length)),
            axis=-1,
        )
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        self.m.geom_pos[self.ids] = (a + b) / 2
        self.m.geom_quat[self.ids] = q
        self.m.geom_size[self.ids, 1] = 0.5 * length + 0.001
