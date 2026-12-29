"""Accumulate shot and support contacts after each MuJoCo Warp physics step."""

import mujoco
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5


@wp.kernel
def _collect(
    tags: wp.array[int],
    count: wp.array[int],
    geoms: wp.array[wp.vec2i],
    worlds: wp.array[int],
    distance: wp.array[float],
    cone: int,
    frame: wp.array[wp.mat33],
    friction: wp.array[vec5],
    dimension: wp.array[int],
    address: wp.array2d[int],
    adhesion: wp.array[float],
    forces: wp.array2d[float],
    njmax: int,
    loads: wp.array2d[float],
    touches: wp.array2d[int],
    invalid: wp.array2d[int],
):
    i = wp.tid()
    if i >= count[0]:
        return
    g = geoms[i]
    if g[0] < 0 or g[1] < 0:
        return
    a = tags[g[0]]
    b = tags[g[1]]
    if a != 1 and b != 1 and a != 5 and b != 5:
        return
    other = b if a == 1 or a == 5 else a
    if other < 2 or other > 4:
        return
    world = worlds[i]
    wrench = contact_force_fn(
        cone,
        frame,
        friction,
        dimension,
        address,
        adhesion,
        forces,
        njmax,
        count,
        world,
        i,
        False,
    )
    normal = wp.abs(wrench[0])
    if normal <= 0.001 and distance[i] > 0.0:
        return
    ground = a == 1 or b == 1
    if other == 4:
        wp.atomic_max(invalid, world, 0 if ground else 1, 1)
    elif ground:
        wp.atomic_add(loads, world, other - 2, normal)
    else:
        wp.atomic_max(touches, world, other - 2, 1)


@wp.kernel
def _fold(
    loads: wp.array2d[float],
    touches: wp.array2d[int],
    min_load: float,
    any_touch: wp.array2d[int],
    supported_touch: wp.array2d[int],
    both_supported: wp.array[int],
):
    world = wp.tid()
    left = loads[world, 0] >= min_load
    right = loads[world, 1] >= min_load
    if not (left and right):
        both_supported[world] = 0
    for foot in range(2):
        if touches[world, foot] != 0:
            any_touch[world, foot] = 1
    if right and not left and touches[world, 0] != 0:
        supported_touch[world, 0] = 1
    if left and not right and touches[world, 1] != 0:
        supported_touch[world, 1] = 1


class ShotContacts:
    def __init__(self, sim, num_envs, device, min_load):
        model = sim.mj_model
        tags = []
        for i in range(model.ngeom):
            geom = model.geom(i)
            body = model.body(geom.bodyid.item()).name
            name = geom.name.rsplit("/", 1)[-1]
            if geom.type.item() == mujoco.mjtGeom.mjGEOM_PLANE:
                tag = 1
            elif name == "ball_collision":
                tag = 5
            elif body.startswith("robot/"):
                tag = 4
                if name.endswith("_collision"):
                    if name.startswith("left_foot"):
                        tag = 2
                    elif name.startswith("right_foot"):
                        tag = 3
            else:
                tag = 0
            tags.append(tag)
        if any(tag not in tags for tag in (1, 2, 3, 4, 5)):
            raise ValueError("Missing shot contact geometry")
        self.tags = wp.array(tags, dtype=int, device=device)
        self.sim = sim
        self.num_envs = num_envs
        self.min_load = min_load
        shape = (num_envs, 2)
        self.loads = wp.zeros(shape, dtype=float, device=device)
        self.touches = wp.zeros(shape, dtype=int, device=device)
        self.invalid = torch.zeros(shape, dtype=torch.int32, device=device)
        self.any_touch = torch.zeros_like(self.invalid)
        self.supported_touch = torch.zeros_like(self.invalid)
        self.both_supported = torch.ones(num_envs, dtype=torch.int32, device=device)
        self._invalid = wp.from_torch(self.invalid)
        self._any_touch = wp.from_torch(self.any_touch)
        self._supported_touch = wp.from_torch(self.supported_touch)
        self._both_supported = wp.from_torch(self.both_supported)

    def reset_step(self):
        self.invalid.zero_()
        self.any_touch.zero_()
        self.supported_touch.zero_()
        self.both_supported.fill_(1)

    def record_substep(self):
        data = self.sim.wp_data
        contact = data.contact
        self.loads.zero_()
        self.touches.zero_()
        wp.launch(
            _collect,
            dim=contact.geom.shape[0],
            device=self.tags.device,
            inputs=[
                self.tags,
                data.nacon,
                contact.geom,
                contact.worldid,
                contact.dist,
                self.sim.wp_model.opt.cone,
                contact.frame,
                contact.friction,
                contact.dim,
                contact.efc_address,
                contact.adhesion,
                data.efc.force,
                data.njmax,
                self.loads,
                self.touches,
                self._invalid,
            ],
        )
        wp.launch(
            _fold,
            dim=self.num_envs,
            device=self.tags.device,
            inputs=[
                self.loads,
                self.touches,
                self.min_load,
                self._any_touch,
                self._supported_touch,
                self._both_supported,
            ],
        )
