"""Record the current MJLab rollout at 25 fps with a tracking camera."""

import imageio.v2 as imageio
import mujoco as mj
from mjlab.viewer.model_sync import (
    VIEWER_MODEL_FIELDS,
    disable_model_sameframe_shortcuts,
    sync_model_fields,
)

from g1_soccer.visualization.arena import build_arena
from g1_soccer.visualization.frame_state import FrameState
from g1_soccer.visualization.goal_net import GoalNet


class Recorder:
    def __init__(self, env, layout, path):
        self.model = build_arena(env, layout)
        disable_model_sameframe_shortcuts(self.model)
        self.model.vis.global_.offwidth = 800
        self.model.vis.global_.offheight = 450
        self.data = mj.MjData(self.model)
        self.state = FrameState(env, self.data)
        self.net = GoalNet(self.model, layout)
        self.camera = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(self.model, self.camera)
        self.camera.azimuth = 53
        self.camera.elevation = -16
        self.camera.distance = 3.8
        self.options = mj.MjvOption()
        self.options.geomgroup[:] = env.cfg.viewer.geom_group
        self.renderer = mj.Renderer(self.model, height=450, width=800)
        self.writer = imageio.get_writer(
            str(path), fps=25, codec="libx264", macro_block_size=1
        )

    def step(self, course, t):
        self.state.read(True, None)
        self.state.render()
        self.net.step(self.data.qpos, self.state.ball)
        if t % 2:
            return
        sim = course.env.sim
        sync_model_fields(
            self.model, sim.model, sim.expanded_fields & VIEWER_MODEL_FIELDS, 0
        )
        mj.mj_forward(self.model, self.data)
        self.camera.lookat[:] = [*self.state.robot[:2], 0.74]
        self.renderer.update_scene(
            self.data, camera=self.camera, scene_option=self.options
        )
        self.writer.append_data(self.renderer.render())

    def close(self):
        self.writer.close()
        self.renderer.close()
