"""Joint encoders and a calibrated overhead RGB-D camera around the Panda scene.

Trimmed from track4-sim-resources ``robots/arm.py`` (Panda only; models fetched by ``models.ensure_models``).
"""
from dataclasses import replace

import mujoco
import numpy as np

from . import transforms as tf
from .kinematics import TcpIK
from .models import ensure_models
from .rendering import make_renderer
from .scene import RobotScene, SceneSpec, tabletop_pose


class ArmRobot:
    def __init__(self, seed=None, width=320, height=240, control_hz=50, cache=None):
        if width < 16 or height < 16 or control_hz <= 0:
            raise ValueError("positive control_hz and image dimensions >=16 required")
        self.width, self.height, self.camera = width, height, "overview"
        spec = SceneSpec(tabletop_pose(.5, 0, 0, .025), tabletop_pose(.6, .2, 0, .025))
        self.scene = RobotScene(spec, ensure_models(cache))
        self.scene.home_q[0] = -1.3          # park the arm beside the overhead camera's view of the table
        self.ik = TcpIK(self.scene)
        self.substeps = max(1, round(1 / control_hz / self.scene.model.opt.timestep))
        self.dt = self.substeps * self.scene.model.opt.timestep
        self._renderer = None
        self._reset_state(seed)

    def _reset_state(self, seed):
        rng = np.random.default_rng(seed)
        pose = tabletop_pose(rng.uniform(.46, .58), rng.uniform(-.12, .12), rng.uniform(-.2, .2),
                             self.scene.spec.cube.half_size_m)
        self.scene.spec = replace(self.scene.spec, T_world_object=pose)
        self.scene.reset()

    def calibration(self):
        """Intrinsics and T_world_camera in CV convention (+z forward, +y down)."""
        s = self.scene
        cam = s.model.camera(self.camera).id
        f = self.height / (2 * np.tan(np.deg2rad(s.model.cam_fovy[cam]) / 2))
        k = np.array([[f, 0, (self.width - 1) / 2], [0, f, (self.height - 1) / 2], [0, 0, 1.]])
        return k, tf.make(s.data.cam_xmat[cam].reshape(3, 3) @ np.diag([1., -1., -1.]), s.data.cam_xpos[cam].copy())

    def observe(self):
        s = self.scene
        if self._renderer is None:
            self._renderer = make_renderer(s.model, height=self.height, width=self.width)
        r = self._renderer
        r.disable_depth_rendering()
        r.update_scene(s.data, camera=self.camera)
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(s.data, camera=self.camera)
        depth = r.render().copy()
        r.disable_depth_rendering()
        width = sum(float(s.data.joint(n).qpos[0]) for n in ("finger_joint1", "finger_joint2"))
        return {"joint_positions": s.data.qpos[s.arm_qpos_ids].copy(), "gripper_width": width, "rgb": rgb, "depth": depth}

    def step(self, action):
        """Dict with joint_positions (rad) and gripper (0 open, 1 closed). Does not render."""
        q = np.asarray(action["joint_positions"], dtype=float)
        s = self.scene
        if q.shape != s.home_q.shape or not np.isfinite(q).all():
            raise ValueError("joint_positions must be finite and match the arm")
        s.data.ctrl[s.arm_actuator_ids] = np.clip(q, s.arm_lower, s.arm_upper)
        s.data.ctrl[s.gripper_actuator_id] = s.gripper_ctrl(float(action.get("gripper", 0)))
        mujoco.mj_step(s.model, s.data, nstep=self.substeps)

    def ground_truth(self):
        """Simulator state, for scoring only: never feed it to the policy or the guard."""
        return {"object_pose": self.scene.object_pose(), "tcp_pose": self.scene.tcp_pose(), "post_xy": self.scene.post_xy()}

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
