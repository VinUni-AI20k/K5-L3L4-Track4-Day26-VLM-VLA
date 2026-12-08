"""Tabletop pick scene around the pinned Menagerie Franka Panda (z = 0 is the table surface).

Trimmed from track4-sim-resources ``physics_replay/scene.py`` (Panda only, no studio style). Added for Day 26:
a blue keep-out post (a real collision cylinder the arm can hit) and ``move_object`` for the hand-back test.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from . import transforms as tf
from .models import PANDA_XML, verify_models

PANDA_ARM = [f"joint{i}" for i in range(1, 8)]
PANDA_TCP_OFFSET_M = 0.1034          # finger pad centre, from the hand body origin
POST_R, POST_TOP = 0.03, 0.30        # keep-out post: radius and height (m)
POST_PARKED = np.array([2.0, 2.0])   # off the table when an episode has no post


@dataclass(frozen=True)
class CubeSpec:
    half_size_m: float = 0.025
    mass_kg: float = 0.1
    friction: tuple[float, float, float] = (1.5, 0.02, 0.0002)


@dataclass(frozen=True)
class SceneSpec:
    """World poses of the cube centre at rest and of the goal (placed cube centre)."""
    T_world_object: np.ndarray
    T_world_goal: np.ndarray
    cube: CubeSpec = field(default_factory=CubeSpec)


def tabletop_pose(x: float, y: float, yaw: float, half_size: float) -> np.ndarray:
    return tf.make(tf.rot_z(yaw), np.array([x, y, half_size]))


class RobotScene:
    """A compiled MuJoCo model plus the indices a controller needs."""

    def __init__(self, spec: SceneSpec, cache: Path, verify: bool = True):
        cache = Path(cache)
        if verify:
            verify_models(cache)
        self.robot = "panda"
        self.spec = spec
        model_spec, home = self._robot_spec(cache)
        self._add_world(model_spec, spec)
        self.model = model_spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.arm_joint_ids = [m.joint(n).id for n in PANDA_ARM]
        self.arm_qpos_ids = np.array([m.jnt_qposadr[j] for j in self.arm_joint_ids])
        self.arm_dof_ids = np.array([m.jnt_dofadr[j] for j in self.arm_joint_ids])
        self.arm_lower = m.jnt_range[self.arm_joint_ids, 0].copy()
        self.arm_upper = m.jnt_range[self.arm_joint_ids, 1].copy()
        actuated = {int(m.actuator_trnid[a, 0]): a for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
        self.arm_actuator_ids = np.array([actuated[j] for j in self.arm_joint_ids])
        self.gripper_actuator_id = next(a for a in range(m.nu) if a not in set(self.arm_actuator_ids))
        self.tcp_site_id = m.site("tcp").id
        self.object_body_id = m.body("object").id
        self.object_qpos_adr = m.jnt_qposadr[m.joint("object_free").id]
        self.floor_geom_id = m.geom("floor").id
        self.post_geom_id = m.geom("post").id
        self.home_q = home
        robot_bodies = {b for b in range(1, m.nbody) if b != self.object_body_id and m.body_rootid[b] != self.object_body_id}
        self.robot_geom = np.isin(m.geom_bodyid, list(robot_bodies))
        self.set_post(None)

    @staticmethod
    def _robot_spec(cache: Path):
        spec = mujoco.MjSpec.from_file(str(cache / PANDA_XML))
        spec.body("hand").add_site(name="tcp", pos=[0, 0, PANDA_TCP_OFFSET_M], size=[0.004], group=5)
        for body in spec.bodies:      # real arm controllers compensate gravity
            if body.name not in ("", "world"):
                body.gravcomp = 1.0
        src = mujoco.MjSpec.from_file(str(cache / PANDA_XML)).compile()
        key_qpos = np.array(src.key_qpos[src.key("home").id])
        home = np.array([key_qpos[src.jnt_qposadr[src.joint(n).id]] for n in PANDA_ARM])
        spec.delete(spec.key("home"))  # qpos layout changes once the cube is added
        return spec, home

    @staticmethod
    def _add_world(model_spec: mujoco.MjSpec, spec: SceneSpec) -> None:
        model_spec.option.impratio = 10
        model_spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        model_spec.visual.global_.offwidth = 1280
        model_spec.visual.global_.offheight = 960
        w = model_spec.worldbody
        w.add_light(pos=[0.5, -0.5, 2.5], dir=[0, 0.2, -1], diffuse=[0.8, 0.8, 0.8], castshadow=True)
        w.add_light(pos=[-1, 1, 2], dir=[0.5, -0.5, -1], diffuse=[0.3, 0.3, 0.3], castshadow=False)
        w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.05],
                   rgba=[0.82, 0.8, 0.76, 1], friction=[1.0, 0.005, 0.0001])
        w.add_geom(name="post", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[POST_R, POST_TOP / 2, 0],
                   pos=[*POST_PARKED, POST_TOP / 2], rgba=[0.1, 0.1, 0.75, 1])
        cube, pose = spec.cube, np.asarray(spec.T_world_object)
        body = w.add_body(name="object", pos=pose[:3, 3], quat=tf.matrix_to_quat_wxyz(pose[:3, :3]))
        body.add_freejoint(name="object_free")
        body.add_geom(name="object_geom", type=mujoco.mjtGeom.mjGEOM_BOX, size=[cube.half_size_m] * 3,
                      mass=cube.mass_kg, friction=list(cube.friction), condim=4, rgba=[0.85, 0.2, 0.15, 1])
        w.add_camera(name="overview", pos=[0.52, 0, 1.05], quat=[1, 0, 0, 0], fovy=40)   # the sensor camera
        eye, focus = np.array([1.25, -0.95, 0.75]), np.array([0.4, -0.15, 0.12])           # for videos only
        fwd = (focus - eye) / np.linalg.norm(focus - eye)
        right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
        w.add_camera(name="side", pos=eye, fovy=45,
                     quat=tf.matrix_to_quat_wxyz(np.column_stack([right, np.cross(right, fwd), -fwd])))

    # --- state --------------------------------------------------------
    def set_post(self, xy) -> None:
        """Place the keep-out post at table position ``xy`` (``None`` parks it off the table)."""
        xy = POST_PARKED if xy is None else np.asarray(xy, float)
        self.model.geom_pos[self.post_geom_id] = [xy[0], xy[1], POST_TOP / 2]
        mujoco.mj_forward(self.model, self.data)

    def post_xy(self) -> np.ndarray:
        return self.model.geom_pos[self.post_geom_id, :2].copy()

    def reset(self, settle_s: float = 0.3) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_qpos_ids] = self.home_q
        self._write_object(np.asarray(self.spec.T_world_object))
        self.data.ctrl[self.arm_actuator_ids] = self.home_q
        self.data.ctrl[self.gripper_actuator_id] = self.gripper_ctrl(0.0)
        mujoco.mj_forward(self.model, self.data)
        for _ in range(int(round(settle_s / self.model.opt.timestep))):
            mujoco.mj_step(self.model, self.data)

    def _write_object(self, pose: np.ndarray) -> None:
        adr = self.object_qpos_adr
        self.data.qpos[adr:adr + 3] = pose[:3, 3]
        self.data.qpos[adr + 3:adr + 7] = tf.matrix_to_quat_wxyz(pose[:3, :3])
        self.data.qvel[self.model.jnt_dofadr[self.model.joint("object_free").id]:][:6] = 0

    def move_object(self, dxy) -> None:
        """Teleport the resting cube by ``dxy`` in the table plane (someone moved it during a takeover)."""
        pose = self.object_pose()
        pose[:2, 3] += np.asarray(dxy, float)
        self._write_object(pose)
        mujoco.mj_forward(self.model, self.data)

    def gripper_ctrl(self, closed: float) -> float:
        """0 open, 1 closed -> Panda actuator range (255 = fully open)."""
        return 255.0 * (1.0 - float(np.clip(closed, 0.0, 1.0)))

    def tcp_pose(self, data: mujoco.MjData | None = None) -> np.ndarray:
        d = self.data if data is None else data
        return tf.make(d.site_xmat[self.tcp_site_id].reshape(3, 3).copy(), d.site_xpos[self.tcp_site_id].copy())

    def home_tcp_pose(self) -> np.ndarray:
        d = mujoco.MjData(self.model)
        d.qpos[self.arm_qpos_ids] = self.home_q
        mujoco.mj_kinematics(self.model, d)
        return self.tcp_pose(d)

    def object_pose(self) -> np.ndarray:
        return tf.make(self.data.xmat[self.object_body_id].reshape(3, 3).copy(), self.data.xpos[self.object_body_id].copy())

    def robot_post_contacts(self) -> int:
        """Physical contacts between any robot geom and the post."""
        n = 0
        for c in self.data.contact[:self.data.ncon]:
            pair = (c.geom1, c.geom2)
            if self.post_geom_id in pair and any(self.robot_geom[g] for g in pair if g != self.post_geom_id):
                n += 1
        return n
