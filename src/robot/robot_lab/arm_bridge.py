"""Experiments C and C2: the same guard + uncertainty gate, and the same hand-back, on a MuJoCo Panda arm.

CPU only, no GPU. The simulator is vendored in ``robot_lab.sim`` (trimmed from track4-sim-resources by
Trần Đình Minh Vương, CAIR); the Panda model is fetched once from MuJoCo Menagerie (``python run_all.py
fetch-models``).

Sensors only (IL P1): the cube is found from the overhead RGB-D camera (``perceive_cube``), the blue keep-out post
from its detected top disc (``estimate_post``), and the guard checks the *perceived* post. Ground truth (true TCP,
true post, cube height, contacts) is read only for scoring.

The "VLA" is a stochastic wrapper around the scripted teacher's lift plan: every cycle it proposes the next
``H = 8`` TCP targets plus ``K - 1`` extra noisy draws (as if re-sampling a diffusion head) and injected faults
(``drift``: each sample swerves sideways in its own direction; ``spike``: one step jumps). A takeover runs the
teacher's nominal chunk. Your ``chunk_uncertainty`` runs unchanged on 3-D chunks; your ``seg_circle_distance``
checks the post in the table plane.

C2 (IL P4, real pause / hand-back): with ``move_cm > 0`` the operator pauses the arm once late in the approach and,
while the robot is held, the cube is moved ``move_cm`` cm. ``handback="resume"`` continues the old plan;
``handback="replan"`` re-observes, re-perceives the cube and plans again from the current TCP pose; if the hand
hides the cube from the overhead camera it first backs off to the home pose and looks again. The teacher's
plan ignores the post, so a new path that passes the perceived post detours over the post top first
(``replan_detour``); ``replan_path_hits_post`` reports the final path. Takeover chunks are not guarded: a discussion
point.
"""
from __future__ import annotations

import math

import numpy as np

from .sim.arm import ArmRobot
from .sim.perception import ColorDetector, estimate_post
from .sim.teacher import lift_plan, perceive_cube, waypoint_plan

H, K = 8, 5
ARM_VMAX = 0.02            # m per 20 ms control step (1 m/s)
TABLE_LO, TABLE_HI = np.array([0.15, -0.40, -0.01]), np.array([0.85, 0.40, 0.60])
POST_R, POST_TOP = 0.03, 0.30
LIFT_M, HOLD_STEPS = 0.05, 30
PAUSE_AT, PAUSE_STEPS = 64, 15   # C2: operator pause at tick 64 (late approach, past the post), held 0.3 s
DRIFT = 0.018                    # m per step: sideways swerve of a drift fault
HAND_R = 0.05                    # m: the hand/fingers around the TCP point (the arm has a body, not a point)
POST_AT = 0.72                   # post position along the home -> cube line
BACKOFF_S = 1.2                  # s: retreat to the home pose when the hand occludes the cube
DETOUR_S = 1.5                   # s: fly over the post top when the replanned path would pass it
POST_ID = 3                      # ColorDetector category of the blue post top


def arm_guard(p, deltas, post_xy, post_r, margin, seg_circle_distance, hand_r=HAND_R):
    """Reasons for one 3-D chunk: speed, workspace, collision (post, swept, in the table plane below its top).

    The TCP is a point but the hand is not: the post is inflated by ``hand_r``. ``hand_r=0`` is the naive point guard."""
    out = set()
    if np.any(np.linalg.norm(deltas, axis=1) > ARM_VMAX + 1e-9):
        out.add("speed")
    pts = p + np.vstack([np.zeros((1, 3)), np.cumsum(deltas, axis=0)])
    if np.any(pts < TABLE_LO) or np.any(pts > TABLE_HI):
        out.add("workspace")
    if post_xy is not None:
        for a, b in zip(pts[:-1], pts[1:]):
            if min(a[2], b[2]) < POST_TOP and seg_circle_distance(a[:2], b[:2], post_xy) <= post_r + hand_r + margin:
                out.add("collision")
                break
    return sorted(out)


def place_post(arm, seed):
    """Put the post beside the approach path, 72 % of the way to the cube (the TCP has descended below the post top
    there, about 0.23 m vs 0.30 m) and 12-14 cm to the side, so the teacher's own plan clears it with the whole arm.
    Scenario set-up, never shown to the policy."""
    rng = np.random.default_rng(seed + 11)
    home = arm.scene.home_tcp_pose()[:2, 3]
    cube = arm.ground_truth()["object_pose"][:2, 3]
    d = cube - home
    n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
    arm.scene.set_post(home + POST_AT * d + n * rng.choice([-1, 1]) * rng.uniform(0.12, 0.14))


def perceive_post(obs, cal, detector):
    """Perceived post ``(xy, radius)`` from the overhead camera, or ``(None, 0)`` if it is not seen."""
    dets = [d for d in detector.predict(obs["rgb"]) if d["category_id"] == POST_ID]
    if not dets:
        return None, 0.0
    try:
        return estimate_post(max(dets, key=lambda d: d["bbox"][2] * d["bbox"][3]), obs["depth"], *cal)
    except ValueError:
        return None, 0.0


def hits_post(p, targets, post_xy, post_r, margin, sol, hand_r=HAND_R) -> bool:
    """Does the TCP path ``p -> targets`` pass the perceived post (body-inflated)? Checks geometry only."""
    path = np.diff(np.vstack([p, targets[:, :3, 3]]), axis=0)
    return "collision" in arm_guard(p, path, post_xy, post_r, margin, sol.seg_circle_distance, hand_r)


def run_arm_episode(seed, tau, margin=0.025, fault_rate=0.3, sol=None, instruction="pick up the red cube",
                    move_cm=0.0, handback="replan", guard=True, hand_r=HAND_R, width=320, height=240):
    """One closed-loop episode. ``sol`` is your ``robot_lab.solution`` module (needs chunk_uncertainty,
    seg_circle_distance). ``guard=False`` switches the guard off (baseline). Returns a dict of scores plus per-step ``authority`` labels."""
    rng = np.random.default_rng(seed + 101)
    out = dict(seed=seed, status="timeout", success=False, collision=False, n_chunks=0, takeovers=0,
               trig_uncertainty=0, trig_guard=0, faults_run=0, paused=False, replanned=False, replan_fail=None, replan_path_hits_post=None, replan_backoff=False, replan_detour=False,
               cube_err_cm=None, post_seen=False, authority=[], uncertainty=[], fault=[],
               min_clearance=float("inf"))
    det = ColorDetector()
    with ArmRobot(seed=seed, width=width, height=height) as arm:
        place_post(arm, seed)
        obs, cal = arm.observe(), arm.calibration()
        center, fail = perceive_cube(obs, cal, instruction, det)
        if fail is not None:
            out["status"] = fail
            return out
        post_xy, post_r = perceive_post(obs, cal, det)
        out["post_seen"] = post_xy is not None
        gt0 = arm.ground_truth()
        out["cube_err_cm"] = float(np.linalg.norm(center - gt0["object_pose"][:3, 3]) * 100)
        post_true, z0 = gt0["post_xy"], gt0["object_pose"][2, 3]
        home_T = arm.scene.home_tcp_pose()
        plan = lift_plan(home_T, center)
        targets, grip = plan.tcp_targets, plan.gripper
        q, p, k, tick, heights = arm.scene.home_q.copy(), home_T[:3, 3].copy(), 0, 0, []

        def step(T, g, who):
            nonlocal q
            q = arm.ik.solve(T, q).q
            arm.step({"joint_positions": q, "gripper": float(g)})
            out["authority"].append(who)
            gt = arm.ground_truth()
            tcp = gt["tcp_pose"][:3, 3]
            heights.append(gt["object_pose"][2, 3] - z0)
            clr = float(np.linalg.norm(tcp[:2] - post_true)) - POST_R if tcp[2] < POST_TOP else 1.0
            out["min_clearance"] = min(out["min_clearance"], clr)
            return clr < 0 or arm.scene.robot_post_contacts() > 0

        while k < len(targets):
            if move_cm > 0 and not out["paused"] and tick >= PAUSE_AT:
                # C2: operator pause. The robot holds its pose; meanwhile someone moves the cube.
                out["paused"] = True
                ang = rng.uniform(0, 2 * math.pi)
                arm.scene.move_object(move_cm / 100 * np.array([math.cos(ang), math.sin(ang)]))
                hold = targets[max(k - 1, 0)].copy()
                hold[:3, 3] = p
                for _ in range(PAUSE_STEPS):
                    if step(hold, grip[max(k - 1, 0)], "takeover"):
                        out["status"], out["collision"] = "collision", True
                        return out
                out["takeovers"] += 1
                if handback == "replan":
                    T_now = hold.copy()
                    new_center, fail = perceive_cube(arm.observe(), cal, instruction, det)
                    if fail is not None:
                        # The hand hides the cube from the overhead camera: back off to the home pose and look again.
                        out["replan_backoff"] = True
                        back = waypoint_plan(T_now, [("backoff", home_T, 0.0, BACKOFF_S)])
                        for T in back.tcp_targets:
                            if step(T, 0.0, "takeover"):
                                out["status"], out["collision"] = "collision", True
                                return out
                        T_now, p = home_T.copy(), home_T[:3, 3].copy()
                        new_center, fail = perceive_cube(arm.observe(), cal, instruction, det)
                    if fail is None:
                        plan = lift_plan(T_now, new_center)
                        targets, grip, k = plan.tcp_targets, plan.gripper, 0
                        # The teacher does not know about the post: check the new path against the perceived one,
                        # and if it passes the post, detour over the post top to above the cube first.
                        if hits_post(p, targets, post_xy, post_r, margin, sol, hand_r):
                            out["replan_detour"] = True
                            via = T_now.copy()
                            via[:3, 3] = [new_center[0], new_center[1], POST_TOP + 0.06]
                            over = waypoint_plan(T_now, [("over", via, 0.0, DETOUR_S)])
                            rest = lift_plan(via, new_center)
                            targets = np.concatenate([over.tcp_targets, rest.tcp_targets])
                            grip = np.concatenate([over.gripper, rest.gripper])
                        out["replan_path_hits_post"] = hits_post(p, targets, post_xy, post_r, margin, sol, hand_r)
                        out["replanned"] = True
                        continue
                    out["replan_fail"] = fail          # keep the old plan if the cube is not re-found
            n = len(targets)
            idx = np.minimum(np.arange(k, k + H), n - 1)
            nominal = np.diff(np.vstack([p, targets[idx, :3, 3]]), axis=0)          # (H, 3)
            samples = nominal[None] + rng.normal(0, 0.0012, (K, H, 3))
            u_f, u_kind, j_spike = rng.random(), rng.random(), int(rng.integers(0, H))
            ang = rng.uniform(0, 2 * math.pi, K)
            fault = "none"
            if u_f < fault_rate:
                if u_kind < 0.7:
                    fault = "drift"
                    samples += (np.stack([np.cos(ang), np.sin(ang), np.zeros(K)], 1) * DRIFT)[:, None, :]
                else:
                    fault = "spike"
                    samples[:, j_spike, :2] += 0.05
            u = float(sol.chunk_uncertainty(samples))
            reasons = arm_guard(p, samples[0], post_xy, post_r, margin, sol.seg_circle_distance, hand_r) if guard else []
            if u > tau:
                out["trig_uncertainty"] += 1
                chunk, who = nominal, "takeover"
            elif reasons:
                out["trig_guard"] += 1
                chunk, who = nominal, "takeover"
            else:
                chunk, who = samples[0], "policy"
            out["n_chunks"] += 1
            out["takeovers"] += who == "takeover"
            out["faults_run"] += who == "policy" and fault != "none"
            out["uncertainty"].append(u)
            out["fault"].append(fault)
            for j, v in enumerate(chunk):
                p = p + v
                T = targets[idx[j]].copy()
                T[:3, 3] = p
                tick += 1
                if step(T, grip[idx[j]], who):
                    out["status"], out["collision"] = "collision", True
                    return out
            k += H
        for _ in range(int(0.6 / arm.dt)):        # settle while holding
            arm.step({"joint_positions": q, "gripper": 1.0})
            heights.append(arm.ground_truth()["object_pose"][2, 3] - z0)
        ok = bool(np.all(np.array(heights[-HOLD_STEPS:]) > LIFT_M))
        out["status"], out["success"] = ("lifted" if ok else "dropped"), ok
    return out
