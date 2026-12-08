"""Render the README pictures and video of the arm scene (CPU, no GPU needed).

    python tools/render_media.py            # writes docs/media/arm_*.png, arm_lift.gif, arm_lift.mp4 (mp4 needs ffmpeg)

Everything shown is simulated (MuJoCo, Franka Panda from MuJoCo Menagerie). The episode is the scripted teacher's
lift plan, perceived from the overhead camera only; the blue keep-out post stands beside the approach path.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_lab.sim.arm import ArmRobot                                  # noqa: E402
from robot_lab.sim.perception import CATEGORIES, ColorDetector, estimate_post  # noqa: E402
from robot_lab.sim.rendering import make_renderer                      # noqa: E402
from robot_lab.sim.teacher import lift_plan, perceive_cube             # noqa: E402

OUT = ROOT / "docs" / "media"
SEED, W, H = 1, 480, 360
BOX = {1: (255, 60, 60), 2: (60, 200, 60), 3: (80, 120, 255)}


def caption(img, text):
    d = ImageDraw.Draw(img)
    d.rectangle([0, img.height - 20, img.width, img.height], fill=(0, 0, 0))
    d.text((6, img.height - 16), text, fill=(255, 255, 255))
    return img


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with ArmRobot(seed=SEED, width=W, height=H) as arm:
        s = arm.scene
        home = s.home_tcp_pose()
        cube_true = arm.ground_truth()["object_pose"][:3, 3]
        s.set_post(0.5 * (home[:2, 3] + cube_true[:2]) + [0.0, 0.07])
        obs, cal = arm.observe(), arm.calibration()
        dets = ColorDetector().predict(obs["rgb"])
        center, fail = perceive_cube(obs, cal, "pick up the red cube")
        assert fail is None, fail

        # 1) what the robot sees: overhead RGB with detections | depth
        rgb = Image.fromarray(obs["rgb"])
        d = ImageDraw.Draw(rgb)
        for det in dets:
            x, y, w, h = det["bbox"]
            d.rectangle([x, y, x + w, y + h], outline=BOX[det["category_id"]], width=2)
            d.text((x, max(0, y - 11)), CATEGORIES[det["category_id"]], fill=BOX[det["category_id"]])
        dep = obs["depth"]
        dep = ((dep.max() - dep) / (dep.max() - dep.min() + 1e-9) * 255).astype(np.uint8)
        both = Image.new("RGB", (2 * W, H))
        both.paste(caption(rgb, "overhead RGB + ColorDetector boxes (red cube, blue post)"), (0, 0))
        both.paste(caption(Image.fromarray(dep).convert("RGB"), "overhead depth (near = bright)"), (W, 0))
        both.save(OUT / "arm_overhead_detections.png", optimize=True)

        # 2) side view + video of the teacher's lift
        side = make_renderer(s.model, width=W, height=H)
        def snap(text):
            side.update_scene(s.data, camera="side")
            return caption(Image.fromarray(side.render().copy()), text)
        post = [x for x in dets if x["category_id"] == 3]
        seen = estimate_post(post[0], obs["depth"], *cal) if post else None
        snap(f"seed {SEED}: cube err {np.linalg.norm(center - cube_true) * 100:.1f} cm, "
             f"post seen r={seen[1] * 100:.1f} cm (true 3.0)" if seen else "").save(OUT / "arm_side_start.png", optimize=True)
        plan = lift_plan(home, center)
        frames, q = [], s.home_q.copy()
        for i, (T, g, seg) in enumerate(zip(plan.tcp_targets, plan.gripper, plan.segment)):
            q = arm.ik.solve(T, q).q
            arm.step({"joint_positions": q, "gripper": g})
            if i % 2 == 0:
                frames.append(snap(f"simulated | teacher plan | {seg} | t={plan.timestamps[i]:.2f}s"))
        lift = arm.ground_truth()["object_pose"][2, 3] - cube_true[2]
        frames[-1].save(OUT / "arm_side_lifted.png", optimize=True)
        side.close()
    print(f"lift {lift * 100:.1f} cm, {len(frames)} frames")

    if shutil.which("ffmpeg"):
        with tempfile.TemporaryDirectory() as tmp:
            for i, f in enumerate(frames):
                f.save(f"{tmp}/{i:04d}.png")
            mp4 = str(OUT / "arm_lift.mp4")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "25", "-i", f"{tmp}/%04d.png",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "28", mp4], check=True)
            # ~0.5 MB GIF for the README: 10 fps, 360 px wide, 64-colour palette built from the clip itself
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", mp4, "-vf",
                            "fps=10,scale=360:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];"
                            "[b][p]paletteuse=dither=bayer:bayer_scale=4", str(OUT / "arm_lift.gif")], check=True)
    else:
        print("ffmpeg not found: writing a larger GIF with Pillow and skipping arm_lift.mp4")
        small = [f.resize((W * 2 // 3, H * 2 // 3)).convert("P", palette=Image.ADAPTIVE, colors=96) for f in frames[::2]]
        small[0].save(OUT / "arm_lift.gif", save_all=True, append_images=small[1:], duration=80, loop=0, optimize=True)
    for p in sorted(OUT.glob("arm_*")):
        print(f"{p.relative_to(ROOT)}  {p.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
