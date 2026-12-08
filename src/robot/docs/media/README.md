# Media: what these files show

Regenerate with `python tools/render_media.py` (CPU, about 10 s; the first run fetches the pinned Menagerie Panda).
The GIF and MP4 need `ffmpeg`. Without it, a larger Pillow GIF is written and the MP4 is skipped.

| File | Content |
|---|---|
| `arm_overhead_detections.png` | Overhead sensor camera (`overview`, 480x360). Left: RGB with `ColorDetector` boxes (red cube, blue post). Right: depth. |
| `arm_side_start.png` | Side view (`side` camera, used only for video) at t = 0. The caption gives the cube error from perception and the post radius seen from depth versus the true 3.0 cm. |
| `arm_side_lifted.png` | The same view at the end, with the cube held about 15.8 cm above the table. |
| `arm_lift.gif` / `arm_lift.mp4` | The whole 6 s episode. The caption shows the plan segment and the time. |

Seed 1. The post is placed beside the approach path, which is how experiment C places it.

## What this is and is not

- **Simulated.** MuJoCo 3.16, Franka Panda from MuJoCo Menagerie, rendered offscreen.
- **The motion is the scripted teacher plan** (`robot_lab/sim/teacher.py`), from a perceived cube centre. It is not a learned VLA policy, and it is not the guarded closed loop of experiments C/C2. Takeover labels do not appear here.
- **Perception is colour thresholding plus depth** (`robot_lab/sim/perception.py`), not a learned detector.
- **The post radius seen from depth is biased upward**: 4.2 cm here versus the true 3.0 cm, because the cylinder's side is visible in perspective. The keep-out margin in experiment B exists for errors like this.
