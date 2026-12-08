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

## Closed loop of experiment C (`arm_closedloop*`)

Regenerate with `python3 coach/render_arm_closedloop.py --seed 3` (coach repo only, needs the reference solution, MuJoCo and `ffmpeg`; about 1 min on CPU).

| File | Content |
|---|---|
| `arm_closedloop.mp4` | 1280x720, 21 s. One run of `run_arm_episode(seed 3, tau 0.02, guard on, hand_r 0.05, margin 0.025)`, recorded step by step and rendered from a free camera. 3-D overlays: the K = 5 sampled chunks of the current cycle (thick = the one that would run; blue accepted, red rejected), the keep-out cylinder the guard checks (perceived post + hand radius + margin), and the executed TCP trail coloured by authority. HUD: who drives and why (u against tau, or the guard's reasons), the injected fault, the overhead sensor image with detections, and the authority strip of the whole episode. Each takeover cycle is held for 10 frames so it can be read. |
| `arm_closedloop.gif` | The same at 560 px, 8 fps, for the README. |
| `arm_closedloop_still.png` | Cycle 9: a spike fault. The samples agree (u below tau), the guard rejects the chunk as too fast, and the operator takes over. |

The episode itself is not modified: the script wraps `ArmRobot.step`, `chunk_uncertainty` and `arm_guard` only to record what they saw. Caveats: the policy is the toy chunk sampler of `arm_bridge.py` (nominal teacher plan plus noise and injected faults), the operator executes the nominal plan, and the run comes from the reference solution, so it is an illustration, not a result.

## 2D simulation (`sim2d_*`)

Regenerate with `python3 coach/render_robot_media.py` (coach repo only, needs the reference solution).

| File | Content |
|---|---|
| `sim2d_cases.png` | Three 2D episodes: seed 2, the K samples disagree and the operator takes over; seed 5, the guard rejects a jerky (too fast) chunk; seed 7, a heading-drift fault, the operator repairs and hands back. Each panel shows the K sampled chunks, true versus perceived obstacles, and the path coloured by who had authority. |
| `sim2d_episode.gif` | Seed 2 animated, one frame per step. |

Same caveats as above: the policy is the toy VLA of `robot_lab/world.py`, the operator is a scripted planner, and these come from the reference solution, so they are illustrations, not results.
