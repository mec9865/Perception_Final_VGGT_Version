# CLAUDE.md

This is the NYU visual navigation challenge starter kit (ROB-UY 3203 / ROB-GY 6203). An agent
drives a robot through a maze from camera frames and checks in at the goal. The current main
line of work is the **floor agent** (`source/floor_agent.py`): a metric map and tracker built
from the checkerboard floor and walls, with the VGGT agent (`source/vggt_agent.py`) kept for goal
placement and docking. The design is in [ARCHITECTURE.md](ARCHITECTURE.md); read it before
changing anything under `source/floor_*`, `grid_map.py` or `source/vggt_*`.

## Environment

- Windows 11, Python 3.12 in `.venv`, managed by uv. Laptop RTX 4070 (8 GB) with CUDA.
- Run everything with `uv run ...` or `.venv/Scripts/python.exe`.
- **Always sync with `--inexact`**: `uv sync --group vggt --inexact`. The venv contains
  packages installed by hand for `salad.py` / `my_agent_02.py` (pytorch_lightning,
  pytorch_metric_learning, timm, ...) that are not in `pyproject.toml`. A plain `uv sync`
  removes them.
- The `vggt` dependency group installs CUDA torch (cu128 index), VGGT pinned to a git commit,
  and the simulator. `override-dependencies` in `pyproject.toml` neutralises VGGT's `numpy<2`
  pin and its `opencv-python` dependency (the kit uses `opencv-python-headless`).
- Downloaded on first use and cached: VGGT-1B weights (5 GB, `~/.cache/huggingface`), SALAD
  and DINOv2 via torch.hub (`~/.cache/torch/hub`), and the simulator texture pack.
- `.env` holds `VIS_NAV_API_KEY` and `VIS_NAV_CHALLENGE`. Never print, commit or send it.

## Commands

```bash
uv run source/evaluate.py --seeds 7,8,9 --size 41 --agent floor   # headless, scored with truth
uv run source/evaluate.py --seeds 7 --size 41 --agent floor --verbose  # decisions + true pose
uv run source/evaluate.py --seeds 7 --size 41 --agent floor --capture-every 1  # final-like data
uv run source/evaluate.py --seeds 7,8,9 --size 41 --agent floor --motion-seed 4 --drop-every 15  # noise, lost steps
uv run source/floor_agent.py --local 7 --size 41           # same agent with the viewer window
uv run source/floor_agent.py --challenge <id> --yes --no-browser --max-steps 4000  # server attempt (ask first)
uv run source/vggt_check.py --seed 7 --size 41 --pairs 60  # VGGT accuracy on known poses
uv run pytest -q                                            # tests (VGGT tests skip without torch)
uv run ruff check . && uv run ruff format --check .         # what CI runs
```

- Fix formatting only in files you wrote, by name. Never `ruff format source/` or `.`: the
  user's `baseline_agent.py`, `my_agent.py`, `my_agent_02.py` and `salad.py` keep their own
  style (and `my_agent.py` does not parse).
- Practice challenges (unlimited attempts, not graded): `d86a8f47a756` (Small 21x21),
  `7334034f4eb3` (midterm 31x31, 16 061 frames), `fa948e96c322` (Large 41x41, 27 093 frames,
  like the final) and `70594c50463a` (ExtraLarge 51x51, 5 trajectories); `515b23a3c14a` is
  the development challenge. Pass `--challenge <id>` instead of editing `.env`. Commit
  `cf1af1a` scored 10/10 on all five, three attempts each (ARCHITECTURE.md, Evaluation).
- Report material for an attempt: run with `--record-frames <Attempt>/run`, saving the output
  as `<Attempt>/terminal.log`, then `uv run source/practice_report.py <Attempt> --challenge
  <id> --title <Map> --clip`. The website's attempt page needs a signed-in browser; screenshot
  it with a separate Chrome profile the user signs in to (never their own profile).

- `--local SEED` runs on the in-process simulator. It costs no attempt and needs no network
  after the first downloads. `--size N` (odd) makes local mazes N x N; the default is 31.
- **A run without `--local` spends a real graded attempt on the course server.** Never start
  one without the user explicitly asking for it.
- Local exploration data is recorded once into `data/local-<seed>[-NxN]/`. The map caches go
  in `cache/local-<seed>[-NxN]/` (`cache/<challenge>/` for a challenge): SALAD descriptors
  and VGGT edges (bump `CACHE_VERSION` in `vggt_map.py`), and `floor_nav_v<N>.npz` with the
  tracked exploration poses, lattice map and floor mosaic (bump `CACHE_VERSION` in
  `floor_nav.py` after changing `floor_map.py` tracking or `grid_map.py` map building).
  Tracking costs about 30-70 ms per exploration frame (27k frames: 15-30 minutes).
  `--capture-every N` records local data with a frame every N ticks
  (`data/local-<seed>-NxN-everyN/`); challenge datasets use 1 or 3, local recordings 5.
- `runs/<maze>.png` is the top-down plot `evaluate.py` writes after each run.

## Code map

| file | role |
|---|---|
| `source/floor_map.py` | model-free tracker: `wall_heading`, `floor_view`, `Mosaic`, `floor_agreement`, `wall_phase`, `tile_phase`, `motion_prior`, `_wall_evidence`, `step` (histogram filter), `estimate_frame_ticks`, `floor_fits` |
| `source/grid_map.py` | `GridMap` on the 0.2 m lattice from tracked scans; A* in ticks + string pulling (`CLEARANCE`) |
| `source/floor_nav.py` | `FloorNav.build`: track every trajectory, build the lattice map and mosaic, cache; `locate_goal`: goal candidates from the target views' floor, walls and look (wall textures seen from there) |
| `source/floor_agent.py` | `FloorAgent(VGGTAgent)`: goal into the spawn frame (VGGT anchors, `_refine_goal`), plan, corners as arc chords, live tracking, dock; VGGT map without edges (`MAP_EDGES`) |
| `source/vggt_geometry.py` | VGGT wrapper and `reduce()`: planar poses re-solved with the true intrinsics (`refine_pose`), metric scale, floor-boundary `wall_distance`, overlap; SE(2) helpers |
| `source/vggt_map.py` | `TopoMap`: nodes, VGGT odometry and shortcut edges, `line_of_sight`, tick-cost Dijkstra `plan()`; SALAD `Retriever` |
| `source/vggt_agent.py` | `VGGTAgent`: goal placement in `setup`, then localise / plan / drive / dock in `act` |
| `source/evaluate.py` | headless local runs with ground-truth scoring |
| `source/practice_report.py` | one recorded challenge attempt (`--record-frames`) to report material: server record, scorecard, trajectory, events, maps, clip |
| `source/maze_truth.py` | wall geometry and plots from the simulator's grid (evaluation only, never the agent) |
| `source/cli.py` | shared flags, `.env`, `--size` (`set_maze_size`), data recording, cache dirs |
| `source/baseline_agent.py`, `vlad.py`, `keyboard_agent.py`, `my_agent.py` | course-provided; `baseline_agent.py` and `my_agent.py` have the user's uncommitted edits |
| `source/my_agent_02.py`, `salad.py` | the user's earlier SALAD + SIFT experiments |

## Conventions and gotchas

- **Planar frames.** `(x forward, y left, yaw counter-clockwise)` in metres and radians.
  `se2_between(a, b)` is b in a's frame. The simulator's `LEFT` increases yaw.
- **VGGT frames.** Extrinsics are camera-from-world in OpenCV axes (x right, y down,
  z forward), with world = the first image of the call. Poses are relative to frame 0 of
  each call.
- **Ticks are the cost unit everywhere.** 0.03 m per forward tick and 0.06 rad per turn tick
  (`LINEAR_PER_TICK`, `ANGULAR_PER_TICK`). SPL counts turns, so planning in metres alone
  is wrong.
- **Maze geometry.** `#` grid cells are wall joints at `(col, row) * 0.2 m` with thin walls
  between adjacent joints. Corridors are 0.4 m wide; rooms also put walls off the 0.4 m
  lines. The robot keeps about **0.12 m** from walls at its sides and 0.15 m ahead (measured
  on exploration truth; the old "0.06 m" was wrong). Grazing a corner spins it up to 0.85 rad
  and shoves it sideways.
- **Spawn frame.** Every exploration trajectory and every live run starts at the spawn, a
  free cell centre, so the floor agent's map frame is the spawn frame: floor square edges
  at multiples of 0.2 m, wall lines at 0.2 + 0.4k.
- **The floor is a checkerboard of 1 m squares**, not random tiles. It cannot localise
  globally, inside a square it fits any motion and any heading, and turned 90 degrees about
  a square's centre it is itself. After a collision spin the walls seen in the last frames
  (`_recent_wall_fit`) pick the heading.
- **Check tracking on truth after any tracker change**: all trajectories of local mazes
  7, 8 and 9 (5-tick) and `local-7-41x41-every1` (1-tick, the challenges' format). Fixes
  for one maze have repeatedly broken another.
- **Sanity-check challenge maps without truth**: each trajectory's tracked span must fit
  the maze, and tracks should look like clean lattice corridors. A heading flip (90 or 180
  degrees) gives clean corridors that run out of the maze; plot them (`FloorNav.poses`).
- Run challenge attempts with `PYTHONIOENCODING=utf-8` when redirecting output: the SDK's
  result box crashes on the Windows code page otherwise (after scoring).
- **Frame spacing differs per dataset** (5 ticks local, 3 dev, 1 for the 41x41 practice and
  midterm). The tracker estimates it per trajectory (`estimate_frame_ticks`) and scales its
  turn limit and motion reach with it.
- **Arcs.** `FORWARD|LEFT` drives 0.03 m and turns 0.06 rad in one tick; the floor agent cuts
  corners with them, which is how its routes beat the oracle's tick count.
- **Exploration action labels lag and are unreliable** (blocked moves still count, IDLE frames
  still move). The tracker ignores them; live, it uses the commands it sent.
- **The development server's robot veers** 0.03-0.06 rad per 0.15 m driven, one way per
  session; the local simulator and the practice servers barely do. The tracker learns it
  (`LIVE_DRIVE_YAW`, `LIVE_DRIVE_CONF`, `TrackState.drive_yaw`). Check heading changes on
  local maze 9 (open start, misread walls) and on the development map.
- **Server-only failures**: run with `--record-frames DIR` and replay the frames through
  `floor_map.step` (from `TrackState(mosaic=FloorNav mosaic)`, with the recorded motions):
  the replay reproduces the live poses exactly.
- **Connections drop mid-run** (midterm attempt 26). The SDK reconnects and returns the
  resumed state; the step in flight may not have been applied. `FloorAgent._account` tracks
  with the ticks `obs.step` counted, not the ones sent, and re-sends the rest.
- **Ground truth stays out of the agent.** `session.pose()`, `world.grid` and `maze_truth`
  are for evaluation only; the server provides none of them.
- `setup()` runs twice per real run, the first time with random frames for the SDK's
  pre-flight check. It must not crash on junk and must not cache anything from it.
- Thresholds marked `TUNE` were chosen with `vggt_check.py` and `evaluate.py` on local 41x41
  mazes. Re-measure before changing them.
- `vggt_*` modules import torch. Keep tests of model-free logic in
  `tests/test_vggt_agent.py`, guarded by `pytest.importorskip("torch")`, because CI installs
  only the dev group.
- **The camera renders as if 0.214 m high**, not the 0.15 m `height_offset` the simulator
  reports, in the metres the robot moves in. `CAMERA_HEIGHT_M` holds the measured value;
  `vggt_check.py` re-fits it.
- **The four target views come from a lower camera** than the robot's frames: their wall
  distances read 1.30x the truth (every maze tried). Anything metric from a target view
  (`wall_distance`, `refine_pose`, VGGT scale, `ScanMatcher`) must use
  `TARGET_CAMERA_HEIGHT_M`; `geometry_batch(..., heights=...)` takes it per frame.
- `source/dock_test.py` drives the robot near the goal with ground truth, then lets the agent
  dock and prints each goal measurement next to the truth: a docking check in minutes.
- Wall-scan fit and SALAD similarity cannot tell the goal area from other corridors; only
  the map and localisation can bring the robot there. The scan matcher is for the last 0.5 m.
- **VGGT's camera model is wrong here** (focal length about 2.2x too long). Never use its
  intrinsics or its raw poses for metric work; go through `refine_pose` and `wall_distance`.
- Line length is 100 (ruff).
