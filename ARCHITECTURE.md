# Architecture

How the code in this repository fits together. The main line is the **floor agent**
(`floor_agent.py`): a metric map built from floor tiles and walls, with VGGT kept for placing
the goal and for docking. For commands
and working rules see [CLAUDE.md](CLAUDE.md); for the challenge itself see
[README.md](README.md) and the course site.

## The problem

A robot sits in a maze. Per step, an agent gets one 320x240 BGR camera frame and returns an
action: `FORWARD`, `BACKWARD`, `LEFT`, `RIGHT` (combinable with `|`), held for `ticks` ticks,
or `CHECKIN` ("I am at the goal") or `QUIT`. Before the run the agent also gets:

- **four target views**: photos taken at the goal, at goal yaw + 0, 90, 180, 270 degrees.
  View 0 is the heading to arrive with.
- **exploration data**: three recorded drives through the same maze (`traj_<i>/<k>.jpg`, one
  frame every N ticks, plus the action at that tick, in `data_info.json`). There are no poses.
  N differs per dataset: 5 in local recordings, 3 in the development challenge, 1 in the
  41x41 practice and midterm challenges (about 27 000 and 16 000 frames).

A check-in scores if the robot is within 0.2 m and 20 degrees of the goal. Points go to
distance (up to 3), heading (up to 3) and **SPL** (up to 4). SPL is the oracle's tick count
over yours, capped at 1. Ticks include turns, so turning costs as much as driving.

### Simulator facts the agent relies on

These were measured on `vis_nav_sim` 0.1.4.

| quantity | value |
|---|---|
| tick | 0.01 s; `FORWARD` 0.03 m/tick, `LEFT`/`RIGHT` 0.06 rad (3.44 deg)/tick, `LEFT` = counter-clockwise; `FORWARD\|LEFT` is an arc doing both in one tick |
| camera | 320x240, fx = fy = 92 (about 120 deg horizontal field of view), level; `height_offset` says 0.15 m, but images render as if from **0.214 m** in the units the robot moves in (fitted on the floor-wall boundary, residual 0.26 px) |
| floor | a blue/white **checkerboard of 1 m squares** (period 2 m), BGR about (218, 180, 155) and (234, 234, 234), square edges on multiples of 0.2 m from the spawn; the same in local and server data. Inside a square the floor is one colour and fits any motion or heading |
| maze | `rows` x `cols` grid of 0.2 m; `#` cells are wall joints and walls are thin segments between 4-adjacent `#` centres, so corridors are 0.4 m wide; rooms put walls off the 0.4 m lines too |
| robot | keeps about **0.12 m** from walls at its sides and 0.15 m ahead (no exploration pose of maze 7 comes nearer); grazing a corner spins it up to 0.85 rad and shoves it sideways |
| frames | exploration frames are N ticks apart (see above; `estimate_frame_ticks` measures N from the wall-heading change per turning frame): forward motion ≈ 0.03·(N − turn ticks) m, or 0.06 m less; action labels lag and are not trusted. A 5-tick recording's first frame comes after the first ticks, up to 0.15 m ahead of the spawn |
| starts | every exploration trajectory and every live run starts at the spawn, which is the centre of a free cell |
| target views | rendered from a lower camera: their wall distances read 1.30x the truth |
| noise | challenges default to `motion_noise = (0.3, 0.1)` on linear and angular speed |
| budget | 60 000 ticks, at most 256 per command, 3600 s per session |

## Modules

```
source/
  cli.py             shared flags (--challenge, --local, --size, ...), .env, local data recording
  keyboard_agent.py  drive by hand (the viewer window)
  baseline_agent.py  course baseline: VLAD place recognition and a frame graph (hints only)
  vlad.py            RootSIFT + VLAD, and load_frames() for the exploration data
  my_agent.py        the course's skeleton for your own agent
  my_agent_02.py     earlier experiment: SALAD + SIFT verification, autonomous
  salad.py           SALAD extractor used by the modified baseline
  rl/                experimental RL demo (not used by the agents)

  floor_map.py       model-free tracker: wall heading, floor top-down views, floor mosaic,
                     histogram filter over position (step)
  grid_map.py        the maze on its 0.2 m lattice from tracked scans; A* in ticks, straightened
  floor_nav.py       FloorNav: every exploration frame tracked, the lattice map, the mosaic (cached)
  floor_agent.py     the floor agent (VGGTAgent subclass): place goal, plan, track, arcs, dock
  dock_test.py       drives near the goal on the truth, then lets the agent dock (a quick check)

  vggt_geometry.py   VGGT wrapper: planar poses, metric scale, horizon depth, overlap
  vggt_map.py        map building (nodes, VGGT edges, shortcuts) and the tick-cost planner
  vggt_agent.py      the autonomous VGGT agent (Agent subclass): localise, plan, drive, dock
  evaluate.py        headless runs on local mazes, scored against the simulator's truth
                     (--agent floor|vggt)
  vggt_check.py      VGGT accuracy on rendered views with known poses
  maze_truth.py      ground-truth wall geometry and top-down plots (evaluation only)
tests/
  test_agents.py     keyboard and baseline agents against a stand-in session
  test_vggt_agent.py VGGT agent's model-free parts (skipped without torch)
```

The SDK (`vis_nav_sdk`, from the course index) runs the loop. `run(agent, challenge)` calls
`agent.setup(info)` once, with the session clock running, and then `agent.act(obs)` per step
until check-in. Constructor time is free. With `local:<seed>` the same loop runs on
`vis_nav_sim` in-process.

## The floor agent

The maze is axis-aligned, its floor is a checkerboard whose edges lie on a 0.2 m grid, and
every drive starts at the spawn. So the spawn frame can be the map frame, and the floor and
walls alone can track the robot in it to about a centimetre, with no learned model.

```
                  ┌─────────────── before the session (no clock) ───────────────┐
 exploration ────►│ floor_map.step per frame ─► tracked poses (spawn frame)      │
 frames           │   scans at those poses ───► GridMap (0.2 m lattice)          │
                  │   floor views ────────────► floor mosaic                     │──► cache/<maze>/
                  │ VGGTAgent's TopoMap (SALAD only, MAP_EDGES = False)          │    floor_nav_v*.npz
                  └──────────────────────────────────────────────────────────────┘
 target views ──► setup: VGGT goal anchors (exploration frames) ∘ their tracked poses
                  → refined by FloorNav.locate_goal (floor fits scored by wall fit + look)
                  → goal in the spawn frame → A* on the lattice → chords at corners
 camera frame ──► act: floor_map.step against the mosaic, with the last command as prior
                  → turn / drive / arc toward the next waypoint (≤ 5 ticks per command)
                  → within 0.6 m of route: VGGTAgent._dock → CHECKIN
```

### Tracking (`floor_map.py`)

`step(state, image, command=None)` advances a histogram filter over the robot's position
(1 cm cells, ±0.3 m around the last estimate). The heading is not filtered.

- **Heading from walls.** `wall_distance` gives a wall scan, and `wall_heading` finds the
  direction (mod 90 degrees) that piles the wall points into the fewest bins.
  `snap_heading` takes the solution nearest the expected heading: the last one, plus the
  commanded turn in live runs. A solution farther away than a frame can turn
  (`max_turn(frame_ticks)`: 1.2·0.06·N + 0.05 rad, but at least `MIN_SPIN` = 0.35 rad,
  since far walls misread by 0.1-0.2 rad; 0.15 rad beyond the command live) is a
  **collision spin**, which could have gone either way. The other wall-aligned headings
  within 1.2 rad then compete (also on later frames while the floor has not confirmed
  one). The tracker keeps the wall points of its last ~50 ticks of accepted frames
  (`recent_walls`); `_recent_wall_fit` scores each heading by the share of this scan within
  4 cm of them, searching ±8 cm around the positions the robot could have driven to before
  the hit. A heading other than the nearest wins only with a fit of at least 0.5 that beats
  the nearest's by 0.05 (turning in place, the walls just seen barely overlap and fits are
  chance). Without enough recent walls the floor decides if one agrees clearly better,
  then the wall lattice (`_wall_evidence`, 1.5x). The floor alone is weak here: a
  checkerboard turned 90 degrees about a square's centre is itself. In live runs a wall
  heading that disagrees with the commanded turn (accurate to a few percent) is replaced
  by the command after a pure turn, and competes with it after a drive.
- **Live drive yaw.** On the development server the robot veers steadily one way for a whole
  session, 0.03-0.06 rad per 0.15 m forward (left in one session, right in the next). The
  walls saw it, but a wall heading more than 0.04 rad from the command lost to the command
  (the nearest to the prediction), the tracked heading drifted 9 degrees off, and the robot
  steered by it into walls. After a drive a wall heading may now differ by
  `LIVE_DRIVE_YAW` (0.6 rad per metre driven) more, but only with a `wall_heading`
  confidence of at least `LIVE_DRIVE_CONF` (1.35): maze 9's open start misreads the heading
  by 0.1 rad at confidence 1.05-1.22, the development drift reads at 1.40-1.95. The
  session's yaw per metre is also learnt (`TrackState.drive_yaw`, a running average of
  clear readings) and added to the predicted heading, so frames with weak walls predict
  it too.
- **Collisions.** The motion prior becomes a 6 cm disc (5-tick frames) swept along the
  drive the robot may have made, on its old heading, before the wall stopped it.
- **Blind frames.** With too few walls for a heading (open rooms), the heading is only
  predicted: in exploration as the last turn rate carried on (`rate`, from the last two
  frames with a wall heading), since a turn in progress keeps going. Such frames skip the
  lattice terms, add nothing to the mosaic or the recent walls, and widen the next frame's
  turn limit by a frame's worth each. No heading switch goes farther than `MAX_SWITCH`
  (2 rad) from the expected heading. Holding the heading through a blind turn once left
  the midterm's longest trajectory 180 degrees off: a flipped stretch still looks like
  clean corridors, only running backwards out of the maze.
- **Floor views.** `floor_view` projects the floor pixels of the frame top-down in map axes,
  as +1 (blue), −1 (white) or 0 (unseen). The camera height and intrinsics are known, and
  the target views use their lower height.
- **Motion likelihood.** `floor_agreement` correlates the view, by FFT, with the
  **mosaic** (all confirmed floor so far) around the last pose, for every shift within
  0.2 m. Shifts whose overlap is under 35% of the best are not scored, only penalised
  slightly. That matters when driving onto unseen floor, and rewarding overlap would bias
  the result toward no motion. The kernel is the motion prior times exp(60·(agreement −
  best)).
- **Motion prior.** In exploration (`motion_prior`): about 0.03·(N − turn ticks) m forward,
  or 0.06 m less, or standing still only while turning, with reach scaled by the frame
  ticks N. It is fitted on maze 7's true poses. Live, it is the commanded motion along the
  mid heading, or none (blocked). The first exploration frame's belief is a line along +x
  up to what N ticks drive.
- **Lattice likelihoods.** `wall_phase` reads the position modulo 0.4 m from walls across
  each axis, and `tile_phase` reads it modulo 0.2 m from square edges where they are seen. These are von Mises
  terms with an outlier floor. Rooms put walls off the 0.4 m lines, so the wall floor is
  mild. On floor-confirmed frames the tile term is weak, because the registration already
  aligned the tiles.
- Unconfirmed views after a spin stay out of the mosaic for up to 10 frames.
- **One peak.** Each frame drops the belief farther than 0.15 m from its peak. A second
  mode a tile (0.2 m) away cannot be told apart while turning in place; over thousands of
  1-tick frames it used to win, shifting a whole trajectory by a tile.
- **Turning hypothesis.** In 1- and 2-tick recordings (`TURN_ON_TICKS`), a frame that
  spins without a clear wall reading also tries the heading the turn so far predicts
  (previous heading plus the trajectory's turn rate). Mid-turn, far walls quantised by the
  image rows can read as camera-aligned at 45 degrees; maze 9 recorded every tick flipped
  its heading there and built a map that cut off the goal. On 5-tick recordings the
  extra option broke two of maze 9's trajectories, so it is off there.

On mazes 7, 8 and 9 (5-tick recordings) and maze 7 recorded every tick, all twelve
trajectories track to the end, and every challenge trajectory fits its maze (midterm
5.8 m in 6.2 m, 41x41 7.8 m in 8.2 m) (median 8 mm, worst frame 0.18 m), at about 30-70 ms per
frame. 1-tick recordings (`evaluate.py
--capture-every 1`) are the final's format; check them too after tracker changes.

### Map and route (`grid_map.py`, `floor_nav.py`)

`GridMap` votes on lattice points: wall points from scans pile onto wall-capable points
(u or v odd), and free votes come from camera rays and from points the robot drove over.
`plan` runs A* over (point, facing) with tick costs. It then string-pulls into straight
segments that keep `CLEARANCE` = 0.16 m from wall pieces (the robot needs about 0.12 m).
Built from tracked poses, maze 7's map has no false openings.

`FloorNav.build` tracks every trajectory from (0, 0, 0) on its own, adds scans every 2nd frame
and merges the mosaics. Each trajectory's frame spacing is estimated first
(`estimate_frame_ticks` on its first 1500 frames). It is cached as `cache/<maze>/floor_nav_v<CACHE_VERSION>.npz`; bump
`CACHE_VERSION` in `floor_nav.py` after changing the tracker or the map.

### The run (`floor_agent.py`)

- **Goal.** `VGGTAgent._place_goal` gives the goal in the frames of a few exploration
  frames. Their tracked poses move it into the spawn frame, and `fuse_goals` averages the
  largest group within 0.25 m. On maze 7 it is 1.8 cm and 1 degree off. The VGGT map is
  built without edges (`MAP_EDGES = False`): the floor map plans, VGGT only recognises.
- **Goal refinement.** `FloorNav.locate_goal` places the target views' floor on the mosaic
  (`floor_fits`: every wall-aligned position that fits, since the checkerboard repeats) and
  scores each by the share of the views' 360 degree wall scan within 4 cm of mapped walls.
  The 25 best are also scored by **look**: the exploration frames tracked within 0.35 m of
  the candidate and facing within 30 degrees of each view's heading are compared with that
  view (hue-saturation histogram of the coloured upper image, so the wall textures;
  intersection, best frame per view, mean of the four). Candidates rank by wall fit + look.
  `_refine_goal` takes the candidate within 0.5 m of VGGT's goal, unless the top one scores
  1.25 and beats it by 0.1; with no VGGT goal, the top one if it scores 1.25. The true goal
  scores 1.32-1.55 (local 7-9, both practice maps) and is first everywhere, 1 cm off; the
  best wrong place scores 0.94-1.24 (maze 9's mirror image). Look is what fixed fa948e96c322:
  its views look down long corridors, VGGT found one wrong anchor, and wall fit alone
  (0.73) was not sure enough to overrule it. Scoring takes about 2 s.
  Candidates (and VGGT's goal) the map cannot reach from the spawn are dropped first
  (`_reachable`, the 8 best are checked): a goal behind a mapped wall only makes the
  robot wander.
- **Goal polish.** `FloorNav.polish_goal` searches ±0.24 m and ±6 degrees around the goal
  (coarse, then fine) for the pose whose map walls agree best with the four target views'
  wall ranges (share of columns whose ray meets a mapped wall within 8 cm of the view's
  range). `_polish_goal` takes it only when the goal agrees less than 0.8 and the pose found
  agrees 0.1 more. VGGT's goal agrees 0.87-0.90 on local mazes 7-9 and both practice maps,
  where it is 1-2 cm off and the polish would move it 1-6 cm; on the development map it
  agreed 0.71 and sat 0.12 m along a corridor (runs that checked in on it were 0.13 m off),
  and the polish moves it to where the docking scans that could tell put it.
- **Corners as arcs.** `_cut_corners` replaces each corner of the route by a chord from A
  before it to B after it, up to 0.4 m each side, kept 0.15 m from the map's walls. A chord
  is driven as arc ticks (`FORWARD|LEFT`: 0.03 m and 0.06 rad in one tick), with in-place
  turns either side. The turn then overlaps the driving, which is what brings maze 7's
  route from 1003 ticks to 727, under the oracle's 859.
- **Driving.** Commands are at most 5 ticks, so the tracker's 0.2 m window covers them. The
  robot turns when the bearing is off by more than 2 degrees, but never just to undo its
  last turn (no more ticks than it, the other way): near a waypoint a centimetre of tracking
  jitter swings the bearing by several ticks, and the robot dithered in place for 70-100
  cycles (up to 200 ticks on fa948). It drives instead. Straying 0.1 m off the leg
  re-plans. A forward command whose image did not change counts as no motion, and so does
  one from a view with no floor in its bottom quarter (under 5%; a wall nearer than the
  camera sees the floor). With neither floor nor walls to track, the tracker had taken the
  commands as driven and moved a robot pressed into a corner 1.8 m through the wall. If the
  tracker saw no motion, the robot backs up and re-plans.
- **Dropped connections.** When the websocket drops, the SDK reconnects and hands back the
  resumed state, and the step in flight may never have been applied. The agent tracks with
  the ticks the session actually counted (`obs.step` against the last frame's) and re-sends
  the missing ones; tracking the lost step as done put midterm attempt 26 a corridor off.
  `evaluate.py --drop-every N` loses every Nth step: with 15, mazes 8 and 9 failed without
  this and all three are 10/10 with it.
- **Docking.** Within 0.6 m of route, and only on the route's last straight leg (docking
  drives straight at the goal: cutting fa948's last corner spun the robot about 55 degrees
  unseen), the VGGT agent's `_dock` measures the goal directly with the target views' 360
  degree wall scan. The floor tracker keeps running: docking commands
  are sent in pieces of at most 5 ticks (`_send`), because dead reckoning missed a wall
  clipped while reversing onto fa948's goal. The floor agent checks each scan against the
  goal as setup placed it (`_measure_goal`): one more than 0.2 m or 15 degrees from it is
  dropped (a 22 degree one misled a run; the placed goal has been within 4 degrees) (along a straight corridor the scan fits anywhere, and a robot following it backs
  away after a phantom). Gating against the goal as earlier scans moved it let fa948's goal
  walk 33 degrees, 27 at a time. A scan that does not change while the robot really moved
  0.1 m tightens that gate to 0.15 m. An accepted scan moves the map's goal, so the two
  stop disagreeing, but only along directions it fixes (`_constrained`): the scan slid
  0.12 m each way along eight directions; along one where its fit drops less than 0.15, the
  goal keeps the map's position (the development map's goal is in a corridor, and a scan
  walked it 0.19 m along it). Accepted scans on local mazes drop at least 0.25 every way. When the scans confirm nothing but the tracked pose is on the map's goal
  after the look-around, the floor agent checks in (`trust_map_goal`) instead of turning
  between the look-around and the goal heading until its docking cycles run out.
- **Step cap.** `--max-steps N`: past N ticks the robot checks in where it is.

## The VGGT agent

The original agent, kept as `--agent vggt`. The floor agent inherits its goal placement and
docking.

[VGGT](https://github.com/facebookresearch/vggt) (Visual Geometry Grounded Transformer, CVPR
2025) is a 1.2B-parameter feed-forward model. Given 1 to N images, it predicts every camera's
pose and intrinsics plus a depth map per image in one pass. The result is in the first
camera's frame and accurate only up to a global scale. The agent uses it as its only
geometry engine.

```
                       ┌──────────────── before the session (no clock) ────────────────┐
 exploration frames ──►│ nodes (every 2nd frame)                                        │
                       │ SALAD descriptors ───────────────► shortcut proposals          │
                       │ VGGT on 8-frame windows ─► odometry edges (metric SE(2))       │
                       │ VGGT on proposal pairs ──► verified shortcut edges             │
                       └───────────────────────────────┬────────────────────────────────┘
                                                       ▼ TopoMap (cached in cache/<maze>/)
 target views ──► setup: VGGT(target, nearby nodes) ─► goal edges (goal pose in node frames)
                                                       ▼
 camera frame ──► act: localise (SALAD + prior → VGGT pairs) → plan (Dijkstra in ticks)
                       → drive (turn, straight to farthest visible plan point) → dock → CHECKIN
```

### From VGGT output to navigation (`vggt_geometry.py`)

`VGGTGeometry.raw_batch` runs B independent sequences of S frames at 518x392. The aggregator
runs in bf16. The camera and depth heads run in fp32, and only the 4 aggregator layers the
depth head reads are converted. The point and track heads are dropped. The depth head works
frame by frame, so the batch is flattened and run 2 frames at a time (`DEPTH_CHUNK`): all at
once, it outgrows the 8 GB GPU from about 8 frames and Windows pages GPU memory to system RAM
(8 pairs took 27 s instead of 2.6 s). `reduce()` then turns the result into a `Geometry`.

**VGGT does not know this camera.** It predicts a focal length about 2.2 times too long (it
sees the 120 degree lens as about 78 degrees), and its own poses are off by 11 degrees and
0.13 m (medians, `vggt_check.py`). The intrinsics are known exactly, so `reduce()` uses VGGT
as a dense matcher and re-solves the geometry with the true camera:

- **Planar poses** (`refine_pose`). VGGT's depth and poses carry frame i's pixels into frame
  0, giving correspondences. Yaw comes from the essential matrix of those correspondences with
  the true intrinsics. Translation comes from the matched floor pixels: with a level camera at
  a known height, a floor pixel's ground position is exact, so the median displacement of
  matched floor points (after the yaw) is the metric translation. Measured: yaw 4 degrees and
  translation 0.05 m (medians), against VGGT's own 11 degrees and 0.13 m. Where there are too
  few matches, VGGT's own pose is kept (centre `C = -Rᵀt` and forward axis `R[2]` in camera 0's
  frame, as `(C_z, -C_x, atan2(-f_x, f_z))`, scaled to metres).
- **Metric scale** (for that fallback). Floor pixels sit exactly `h` below the camera, where
  `y = (v - c_y) / f_y * depth` with the true `f_y`. The floor is the upper mode of `y` in the
  lower-central image, and `scale = 0.214 m / median(h)`.
- **Wall distance** (`wall_distance`, on the 320x240 frame itself, not VGGT). The floor is
  two flat colours, so in each column the lowest wall pixel's row `v` fixes the distance to the
  wall: depth `0.214 * 92 / (v - 120)`, converted to ray length. 70% of columns are within 5%
  of a ray cast on the true walls, and none over-estimate by more than 15%; VGGT's own depth
  along the horizon managed 20% within 15%. `line_of_sight()` uses it, with the true bearings,
  to check that a straight drive, widened by the robot's radius, stays clear.
- **Overlap.** Frame i's confident pixels are unprojected, moved into frame 0 with VGGT's
  poses, and their depth is compared with frame 0's own depth map. The overlap is the fraction
  that agrees within 12%. It is high only when two views see the same surfaces from
  consistent poses, so it rejects SALAD matches that merely look alike (perceptual aliasing:
  the maze reuses wall textures).

### The map (`vggt_map.py`)

- **Nodes.** Every `subsample`-th exploration frame (default 2, so about 10 ticks apart),
  from every action, IDLE included. Continuity matters more than clean labels.
- **Odometry edges.** VGGT runs on windows of 8 consecutive nodes with stride 6, and the
  windows overlap. The planar transform between every pair at most `SKIP = 4` apart becomes
  an edge, so the planner can cut across the random walk's back-and-forth turns. Edges
  between non-adjacent nodes must pass the line-of-sight check.
- **Shortcut edges.** For each node, SALAD proposes the `SHORTCUT_K` most similar nodes that
  are not its own trajectory neighbours. VGGT runs on each pair. A shortcut is kept when the
  overlap both ways is at least 0.30, the nodes are at most 1.2 m apart, and the straight line
  is clear in at least one of the views and blocked in neither. Shortcuts connect separate
  passes through the same place, which is what lets the planner find routes the exploration
  never drove in one go.
- **Planner.** `TopoMap.plan` is Dijkstra whose cost is ticks: metres / 0.03 + radians turned
  / 0.06, plus small penalties for shortcuts and large ones for edges found blocked. It
  carries the robot's heading per node, so every edge pays for the turn to face it, and the
  virtual goal node pays the final turn to the goal heading. That is the quantity SPL
  measures. The start is the robot's exact pose in its localised node's frame. Every edge is
  a rigid transform, so the route comes back as poses composed in the start node's frame.

Descriptors and edges are cached in `cache/<maze>/` under a key derived from the data
directory, node count, subsample and `CACHE_VERSION`. Bump `CACHE_VERSION` when map-building
logic changes.

### Each decision (`vggt_agent.py`)

1. **Localise.** Candidates are the top-5 SALAD matches, plus the node the previous command
   aimed at and its neighbours (a motion prior). VGGT runs on (current frame, candidate)
   pairs in one batch. The best overlap wins, and its relative pose gives the robot's exact
   pose in that node's frame. Below 0.15 overlap the fix is rejected, and the pose is
   dead-reckoned from the commanded ticks instead.
2. **Plan** from that pose to the goal edges.
3. **Drive.** The target is the farthest plan point within 0.9 m of route that (a) VGGT's
   horizon depth shows is reachable in a straight line, and (b) skips only plan points within
   0.1 m of that line. The agent turns in place to face it and then drives straight, at most
   0.6 m, as two commands. If the target is more than 60 degrees off, the agent only turns
   and looks again.
4. **Dock.** Within 1 m of route from the goal, VGGT runs once on (current frame, the four
   target views). The four views share a position and differ by known 90 degree turns, so
   their agreement (spread under 0.15 m) shows whether the direct measurement is trustworthy.
   The agent drives onto the goal, reversing if it is behind, then turns to the goal heading.
   It checks in within 0.09 m and 4 degrees, or after 14 docking cycles.
5. **Blocked.** If a forward command of 3 or more ticks leaves the image unchanged, the
   robot backs up, and the edge it was driving gets a 200-tick penalty, so the next plan
   avoids it.

`setup` places the goal. It retrieves the 4 nearest nodes for each target view and runs VGGT
on each (view, node) pair. The pose of view v is rotated by -v·90 degrees to give view 0, the
goal heading, in the node's frame. The 6 best-overlapping distinct nodes become goal edges.

### Costs and limits

- About 0.33 s per frame pair on an RTX 4070 laptop GPU, linear in the batch size (2.6 s
  for 8 pairs, 1.5 s for an 8-frame window), plus about 40 ms per pair for `refine_pose`. `act` makes
  one or two calls, so it is far inside the 120 s silence timeout.
- Map building is the slow part. It scales with nodes times `SHORTCUT_K` and is paid once per
  maze, then cached.
- The VGGT-1B weights are CC BY-NC 4.0 (non-commercial), which is fine for coursework.
- VGGT on CPU works but takes seconds per call. Use the `vggt` dependency group, which
  installs CUDA torch from the cu128 index.

## Evaluation

`source/evaluate.py` runs the agent headless on local mazes of any size. The SDK's
`LocalSession` has no size parameter, so `cli.set_maze_size(N)` swaps
`vis_nav_sim.Simulator` for a subclass that defaults to `rows = cols = N`. It reports what the
check-in scored, using the simulator's truth (distance, heading, ticks against the oracle, SPL,
points), and writes a top-down plot of the route to `runs/<maze>.png`. `source/vggt_check.py`
measures VGGT's relative-pose, scale and line-of-sight accuracy on views rendered at known
poses, which is how thresholds should be re-tuned.

Results with the goal by wall fit + look and no turn dithering: local 41x41 mazes 7, 8 and 9
all 10/10 with motion seeds 1-9 (with seed 1: 689/859, 904/1240 and 757/1003 ticks against the oracle; 1.5-2.4 cm, 0.6-2.6
degrees). Practice challenges: midterm `7334034f4eb3` 10/10 (0.04 m, 0 degrees, 737 steps)
and 41x41 `fa948e96c322` 10/10 (0.02 m, 3 degrees, 691 steps), both SPL 1.00.

The development challenge `515b23a3c14a` (31x31, 3 ticks per exploration frame) failed or
lost points in 7 of its first 11 runs here (attempts 105-115): a goal 0.12 m along a
corridor, docking scans that slid it there, and the server's drive yaw. With the drive yaw,
no-floor and goal polish changes, attempts 116-118 were 10/10 (0.00-0.02 m, SPL 1.00).

Final version (`cf1af1a`), three attempts on each of the five practice maps, same command
and flags (`--max-steps 4000 --verbose --record-frames`): all 15 were 10/10 with SPL 1.00,
0.004-0.036 m and 0.3-4.1 degrees from the goal. Small `d86a8f47a756` attempts 27-29
(414-456 steps), development `515b23a3c14a` 127-129 (630-681), midterm `7334034f4eb3`
46-48 (640-704), 41x41 `fa948e96c322` 51-53 (601-671), 51x51 `70594c50463a` 34-36
(583-633). No dropped connections, blocked moves or re-plans in any of them.
`floor_agent.py --record-frames DIR` saves every tracked frame with the motion it was
tracked with; replaying them through `floor_map.step` from the cached mosaic reproduces the
live poses exactly, which is how server-only failures are diagnosed. The same directory gets
`track.jsonl` (frame, cycle, mode, motion, command, pose), `routes.jsonl` (every route
planned), `session.json` and the four target views. `practice_report.py` turns one
recorded attempt into report material: the server's session record (`result.json`), a
scorecard drawn from it, `trajectory.csv`, `events.log`, the plan and run maps and a clip
of the approach.
