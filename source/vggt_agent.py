"""
The VGGT agent: drives itself to the goal along the cheapest route it can find, in ticks.

    uv sync --group vggt                                  # CUDA torch, VGGT, the simulator
    uv run source/vggt_agent.py --local 7 --size 41       # a 41x41 local maze, with the window
    uv run source/evaluate.py --seeds 7,8,9 --size 41     # headless, scored against the truth

Before the session (no clock): build the map (``vggt_map.TopoMap``): exploration frames as
nodes, VGGT-measured metric transforms as edges, VGGT-verified shortcuts between passes.

``setup`` (clock running, ~1 s): place the goal. Each of the four target views is matched to
its nearest map nodes; VGGT on (target view, node) gives the goal's pose in that node's frame.
The best of those become goal edges of the graph.

``act``, one cycle per decision:
  1. localise: SALAD shortlist + nodes near where the last command should have left us; VGGT
     on (current frame, candidate) pairs; the candidate whose geometry re-projects best wins,
     and VGGT's relative pose says exactly where the robot stands in that node's frame
  2. plan: heading-aware Dijkstra in ticks from that pose to the goal
  3. drive: the farthest point along the plan (up to LOOKAHEAD_M) that VGGT's horizon depth
     shows in clear line of sight; turn in place to face it, then drive straight to it
  4. dock: once the goal is close, VGGT on (current frame, the four target views) measures the
     goal directly; drive onto it, turn to its heading, and check in

Odometry from the commanded ticks covers frames where localisation fails; a forward command
that does not change the image marks the edge as blocked and re-plans.
"""

from __future__ import annotations

import math
from pathlib import Path

import cli
import cv2
import numpy as np
import torch
from vggt_geometry import (
    CAMERA_HEIGHT_M,
    TARGET_CAMERA_HEIGHT_M,
    Geometry,
    ScanMatcher,
    VGGTGeometry,
    se2_between,
    se2_compose,
    se2_inverse,
    wrap,
)
from vggt_map import (
    ANGULAR_PER_TICK,
    LINEAR_PER_TICK,
    PAIR_BATCH,
    Plan,
    Retriever,
    TopoMap,
    line_of_sight,
    read_image,
    scan_agreement,
)
from vis_nav_sdk import Action, Agent, Observation, SessionInfo, run

# -- localisation (TUNE)
LOC_RETRIEVE = 5  # SALAD candidates
LOC_PRIOR = 3  # extra candidates from where the robot is expected to be
LOC_MIN_OVERLAP = 0.15  # below this the match is not trusted; odometry is used instead
PRIOR_BONUS = 0.05
LOC_NEAR_HOPS = 8  # a fix this many graph hops from the last one is a continuation ...
LOC_JUMP_OVERLAP = 0.5  # ... anything further is a jump, believed only on this much overlap
# Wall scans of the current view and a candidate node must fit together (vggt_map
# scan_agreement): the maze repeats its wall textures, and VGGT alone matches them.
LOC_SCAN_AGREE = 0.5
LOC_SCAN_CONTRADICT = 0.15

# -- driving (TUNE)
LOOKAHEAD_M = 0.9  # farthest point along the plan to aim at
MAX_FORWARD_M = 0.6  # longest straight drive before looking again
PATH_DEVIATION_M = 0.10  # plan points skipped over must lie this close to the straight line
MIN_TURN_TICKS = 1
STUCK_DIFF = 2.0  # mean grey-level change under which a forward command did nothing
BLOCKED_PENALTY = 200.0  # ticks added to an edge the robot could not drive

# -- goal (TUNE)
GOAL_ANCHORS = 6  # goal edges kept from the target views
GOAL_RETRIEVE = 4  # map candidates per target view
DOCK_RANGE_M = 1.0  # remaining route length at which the goal is measured directly
ARRIVE_M = 0.03  # nearer than this, only turn: one forward tick is 0.03 m
ARRIVE_DEG = 3.0  # full marks need 10 deg and 0.1 m; the scan measures to about 1 deg, 1 cm
CHECKIN_M = 0.05
DOCK_FIT = 0.6  # scan fit (ScanMatcher) above which the measured goal is trusted
MAX_DOCK_CYCLES = 14
AGREE_M = 0.05  # two scan measurements of the goal, from different poses, agree within this
AGREE_DEG = 4.0  # ... and this, once the dead-reckoned motion between them is accounted for
CONFIRM_TURN_TICKS = 6  # about 20 degrees: a second viewpoint to confirm the goal from
DOCK_HISTORY = 2  # earlier docking scans aligned together with the current one
LOOK_AROUND_TICKS = 9  # about 30 degrees, when the goal is not confirmed where the map has it
LOOK_AROUND_MAX = 2  # then the map's goal is trusted
GOAL_GROUP_HOPS = 12  # goal anchors this close in the graph belong to one place


def load_models() -> tuple[VGGTGeometry, Retriever]:
    """VGGT and SALAD, once per process (evaluate.py shares them across mazes)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"loading VGGT-1B and SALAD on {device} ...", flush=True)
    return VGGTGeometry(device), Retriever(device)


def _ticks(amount: float, per_tick: float) -> int:
    return int(round(abs(amount) / per_tick))


class VGGTAgent(Agent):
    trust_map_goal = False  # check in on the map's goal once the look-around found no scan
    MAP_EDGES = True  # build the VGGT odometry and shortcut edges (the planner's graph)

    def __init__(
        self,
        data_dir: Path,
        *,
        cache_dir: Path = Path("cache"),
        subsample: int = 0,
        verbose: bool = False,
        models: tuple[VGGTGeometry, Retriever] | None = None,
    ) -> None:
        self.verbose = verbose
        if models is None:
            models = load_models()
        self.geometry, self.retriever = models
        self.map = TopoMap.build(
            data_dir, self.geometry, self.retriever, cache_dir, subsample, edges=self.MAP_EDGES
        )
        self._images: dict[int, np.ndarray] = {}
        self._reset()

    # -- state

    def _reset(self) -> None:
        self.targets: list[np.ndarray] = []
        self.goal_edges: list[tuple[int, np.ndarray]] = []
        self.node: int | None = None  # node the robot is localised against
        self.pose: np.ndarray = np.zeros(3)  # robot pose in that node's frame
        self.match = 0.0
        self.plan: Plan | None = None
        self.expected: int | None = None
        self.queue: list[tuple[Action, int]] = []
        self.penalty: dict[tuple[int, int], float] = {}
        self.last_edge: tuple[int, int] | None = None
        self.last_command: tuple[Action, int] | None = None
        self.prev_gray: np.ndarray | None = None
        self.dock_cycles = 0
        self.looked = 0
        self.goal_here: np.ndarray | None = None  # goal pose in the robot's frame, if measured
        # Dead reckoning that localisation never resets, for comparing docking measurements:
        # the robot's pose in an arbitrary fixed frame, and per docking scan (scan points,
        # robot pose then, goal pose measured in this frame or None).
        self.odom = np.zeros(3)
        self.dock_scans: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
        self.dock_aligned: np.ndarray | None = None
        self.goal_scan: ScanMatcher | None = None
        self.mode = "start"
        self.cycles = 0

    def image(self, node: int) -> np.ndarray:
        if node not in self._images:
            self._images[node] = read_image(self.map.nodes[node].path)
        return self._images[node]

    # -- Agent

    def setup(self, info: SessionInfo) -> None:
        self._reset()
        self.targets = list(info.targets)
        self.goal_edges = self._place_goal(self.targets)
        yaws = [v * math.pi / 2 for v in range(len(self.targets))]
        self.goal_scan = ScanMatcher(self.targets, yaws) if self.targets else None
        if self.verbose:
            print(f"goal edges: {[(a, np.round(t, 2).tolist()) for a, t in self.goal_edges]}")

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        if self.queue:
            command = self.queue.pop(0)
            self._remember(command, obs.image)
            return command
        self.cycles += 1
        stuck = self._stuck(obs.image)
        geometry = self._localise(obs.image)
        if stuck and self.last_edge is not None:
            self.penalty[self.last_edge] = self.penalty.get(self.last_edge, 0.0) + BLOCKED_PENALTY
            self.penalty[self.last_edge[::-1]] = self.penalty[self.last_edge]
            if self.verbose:
                print(f"  blocked on edge {self.last_edge}: re-planning")
        command = self._decide(obs.image, geometry, stuck)
        self._remember(command, obs.image)
        return command

    def hud(self) -> list[str]:
        if self.node is None:
            return ["VGGT agent"]
        cost = f"{self.plan.cost:.0f}" if self.plan else "-"
        return [
            f"{self.mode}  node {self.node}  overlap {self.match:.2f}",
            f"plan {cost} ticks, {len(self.plan.nodes) if self.plan else 0} nodes",
        ]

    def panel(self) -> list[tuple[np.ndarray, str, tuple[int, int, int]]]:
        if self.node is None:
            return []
        tiles = [(self.image(self.node), f"localised: node {self.node}", (76, 209, 132))]
        if self.plan and len(self.plan.nodes) > 2 and self.plan.nodes[-2] >= 0:
            tiles.append((self.image(self.plan.nodes[-2]), "goal anchor", (245, 177, 76)))
        return tiles

    # -- goal

    def _place_goal(self, targets: list[np.ndarray]) -> list[tuple[int, np.ndarray]]:
        """Goal edges: (node, goal pose in the node's frame), from VGGT on (target view v,
        node) pairs. View v is the goal seen at goal yaw + v * 90 degrees."""
        descriptors = self.retriever.describe(targets)
        pairs: list[tuple[int, int]] = []
        for v, d in enumerate(descriptors):
            for node in np.argsort(-(self.map.descriptors @ d))[:GOAL_RETRIEVE]:
                pairs.append((v, int(node)))
        scored: list[tuple[float, int, np.ndarray]] = []
        for start in range(0, len(pairs), PAIR_BATCH):
            chunk = pairs[start : start + PAIR_BATCH]
            results = self.geometry.geometry_batch(
                [[targets[v], self.image(n)] for v, n in chunk],
                heights=[[TARGET_CAMERA_HEIGHT_M, CAMERA_HEIGHT_M]] * len(chunk),
            )
            for (v, node), g in zip(chunk, results, strict=True):
                if not np.isfinite(g.scale):
                    continue
                overlap = min(g.overlap[1], g.overlap_back[1])
                node_in_view = g.poses[1]
                if not self._scans_fit(g):
                    continue
                goal_in_view = np.array([0.0, 0.0, -v * math.pi / 2])
                goal_in_node = se2_compose(se2_inverse(node_in_view), goal_in_view)
                scored.append((overlap, node, goal_in_node))
        scored.sort(key=lambda s: -s[0])
        best: dict[int, tuple[float, np.ndarray]] = {}
        for overlap, node, t in scored:
            if node not in best and overlap >= 0.1:
                best[node] = (overlap, t)
        group = self._largest_group(best)
        edges: list[tuple[int, np.ndarray]] = []
        for node in sorted(group, key=lambda n: -best[n][0])[:GOAL_ANCHORS]:
            edges.append((node, best[node][1]))
            if self.verbose:
                overlap, t = best[node]
                print(f"  goal anchor node {node}: overlap {overlap:.2f}, goal at {np.round(t, 2)}")
        if self.verbose and len(group) < len(best):
            print(f"  goal: dropped anchors far from the rest: {sorted(set(best) - group)}")
        return edges

    def _largest_group(self, anchors: dict[int, tuple[float, np.ndarray]]) -> set[int]:
        """The anchors that sit together in the graph (within ``GOAL_GROUP_HOPS`` of one
        another, transitively), heaviest group by summed overlap. True anchors surround the
        goal; texture look-alikes elsewhere in the maze fall in groups of their own."""
        nodes = list(anchors)
        parent = {n: n for n in nodes}

        def root(n: int) -> int:
            while parent[n] != n:
                parent[n] = parent[parent[n]]
                n = parent[n]
            return n

        for a in nodes:
            near = self.map.neighbours(a, GOAL_GROUP_HOPS)
            for b in nodes:
                if b in near:
                    parent[root(a)] = root(b)
        groups: dict[int, set[int]] = {}
        for n in nodes:
            groups.setdefault(root(n), set()).add(n)
        if not groups:
            return set()
        return max(groups.values(), key=lambda g: sum(anchors[n][0] for n in g))

    @staticmethod
    def _scans_fit(g: Geometry, agree: float = LOC_SCAN_AGREE) -> bool:
        """Whether the wall scans of frames 0 and 1 fit together at VGGT's relative pose."""
        a, c = scan_agreement(g.horizon[0], g.horizon[1], g.poses[1], g.bearings)
        return a >= agree and c <= LOC_SCAN_CONTRADICT

    def _measure_goal(
        self, image: np.ndarray, planned_goal: np.ndarray
    ) -> tuple[np.ndarray, float] | None:
        """The goal pose in the robot's frame and the scan fit (0..1): the robot's wall scan
        aligned with the 360 degree scan of the four target views (``ScanMatcher``), started
        from where the map puts the goal and from VGGT's best single target view."""
        if self.goal_scan is None:
            return None
        guesses = [se2_inverse(planned_goal)]  # the robot in the goal's frame
        results = self.geometry.geometry_batch(
            [[image, t] for t in self.targets],
            heights=[[CAMERA_HEIGHT_M, TARGET_CAMERA_HEIGHT_M]] * len(self.targets),
        )
        best = max(
            range(len(results)),
            key=lambda v: min(results[v].overlap[1], results[v].overlap_back[1]),
        )
        g = results[best]
        if np.isfinite(g.poses[1]).all():
            goal_here = se2_compose(g.poses[1], np.array([0.0, 0.0, -best * math.pi / 2]))
            guesses.append(se2_inverse(goal_here))
        scan = self.goal_scan.scan(image)
        # Earlier docking scans, moved into the robot's frame by dead reckoning: a single
        # 120 degree view of a corridor fixes nothing along it.
        combined = [scan]
        for points, at, goal_odom in self.dock_scans[-DOCK_HISTORY:]:
            rel = se2_between(self.odom, at)
            combined.append(_move_points(points, rel))
            if goal_odom is not None:
                guesses.append(se2_inverse(se2_between(self.odom, goal_odom)))
        self.dock_aligned = np.concatenate(combined)  # the scan the measurement rests on
        robot_in_goal, fit = self.goal_scan.align(self.dock_aligned, guesses)
        if fit < DOCK_FIT and len(combined) > 1:
            # Dead reckoning may have slipped: the current view alone.
            alone, alone_fit = self.goal_scan.align(scan, guesses)
            if alone_fit > fit:
                robot_in_goal, fit = alone, alone_fit
                self.dock_aligned = scan
        goal_here = se2_inverse(robot_in_goal)
        trusted = fit >= DOCK_FIT
        self.dock_scans.append(
            (scan, self.odom.copy(), se2_compose(self.odom, goal_here) if trusted else None)
        )
        return goal_here, fit

    # -- localisation

    def _localise(self, image: np.ndarray) -> Geometry | None:
        """Updates (node, pose) and returns the VGGT geometry of the winning pair (frame 0 is
        the current view), or None when no candidate was trusted."""
        d = self.retriever.describe([image])[0]
        similarity = self.map.descriptors @ d
        candidates = [int(n) for n in np.argsort(-similarity)[:LOC_RETRIEVE]]
        prior: set[int] = set()
        if self.expected is not None:
            near = sorted(self.map.neighbours(self.expected, 1), key=lambda n: -similarity[n])[
                :LOC_PRIOR
            ]
            prior = set(near) | {self.expected}
        for n in sorted(prior, key=lambda n: -similarity[n]):
            if n not in candidates and len(candidates) < LOC_RETRIEVE + LOC_PRIOR:
                candidates.append(n)
        results = self.geometry.geometry_batch([[image, self.image(n)] for n in candidates])
        near: set[int] = set()
        if self.node is not None:
            near = self.map.neighbours(self.node, LOC_NEAR_HOPS)
            if self.expected is not None:
                near |= self.map.neighbours(self.expected, LOC_NEAR_HOPS)
        best: tuple[float, int, Geometry] | None = None
        for n, g in zip(candidates, results, strict=True):
            if not np.isfinite(g.scale) or not self._scans_fit(g):
                continue
            overlap = min(g.overlap[1], g.overlap_back[1])
            if near and n not in near and overlap < LOC_JUMP_OVERLAP:
                continue  # a jump across the maze needs stronger evidence than this
            score = overlap + (PRIOR_BONUS if n in prior else 0.0)
            if best is None or score > best[0]:
                best = (score, n, g)
        if best is None or best[0] < LOC_MIN_OVERLAP:
            # Not recognised: keep the odometry estimate from the commands since the last fix.
            self.match = 0.0 if best is None else best[0]
            if self.verbose:
                print(f"  localisation weak ({self.match:.2f}); dead reckoning")
            return results[0] if results and np.isfinite(results[0].scale) else None
        score, node, g = best
        self.node = node
        self.pose = se2_inverse(g.poses[1])  # robot in the node's frame
        self.match = score
        return g

    # -- deciding

    def _decide(self, image: np.ndarray, g: Geometry | None, stuck: bool) -> tuple[Action, int]:
        if self.node is None:
            self.mode = "searching"
            return Action.LEFT, 15  # look around until something is recognised

        if stuck:
            return Action.BACKWARD, 3

        self.plan = self.map.plan(self.node, self.pose, self.goal_edges, self.penalty)
        if self.plan is None:
            self.mode = "no route"
            return Action.LEFT, 10

        # Plan points in the robot's frame.
        robot_in_start = self.pose
        points = [se2_between(robot_in_start, p) for p in self.plan.poses]
        remaining = _route_length(points)
        if self.verbose:
            print(
                f"cycle {self.cycles}: node {self.node} overlap {self.match:.2f} "
                f"pose {np.round(self.pose, 2)} plan {self.plan.cost:.0f} ticks "
                f"{remaining:.2f} m, {len(self.plan.nodes)} nodes"
            )

        if remaining < DOCK_RANGE_M or self.mode == "docking":
            command = self._dock(image, points[-1])
            if command is not None:
                return command

        self.mode = "driving"
        return self._drive(points, g)

    def _drive(self, points: list[np.ndarray], g: Geometry | None) -> tuple[Action, int]:
        """Aim at the farthest plan point in clear line of sight, turn to it, drive to it."""
        target_index = None
        travelled = 0.0
        for k in range(1, len(points)):
            travelled += float(np.hypot(*(points[k][:2] - points[k - 1][:2])))
            if travelled > LOOKAHEAD_M:
                break
            p = points[k][:2]
            if np.hypot(*p) < 0.04:
                continue
            if not _close_to_segment(points[1:k], p):
                break
            visible = line_of_sight(g, 0, p) if g is not None else None
            if visible is True:
                target_index = k
            elif visible is False:
                break
        if target_index is None:
            # Nothing confirmed clear: take the next plan point that is not underfoot.
            target_index = next(
                (k for k in range(1, len(points)) if np.hypot(*points[k][:2]) >= 0.04),
                len(points) - 1,
            )
        target = points[target_index]
        node = self.plan.nodes[target_index] if self.plan else -1
        prev = self.plan.nodes[target_index - 1] if self.plan and target_index > 0 else -1
        self.last_edge = (prev, node) if prev >= 0 and node >= 0 else None
        self.expected = node if node >= 0 else self.expected

        bearing = math.atan2(target[1], target[0])
        distance = float(np.hypot(target[0], target[1]))
        turn = _ticks(bearing, ANGULAR_PER_TICK)
        forward = min(_ticks(distance, LINEAR_PER_TICK), _ticks(MAX_FORWARD_M, LINEAR_PER_TICK))
        if abs(bearing) > math.radians(60):
            # Facing well away: turn, then look again before committing to a straight line.
            return (Action.LEFT if bearing > 0 else Action.RIGHT), turn
        if turn >= MIN_TURN_TICKS:
            if forward > 0:
                self.queue.append((Action.FORWARD, forward))
            return (Action.LEFT if bearing > 0 else Action.RIGHT), turn
        if forward > 0:
            return Action.FORWARD, forward
        return Action.LEFT, 1

    def _dock(self, image: np.ndarray, planned_goal: np.ndarray) -> tuple[Action, int] | None:
        """Final approach on the goal measured directly (``_measure_goal``). Each docking
        decision measures, then drives onto the goal and turns to its heading in one go; the
        next decision measures again, and the robot checks in only when a measurement taken
        after its last move says it is there. Returns None to keep following the route."""
        measured = self._measure_goal(image, planned_goal)
        goal, source = planned_goal, "map"
        if measured is not None and measured[1] >= DOCK_FIT:
            goal, source = measured[0], "scan"
        distance = float(np.hypot(goal[0], goal[1]))
        if source == "map" and distance > 0.25 and self.dock_cycles == 0:
            return None
        self.mode = "docking"
        self.dock_cycles += 1
        heading_error = math.degrees(goal[2])
        if self.verbose:
            fit = f"{measured[1]:.2f}" if measured is not None else "-"
            print(
                f"  dock {self.dock_cycles}: goal ({source}, fit {fit}) at "
                f"{np.round(goal, 3)}  {distance:.3f} m, heading {heading_error:.1f} deg"
            )
        if self.dock_cycles > MAX_DOCK_CYCLES:
            # Out of docking cycles: face the goal heading as best known, then check in.
            turn = _ticks(goal[2], ANGULAR_PER_TICK)
            if turn and distance <= 0.3:
                self.queue.append((Action.CHECKIN, 1))
                return (Action.LEFT if goal[2] > 0 else Action.RIGHT), turn
            return Action.CHECKIN, 1
        if source == "scan" and distance < CHECKIN_M and abs(heading_error) < ARRIVE_DEG:
            if self._confirmed():
                return Action.CHECKIN, 1
            # There by this measurement alone: look from another heading, and the next
            # measurement turns back and must agree with this one.
            return Action.LEFT, CONFIRM_TURN_TICKS
        if source == "map" and distance <= 0.15 and self.looked < LOOK_AROUND_MAX:
            # Where the map puts the goal, but the scans do not confirm it: a wrong fix looks
            # just like this, so look around (a little) before trusting the map.
            self.looked += 1
            return Action.LEFT, LOOK_AROUND_TICKS
        command = self._drive_onto(goal, distance)
        if (
            command is None
            and source == "map"
            and self.trust_map_goal
            and self.looked >= LOOK_AROUND_MAX
            and abs(heading_error) < ARRIVE_DEG
        ):
            return Action.CHECKIN, 1  # tracked onto the map's goal; the scans add nothing
        if command is None:
            # Already where the goal is believed to be. Only a scan measurement may check in
            # (above); on the map's word alone, look again from another heading.
            return Action.LEFT, CONFIRM_TURN_TICKS
        return command

    def _confirmed(self) -> bool:
        """Whether the latest goal measurement agrees with an earlier one taken from another
        pose: a wrong scan alignment (a corridor, a symmetric junction) can fit perfectly, but
        two from different places rarely land on the same wrong goal."""
        if not self.dock_scans or self.dock_scans[-1][2] is None:
            return False
        _, at, latest = self.dock_scans[-1]
        for _, before, goal in self.dock_scans[:-1]:
            if (
                goal is None
                or np.hypot(*(before[:2] - at[:2])) + abs(wrap(before[2] - at[2])) * 0.2 < 0.05
            ):
                continue  # unmeasured, or taken from (nearly) the same pose
            d = se2_between(goal, latest)
            if np.hypot(d[0], d[1]) < AGREE_M and abs(math.degrees(d[2])) < AGREE_DEG:
                return True
        return False

    def _drive_onto(self, goal: np.ndarray, distance: float) -> tuple[Action, int] | None:
        """Commands that end on ``goal`` (in the robot's frame) facing its heading: turn,
        drive straight (backwards if the goal is behind), turn. The first is returned, the
        rest queued."""
        steps: list[tuple[Action, int]] = []
        facing = 0.0  # heading after the moves so far, in the robot's current frame
        if distance >= ARRIVE_M:
            bearing = math.atan2(goal[1], goal[0])
            forward = Action.FORWARD
            if abs(bearing) > math.radians(100):  # behind: reverse rather than turn around
                bearing, forward = wrap(bearing + math.pi), Action.BACKWARD
            turn = _ticks(bearing, ANGULAR_PER_TICK)
            if turn:
                steps.append((Action.LEFT if bearing > 0 else Action.RIGHT, turn))
                facing = math.copysign(turn * ANGULAR_PER_TICK, bearing)
            steps.append((forward, max(1, _ticks(distance, LINEAR_PER_TICK))))
        final = wrap(goal[2] - facing)
        turn = _ticks(final, ANGULAR_PER_TICK)
        if turn:
            steps.append((Action.LEFT if final > 0 else Action.RIGHT, turn))
        if not steps:
            return None
        self.queue.extend(steps[1:])
        return steps[0]

    # -- bookkeeping

    def _remember(self, command: tuple[Action, int] | Action, image: np.ndarray) -> None:
        """Dead reckoning between fixes, and the frame a stuck check compares against."""
        if isinstance(command, Action):
            command = (command, 1)
        action, ticks = command
        self.last_command = command
        self.prev_gray = _small_gray(image)
        motion = np.zeros(3)
        if action == Action.FORWARD:
            motion[0] = ticks * LINEAR_PER_TICK
        elif action == Action.BACKWARD:
            motion[0] = -ticks * LINEAR_PER_TICK
        elif action == Action.LEFT:
            motion[2] = ticks * ANGULAR_PER_TICK
        elif action == Action.RIGHT:
            motion[2] = -ticks * ANGULAR_PER_TICK
        self.pose = se2_compose(self.pose, motion)
        self.odom = se2_compose(self.odom, motion)

    def _stuck(self, image: np.ndarray) -> bool:
        if self.last_command is None or self.prev_gray is None:
            return False
        action, ticks = self.last_command
        if action not in (Action.FORWARD, Action.BACKWARD) or ticks < 3:
            return False
        diff = float(np.abs(_small_gray(image) - self.prev_gray).mean())
        return diff < STUCK_DIFF


def _move_points(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return points @ np.array([[c, -s], [s, c]]).T + pose[:2]


def _small_gray(image: np.ndarray) -> np.ndarray:
    return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (64, 48)).astype(np.float32)


def _route_length(points: list[np.ndarray]) -> float:
    return float(
        sum(np.hypot(*(b[:2] - a[:2])) for a, b in zip(points[:-1], points[1:], strict=True))
        + np.hypot(*points[0][:2])
    )


def _close_to_segment(between: list[np.ndarray], end: np.ndarray) -> bool:
    """Whether every plan point skipped over lies near the straight line from the robot."""
    length = float(np.hypot(*end))
    if length < 1e-6:
        return True
    direction = end / length
    for p in between:
        q = p[:2]
        along = float(q @ direction)
        lateral = abs(float(q[0] * direction[1] - q[1] * direction[0]))
        if (
            lateral > PATH_DEVIATION_M
            or along < -PATH_DEVIATION_M
            or along > length + PATH_DEVIATION_M
        ):
            return False
    return True


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", help="exploration data directory (default: download/record)")
    parser.add_argument(
        "--subsample", type=int, default=0, help="map node every Nth frame (0: keyframes)"
    )
    parser.add_argument("--verbose", action="store_true", help="print every decision")
    args = parser.parse_args()
    cli.apply_maze_size(args)

    challenge = cli.challenge(args)
    agent = VGGTAgent(
        cli.exploration_data(args, args.data),
        cache_dir=cli.cache_dir(args),
        subsample=args.subsample,
        verbose=args.verbose,
    )
    run(agent, challenge, **cli.run_options(args))
