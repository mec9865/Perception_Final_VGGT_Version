"""
The floor agent: plans on a metric map of the maze and follows the route by watching the
floor, then docks on the goal like the VGGT agent.

    uv run source/evaluate.py --seeds 7 --size 41 --agent floor    # headless, scored
    uv run source/floor_agent.py --local 7 --size 41                # with the viewer

Before the session (no clock): the VGGT agent's map (for placing the goal) and the floor map
(``floor_nav.FloorNav``): every exploration frame tracked in the spawn frame from floor tiles
and walls, the maze's 0.2 m lattice and the floor mosaic.

``setup``: VGGT places the goal relative to exploration frames (``VGGTAgent._place_goal``);
their tracked poses put it in the spawn frame. The route: A* on the lattice, straightened
into any-angle segments, costed in ticks.

``act``: the live frame goes through the same tracker as the exploration frames, against
the exploration floor mosaic, with the last command as its motion prior; commands are at
most ``CHUNK_TICKS`` long so the tracker's motion window covers them. Turn to the next
waypoint, drive to it, next. Near the goal, dock as the VGGT agent does.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cli
import cv2
import floor_map as fm
import numpy as np
from floor_nav import FloorNav
from grid_map import _clear
from vggt_agent import DOCK_FIT, VGGTAgent, load_models
from vggt_geometry import (
    FLOOR_COLOURS,
    FLOOR_TOLERANCE,
    VGGTGeometry,
    se2_between,
    se2_compose,
    se2_inverse,
    wrap,
)
from vggt_map import ANGULAR_PER_TICK, LINEAR_PER_TICK, Retriever
from vis_nav_sdk import Action, Observation, SessionInfo, run

CHUNK_TICKS = 5  # longest command between tracked frames (the tracker's window is 0.2 m)
WAYPOINT_M = 0.04  # a waypoint this close is reached
TURN_FIRST_DEG = 2.0  # turn to face the waypoint when off by more than this (1 tick: 3.4)
OFF_ROUTE_M = 0.10  # re-plan when this far from the route segment being followed
BLOCKED_M = 0.01  # a forward command that moved less than this was blocked
NO_FLOOR = 0.05  # floor share of the image's bottom quarter below which a wall fills the view
DOCK_ROUTE_M = 0.6  # remaining route length at which docking takes over
GOAL_CLUSTER_M = 0.25  # goal estimates this close together are one place
DOCK_SCAN_GATE_M = 0.2  # docking scans farther than this from the map's goal are ignored
DOCK_SCAN_GATE_DEG = 15.0  # ... or whose goal heading differs from the map's by more
DOCK_STALL_M = 0.03  # a docking scan this unchanged after a move chases a phantom ...
DOCK_STALL_MOVE_M = 0.1  # ... when the move was at least this long
DOCK_STRICT_GATE_M = 0.15  # the gate after such a stall
DOCK_FLAT_SHIFT_M = 0.12  # a docking scan slid this far along a direction ...
DOCK_FLAT_DROP = 0.15  # ... losing less fit than this does not fix the goal that way (TUNE)
# Floor goal candidates are scored by wall fit + look (``FloorNav.locate_goal``): the true goal
# scored 1.32-1.55 on local mazes 7-9 and both practice maps, the best wrong place 0.94-1.24.
GOAL_SCORE_MIN = 0.8  # candidates scoring less are dropped
GOAL_SCORE_SURE = 1.25  # a candidate scoring this much stands on its own  TUNE
GOAL_SCORE_MARGIN = 0.1  # ... and overrules VGGT's place only when this much better
GOAL_NEAR_VGGT_M = 0.5  # floor candidates this close to VGGT's goal refine it
GOAL_REACH_CHECKED = 8  # best floor candidates checked for a route from the spawn
GOAL_POLISH_BELOW = 0.8  # a goal whose walls agree less with the views' is polished  TUNE
GOAL_POLISH_GAIN = 0.1  # ... to a pose nearby agreeing at least this much more
# Corners are cut by a chord driven as arc ticks (FORWARD|LEFT: 0.03 m and 0.06 rad in one
# tick), so the turn overlaps the driving.
ARC_MIN_TURN = 0.2  # rad: smaller bends are driven as they are
ARC_MAX_CUT = 0.4  # metres from the corner where a chord may start or end
ARC_MIN_CUT = 0.06
ARC_CLEARANCE = 0.15  # metres a chord keeps from the map's walls (robot: ~0.12 sides)


def _ticks(amount: float, per_tick: float) -> int:
    return int(round(abs(amount) / per_tick))


def fuse_goals(goals: list[np.ndarray]) -> np.ndarray | None:
    """The goal pose most estimates agree on: the largest group within ``GOAL_CLUSTER_M`` of
    one estimate, averaged (circular mean for the heading). Earlier entries win ties."""
    if not goals:
        return None
    arr = np.array(goals)
    best: np.ndarray | None = None
    for g in arr:
        members = arr[np.hypot(*(arr[:, :2] - g[:2]).T) < GOAL_CLUSTER_M]
        if best is None or len(members) > len(best):
            best = members
    yaw = math.atan2(np.sin(best[:, 2]).mean(), np.cos(best[:, 2]).mean())
    return np.array([*best[:, :2].mean(axis=0), yaw])


class FloorAgent(VGGTAgent):
    MAP_EDGES = False  # the VGGT map only recognises places; the floor map plans
    trust_map_goal = True  # tracked to about 2 cm on the floor; the goal placed to about 1 cm
    max_steps: int | None = None  # ticks a session may use before checking in (None: no cap)
    record_dir: Path | None = None  # where to save tracked frames (``_record``)

    def __init__(
        self,
        data_dir: Path,
        *,
        cache_dir: Path = Path("cache"),
        subsample: int = 0,
        verbose: bool = False,
        models: tuple[VGGTGeometry, Retriever] | None = None,
    ) -> None:
        super().__init__(
            data_dir, cache_dir=cache_dir, subsample=subsample, verbose=verbose, models=models
        )
        self.floor = FloorNav.build(data_dir, cache_dir, verbose)
        self._reset_floor()

    def _reset_floor(self) -> None:
        self.goal: np.ndarray | None = None  # spawn frame
        # Waypoints still ahead (spawn frame), each with the turn of the corner a chord ending
        # there cuts (0: a straight leg).
        self.route: list[tuple[np.ndarray, float]] = []
        self.leg_start = np.zeros(2)
        self.track = fm.TrackState()
        self.here = np.zeros(3)  # robot pose, spawn frame
        self.sent: tuple[Action, int] | None = None  # command whose motion the frame shows
        self.last_step: int | None = None  # the session's tick count at the last frame
        self.tracking = True
        self.dock_last: np.ndarray | None = None  # last docking scan's goal, robot frame
        self.dock_moved = 0.0  # metres commanded since that scan
        self.dock_gate = DOCK_SCAN_GATE_M
        self.placed_goal: np.ndarray | None = None  # the goal as setup placed it
        self.recorded = 0
        if self.record_dir is not None:
            # setup runs again after the SDK's pre-flight check: start the record afresh.
            (self.record_dir / "track.jsonl").unlink(missing_ok=True)
            (self.record_dir / "routes.jsonl").unlink(missing_ok=True)

    # -- Agent

    def setup(self, info: SessionInfo) -> None:
        super().setup(info)
        self._reset_floor()
        goals = []
        for node, goal_in_node in self.goal_edges:
            n = self.map.nodes[node]
            goals.append(se2_compose(self.floor.frame_pose(n.trajectory, n.index), goal_in_node))
        self.goal = self._refine_goal(fuse_goals(goals))
        if self.goal is not None:
            self.goal = self._polish_goal(self.goal)
        self.placed_goal = None if self.goal is None else self.goal.copy()
        self.track = fm.TrackState(mosaic=self.floor.mosaic.copy())
        if self.record_dir is not None:
            try:
                self._record_session(info)
            except (OSError, TypeError, ValueError, AttributeError, cv2.error) as exc:
                print(f"recording the session failed: {exc}")  # never stop the run
        if self.goal is not None:
            self._replan()
        if self.verbose:
            print(f"goal estimates (spawn frame): {[np.round(g, 2).tolist() for g in goals]}")
            print(f"goal: {None if self.goal is None else np.round(self.goal, 3)}")

    def _refine_goal(self, vggt_goal: np.ndarray | None) -> np.ndarray | None:
        """The goal from the target views' floor and wall scan against the floor map
        (``FloorNav.locate_goal``, centimetres when right), checked against VGGT's: the floor
        fit nearest VGGT's goal, unless one elsewhere scores clearly better on walls and
        appearance (VGGT finds few anchors where the views look down long corridors)."""
        try:
            candidates = self.floor.locate_goal(self.targets)
        except (ValueError, IndexError, cv2.error):
            candidates = []  # the SDK's pre-flight setup passes junk frames
        scored = [(c[0], c[1] + c[3], c[1], c[3]) for c in candidates]
        scored = [c for c in scored if c[1] >= GOAL_SCORE_MIN]
        # The goal is in the maze and the maze is connected: a place no route reaches from
        # the spawn is a look-alike off the map (maze 9's mirror image, on a map with a
        # flipped trajectory, held a run against a wall for 7000 ticks).
        scored = [c for c in scored[:GOAL_REACH_CHECKED] if self._reachable(c[0])]
        if vggt_goal is not None and not self._reachable(vggt_goal):
            if self.verbose:
                print(f"goal: VGGT's {np.round(vggt_goal, 2).tolist()} is unreachable, dropped")
            vggt_goal = None
        if self.verbose:
            shown = [(np.round(c[0], 2).tolist(), *np.round(c[1:], 2).tolist()) for c in scored[:5]]
            print(f"floor goal candidates (pose, score, wall, look): {shown}")
        if not scored:
            return vggt_goal
        top = scored[0]
        sure = top[1] >= GOAL_SCORE_SURE
        if vggt_goal is None:
            return top[0] if sure else None
        near = [c for c in scored if np.hypot(*(c[0][:2] - vggt_goal[:2])) < GOAL_NEAR_VGGT_M]
        if near and not (sure and top[1] > near[0][1] + GOAL_SCORE_MARGIN):
            return near[0][0]
        return top[0] if sure else vggt_goal

    def _reachable(self, goal: np.ndarray) -> bool:
        """Whether the floor map has a route from the spawn to ``goal``."""
        try:
            return self.floor.grid.plan(np.zeros(3), goal) is not None
        except (ValueError, IndexError):
            return False

    def _polish_goal(self, goal: np.ndarray) -> np.ndarray:
        """The goal moved to where the map's walls agree with the target views, only when
        they agree poorly where it is: placed well (0.87-0.90 on local and practice mazes),
        VGGT's centimetres beat the scans' (polishing would move them 2-6 cm)."""
        try:
            polished, score, own = self.floor.polish_goal(self.targets, goal)
        except (ValueError, IndexError, cv2.error):
            return goal  # the SDK's pre-flight setup passes junk frames
        if self.verbose:
            print(
                f"goal polish: walls agree {own:.2f} there, {score:.2f} at {np.round(polished, 3)}"
            )
        if own < GOAL_POLISH_BELOW and score >= own + GOAL_POLISH_GAIN:
            return polished
        return goal

    def _largest_group(self, anchors: dict[int, tuple[float, np.ndarray]]) -> set[int]:
        """Goal anchors that agree on where the goal is in the spawn frame (within
        ``GOAL_CLUSTER_M``), the group with the most summed overlap. Look-alikes elsewhere
        in the maze put the goal somewhere else."""
        where = {}
        for node, (_, goal_in_node) in anchors.items():
            n = self.map.nodes[node]
            pose = self.floor.frame_pose(n.trajectory, n.index)
            where[node] = se2_compose(pose, goal_in_node)[:2]
        best: set[int] = set()
        best_weight = -1.0
        for node in anchors:
            group = {m for m in anchors if np.hypot(*(where[m] - where[node])) < GOAL_CLUSTER_M}
            weight = sum(anchors[m][0] for m in group)
            if weight > best_weight:
                best, best_weight = group, weight
        return best

    def act(self, obs: Observation) -> Action | tuple[Action, int]:
        """``_act``, within ``max_steps`` ticks for the session: once they are spent the
        robot checks in where it is, and the last command is cut to fit."""
        if self.max_steps is not None and obs.step >= self.max_steps:
            if self.verbose:
                print(f"step cap: {obs.step} ticks used, checking in")
            return Action.CHECKIN
        self._account(obs.step)
        command = self._act(obs)
        if self.max_steps is not None and isinstance(command, tuple):
            action, ticks = command
            command = (action, max(1, min(ticks, self.max_steps - obs.step)))
            if self.sent is not None and self.sent[0] == action:
                self.sent = command
        return command

    def _account(self, step: int) -> None:
        """Make ``sent`` what the session actually applied. When the connection drops, the
        SDK hands back the resumed state, and the step may not have been applied: tracking
        it as done put midterm attempt 26 a corridor off. Missing ticks go back on the
        queue."""
        last, self.last_step = self.last_step, step
        if last is None or self.sent is None or self.goal is None:
            return
        action, ticks = self.sent
        applied = max(0, step - last)
        if applied >= ticks:
            return
        if self.verbose:
            print(f"  {action.name} x{ticks} applied {applied} ticks: re-sending the rest")
        self.queue.insert(0, (action, ticks - applied))
        self.sent = (action, applied) if applied else None

    def _act(self, obs: Observation) -> Action | tuple[Action, int]:
        if self.goal is None:
            return super().act(obs)
        self._observe(obs.image)
        if self.queue:
            command = self.queue.pop(0)
            return self._send(command, obs.image)
        self.cycles += 1
        goal_here = se2_between(self.here, self.goal)
        remaining = self._remaining()
        if self.verbose:
            print(
                f"cycle {self.cycles}: at {np.round(self.here, 3)} ({self.mode}) "
                f"route {remaining:.2f} m, {len(self.route)} waypoints"
            )
        # Docking drives straight at the goal, so it takes over only on the route's last
        # straight leg: cutting fa948's last corner spun the robot 55 degrees unseen.
        if self.mode == "docking" or (remaining < DOCK_ROUTE_M and len(self.route) <= 1):
            command = self._dock(obs.image, goal_here)
            if command is not None:
                # Tracked on the floor to the end, in CHUNK_TICKS pieces (``_send``): dead
                # reckoning missed a wall clipped while reversing onto the goal (fa948).
                return self._send(command, obs.image)
        self.mode = "driving"
        return self._send(self._drive_route(), obs.image)

    def hud(self) -> list[str]:
        return [f"{self.mode}  at {np.round(self.here, 2)}", f"route {self._remaining():.2f} m"]

    def panel(self) -> list:
        return []

    # -- tracking

    def _measure_goal(self, image: np.ndarray, planned_goal: np.ndarray):
        """The docking scan, checked against the map: along a straight corridor the wall
        scan fits anywhere, and a robot following such a fit backs away after a phantom.
        Measurements far from the map's goal are dropped, and one that does not move when
        the robot does (a phantom, or a wall in the way) tightens the gate."""
        measured = super()._measure_goal(image, planned_goal)
        if measured is None:
            return None
        rel = measured[0]
        last = self.dock_last
        if (
            last is not None
            and self.dock_moved >= DOCK_STALL_MOVE_M
            and np.hypot(*(rel[:2] - last[:2])) < DOCK_STALL_M
        ):
            if self.verbose:
                print("  docking scan stalled: trusting the map's goal")
            self.dock_gate = DOCK_STRICT_GATE_M
        self.dock_last = rel.copy()
        self.dock_moved = 0.0
        # Gated against the goal as placed, not as earlier scans moved it: accepted scans
        # walked fa948's goal 33 degrees off, one 27 degree step at a time.
        placed = se2_between(self.here, self.placed_goal)
        off_m = float(np.hypot(*(rel[:2] - placed[:2])))
        off_deg = abs(math.degrees(wrap(rel[2] - placed[2])))
        if off_m > self.dock_gate or off_deg > DOCK_SCAN_GATE_DEG:
            if self.verbose:
                print(f" docking scan (fit {measured[1]:.2f}) {off_m:.2f} m {off_deg:.0f} deg off")
            return None
        if measured[1] >= DOCK_FIT:
            rel = self._constrained(rel)
            measured = (rel, measured[1])
            # The map's goal follows the accepted measurement, so later decisions made on the
            # map's word agree with it instead of turning the robot back.
            self.goal = se2_compose(self.here, rel)
        return measured

    def _constrained(self, rel: np.ndarray) -> np.ndarray:
        """The measured goal (robot frame), keeping the map's goal along any direction the
        scan does not fix: a corridor's walls fit as well slid along it, and on the
        development map a scan walked the goal 0.19 m along one, off the goal."""
        scan = self.dock_aligned
        if scan is None or len(scan) == 0:
            return rel
        robot = se2_inverse(rel)  # the robot in the goal's frame
        mapped = se2_inverse(se2_between(self.here, self.goal))
        base = self.goal_scan.fit(scan, robot, 0.03)
        flats = []
        for angle in np.arange(0.0, math.pi, math.pi / 8):
            d = np.array([math.cos(angle), math.sin(angle)])
            shifted = max(
                self.goal_scan.fit(scan, robot + np.r_[sign * DOCK_FLAT_SHIFT_M * d, 0.0], 0.03)
                for sign in (-1.0, 1.0)
            )
            flats.append((base - shifted, angle, d))
        drop, angle, d = min(flats, key=lambda f: f[0])
        if drop >= DOCK_FLAT_DROP:
            if self.verbose:
                print(f"  docking scan fixed every way (fit {base:.2f}, slid {base - drop:.2f})")
            return rel
        across = max(flats, key=lambda f: abs(math.sin(f[1] - angle)))  # perpendicular
        if across[0] < DOCK_FLAT_DROP:
            robot[:2] = mapped[:2]  # fixes neither way: the map's position
        else:
            robot[:2] += float((mapped[:2] - robot[:2]) @ d) * d
        if self.verbose:
            print(
                f"  docking scan flat along {math.degrees(angle):.0f} deg "
                f"(fit {base:.2f}, slid {base - drop:.2f}): the map's goal along it"
            )
        return se2_inverse(robot)

    def _send(self, command, image: np.ndarray):
        if isinstance(command, Action):
            command = (command, 1)
        action, ticks = command
        if self.tracking and action != Action.CHECKIN and ticks > CHUNK_TICKS:
            self.queue.insert(0, (action, ticks - CHUNK_TICKS))
            command = (action, CHUNK_TICKS)
        self.sent = command
        self._remember(command, image)
        return command

    def _observe(self, image: np.ndarray) -> None:
        """Move ``here`` by the last command: tracked on the floor while driving, dead
        reckoned once docking has taken over."""
        motion = np.zeros(2)  # forward metres, turn radians
        if self.sent is not None:
            motion = _motion(*self.sent)
        if motion[0] and self._stuck(image):
            motion[0] = 0.0  # the image did not change: a wall stopped the robot
        if motion[0] > 0 and _floor_share(image) < NO_FLOOR:
            # Nothing but wall in view: closer than the camera sees the floor, so no forward
            # move went anywhere. With neither floor nor walls to track, the tracker took the
            # commands as driven and drove the development map's robot 1.8 m through a wall.
            motion[0] = 0.0
        # Motion that happened (not merely commanded): a blocked robot's docking scan rightly
        # stays the same, and only a moving one's must change.
        if not self.tracking:
            self.here = se2_compose(self.here, np.array([motion[0], 0.0, motion[1]]))
            self.dock_moved += abs(float(motion[0]))
            return
        before = self.here.copy()
        fm.step(self.track, image, command=(float(motion[0]), float(motion[1])))
        self.here = self.track.pose.copy()
        if self.record_dir is not None:
            self._record(image, motion)
        self.dock_moved += float(np.hypot(*(self.here[:2] - before[:2])))
        forward = self.sent is not None and self.sent[0] & Action.FORWARD and self.sent[1] >= 3
        if forward and np.hypot(*(self.here[:2] - before[:2])) < BLOCKED_M:
            if self.verbose:
                print("  blocked: re-planning")
            self._replan()
            self.queue.append((Action.BACKWARD, 2))

    def _record_session(self, info: SessionInfo) -> None:
        """The session as setup saw it (``--record-frames``): its info, the four target
        views, and where the goal was placed (spawn frame)."""
        camera, limits = info.camera, info.limits
        record = {
            "session_id": info.session_id,
            "challenge": info.challenge,
            "camera": {
                "width": camera.width,
                "height": camera.height,
                "intrinsic_matrix": np.asarray(camera.intrinsic_matrix).tolist(),
            },
            "limits": {k: getattr(limits, k) for k in vars(limits)},
            "goal_spawn_frame": None if self.goal is None else self.goal.round(4).tolist(),
        }
        (self.record_dir / "session.json").write_text(
            json.dumps(record, indent=1, default=str), encoding="utf-8"
        )
        names = ("front", "left", "back", "right")
        for k, image in enumerate(info.targets):
            cv2.imwrite(str(self.record_dir / f"target_{k}_{names[k]}.png"), image)

    def _record(self, image: np.ndarray, motion: np.ndarray) -> None:
        """Every tracked frame with the motion it was tracked with, for replaying the tracker
        offline (``--record-frames``): the server gives no truth to compare with."""
        n = self.recorded
        self.recorded += 1
        cv2.imwrite(str(self.record_dir / f"{n:05d}.png"), image)
        line = {
            "frame": n,
            "cycle": self.cycles,
            "mode": self.mode,
            "motion": [float(motion[0]), float(motion[1])],
            "sent": None if self.sent is None else [int(self.sent[0]), self.sent[1]],
            "pose": [round(float(v), 4) for v in self.here],
        }
        with open(self.record_dir / "track.jsonl", "a", encoding="utf-8") as out:
            out.write(json.dumps(line) + "\n")

    # -- route

    def _replan(self) -> None:
        self.queue.clear()
        planned = self.floor.grid.plan(self.here, self.goal)
        if planned is None:
            # Off the map's known free space: head straight for the goal.
            self.route = [(self.goal[:2].copy(), 0.0)]
        else:
            self.route = self._cut_corners(planned[0])
            if self.verbose:
                print(f"  route: {planned[1]:.0f} ticks before arcs, {len(self.route)} waypoints")
        self.leg_start = self.here[:2].copy()
        if self.record_dir is not None:
            line = {
                "frame": self.recorded,
                "cycle": self.cycles,
                "from": [round(float(v), 4) for v in self.here],
                "goal": [round(float(v), 4) for v in self.goal],
                "waypoints": [[round(float(v), 4) for v in w[:2]] for w, _ in self.route],
                "planned": planned is not None,
            }
            with open(self.record_dir / "routes.jsonl", "a", encoding="utf-8") as out:
                out.write(json.dumps(line) + "\n")

    def _cut_corners(self, points: list[np.ndarray]) -> list[tuple[np.ndarray, float]]:
        """Waypoints after ``points[0]`` (the robot), each corner replaced by a chord from A
        before it to B after it, as long as the map leaves the chord clear."""
        walls = self.floor.grid.wall_points()
        out: list[tuple[np.ndarray, float]] = []
        for i in range(1, len(points) - 1):
            w = points[i]
            d_in, d_out = w - points[i - 1], points[i + 1] - w
            len_in, len_out = float(np.hypot(*d_in)), float(np.hypot(*d_out))
            if len_in < 1e-6 or len_out < 1e-6:
                continue
            u_in, u_out = d_in / len_in, d_out / len_out
            turn = wrap(math.atan2(u_out[1], u_out[0]) - math.atan2(u_in[1], u_in[0]))
            cut = None
            if abs(turn) >= ARC_MIN_TURN:
                # Share each leg with the corner at its other end (the first and last leg end
                # at the robot and the goal).
                limit_in = len_in if i == 1 else len_in / 2
                limit_out = len_out / 2 if i + 1 < len(points) - 1 else len_out - 0.05
                t = min(ARC_MAX_CUT, limit_in, limit_out)
                while t >= ARC_MIN_CUT:
                    a, b = w - t * u_in, w + t * u_out
                    if _clear(walls, a, b, ARC_CLEARANCE):
                        cut = (a, b)
                        break
                    t -= 0.02
            if cut is None:
                out.append((w.copy(), 0.0))
            else:
                out.extend([(cut[0], 0.0), (cut[1], turn)])
        out.append((points[-1].copy(), 0.0))
        return out

    def _remaining(self) -> float:
        points = [self.here[:2], *(p for p, _ in self.route)]
        return float(sum(np.hypot(*(b - a)) for a, b in zip(points[:-1], points[1:], strict=True)))

    def _drive_route(self) -> tuple[Action, int]:
        while self.route and np.hypot(*(self.route[0][0] - self.here[:2])) < WAYPOINT_M:
            self.leg_start = self.route.pop(0)[0]
        if self.route and self.route[0][1] != 0.0:
            return self._drive_chord()
        if not self.route:
            goal_here = se2_between(self.here, self.goal)
            turn = _ticks(goal_here[2], ANGULAR_PER_TICK)
            return (Action.LEFT if goal_here[2] > 0 else Action.RIGHT), max(
                1, min(turn, CHUNK_TICKS)
            )
        if _off_segment(self.leg_start, self.route[0][0], self.here[:2]) > OFF_ROUTE_M:
            self._replan()
            if self.route[0][1] != 0.0:
                return self._drive_chord()
        target = self.route[0][0]
        d = target - self.here[:2]
        bearing = wrap(math.atan2(d[1], d[0]) - self.here[2])
        distance = float(np.hypot(*d))
        if abs(math.degrees(bearing)) > TURN_FIRST_DEG:
            turn = min(_ticks(bearing, ANGULAR_PER_TICK), CHUNK_TICKS)
            side = Action.LEFT if bearing > 0 else Action.RIGHT
            undo = Action.RIGHT if side == Action.LEFT else Action.LEFT
            # Near a waypoint a centimetre of tracking jitter swings the bearing by several
            # ticks: turns that undid the last one dithered for 70-100 cycles. Drive instead.
            undoes = self.sent is not None and self.sent[0] == undo and turn <= self.sent[1]
            if turn and not undoes:
                return side, turn
        return Action.FORWARD, max(1, min(_ticks(distance, LINEAR_PER_TICK), CHUNK_TICKS))

    def _drive_chord(self) -> tuple[Action, int]:
        """Cut a corner along the chord to the next waypoint B: turn in place to the chord
        heading less half the arc's turn, drive the chord with arc ticks (straight ticks
        either side when the chord is longer than the turn needs), and leave the rest of the
        turn to the next leg. Queued open loop; the next leg corrects what it misses."""
        b, corner = self.route.pop(0)
        after = self.route[0][0] if self.route else None
        c = b - self.here[:2]
        chord_heading = math.atan2(c[1], c[0])
        out_heading = (
            math.atan2(*(after - b)[::-1]) if after is not None else chord_heading + corner / 2
        )
        total = wrap(out_heading - self.here[2])
        steps = _ticks(float(np.hypot(*c)), LINEAR_PER_TICK)
        arcs = min(steps, int(abs(total) / ANGULAR_PER_TICK))
        sweep = math.copysign(arcs * ANGULAR_PER_TICK, total)
        pre = wrap(chord_heading - sweep / 2 - self.here[2])
        side = Action.LEFT if total > 0 else Action.RIGHT
        before = (steps - arcs) // 2
        commands: list[tuple[Action, int]] = []
        commands += _chunks(Action.LEFT if pre > 0 else Action.RIGHT, _ticks(pre, ANGULAR_PER_TICK))
        commands += _chunks(Action.FORWARD, before)
        commands += _chunks(Action.FORWARD | side, arcs)
        commands += _chunks(Action.FORWARD, steps - arcs - before)
        self.leg_start = b
        if not commands:
            return self._drive_route()
        self.queue.extend(commands[1:])
        return commands[0]


def _chunks(action: Action, ticks: int) -> list[tuple[Action, int]]:
    out = []
    while ticks > 0:
        out.append((action, min(ticks, CHUNK_TICKS)))
        ticks -= CHUNK_TICKS
    return out


def _motion(action: Action, ticks: int) -> np.ndarray:
    """(forward metres, turn radians) a command should produce."""
    action = Action(action)
    motion = np.zeros(2)
    if action & Action.FORWARD:
        motion[0] = ticks * LINEAR_PER_TICK
    elif action & Action.BACKWARD:
        motion[0] = -ticks * LINEAR_PER_TICK
    sign = -1.0 if action & Action.BACKWARD else 1.0  # reversing inverts steering
    if action & Action.LEFT:
        motion[1] = sign * ticks * ANGULAR_PER_TICK
    elif action & Action.RIGHT:
        motion[1] = -sign * ticks * ANGULAR_PER_TICK
    return motion


def _off_segment(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> float:
    d = b - a
    length2 = float(d @ d)
    t = 0.0 if length2 < 1e-12 else float(np.clip((p - a) @ d / length2, 0.0, 1.0))
    return float(np.hypot(*(p - (a + t * d))))


def _floor_share(image: np.ndarray) -> float:
    """Share of the image's bottom quarter that is floor (the floor's two colours)."""
    px = image[image.shape[0] * 3 // 4 :].astype(np.float32)
    d = np.linalg.norm(px[..., None, :] - FLOOR_COLOURS, axis=-1).min(-1)
    return float((d < FLOOR_TOLERANCE).mean())


if __name__ == "__main__":
    parser = cli.parser(__doc__)
    parser.add_argument("--data", help="exploration data directory (default: download/record)")
    parser.add_argument("--verbose", action="store_true", help="print every decision")
    parser.add_argument(
        "--max-steps", type=int, default=None, help="check in after this many ticks (no cap)"
    )
    parser.add_argument("--record-frames", help="save every tracked frame here (replay)")
    args = parser.parse_args()
    cli.apply_maze_size(args)
    challenge = cli.challenge(args)
    agent = FloorAgent(
        cli.exploration_data(args, args.data),
        cache_dir=cli.cache_dir(args),
        verbose=args.verbose,
        models=load_models(),
    )
    agent.max_steps = args.max_steps
    if args.record_frames:
        agent.record_dir = Path(args.record_frames)
        agent.record_dir.mkdir(parents=True, exist_ok=True)
    run(agent, challenge, **cli.run_options(args))
