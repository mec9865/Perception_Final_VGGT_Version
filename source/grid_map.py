"""
The maze on its own 0.2 m lattice, built from the tracked exploration frames (``floor_map``),
and the cheapest route on it in ticks.

The simulator's mazes are a grid of 0.2 m squares, each free or a wall piece; walls are thin
and run between the centres of neighbouring wall pieces, so an opening can be half a corridor
wide and corner posts can be missing. In the spawn frame (the spawn is the centre of a free
square) lattice point (u, v) sits at (0.2 u, 0.2 v); points with both u and v even are
corridor squares and always free, the others may be wall pieces.

A point is a wall piece when wall points from the scans pile up on it, free when camera rays
pass over it or the robot drove over it. The route: A* over (point, facing) on the lattice
with tick costs, then shortened to straight segments wherever the robot fits (string
pulling), costed as a run is scored: 0.03 m per forward tick, 0.06 rad per turn tick.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field

import numpy as np
from floor_map import scan_points
from vggt_geometry import camera_bearings, wrap

STEP = 0.2  # lattice spacing, metres
LINEAR_PER_TICK = 0.03
ANGULAR_PER_TICK = 0.06
STEP_TICKS = STEP / LINEAR_PER_TICK
QUARTER_TICKS = (math.pi / 2) / ANGULAR_PER_TICK
RAY_RANGE = 2.0  # wall readings beyond this are too coarse to place on the lattice
RAY_COLUMNS = 64  # columns per frame used for free space
SNAP_WALL = 0.05  # a wall point this close to a wall-capable lattice point votes for it
SNAP_FREE = 0.05  # a ray sample this close to a lattice point votes it free
ROBOT_RADIUS = 0.06
# Kept from walls on straightened segments. The robot collides at about 0.12 m from a
# wall (no exploration pose of maze 7 comes nearer) and is pushed round when it grazes a
# corner; 0.14 m costs maze 7's route 19 ticks over 0.09 m and keeps it 0.12 m from walls.
CLEARANCE = 0.16
DIRS = ((1, 0), (0, 1), (-1, 0), (0, -1))  # facing 0..3: +x, +y, -x, -y


def lattice(x: float, y: float) -> tuple[int, int]:
    return int(round(x / STEP)), int(round(y / STEP))


def wall_capable(p: tuple[int, int]) -> bool:
    return p[0] % 2 == 1 or p[1] % 2 == 1


@dataclass
class GridMap:
    walls: dict = field(default_factory=dict)  # lattice point -> wall votes
    free: dict = field(default_factory=dict)  # lattice point -> free votes
    driven: set = field(default_factory=set)  # lattice points the robot drove over

    # -- building

    def add_path(self, poses: np.ndarray) -> None:
        """Points the robot drove over (sampled every 5 cm along consecutive poses)."""
        for a, b in zip(poses[:-1], poses[1:], strict=True):
            n = max(1, int(np.hypot(*(b[:2] - a[:2])) / 0.05))
            for s in np.linspace(0.0, 1.0, n + 1):
                x, y = a[:2] + s * (b[:2] - a[:2])
                p = lattice(x, y)
                if np.hypot(x - p[0] * STEP, y - p[1] * STEP) < SNAP_FREE:
                    self.driven.add(p)

    def add_scan(self, pose: np.ndarray, scan: np.ndarray) -> None:
        """Walls and free space from one frame's ``wall_distance`` scan."""
        points, _ = scan_points(scan, RAY_RANGE)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        world = points @ np.array([[c, -s], [s, c]]).T + pose[:2]
        for x, y in world:
            p = lattice(x, y)
            if wall_capable(p) and np.hypot(x - p[0] * STEP, y - p[1] * STEP) < SNAP_WALL:
                self.walls[p] = self.walls.get(p, 0) + 1
        bearings = camera_bearings(len(scan))
        for col in np.linspace(0, len(scan) - 1, RAY_COLUMNS).astype(int):
            r = min(float(scan[col]), RAY_RANGE)
            angle = pose[2] + bearings[col]
            for t in np.arange(0.1, r - 0.1, 0.04):
                x, y = pose[0] + t * math.cos(angle), pose[1] + t * math.sin(angle)
                p = lattice(x, y)
                if np.hypot(x - p[0] * STEP, y - p[1] * STEP) < SNAP_FREE:
                    self.free[p] = self.free.get(p, 0) + 1

    # -- reading

    def is_free(self, p: tuple[int, int]) -> bool:
        if not wall_capable(p):
            return True
        walled, freed = self.walls.get(p, 0), self.free.get(p, 0)
        if p in self.driven:
            return walled < 2 * freed + 10
        return freed >= 2 and walled * 3 < freed

    def wall_points(self) -> np.ndarray:
        """Points along the thin walls (for line of sight): the centres of the lattice
        points taken to be wall pieces, and every 2 cm along the wall between neighbouring
        pieces."""
        pieces = {p for p in set(self.walls) | set(self.free) if not self.is_free(p)}
        pts = [np.array(p, float) * STEP for p in pieces]
        for p in pieces:
            for q in ((p[0] + 1, p[1]), (p[0], p[1] + 1)):
                if q in pieces:
                    a, b = np.array(p, float) * STEP, np.array(q, float) * STEP
                    pts.extend(a + s * (b - a) for s in np.arange(0.1, 1.0, 0.1))
        return np.array(pts, float).reshape(-1, 2)

    # -- planning

    def plan(self, start: np.ndarray, goal: np.ndarray) -> tuple[list[np.ndarray], float] | None:
        """Waypoints (x, y) from ``start`` to ``goal`` (poses in the spawn frame), straightened,
        and the route's cost in ticks including the turns at the start, the corners and the
        goal heading. None when the goal cannot be reached on the map."""
        sp, gp = lattice(*start[:2]), lattice(*goal[:2])
        frontier: list = []
        best: dict = {}
        came: dict = {}
        for facing in range(4):
            cost = _turn_ticks(start[2], facing * math.pi / 2)
            best[(sp, facing)] = cost
            heapq.heappush(frontier, (cost + _h(sp, gp), cost, (sp, facing)))
        goal_state = None
        while frontier:
            _, cost, state = heapq.heappop(frontier)
            if cost > best.get(state, math.inf):
                continue
            p, facing = state
            if p == gp:
                goal_state = state
                break
            for turn in (-1, 1):
                nxt = (p, (facing + turn) % 4)
                c = cost + QUARTER_TICKS
                if c < best.get(nxt, math.inf):
                    best[nxt], came[nxt] = c, state
                    heapq.heappush(frontier, (c + _h(p, gp), c, nxt))
            dx, dy = DIRS[facing]
            q = (p[0] + dx, p[1] + dy)
            if self.is_free(q):
                nxt = (q, facing)
                c = cost + STEP_TICKS
                if c < best.get(nxt, math.inf):
                    best[nxt], came[nxt] = c, state
                    heapq.heappush(frontier, (c + _h(q, gp), c, nxt))
        if goal_state is None:
            return None
        states = [goal_state]
        while states[-1] in came:
            states.append(came[states[-1]])
        cells = []
        for p, _ in reversed(states):
            if not cells or cells[-1] != p:
                cells.append(p)
        points = [np.asarray(start[:2], float)] + [np.array(p, float) * STEP for p in cells[1:-1]]
        points.append(np.asarray(goal[:2], float))
        route = self.straighten(points)
        return route, route_ticks(route, start[2], goal[2])

    def straighten(self, points: list[np.ndarray]) -> list[np.ndarray]:
        """String pulling: from each kept point, jump to the farthest later point in clear
        line of sight."""
        walls = self.wall_points()
        out = [points[0]]
        i = 0
        while i < len(points) - 1:
            j = len(points) - 1
            while j > i + 1 and not _clear(walls, points[i], points[j]):
                j -= 1
            out.append(points[j])
            i = j
        return out


def route_ticks(route: list[np.ndarray], start_heading: float, goal_heading: float) -> float:
    """Ticks to drive ``route``: turn to each segment, drive it, turn to the goal heading."""
    ticks, heading = 0.0, start_heading
    for a, b in zip(route[:-1], route[1:], strict=True):
        d = b - a
        length = float(np.hypot(*d))
        if length < 1e-6:
            continue
        direction = math.atan2(d[1], d[0])
        ticks += abs(wrap(direction - heading)) / ANGULAR_PER_TICK + length / LINEAR_PER_TICK
        heading = direction
    return ticks + abs(wrap(goal_heading - heading)) / ANGULAR_PER_TICK


def _clear(walls: np.ndarray, a: np.ndarray, b: np.ndarray, clearance: float | None = None) -> bool:
    """Whether the robot can slide from a to b keeping ``CLEARANCE`` from every wall-piece
    centre (pieces are 0.2 m apart, so their centres stand in for the thin walls)."""
    if len(walls) == 0:
        return True
    d = b - a
    length2 = float(d @ d)
    if length2 < 1e-12:
        return True
    t = np.clip(((walls - a) @ d) / length2, 0.0, 1.0)
    nearest = a + t[:, None] * d
    gap = np.hypot(*(walls - nearest).T)
    return bool(np.all(gap > (CLEARANCE if clearance is None else clearance)))


def _turn_ticks(a: float, b: float) -> float:
    return abs(wrap(b - a)) / ANGULAR_PER_TICK


def _h(a: tuple[int, int], b: tuple[int, int]) -> float:
    dx, dy = abs(a[0] - b[0]), abs(a[1] - b[1])
    return (dx + dy) * STEP_TICKS + (QUARTER_TICKS if dx and dy else 0.0)
