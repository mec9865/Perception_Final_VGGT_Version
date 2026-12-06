"""
The VGGT agent's map: a graph over the exploration frames whose edges are metric planar
transforms measured by VGGT, and a heading-aware shortest-path planner that prices every route
in simulator ticks, the unit SPL is scored in.

    nodes      keyframes: a frame every 0.3 m driven or 34 deg turned, by the recorded actions
    odometry   VGGT on each pair of consecutive nodes; the recorded actions' dead reckoning
               replaces the few VGGT results that disagree with it badly
    shortcuts  SALAD retrieval proposes places seen on other passes; VGGT on the pair proposes
               one if the two views re-project consistently into each other (overlap), the
               relative pose is short, the straight line between them is free and the wall
               scans agree; a nearby companion pair must then confirm the alignment
    planning   Dijkstra over nodes, carrying the robot's heading: cost = metres / 0.03 +
               radians turned / 0.06, exactly what driving the route costs in ticks

Everything expensive is cached under ``cache_dir`` (delete the files to rebuild).
"""

from __future__ import annotations

import functools
import hashlib
import heapq
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from vggt_geometry import (
    FAR_M,
    Geometry,
    VGGTGeometry,
    se2_compose,
    se2_inverse,
    wrap,
)

# -- motion model of the simulator (vis_nav_sim: LINEAR_SPEED 3 m/s, ANGULAR_SPEED 6 rad/s,
#    0.01 s per tick)
LINEAR_PER_TICK = 0.03
ANGULAR_PER_TICK = 0.06
ROBOT_RADIUS = 0.06  # measured: the robot stops 0.06 m from a wall face

# -- map building (TUNE)
FRAME_TICKS = 5  # exploration data: one frame every 5 ticks
KEY_FORWARD_M = 0.30  # a new node after this much recorded driving ...
KEY_TURN_RAD = 0.60  # ... or this much turning (VGGT pairs stay accurate to about 0.5 m, 45 deg)
ODO_YAW_TOL = math.radians(20)  # VGGT odometry this far from the recorded actions has failed
ODO_POS_TOL = 0.20  # metres
SHORTCUT_K = 2  # retrieval candidates per node
SHORTCUT_SPACING = 2  # a candidate within this many nodes (both ends) of a better one is dropped
SHORTCUT_EXCLUDE = 12  # same-trajectory neighbours closer than this are not shortcut candidates
SHORTCUT_MIN_SIM = 0.35  # SALAD cosine similarity below which a candidate is not tried
SHORTCUT_MIN_OVERLAP = 0.30  # VGGT re-projection overlap (both ways) to accept a shortcut
SHORTCUT_MAX_DIST = 1.2  # metres
SHORTCUT_PENALTY = 3.0  # ticks added to a shortcut edge: a little less trusted than odometry
SCAN_MIN_AGREE = 0.6  # share of one wall scan the other confirms, after the shortcut's move
SCAN_MAX_CONTRADICT = 0.1  # share where the other sees through a wall this one sees
SUPPORT_REACH = 4  # nodes either side searched for a shortcut's companion pair
SUPPORT_MIN_OVERLAP = 0.2
SUPPORT_POS_TOL = 0.35  # metres between the companion's measured and predicted pose
SUPPORT_YAW_TOL = math.radians(25)
PAIR_BATCH = 8  # VGGT pairs per forward pass

CACHE_VERSION = 6  # 6: pairwise odometry checked by actions, scan and companion checks
CHECKPOINT_EVERY = 25  # VGGT calls between saves of a stage's progress


@dataclass(frozen=True)
class Node:
    path: Path
    trajectory: int
    index: int  # position in the trajectory's data_info.json


def keyframes(actions: list[list[str]]) -> list[int]:
    """Indices of the frames kept as map nodes: the first, then each frame once the recorded
    actions since the last kept one add up to ``KEY_FORWARD_M`` of driving or ``KEY_TURN_RAD``
    of turning. IDLE frames, and most frames of a turn on the spot, repeat a view the map
    already has; dropping them cuts the nodes, and so the VGGT work, by about half."""
    keep = [0]
    forward = turn = 0.0
    for k in range(1, len(actions)):
        for name in actions[k - 1]:  # the action held between frames k - 1 and k
            if name == "FORWARD":
                forward += FRAME_TICKS * LINEAR_PER_TICK
            elif name == "BACKWARD":
                forward -= FRAME_TICKS * LINEAR_PER_TICK
            elif name == "LEFT":
                turn += FRAME_TICKS * ANGULAR_PER_TICK
            elif name == "RIGHT":
                turn -= FRAME_TICKS * ANGULAR_PER_TICK
        if abs(forward) >= KEY_FORWARD_M - 1e-9 or abs(turn) >= KEY_TURN_RAD - 1e-9:
            keep.append(k)
            forward = turn = 0.0
    return keep


def load_nodes(data_dir: Path, subsample: int = 0) -> tuple[list[Node], list[tuple[int, int]]]:
    """The map's nodes from every ``traj_<i>/`` in order: ``keyframes`` by the recorded
    actions, or with ``subsample`` > 0 every ``subsample``-th frame whatever its action."""
    trajectories = sorted(
        (d for d in Path(data_dir).iterdir() if d.is_dir() and d.name.startswith("traj_")),
        key=lambda d: int(d.name.split("_")[1]),
    )
    if not trajectories:
        raise FileNotFoundError(f"no traj_*/ directories under {data_dir}")
    nodes: list[Node] = []
    bounds: list[tuple[int, int]] = []
    for t, directory in enumerate(trajectories):
        records = json.loads((directory / "data_info.json").read_text())
        if subsample > 0:
            chosen = list(range(0, len(records), subsample))
        else:
            chosen = keyframes([_action_names(r.get("action")) for r in records])
        kept = [Node(directory / records[k]["image"], t, k) for k in chosen]
        bounds.append((len(nodes), len(nodes) + len(kept)))
        nodes.extend(kept)
    return nodes, bounds


@functools.lru_cache(maxsize=16)
def _records(directory: Path) -> list[dict]:
    return json.loads((directory / "data_info.json").read_text())


def scan_agreement(
    scan_i: np.ndarray, scan_j: np.ndarray, t: np.ndarray, bearings: np.ndarray
) -> tuple[float, float]:
    """How well two wall scans (metres per bearing, ``wall_distance``) fit together if view
    j sits at ``t`` in view i's frame, checked both ways: (the smaller share of wall points
    the other view sees at the same range, the larger share it sees straight through). On
    maze 7's VGGT-accepted shortcuts this kept 52 of 73 true ones and 6 of 109 false."""
    a1, c1 = _scan_fit(scan_i, scan_j, t, bearings)
    a2, c2 = _scan_fit(scan_j, scan_i, se2_inverse(t), bearings)
    agree = [a for a in (a1, a2) if np.isfinite(a)]
    contradict = [c for c in (c1, c2) if np.isfinite(c)]
    if not agree:
        return 0.0, 1.0
    return min(agree), max(contradict)


def _scan_fit(
    scan_i: np.ndarray, scan_j: np.ndarray, t: np.ndarray, bearings: np.ndarray
) -> tuple[float, float]:
    wall = scan_i < FAR_M - 0.01
    if wall.sum() < 20:
        return float("nan"), float("nan")
    points = np.stack([scan_i * np.cos(bearings), scan_i * np.sin(bearings)], 1)[wall]
    back = se2_inverse(t)  # view i in view j's frame
    c, s = math.cos(back[2]), math.sin(back[2])
    q = points @ np.array([[c, -s], [s, c]]).T + back[:2]
    r = np.hypot(q[:, 0], q[:, 1])
    b = np.arctan2(q[:, 1], q[:, 0])
    visible = (np.abs(b) < min(abs(bearings[0]), abs(bearings[-1])) - 0.02) & (r > 0.15)
    if visible.sum() < 20:
        return float("nan"), float("nan")
    # bearings decrease along the columns: nearest column per point
    order = np.argsort(bearings)
    col = order[np.clip(np.searchsorted(bearings[order], b[visible]), 0, len(bearings) - 1)]
    seen, expected = scan_j[col], r[visible]
    tol = 0.08 + 0.1 * expected
    return float(np.mean(np.abs(seen - expected) < tol)), float(np.mean(seen > expected + tol))


def _action_names(action) -> list[str]:
    """``data_info.json`` stores an action as a list of names (``["FORWARD", "LEFT"]``)."""
    if action is None:
        return []
    if isinstance(action, str):
        return [action]
    return [str(a) for a in action]


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    return image if image is not None else np.zeros((240, 320, 3), np.uint8)


# -- place recognition (proposals only; VGGT decides)


class Retriever:
    """DINOv2-SALAD global descriptors (Izquierdo & Civera, CVPR 2024), L2-normalised."""

    SIZE = 322  # a multiple of DINOv2's 14 px patch

    def __init__(self, device: str) -> None:
        self.device = device
        self.model = (
            torch.hub.load(
                "serizba/salad",
                "dinov2_salad",
                trust_repo=True,
                skip_validation=True,
                verbose=False,
            )
            .eval()
            .to(device)
        )
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def describe(self, images: list[np.ndarray], batch: int = 32) -> np.ndarray:
        out = []
        for start in range(0, len(images), batch):
            chunk = np.stack(
                [
                    cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (self.SIZE, self.SIZE))
                    for im in images[start : start + batch]
                ]
            )
            x = torch.from_numpy(chunk).to(self.device).permute(0, 3, 1, 2).float() / 255
            x = (x - self.mean) / self.std
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.device == "cuda"):
                d = self.model(x)
            out.append(F.normalize(d.float(), dim=-1).cpu())
        return torch.cat(out).numpy().astype(np.float32)


# -- line of sight from VGGT's horizon depth


def line_of_sight(
    geometry: Geometry, frame: int, target: np.ndarray, margin: float = 0.03
) -> bool | None:
    """Whether the robot in ``frame`` can drive straight to ``target`` (x, y in that frame's
    metres) without touching a wall: every point along the way, widened by the robot's
    radius, must be nearer than the wall VGGT sees along that bearing. ``None`` when part of
    the segment is outside the camera's field of view."""
    scan, bearings = geometry.horizon[frame], geometry.bearings
    if not np.isfinite(geometry.scale):
        return None
    length = float(np.hypot(target[0], target[1]))
    if length < 0.02:
        return True
    half_fov = min(abs(bearings[0]), abs(bearings[-1])) - 0.05
    for s in np.arange(0.05, length + 1e-6, 0.04):
        px, py = target[0] * s / length, target[1] * s / length
        r = math.hypot(px, py)
        b = math.atan2(py, px)
        spread = math.atan2(ROBOT_RADIUS, max(r, 1e-3))
        if abs(b) + spread > half_fov:
            if r < ROBOT_RADIUS + 0.04:
                continue  # right next to the robot: the body is already there
            return None
        # bearings decrease left to right along the image columns
        cols = np.nonzero(np.abs(bearings - b) <= spread)[0]
        if cols.size == 0:
            cols = np.array([int(np.argmin(np.abs(bearings - b)))])
        if float(scan[cols].min()) < r + margin:
            return False
    return True


# -- the map


@dataclass
class Edge:
    to: int
    transform: np.ndarray  # pose of ``to`` in this node's frame (x, y, yaw)
    kind: str  # "odometry" or "shortcut"
    extra: float = 0.0  # ticks added on top of the motion cost


@dataclass
class Plan:
    nodes: list[int]  # node ids; -1 is the goal
    poses: list[np.ndarray]  # each node's pose in the start node's frame
    cost: float  # ticks


@dataclass
class TopoMap:
    nodes: list[Node]
    bounds: list[tuple[int, int]]
    descriptors: np.ndarray
    adjacency: list[list[Edge]] = field(default_factory=list)

    # -- building

    @classmethod
    def build(
        cls,
        data_dir: Path,
        geometry: VGGTGeometry,
        retriever: Retriever,
        cache_dir: Path,
        subsample: int = 0,
        edges: bool = True,
    ) -> TopoMap:
        """The map; with ``edges`` False only nodes and SALAD descriptors (no VGGT edges: the
        floor agent plans elsewhere and only needs to recognise places)."""
        nodes, bounds = load_nodes(data_dir, subsample)
        how = f"every {subsample}" if subsample > 0 else "keyframes"
        print(f"map: {len(nodes)} nodes from {len(bounds)} trajectories ({how})")
        cache_dir.mkdir(parents=True, exist_ok=True)
        key = hashlib.md5(
            (str(Path(data_dir).resolve()) + f"|{len(nodes)}|{subsample}|{CACHE_VERSION}").encode()
        ).hexdigest()[:10]

        images = _ImageCache(nodes)
        desc_file = cache_dir / f"salad-{key}.npy"
        if desc_file.exists():
            descriptors = np.load(desc_file)
        else:
            t = time.time()
            descriptors = retriever.describe([images[i] for i in range(len(nodes))])
            np.save(desc_file, descriptors)
            print(f"map: SALAD descriptors in {time.time() - t:.0f}s")

        topo = cls(nodes, bounds, descriptors)
        if not edges:
            topo.adjacency = [[] for _ in nodes]
            return topo
        # Each stage saves its progress every CHECKPOINT_EVERY VGGT calls and resumes from it.
        odometry = _run_stage(
            "odometry",
            cache_dir / f"vggt-odometry-{key}.npz",
            _batches(topo._odometry_pairs(), PAIR_BATCH),
            lambda chunk: topo._odometry_edges(geometry, images, chunk),
        )
        topo._set_edges(odometry)
        proposed = _run_stage(
            "shortcuts",
            cache_dir / f"vggt-shortcuts-{key}.npz",
            _batches(topo._shortcut_candidates(), PAIR_BATCH),
            lambda chunk: topo._shortcut_edges(geometry, images, chunk),
        )
        companions = [topo._companion(row) for row in proposed]
        confirmed = _run_stage(
            "shortcut support",
            cache_dir / f"vggt-support-{key}.npz",
            _batches([c for c in companions if c is not None], PAIR_BATCH),
            lambda chunk: topo._supported(geometry, images, chunk),
        )
        rows = np.concatenate([odometry, confirmed]).reshape(-1, 6)
        topo._set_edges(rows)
        print(
            f"map: {sum(len(a) for a in topo.adjacency) // 2} edges "
            f"({int((rows[:, 5] == 1).sum())} shortcuts), "
            f"{topo.components()} connected component(s)"
        )
        return topo

    def _odometry_pairs(self) -> list[tuple[int, int]]:
        """Every two consecutive nodes of a trajectory."""
        return [(i, i + 1) for start, end in self.bounds for i in range(start, end - 1)]

    def _odometry_edges(
        self, geometry: VGGTGeometry, images: _ImageCache, chunk: list[tuple[int, int]]
    ) -> list[list[float]]:
        """VGGT on consecutive node pairs. Pairs beat longer windows here: chained through
        8-frame windows, turns on the spot came out 13 deg off (median), as pairs 4 deg. Where
        VGGT and the recorded actions disagree by more than ``ODO_YAW_TOL`` or
        ``ODO_POS_TOL``, VGGT has failed (its 90th percentile is 22 deg) and the actions'
        dead reckoning stands in, so the chain is never broken."""
        rows: list[list[float]] = []
        results = geometry.geometry_batch([[images[i], images[j]] for i, j in chunk])
        for (i, j), g in zip(chunk, results, strict=True):
            t = g.poses[1]
            expected = self.recorded_motion(i, j)
            off_yaw = abs(wrap(t[2] - expected[2]))
            off_pos = float(np.hypot(*(t[:2] - expected[:2])))
            if not np.isfinite(t).all() or off_yaw > ODO_YAW_TOL or off_pos > ODO_POS_TOL:
                t = expected
            rows.append([i, j, t[0], t[1], t[2], 0])
        return rows

    def recorded_motion(self, i: int, j: int) -> np.ndarray:
        """Node ``j``'s pose in node ``i``'s frame (same trajectory) by dead reckoning from
        the actions recorded with the exploration frames (``data_info.json``)."""
        a, b = self.nodes[i], self.nodes[j]
        records = _records(a.path.parent)
        pose = np.zeros(3)
        for k in range(a.index, b.index):
            names = _action_names(records[k].get("action"))
            step = np.zeros(3)
            if "FORWARD" in names:
                step[0] += LINEAR_PER_TICK
            if "BACKWARD" in names:
                step[0] -= LINEAR_PER_TICK
            if "LEFT" in names:
                step[2] += ANGULAR_PER_TICK
            if "RIGHT" in names:
                step[2] -= ANGULAR_PER_TICK
            for _ in range(FRAME_TICKS):
                pose = se2_compose(pose, step)
        return pose

    def _shortcut_candidates(self) -> list[tuple[int, int]]:
        """Node pairs on different passes that SALAD finds alike, best first, keeping one per
        stretch: a pair within ``SHORTCUT_SPACING`` nodes (both ends) of a better one adds
        little to the graph and costs a VGGT call."""
        n = len(self.nodes)
        traj = np.array([nd.trajectory for nd in self.nodes])
        order = np.arange(n)
        scored: dict[tuple[int, int], float] = {}
        for i in range(n):
            sim = self.descriptors @ self.descriptors[i]
            sim[(traj == traj[i]) & (np.abs(order - i) < SHORTCUT_EXCLUDE)] = -1
            for j in np.argpartition(-sim, SHORTCUT_K)[:SHORTCUT_K]:
                if sim[j] >= SHORTCUT_MIN_SIM:
                    pair = (min(i, int(j)), max(i, int(j)))
                    scored[pair] = max(scored.get(pair, -1.0), float(sim[j]))
        cell = SHORTCUT_SPACING + 1
        taken: dict[tuple[int, int], list[tuple[int, int]]] = {}
        kept: list[tuple[int, int]] = []
        for (i, j), _ in sorted(scored.items(), key=lambda item: -item[1]):
            ci, cj = i // cell, j // cell
            near = (
                (i2, j2)
                for di in (-1, 0, 1)
                for dj in (-1, 0, 1)
                for i2, j2 in taken.get((ci + di, cj + dj), [])
            )
            if any(
                abs(i - i2) <= SHORTCUT_SPACING and abs(j - j2) <= SHORTCUT_SPACING
                for i2, j2 in near
            ):
                continue
            taken.setdefault((ci, cj), []).append((i, j))
            kept.append((i, j))
        print(f"map: {len(kept)} shortcut candidates (from {len(scored)} SALAD pairs)")
        return sorted(kept)

    def _shortcut_edges(
        self, geometry: VGGTGeometry, images: _ImageCache, chunk: list[tuple[int, int]]
    ) -> list[list[float]]:
        """VGGT on candidate pairs: proposed when the views re-project into each other
        (overlap), are close, the straight line between them is clear in one view and blocked
        in neither, and the two wall scans agree once moved into each other's frame
        (``scan_agreement``). VGGT alone is fooled by the maze's repeated wall textures: in
        maze 7, 109 of 182 shortcuts it accepted joined places metres apart."""
        rows: list[list[float]] = []
        results = geometry.geometry_batch([[images[i], images[j]] for i, j in chunk])
        for (i, j), g in zip(chunk, results, strict=True):
            if not np.isfinite(g.scale):
                continue
            overlap = min(g.overlap[1], g.overlap_back[1])
            t = g.poses[1]
            dist = float(np.hypot(t[0], t[1]))
            if overlap < SHORTCUT_MIN_OVERLAP or dist > SHORTCUT_MAX_DIST:
                continue
            if dist > 0.1:
                seen_i = line_of_sight(g, 0, t[:2])
                seen_j = line_of_sight(g, 1, se2_inverse(t)[:2])
                if not (seen_i is True or seen_j is True) or False in (seen_i, seen_j):
                    continue
            agree, contradict = scan_agreement(g.horizon[0], g.horizon[1], t, g.bearings)
            if agree < SCAN_MIN_AGREE or contradict > SCAN_MAX_CONTRADICT:
                continue
            rows.append([i, j, t[0], t[1], t[2], 1])
        return rows

    def _companion(self, row: np.ndarray) -> tuple | None:
        """A second pair to test a proposed shortcut (i, j) with: of the nodes within
        ``SUPPORT_REACH`` of i and of j on their own passes, the two SALAD finds most alike,
        and where the shortcut and the odometry say that pair should stand. A true revisit
        shows the same alignment a few nodes on; a texture coincidence does not."""
        i, j = int(row[0]), int(row[1])
        shortcut = np.asarray(row[2:5], dtype=np.float64)
        near_i = self._same_pass(i, SUPPORT_REACH)
        near_j = self._same_pass(j, SUPPORT_REACH)
        if not near_i or not near_j:
            return None
        sim = self.descriptors[near_i] @ self.descriptors[near_j].T
        a, b = np.unravel_index(int(np.argmax(sim)), sim.shape)
        i2, j2 = near_i[a], near_j[b]
        predicted = se2_compose(
            se2_compose(self._along(i2, i), shortcut), self._along(j, j2)
        )  # j2 in i2's frame
        return (i, j, *shortcut, i2, j2, *predicted)

    def _supported(
        self, geometry: VGGTGeometry, images: _ImageCache, chunk: list[tuple]
    ) -> list[list[float]]:
        """The proposed shortcuts whose companion pair VGGT measures where predicted."""
        rows: list[list[float]] = []
        results = geometry.geometry_batch([[images[c[5]], images[c[6]]] for c in chunk])
        for c, g in zip(chunk, results, strict=True):
            i, j, shortcut, predicted = c[0], c[1], c[2:5], np.array(c[7:10])
            m = g.poses[1]
            overlap = min(g.overlap[1], g.overlap_back[1])
            if (
                np.isfinite(m).all()
                and overlap >= SUPPORT_MIN_OVERLAP
                and np.hypot(*(m[:2] - predicted[:2])) < SUPPORT_POS_TOL
                and abs(wrap(m[2] - predicted[2])) < SUPPORT_YAW_TOL
            ):
                rows.append([i, j, *shortcut, 1])
        return rows

    def _same_pass(self, node: int, reach: int) -> list[int]:
        """Nodes on ``node``'s trajectory at most ``reach`` away, ``node`` excluded."""
        start, end = next((s, e) for s, e in self.bounds if s <= node < e)
        return [k for k in range(max(start, node - reach), min(end, node + reach + 1)) if k != node]

    def _along(self, a: int, b: int) -> np.ndarray:
        """Node ``b``'s pose in node ``a``'s frame through the odometry edges between them."""
        pose = np.zeros(3)
        step = 1 if b >= a else -1
        for k in range(a, b, step):
            edge = next(e for e in self.adjacency[k] if e.to == k + step and e.kind == "odometry")
            pose = se2_compose(pose, edge.transform)
        return pose

    def _set_edges(self, rows: np.ndarray) -> None:
        self.adjacency = [[] for _ in self.nodes]
        for i, j, x, y, yaw, kind in rows:
            i, j = int(i), int(j)
            t = np.array([x, y, yaw])
            name = "shortcut" if kind == 1 else "odometry"
            extra = SHORTCUT_PENALTY if kind == 1 else 0.0
            self.adjacency[i].append(Edge(j, t, name, extra))
            self.adjacency[j].append(Edge(i, se2_inverse(t), name, extra))

    def components(self) -> int:
        seen = np.zeros(len(self.nodes), bool)
        count = 0
        for s in range(len(self.nodes)):
            if seen[s]:
                continue
            count += 1
            stack = [s]
            seen[s] = True
            while stack:
                u = stack.pop()
                for e in self.adjacency[u]:
                    if not seen[e.to]:
                        seen[e.to] = True
                        stack.append(e.to)
        return count

    def neighbours(self, node: int, hops: int) -> set[int]:
        out = {node}
        frontier = [node]
        for _ in range(hops):
            frontier = [e.to for u in frontier for e in self.adjacency[u] if e.to not in out]
            out.update(frontier)
        return out

    # -- planning

    def plan(
        self,
        start: int,
        start_pose: np.ndarray,
        goal_edges: list[tuple[int, np.ndarray]],
        penalty: dict[tuple[int, int], float] | None = None,
    ) -> Plan | None:
        """Cheapest route in ticks from the robot (at ``start_pose`` in node ``start``'s
        frame) to the goal, which ``goal_edges`` place as ``(anchor node, goal pose in the
        anchor's frame)``. The robot's heading is carried along: every edge pays for the turn
        to face it plus the distance, and reaching the goal pays the final turn to the goal
        heading. Label-setting over nodes, so a heading is kept per node (a close, cheap
        approximation of searching over (node, heading))."""
        penalty = penalty or {}
        goals: dict[int, list[np.ndarray]] = {}
        for anchor, t in goal_edges:
            goals.setdefault(anchor, []).append(t)
        if not goals:
            return None

        # The start: the robot is at start_pose in node `start`'s frame. Its own position is
        # the origin of the search; the first move goes from there.
        n = len(self.nodes)
        best = np.full(n + 1, np.inf)
        heading = np.zeros(n + 1)  # robot heading on arrival, in that node's frame
        offset: list[np.ndarray | None] = [None] * (n + 1)  # robot position in node frame
        prev = np.full(n + 1, -2, dtype=np.int64)
        pose_in_start: list[np.ndarray | None] = [None] * (n + 1)
        goal = n  # index of the virtual goal node

        best[start] = 0.0
        heading[start] = start_pose[2]
        offset[start] = start_pose[:2].copy()
        prev[start] = -1
        pose_in_start[start] = np.zeros(3)
        queue: list[tuple[float, int]] = [(0.0, start)]
        done = np.zeros(n + 1, bool)

        while queue:
            cost, u = heapq.heappop(queue)
            if done[u]:
                continue
            done[u] = True
            if u == goal:
                break
            here = offset[u] if offset[u] is not None else np.zeros(2)
            moves = [
                (e.to, e.transform, e.extra + penalty.get((u, e.to), 0.0))
                for e in self.adjacency[u]
            ]
            moves += [(goal, t, 0.0) for t in goals.get(u, [])]
            for v, t, extra in moves:
                if done[v]:
                    continue
                dx, dy = t[0] - here[0], t[1] - here[1]
                dist = math.hypot(dx, dy)
                if dist > 0.02:
                    direction = math.atan2(dy, dx)
                    turn = abs(wrap(direction - heading[u]))
                    arrive = direction
                else:
                    turn = 0.0
                    arrive = heading[u]
                step = dist / LINEAR_PER_TICK + turn / ANGULAR_PER_TICK + extra
                if v == goal:
                    step += abs(wrap(t[2] - arrive)) / ANGULAR_PER_TICK
                total = cost + step
                if total < best[v]:
                    best[v] = total
                    heading[v] = wrap(arrive - t[2])
                    offset[v] = np.zeros(2)
                    prev[v] = u
                    pose_in_start[v] = se2_compose(pose_in_start[u], t)
                    heapq.heappush(queue, (total, v))

        if not np.isfinite(best[goal]):
            return None
        route = []
        v = goal
        while v != -1:
            route.append(v)
            v = int(prev[v])
        route.reverse()
        return Plan(
            nodes=[-1 if v == goal else v for v in route],
            poses=[pose_in_start[v] for v in route],
            cost=float(best[goal]),
        )


def _batches(items: list, size: int) -> list[list]:
    return [items[k : k + size] for k in range(0, len(items), size)]


def _run_stage(name: str, path: Path, units: list, work) -> np.ndarray:
    """Edge rows from ``work(unit)`` over every unit, saved to ``path`` every
    ``CHECKPOINT_EVERY`` units: an interrupted build resumes where it stopped, and a finished
    stage loads in a moment. The units must come out the same on every run."""
    rows: list[list[float]] = []
    done = 0
    if path.exists():
        with np.load(path) as data:  # closed again: Windows cannot replace an open file
            rows = data["rows"].tolist()
            done = int(data["done"])
        if done >= len(units):
            return np.asarray(rows, dtype=np.float64).reshape(-1, 6)
        print(f"map: {name}: resuming at {done}/{len(units)}")
    started = time.time()

    def save(count: int) -> None:
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            np.savez(f, rows=np.asarray(rows, dtype=np.float64).reshape(-1, 6), done=count)
        tmp.replace(path)

    last_time, last_done = started, done
    for k in range(done, len(units)):
        rows.extend(work(units[k]))
        finished = k + 1
        if finished % CHECKPOINT_EVERY == 0 or finished == len(units):
            save(finished)
            now = time.time()
            rate = (now - last_time) / max(finished - last_done, 1)  # recent, not overall
            last_time, last_done = now, finished
            left = rate * (len(units) - finished) / 60
            print(
                f"\rmap: {name} {finished}/{len(units)}, {len(rows)} edges, "
                f"{rate:.2f}s each, {left:.0f} min left   ",
                end="",
                flush=True,
            )
    print()
    print(f"map: {name}: {len(rows)} edges in {(time.time() - started) / 60:.1f} min")
    return np.asarray(rows, dtype=np.float64).reshape(-1, 6)


class _ImageCache:
    """Exploration images by node id, read once."""

    def __init__(self, nodes: list[Node]) -> None:
        self.nodes = nodes
        self.images: dict[int, np.ndarray] = {}

    def __getitem__(self, i: int) -> np.ndarray:
        if i not in self.images:
            self.images[i] = read_image(self.nodes[i].path)
        return self.images[i]
