"""
The exploration data turned into a metric map in the spawn frame, from floor tiles and walls
alone (``floor_map``): every trajectory tracked frame by frame, the maze's 0.2 m lattice
(``grid_map.GridMap``) and the floor mosaic the live run localises against.

All exploration trajectories, and every live run, start at the spawn: the spawn frame is the
map frame, and each trajectory is tracked from (0, 0, 0) on its own.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import floor_map as fm
import numpy as np
from grid_map import GridMap
from vggt_geometry import TARGET_CAMERA_HEIGHT_M, wall_distance

CACHE_VERSION = 5
SCAN_EVERY = 2  # frames between wall scans added to the lattice map
FRAME_TICK_SAMPLE = 1500  # frames used to estimate the ticks between frames
WALL_HIT_M = 0.04  # a target-view wall point this close to a mapped wall fits
GOAL_SCAN_RANGE = 2.0  # metres of target-view wall scan used to place the goal
GOAL_LOOK_TOP = 25  # best wall-fitting goal candidates also scored by appearance
GOAL_LOOK_M = 0.35  # exploration frames this close to a candidate show what it sees
GOAL_LOOK_DEG = 30.0  # ... and facing within this of a target view's heading
GOAL_LOOK_EVERY = 3  # of those, every this many frames are compared
POLISH_TOL_M = 0.08  # a target-view wall range this close to the map's along its ray agrees
POLISH_SPAN_M = 0.24  # the polish searches this far around the goal ...
POLISH_SPAN_DEG = 6.0  # ... and this far in heading


def trajectory_dirs(data_dir: Path) -> list[Path]:
    """``traj_<i>/`` in numeric order, as ``vggt_map.load_nodes`` numbers them."""
    return sorted(
        (d for d in Path(data_dir).iterdir() if d.is_dir() and d.name.startswith("traj_")),
        key=lambda d: int(d.name.split("_")[1]),
    )


@dataclass
class FloorNav:
    poses: list[np.ndarray]  # per trajectory: tracked pose of every frame, spawn frame
    grid: GridMap
    mosaic: fm.Mosaic
    data_dir: Path | None = None  # the exploration images, for ``look``

    def frame_pose(self, trajectory: int, index: int) -> np.ndarray:
        return self.poses[trajectory][index]

    def locate_goal(
        self, targets: list[np.ndarray]
    ) -> list[tuple[np.ndarray, float, float, float]]:
        """Candidate goal poses (spawn frame) from the target views alone, best first:
        [(pose, wall fit, floor agreement, look)]. The floor (a checkerboard) gives every place
        the views' floor fits; the share of the views' 360 degree wall scan that lands on the
        lattice map's walls tells them apart, and for the ``GOAL_LOOK_TOP`` best so does how
        much the exploration frames taken there look like the views (``look``, the walls'
        textures). Sorted by wall fit + look."""
        fits = fm.floor_fits(self.mosaic, targets, TARGET_CAMERA_HEIGHT_M)
        if not fits:
            return []
        scans = []
        for v, image in enumerate(targets):
            points, _ = fm.scan_points(
                wall_distance(image, TARGET_CAMERA_HEIGHT_M), GOAL_SCAN_RANGE
            )
            scans.append((v, points))
        distance, origin = self._wall_distance_map()
        out = []
        for pose, agreement in fits:
            hits = total = 0
            for v, points in scans:
                if len(points) == 0:
                    continue
                yaw = pose[2] + v * np.pi / 2
                c, s = np.cos(yaw), np.sin(yaw)
                world = points @ np.array([[c, -s], [s, c]]).T + pose[:2]
                cols = np.round((world[:, 0] - origin[0]) / fm.RES).astype(int)
                rows = np.round((world[:, 1] - origin[1]) / fm.RES).astype(int)
                inside = (rows >= 0) & (rows < distance.shape[0]) & (cols >= 0)
                inside &= cols < distance.shape[1]
                near = np.zeros(len(points), bool)
                near[inside] = distance[rows[inside], cols[inside]] < WALL_HIT_M
                hits += int(near.sum())
                total += len(points)
            out.append((pose, hits / max(total, 1), agreement))
        out.sort(key=lambda c: (-c[1], -c[2]))
        looks = self._looks(targets, [c[0] for c in out[:GOAL_LOOK_TOP]])
        ranked = [(p, w, a, looks[i] if i < len(looks) else 0.0) for i, (p, w, a) in enumerate(out)]
        ranked.sort(key=lambda c: -(c[1] + c[3]))
        return ranked

    def polish_goal(
        self, targets: list[np.ndarray], goal: np.ndarray
    ) -> tuple[np.ndarray, float, float]:
        """The pose near ``goal`` whose map walls best agree with the four target views' wall
        ranges (share of columns within ``POLISH_TOL_M``), its agreement, and the goal's own.
        A coarse then a fine grid. Along a corridor the scan of one view fits anywhere, but
        the four views' long sightlines do not: on the development map VGGT's goal agreed
        0.71 and sat 0.12 m along one; the pose found agreed 0.92."""
        bearings = fm.camera_bearings(targets[0].shape[1])[::8]
        yaw_off, want = [], []
        for v, image in enumerate(targets):
            scan = np.minimum(wall_distance(image, TARGET_CAMERA_HEIGHT_M)[::8], GOAL_SCAN_RANGE)
            use = scan * np.cos(bearings) > 0.2  # the floor's edge right below the camera
            yaw_off.append(v * np.pi / 2 + bearings[use])
            want.append(scan[use])
        yaw_off, want = np.concatenate(yaw_off), np.concatenate(want)
        distance, origin = self._wall_distance_map()
        steps = np.arange(0.05, GOAL_SCAN_RANGE + 0.1, 0.02)

        def agreement(poses: np.ndarray) -> np.ndarray:
            yaws = poses[:, 2:3] + yaw_off[None, :]
            px = poses[:, 0, None, None] + steps * np.cos(yaws)[..., None]
            py = poses[:, 1, None, None] + steps * np.sin(yaws)[..., None]
            cols = np.clip(
                np.round((px - origin[0]) / fm.RES).astype(int), 0, distance.shape[1] - 1
            )
            rows = np.clip(
                np.round((py - origin[1]) / fm.RES).astype(int), 0, distance.shape[0] - 1
            )
            hit = distance[rows, cols] < 0.03
            seen = np.where(hit.any(-1), steps[np.argmax(hit, -1)], GOAL_SCAN_RANGE + 0.1)
            return (np.abs(np.minimum(seen, GOAL_SCAN_RANGE) - want) < POLISH_TOL_M).mean(-1)

        def grid(centre, span, step, span_deg, step_deg):
            xy = np.arange(-span, span + 1e-9, step)
            yaw = np.radians(np.arange(-span_deg, span_deg + 1e-9, step_deg))
            x, y, h = np.meshgrid(xy, xy, yaw, indexing="ij")
            return np.stack([x.ravel(), y.ravel(), h.ravel()], 1) + centre

        own = float(agreement(goal[None])[0])
        poses = grid(goal, POLISH_SPAN_M, 0.04, POLISH_SPAN_DEG, 2.0)
        best = poses[int(np.argmax(agreement(poses)))]
        poses = grid(best, 0.04, 0.01, 2.0, 0.5)
        score = agreement(poses)
        best = poses[int(np.argmax(score))].copy()
        best[2] = (best[2] + np.pi) % (2 * np.pi) - np.pi
        return best, float(score.max()), own

    def _looks(self, targets: list[np.ndarray], poses: list[np.ndarray]) -> list[float]:
        """For each pose: how much the exploration frames taken there, facing each target
        view's way, look like that view (``_colour_histogram`` intersection, best frame per
        view, mean over views; 0 for a view no frame saw). Without the images, all 0."""
        if self.data_dir is None or not poses:
            return [0.0] * len(poses)
        dirs = trajectory_dirs(self.data_dir)
        records = [json.loads((d / "data_info.json").read_text()) for d in dirs]
        wanted = [_colour_histogram(t) for t in targets]
        seen: dict[tuple[int, int], np.ndarray] = {}
        out = []
        for pose in poses:
            scores = []
            for v, want in enumerate(wanted):
                yaw = pose[2] + v * np.pi / 2
                best = 0.0
                for t, track in enumerate(self.poses):
                    near = np.hypot(*(track[:, :2] - pose[:2]).T) < GOAL_LOOK_M
                    turn = (track[:, 2] - yaw + np.pi) % (2 * np.pi) - np.pi
                    near &= np.abs(turn) < np.radians(GOAL_LOOK_DEG)
                    for k in np.flatnonzero(near)[::GOAL_LOOK_EVERY]:
                        if (t, k) not in seen:
                            image = cv2.imread(str(dirs[t] / records[t][k]["image"]))
                            seen[t, k] = _colour_histogram(image)
                        best = max(best, cv2.compareHist(want, seen[t, k], cv2.HISTCMP_INTERSECT))
                scores.append(best)
            out.append(float(np.mean(scores)))
        return out

    def _wall_distance_map(self) -> tuple[np.ndarray, np.ndarray]:
        """Metres to the nearest mapped wall at RES, and the map position of pixel (0, 0)."""
        points = self.grid.wall_points()
        origin = points.min(axis=0) - 1.0
        size = np.ceil((points.max(axis=0) + 1.0 - origin) / fm.RES).astype(int)
        free = np.full((size[1], size[0]), 255, np.uint8)
        idx = np.round((points - origin) / fm.RES).astype(int)
        free[idx[:, 1], idx[:, 0]] = 0
        return cv2.distanceTransform(free, cv2.DIST_L2, 5) * fm.RES, origin

    @classmethod
    def build(cls, data_dir: Path, cache_dir: Path, verbose: bool = False) -> FloorNav:
        cache = Path(cache_dir) / f"floor_nav_v{CACHE_VERSION}.npz"
        if cache.exists():
            out = cls._load(cache)
            out.data_dir = Path(data_dir)
            return out
        started = time.time()
        poses: list[np.ndarray] = []
        grid = GridMap()
        mosaic = fm.Mosaic()
        for t, directory in enumerate(trajectory_dirs(data_dir)):
            records = json.loads((directory / "data_info.json").read_text())
            ticks = fm.estimate_frame_ticks(
                cv2.imread(str(directory / r["image"])) for r in records[:FRAME_TICK_SAMPLE]
            )
            state = fm.TrackState(frame_ticks=ticks)
            track = np.zeros((len(records), 3))
            for k, record in enumerate(records):
                image = cv2.imread(str(directory / record["image"]))
                fm.step(state, image)
                track[k] = state.pose
                if k % SCAN_EVERY == 0:
                    grid.add_scan(state.pose, wall_distance(image))
            grid.add_path(track)
            mosaic.merge(state.mosaic)
            poses.append(track)
            print(
                f"floor map: trajectory {t}, {len(records)} frames {ticks} ticks apart tracked "
                f"({time.time() - started:.0f} s)",
                flush=True,
            )
        out = cls(poses, grid, mosaic, Path(data_dir))
        cache.parent.mkdir(parents=True, exist_ok=True)
        out._save(cache)
        return out

    def _save(self, path: Path) -> None:
        def table(d: dict) -> np.ndarray:
            return np.array([(u, v, n) for (u, v), n in d.items()], int).reshape(-1, 3)

        np.savez_compressed(
            path,
            n=len(self.poses),
            **{f"poses_{i}": p for i, p in enumerate(self.poses)},
            walls=table(self.grid.walls),
            free=table(self.grid.free),
            driven=np.array(sorted(self.grid.driven), int).reshape(-1, 2),
            mosaic_sum=self.mosaic.sum,
            mosaic_count=self.mosaic.count,
            mosaic_origin=self.mosaic.origin,
        )

    @classmethod
    def _load(cls, path: Path) -> FloorNav:
        z = np.load(path)
        poses = [z[f"poses_{i}"] for i in range(int(z["n"]))]
        grid = GridMap(
            walls={(int(u), int(v)): int(n) for u, v, n in z["walls"]},
            free={(int(u), int(v)): int(n) for u, v, n in z["free"]},
            driven={(int(u), int(v)) for u, v in z["driven"]},
        )
        mosaic = fm.Mosaic.__new__(fm.Mosaic)
        mosaic.sum, mosaic.count = z["mosaic_sum"], z["mosaic_count"]
        mosaic.origin = z["mosaic_origin"]
        return cls(poses, grid, mosaic)


def _colour_histogram(image: np.ndarray) -> np.ndarray:
    """Hue-saturation histogram (L1 normalised) of the coloured pixels in the upper 60% of a
    frame: the wall textures, without the grey floor and white sky."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    top = hsv[: int(hsv.shape[0] * 0.6)]
    mask = ((top[..., 1] > 50) & (top[..., 2] > 30)).astype(np.uint8)
    hist = cv2.calcHist([top], [0, 1], mask, [30, 16], [0, 180, 0, 256])
    cv2.normalize(hist, hist, 1, 0, cv2.NORM_L1)
    return hist
