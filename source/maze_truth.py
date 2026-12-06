"""
Ground truth about a local maze, for evaluation only (the agent never sees it).

The simulator's ``grid`` is the classic maze layout where '#' cells are wall *joints*: walls
are thin and run between the centres of 4-adjacent '#' cells, at ``(col, row) * cell_size``
metres. Measured: from the spawn at col 1 the robot (radius ~0.06 m) stops 0.06 m short of
x = 0.0 and x = 0.4, the centres of the '#' cells either side, so a corridor is two cells,
0.4 m, wide.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

RESOLUTION = 0.01  # metres per pixel of the distance map


def wall_segments(world) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    grid, cell = world.grid, world.cell_size
    rows, cols = len(grid), len(grid[0])
    segments = []
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] != "#":
                continue
            here = (c * cell, r * cell)
            if c + 1 < cols and grid[r][c + 1] == "#":
                segments.append((here, ((c + 1) * cell, r * cell)))
            if r + 1 < rows and grid[r + 1][c] == "#":
                segments.append((here, (c * cell, (r + 1) * cell)))
            segments.append((here, here))
    return segments


def distance_map(world) -> np.ndarray:
    """Metres from every point (row = y / RESOLUTION, col = x / RESOLUTION) to the nearest wall."""
    rows, cols = len(world.grid), len(world.grid[0])
    h = int(round((rows - 1) * world.cell_size / RESOLUTION)) + 1
    w = int(round((cols - 1) * world.cell_size / RESOLUTION)) + 1
    free = np.full((h, w), 255, np.uint8)
    for (x0, y0), (x1, y1) in wall_segments(world):
        p0 = (int(round(x0 / RESOLUTION)), int(round(y0 / RESOLUTION)))
        p1 = (int(round(x1 / RESOLUTION)), int(round(y1 / RESOLUTION)))
        cv2.line(free, p0, p1, 0, 1)
    return cv2.distanceTransform(free, cv2.DIST_L2, 5) * RESOLUTION


def exploration_poses(seed: int, size: int | None, dest: Path, capture_every: int = 5) -> Path:
    """The true pose of every exploration frame, as ``<dest>/traj_<i>/poses.json``: the
    recording ``cli.record_exploration_data`` makes, repeated with the simulator's own
    ground-truth files (same seeds, so the frames are identical). Kept apart from the
    agent's data directory; recorded once."""
    if (dest / "traj_0" / "poses.json").exists():
        return dest
    import vis_nav_sim as sim

    shape = {} if size is None else {"rows": size, "cols": size}
    world = sim.Simulator(
        sim.Textures.find(), seed, motion_noise=sim.DEFAULT_NOISE, motion_seed=seed, **shape
    )
    world.record(dest, routes=3, seed=seed, capture_every=capture_every, student_files=False)
    return dest


def audit_map(topo, truth_dir: Path) -> dict:
    """Map edges against the truth: odometry error, and shortcuts that join places further
    apart than measured (``false``: off by more than 0.3 m)."""
    import json

    from vggt_geometry import se2_between, wrap

    poses = {}
    truth = []
    for node in topo.nodes:
        if node.trajectory not in poses:
            path = truth_dir / f"traj_{node.trajectory}" / "poses.json"
            poses[node.trajectory] = json.loads(path.read_text())
        truth.append(np.array(poses[node.trajectory][node.index]))
    odo, short = [], []
    for i, edges in enumerate(topo.adjacency):
        for e in edges:
            if e.to < i:
                continue
            t = se2_between(truth[i], truth[e.to])
            err = (float(np.hypot(*(e.transform[:2] - t[:2]))), abs(wrap(e.transform[2] - t[2])))
            (short if e.kind == "shortcut" else odo).append(err)
    odo, short = np.array(odo).reshape(-1, 2), np.array(short).reshape(-1, 2)
    return {
        "odometry_edges": len(odo),
        "odometry_pos_err_median": round(float(np.median(odo[:, 0])), 3) if len(odo) else None,
        "odometry_yaw_err_median_deg": round(float(np.degrees(np.median(odo[:, 1]))), 1)
        if len(odo)
        else None,
        "shortcuts": len(short),
        "false_shortcuts": int(np.sum(short[:, 0] > 0.3)) if len(short) else 0,
    }


def raycast(segments: np.ndarray, x: float, y: float, angle: float) -> float:
    """Metres from (x, y) along ``angle`` to the first wall; ``segments`` is
    ``np.array(wall_segments(world)).reshape(-1, 4)``. Infinite if nothing is hit."""
    dx, dy = np.cos(angle), np.sin(angle)
    ax, ay, bx, by = segments.T
    ex, ey = bx - ax, by - ay
    den = dx * ey - dy * ex
    with np.errstate(divide="ignore", invalid="ignore"):
        t = ((ax - x) * ey - (ay - y) * ex) / den
        u = ((ax - x) * dy - (ay - y) * dx) / den
    hit = (np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
    return float(t[hit].min()) if hit.any() else float("inf")


def segment_clear(dist: np.ndarray, a, b, radius: float = 0.06) -> bool:
    """Whether a disc of ``radius`` can slide from ``a`` to ``b`` (x, y metres)."""
    a, b = np.asarray(a[:2], float), np.asarray(b[:2], float)
    n = max(2, int(np.hypot(*(b - a)) / RESOLUTION))
    for s in np.linspace(0, 1, n):
        x, y = a + s * (b - a)
        r, c = int(round(y / RESOLUTION)), int(round(x / RESOLUTION))
        if not (0 <= r < dist.shape[0] and 0 <= c < dist.shape[1]) or dist[r, c] < radius:
            return False
    return True


def draw(world, trail, out, px_per_m: int = 80) -> None:
    """Top-down picture: walls, the robot's route (orange), start (blue), goal (red, with
    its heading)."""
    rows, cols = len(world.grid), len(world.grid[0])
    cell = world.cell_size
    size = (int((rows + 1) * cell * px_per_m), int((cols + 1) * cell * px_per_m))
    image = np.full((*size, 3), 255, np.uint8)
    margin = cell * px_per_m / 2

    def p(x: float, y: float) -> tuple[int, int]:
        return int(round(x * px_per_m + margin)), int(round(y * px_per_m + margin))

    for (x0, y0), (x1, y1) in wall_segments(world):
        cv2.line(image, p(x0, y0), p(x1, y1), (40, 40, 40), 2)
    for a, b in zip(trail[:-1], trail[1:], strict=False):
        cv2.line(image, p(a[0], a[1]), p(b[0], b[1]), (30, 120, 240), 2)
    sx, sy, _ = world.spawn
    gx, gy, gyaw = world.target
    cv2.circle(image, p(sx, sy), 6, (255, 80, 0), -1)
    cv2.circle(image, p(gx, gy), 6, (0, 0, 230), -1)
    cv2.arrowedLine(
        image, p(gx, gy), p(gx + 0.3 * np.cos(gyaw), gy + 0.3 * np.sin(gyaw)), (0, 0, 230), 2
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), image)
