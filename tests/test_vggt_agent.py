"""The VGGT agent's model-free parts: planar transforms, VGGT output reduction (metric scale
from the floor, planar poses), line of sight, and the tick-cost planner. No weights needed;
skipped where torch is not installed (the plain dev environment)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
pytest.importorskip("torch")

from vggt_geometry import (  # noqa: E402
    CAMERA_FX,
    CAMERA_HEIGHT_M,
    FAR_M,
    FLOOR_COLOURS,
    Geometry,
    camera_bearings,
    reduce,
    se2_between,
    se2_compose,
    se2_inverse,
    wall_distance,  # noqa: E402
)
from vggt_map import (  # noqa: E402
    ANGULAR_PER_TICK,
    LINEAR_PER_TICK,
    Node,
    TopoMap,
    keyframes,
    line_of_sight,
)


def test_se2_round_trip():
    a = np.array([1.0, -2.0, 0.7])
    b = np.array([0.3, 0.4, -2.0])
    assert np.allclose(se2_compose(a, se2_inverse(a)), 0, atol=1e-9)
    assert np.allclose(se2_compose(a, se2_between(a, b)), b, atol=1e-9)


def _camera(centre_x: float, centre_z: float, yaw: float) -> np.ndarray:
    """OpenCV camera-from-world for a camera at (x, 0, z) turned ``yaw`` to the left."""
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    centre = np.array([centre_x, 0.0, centre_z])
    return np.hstack([rot, (-rot @ centre)[:, None]])


def _floor_depth(h: int, w: int, fy: float, cy: float, height: float, wall: float) -> np.ndarray:
    """Depth of a flat floor ``height`` below the camera, a wall at ``wall`` above the horizon."""
    depth = np.full((h, w), wall)
    rows = np.arange(h)
    below = rows > cy + 1
    depth[below] = np.minimum(height * fy / (rows[below] - cy), wall)[:, None]
    return depth


def test_reduce_recovers_metric_planar_poses():
    h, w, f = 98, 130, 60.0
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    vggt_height = 0.5  # the floor is 0.5 VGGT units below the camera
    depth = _floor_depth(h, w, f, h / 2, vggt_height, wall=4.0)
    raw = {
        "extrinsic": np.stack([_camera(0, 0, 0), _camera(-1.0, 2.0, 0.4)]),
        "intrinsic": np.stack([k, k]),
        "depth": np.stack([depth, depth]),
        "conf": np.ones((2, h, w)),
    }
    g = reduce(raw)
    scale = CAMERA_HEIGHT_M / vggt_height
    assert g.scale == pytest.approx(scale, rel=0.05)
    # x forward = world z, y left = -world x
    assert g.poses[1] == pytest.approx([2.0 * scale, 1.0 * scale, 0.4], abs=0.02)
    assert g.overlap[0] == 1.0


def _geometry(scan_m: float) -> Geometry:
    w = 200
    bearings = -np.arctan((np.arange(w) - w / 2) / 60.0)  # about +-59 degrees
    return Geometry(
        poses=np.zeros((1, 3)),
        scale=1.0,
        horizon=np.full((1, w), scan_m),
        bearings=bearings,
        overlap=np.ones(1),
        overlap_back=np.ones(1),
        confidence=np.ones(1),
    )


def test_wall_distance_reads_the_floor_boundary():
    # Floor below row 160, a wall above it; columns 0..99 open to the far plane.
    image = np.full((240, 320, 3), 40, np.uint8)
    image[160:] = FLOOR_COLOURS[0].astype(np.uint8)
    image[121:, :100] = FLOOR_COLOURS[1].astype(np.uint8)
    distance = wall_distance(image)
    depth = CAMERA_HEIGHT_M * CAMERA_FX / (160 + 0.5 - 120)
    bearings = camera_bearings()
    u = 200
    # 1%: each column takes the shorter of its neighbours' rays, a small safety margin.
    assert distance[u] == pytest.approx(depth / math.cos(bearings[u]), rel=1e-2)
    assert distance[50] == pytest.approx(FAR_M)
    # The column next to the wall edge takes the nearer neighbour's distance.
    assert distance[99] < FAR_M


def test_keyframes_follow_the_recorded_motion():
    # One FORWARD frame is 0.15 m and one turn frame 0.3 rad; nodes every 0.3 m or 0.6 rad.
    actions = [["IDLE"]] * 3 + [["FORWARD"]] * 4 + [["LEFT"]] * 4 + [["IDLE"]] * 3
    kept = keyframes(actions)
    assert kept == [0, 5, 7, 9, 11]  # nothing for the IDLE frames
    assert keyframes([["IDLE"]] * 5) == [0]


def test_line_of_sight():
    g = _geometry(1.0)
    assert line_of_sight(g, 0, np.array([0.5, 0.0])) is True
    assert line_of_sight(g, 0, np.array([1.2, 0.0])) is False
    assert line_of_sight(g, 0, np.array([-0.5, 0.0])) is None  # behind: not visible


def _map(edges: list[list[float]], n: int) -> TopoMap:
    topo = TopoMap([Node(Path(f"{i}.jpg"), 0, i) for i in range(n)], [(0, n)], np.zeros((n, 4)))
    topo._set_edges(np.array(edges, dtype=float))
    return topo


def test_plan_prices_turns_and_takes_the_cheaper_route():
    # 0 -> 1 -> 2 straight ahead, 0.3 m each; a detour 0 -> 3 -> 2 via a node to the left.
    edges = [
        [0, 1, 0.3, 0.0, 0.0, 0],
        [1, 2, 0.3, 0.0, 0.0, 0],
        [0, 3, 0.3, 0.3, 0.0, 0],
        [3, 2, 0.3, -0.3, 0.0, 0],
    ]
    topo = _map(edges, 4)
    plan = topo.plan(0, np.zeros(3), [(2, np.zeros(3))])
    assert plan is not None
    assert plan.nodes == [0, 1, 2, -1]
    assert plan.cost == pytest.approx(0.6 / LINEAR_PER_TICK)
    assert plan.poses[-1] == pytest.approx([0.6, 0.0, 0.0])

    # Facing backwards, the route costs a half turn more.
    back = topo.plan(0, np.array([0.0, 0.0, math.pi]), [(2, np.zeros(3))])
    assert back.cost == pytest.approx(0.6 / LINEAR_PER_TICK + math.pi / ANGULAR_PER_TICK)

    # A blocked edge is avoided.
    blocked = topo.plan(0, np.zeros(3), [(2, np.zeros(3))], penalty={(1, 2): 1e6})
    assert blocked.nodes == [0, 3, 2, -1]


def test_plan_pays_the_final_turn_to_the_goal_heading():
    topo = _map([[0, 1, 0.3, 0.0, 0.0, 0]], 2)
    plan = topo.plan(0, np.zeros(3), [(1, np.array([0.0, 0.0, math.pi / 2]))])
    assert plan.cost == pytest.approx(0.3 / LINEAR_PER_TICK + (math.pi / 2) / ANGULAR_PER_TICK)
