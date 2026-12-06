"""Model-free parts of the floor agent: tracker pieces, the lattice planner, goal fusion."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))

import floor_map as fm  # noqa: E402
import grid_map as gm  # noqa: E402
from floor_agent import _chunks, _motion, fuse_goals  # noqa: E402
from vis_nav_sdk import Action  # noqa: E402


def test_fuse_goals_takes_the_largest_group():
    goals = [
        np.array([1.0, 2.0, 0.1]),
        np.array([1.02, 2.01, -0.1]),
        np.array([1.01, 1.98, 0.0]),
        np.array([4.0, 0.0, 3.0]),  # a look-alike elsewhere
    ]
    fused = fuse_goals(goals)
    assert np.allclose(fused[:2], [1.01, 1.997], atol=0.01)
    assert abs(fused[2]) < 0.01
    assert fuse_goals([]) is None


def test_mosaic_merge_keeps_both_places():
    a, b = fm.Mosaic(), fm.Mosaic()
    view = np.ones((2 * fm._HALF, 2 * fm._HALF), np.float32)
    a.add(-view, 0.0, 0.0)
    b.add(view, 6.0, -5.0)  # outside a's initial extent
    a.merge(b)
    assert a.label(0.0, 0.0, 10).mean() == pytest.approx(-1.0)
    assert a.label(6.0, -5.0, 10).mean() == pytest.approx(1.0)


def test_commanded_prior_peaks_at_the_command():
    heading = 0.7
    prior = fm.motion_prior(heading, 0.0, commanded=0.15)
    i, j = np.unravel_index(np.argmax(prior), prior.shape)
    dy, dx = fm._MOTION_GRID[0][i, j], fm._MOTION_GRID[1][i, j]
    assert dx == pytest.approx(0.15 * math.cos(heading), abs=0.011)
    assert dy == pytest.approx(0.15 * math.sin(heading), abs=0.011)
    # Blocked (no motion) stays possible.
    assert prior[fm.MOTION_PX, fm.MOTION_PX] > 0.1 * prior.max()


def test_arc_commands_drive_and_turn():
    assert np.allclose(_motion(Action.FORWARD | Action.LEFT, 5), [0.15, 0.3])
    assert np.allclose(_motion(Action.FORWARD | Action.RIGHT, 2), [0.06, -0.12])
    assert np.allclose(_motion(Action.BACKWARD | Action.LEFT, 1), [-0.03, -0.06])
    assert _chunks(Action.LEFT, 12) == [(Action.LEFT, 5), (Action.LEFT, 5), (Action.LEFT, 2)]


def test_lattice_plan_goes_round_the_wall():
    # An L-shaped corridor: along +x to (0.8, 0), then up to (0.8, 0.8); a wall inside the L.
    g = gm.GridMap()
    for p in [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (4, 1), (4, 2), (4, 3), (4, 4)]:
        g.driven.add(p)
    for p in [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3)]:
        g.walls[p] = 20
    planned = g.plan(np.zeros(3), np.array([0.8, 0.8, math.pi / 2]))
    assert planned is not None
    route, ticks = planned
    assert np.allclose(route[-1], [0.8, 0.8])
    assert any(p[0] > 0.6 and p[1] < 0.2 for p in route[1:-1])  # via the corner
    for a, b in zip(route[:-1], route[1:], strict=True):
        assert gm._clear(g.wall_points(), a, b, 0.1)
    # 1.6 m and a quarter turn: about 53 + 26 ticks.
    assert 70 < ticks < 90


def test_collision_prior_covers_the_drive_before_the_hit():
    # Heading 0 before the frame, spun to 0.85 rad by a wall: the robot may have driven up
    # to a frame's worth along +x first, so positions along that drive stay likely.
    prior = fm.motion_prior(0.85, 0.85, collision=True)
    dy, dx = fm._MOTION_GRID

    def at(x: float, y: float) -> float:
        i, j = np.unravel_index(np.argmin((dx - x) ** 2 + (dy - y) ** 2), dx.shape)
        return float(prior[i, j])

    assert at(0.12, 0.0) > 0.5 * prior.max()
    assert at(0.12, 0.0) > 4 * at(-0.12, 0.0)  # ahead, not behind where it started
