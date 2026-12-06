"""
Closed-loop docking test on a local maze, for evaluation only.

    uv run source/dock_test.py --seed 7 --size 41 --trials 6

Each trial drives the robot with ground truth along the shortest cell route to a point some
way short of the goal (0.3-0.9 m of route, a random heading offset), then hands over to the
agent: ``act`` until it checks in or runs out of decisions. Every goal measurement the agent
makes is printed next to the truth, so the docking logic can be judged in a minute instead of
a full run. The agent never sees the truth.
"""

from __future__ import annotations

import argparse
import math
from collections import deque
from pathlib import Path

import cli
import numpy as np
from vggt_agent import VGGTAgent, load_models
from vggt_geometry import se2_between, wrap
from vggt_map import ANGULAR_PER_TICK, LINEAR_PER_TICK
from vis_nav_sdk import Action
from vis_nav_sdk.agent import decide
from vis_nav_sdk.local import local_session

ROOT = Path(__file__).resolve().parents[1]


def cell_route(world) -> list[np.ndarray]:
    """Centres (x, y metres) of the free cells from spawn to target, breadth first."""
    free = ~np.asarray(world.occupancy)
    start, goal = tuple(world.spawn_cell), tuple(world.target_cell)
    came = {start: None}
    todo = deque([start])
    while todo:
        cell = todo.popleft()
        if cell == goal:
            break
        r, c = cell
        for nb in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            inside = 0 <= nb[0] < free.shape[0] and 0 <= nb[1] < free.shape[1]
            if inside and nb not in came and free[nb]:
                came[nb] = cell
                todo.append(nb)
    route, cell = [], goal
    while cell is not None:
        route.append(np.array([cell[1], cell[0]]) * world.cell_size)
        cell = came[cell]
    return route[::-1]


def drive_to(session, world, point, obs):
    """Truth-driven: turn to ``point``, drive to it."""
    for _ in range(6):
        x, y, yaw = world.pose()
        d = math.hypot(point[0] - x, point[1] - y)
        if d < 0.03:
            break
        bearing = wrap(math.atan2(point[1] - y, point[0] - x) - yaw)
        turn = int(round(abs(bearing) / ANGULAR_PER_TICK))
        if turn:
            obs = session.step(Action.LEFT if bearing > 0 else Action.RIGHT, turn)
        obs = session.step(Action.FORWARD, max(1, int(round(d / LINEAR_PER_TICK))))
    return obs


def turn_by(session, angle, obs):
    turn = int(round(abs(angle) / ANGULAR_PER_TICK))
    if turn:
        obs = session.step(Action.LEFT if angle > 0 else Action.RIGHT, turn)
    return obs


def trial(agent, seed, rng, verbose) -> dict:
    session = local_session(f"local:{seed}", motion_seed=int(rng.integers(1000)))
    world = session.simulator
    agent.setup(session.info)
    obs = session.initial_observation
    route = cell_route(world)
    # Stop some way short of the goal, along the route.
    back = float(rng.uniform(0.3, 0.9))
    acc, stop = 0.0, len(route) - 1
    while stop > 0 and acc < back:
        acc += float(np.hypot(*(route[stop] - route[stop - 1])))
        stop -= 1
    for p in route[1 : stop + 1]:
        obs = drive_to(session, world, p, obs)
    obs = turn_by(session, float(rng.uniform(-1.2, 1.2)), obs)
    start_ticks = world.steps
    start = se2_between(np.array(world.pose()), np.array(world.target))
    print(
        f"start: goal at {np.round(start, 2)} in the robot's frame "
        f"({np.hypot(*start[:2]):.2f} m, {math.degrees(start[2]):.0f} deg)"
    )

    measure = agent._measure_goal

    def logged(image, planned_goal):
        result = measure(image, planned_goal)
        truth = se2_between(np.array(world.pose()), np.array(world.target))
        if result is not None:
            err = result[0] - truth
            print(
                f"    measured {np.round(result[0], 3)} fit {result[1]:.2f} | truth "
                f"{np.round(truth, 3)} | err {np.hypot(*err[:2]):.3f} m "
                f"{math.degrees(wrap(err[2])):.1f} deg | map {np.round(planned_goal, 3)}"
            )
        return result

    agent._measure_goal = logged
    result = None
    for _ in range(80):
        action, ticks = decide(agent.act(obs), 1)
        if action & int(Action.CHECKIN):
            result = session.checkin()
            break
        if ticks == 0:
            continue
        obs = session.step(action, max(1, min(ticks, 256)))
    del agent._measure_goal
    distance, heading = world.distance_heading()
    report = {
        "distance_m": round(distance, 3),
        "heading_deg": round(heading, 1),
        "dock_ticks": world.steps - start_ticks,
        "points": result.points if result else 0.0,
        "checked_in": result is not None,
    }
    session.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size", type=int, default=41)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--rng", type=int, default=0)
    args = parser.parse_args()

    cli.set_maze_size(args.size)
    data_dir = cli.record_exploration_data(args.seed, dest=ROOT / "data", size=args.size)
    agent = VGGTAgent(
        data_dir,
        cache_dir=ROOT / "cache" / cli.maze_name(args.seed, args.size),
        verbose=True,
        models=load_models(),
    )
    rng = np.random.default_rng(args.rng)
    reports = []
    for k in range(args.trials):
        print(f"\n=== trial {k} ===", flush=True)
        reports.append(trial(agent, args.seed, rng, True))
        print(reports[-1], flush=True)
    ok = sum(r["distance_m"] <= 0.1 and r["heading_deg"] <= 10 for r in reports)
    print(f"\nwithin 0.1 m and 10 deg: {ok}/{len(reports)}")
    for r in reports:
        print(r)


if __name__ == "__main__":
    main()
