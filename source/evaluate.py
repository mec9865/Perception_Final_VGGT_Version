"""
Score the VGGT agent on local mazes, headless, with the simulator's ground truth.

    uv run source/evaluate.py --seeds 7,8,9 --size 41
    uv run source/evaluate.py --seeds 7 --size 41 --verbose      # every decision

For each seed: record the exploration data (first time only), build or load the map, run one
attempt on the local simulator exactly as ``run()`` would (setup, then act/step until check-in
or the budget), and report what a check-in scored: distance, heading, ticks against the
oracle's, SPL and rubric points. A top-down picture of the maze and the robot's route goes
to ``runs/<maze>.png``. Nothing here is visible to the agent.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cli
import maze_truth
import numpy as np
from floor_agent import FloorAgent
from vggt_agent import VGGTAgent, load_models
from vis_nav_sdk import Action
from vis_nav_sdk.agent import decide
from vis_nav_sdk.local import local_session

ROOT = Path(__file__).resolve().parents[1]
MAX_DECISIONS = 2000


def run_one(
    seed: int,
    size: int,
    models,
    *,
    subsample: int,
    motion_seed: int,
    verbose: bool,
    max_ticks: int,
    agent_kind: str = "vggt",
    capture_every: int = 5,
    drop_every: int = 0,
) -> dict:
    cli.set_maze_size(size)
    data_dir = cli.record_exploration_data(
        seed, dest=ROOT / "data", size=size, capture_every=capture_every
    )
    name = cli.maze_name(seed, size, capture_every)
    agent_class = FloorAgent if agent_kind == "floor" else VGGTAgent
    agent = agent_class(
        data_dir,
        cache_dir=ROOT / "cache" / name,
        subsample=subsample,
        verbose=verbose,
        models=models,
    )
    truth_dir = maze_truth.exploration_poses(
        seed, size, ROOT / "data" / f"{name}-truth", capture_every
    )
    map_audit = maze_truth.audit_map(agent.map, truth_dir)
    print(f"map audit (truth): {json.dumps(map_audit)}", flush=True)
    session = local_session(f"local:{seed}", motion_seed=motion_seed, max_steps=max_ticks)
    world = session.simulator
    started = time.time()
    agent.setup(session.info)
    goal = getattr(agent, "goal", None)
    if goal is not None:
        # The goal in the spawn frame against the truth (evaluation only).
        sx, sy, _ = world.spawn
        tx, ty, tyaw = world.target
        err = np.hypot(goal[0] - (tx - sx), goal[1] - (ty - sy))
        yaw_err = np.degrees(abs((goal[2] - tyaw + np.pi) % (2 * np.pi) - np.pi))
        print(f"goal placement error: {err:.3f} m, {yaw_err:.1f} deg", flush=True)
    obs = session.initial_observation
    trail = [world.pose()]
    result = None
    reason = "decision limit"
    steps = 0
    for _ in range(MAX_DECISIONS):
        action, ticks = decide(agent.act(obs), 1)
        if action & int(Action.CHECKIN):
            result = session.checkin()
            reason = "checked in"
            break
        if action & int(Action.QUIT):
            reason = "agent quit"
            break
        if obs.steps_left <= 0:
            reason = "step budget"
            break
        if ticks == 0:
            continue
        steps += 1
        if drop_every and steps % drop_every == 0:
            # A dropped connection whose step the server never applied: the resumed session
            # hands back the state it is in, unchanged.
            if verbose:
                print(f"    dropped {Action(action).name} x{ticks}")
            continue
        obs = session.step(action, max(1, min(ticks, obs.steps_left, 256)))
        trail.append(world.pose())
        if verbose:
            sx, sy, _ = world.spawn
            x, y, yaw = world.pose()
            truth = np.round([x - sx, y - sy, yaw], 3).tolist()
            print(f"    truth {truth} after {Action(action).name} x{ticks}")
    distance, heading = world.distance_heading()
    report = {
        "seed": seed,
        "size": size,
        "motion_seed": motion_seed,
        "reason": reason,
        "ticks": world.steps,
        "oracle_ticks": world.oracle_steps,
        "distance_m": round(distance, 3),
        "heading_deg": round(heading, 1),
        "tier": result.goal_tier if result else "none",
        "spl": round(result.spl, 3) if result else 0.0,
        "points": result.points if result else 0.0,
        "decisions": agent.cycles,
        "wall_s": round(time.time() - started, 1),
        "false_shortcuts": map_audit["false_shortcuts"],
    }
    maze_truth.draw(world, trail, ROOT / "runs" / f"{name}.png")
    session.close()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", default="7", help="comma-separated maze seeds")
    parser.add_argument("--size", type=int, default=41, help="maze size N (N x N, odd)")
    parser.add_argument(
        "--subsample", type=int, default=0, help="map node every Nth frame (0: keyframes)"
    )
    parser.add_argument("--motion-seed", type=int, default=1, help="motion noise seed")
    parser.add_argument("--max-ticks", type=int, default=20000, help="tick budget per run")
    parser.add_argument(
        "--drop-every", type=int, default=0, help="lose every Nth step unapplied (reconnects)"
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--agent", choices=("vggt", "floor"), default="vggt")
    parser.add_argument(
        "--capture-every", type=int, default=5, help="ticks between recorded exploration frames"
    )
    args = parser.parse_args()

    models = load_models()
    reports = []
    for seed in (int(s) for s in args.seeds.split(",")):
        print(f"\n=== maze {seed}, {args.size}x{args.size} ===", flush=True)
        report = run_one(
            seed,
            args.size,
            models,
            subsample=args.subsample,
            motion_seed=args.motion_seed,
            verbose=args.verbose,
            max_ticks=args.max_ticks,
            agent_kind=args.agent,
            capture_every=args.capture_every,
            drop_every=args.drop_every,
        )
        print(json.dumps(report), flush=True)
        reports.append(report)

    print("\nseed  tier      dist_m  head_deg  ticks  oracle  spl    points")
    for r in reports:
        print(
            f"{r['seed']:<5} {r['tier']:<9} {r['distance_m']:<7} {r['heading_deg']:<9} "
            f"{r['ticks']:<6} {r['oracle_ticks']:<7} {r['spl']:<6} {r['points']}"
        )
    reached = [r for r in reports if r["tier"] != "failed" and r["tier"] != "none"]
    print(
        f"reached {len(reached)}/{len(reports)}, mean points "
        f"{np.mean([r['points'] for r in reports]):.2f}, "
        f"mean SPL {np.mean([r['spl'] for r in reports]):.3f}"
    )


if __name__ == "__main__":
    main()
