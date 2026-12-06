"""
How good is VGGT here? Render views at known poses in a local maze and compare what VGGT
measures with the truth:

  positives  two views a short, drivable hop apart (what localisation and the map's edges
             see): relative pose error, metric scale, focal length, overlap, line of sight
  negatives  two views far apart (what a wrong place-recognition match looks like): overlap,
             which should stay low
  walls      the per-column wall distance (``wall_distance``, from the floor boundary)
             against a ray cast on the true walls, and the camera height that fits it best

Use it after changing anything in vggt_geometry.py, and to pick thresholds:

    uv run source/vggt_check.py --seed 7 --size 41 --pairs 40 --crop 1.0,0.75,0.6
"""

from __future__ import annotations

import argparse
import math
import time

import cv2
import maze_truth
import numpy as np
import vis_nav_sim as sim
from vggt_geometry import (
    CAMERA_FX,
    CAMERA_HEIGHT_M,
    VGGTGeometry,
    camera_bearings,
    reduce,
    se2_between,
    wall_distance,
    wrap,
)
from vggt_map import line_of_sight

TRUE_FX = 92.0  # simulator camera, 320 px wide


def sample_pairs(
    world, dist, rng, count: int, positive: bool
) -> list[tuple[np.ndarray, np.ndarray]]:
    free = np.argwhere(dist >= 0.09)  # (row, col) in RESOLUTION pixels, clear of walls
    pairs = []
    while len(pairs) < count:
        r, c = free[rng.integers(len(free))]
        a = np.array(
            [c * maze_truth.RESOLUTION, r * maze_truth.RESOLUTION, rng.uniform(-np.pi, np.pi)]
        )
        if positive:
            step = rng.uniform(0.0, 0.5)
            heading = a[2] + rng.uniform(-0.9, 0.9)
            b = np.array(
                [
                    a[0] + step * math.cos(heading),
                    a[1] + step * math.sin(heading),
                    wrap(a[2] + rng.uniform(-0.8, 0.8)),
                ]
            )
            if not maze_truth.segment_clear(dist, a, b, radius=0.07):
                continue
        else:
            r2, c2 = free[rng.integers(len(free))]
            b = np.array(
                [c2 * maze_truth.RESOLUTION, r2 * maze_truth.RESOLUTION, rng.uniform(-np.pi, np.pi)]
            )
            if np.hypot(*(b[:2] - a[:2])) < 2.0:
                continue
        pairs.append((a, b))
    return pairs


def evaluate(geometry: VGGTGeometry, world, pairs, batch: int = 8) -> list[dict]:
    out = []
    for start in range(0, len(pairs), batch):
        chunk = pairs[start : start + batch]
        raws = geometry.raw_batch([[world.render(*a), world.render(*b)] for a, b in chunk])
        for (a, b), r in zip(chunk, raws, strict=True):
            g = reduce(r)
            truth = se2_between(a, b)
            est = g.poses[1]
            out.append(
                {
                    "truth": truth,
                    "est": est,
                    "t_err": float(np.hypot(*(est[:2] - truth[:2]))),
                    "r_err": abs(math.degrees(wrap(est[2] - truth[2]))),
                    "scale": g.scale,
                    "fx": float(r["intrinsic"][0, 0, 0]),
                    "overlap": min(g.overlap[1], g.overlap_back[1]),
                    "los": line_of_sight(g, 0, truth[:2]),
                }
            )
    return out


def check_walls(world, poses: list[np.ndarray]) -> None:
    """Floor-boundary wall distance against the truth, and the camera height it implies."""
    segments = np.array(maze_truth.wall_segments(world), dtype=float).reshape(-1, 4)
    bearings = camera_bearings()
    ratios, heights = [], []
    for a in poses:
        image = cv2.imdecode(cv2.imencode(".jpg", world.render(*a))[1], cv2.IMREAD_COLOR)
        est = wall_distance(image)
        for u in range(4, len(bearings), 8):
            truth = maze_truth.raycast(segments, a[0], a[1], a[2] + bearings[u])
            if not (np.isfinite(truth) and truth < 3.0 and 0.25 < est[u] < 4.0):
                continue
            ratios.append(est[u] / truth)
            heights.append(CAMERA_HEIGHT_M * truth / est[u])
    r = np.array(ratios)
    close, near = np.mean(np.abs(r - 1) < 0.05), np.mean(np.abs(r - 1) < 0.15)
    print(f"\nwall distance ({len(r)} columns, JPEG): estimate / truth median {np.median(r):.3f}")
    print(
        f"  within 5% {close:.0%}, within 15% {near:.0%}, "
        f"over by >15% (unsafe) {np.mean(r > 1.15):.1%}"
    )
    print(
        f"  camera height that fits: {np.median(heights):.4f} m "
        f"(CAMERA_HEIGHT_M = {CAMERA_HEIGHT_M}, fx = {CAMERA_FX})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--size", type=int, default=41)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--crop", default="1.0", help="comma-separated centre-crop fractions")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    world = sim.Simulator(sim.Textures.find(), args.seed, rows=args.size, cols=args.size)
    dist = maze_truth.distance_map(world)
    rng = np.random.default_rng(0)
    positives = sample_pairs(world, dist, rng, args.pairs, positive=True)
    negatives = sample_pairs(world, dist, rng, args.pairs // 2, positive=False)
    check_walls(world, [a for a, _ in positives])
    geometry = VGGTGeometry()

    for crop in (float(c) for c in args.crop.split(",")):
        geometry.crop = crop
        started = time.time()
        pos = evaluate(geometry, world, positives)
        neg = evaluate(geometry, world, negatives)
        elapsed = time.time() - started
        if args.verbose:
            for p in pos:
                print(
                    f"  truth {np.round(p['truth'], 2)} est {np.round(p['est'], 2)} "
                    f"err {p['t_err']:.3f} m {p['r_err']:.1f} deg overlap {p['overlap']:.2f}"
                )
        t = np.array([p["t_err"] for p in pos])
        rot = np.array([p["r_err"] for p in pos])
        expected_fx = TRUE_FX * 518 / (320 * crop)
        fx = np.median([p["fx"] for p in pos])
        o_pos = np.array([p["overlap"] for p in pos])
        o_neg = np.array([p["overlap"] for p in neg])
        # Positives are drivable by construction, so "blocked" here is a false alarm.
        los_true = sum(1 for p in pos if p["los"] is True)
        los_false = sum(1 for p in pos if p["los"] is False)
        per_pair = elapsed / (len(pos) + len(neg))
        unknown = len(pos) - los_true - los_false
        print(f"\ncrop {crop}: {len(pos)} + {len(neg)} pairs, {per_pair:.2f}s/pair")
        print(f"  focal length: VGGT {fx:.0f} px, true {expected_fx:.0f} px")
        print(f"  translation error: median {np.median(t):.3f} m, 80% {np.percentile(t, 80):.3f} m")
        rot_80 = np.percentile(rot, 80)
        print(f"  rotation error:    median {np.median(rot):.1f} deg, 80% {rot_80:.1f} deg")
        print(f"  scale: median {np.nanmedian([p['scale'] for p in pos]):.3f} m/unit")
        print(
            f"  overlap: positives median {np.median(o_pos):.2f} "
            f"(10% {np.percentile(o_pos, 10):.2f}), "
            f"negatives median {np.median(o_neg):.2f} (90% {np.percentile(o_neg, 90):.2f})"
        )
        print(
            f"  line of sight on drivable pairs: clear {los_true}, blocked {los_false}, "
            f"unknown {unknown}"
        )


if __name__ == "__main__":
    main()
