"""
Turn one recorded challenge attempt into report material, for the practice-results ZIP.

    uv run source/practice_report.py <attempt dir> --challenge <id> [--clip]

The attempt directory holds what a run left there: ``terminal.log`` (the run's output) and
``run/`` (``floor_agent.py --record-frames``: every tracked frame, ``track.jsonl``,
``routes.jsonl``, ``session.json`` and the four target views). This writes next to them:

- ``result.json``: the server's own record of the session (``Client.session``), verbatim;
- ``info.json``: the session as the agent saw it, the attempt number, link and timing;
- ``scorecard.png``: the score drawn from ``result.json`` (not a website screenshot: the
  attempt page needs a signed-in browser; its link is on the card);
- ``trajectory.csv``: the agent's own pose estimate for every tracked frame (spawn frame;
  the server gives no true pose), with the command each frame was tracked with;
- ``events.log``: the agent's decisions from the run's output (cycles, routes, re-plans,
  blocked moves, docking, the result);
- ``first_frame.png``, ``map_plan.png`` (map and first route), ``map_run.png`` (every route
  and the track driven), and with ``--clip`` ``clip.mp4``: the frames of the approach and
  docking, with the agent's state written on them.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path

import cli
import cv2
import matplotlib
import numpy as np
from floor_nav import CACHE_VERSION, FloorNav

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://visual-navigation-challenge.ai4ce.dev"
EVENT = re.compile(
    r"^(cycle \d+|  route:|  blocked|  dock \d+|.*docking scan|  \S+ x\d+ applied|goal|floor goal"
    r"|connection lost|reconnected|step cap|│)"
)
CLIP_FRAMES = 90  # frames of the approach and docking in the clip
CLIP_FPS = 8


def attempt_ids(log: str) -> tuple[int | None, str | None]:
    """The attempt number and session id the SDK printed."""
    found = re.search(r"attempt (\d+)\s+·\s+session ([0-9a-f]+)", log)
    return (int(found.group(1)), found.group(2)) if found else (None, None)


def server_record(session_id: str) -> dict:
    from vis_nav_sdk import Client

    cli.load_dotenv()
    return Client(os.environ["VIS_NAV_API_KEY"]).session(session_id)


def scorecard(result: dict, title: str, link: str, out: Path) -> None:
    """The score, drawn from the server's record of the session."""
    r = result.get("result") or {}
    score = r.get("score") or {}
    arrival = r.get("arrival") or {}
    awarded = score.get("awarded") or {}
    lines = [
        (f"{score.get('points', 0):g} / {score.get('max_points', 10):g} points", 26, "black"),
        (f"goal tier: {r.get('goal_tier', result.get('status', '?'))}", 15, "black"),
        (f"steps: {r.get('nav_steps', result.get('steps_used', '?'))}", 15, "black"),
        (
            "final distance: "
            + (f"{arrival['distance_m']:.3f} m" if "distance_m" in arrival else "not reported"),
            15,
            "black",
        ),
        (
            "heading error: "
            + (f"{arrival['heading_deg']:.1f} deg" if "heading_deg" in arrival else "not reported"),
            15,
            "black",
        ),
        (f"SPL: {r.get('spl', 0):.2f}", 15, "black"),
        ("awarded: " + ", ".join(f"{k} {v:g}" for k, v in awarded.items()), 13, "black"),
        (f"session {result.get('id')} · status {result.get('status')}", 11, "dimgray"),
        (link, 9, "navy"),
        (
            "Drawn from the server's session record (result.json), not a website screenshot.",
            9,
            "firebrick",
        ),
    ]
    fig = plt.figure(figsize=(7.5, 4.6))
    fig.text(0.04, 0.93, title, fontsize=14, weight="bold")
    y = 0.82
    for text, size, colour in lines:
        fig.text(0.04, y, text, fontsize=size, color=colour)
        y -= 0.035 + size / 400
    fig.savefig(out, dpi=120)
    plt.close(fig)


def action_name(value: int) -> str:
    """The SDK action flags of a recorded command, e.g. ``FORWARD|LEFT``."""
    from vis_nav_sdk import Action

    try:
        return str(Action(value).name or value)
    except ValueError:
        return str(value)


def trajectory(run: Path, out: Path) -> list[dict]:
    rows = [json.loads(line) for line in (run / "track.jsonl").read_text().splitlines()]
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            ["frame", "cycle", "mode", "x_m", "y_m", "yaw_rad", "forward_m", "turn_rad", "sent"]
        )
        for r in rows:
            sent = "" if r["sent"] is None else f"{action_name(r['sent'][0])}x{r['sent'][1]}"
            w.writerow([r["frame"], r["cycle"], r["mode"], *r["pose"], *r["motion"], sent])
    return rows


def maps(floor: FloorNav, rows: list[dict], routes: list[dict], goal, plan: Path, run: Path):
    walls = floor.grid.wall_points()
    track = np.array([r["pose"] for r in rows]) if rows else np.zeros((0, 3))
    for path, every in ((plan, False), (run, True)):
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.plot(walls[:, 0], walls[:, 1], "k.", ms=1.5)
        shown = routes if every else routes[:1]
        for i, r in enumerate(shown):
            pts = np.array([r["from"][:2], *r["waypoints"]])
            ax.plot(
                pts[:, 0],
                pts[:, 1],
                "-",
                color="tab:blue",
                lw=2 if i == 0 else 0.8,
                alpha=1.0 if i == 0 else 0.5,
                label="planned route" if i == 0 else None,
            )
        if every and len(track):
            ax.plot(
                track[:, 0], track[:, 1], "-", color="tab:red", lw=1.2, label="driven (tracked)"
            )
            ax.plot(*track[-1, :2], "rs", ms=8, label="check-in (tracked)")
        ax.plot(0, 0, "go", ms=9, label="spawn")
        if goal is not None:
            ax.plot(goal[0], goal[1], "y*", ms=18, mec="k", label="goal (placed)")
            ax.arrow(
                goal[0],
                goal[1],
                0.25 * np.cos(goal[2]),
                0.25 * np.sin(goal[2]),
                color="k",
                width=0.01,
            )
        ax.set_aspect("equal")
        ax.grid(True, lw=0.3)
        ax.legend(loc="upper right", fontsize=8)
        ax.set_title(
            (
                "route planned at the start"
                if not every
                else f"{len(routes)} routes planned, track driven"
            )
            + " (spawn frame, metres)"
        )
        fig.savefig(path, dpi=110)
        plt.close(fig)


def clip(run: Path, rows: list[dict], out: Path) -> None:
    """The last ``CLIP_FRAMES`` tracked frames (approach and docking), with the state."""
    chosen = rows[-CLIP_FRAMES:]
    writer = None
    for r in chosen:
        image = cv2.imread(str(run / f"{r['frame']:05d}.png"))
        if image is None:
            continue
        image = cv2.resize(image, (image.shape[1] * 2, image.shape[0] * 2))
        x, y, yaw = r["pose"]
        text = f"frame {r['frame']}  {r['mode']}  x {x:.2f} y {y:.2f} yaw {np.degrees(yaw):.0f}"
        cv2.putText(image, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(image, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        if writer is None:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out), fourcc, CLIP_FPS, (image.shape[1], image.shape[0]))
        writer.write(image)
    if writer is not None:
        writer.release()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", help="attempt directory (terminal.log, run/)")
    parser.add_argument("--challenge", required=True)
    parser.add_argument("--title", default="")
    parser.add_argument("--clip", action="store_true")
    args = parser.parse_args()
    attempt = Path(args.attempt)
    run = attempt / "run"
    log = (attempt / "terminal.log").read_text(encoding="utf-8", errors="replace")
    number, session_id = attempt_ids(log)
    link = f"{SITE}/challenges/{args.challenge}/attempts/{session_id}" if session_id else ""
    result = server_record(session_id) if session_id else {"status": "no session id in the log"}
    (attempt / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    session = {}
    if (run / "session.json").exists():
        session = json.loads((run / "session.json").read_text(encoding="utf-8"))
    info = {
        "map": args.title,
        "challenge_id": args.challenge,
        "attempt_number": number,
        "session_id": session_id,
        "attempt_link": link,
        "started_at_ms": result.get("started_at"),
        "ended_at_ms": result.get("ended_at"),
        "status": result.get("status"),
        "steps_used": result.get("steps_used"),
        "timing": result.get("timing"),
        "session_info_seen_by_agent": session,
    }
    (attempt / "info.json").write_text(json.dumps(info, indent=1, default=str), encoding="utf-8")
    title = f"{args.title} · attempt {number}" if number else args.title
    scorecard(result, title, link, attempt / "scorecard.png")
    events = [line for line in log.splitlines() if EVENT.match(line)]
    (attempt / "events.log").write_text("\n".join(events) + "\n", encoding="utf-8")
    rows = trajectory(run, attempt / "trajectory.csv") if (run / "track.jsonl").exists() else []
    routes = []
    if (run / "routes.jsonl").exists():
        routes = [json.loads(line) for line in (run / "routes.jsonl").read_text().splitlines()]
    if rows:
        first = cv2.imread(str(run / f"{rows[0]['frame']:05d}.png"))
        cv2.imwrite(str(attempt / "first_frame.png"), first)
    goal = session.get("goal_spawn_frame")
    floor = FloorNav._load(ROOT / "cache" / args.challenge / f"floor_nav_v{CACHE_VERSION}.npz")
    maps(floor, rows, routes, goal, attempt / "map_plan.png", attempt / "map_run.png")
    if args.clip and rows:
        clip(run, rows, attempt / "clip.mp4")
    print(
        f"{attempt}: attempt {number}, session {session_id}, {len(rows)} frames, "
        f"{len(routes)} routes, status {result.get('status')}"
    )


if __name__ == "__main__":
    main()
