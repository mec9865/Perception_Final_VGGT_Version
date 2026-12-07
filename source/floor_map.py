"""
Metric tracking and mapping from the maze's own structure (numpy and OpenCV only).

The simulator's mazes have two regularities a camera can read:

* Walls run along two perpendicular axes, on lines 0.4 m apart. A frame's wall scan
  (``wall_distance``) gives the robot's heading modulo 90 degrees to about 0.6 degrees.
* The floor is tiled in 0.2 m squares on the same grid, each blue or white at random. Seen
  from above (the camera is level at a known height), tile edges fix the position modulo
  0.2 m in both axes, and two frames' floors overlaid give the motion between them.

The map frame is the spawn's: origin at the spawn (a cell centre), x along its heading.
There, walls lie on x, y = 0.2 + 0.4 k and tile edges on x, y = 0.2 k.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np
from vggt_geometry import (
    CAMERA_FX,
    CAMERA_HEIGHT_M,
    CAMERA_SIZE,
    FLOOR_COLOURS,
    FLOOR_TOLERANCE,
    camera_bearings,
    wall_distance,
    wrap,
)

TILE = 0.2  # floor tile size, metres
PITCH = 0.4  # corridor pitch: walls on 0.2 + 0.4 k
WALL_OFFSET = 0.2
RES = 0.01  # metres per top-down pixel
VIEW = 1.2  # top-down window half-size, metres (floor beyond ~1.2 m is too coarse)
NEAR = 0.12  # nearest floor the camera sees, metres
MANHATTAN_STEP = math.radians(0.5)
MANHATTAN_MIN_RATIO = 1.1  # peak over the next-best direction 5+ degrees away
SNAP_MAX = 0.06  # largest tile-lattice correction trusted in one frame, metres
PRIOR_WEIGHT = 0.01  # registration score lost per (0.1 m)^2 away from the prediction


# -- per-frame measurements


def scan_points(scan: np.ndarray, max_range: float = 1.8) -> tuple[np.ndarray, np.ndarray]:
    """Wall points (forward, left) and their ranges, from a ``wall_distance`` scan. Columns
    where the wall reaches the bottom of the image are left out: ``wall_distance`` reports
    the nearest distance the camera can see there, a line at a fixed 0.165 m ahead that
    moves with the robot and would pin the wall lattice and the heading to it."""
    bearings = camera_bearings(len(scan))
    nearest = CAMERA_HEIGHT_M * CAMERA_FX / (CAMERA_SIZE[1] / 2 - 0.5)  # forward distance
    ok = (scan < max_range) & (scan * np.cos(bearings) > nearest + 0.02)
    pts = np.stack([scan[ok] * np.cos(bearings[ok]), scan[ok] * np.sin(bearings[ok])], 1)
    return pts, scan[ok]


_CANDIDATES = np.arange(-math.pi / 4, math.pi / 4, MANHATTAN_STEP)


def wall_heading(points: np.ndarray) -> tuple[float | None, float]:
    """Direction of the walls (modulo 90 degrees) in the robot's frame, and a confidence: the
    best direction's score over the best one 5+ degrees away. Each candidate rotates the
    points; walls along the axes then pile up into a few narrow bins."""
    if len(points) < 30:
        return None, 0.0
    scores = np.empty(len(_CANDIDATES))
    for k, th in enumerate(_CANDIDATES):
        c, s = math.cos(th), math.sin(th)
        q = points @ np.array([[c, -s], [s, c]])
        total = 0.0
        for col in (0, 1):
            h = np.bincount(np.floor((q[:, col] + 3) / 0.015).astype(int)).astype(float)
            total += float(np.sum(h * h))
        scores[k] = total
    i = int(np.argmax(scores))
    left, right = scores[i - 1], scores[(i + 1) % len(scores)]
    den = left - 2 * scores[i] + right
    offset = 0.5 * (left - right) / den if den != 0 else 0.0
    far = np.abs(np.angle(np.exp(4j * (_CANDIDATES - _CANDIDATES[i])))) / 4 > math.radians(5)
    second = scores[far].max() if far.any() else 1.0
    return float(_CANDIDATES[i] + offset * MANHATTAN_STEP), float(scores[i] / max(second, 1.0))


def snap_heading(predicted: float, wall_dir: float | None) -> float | None:
    """The heading nearest ``predicted`` that puts walls on the axes, or None."""
    if wall_dir is None:
        return None
    # walls at map angle 0 mod 90 appear at -heading in the robot's frame
    return wrap(predicted + float(np.angle(np.exp(4j * (-wall_dir - predicted)))) / 4)


def heading_near(points: np.ndarray, previous: float, max_turn: float) -> float | None:
    """The heading within ``max_turn`` of ``previous`` that best lines the walls up with the
    map axes (a window narrower than 45 degrees holds one solution), or None when too few
    walls are seen."""
    if len(points) < 20:
        return None
    best, best_score = None, -1.0
    for heading in previous + np.arange(-max_turn, max_turn + 1e-9, MANHATTAN_STEP):
        c, s = math.cos(heading), math.sin(heading)
        q = points @ np.array([[c, -s], [s, c]]).T  # map axes
        total = 0.0
        for col in (0, 1):
            h = np.bincount(np.floor((q[:, col] + 3) / 0.015).astype(int)).astype(float)
            total += float(np.sum(h * h))
        if total > best_score:
            best, best_score = float(heading), total
    return wrap(best) if best is not None else None


_HALF = int(round(VIEW / RES))
_GRID = (np.arange(-_HALF, _HALF) + 0.5) * RES  # top-down pixel centres, metres


def floor_view(image: np.ndarray, heading: float, height: float = CAMERA_HEIGHT_M) -> np.ndarray:
    """The floor around the robot from above, in map axes (row = +y... see below): +1 blue,
    -1 white, 0 unseen. Pixel (r, c) is the map offset (x, y) = (_GRID[c], _GRID[r]) from
    the robot. ``height``: the camera's (the target views' is lower)."""
    h, w = image.shape[:2]
    f = CAMERA_FX * w / CAMERA_SIZE[0]
    xx, yy = np.meshgrid(_GRID, _GRID)  # map offsets
    c, s = math.cos(heading), math.sin(heading)
    fwd = c * xx + s * yy
    left = -s * xx + c * yy
    with np.errstate(divide="ignore", invalid="ignore"):
        u = w / 2 - left / fwd * f - 0.5
        v = h / 2 + height * f / fwd - 0.5
    ok = (fwd > NEAR) & (u >= 0) & (u <= w - 1) & (v >= h / 2 + 2) & (v <= h - 1)
    u = np.where(ok, u, -1).astype(np.float32)
    v = np.where(ok, v, -1).astype(np.float32)
    px = cv2.remap(
        image, u, v, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)
    ).astype(np.float32)
    d = np.linalg.norm(px[..., None, :] - FLOOR_COLOURS, axis=-1)
    label = np.where(d[..., 0] < d[..., 1], 1.0, -1.0).astype(np.float32)
    label[(d.min(-1) >= FLOOR_TOLERANCE) | ~ok] = 0.0
    return _floor_only(label)


def _floor_only(label: np.ndarray) -> np.ndarray:
    """Drop floor pixels cut off from the robot by non-floor (walls hide the floor behind
    them, but a wall's colour can happen to match the floor's)."""
    known = (label != 0).astype(np.uint8)
    n, comp = cv2.connectedComponents(known, connectivity=4)
    if n <= 1:
        return label
    # the component(s) touching the robot's immediate neighbourhood in front
    centre = comp[_HALF - 25 : _HALF + 25, _HALF - 25 : _HALF + 25]
    keep = np.unique(centre[centre > 0])
    if keep.size == 0:
        return label
    return np.where(np.isin(comp, keep), label, 0.0).astype(np.float32)


def floor_shift(
    a: np.ndarray, b: np.ndarray, reach: float = 0.3, expected: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Map offset (dx, dy) of b's robot from a's, both ``floor_view``s in map axes, by
    cross-correlation within ``reach`` of ``expected``; and the agreement there (matched
    minus mismatched pixels over the overlap, 1 = perfect; 0 when too little overlaps).

    Scored by agreement alone, among shifts that keep most of the overlap: rewarding
    overlap pulls the estimate toward no motion (driving forward, new floor comes into
    view, and shifting back overlaps more). Ties, as on floor of one colour, go to the
    shift nearest ``expected``."""
    n = a.shape[0]
    expected = np.zeros(2) if expected is None else np.asarray(expected, float)
    fa = np.fft.rfft2(a, s=(2 * n, 2 * n))
    fb = np.fft.rfft2(b, s=(2 * n, 2 * n))
    corr = np.fft.irfft2(fa * np.conj(fb), s=(2 * n, 2 * n))
    ka = np.fft.rfft2(np.abs(a), s=(2 * n, 2 * n))
    kb = np.fft.rfft2(np.abs(b), s=(2 * n, 2 * n))
    overlap = np.fft.irfft2(ka * np.conj(kb), s=(2 * n, 2 * n))
    r = int(round(reach / RES))
    ex, ey = np.round(expected / RES).astype(int)
    xs = np.arange(ex - r, ex + r + 1)  # candidate shifts in pixels
    ys = np.arange(ey - r, ey + r + 1)
    # corr[k] pairs a with b displaced by -k: robot b at +k from robot a
    sub = corr[np.ix_(ys % (2 * n), xs % (2 * n))]
    ov = overlap[np.ix_(ys % (2 * n), xs % (2 * n))]
    valid = ov >= max(MIN_OVERLAP, OVERLAP_FRACTION * float(ov.max()))
    if not valid.any():
        return expected, 0.0
    agreement = np.where(valid, sub / np.maximum(ov, 1.0), -2.0)
    yy, xx = np.meshgrid(ys - ey, xs - ex, indexing="ij")
    score = agreement - PRIOR_WEIGHT * (xx * xx + yy * yy) * (RES / 0.1) ** 2
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)
    return np.array([xs[j] * RES, ys[i] * RES]), float(agreement[i, j])


def tile_phase(view: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The robot's map position modulo ``TILE`` (in -0.1..0.1 m) per axis, read from where
    the view's tile edges fall (they lie on multiples of ``TILE``), and a confidence per
    axis (0..1). Measured: 0.9 cm median error at the true heading."""
    out, conf = np.zeros(2), np.zeros(2)
    coords = _GRID[:-1] + RES / 2  # map offset of the boundary between neighbouring pixels
    for axis in (0, 1):  # 0: edges across x (between columns), 1: across y (between rows)
        edge = np.abs(np.diff(view, axis=1 - axis)) == 2  # blue next to white
        per = edge.sum(axis=0) if axis == 0 else edge.sum(axis=1)
        total = float(per.sum())
        if total < 30:
            continue
        z = np.sum(per * np.exp(2j * math.pi * coords / TILE))
        # Edges sit at robot + coord = 0 mod TILE, so coord = -robot: the phase is -robot.
        out[axis] = -float(np.angle(z)) / (2 * math.pi) * TILE
        conf[axis] = float(abs(z) / total)
    return out, conf


# -- tracking


class Mosaic:
    """The floor seen so far, in map coordinates at ``RES``: per pixel the sum of labels and
    the number of views. Grows as needed."""

    def __init__(self, size_m: float = 8.0) -> None:
        n = int(round(size_m / RES))
        self.sum = np.zeros((n, n), np.float32)
        self.count = np.zeros((n, n), np.float32)
        self.origin = np.array([-size_m / 2, -size_m / 2])  # map (x, y) of pixel (0, 0)

    def _ensure(self, x: float, y: float, margin: float) -> None:
        lo = np.array([x - margin, y - margin])
        hi = np.array([x + margin, y + margin])
        n_rows, n_cols = self.sum.shape
        top_left = self.origin
        bottom_right = self.origin + np.array([n_cols, n_rows]) * RES
        if (lo >= top_left).all() and (hi <= bottom_right).all():
            return
        grow = 4.0
        new_lo = np.minimum(top_left, lo - grow)
        new_hi = np.maximum(bottom_right, hi + grow)
        cols, rows = (np.ceil((new_hi - new_lo) / RES)).astype(int)
        dc, dr = np.round((top_left - new_lo) / RES).astype(int)
        for name in ("sum", "count"):
            old = getattr(self, name)
            grown = np.zeros((rows, cols), np.float32)
            grown[dr : dr + old.shape[0], dc : dc + old.shape[1]] = old
            setattr(self, name, grown)
        self.origin = top_left - np.array([dc, dr]) * RES

    def _index(self, x: float, y: float) -> tuple[int, int]:
        return int(round((y - self.origin[1]) / RES)), int(round((x - self.origin[0]) / RES))

    def crop(self, x: float, y: float, half_px: int) -> tuple[np.ndarray, np.ndarray]:
        self._ensure(x, y, (half_px + 2) * RES)
        r, c = self._index(x, y)
        sl = (slice(r - half_px, r + half_px), slice(c - half_px, c + half_px))
        return self.sum[sl], self.count[sl]

    def label(self, x: float, y: float, half_px: int) -> np.ndarray:
        total, count = self.crop(x, y, half_px)
        return np.where(count > 0, total / np.maximum(count, 1), 0.0).astype(np.float32)

    def add(self, view: np.ndarray, x: float, y: float) -> None:
        total, count = self.crop(x, y, _HALF)
        total += view
        count += (view != 0).astype(np.float32)

    def merge(self, other: Mosaic) -> None:
        """Add another mosaic's floor (same map frame) to this one."""
        rows, cols = other.sum.shape
        lo = other.origin
        hi = other.origin + np.array([cols, rows]) * RES
        self._ensure(*((lo + hi) / 2), float(max(hi - lo)) / 2 + RES)
        r, c = np.round((lo[::-1] - self.origin[::-1]) / RES).astype(int)
        self.sum[r : r + rows, c : c + cols] += other.sum
        self.count[r : r + rows, c : c + cols] += other.count

    def copy(self) -> Mosaic:
        out = Mosaic.__new__(Mosaic)
        out.sum, out.count, out.origin = self.sum.copy(), self.count.copy(), self.origin.copy()
        return out


def register(mosaic: Mosaic, view: np.ndarray, x: float, y: float, reach: float = 0.2):
    """Where ``view`` fits best in the mosaic near (x, y): the map position of its robot and
    the agreement there (matched minus mismatched, over the overlap; 1 = perfect), or None
    when the overlap is too small to say."""
    r = int(round(reach / RES))
    ref = mosaic.label(x, y, _HALF + r)
    if not np.any(ref):
        return None, 0.0
    tmpl = view.astype(np.float32)
    corr = cv2.matchTemplate(ref, tmpl, cv2.TM_CCORR)
    overlap = cv2.matchTemplate(np.abs(ref), np.abs(tmpl), cv2.TM_CCORR)
    # Agreement alone, among shifts that keep most of the overlap: rewarding overlap itself
    # pulls the view toward mapped floor whenever new floor sweeps into view (turning).
    valid = overlap >= max(MIN_OVERLAP, 0.6 * float(overlap.max()))
    if not valid.any():
        return None, 0.0
    agreement = np.where(valid, corr / np.maximum(overlap, 1.0), -2.0)
    # On floor of one colour many shifts agree perfectly: then the prediction wins.
    yy, xx = np.mgrid[0 : agreement.shape[0], 0 : agreement.shape[1]] - r
    score = agreement - PRIOR_WEIGHT * (xx * xx + yy * yy) * (RES / 0.1) ** 2
    i, j = np.unravel_index(int(np.argmax(score)), score.shape)
    agreement = float(agreement[i, j])
    # result (i, j) = template placed with its top-left at ref (i, j); centred is (r, r)
    return np.array([x + (j - r) * RES, y + (i - r) * RES]), agreement


MAX_SPIN = 1.2  # rad: collision spins in the recordings are about 0.85 rad
MIN_SPIN = 0.35  # rad: the smallest heading jump taken for a collision spin (exploration)
MAX_SWITCH = 2.0  # rad: no heading switch ever goes this far from the expected heading
MAX_TURN = 0.35  # rad: the most a frame 5 ticks long turns, with noise (see max_turn)
TURN_ON_TICKS = 2  # frames at most this many ticks apart may carry a turn on (see step)
LIVE_TURN_SLACK = 0.15  # rad a live frame may turn beyond its command (noise, walls)
LIVE_HEADING_TRUST = 0.04  # rad a live wall heading may differ from the command's  TUNE
LIVE_TURN_NOISE = 0.15  # share of a commanded turn the robot may miss by
LIVE_DRIVE_YAW = 0.6  # rad per metre a live drive may yaw unasked (development server)  TUNE
LIVE_DRIVE_CONF = 1.35  # wall_heading confidence needed to take that yaw  TUNE
DRIVE_LEARN_M = 0.05  # metres a live frame must drive to measure that yaw
DRIVE_LEARN_RATE = 0.2  # running-average weight of each measurement
TURNING = 0.1  # rad between frames above which the robot is taken to be turning
MIN_OVERLAP = 1500  # floor pixels in common for a floor comparison to count
AGREE_MIN = 0.85  # best floor agreement below which the floor says nothing this frame
SWITCH_MARGIN = 0.05  # floor agreement a heading 90 degrees off must win by
RECENT_WALL_TICKS = 50  # ticks of recent frames whose wall points are kept
RECENT_WALL_HIT = 0.04  # m: a scan point this close to a recent wall point fits
RECENT_WALL_SEARCH = 0.08  # m searched around each position a collision could leave
RECENT_WALL_MIN = 40  # recent wall points needed for the comparison
RECENT_WALL_MARGIN = 0.05  # share of fitting points a farther heading must win by
RECENT_WALL_STRONG = 0.5  # share of fitting points a farther heading needs at least
BELIEF_KEEP_M = 0.15  # belief farther than this from its peak is dropped (a tile is 0.2)
EVIDENCE_RATIO = 1.5  # wall-lattice fit a farther heading must beat the nearest by  TUNE
STALE_FRAMES = 10  # frames an unconfirmed heading change keeps new floor out of the mosaic


def wall_phase(points: np.ndarray, ranges: np.ndarray, pose: np.ndarray):
    """The robot's map position modulo ``PITCH`` per axis (in -0.2..0.2 m) from walls seen
    across that axis (walls along y fix x), and a confidence per axis. ``points`` are wall
    points in the robot frame; ``pose`` supplies the heading."""
    n = len(points)
    out, conf = np.zeros(2), np.zeros(2)
    if n < 10:
        return out, conf
    c, s = math.cos(pose[2]), math.sin(pose[2])
    g = points @ np.array([[c, -s], [s, c]]).T  # map axes, relative to the robot
    a = g[np.clip(np.arange(n) - 3, 0, n - 1)]
    b = g[np.clip(np.arange(n) + 3, 0, n - 1)]
    v = b - a
    contiguous = np.hypot(v[:, 0], v[:, 1]) < 0.12
    along_y = contiguous & (np.abs(v[:, 0]) < 0.3 * np.abs(v[:, 1]))
    along_x = contiguous & (np.abs(v[:, 1]) < 0.3 * np.abs(v[:, 0]))
    for axis, sel in ((0, along_y), (1, along_x)):
        if sel.sum() < 8:
            continue
        w = 1.0 / np.maximum(ranges[sel], 0.3)
        # walls at robot + g = 0.2 (mod 0.4)  =>  robot = 0.2 - g (mod 0.4)
        z = np.sum(w * np.exp(2j * math.pi * (WALL_OFFSET - g[sel, axis]) / PITCH))
        out[axis] = float(np.angle(z)) / (2 * math.pi) * PITCH
        conf[axis] = float(abs(z) / w.sum())
    return out, conf


def floor_agreement(a: np.ndarray, b: np.ndarray, reach_px: int) -> np.ndarray | None:
    """Agreement (matched minus mismatched over the overlap, -1..1) of floor view b with
    floor view a for every motion (dx, dy) of b's robot from a's within ``reach_px``
    pixels: array [dy + reach, dx + reach]. Motions overlapping much less than the best
    are marked NaN (rewarding overlap would favour no motion); None if nothing overlaps."""
    n = a.shape[0]
    fa = np.fft.rfft2(a, s=(2 * n, 2 * n))
    fb = np.fft.rfft2(b, s=(2 * n, 2 * n))
    corr = np.fft.irfft2(fa * np.conj(fb), s=(2 * n, 2 * n))
    ka = np.fft.rfft2(np.abs(a), s=(2 * n, 2 * n))
    kb = np.fft.rfft2(np.abs(b), s=(2 * n, 2 * n))
    overlap = np.fft.irfft2(ka * np.conj(kb), s=(2 * n, 2 * n))
    k = np.arange(-reach_px, reach_px + 1) % (2 * n)
    sub = corr[np.ix_(k, k)]
    ov = overlap[np.ix_(k, k)]
    if ov.max() < MIN_OVERLAP:
        return None
    valid = ov >= max(MIN_OVERLAP, OVERLAP_FRACTION * float(ov.max()))
    return np.where(valid, sub / np.maximum(ov, 1.0), np.nan)


STILL_TURN = 0.03  # rad: below this the recordings never stand still (true poses, maze 7)
TURN_NOISE = 0.03  # rad of measured turn that may be heading noise
FRAME_TICKS = 5  # simulator ticks between recorded frames
LINEAR_PER_TICK = 0.03
ANGULAR_PER_TICK = 0.06
OVERLAP_FRACTION = 0.35  # motions overlapping less than this share of the best are not scored
UNSCORED_PENALTY = 0.04  # agreement below the best assumed for motions the floor cannot score
COLLISION_SIGMA = 0.06  # metres: shove of a collision spin, any direction
BELIEF_PX = 30  # belief window half-size, pixels of RES (0.3 m)
MOTION_PX = 20  # largest motion between frames considered, pixels (0.2 m)
FLOOR_BETA = 60.0  # likelihood exp(beta * (agreement - best)): 0.03 worse is 1/6 as likely
WALL_SIGMA = 0.015  # metres: wall lattice reading, 90% within 1.8 cm at confidence 0.8
TILE_SIGMA = 0.012  # metres: tile lattice reading, 90% within 1.6 cm
GROSS = 0.05
# Wall readings half a period off come in streaks (a robot turning on the spot in a room
# with walls off the 0.4 m lines sees the same wall frame after frame): a milder floor.
WALL_GROSS = 0.2
TILE_GROSS_CONFIRMED = (
    0.3  # floor under a lattice likelihood: about 1% of wall readings are far off
)

_MOTION_GRID = np.mgrid[-MOTION_PX : MOTION_PX + 1, -MOTION_PX : MOTION_PX + 1] * RES  # dy, dx
_BELIEF_GRID = np.mgrid[-BELIEF_PX : BELIEF_PX + 1, -BELIEF_PX : BELIEF_PX + 1] * RES


def max_turn(frame_ticks: int) -> float:
    """The most an exploration frame turns without a collision: 0.06 rad per tick, 20%
    motion noise, and the wall heading's own noise."""
    return 1.2 * ANGULAR_PER_TICK * frame_ticks + 0.05


def motion_prior(
    heading: float,
    turn: float,
    commanded: float | None = None,
    collision: bool = False,
    frame_ticks: int = FRAME_TICKS,
) -> np.ndarray:
    """Likelihood of each motion (dy, dx grid) between frames that also turned by ``turn``
    rad: forward along the heading, little sideways. A frame is about five ticks, each a
    0.03 m step or a 0.06 rad turn, so the forward motion is near 0.03 * (5 - turn ticks),
    or one or two steps less (the true poses of maze 7 fit this in every turn bin), and
    rarely anything else. With ``commanded`` (metres driven by a known command, live runs):
    that motion, or less if a wall stopped the robot. ``collision``: the robot spun on a
    wall, which shoves it in any direction."""
    dy, dx = _MOTION_GRID
    if collision:
        # The robot may first drive (along the heading it had: ``heading - turn``) and then
        # hit the wall, which shoves it a few centimetres in any direction: a disc swept
        # along that drive.
        drive = LINEAR_PER_TICK * frame_ticks if commanded is None else max(commanded, 0.0)
        before = heading - turn
        t = np.clip(math.cos(before) * dx + math.sin(before) * dy, 0.0, drive)
        ex = dx - t * math.cos(before)
        ey = dy - t * math.sin(before)
        r2 = ex * ex + ey * ey
        # A frame a few ticks long can only be shoved a few centimetres.
        sigma = max(0.02, COLLISION_SIGMA * min(1.0, frame_ticks / FRAME_TICKS))
        return np.exp(-0.5 * r2 / sigma**2) + 0.05 * (r2 < (2.5 * sigma) ** 2)
    c, s = math.cos(heading), math.sin(heading)
    forward = c * dx + s * dy
    lateral = -s * dx + c * dy
    side = np.exp(-0.5 * (lateral / 0.02) ** 2)
    if commanded is not None:
        # An arc command turns while it drives: its chord points along the mid heading.
        mid = heading - turn / 2
        c, s = math.cos(mid), math.sin(mid)
        forward = c * dx + s * dy
        lateral = -s * dx + c * dy
        side = np.exp(-0.5 * (lateral / 0.02) ** 2)
        lo, hi = min(0.0, commanded) - 0.02, max(0.0, commanded) + 0.02
        along = 0.8 * np.exp(-0.5 * ((forward - commanded) / 0.012) ** 2)
        along += 0.15 * np.exp(-0.5 * (forward / 0.012) ** 2)  # blocked at once
        along += 0.05 * ((forward > lo) & (forward < hi))  # blocked part way
        return side * along
    # The wall heading is noisy by about 0.02 rad, so a small measured turn may be none.
    turn_ticks = max(0.0, abs(turn) - TURN_NOISE) / ANGULAR_PER_TICK
    full = LINEAR_PER_TICK * max(0.0, frame_ticks - turn_ticks)
    along = np.zeros_like(forward)
    # Standing still happens while turning (blocked or turning in place), not otherwise.
    still = 0.25 if abs(turn) > STILL_TURN else 0.01
    for mode, weight in ((full, 0.4), (full - 0.06, 0.35), (0.0, still)):
        along += weight * np.exp(-0.5 * ((forward - max(mode, 0.0)) / 0.02) ** 2)
    # Nothing beyond what the frame's ticks can drive (one tick: 0.03 m).
    reach = 1.15 * LINEAR_PER_TICK * frame_ticks + 0.02
    along = along * (forward < reach + 0.02)
    along += 0.05 * ((forward > -0.02) & (forward < reach))
    return side * along


VIEW_COVERED = 0.7  # share of the target views' floor the mosaic must cover at a fit
FIT_TOLERANCE = 0.03  # floor fits this close to the best are all candidates
FIT_SEPARATION_PX = 20  # candidates closer than this (pixels) are one


def floor_fits(
    mosaic: Mosaic, images: list[np.ndarray], height: float, min_overlap: int = 4000
) -> list[tuple[np.ndarray, float]]:
    """Every place a set of views taken from one spot fits the mosaic about as well as the
    best: ``images[v]`` looks along heading + v * 90 degrees (the four target views), and
    the heading is wall-aligned (walls of view 0, modulo 90 degrees). The floor is a
    checkerboard of 1 m squares, so it repeats every 2 m: the floor alone leaves many
    candidates, which the walls must tell apart. Returns [((x, y, heading), agreement)]."""
    wall_dir, _ = wall_heading(scan_points(wall_distance(images[0], height), 2.5)[0])
    rows, cols = np.nonzero(mosaic.count)
    if wall_dir is None or len(rows) == 0:
        return []
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    label = np.where(mosaic.count > 0, mosaic.sum / np.maximum(mosaic.count, 1), 0.0)
    ref = np.pad(label[r0:r1, c0:c1].astype(np.float32), _HALF)
    seen = np.abs(ref)
    maps = []
    for k in range(4):
        heading = snap_heading(k * math.pi / 2, wall_dir)
        view = np.zeros((2 * _HALF, 2 * _HALF), np.float32)
        for v, image in enumerate(images):
            view += floor_view(image, heading + v * math.pi / 2, height)
        view = np.clip(view, -1, 1)
        # Balanced: blue and white scored apart.
        blue = (view > 0).astype(np.float32)
        white = (view < 0).astype(np.float32)
        on_blue = cv2.matchTemplate(seen, blue, cv2.TM_CCORR)
        on_white = cv2.matchTemplate(seen, white, cv2.TM_CCORR)
        blue_agree = cv2.matchTemplate(ref, blue, cv2.TM_CCORR) / np.maximum(on_blue, 1.0)
        white_agree = -cv2.matchTemplate(ref, white, cv2.TM_CCORR) / np.maximum(on_white, 1.0)
        valid = (
            (on_blue + on_white >= min_overlap)
            & (on_blue >= VIEW_COVERED * float(blue.sum()))
            & (on_white >= VIEW_COVERED * float(white.sum()))
        )
        maps.append((heading, np.where(valid, (blue_agree + white_agree) / 2, -1.0)))
    best = max(float(m.max()) for _, m in maps)
    out = []
    for heading, agreement in maps:
        peaks = (agreement >= best - FIT_TOLERANCE) & (
            agreement == cv2.dilate(agreement, np.ones((2 * FIT_SEPARATION_PX + 1,) * 2))
        )
        for i, j in zip(*np.nonzero(peaks), strict=True):
            # Template (0, 0) at ref (i, j) is mosaic (r0 + i - _HALF, c0 + j - _HALF); the
            # view's centre is _HALF further, as in Mosaic.add.
            x = mosaic.origin[0] + (c0 + j) * RES
            y = mosaic.origin[1] + (r0 + i) * RES
            out.append((np.array([x, y, wrap(heading)]), float(agreement[i, j])))
    return out


def estimate_frame_ticks(images) -> int:
    """Ticks between consecutive exploration frames, from the frames alone: the heading
    change between frames (walls, modulo 90 degrees) while turning reaches ``ticks`` x 0.06
    rad. Local recordings are 5 ticks apart; challenge datasets differ (1 to 5)."""
    turns = []
    previous = None
    for image in images:
        wall_dir, _ = wall_heading(scan_points(wall_distance(image), 2.5)[0])
        if wall_dir is not None and previous is not None:
            turns.append(abs(float(np.angle(np.exp(4j * (wall_dir - previous)))) / 4))
        previous = wall_dir
    turning = [t for t in turns if t > 0.03]
    if len(turning) < 20:
        return FRAME_TICKS
    return int(np.clip(round(np.percentile(turning, 90) / ANGULAR_PER_TICK), 1, 8))


def lattice_likelihood(
    xy: np.ndarray,
    offset: np.ndarray,
    conf: np.ndarray,
    period: float,
    sigma: float,
    min_conf: float,
    gross: float = 0.05,
) -> np.ndarray:
    """Likelihood over the belief grid (positions ``xy`` + grid) of a lattice reading: the
    position modulo ``period`` is ``offset`` per confident axis (von Mises), with a floor
    for gross misreadings."""
    dy, dx = _BELIEF_GRID
    out = np.ones_like(dx)
    kappa = (period / (2 * math.pi) / sigma) ** 2
    for axis, grid in ((0, dx), (1, dy)):
        if conf[axis] < min_conf:
            continue
        phase = 2 * math.pi * (xy[axis] + grid - offset[axis]) / period
        out = out * (gross + np.exp(kappa * (np.cos(phase) - 1.0)))
    return out


@dataclass
class TrackState:
    pose: np.ndarray = field(default_factory=lambda: np.zeros(3))
    belief: np.ndarray | None = None  # over pose[:2] + _BELIEF_GRID
    mosaic: Mosaic | None = None  # the floor seen so far (confirmed frames), map axes
    ref: np.ndarray | None = None  # this frame's comparison: the mosaic around the last pose
    uncertain: bool = False  # heading not confirmed by the floor since a big change
    stale: int = 0  # frames since the floor last confirmed a heading change
    frame_ticks: int = FRAME_TICKS  # ticks between frames (exploration; estimate_frame_ticks)
    frames: int = 0
    # wall points (map frame) of the last accepted frames, to tell a collision spin's
    # headings apart: only the true one lays the new scan over the walls just seen
    recent_walls: list = field(default_factory=list)
    blind: int = 0  # frames in a row without a wall heading (the heading only predicted)
    rate: float = 0.0  # rad per frame turned between the last two frames with a wall heading
    drive_yaw: float = 0.0  # rad per metre live drives yaw unasked (learnt; LIVE_DRIVE_YAW)


def _floor_kernel(
    state: TrackState,
    view: np.ndarray,
    heading: float,
    turn: float,
    commanded: float | None = None,
    collision: bool = False,
):
    """Motion kernel (prior times floor likelihood) and the best floor agreement among
    plausible motions."""
    prior = motion_prior(heading, turn, commanded, collision, state.frame_ticks)
    best = 0.0
    if state.ref is not None:
        agreement = floor_agreement(state.ref, view, MOTION_PX)
        plausible = None if agreement is None else np.where(prior > 1e-3, agreement, np.nan)
        if plausible is not None and np.isfinite(plausible).any():
            best = float(np.nanmax(plausible))
            if best >= AGREE_MIN:
                # Motions the floor cannot score (driving onto unseen floor shrinks the
                # overlap) are not ruled out, only made less likely.
                filled = np.where(np.isfinite(agreement), agreement, best - UNSCORED_PENALTY)
                prior = prior * np.exp(FLOOR_BETA * (filled - best))
    return prior / max(prior.sum(), 1e-12), best


def _remember_walls(state: TrackState, points: np.ndarray) -> None:
    c, s = math.cos(state.pose[2]), math.sin(state.pose[2])
    state.recent_walls.append(points @ np.array([[c, -s], [s, c]]).T + state.pose[:2])
    keep = max(2, RECENT_WALL_TICKS // max(state.frame_ticks, 1))
    del state.recent_walls[:-keep]


def _recent_wall_fit(
    state: TrackState,
    xy: np.ndarray,
    heading: float,
    points: np.ndarray,
    direction: float,
    forward: float,
) -> float | None:
    """Share of this frame's wall points (robot frame) that land within RECENT_WALL_HIT of
    the walls seen in the last frames, at ``heading`` and the best position near ``xy`` or
    up to ``forward`` metres along ``direction`` from it (driving before a collision); None
    without enough of either. The search stays small: with more freedom a scan turned 90
    degrees finds a place on the wall lattice too."""
    if not state.recent_walls or len(points) < 10:
        return None
    old = np.concatenate(state.recent_walls)
    old = old[np.hypot(*(old - xy).T) < 2.5]
    if len(old) < RECENT_WALL_MIN:
        return None
    cell = 0.02
    half = int(2.8 / cell)
    img = np.full((2 * half + 1, 2 * half + 1), 255, np.uint8)
    idx = np.round((old - xy) / cell).astype(int) + half
    img[idx[:, 1], idx[:, 0]] = 0
    dist = cv2.distanceTransform(img, cv2.DIST_L2, 5) * cell
    c, s = math.cos(heading), math.sin(heading)
    base = np.round((points @ np.array([[c, -s], [s, c]]).T) / cell).astype(int) + half
    steps = int(round(RECENT_WALL_SEARCH / cell))
    shifts = set()
    for t in np.arange(0.0, forward + 1e-9, cell * 2):
        cx = int(round(t * math.cos(direction) / cell))
        cy = int(round(t * math.sin(direction) / cell))
        for dy in range(-steps, steps + 1):
            for dx in range(-steps, steps + 1):
                shifts.add((cx + dx, cy + dy))
    best = 0.0
    for dx, dy in shifts:
        q = base + [dx, dy]
        inside = (q >= 0).all(1) & (q < img.shape[0]).all(1)
        hit = dist[q[inside, 1], q[inside, 0]] < RECENT_WALL_HIT
        best = max(best, float(hit.sum()) / len(points))
    return best


def _wall_evidence(
    state: TrackState,
    kernel: np.ndarray,
    xy: np.ndarray,
    heading: float,
    points: np.ndarray,
    ranges: np.ndarray,
) -> float:
    """How well the wall lattice seen at ``heading`` fits the belief moved by ``kernel``."""
    belief = cv2.filter2D(
        state.belief.astype(np.float32),
        -1,
        kernel[::-1, ::-1].astype(np.float32),
        borderType=cv2.BORDER_CONSTANT,
    )
    offset, conf = wall_phase(points, ranges, np.array([xy[0], xy[1], heading]))
    return float(
        (belief * lattice_likelihood(xy, offset, conf, PITCH, WALL_SIGMA, 0.5, WALL_GROSS)).sum()
    )


def step(state: TrackState, image: np.ndarray, command: tuple[float, float] | None = None) -> dict:
    """Advance the track by one frame (frames about 5 ticks apart): a histogram filter over
    the position, 1 cm cells, 0.3 m around the last estimate. Recorded action labels are
    not used: they lag the motion and say nothing about commands blocked by walls.

    Heading: the axis-aligned wall heading nearest the last one (wider candidates, chosen
    by the floor, when the floor disagrees: a collision can spin the robot 0.8 rad).
    Position: the belief moved by every motion the robot could have made, weighted by how
    well the floor overlays the last frame's for that motion; then multiplied by the wall
    lattice (position modulo 0.4 m) and the tile lattice (modulo 0.2 m). Nothing is decided
    frame by frame, so an ambiguity can wait for a later frame to settle it.

    ``command``: (forward metres, turn radians) of the command since the last frame, when
    known (live runs); motions are then expected to match it. Exploration recordings pass
    None: their action labels are not trusted."""
    prev = state.pose
    if state.mosaic is None:
        state.mosaic = Mosaic()
    ref = state.mosaic.label(prev[0], prev[1], _HALF)
    state.ref = ref if np.count_nonzero(ref) >= MIN_OVERLAP else None
    scan = wall_distance(image)
    points, ranges = scan_points(scan)
    far_points = scan_points(scan, 2.5)[0]
    wall_dir, wall_conf = wall_heading(far_points)
    commanded = None if command is None else float(command[0])
    if command is not None:
        predicted = wrap(prev[2] + command[1] + state.drive_yaw * command[0])
    elif state.blind:
        # Without walls, a robot that was turning keeps turning (exploration turns in long
        # runs): holding the heading would leave it a quarter turn behind when walls return.
        predicted = wrap(prev[2] + state.rate)
    else:
        predicted = prev[2]
    heading = snap_heading(predicted, wall_dir)
    yaw_source = "walls"
    if heading is None:
        heading, yaw_source = predicted, "none"
    # The walls give the heading modulo 90 degrees; a solution farther than a frame can turn
    # from the expected heading means a collision spin, which could have gone either way.
    # A wall heading misread by 0.1-0.2 rad (far walls) is no spin, and real spins (0.85 rad)
    # read far beyond MIN_SPIN either way; 1-tick frames would otherwise flag misreads.
    limit = max(max_turn(state.frame_ticks), MIN_SPIN) if command is None else LIVE_TURN_SLACK
    # Frames without a wall heading only predicted it (no turn, in exploration): the robot
    # may have turned that much more since the last heading read.
    if command is None:
        limit += max_turn(state.frame_ticks) * state.blind
    spin = abs(wrap(heading - predicted)) > limit
    trust_command = False
    if command is not None and yaw_source == "walls":
        # Live turns are accurate to a few percent, while far, sparse walls (open rooms) can
        # misread the heading by 0.2 rad. A disagreement after a pure turn is the walls';
        # after driving it may be a collision, and the commanded heading competes.
        bound = LIVE_HEADING_TRUST + LIVE_TURN_NOISE * abs(command[1])
        if wall_conf >= LIVE_DRIVE_CONF:
            # Driving yaws the robot a little on its own: 0.03-0.06 rad per 0.15 m on the
            # development server, which the walls saw while the command's heading, preferred
            # as the nearest, drifted 9 degrees off and the robot steered by it into walls.
            # Only clear wall readings: maze 9's open start misreads by 0.1 rad (conf 1.2).
            bound += LIVE_DRIVE_YAW * abs(command[0])
        if abs(wrap(heading - predicted)) > bound:
            if command[0] <= 0:
                heading, yaw_source, spin = predicted, "command", False
            else:
                spin = trust_command = True
    view = floor_view(image, heading)
    kernel, best = _floor_kernel(
        state, view, heading, wrap(heading - prev[2]), commanded, spin or state.uncertain
    )
    if state.ref is not None and wall_dir is not None and (state.uncertain or spin):
        # Unconfirmed, or after a spin: try the other wall-aligned headings against the last
        # confirmed view (after a spin or an unconfirmed heading all four compete, since a
        # small overlap can agree with a floor turned 90 degrees; otherwise the two either
        # side).
        if state.uncertain or spin:
            centres = [heading + k * math.pi / 2 for k in (1, 2, 3)]
        else:
            centres = [prev[2] + 0.75, prev[2] - 0.75]
        options = [(heading, view, kernel, best, yaw_source)]
        if trust_command:
            v = floor_view(image, predicted)
            k, b = _floor_kernel(state, v, predicted, wrap(predicted - prev[2]), commanded, True)
            options.append((predicted, v, k, b, "command"))
        if command is None and spin and not state.blind and state.frame_ticks <= TURN_ON_TICKS:
            # The turn going on, unsnapped: every other option is snapped to this frame's wall
            # reading, and a misread one leaves the true heading out. Looking diagonally across
            # an open room at 45 degrees, far walls' row-quantised edges read as camera-aligned
            # walls (confidence up to 2.2); maze 9's 1-tick trajectory 2 snapped 0.76 rad off
            # mid-turn and stayed 90 degrees off for 6278 frames. Only for frames a tick or two
            # apart: 5-tick frames turn 0.3 rad, and carried on, that guess beat real collision
            # spins (maze 9's 5-tick trajectories 0 and 1 went off).
            turning = wrap(prev[2] + state.rate)
            if all(abs(wrap(turning - o[0])) >= 0.05 for o in options):
                v = floor_view(image, turning)
                k, b = _floor_kernel(state, v, turning, wrap(turning - prev[2]), commanded, True)
                options.append((turning, v, k, b, "turning"))
        for centre in centres:
            h = snap_heading(centre, wall_dir)
            if any(abs(wrap(h - o[0])) < 0.05 for o in options):
                continue
            if abs(wrap(h - predicted)) > min(MAX_SPIN + limit * state.stale, MAX_SWITCH):
                continue  # collision spins are 0.85 rad; one-colour floor fits any heading
            v = floor_view(image, h)
            k, b = _floor_kernel(state, v, h, wrap(h - prev[2]), commanded, True)
            options.append((h, v, k, b, "walls+floor"))
        if len(options) > 1:
            # The walls just seen decide when there are enough of them: only the true heading
            # lays this scan over them. Otherwise the floor decides when it can (it cannot
            # on a one-colour square, and a checkerboard turned 90 degrees about a square's
            # centre is itself), then the wall lattice. The nearest heading stays unless
            # another fits clearly better.
            nearest = min(range(len(options)), key=lambda i: abs(wrap(options[i][0] - predicted)))
            drive = LINEAR_PER_TICK * state.frame_ticks if commanded is None else commanded
            fit = [
                _recent_wall_fit(state, prev[:2], o[0], points, prev[2], max(drive, 0.0))
                for o in options
            ]
            if all(f is not None for f in fit):
                first = max(range(len(options)), key=lambda i: fit[i])
                if first != nearest and (
                    fit[first] < fit[nearest] + RECENT_WALL_MARGIN
                    or fit[first] < RECENT_WALL_STRONG
                ):
                    first = nearest  # turning in place, the walls just seen barely overlap
            else:
                top = max(o[3] for o in options)
                ok = [
                    i
                    for i, o in enumerate(options)
                    if top < AGREE_MIN or o[3] >= top - SWITCH_MARGIN
                ]
                if nearest not in ok:
                    nearest = ok[0]
                first = nearest
                if len(ok) > 1 and state.belief is not None:
                    evidence = {
                        i: _wall_evidence(
                            state, options[i][2], prev[:2], options[i][0], points, ranges
                        )
                        for i in ok
                    }
                    best_i = max(ok, key=lambda i: evidence[i])
                    if evidence[best_i] >= EVIDENCE_RATIO * evidence[nearest]:
                        first = best_i
            options = [options[first]]
            heading, view, kernel, best, yaw_source = options[0]
    confirmed = state.ref is None or best >= AGREE_MIN
    if state.belief is None:
        # An exploration recording's first frame is taken after the first ticks: anywhere
        # along the spawn heading (+x) up to what those ticks drive. A live run's first
        # frame is at the spawn.
        dy, dx = _BELIEF_GRID
        reach = 0.0 if command is not None else LINEAR_PER_TICK * state.frame_ticks * 1.15
        belief = ((np.abs(dy) < 0.005) & (dx > -0.005) & (dx < reach + 0.005)).astype(float)
    else:
        # belief'(x) = sum_d belief(x - d) kernel(d): a convolution (filter2D correlates)
        belief = cv2.filter2D(
            state.belief.astype(np.float32),
            -1,
            kernel[::-1, ::-1].astype(np.float32),
            borderType=cv2.BORDER_CONSTANT,
        ).astype(np.float64)
    pose_xy = prev[:2]
    pose = np.array([prev[0], prev[1], heading])
    blind = yaw_source == "none"
    if not blind:  # both lattices are read in map axes: a guessed heading misplaces them
        offset, conf = wall_phase(points, ranges, pose)
        belief *= lattice_likelihood(pose_xy, offset, conf, PITCH, WALL_SIGMA, 0.5, WALL_GROSS)
        offset, conf = tile_phase(view)
        # With floor overlap the registration already lines the tiles up; a misread tile
        # phase (small views) must not overrule it.
        tile_gross = TILE_GROSS_CONFIRMED if best >= AGREE_MIN else GROSS
        belief *= lattice_likelihood(pose_xy, offset, conf, TILE, TILE_SIGMA, 0.5, tile_gross)
    total = belief.sum()
    if total <= 0 or not np.isfinite(total):
        belief = np.zeros_like(belief)
        belief[BELIEF_PX, BELIEF_PX] = 1.0
        total = 1.0
    belief /= total
    i, j = np.unravel_index(int(np.argmax(belief)), belief.shape)
    # Keep only the peak's neighbourhood: a second mode a tile away cannot be told apart by
    # turning in place, and over thousands of frames (1-tick recordings) it would win.
    dy_, dx_ = _BELIEF_GRID
    far = np.hypot(dx_ - dx_[i, j], dy_ - dy_[i, j]) > BELIEF_KEEP_M
    belief[far] = 0.0
    belief /= belief.sum()
    lo_i, hi_i = max(0, i - 2), min(belief.shape[0], i + 3)
    lo_j, hi_j = max(0, j - 2), min(belief.shape[1], j + 3)
    w = belief[lo_i:hi_i, lo_j:hi_j]
    dy = float((w * _BELIEF_GRID[0][lo_i:hi_i, lo_j:hi_j]).sum() / w.sum())
    dx = float((w * _BELIEF_GRID[1][lo_i:hi_i, lo_j:hi_j]).sum() / w.sum())
    # Re-centre the window on the peak (whole pixels; the sub-pixel part goes in the pose).
    si, sj = i - BELIEF_PX, j - BELIEF_PX
    shifted = np.zeros_like(belief)
    src = belief[
        max(0, si) : belief.shape[0] + min(0, si), max(0, sj) : belief.shape[1] + min(0, sj)
    ]
    shifted[max(0, -si) : max(0, -si) + src.shape[0], max(0, -sj) : max(0, -sj) + src.shape[1]] = (
        src
    )
    state.belief = shifted + 1e-9
    state.pose = np.array([prev[0] + sj * RES, prev[1] + si * RES, heading])
    if (
        command is not None
        and command[0] > DRIVE_LEARN_M
        and yaw_source == "walls"
        and wall_conf >= LIVE_DRIVE_CONF
        and not spin
    ):
        # The robot's own yaw per metre driven, from clear wall readings: a session's robot
        # keeps veering the same way, and frames with weak walls then predict it.
        seen = wrap(heading - prev[2] - command[1]) / command[0]
        seen = float(np.clip(seen, -LIVE_DRIVE_YAW, LIVE_DRIVE_YAW))
        state.drive_yaw += DRIVE_LEARN_RATE * (seen - state.drive_yaw)
    if not blind:
        state.rate = wrap(heading - prev[2]) / (state.blind + 1) if state.frames else 0.0
        if abs(state.rate) > max_turn(state.frame_ticks):
            state.rate = 0.0  # a spin or a switch, not a turn that goes on
    state.blind = state.blind + 1 if blind else 0
    if blind:
        pass  # a guessed heading: keep its floor and walls out of the maps
    elif confirmed:
        state.mosaic.add(view, *state.pose[:2])
        _remember_walls(state, points)
        state.uncertain = False
        state.stale = 0
    elif (spin or state.uncertain) and state.stale < STALE_FRAMES:
        # A big heading change the floor could not confirm (a collision spin looks like
        # this): keep its floor out of the mosaic, and try every wall-aligned heading until
        # the floor confirms one.
        state.uncertain = True
        state.stale += 1
    else:
        # New floor with nothing to compare (or given up waiting): take the heading.
        state.mosaic.add(view, *state.pose[:2])
        _remember_walls(state, points)
        state.uncertain = False
        state.stale = 0
    state.frames += 1
    peak = float(belief[i, j])
    return {
        "yaw": yaw_source,
        "xy": "floor" if best >= AGREE_MIN else "none",
        "agreement": best,
        "peak": peak,
        "subpixel": (dx - sj * RES, dy - si * RES),
    }
