"""
VGGT as the agent's geometry engine: relative camera poses, metric depth and a view-overlap
score for a handful of frames at a time.

VGGT (Wang et al., CVPR 2025, https://github.com/facebookresearch/vggt) takes 1..N images and
predicts, in one feed-forward pass, each camera's extrinsics and intrinsics and a depth map per
image, all in the first camera's frame and up to one global scale. This module turns that into
what a robot on a flat floor needs:

    planar poses   (x forward, y left, yaw counter-clockwise) of every frame in frame 0's frame
    metric scale   from the camera's known height above the floor (0.15 m in this simulator):
                   floor pixels in VGGT's depth map sit at y = h in camera coordinates, and
                   0.15 / h converts VGGT units to metres
    free space     the depth along the horizon row, as metres to the nearest wall per bearing
    overlap        how much of one frame's geometry re-projects consistently into another,
                   which rejects place-recognition matches that only look alike

Weights (facebook/VGGT-1B, 5 GB, CC BY-NC 4.0) download from Hugging Face on first use.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import torch

CAMERA_HEIGHT_M = 0.214
"""Effective height of the camera above the floor, in the metres the robot moves in. The
simulator reports ``height_offset = 0.15``, but its images are rendered as if from 0.214 m:
fitting the floor-wall boundary row against ray casts on the true walls gives
``height * fy = 19.6`` with residuals of 0.26 px (vggt_check.py measures it). With 0.15 every
metric distance from the floor came out 1.43 times too short."""

TARGET_CAMERA_HEIGHT_M = CAMERA_HEIGHT_M / 1.30
"""The target views are rendered from a lower camera than the robot's own frames: their
floor-wall boundary gives wall distances 1.30 times the ray-cast truth at the goal pose (all
four views, at the image centre and edges alike, in mazes 3, 7, 8 and 12), where the robot's
frames and ``Simulator.render`` give 0.995. Built with ``CAMERA_HEIGHT_M``, the 360 degree goal
scan came out 30% too large and docking measurements 0.25 m off."""

VGGT_WIDTH = 518  # VGGT's training width; the height follows the 4:3 frame (see input_size)
DEPTH_CHUNK = 2  # frames per depth-head pass (GPU memory; see raw_batch)
RELEASE_RESERVED_BYTES = int(4.5 * 2**30)  # PyTorch's GPU cache is emptied above this

CAMERA_FX = 92.0
"""The simulator camera's focal length in pixels at 320x240 (about 120 degrees wide). VGGT
predicts about twice this, as it has rarely seen so wide a lens, and its poses suffer for it;
``refine_pose`` re-solves them with this known value."""
CAMERA_SIZE = (320, 240)

FLOOR_COLOURS = np.array([[218, 180, 155], [234, 234, 234]], np.float32)
"""The floor's two flat tile colours as rendered (BGR; the same in local and server data)."""
FLOOR_TOLERANCE = 24.0  # colour distance under which a pixel counts as floor
FAR_M = 5.0  # the camera's far plane: an open column is at least this clear
REFINE_MATCHES = 800  # correspondences given to the essential-matrix fit (speed)
RANSAC_ITERATIONS = 200
ICP_STARTS = 8  # scan-matching starts refined by ICP (ScanMatcher.align)

CROP = 1.0
"""Fraction of the frame's width and height kept (centred) before VGGT sees it. The
simulator's camera is 120 degrees wide, wider than anything VGGT trained on; a centre crop
narrows the field of view toward what its camera head predicts correctly."""


def center_crop(image: np.ndarray, keep: float) -> np.ndarray:
    if keep >= 1.0:
        return image
    h, w = image.shape[:2]
    ch, cw = int(round(h * keep)), int(round(w * keep))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return image[y0 : y0 + ch, x0 : x0 + cw]


# -- planar rigid transforms: (x, y, yaw), x forward, y left


def se2_compose(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``a ∘ b``: the pose ``b`` (expressed in frame ``a``) in ``a``'s parent frame."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap(a[2] + b[2])])


def se2_inverse(a: np.ndarray) -> np.ndarray:
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([-c * a[0] - s * a[1], s * a[0] - c * a[1], wrap(-a[2])])


def se2_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pose of ``b`` in ``a``'s frame, both given in a common frame."""
    return se2_compose(se2_inverse(a), b)


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


# -- the model


@dataclass
class Geometry:
    """One VGGT pass over S frames, reduced to what navigation uses."""

    poses: np.ndarray
    """(S, 3) planar poses ``(x, y, yaw)`` in metres and radians, in frame 0's frame."""
    scale: float
    """Metres per VGGT unit (from the floor height); NaN when no floor was found."""
    horizon: np.ndarray
    """(S, W) metres to the nearest obstacle along each image column's ray, at camera height."""
    bearings: np.ndarray
    """(W,) bearing of each column in radians, positive to the left."""
    overlap: np.ndarray
    """(S,) fraction of frame i's geometry that re-projects consistently into frame 0."""
    overlap_back: np.ndarray
    """(S,) fraction of frame 0's geometry that re-projects consistently into frame i."""
    confidence: np.ndarray
    """(S,) median depth confidence per frame."""


class VGGTGeometry:
    def __init__(
        self,
        device: str | None = None,
        model_id: str = "facebook/VGGT-1B",
        crop: float = CROP,
        width: int = VGGT_WIDTH,
    ) -> None:
        from vggt.models.vggt import VGGT

        self.crop = crop
        self.size = input_size(width)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        if self.device == "cpu":
            print("warning: VGGT on CPU takes seconds per call; install the vggt group with CUDA")
        cuda = self.device == "cuda"
        self.dtype = (
            torch.bfloat16 if cuda and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        )
        if not cuda:
            self.dtype = torch.float32
        model = VGGT.from_pretrained(model_id)
        # Only the aggregator, the camera head and the depth head are used: dropping the point
        # and track heads saves memory and a DPT pass per call.
        model.point_head = None
        model.track_head = None
        model.aggregator.to(self.dtype)
        self.model = model.eval().to(self.device)
        self._depth_layers = set(self.model.depth_head.intermediate_layer_idx)

    # -- inference

    def _tensor(self, images: list[np.ndarray]) -> torch.Tensor:
        batch = [
            cv2.resize(
                cv2.cvtColor(center_crop(im, self.crop), cv2.COLOR_BGR2RGB),
                self.size,
                interpolation=cv2.INTER_AREA,
            )
            for im in images
        ]
        x = torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).float() / 255.0
        return x.to(self.device)

    @torch.inference_mode()
    def raw_batch(
        self, sequences: list[list[np.ndarray]], heights: list[list[float]] | None = None
    ) -> list[dict[str, np.ndarray]]:
        """VGGT on B independent sequences of S images each (equal S). Per sequence:
        extrinsics (S,3,4, camera-from-world, OpenCV axes), intrinsics (S,3,3), depth (S,H,W)
        and depth confidence (S,H,W), world = the sequence's camera 0, VGGT's own scale.
        ``heights``: each frame's camera height (default ``CAMERA_HEIGHT_M``; target views
        need ``TARGET_CAMERA_HEIGHT_M``)."""
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        x = torch.stack([self._tensor(seq) for seq in sequences])  # (B, S, 3, H, W)
        with torch.autocast(
            device_type="cuda" if self.device == "cuda" else "cpu",
            dtype=self.dtype,
            enabled=self.dtype != torch.float32,
        ):
            tokens, patch_start = self.model.aggregator(x.to(self.dtype))
        # The heads run in float32; only the layers they read are converted.
        keep = self._depth_layers | {len(tokens) - 1}
        tokens = [t.float() if i in keep else None for i, t in enumerate(tokens)]
        pose_enc = self.model.camera_head(tokens)[-1]
        # The depth head works frame by frame, so the batch is flattened into one sequence and
        # run DEPTH_CHUNK frames at a time. All at once, its full-resolution float32 features
        # outgrow the 8 GB laptop GPU from about 8 frames, and Windows then pages GPU memory
        # to system RAM: 8 pairs took 27 s instead of 2.5 s.
        b, s = x.shape[:2]
        flat = [None if t is None else t.reshape(1, b * s, *t.shape[2:]) for t in tokens]
        depth, conf = self.model.depth_head(
            flat,
            images=x.reshape(1, b * s, *x.shape[2:]),
            patch_start_idx=patch_start,
            frames_chunk_size=DEPTH_CHUNK,
        )
        depth = depth.reshape(b, s, *depth.shape[2:])
        conf = conf.reshape(b, s, *conf.shape[2:])
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, x.shape[-2:])
        extrinsic = extrinsic.float().cpu().numpy()
        intrinsic = intrinsic.float().cpu().numpy()
        depth = depth[..., 0].float().cpu().numpy()
        conf = conf.float().cpu().numpy()
        del tokens, x, pose_enc
        if self.device == "cuda" and torch.cuda.memory_reserved() > RELEASE_RESERVED_BYTES:
            # Long map builds slowed tenfold after a while with the GPU fully busy; the 8 GB
            # laptop card is shared with the desktop, so PyTorch's cache is kept small.
            torch.cuda.empty_cache()
        camera = true_intrinsic(self.crop, self.size)
        if heights is None:
            heights = [[CAMERA_HEIGHT_M] * len(seq) for seq in sequences]
        return [
            {
                "extrinsic": extrinsic[b],
                "intrinsic": intrinsic[b],
                "depth": depth[b],
                "conf": conf[b],
                "camera": camera,
                "heights": np.asarray(heights[b], np.float64),
                "walls": np.stack(
                    [wall_distance(im, h) for im, h in zip(sequences[b], heights[b], strict=True)]
                ),
            }
            for b in range(len(sequences))
        ]

    def raw(
        self, images: list[np.ndarray], heights: list[float] | None = None
    ) -> dict[str, np.ndarray]:
        return self.raw_batch([images], None if heights is None else [heights])[0]

    def geometry(
        self, images: list[np.ndarray], chain: bool = False, heights: list[float] | None = None
    ) -> Geometry:
        """Planar poses, metric scale, horizon depth and overlap for ``images`` (BGR).
        ``chain`` for consecutive frames of a drive (see ``reduce``); ``heights`` as in
        ``raw_batch``."""
        return reduce(self.raw(images, heights), chain)

    def geometry_batch(
        self,
        sequences: list[list[np.ndarray]],
        chain: bool = False,
        heights: list[list[float]] | None = None,
    ) -> list[Geometry]:
        return [reduce(r, chain) for r in self.raw_batch(sequences, heights)]


# -- from VGGT's output to planar navigation quantities (numpy only, unit-testable)


def floor_height(depth: np.ndarray, intrinsic: np.ndarray, conf: np.ndarray) -> float:
    """Camera height above the floor in VGGT units, from one frame's depth map.

    Pixels in the lower image are floor or wall. Floor points all sit at ``y = h`` in camera
    coordinates (y down); a wall in front of the floor is nearer, so its ``y`` is smaller.
    The floor is therefore the dense cluster at the top of the ``y`` distribution.
    """
    h, w = depth.shape
    fy, cy = intrinsic[1, 1], intrinsic[1, 2]
    rows = np.arange(int(h * 0.62), int(h * 0.97))
    cols = np.arange(int(w * 0.2), int(w * 0.8))
    d = depth[np.ix_(rows, cols)]
    c = conf[np.ix_(rows, cols)]
    y = ((rows[:, None] - cy) / fy) * d
    y = y[c >= np.percentile(c, 30)]
    if y.size < 50:
        return float("nan")
    # Upper mode: the 60th..95th percentile band is floor whenever the floor is visible at all.
    lo, hi = np.percentile(y, [60, 95])
    band = y[(y >= lo) & (y <= hi)]
    return float(np.median(band)) if band.size else float("nan")


def wall_distance(image: np.ndarray, height: float = CAMERA_HEIGHT_M) -> np.ndarray:
    """Metres from the camera to the nearest wall along each image column's ray, at floor
    level, from where the floor ends in that column. The camera is level at a known height
    and the floor is two flat colours, so the lowest wall pixel's row fixes the distance
    exactly: 70% of columns land within 5% of the true distance, and over-estimates beyond
    15% (the unsafe direction) did not occur (vggt_check.py). A wall below the bottom row is
    reported at the nearest distance the image can show; an open column at ``FAR_M``.
    ``height``: the camera's (``TARGET_CAMERA_HEIGHT_M`` for target views)."""
    h, w = image.shape[:2]
    f = CAMERA_FX * w / CAMERA_SIZE[0]
    cy, cx = h / 2, w / 2
    top = int(cy) + 1
    below = image[top:].astype(np.float32)
    distance = np.linalg.norm(below[:, :, None, :] - FLOOR_COLOURS, axis=-1).min(-1)
    wall = distance >= FLOOR_TOLERANCE
    wall = wall[:-1] & wall[1:]  # two rows of wall, so JPEG specks on the floor do not count
    seen = wall.any(axis=0)
    last = wall.shape[0] - 1 - np.argmax(wall[::-1], axis=0)
    row = np.minimum(top + last + 2, h - 1).astype(np.float64)  # first floor row under it
    depth = np.where(seen, height * f / (row + 0.5 - cy), FAR_M)
    lateral = (np.arange(w) + 0.5 - cx) / f
    ray = np.minimum(depth * np.sqrt(1 + lateral**2), FAR_M)
    # A column's ray is as clear as its nearer neighbour's: a little margin at wall edges.
    padded = np.pad(ray, 1, mode="edge")
    return np.minimum(ray, np.minimum(padded[:-2], padded[2:]))


def camera_bearings(width: int = CAMERA_SIZE[0]) -> np.ndarray:
    """Bearing of each image column's ray in radians, positive to the left."""
    f = CAMERA_FX * width / CAMERA_SIZE[0]
    return -np.arctan((np.arange(width) + 0.5 - width / 2) / f)


def input_size(width: int = VGGT_WIDTH) -> tuple[int, int]:
    """VGGT input (width, height) for the 4:3 frames: both multiples of the 14 px patch."""
    width = int(round(width / 14)) * 14
    height = int(round(width * CAMERA_SIZE[1] / CAMERA_SIZE[0] / 14)) * 14
    return width, height


class ScanMatcher:
    """Where the robot stands relative to a place photographed in several directions, by
    aligning its wall scan (``wall_distance``) with theirs (2D ICP, several starts).

    Built from the four target views, the reference is a 360 degree scan of the walls around
    the goal. Aligning the current scan to it measures the robot's pose in the goal's frame
    to about 1 cm and 1 degree (medians, 75% within 5 cm and 3 degrees from a start 0.3 m and
    12 degrees off; VGGT's own pair poses manage 0.14 m and 8 degrees there). The target
    views come from a lower camera (``TARGET_CAMERA_HEIGHT_M``), the default ``height``."""

    def __init__(
        self,
        views: list[np.ndarray],
        yaws: list[float],
        max_range: float = 2.5,
        height: float = TARGET_CAMERA_HEIGHT_M,
    ):
        from scipy.spatial import cKDTree

        bearings = camera_bearings()
        self.max_range = max_range
        self.points = np.concatenate(
            [
                _scan_points(wall_distance(v, height), bearings, yaw, max_range)
                for v, yaw in zip(views, yaws, strict=True)
            ]
        )
        if len(self.points) == 0:  # no walls in view: nothing will fit
            self.points = np.array([[1e3, 1e3]])
        self.tree = cKDTree(self.points)
        self.bearings = bearings

    def scan(self, image: np.ndarray) -> np.ndarray:
        return _scan_points(wall_distance(image), self.bearings, 0.0, self.max_range)

    def fit(self, scan: np.ndarray, pose: np.ndarray, tol: float = 0.04) -> float:
        """Share of the scan's points within ``tol`` of the reference at ``pose``."""
        d, _ = self.tree.query(_move(scan, pose))
        return float(np.mean(d < tol))

    def align(self, scan: np.ndarray, guesses: list[np.ndarray]) -> tuple[np.ndarray, float]:
        """The robot's pose in the reference frame and its fit (0..1), from guesses of it.
        Each guess seeds a grid of starts (+-0.4 m, +-20 deg); the best-scoring few are
        refined by ICP and the best fit wins."""
        if len(scan) < 20:
            return np.zeros(3), 0.0
        starts = [
            g + np.array([dx, dy, math.radians(dt)])
            for g in guesses
            for dx in np.arange(-0.4, 0.41, 0.1)
            for dy in np.arange(-0.4, 0.41, 0.1)
            for dt in (-20, -10, 0, 10, 20)
        ]
        starts.sort(key=lambda s: -self.fit(scan, s))
        best, best_fit = np.zeros(3), 0.0
        for start in starts[:ICP_STARTS]:
            pose = self._icp(scan, start)
            fit = self.fit(scan, pose, 0.03)
            if fit > best_fit:
                best, best_fit = pose, fit
        return best, best_fit

    def _icp(self, scan: np.ndarray, pose: np.ndarray, iterations: int = 25) -> np.ndarray:
        pose = pose.copy()
        for k in range(iterations):
            d, idx = self.tree.query(_move(scan, pose))
            # Wide gate first, then the closest 70%: robust to walls only one scan sees.
            gate = max(0.03, float(np.percentile(d, 70))) if k > 5 else 0.3
            keep = d < gate
            if keep.sum() < 15:
                return pose
            a, b = scan[keep], self.points[idx[keep]]
            ca, cb = a.mean(0), b.mean(0)
            h = (a - ca).T @ (b - cb)
            theta = math.atan2(h[0, 1] - h[1, 0], h[0, 0] + h[1, 1])
            c, s = math.cos(theta), math.sin(theta)
            pose = np.array([*(cb - np.array([[c, -s], [s, c]]) @ ca), theta])
        return pose


def _scan_points(scan: np.ndarray, bearings: np.ndarray, yaw: float, max_range: float):
    """Wall points (x forward, y left) of a scan taken facing ``yaw``."""
    wall = scan < min(FAR_M - 0.01, max_range)
    b = bearings[wall] + yaw
    return np.stack([scan[wall] * np.cos(b), scan[wall] * np.sin(b)], 1)


def _move(points: np.ndarray, pose: np.ndarray) -> np.ndarray:
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return points @ np.array([[c, -s], [s, c]]).T + pose[:2]


def true_intrinsic(crop: float = CROP, size: tuple[int, int] | None = None) -> np.ndarray:
    """The simulator camera's intrinsics at VGGT's input ``size``, after the centre crop."""
    vw, vh = size or input_size()
    w, h = CAMERA_SIZE
    f = CAMERA_FX / crop
    return np.array([[f * vw / w, 0.0, vw / 2], [0.0, f * vh / h, vh / 2], [0.0, 0.0, 1.0]])


def _stride(width: int, at_518: int) -> int:
    """A sampling stride in pixels that keeps the number of samples independent of the size."""
    return max(3, int(round(at_518 * width / VGGT_WIDTH)))


def correspondences(
    r: dict[str, np.ndarray], src: int, dst: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixels of frame ``src`` and where VGGT's own depth and poses carry them in frame
    ``dst``, at VGGT's input size: ``(src_px, dst_px, on_floor)``. VGGT is a good matcher even
    where its camera model is wrong, so these are re-solved with the true intrinsics."""
    extrinsic, intrinsic, depth, conf = r["extrinsic"], r["intrinsic"], r["depth"], r["conf"]
    h, w = depth.shape[1:]
    stride = _stride(w, 10)
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    vs, us = vs.ravel(), us.ravel()
    d = depth[src, vs, us]
    ok = conf[src, vs, us] >= np.percentile(conf[src], 40)
    k = intrinsic[src]
    cam = np.stack([(us - k[0, 2]) / k[0, 0] * d, (vs - k[1, 2]) / k[1, 1] * d, d], -1)
    height = floor_height(depth[src], k, conf[src])
    floor = np.abs(cam[:, 1] - height) < 0.08 * height if np.isfinite(height) else ok & False
    world = (cam - extrinsic[src, :, 3]) @ extrinsic[src, :, :3]
    p = world @ extrinsic[dst, :, :3].T + extrinsic[dst, :, 3]
    kd = intrinsic[dst]
    z = np.where(p[:, 2] > 1e-6, p[:, 2], 1.0)
    u = kd[0, 0] * p[:, 0] / z + kd[0, 2]
    v = kd[1, 1] * p[:, 1] / z + kd[1, 2]
    keep = ok & (p[:, 2] > 1e-6) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    src_px = np.stack([us, vs], 1)[keep].astype(np.float64)
    dst_px = np.stack([u, v], 1)[keep].astype(np.float64)
    return src_px, dst_px, floor[keep]


def floor_point(px: np.ndarray, k: np.ndarray, height: float = CAMERA_HEIGHT_M) -> np.ndarray:
    """Planar (forward, left) metres of floor pixels, exact for a level camera ``height``
    above the floor with intrinsics ``k``."""
    x = (px[:, 0] - k[0, 2]) / k[0, 0]
    y = (px[:, 1] - k[1, 2]) / k[1, 1]
    return np.stack([height / y, -x * height / y], 1)


def refine_pose(r: dict[str, np.ndarray], i: int, fallback: np.ndarray, ref: int = 0) -> np.ndarray:
    """Frame ``i``'s planar pose in frame 0, re-solved with the true intrinsics: yaw from the
    essential matrix of VGGT's correspondences, translation from the matched floor pixels,
    whose metric positions follow from the known camera height. On known poses in a 41x41
    maze this halves to thirds VGGT's own error (yaw 11 -> 3 deg, position 0.13 -> 0.06 m,
    medians; see vggt_check.py). Parts that cannot be solved keep ``fallback``. With ``ref``,
    the pose is in frame ``ref``'s frame instead (``fallback`` too)."""
    k = r["camera"]
    src, dst, floor = correspondences(r, i, ref)
    if len(src) < 30:
        return fallback
    pick = np.random.default_rng(i).permutation(len(src))[:REFINE_MATCHES]
    # VGGT's matches are mostly right where the views overlap, so few RANSAC iterations
    # suffice; uncapped, frames that barely overlap ran to 0.7 s each.
    e, mask = cv2.findEssentialMat(
        dst[pick], src[pick], k, cv2.RANSAC, 0.999, 1.0, maxIters=RANSAC_ITERATIONS
    )
    if e is None or e.shape != (3, 3):
        return fallback
    _, rot, _, _ = cv2.recoverPose(e, dst[pick], src[pick], k, mask=mask)
    forward = rot.T @ np.array([0.0, 0.0, 1.0])  # frame i's optical axis in frame 0
    yaw = math.atan2(-forward[0], forward[2])
    below = floor & (src[:, 1] > k[1, 2] + 15) & (dst[:, 1] > k[1, 2] + 15)
    if below.sum() < 10:
        return np.array([fallback[0], fallback[1], yaw])
    c, s = math.cos(yaw), math.sin(yaw)
    heights = r.get("heights")
    h_i = CAMERA_HEIGHT_M if heights is None else float(heights[i])
    h_ref = CAMERA_HEIGHT_M if heights is None else float(heights[ref])
    moved = floor_point(src[below], k, h_i) @ np.array([[c, -s], [s, c]]).T
    xy = np.median(floor_point(dst[below], k, h_ref) - moved, axis=0)
    return np.array([xy[0], xy[1], yaw])


def reduce(r: dict[str, np.ndarray], chain: bool = False) -> Geometry:
    """VGGT's output as planar navigation quantities. Poses are re-solved with the true camera
    (``refine_pose``) against frame 0, or with ``chain`` against the previous frame and then
    composed: right for consecutive frames of a drive, where frame 0 and the last frame may
    hardly overlap, wrong for views that only overlap the first (the target views)."""
    extrinsic, intrinsic, depth, conf = r["extrinsic"], r["intrinsic"], r["depth"], r["conf"]
    s_count, h, w = depth.shape

    # The true intrinsics, when known, also make the floor's height in VGGT units right:
    # VGGT's own focal length is about twice too long, which halves the height it implies.
    k_floor = [r["camera"] if "camera" in r else intrinsic[i] for i in range(s_count)]
    heights = np.array([floor_height(depth[i], k_floor[i], conf[i]) for i in range(s_count)])
    true_heights = np.asarray(r.get("heights", np.full(s_count, CAMERA_HEIGHT_M)), np.float64)
    ratios = true_heights / heights
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    scale = float(np.median(ratios)) if ratios.size else float("nan")
    s = scale if math.isfinite(scale) else 1.0

    poses = np.zeros((s_count, 3))
    for i in range(s_count):
        rot, t = extrinsic[i, :, :3], extrinsic[i, :, 3]
        centre = -rot.T @ t  # camera centre in world (= camera 0) coordinates
        forward = rot[2]  # camera z axis in world coordinates
        poses[i] = (centre[2] * s, -centre[0] * s, math.atan2(-forward[0], forward[2]))
    if "camera" in r:
        vggt_poses = poses.copy()
        for i in range(1, s_count):
            if chain:
                step = refine_pose(r, i, se2_between(vggt_poses[i - 1], vggt_poses[i]), i - 1)
                poses[i] = se2_compose(poses[i - 1], step)
            else:
                poses[i] = refine_pose(r, i, vggt_poses[i])

    if "walls" in r:
        horizon, bearings = r["walls"], camera_bearings(r["walls"].shape[1])
    else:
        horizon, bearings = _vggt_horizon(r, s)

    overlap = np.array([_overlap(r, i, 0) for i in range(s_count)])
    overlap_back = np.array([_overlap(r, 0, i) for i in range(s_count)])
    confidence = np.array([float(np.median(conf[i])) for i in range(s_count)])
    return Geometry(poses, scale, horizon, bearings, overlap, overlap_back, confidence)


def _vggt_horizon(r: dict[str, np.ndarray], s: float) -> tuple[np.ndarray, np.ndarray]:
    """Wall distance per column from VGGT's depth, for when the frames are not at hand. Only
    20% of columns are within 15% of the truth here, so ``wall_distance`` is preferred."""
    intrinsic, depth = r["intrinsic"], r["depth"]
    s_count, _, w = depth.shape
    # Rays at camera height hit only walls. The minimum over a few rows just above the
    # horizon is a conservative distance to the wall per column.
    horizon = np.zeros((s_count, w))
    for i in range(s_count):
        cy = intrinsic[i, 1, 2]
        r0, r1 = max(0, int(cy) - 10), max(1, int(cy) + 1)
        z = depth[i, r0:r1].min(axis=0)
        fx, cx = intrinsic[i, 0, 0], intrinsic[i, 0, 2]
        lateral = (np.arange(w) - cx) / fx
        horizon[i] = z * np.sqrt(1 + lateral**2) * s  # z-depth to ray length
    fx, cx = intrinsic[0, 0, 0], intrinsic[0, 0, 2]
    return horizon, -np.arctan((np.arange(w) - cx) / fx)


def _overlap(r: dict[str, np.ndarray], src: int, dst: int) -> float:
    """Of ``src``'s confident pixels that land inside ``dst``'s image, the fraction at a depth
    that agrees (within 12%) with ``dst``'s own depth map. 1 for ``src == dst``."""
    if src == dst:
        return 1.0
    extrinsic, intrinsic, depth, conf = r["extrinsic"], r["intrinsic"], r["depth"], r["conf"]
    h, w = depth.shape[1:]
    stride = _stride(w, 8)
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    d = depth[src, vs, us]
    c = conf[src, vs, us]
    ok = c >= np.percentile(c, 30)
    k = intrinsic[src]
    cam = np.stack([(us - k[0, 2]) / k[0, 0] * d, (vs - k[1, 2]) / k[1, 1] * d, d], -1)[ok]
    r_s, t_s = extrinsic[src, :, :3], extrinsic[src, :, 3]
    world = (cam - t_s) @ r_s  # R^T (x - t)
    r_d, t_d = extrinsic[dst, :, :3], extrinsic[dst, :, 3]
    p = world @ r_d.T + t_d
    kd = intrinsic[dst]
    z = p[:, 2]
    front = z > 1e-6
    u = kd[0, 0] * p[:, 0] / np.where(front, z, 1) + kd[0, 2]
    v = kd[1, 1] * p[:, 1] / np.where(front, z, 1) + kd[1, 2]
    inside = front & (u >= 0) & (u < w - 1) & (v >= 0) & (v < h - 1)
    if not inside.any():
        return 0.0
    observed = depth[dst, v[inside].astype(int), u[inside].astype(int)]
    agree = np.abs(observed - z[inside]) < 0.12 * z[inside]
    # Agreement among the points that stay in view: moving forward down a corridor takes most
    # of the near side walls out of the next frame, which says nothing about the match. The
    # denominator's floor keeps a pose that throws nearly everything out of view from scoring.
    return float(agree.sum()) / max(int(inside.sum()), int(0.25 * len(z)), 1)
