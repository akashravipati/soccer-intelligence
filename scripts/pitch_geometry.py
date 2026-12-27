"""Pitch geometry, evidence gates and strictly causal reference selection."""
import cv2
import numpy as np

from map_pitch import lines_for_pitch, project
from pitch_pilot import SIZE, START

PERIOD = 11
RETRY = 3
GRID = np.array([(x, y) for y in range(430, 1000, 100) for x in range(160, 1900, 200)])


def template():
    lines = lines_for_pitch(105., 68., 9.15)
    for side in (-1, 1):
        for depth, width in ((16.5, 20.16), (5.5, 9.16)):
            lines.append(np.array([[side*x, y] for x, y in
                                   [(52.5, -width), (52.5-depth, -width),
                                    (52.5-depth, width), (52.5, width)]]))
        t = np.linspace(-np.arccos(5.5/9.15), np.arccos(5.5/9.15), 75)
        lines.append(np.column_stack((side*(41.5-9.15*np.cos(t)), 9.15*np.sin(t))))
    return [np.concatenate([np.linspace(p, q, max(2, int(np.linalg.norm(q-p)/.2)), endpoint=False)
                            for p, q in zip(line, line[1:])]) for line in lines]


LINES = template()


def homography(cam):
    r = np.asarray(cam["rotation_matrix"], float)
    c = np.asarray(cam["position_meters"], float).reshape(3)
    fx, fy = cam["x_focal_length"], cam["y_focal_length"]
    x, y = cam["principal_point"]
    if (r.shape != (3, 3) or not np.allclose(r.T@r, np.eye(3), atol=1e-4)
            or np.linalg.det(r) < .999 or not np.isfinite(c).all() or not -150 < c[2] < -1
            or not (200 < fx < 30000 and 200 < fy < 30000 and .8 < fx/fy < 1.25)
            or not (0 < x < SIZE[0] and 0 < y < SIZE[1])):
        raise ValueError("implausible_camera")
    k = np.array([[fx, 0, x], [0, fy, y], [0, 0, 1.]])
    plane = k @ r @ np.column_stack((np.eye(3)[:, :2], -c))
    if plane[2, 2] <= 0:
        raise ValueError("center_behind_camera")
    return np.linalg.inv(plane)


def valid(h):
    if h.shape != (3, 3) or not np.isfinite(h).all() or np.linalg.cond(h) > 1e9:
        return False
    # This recording is oriented left-to-right, top touchline at negative y.
    center, right, down = project([[960, 645], [1060, 645], [960, 745]], h)
    dx, dy = right-center, down-center
    return bool(np.max(np.abs(center)) < 100 and .2 < dx[0] < 30 and .2 < dy[1] < 60
                and np.linalg.det([dx, dy]) > .1 and (h[2] @ [960, 645, 1]) > 0)


def reference(camera):
    if camera["reason"]:
        return None, {"reason": camera["reason"]}
    try:
        h = homography(camera["params"])
        if not valid(h):
            return None, dict(reason="orientation_or_scale")
    except (ValueError, np.linalg.LinAlgError):
        return None, dict(reason="invalid_camera")
    image, world = (np.asarray(camera[k], float) for k in ("image", "world"))
    if (image.shape != world.shape or image.ndim != 2 or image.shape[1] != 2 or
            len(world) < 4 or not np.isfinite([image, world]).all()):
        return None, dict(reason="invalid_points")
    inv = np.linalg.inv(h)
    residual = np.linalg.norm(project(world, inv)-image, axis=1)
    keep = (residual <= 24) & ((world @ inv[2, :2] + inv[2, 2]) > 0)
    metrics = dict(inlier_points=int(keep.sum()), ground_points=len(world),
                   reprojection_px=float(np.median(residual)) if np.isfinite(residual).all() else None)
    if (not np.isfinite(residual).all() or np.median(residual) > 12 or keep.mean() < .65):
        return None, dict(metrics, reason="reprojection")
    if (keep.sum() < 4 or cv2.contourArea(cv2.convexHull(image[keep].astype("float32"))) < .003*np.prod(SIZE)
            or cv2.contourArea(cv2.convexHull(world[keep].astype("float32"))) < 15):
        return None, dict(metrics, reason="insufficient_spread")
    return h, metrics


def visible_lines(h):
    inv = np.linalg.inv(h)
    for line in LINES:
        xy = project(line, inv)
        valid_pts = (line @ inv[2, :2] + inv[2, 2] > 0) & ((xy >= 0) & (xy < SIZE)).all(axis=1)
        edges = np.flatnonzero(np.diff(np.r_[False, valid_pts, False]))
        for start, end in edges.reshape(-1, 2):
            if end-start > 1:
                yield xy[start:end].astype(np.int32)


def paint_map(image, boxes):
    """Proxy for faint white paint over turf. Never used to fit camera parameters."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    turf = cv2.inRange(hsv, (22, 30, 30), (90, 255, 255))
    turf = cv2.morphologyEx(turf, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    for b in boxes:
        x, y, r, s = [int(float(b[k])) for k in ("x1", "y1", "x2", "y2")]
        cv2.rectangle(turf, (x-4, y-4), (r+4, s+4), 0, -1)
    turf[-110:, -250:] = 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sat = hsv[:, :, 1]
    bright = cv2.subtract(gray, cv2.blur(gray, (21, 21))) >= 10
    pale = cv2.subtract(cv2.blur(sat, (21, 21)), sat) >= 13
    paint = bright & pale & (turf > 0)
    return cv2.distanceTransform(np.uint8(~paint), cv2.DIST_L2, 5), turf


def alignment(h, paint):
    distances, turf = paint
    samples = [line[::2] for line in visible_lines(h)]
    if not samples:
        return dict(reason="no_projected_markings")
    x, y = np.unique(np.vstack(samples), axis=0).T
    residual = distances[y, x][turf[y, x] > 0]
    if len(residual) < 25:
        return dict(reason="insufficient_visible_markings")
    support = float(np.mean(residual <= 10))
    stats = dict(paint_samples=len(residual), paint_median_px=float(np.median(residual)),
                 paint_within_10px=support)
    if support < .35 or stats["paint_median_px"] > 20:
        stats["reason"] = "paint_disagreement"
    return stats


def propagate(previous, step):
    if previous is None or not step.get("accepted"):
        return None
    t = np.asarray(step["transform"], float)
    if t.shape != (3, 3) or not np.isfinite(t).all() or np.linalg.cond(t) > 1e9:
        return None
    result = previous @ np.linalg.inv(t)
    return result if valid(result) else None


def disagreement(first, second):
    if first is None or second is None:
        return None
    a, b = project(GRID, first), project(GRID, second)
    keep = (np.abs(a) <= [52.5, 34]).all(axis=1) & np.isfinite(b).all(axis=1)
    return float(np.median(np.linalg.norm(a[keep]-b[keep], axis=1))) if keep.sum() >= 4 else None


class Sparse:
    """No access to dense estimates except via the explicit request callback."""
    def __init__(self):
        self.previous = None
        self.attempt = self.anchor = START-PERIOD

    def advance(self, i, step, paint, request):
        candidate = propagate(self.previous, step)
        age = i-self.anchor
        reason = ""
        stats = {}
        if self.previous is None:
            if i-self.attempt < RETRY:
                return None, dict(trigger="", reason="awaiting_retry")
            reason = "initial" if i == START else "retry"
        elif candidate is None:
            reason = "motion_failure"
        elif step["median_motion_px"] > 75 or abs(step["local_scale"]-1) > .02:
            reason = "abrupt_motion"
        elif age >= PERIOD:
            reason = "scheduled"
        else:
            stats = alignment(candidate, paint)
            if "reason" in stats:
                reason = "drift_check"
        if reason:
            self.attempt = i
            fresh, evidence = request()
            stats = dict(evidence, trigger=reason, reset_delta_m=disagreement(candidate, fresh))
            if fresh is not None:
                self.anchor = i
            candidate = fresh
        self.previous = candidate
        return candidate, stats
