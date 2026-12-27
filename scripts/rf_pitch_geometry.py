"""Roboflow Sports one-based landmark order on the shared nominal pitch."""
from time import perf_counter

import cv2
import numpy as np

from map_pitch import project
from pitch_geometry import alignment, valid
from pitch_pilot import SIZE

POINT_CONF = .50
RANSAC_PX = 12.
MIN_INLIERS = 5
# See sports/configs/soccer.py. Use our field/box dimensions instead of demo defaults.
# The inner penalty-edge labels use the goal-area half-width per Sports.
LEFT = [(-52.5, y) for y in (-34, -20.16, -9.16, 9.16, 20.16, 34)]
LEFT += [(-47, -9.16), (-47, 9.16), (-41.5, 0)]
LEFT += [(-36, y) for y in (-20.16, -9.16, 9.16, 20.16)]
VERTICES = np.array(LEFT + [(0, y) for y in (-34, -9.15, 9.15, 34)] +
                    [(-x, -y) for x, y in reversed(LEFT)] + [(-9.15, 0), (9.15, 0)], float)


def select_points(raw):
    if not raw["poses"]:
        return {}
    return {k: p for k, p in raw["poses"][0]["points"].items()
            if p["p"] > POINT_CONF and 1 < p["x"] < SIZE[0]-1 and 1 < p["y"] < SIZE[1]-1}


def hull(points):
    return cv2.contourArea(cv2.convexHull(points.astype(np.float32)))


def fit(points):
    """Robustly fit pitch -> image in pixel units, then invert only after checking support."""
    keys = sorted(map(int, points))
    stats = dict(ground_points=len(keys))
    if len(keys) < MIN_INLIERS:
        return None, dict(stats, reason="insufficient_points")
    if min(keys) < 1 or max(keys) > 32:
        raise ValueError("Bad pitch index")
    world = VERTICES[np.array(keys)-1]
    image = np.array([[points[str(i)][k] for k in ("x", "y")] for i in keys], float)
    if not np.isfinite(image).all() or not ((image > 0) & (image < SIZE)).all():
        return None, dict(stats, reason="invalid_pixels")
    if hull(world) < 15 or hull(image) < .003*np.prod(SIZE):
        return None, dict(stats, reason="insufficient_spread")
    plane, mask = cv2.findHomography(world, image, cv2.RANSAC, RANSAC_PX, maxIters=2000, confidence=.995)
    if (plane is None or mask is None or not np.isfinite(plane).all()
            or abs(plane[2, 2]) < 1e-8 or np.linalg.cond(plane) > 1e9):
        return None, dict(stats, reason="degenerate_homography")
    plane /= plane[2, 2]
    # Orient the solution toward the center of the field, then reject horizon crossings.
    residual = np.linalg.norm(project(world, plane)-image, axis=1)
    if not np.isfinite(residual).all():
        return None, dict(stats, reason="invalid_reprojection")
    keep = mask.ravel().astype(bool) & (residual <= RANSAC_PX)
    stats.update(inlier_points=int(keep.sum()), reprojection_px=float(np.median(residual)),
                 inlier_ids=" ".join(str(k) for k, ok in zip(keys, keep) if ok),
                 worst_landmark_px=float(residual.max()))
    if keep.sum() < MIN_INLIERS or keep.mean() < .65:
        return None, dict(stats, reason="weak_consensus")
    if hull(world[keep]) < 15 or hull(image[keep]) < .003*np.prod(SIZE):
        return None, dict(stats, reason="insufficient_spread")
    # One point off an otherwise collinear support line cannot constrain a homography.
    support = world[keep]
    if any(hull(np.delete(support, j, axis=0)) < 1 for j in range(len(support))):
        return None, dict(stats, reason="near_collinear")
    h = np.linalg.inv(plane)
    if (not valid(h) or (world[keep] @ plane[2, :2]+1 <= 0).any()
            or not np.isfinite(project(image[keep], h)).all()):
        return None, dict(stats, reason="orientation_or_scale")
    return h, stats


def estimate(raw, paint):
    start = perf_counter()
    points = select_points(raw)
    h, stats = fit(points) if raw["poses"] else (None, {"reason": "no_pitch"})
    if h is not None:
        stats.update(alignment(h, paint))
        if stats.get("reason"):
            h = None
    return dict(matrix=h, stats=dict(stats, geometry_s=perf_counter()-start,
                                     trigger="dense", pose_count=len(raw["poses"])))
