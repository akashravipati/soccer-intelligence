"""Phase 3B role refinement and manual pitch calibration from existing caches."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np

from classify_teams import (BOX_KEYS, COLORS, FEATURE_SCALE, MIN_VOTES, MIN_VOTE_FRACTION,
                            TEAMS, load_inputs, read_csv, sampled_frames, vote_majority)
from detect_clip import sha256


KEEPER_MEMORY_SECONDS = 1.1
ROLE_COLORS = {"goalkeeper": (220, 70, 230), "goalkeeper_candidate": (220, 70, 230),
               "referee": (55, 220, 240), "referee_candidate": (55, 220, 240),
               "uncertain_role": (155, 155, 155)}
CIRCLE_CHECK_LIMIT_M = 1.5
CENTER_CHECK_LIMIT_M = 2.0


def read_team_cache(team_dir, detection_dir, tracking_dir, matching_rows):
    metrics = json.loads((team_dir / "metrics.json").read_text())
    for name, path in (
        ("phase1_metrics_sha256", detection_dir / "metrics.json"),
        ("phase1_detections_sha256", detection_dir / "detections.csv"),
        ("phase2_metrics_sha256", tracking_dir / "metrics.json"),
        ("phase2_tracks_sha256", tracking_dir / "tracks.csv"),
    ):
        if metrics[name] != sha256(path):
            raise ValueError(f"Team-cache provenance mismatch: {name}")
    rows = read_csv(team_dir / "team_predictions.csv")
    originals = {(row["output_frame"], row["track_id"]): row for row in matching_rows}
    if len(rows) != len(originals) or len(rows) != metrics["tracked_rows"]:
        raise ValueError("Team-cache observation count mismatch.")
    seen = set()
    for row in rows:
        key = row["output_frame"], row["track_id"]
        if key not in originals or key in seen:
            raise ValueError("Duplicate or missing original track key.")
        seen.add(key)
        for field in ("detection_row", "source_frame", "timestamp_ms", "class_id", "class", "confidence",
                      *BOX_KEYS, "det_x1", "det_y1", "det_x2", "det_y2"):
            if row[field] != originals[key][field]:
                raise ValueError(f"Original track field differs: {field}")
    rows.sort(key=lambda row: (int(row["output_frame"]), int(row["track_id"])))
    return metrics, rows


def refine_roles(rows, team_metrics, fps):
    """Suppress outfield voting when current or recent goalkeeper evidence conflicts."""
    refs = team_metrics["role_reference_lab"]
    centers = np.asarray(list(team_metrics["centroids_lab"].values())) * FEATURE_SCALE
    keeper = np.asarray(refs["goalkeeper"]) * FEATURE_SCALE if "goalkeeper" in refs else None
    memory = max(1, round(KEEPER_MEMORY_SECONDS * fps))
    last_keeper = {}
    votes = defaultdict(Counter)
    for row in rows:
        frame, track = int(row["output_frame"]), row["track_id"]
        detector_role, suspect = row["class"], row["possible_role"]
        direct_evidence = detector_role == "goalkeeper" or (
            detector_role == "player" and suspect == "goalkeeper"
        )
        if direct_evidence:
            last_keeper[track] = frame
        recent = frame - last_keeper.get(track, -10000) <= memory
        role, reason = "player", "detector_player"
        if detector_role == "goalkeeper":
            role, reason = "goalkeeper", "detector_goalkeeper"
        elif detector_role == "referee":
            role, reason = "referee", "detector_referee"
        elif suspect == "goalkeeper":
            role, reason = "goalkeeper_candidate", "keeper_color_reference"
        elif suspect == "referee":
            role, reason = "referee_candidate", "referee_color_reference"
        elif recent:
            feature = np.array([float(row[key]) for key in ("lab_l", "lab_a", "lab_b")]) * FEATURE_SCALE if row["lab_l"] else None
            supports_keeper = feature is None or (
                keeper is not None and np.linalg.norm(feature - keeper) <= 24
                and np.linalg.norm(feature - keeper) <= np.min(np.linalg.norm(centers - feature, axis=1)) + 8
            )
            role = "goalkeeper_candidate" if supports_keeper else "uncertain_role"
            reason = "recent_keeper_evidence" if supports_keeper else "keeper_history_color_conflict"
        elif row["role_overlap"] == "True":
            role, reason = "uncertain_role", "overlapping_role_prediction"

        history = votes[track]
        if role in {"goalkeeper", "goalkeeper_candidate"} or (role == "uncertain_role" and recent):
            # A keeper-role hypothesis cannot contribute or carry outfield votes.
            history.clear()
        raw = row["raw_team"] if role == "player" else "unknown"
        if raw in TEAMS:
            history[raw] += 1
        majority = vote_majority(history)
        total = sum(history.values())
        ratio = max(history.values(), default=0) / total if total else 0
        team = "unknown"
        if role == "player" and total >= MIN_VOTES and majority in TEAMS and ratio >= MIN_VOTE_FRACTION:
            if raw == majority or raw == "unknown":
                team = majority
        row.update({
            "refined_role": role, "role_reason": reason,
            "role_uncertain": role in {"goalkeeper_candidate", "referee_candidate", "uncertain_role"},
            "refined_raw_team": raw, "refined_team": team,
            "refined_votes_team_1": history[TEAMS[0]], "refined_votes_team_2": history[TEAMS[1]],
            "team_uncertain": team == "unknown" or raw == "unknown" or row["uncertain"] == "True"
        })
    return memory


def project(points, matrix):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    homog = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    result = np.full((len(points), 2), np.nan)
    valid = np.abs(homog[:, 2]) > 1e-8
    result[valid] = homog[valid, :2] / homog[valid, 2:3]
    return result


def reference_homography(config):
    """Recover four cardinal circle landmarks via conic and halfway vanishing point."""
    trace = np.asarray(config["circle_trace_px"], np.float32)
    far, near, center = [np.array(config[key], dtype=float) for key in
                         ("halfway_circle_far_px", "halfway_circle_near_px", "center_mark_px")]
    ellipse_center, axes, theta = cv2.fitEllipse(np.ascontiguousarray(trace[::2]).reshape(-1, 1, 2))
    theta = np.deg2rad(theta)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    quadratic = rotation @ np.diag(4 / np.asarray(axes) ** 2) @ rotation.T
    c = np.array(ellipse_center)
    conic = np.block([[quadratic, (-quadratic @ c)[:, None]],
                      [(-c @ quadratic)[None, :], np.array([[c @ quadratic @ c - 1]])]])
    # The midpoint and diameter endpoints form a harmonic cross ratio with its vanishing point.
    vec = near - far
    t = np.dot(center - far, vec) / np.dot(vec, vec)
    if not 0 < t < 1:
        raise ValueError("Center mark must lie between the circle/halfway crossings.")
    # Homogeneous vanishing point handles an affine camera as well (point at infinity).
    vanishing = np.r_[far * (2 * t - 1) + t * vec, 2 * t - 1]
    horizontal = conic @ vanishing
    normal = horizontal[:2]
    if np.linalg.norm(normal) < 1e-10:
        raise ValueError("Degenerate circle axis.")
    base = -horizontal[2] * normal / np.dot(normal, normal)
    direction = np.array([-normal[1], normal[0]]) / np.linalg.norm(normal)
    q, u = np.r_[base, 1], np.r_[direction, 0]
    roots = np.roots([u @ conic @ u, 2 * q @ conic @ u, q @ conic @ q])
    if not np.all(np.isreal(roots)):
        raise ValueError("Circle axis does not intersect fitted ellipse.")
    left, right = sorted([base + root.real * direction for root in roots], key=lambda p: p[0])
    radius = config["center_circle_radius_m"]
    image_points = np.array([left, right, far, near, center], dtype=np.float32)
    world = np.array([[-radius, 0], [radius, 0], [0, -radius], [0, radius], [0, 0]], dtype=np.float32)
    matrix, _ = cv2.findHomography(image_points, world, 0)
    if matrix is None or not np.isfinite(matrix).all():
        raise RuntimeError("Could not calibrate manual reference.")
    return matrix, image_points, world


def motion_step(prev, current, detections, sx, sy):
    mask = np.full(prev.shape, 255, np.uint8)
    # Ignore image edges/watermark and objects with cached detection boxes.
    mask[:20] = 0
    mask[-40:, -160:] = 0
    for row in detections:
        x1, y1, x2, y2 = (float(row[key]) for key in BOX_KEYS)
        cv2.rectangle(mask, (int(x1 * sx) - 6, int(y1 * sy) - 6),
                      (int(x2 * sx) + 6, int(y2 * sy) + 6), 0, -1)
    points = []
    for y in range(0, prev.shape[0], 100):
        for x in range(0, prev.shape[1], 160):
            sub = prev[y:y + 100, x:x + 160]
            if min(sub.shape) < 10:
                continue
            p = cv2.goodFeaturesToTrack(sub, 35, 0.008, 7, mask=mask[y:y + 100, x:x + 160])
            if p is not None:
                points.extend(p.reshape(-1, 2) + [x, y])
    stats = {"matches": 0, "inliers": 0, "inlier_ratio": None, "median_residual_px": None,
             "median_motion_px": None, "local_scale": None, "accepted": False}
    if len(points) < 50:
        return None, stats
    a = np.array(points, np.float32).reshape(-1, 1, 2)
    b, ok, _ = cv2.calcOpticalFlowPyrLK(prev, current, a, None, winSize=(31, 31), maxLevel=3)
    if b is None:
        return None, stats
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(current, prev, b, None, winSize=(31, 31), maxLevel=3)
    if back is None:
        return None, stats
    good = ok.ravel().astype(bool) & ok2.ravel().astype(bool) & (np.linalg.norm(a - back, axis=2).ravel() < 1.5)
    a, b = a[good], b[good]
    stats["matches"] = len(a)
    if len(a) < 50:
        return None, stats
    matrix, inliers = cv2.findHomography(a, b, cv2.RANSAC, 1.8)
    if matrix is None or inliers is None:
        return None, stats
    keep = inliers.ravel().astype(bool)
    if not keep.any():
        return None, stats
    scale = np.diag([sx, sy, 1.0])
    transform = np.linalg.inv(scale) @ matrix @ scale
    a_full, b_full = a.reshape(-1, 2) / [sx, sy], b.reshape(-1, 2) / [sx, sy]
    residual = np.linalg.norm(project(a_full, transform) - b_full, axis=1)[keep]
    coverage = np.ptp(a[keep].reshape(-1, 2), axis=0)
    center = np.array([prev.shape[1] / (2 * sx), prev.shape[0] / (2 * sy)])
    near = project([center, center + [100, 0]], transform)
    local_scale = np.linalg.norm(near[1] - near[0]) / 100
    stats.update({
        "inliers": int(keep.sum()), "inlier_ratio": float(keep.mean()),
        "median_residual_px": float(np.median(residual)),
        "median_motion_px": float(np.median(np.linalg.norm(a_full[keep] - b_full[keep], axis=1))),
        "local_scale": float(local_scale),
    })
    stats["accepted"] = bool(
        np.isfinite(transform).all() and abs(np.linalg.det(transform)) > 1e-8
        and stats["inliers"] >= 50 and stats["inlier_ratio"] >= 0.65
        and stats["median_residual_px"] <= 2.5 and coverage[0] >= prev.shape[1] * 0.25
        and coverage[1] >= prev.shape[0] * 0.20
        and 0.85 <= local_scale <= 1.15
    )
    return (transform if stats["accepted"] else None), stats


def calibrate(metrics, config, detection_rows):
    if (metrics["source_sha256"] != config["source_sha256"]
        or metrics["sample_stride"] != config["sampling_stride"]
        or metrics["output_size"] != config["image_size"]):
        raise ValueError("Manual calibration is specific to this source and sampling geometry.")
    anchor = config["reference_output_frame"]
    if not 0 <= anchor < metrics["processed_frames"]:
        raise ValueError("Calibration reference frame is outside the clip.")
    reference, image_points, world = reference_homography(config)
    by_frame = defaultdict(list)
    for row in detection_rows:
        by_frame[int(row["output_frame"])].append(row)
    previous, steps, motion = None, [], []
    for index, frame in sampled_frames(metrics):
        gray = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        if previous is not None:
            step, stats = motion_step(previous, gray, by_frame[index - 1],
                                      gray.shape[1] / frame.shape[1], gray.shape[0] / frame.shape[0])
            steps.append(step)
            motion.append(stats)
        previous = gray
    matrices = [None] * metrics["processed_frames"]
    matrices[anchor] = reference
    for i in range(anchor + 1, len(matrices)):
        if matrices[i - 1] is not None and steps[i - 1] is not None:
            matrices[i] = matrices[i - 1] @ np.linalg.inv(steps[i - 1])
    for i in range(anchor - 1, -1, -1):
        if matrices[i + 1] is not None and steps[i] is not None:
            matrices[i] = matrices[i + 1] @ steps[i]

    checks = [{"output_frame": anchor, "center_mark_px": config["center_mark_px"],
               "circle_trace_px": config["circle_trace_px"][1::2]}] + config["field_checks"]
    check_results = {}
    for check in checks:
        i = check["output_frame"]
        matrix = matrices[i]
        if matrix is None:
            continue
        positions = project(check["circle_trace_px"], matrix)
        residual = np.abs(np.linalg.norm(positions, axis=1) - config["center_circle_radius_m"])
        center_error = float(np.linalg.norm(project([check["center_mark_px"]], matrix)[0])) if "center_mark_px" in check else None
        check_results[i] = {
            "circle_trace_radial_median_m": float(np.median(residual)),
            "circle_trace_radial_max_m": float(np.max(residual)),
            "center_mark_error_m": center_error,
            "passed": bool(np.median(residual) <= CIRCLE_CHECK_LIMIT_M
                           and (center_error is None or center_error <= CENTER_CHECK_LIMIT_M)),
        }
    frame_info = []
    for index, matrix in enumerate(matrices):
        nearby = min(check_results, key=lambda i: abs(i - index)) if check_results else None
        status = "manual_reference" if index == anchor else "propagated_estimate"
        if matrix is None:
            status = "unavailable_motion"
        elif nearby is None or not check_results[nearby]["passed"]:
            status = "failed_nearby_field_check"
        center = project([[0, 0]], np.linalg.inv(matrix))[0] if matrix is not None else [None, None]
        step_stats = motion[index - 1] if index > anchor else motion[index] if index < anchor else {}
        frame_info.append({"output_frame": index, "status": status, "anchor_distance_frames": abs(index - anchor),
                           "nearest_check_frame": nearby, "center_x_px": center[0], "center_y_px": center[1],
                           **step_stats})
    anchor_residual = np.linalg.norm(project(image_points, reference) - world, axis=1)
    far_check = project([config["far_halfway_touchline_check_px"]], reference)[0]
    def motion_values(key):
        return [s[key] for s in motion if s[key] is not None]

    def median_motion(key):
        values = motion_values(key)
        return float(np.median(values)) if values else None

    local_scales = motion_values("local_scale")
    calibration = {
        "reference_frame": anchor, "derived_reference_pixels": image_points.tolist(),
        "reference_world_points_m": world.tolist(),
        "reference_fit_residual_m": anchor_residual.tolist(),
        "far_halfway_touchline_check_m": far_check.tolist(),
        "field_checks": check_results,
        "motion_steps": len(motion), "accepted_motion_steps": sum(s["accepted"] for s in motion),
        "median_step_inlier_ratio": median_motion("inlier_ratio"),
        "median_step_inlier_residual_px": median_motion("median_residual_px"),
        "median_step_motion_px": median_motion("median_motion_px"),
        "step_local_scale_range": [min(local_scales), max(local_scales)] if local_scales else None,
        "frame_calibration_status": dict(Counter(info["status"] for info in frame_info)),
    }
    return matrices, frame_info, calibration


def map_positions(rows, metrics, matrices, frame_info, config):
    width, height = metrics["output_size"]
    sw, sh = metrics["source_size"]
    length, pitch_width = config["pitch_length_m"], config["pitch_width_m"]
    for row in rows:
        i = int(row["output_frame"])
        # Use observed detector boxes, not predicted Kalman positions.
        x = (float(row["det_x1"]) + float(row["det_x2"])) / 2
        y = float(row["det_y2"])
        matrix = matrices[i]
        px, py = (None, None)
        status = frame_info[i]["status"]
        bounds, extrapolated = None, None
        if matrix is not None:
            world = project([[x, y]], matrix)[0]
            projected_center = project([[0, 0]], np.linalg.inv(matrix))[0]
            same_plane_side = (matrix[2] @ np.r_[projected_center, 1]) * (matrix[2] @ [x, y, 1]) > 0
            if np.isfinite(world).all() and same_plane_side:
                px, py = map(float, world)
                bounds = bool(abs(px) <= length / 2 and abs(py) <= pitch_width / 2)
                extrapolated = math.hypot(px, py) > 2 * config["center_circle_radius_m"]
        clipped = y >= height - 1 or float(row["det_x1"]) <= 1 or float(row["det_x2"]) >= width - 1
        row.update({
            "pixel_x": x, "pixel_y": y, "source_pixel_x": x * sw / width, "source_pixel_y": y * sh / height,
            "pitch_x_m": px, "pitch_y_m": py, "calibration_status": status,
            "out_of_bounds": None if bounds is None else not bounds,
            "extrapolated_beyond_2x_circle": extrapolated, "clipped_foot_or_side": clipped,
            "position_reliability": (
                "unavailable" if px is None else "unreliable_calibration" if status == "failed_nearby_field_check"
                else "outside_assumed_pitch" if not bounds else "clipped_bbox" if clipped
                else "extrapolated_estimate" if extrapolated else "local_estimate"
            ),
        })


def write_rows(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def color_for(row):
    return ROLE_COLORS.get(row["refined_role"], COLORS[row["refined_team"]])


def lines_for_pitch(length, width, radius):
    # Entire field outline is a nominal template, not observed in the clip.
    return [
        np.array([[-length/2, -width/2], [length/2, -width/2], [length/2, width/2],
                  [-length/2, width/2], [-length/2, -width/2]]),
        np.array([[0, -width/2], [0, width/2]]),
        np.array([[radius * np.cos(t), radius * np.sin(t)] for t in np.linspace(0, 2*np.pi, 180)]),
    ]


def draw_projected_line(frame, matrix, line, color):
    inverse = np.linalg.inv(matrix)
    image = project(line, inverse)
    # The near touchline can be behind the camera. Never join across the horizon.
    visible_side = (np.column_stack((line, np.ones(len(line)))) @ inverse[2]) * inverse[2, 2] > 0
    for index, (a, b) in enumerate(zip(image, image[1:])):
        if visible_side[index:index + 2].all() and np.isfinite([a, b]).all() and np.max(np.abs([a, b])) < 1e6:
            cv2.line(frame, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), color, 2, cv2.LINE_AA)


def draw_pitch(rows, index, info, config):
    w, h = 1080, 746
    canvas = np.full((h, w, 3), (32, 53, 35), dtype=np.uint8)
    length, width, radius = config["pitch_length_m"], config["pitch_width_m"], config["center_circle_radius_m"]
    scale = min((w - 100) / length, (h - 160) / width)
    center = [w / 2, h / 2 + 12]
    def xy(x, y):
        return tuple(np.round(np.array(center) + scale * np.array([x, y])).astype(int))
    for line in lines_for_pitch(length, width, radius):
        cv2.polylines(canvas, [np.array([xy(x, y) for x, y in line], np.int32)], False, (220, 225, 220), 1, cv2.LINE_AA)
    for sign in (-1, 1):
        x = sign * length / 2
        for depth, half_width in ((16.5, 20.16), (5.5, 9.16)):
            cv2.polylines(canvas, [np.array([xy(x, -half_width), xy(x-sign*depth, -half_width),
                                           xy(x-sign*depth, half_width), xy(x, half_width)], np.int32)],
                          False, (165, 180, 170), 1)
    skipped = 0
    for row in rows:
        quality = row["position_reliability"]
        if quality not in {"local_estimate", "extrapolated_estimate", "clipped_bbox"}:
            skipped += 1
            continue
        point = xy(row["pitch_x_m"], row["pitch_y_m"])
        color = color_for(row)
        role = row["refined_role"]
        hollow = quality != "local_estimate"
        if role.startswith("goalkeeper"):
            cv2.rectangle(canvas, (point[0]-7, point[1]-7), (point[0]+7, point[1]+7), color, 2 if hollow else -1)
        else:
            cv2.circle(canvas, point, 6, color, 2 if hollow else -1)
        cv2.putText(canvas, row["track_id"], (point[0]+8, point[1]-4), 0, .36, (235, 235, 235), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"Estimated pitch | frame {index} | {info['status']}", (30, 31), 0, .66, (235, 235, 235), 2)
    cv2.putText(canvas, f"Assumed {length:g} x {width:g} m | origin at center | omitted {skipped} unreliable/outside", (30, 56), 0, .47, (220,220,220), 1)
    cv2.putText(canvas, "Blue T1 | red T2 | magenta square GK/GK? | yellow R | gray unknown | hollow extrapolated/clipped", (30, h-24), 0, .47, (220,220,220), 1)
    return canvas


def render(metrics, rows, matrices, info, config, destination):
    by_frame = defaultdict(list)
    for row in rows:
        by_frame[int(row["output_frame"])].append(row)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    paths = [destination / "annotated.mp4", destination / "overhead.mp4"]
    writers = [cv2.VideoWriter(str(path), fourcc, metrics["output_fps"], size)
               for path, size in zip(paths, (tuple(metrics["output_size"]), (1080, 746)))]
    if not all(w.isOpened() for w in writers):
        for w in writers:
            w.release()
        raise RuntimeError("Cannot open output video writers.")
    radius = config["center_circle_radius_m"]
    circle = lines_for_pitch(config["pitch_length_m"], config["pitch_width_m"], radius)[2]
    # Overlay only the observed center-circle structure and halfway line. Full
    # field template is shown on the overhead plot as explicitly assumed.
    halfway = np.column_stack((np.zeros(200), np.linspace(-config["pitch_width_m"]/2, config["pitch_width_m"]/2, 200)))
    try:
        for index, frame in sampled_frames(metrics):
            matrix = matrices[index]
            if matrix is not None:
                draw_projected_line(frame, matrix, circle, (0,255,255))
                draw_projected_line(frame, matrix, halfway, (0,255,255))
                cardinals = project([[-radius,0],[radius,0],[0,-radius],[0,radius],[0,0]], np.linalg.inv(matrix))
                for x, y in cardinals:
                    if np.isfinite([x,y]).all() and 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                        cv2.circle(frame, (round(x), round(y)), 4, (255,255,0), -1)
            if index == config["reference_output_frame"]:
                for x,y in config["circle_trace_px"]:
                    cv2.circle(frame, (x,y), 3, (255,255,255), -1)
            for row in by_frame[index]:
                color = color_for(row)
                x1,y1,x2,y2 = [round(float(row["det_" + k])) for k in BOX_KEYS]
                role = row["refined_role"]
                tag = "GK" if role == "goalkeeper" else "GK?" if role == "goalkeeper_candidate" else (
                    "R" if role == "referee" else "R?" if role == "referee_candidate" else
                    "T1" if row["refined_team"] == "team_1" else "T2" if row["refined_team"] == "team_2" else "?"
                )
                label = f"#{row['track_id']} {tag}" + (" *" if row["role_uncertain"] or row["team_uncertain"] else "")
                cv2.rectangle(frame, (x1,y1), (x2,y2), color, 2)
                cv2.circle(frame, (round(row["pixel_x"]), round(row["pixel_y"])), 3, color, -1)
                cv2.putText(frame, label, (max(0,x1),max(14,y1-4)), 0, .48, color, 1, cv2.LINE_AA)
            cv2.rectangle(frame, (0,0), (900,70), (22,22,22), -1)
            cv2.putText(frame, f"Frame {index} | {info[index]['status']} | yellow projected landmarks", (10,25), 0, .63, (255,255,255), 1)
            cv2.putText(frame, "Manual circle reference, moving-camera estimate | * uncertain role/team", (10,50), 0, .53, (255,255,255), 1)
            overview = draw_pitch(by_frame[index], index, info[index], config)
            writers[0].write(frame)
            writers[1].write(overview)
            if index == config["reference_output_frame"]:
                cv2.imwrite(str(destination / "overhead.png"), overview)
                cv2.imwrite(str(destination / "calibration_reference.png"), frame)
    finally:
        for writer in writers:
            writer.release()
    for path in paths:
        capture = cv2.VideoCapture(str(path))
        count = 0
        while True:
            ok, _ = capture.read()
            if not ok:
                break
            count += 1
        capture.release()
        if count != metrics["processed_frames"]:
            raise RuntimeError(f"Video output frame count mismatch: {path}")
    return metrics["processed_frames"]


def goalkeeper_comparison(rows):
    keeper_ids = {r["track_id"] for r in rows if r["class"] == "goalkeeper" or r["possible_role"] == "goalkeeper"}
    suspect_rows = [r for r in rows if r["track_id"] in keeper_ids]
    suppressed = [r for r in rows if r["aggregated_team"] in TEAMS and r["refined_team"] == "unknown"
                  and (r["refined_role"] in {"goalkeeper", "goalkeeper_candidate"}
                       or r["role_reason"] == "keeper_history_color_conflict")]
    return {
        "keeper_evidence_ids": sorted(keeper_ids, key=int),
        "detector_goalkeeper_rows": sum(r["class"] == "goalkeeper" for r in rows),
        "detector_goalkeeper_rows_before_outfield": sum(r["class"] == "goalkeeper" and r["aggregated_team"] in TEAMS for r in rows),
        "detector_goalkeeper_rows_after_outfield": sum(r["class"] == "goalkeeper" and r["refined_team"] in TEAMS for r in rows),
        "keeper_evidence_track_rows": len(suspect_rows),
        "keeper_evidence_track_outfield_before": sum(r["aggregated_team"] in TEAMS for r in suspect_rows),
        "keeper_evidence_track_outfield_after": sum(r["refined_team"] in TEAMS for r in suspect_rows),
        "keeper_related_outfield_assignments_suppressed": len(suppressed),
        "refined_roles": dict(Counter(r["refined_role"] for r in rows)),
        "role_reasons": dict(Counter(r["role_reason"] for r in rows)),
        "outfield_team_counts_before": dict(Counter(r["aggregated_team"] for r in rows)),
        "outfield_team_counts_after": dict(Counter(r["refined_team"] for r in rows)),
    }


def run(args, destination):
    start = time.perf_counter()
    metrics, _, _, _, by_frame = load_inputs(args.phase1_dir, args.phase2_dir)
    team_metrics, rows = read_team_cache(args.phase3a_dir, args.phase1_dir, args.phase2_dir,
                                         [row for frame in by_frame for row in frame])
    config = json.loads(args.calibration.read_text())
    role_start = time.perf_counter()
    memory = refine_roles(rows, team_metrics, metrics["output_fps"])
    comparison = goalkeeper_comparison(rows)
    role_seconds = time.perf_counter() - role_start
    calibration_start = time.perf_counter()
    matrices, info, calibration = calibrate(metrics, config, read_csv(args.phase1_dir / "detections.csv"))
    map_positions(rows, metrics, matrices, info, config)
    calibration_seconds = time.perf_counter() - calibration_start
    write_rows(destination / "positions.csv", rows)
    write_rows(destination / "calibration_frames.csv", info)
    (destination / "homographies.json").write_text(json.dumps(
        [matrix.tolist() if matrix is not None else None for matrix in matrices], indent=2) + "\n")
    render_start = time.perf_counter()
    frames = render(metrics, rows, matrices, info, config, destination)
    render_seconds = time.perf_counter() - render_start
    report = {
        "phase3a_metrics_sha256": sha256(args.phase3a_dir / "metrics.json"),
        "phase3a_predictions_sha256": sha256(args.phase3a_dir / "team_predictions.csv"),
        "calibration_config_sha256": sha256(args.calibration),
        "source_sha256": metrics["source_sha256"],
        "pitch_length_m_assumed": config["pitch_length_m"], "pitch_width_m_assumed": config["pitch_width_m"],
        "dimensions_verified": config["dimensions_verified"],
        "coordinate_convention": "center origin, +x to right at reference, +y toward near touchline",
        "processed_frames": frames, "tracked_observations": len(rows),
        "role_memory_sampled_frames": memory, "goalkeeper_comparison": comparison,
        "position_reliability_counts": dict(Counter(r["position_reliability"] for r in rows)),
        "out_of_bounds_count": sum(r["out_of_bounds"] is True for r in rows),
        "extrapolated_count": sum(r["extrapolated_beyond_2x_circle"] is True for r in rows),
        "calibration": calibration,
        "role_refinement_seconds": role_seconds, "calibration_and_mapping_seconds": calibration_seconds,
        "render_and_verify_seconds": render_seconds, "experiment_seconds": time.perf_counter() - start,
    }
    (destination / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-dir", type=Path, default=Path("outputs/phase1-match"))
    parser.add_argument("--phase2-dir", type=Path, default=Path("outputs/phase2-match"))
    parser.add_argument("--phase3a-dir", type=Path, default=Path("outputs/phase3a-match"))
    parser.add_argument("--calibration", type=Path, default=Path("configs/match_sample_calibration.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase3b-match"))
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output already exists: {args.output_dir}")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temp:
        destination = Path(temp) / "result"
        destination.mkdir()
        run(args, destination)
        destination.rename(args.output_dir)
