"""Fit one jersey-color model to cached player tracks and vote chronologically."""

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

from detect_clip import sha256
from track_clip import load_phase1
from tracking_experiments import provenance, read_validated_tracks, sampled_images


TEAMS = ("team_1", "team_2")
COLORS = {"team_1": (245, 155, 45), "team_2": (55, 55, 240), "unknown": (150, 150, 150)}
FEATURE_SCALE = np.array([0.35, 1.0, 1.0], dtype=np.float32)
MIN_CROP_COVERAGE = 0.30
MIN_MARGIN = 0.20
MIN_VOTES = 2
MIN_VOTE_FRACTION = 0.75
BOX_KEYS = ("x1", "y1", "x2", "y2")


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def load_inputs(detection_dir, tracking_dir):
    metrics, detections, _ = load_phase1(detection_dir)
    tracking = json.loads((tracking_dir / "metrics.json").read_text())
    if "provenance" in tracking:
        return load_replay_inputs(detection_dir, tracking_dir, metrics, detections, tracking)
    for name, path in (
        ("phase1_metrics_sha256", detection_dir / "metrics.json"),
        ("phase1_detections_sha256", detection_dir / "detections.csv"),
        ("source_sha256", Path(metrics["source"])),
        ("model_sha256", Path(metrics["model"])),
    ):
        if tracking[name] != sha256(path):
            raise ValueError(f"Tracking provenance mismatch: {name}")
    if (
        tracking["processed_frames"] != metrics["processed_frames"]
        or tracking["verified_frames_per_output_video"] != metrics["processed_frames"]
        or tracking["detection_device"] != metrics["device_actual"]
        or any(metrics[key] != value for key, value in tracking["detection_configuration"].items())
    ):
        raise ValueError("Tracking and detection metadata disagree.")
    original = read_csv(detection_dir / "detections.csv")
    rows = read_csv(tracking_dir / "tracks.csv")
    if len(rows) != tracking["associated_boxes"]:
        raise ValueError("Tracking row count disagrees with metrics.")
    by_frame = [[] for _ in range(metrics["processed_frames"])]
    seen, matched = set(), set()
    for row in rows:
        frame, track, detection_row = (int(row[k]) for k in ("output_frame", "track_id", "detection_row"))
        if (
            not 0 <= frame < len(by_frame) or track <= 0
            or not 1 <= detection_row <= len(original)
            or (frame, track) in seen or detection_row in matched
        ):
            raise ValueError("Invalid or duplicate tracked observation.")
        seen.add((frame, track))
        matched.add(detection_row)
        source = original[detection_row - 1]
        for key in ("output_frame", "source_frame", "timestamp_ms", "class_id", "confidence"):
            if float(row[key]) != float(source[key]):
                raise ValueError(f"Tracked detection row differs from input: {key}")
        if row["class"] != source["class"]:
            raise ValueError("Tracked class differs from original detection.")
        for key in BOX_KEYS:
            if float(row["det_" + key]) != float(source[key]):
                raise ValueError("Tracked detection coordinates differ from input.")
        box = [float(row[key]) for key in BOX_KEYS]
        if not all(math.isfinite(value) for value in box) or box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError("Invalid tracked box.")
        by_frame[frame].append(row)
    if len({row["track_id"] for row in rows}) != tracking["unique_track_ids"]:
        raise ValueError("Tracking ID count disagrees with metrics.")
    return metrics, detection_dir, tracking, detections, by_frame


def load_replay_inputs(detection_dir, tracking_dir, metrics, detections, tracking):
    """Adapt a scored replay window without renumbering source frames or IDs."""
    start, end = tracking["start_frame"], tracking["end_frame_exclusive"]
    tracks_path = tracking_dir / "tracks.csv"
    if (tracking["provenance"] != provenance(detection_dir, metrics)
            or sha256(tracks_path) != tracking["tracks_csv_sha256"]
            or not 0 <= start < end <= metrics["processed_frames"]
            or tracking["processed_frames"] != end - start):
        raise ValueError("Replay provenance or interval mismatch.")
    rows = read_validated_tracks(tracks_path, detections, metrics, tracking)
    by_frame = [[] for _ in detections]
    for row in rows:
        if not start <= row["output_frame"] < end or row["track_id"] <= 0:
            raise ValueError("Track observation outside scored replay window.")
        by_frame[row["output_frame"]].append(row)
    # Keep the recorded retrospective filter flag, even though all rows are used.
    flags = {int(r["detection_row"]): r["retained_by_temporal_filter"] for r in read_csv(tracks_path)}
    for row in rows:
        row["retained_by_temporal_filter"] = flags[row["detection_row"]]
    return {**metrics, "classification_start": start, "classification_end": end}, detection_dir, tracking, detections, by_frame


def sampled_frames(metrics):
    if "classification_start" in metrics:
        yield from sampled_images(metrics, metrics["classification_start"], metrics["classification_end"])
        return
    capture = cv2.VideoCapture(metrics["source"])
    width, height = metrics["output_size"]
    try:
        if not capture.isOpened():
            raise RuntimeError("Cannot open original video.")
        source_size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if source_size != tuple(metrics["source_size"]) or not math.isclose(
            capture.get(cv2.CAP_PROP_FPS), metrics["source_fps"], rel_tol=1e-6
        ):
            raise RuntimeError("Video geometry/FPS differs from detection cache.")
        stride = metrics["sample_stride"]
        for index in range(round(metrics["source_seconds_decoded"] * metrics["source_fps"])):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Source decode stopped at frame {index}.")
            if index % stride:
                continue
            if (frame.shape[1], frame.shape[0]) != (width, height):
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            yield index // stride, frame
    finally:
        capture.release()


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def jersey_feature(frame, row, detections, class_names):
    """Central torso median Lab color, excluding grass and overlapping people."""
    width, height = frame.shape[1], frame.shape[0]
    x1, y1, x2, y2 = (float(row["det_" + key]) for key in BOX_KEYS)
    w, h = x2 - x1, y2 - y1
    result = {"feature": None, "crop": None, "coverage": None, "crop_status": "ok",
              "role_overlap": False, "overlap_fraction": None, "edge_box": False}
    if w < 10 or h < 30:
        result["crop_status"] = "small_box"
        return result
    left, right = max(0, round(x1 + 0.25 * w)), min(width, round(x2 - 0.25 * w))
    top, bottom = max(0, round(y1 + 0.18 * h)), min(height, round(y1 + 0.48 * h))
    crop = frame[top:bottom, left:right]
    if crop.size == 0 or crop.shape[0] * crop.shape[1] < 40:
        result["crop_status"] = "small_crop"
        return result
    result["crop"] = cv2.resize(crop, (80, 60), interpolation=cv2.INTER_NEAREST)
    result["edge_box"] = x1 <= 1 or y1 <= 1 or x2 >= width - 1 or y2 >= height - 1
    overlap = np.zeros(crop.shape[:2], dtype=bool)
    for index, class_id, confidence, box in detections:
        if index == int(row["detection_row"]) or confidence < 0.5:
            continue
        if iou((x1, y1, x2, y2), box) >= 0.65:
            if row["class"] == "player" and class_names[str(class_id)] in {"referee", "goalkeeper"}:
                result["role_overlap"] = True
            continue
        a, b, c, d = box
        a, c = max(left, math.floor(a)), min(right, math.ceil(c))
        b, d = max(top, math.floor(b)), min(bottom, math.ceil(d))
        if a < c and b < d:
            overlap[b - top:d - top, a - left:c - left] = True
    result["overlap_fraction"] = float(overlap.mean())
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # OpenCV hue is 0–179. Grass in this clip is olive/green with appreciable saturation.
    grass = (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 90) & (hsv[:, :, 1] >= 60)
    keep = ~(grass | overlap)
    result["coverage"] = float(keep.mean())
    if keep.sum() < 20 or result["coverage"] < MIN_CROP_COVERAGE:
        result["crop_status"] = "insufficient_clean_pixels"
        return result
    lab = cv2.cvtColor(crop.astype(np.float32) / 255, cv2.COLOR_BGR2LAB)
    result["feature"] = np.median(lab[keep], axis=0).astype(np.float32)
    if result["edge_box"]:
        result["crop_status"] = "edge_box"
    elif result["overlap_fraction"] > 0.35:
        result["crop_status"] = "overlapping_person"
    elif result["role_overlap"]:
        result["crop_status"] = "overlapping_role"
    return result


def extract_observations(metrics, detections, by_frame):
    observations = []
    for frame_index, frame in sampled_frames(metrics):
        rows = by_frame[frame_index]
        if "classification_start" in metrics:
            # Export raw color evidence even for detections the tracker did not associate.
            matched = {row["detection_row"] for row in rows}
            rows = list(rows)
            source_frame = frame_index * metrics["sample_stride"]
            for index, cls, confidence, box in detections[frame_index]:
                if index in matched:
                    continue
                rows.append({"output_frame": frame_index, "source_frame": source_frame,
                             "timestamp_ms": round(source_frame * 1000 / metrics["source_fps"], 3),
                             "track_id": None, "detection_row": index, "class_id": cls,
                             "class": metrics["classes"][str(cls)], "confidence": confidence,
                             **dict(zip(("det_" + k for k in BOX_KEYS), box))})
        for row in rows:
            observations.append({
                **row, **jersey_feature(frame, row, detections[frame_index], metrics["classes"]),
                "fit_sample": False,
            })
    return observations


def fit_team_model(observations):
    """Calibrate once over spaced, role-clean, high quality player observations."""
    roles = defaultdict(Counter)
    for row in observations:
        roles[row["track_id"]][row["class"]] += 1
    selected = []
    last = {}
    for row in observations:
        track = row["track_id"]
        frame = int(row["output_frame"])
        if (
            track is not None and row["class"] == "player" and set(roles[track]) == {"player"}
            and roles[track]["player"] >= 3 and row["crop_status"] == "ok"
            and row["coverage"] >= 0.4 and float(row["confidence"]) >= 0.65
            and frame - last.get(track, -100) >= 8
        ):
            row["fit_sample"] = True
            selected.append(row)
            last[track] = frame
    if len(selected) < 10 or len({r["output_frame"] for r in selected}) < 2:
        raise RuntimeError("Insufficient representative jersey samples for team clustering.")
    array = np.stack([r["feature"] * FEATURE_SCALE for r in selected]).astype(np.float32)
    cv2.setRNGSeed(42)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 0.01)
    compactness, _, centers = cv2.kmeans(array, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    # Stable mapping for the fitted model: lower a* (dark/navy here) is team_1.
    centers = centers[np.argsort(centers[:, 1])]
    separation = float(np.linalg.norm(centers[0] - centers[1]))
    if separation < 12:
        raise RuntimeError("Jersey clusters are insufficiently separated for this baseline.")
    distances = np.linalg.norm(array[:, None] - centers[None, :], axis=2)
    labels = np.argmin(distances, axis=1)
    limits = []
    for label in range(2):
        group = distances[labels == label, label]
        if len(group) < 3:
            raise RuntimeError("A jersey cluster has insufficient representative samples.")
        limits.append(float(min(separation * 0.75, max(12.0, np.quantile(group, 0.95) * 1.5))))
    # Use known-role observations far from both team colors to build conservative
    # role-color references. A misclassified navy player close to a team is ignored.
    refs = {}
    reference_counts = {}
    for role in ("referee", "goalkeeper"):
        samples = []
        for row in observations:
            if row["class"] != role or row["crop_status"] != "ok" or float(row["confidence"]) < 0.75:
                continue
            vector = row["feature"] * FEATURE_SCALE
            if np.min(np.linalg.norm(centers - vector, axis=1)) >= 16:
                samples.append(vector)
        if len(samples) >= 3:
            refs[role] = np.median(samples, axis=0)
            reference_counts[role] = len(samples)
    return centers, limits, selected, labels, separation, compactness, refs, reference_counts


def predict_and_vote(observations, centers, limits, role_refs, conservative=False):
    votes = defaultdict(Counter)
    for row in observations:
        track = row["track_id"]
        history = votes[track] if track is not None else Counter()
        before = vote_majority(history)
        nearest, raw, reason = "unknown", "unknown", row["crop_status"]
        distance, margin, possible_role = None, None, ""
        if row["class"] != "player":
            reason = "detector_role_excluded"
        elif row["feature"] is not None:
            vector = row["feature"] * FEATURE_SCALE
            distances = np.linalg.norm(centers - vector, axis=1)
            order = np.argsort(distances)
            first, second = map(int, order)
            nearest = TEAMS[first]
            distance = float(distances[first])
            margin = float((distances[second] - distances[first]) / max(distances.sum(), 1e-6))
            for role, ref in role_refs.items():
                role_distance = float(np.linalg.norm(vector - ref))
                if role_distance <= 16 and role_distance + 4 < distance:
                    possible_role = role
                    break
            if reason == "ok":
                if possible_role:
                    reason = "possible_special_role"
                elif distance > limits[first]:
                    reason = "color_outlier"
                elif margin < MIN_MARGIN:
                    reason = "ambiguous_color"
                else:
                    raw = nearest
                    reason = "accepted"
        conflict = raw in TEAMS and before in TEAMS and raw != before
        if raw in TEAMS and track is not None:
            history[raw] += 1
        majority = vote_majority(history)
        total = sum(history.values())
        fraction = max(history.values(), default=0) / total if total else None
        aggregate = "unknown"
        if track is None:
            aggregate_reason = "unassociated_detection"
        elif row["class"] != "player" or possible_role or row["role_overlap"]:
            aggregate_reason = "role_uncertain"
        elif conservative and row["crop_status"] == "insufficient_clean_pixels":
            aggregate_reason = "insufficient_current_color_evidence"
        elif total < MIN_VOTES:
            aggregate_reason = "insufficient_votes"
        elif majority == "unknown" or fraction < MIN_VOTE_FRACTION:
            aggregate_reason = "conflicting_votes"
        elif raw in TEAMS and raw != majority:
            aggregate_reason = "current_observation_conflicts"
        else:
            aggregate = majority
            aggregate_reason = "majority" if raw == majority else "historical_vote"
        row.update({
            "nearest_team": nearest, "raw_team": raw, "raw_status": reason,
            "nearest_distance": distance, "distance_margin": margin, "possible_role": possible_role,
            "votes_team_1": history["team_1"], "votes_team_2": history["team_2"],
            "cumulative_majority": majority, "majority_fraction": fraction,
            "aggregated_team": aggregate, "aggregate_status": aggregate_reason,
            "prior_majority_conflict": conflict,
            "mixed_team_votes": bool(history["team_1"] and history["team_2"]),
            "uncertain": raw == "unknown" or aggregate == "unknown" or aggregate_reason == "historical_vote"
                         or bool(history["team_1"] and history["team_2"]) or conflict,
        })


def vote_majority(history):
    a, b = history["team_1"], history["team_2"]
    return TEAMS[0] if a > b else TEAMS[1] if b > a else "unknown"


def write_predictions(path, observations):
    fields = [
        "output_frame", "source_frame", "timestamp_ms", "track_id", "detection_row", "class_id", "class",
        "confidence", *BOX_KEYS, "det_x1", "det_y1", "det_x2", "det_y2", "retained_by_temporal_filter",
        "crop_status", "coverage", "overlap_fraction", "role_overlap", "edge_box", "fit_sample",
        "lab_l", "lab_a", "lab_b", "nearest_team", "nearest_distance", "distance_margin", "raw_team",
        "raw_status", "possible_role", "votes_team_1", "votes_team_2", "cumulative_majority",
        "majority_fraction", "aggregated_team", "aggregate_status", "prior_majority_conflict",
        "mixed_team_votes", "uncertain",
    ]
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in observations:
            feature = row["feature"]
            colors = dict(zip(("lab_l", "lab_a", "lab_b"), map(float, feature))) if feature is not None else {}
            writer.writerow({**row, **colors})


def draw_label(frame, row):
    track = int(row["track_id"])
    team = row["aggregated_team"]
    color = COLORS[team]
    if row["class"] != "player":
        label = f"#{track} {row['class']}?"
        color = (40, 220, 240) if row["class"] == "referee" else (220, 75, 210)
    elif row["possible_role"]:
        label = f"#{track} {row['possible_role']}?"
        color = (40, 220, 240) if row["possible_role"] == "referee" else (220, 75, 210)
    else:
        label = f"#{track} {'T1' if team == 'team_1' else 'T2' if team == 'team_2' else '?'}"
        if row["uncertain"]:
            label += " *"
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (round(float(row[key])) for key in BOX_KEYS)
    x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
    y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
    lx, ly = min(x1, max(0, width - tw - 5)), max(th + 4, y1 - 3)
    cv2.rectangle(frame, (lx, ly - th - 4), (lx + tw + 4, ly + base), color, -1)
    cv2.putText(frame, label, (lx + 2, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)


def render_video(path, metrics, observations):
    by_frame = defaultdict(list)
    for row in observations:
        by_frame[int(row["output_frame"])].append(row)
    size = tuple(metrics["output_size"])
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), metrics["output_fps"], size)
    if not writer.isOpened():
        raise RuntimeError("Could not create annotated video.")
    try:
        for index, frame in sampled_frames(metrics):
            for row in by_frame[index]:
                draw_label(frame, row)
            writer.write(frame)
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(path))
    count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != size:
                raise RuntimeError("Annotated frame has incorrect dimensions.")
            count += 1
    finally:
        cap.release()
    expected = metrics.get("classification_end", metrics["processed_frames"]) - metrics.get("classification_start", 0)
    if count != expected:
        raise RuntimeError("Annotated video frame count mismatch.")
    return count


def visualize(destination, selected, labels, centers, observations, role_refs):
    # Representative raw torso crops across the sampled clip for each fitted team.
    canvas = np.full((420, 960, 3), 248, np.uint8)
    for cluster, team in enumerate(TEAMS):
        group = [row for row, label in zip(selected, labels) if label == cluster]
        chosen = [group[i] for i in np.linspace(0, len(group) - 1, min(20, len(group)), dtype=int)]
        top = cluster * 200
        cv2.putText(canvas, f"{team} | {len(group)} fit samples (subset shown)", (12, top + 23),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, COLORS[team], 2, cv2.LINE_AA)
        for i, row in enumerate(chosen):
            y, x = divmod(i, 10)
            left, upper = 12 + x * 94, top + 32 + y * 82
            canvas[upper:upper + 60, left:left + 80] = row["crop"]
            cv2.putText(canvas, f"f{row['output_frame']} #{row['track_id']}", (left, upper + 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (45, 45, 45), 1, cv2.LINE_AA)
    cv2.imwrite(str(destination / "jersey_samples.png"), canvas)

    # Plot a*/b* projection (K-means also uses weighted lightness).
    canvas = np.full((640, 820, 3), 249, np.uint8)
    vectors = [row["feature"] for row in observations if row["class"] == "player" and row["feature"] is not None]
    reference_ab = [center[1:] for center in centers] + [ref[1:] for ref in role_refs.values()]
    points = np.array([v[1:] for v in vectors] + reference_ab)
    low, high = points.min(axis=0) - 5, points.max(axis=0) + 5
    def point(ab):
        x, y = (np.asarray(ab) - low) / (high - low)
        return round(65 + x * 700), round(565 - y * 480)
    cv2.rectangle(canvas, (65, 85), (765, 565), (170, 170, 170), 1)
    for row in observations:
        if row["class"] == "player" and row["feature"] is not None:
            cv2.circle(canvas, point(row["feature"][1:]), 2, COLORS[row["raw_team"]], -1)
    for team, center in zip(TEAMS, centers):
        xy = point(center[1:])
        cv2.circle(canvas, xy, 10, COLORS[team], 2)
        cv2.putText(canvas, team, (xy[0] + 12, xy[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 30, 30), 1, cv2.LINE_AA)
    for role, ref in role_refs.items():
        xy = point(ref[1:])
        cv2.drawMarker(canvas, xy, (50, 50, 50), cv2.MARKER_TILTED_CROSS, 14, 2)
        cv2.putText(canvas, role, (xy[0] + 8, xy[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1)
    cv2.putText(canvas, "Jersey color features: Lab a* vs b*", (24, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.73, (40, 40, 40), 2)
    cv2.putText(canvas, "Dots = raw predictions | circles = centers | crosses = role references", (24, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (60, 60, 60), 1)
    cv2.putText(canvas, f"a* {low[0]:.0f} ... {high[0]:.0f} (green to red)", (270, 605), 0, 0.52, (60, 60, 60), 1)
    cv2.putText(canvas, f"b* {low[1]:.0f} ... {high[1]:.0f} (blue to yellow)", (65, 78), 0, 0.45, (60, 60, 60), 1)
    cv2.imwrite(str(destination / "cluster_features.png"), canvas)


def evaluate(observations):
    players = [row for row in observations if row["class"] == "player"]
    both = [row for row in players if row["raw_team"] in TEAMS and row["aggregated_team"] in TEAMS]
    majority_pairs = [row for row in players if row["raw_team"] in TEAMS and row["cumulative_majority"] in TEAMS]
    by_track = defaultdict(list)
    for row in players:
        by_track[row["track_id"]].append(row)
    changes = {}
    for key in ("raw_team", "aggregated_team"):
        switches = pairs = ids = 0
        for rows in by_track.values():
            # Compare successive accepted observations; gaps or abstentions may intervene.
            teams = [row[key] for row in rows if row[key] in TEAMS]
            track_changes = sum(a != b for a, b in zip(teams, teams[1:]))
            switches += track_changes
            pairs += max(0, len(teams) - 1)
            ids += bool(track_changes)
        changes[key] = {"comparison_pairs": pairs, "team_changes": switches, "ids_with_changes": ids}
    return {
        "tracked_rows": len(observations),
        "player_rows": len(players),
        "excluded_role_rows": len(observations) - len(players),
        "player_track_ids": len(by_track),
        "raw_counts": dict(Counter(row["raw_team"] for row in players)),
        "aggregated_counts": dict(Counter(row["aggregated_team"] for row in players)),
        "raw_assignment_rate": sum(row["raw_team"] in TEAMS for row in players) / len(players) if players else None,
        "aggregated_assignment_rate": sum(row["aggregated_team"] in TEAMS for row in players) / len(players) if players else None,
        "raw_status_counts": dict(Counter(row["raw_status"] for row in players)),
        "aggregate_status_counts": dict(Counter(row["aggregate_status"] for row in players)),
        "uncertain_player_rows": sum(row["uncertain"] for row in players),
        "raw_and_aggregate_assigned_rows": len(both),
        "raw_and_aggregate_agreements": sum(row["raw_team"] == row["aggregated_team"] for row in both),
        "raw_and_cumulative_majority_assigned_rows": len(majority_pairs),
        "raw_and_cumulative_majority_agreements": sum(
            row["raw_team"] == row["cumulative_majority"] for row in majority_pairs
        ),
        "prior_majority_conflict_rows": sum(row["prior_majority_conflict"] for row in players),
        "ids_with_mixed_votes": sum(any(row["mixed_team_votes"] for row in rows) for rows in by_track.values()),
        "successive_accepted_team_changes": changes,
    }


def run(detection_dir, tracking_dir, destination):
    start = time.perf_counter()
    metrics, _, tracking, detections, by_frame = load_inputs(detection_dir, tracking_dir)
    mark = time.perf_counter()
    observations = extract_observations(metrics, detections, by_frame)
    extract = time.perf_counter() - mark
    tracked = [row for row in observations if row["track_id"] is not None]
    if len(tracked) != tracking["associated_boxes"]:
        raise RuntimeError("Not all track observations were extracted.")
    mark = time.perf_counter()
    centers, limits, selected, labels, separation, compactness, refs, ref_counts = fit_team_model(observations)
    replay = "classification_start" in metrics
    predict_and_vote(observations, centers, limits, refs, conservative=replay)
    classify = time.perf_counter() - mark
    write_predictions(destination / "team_predictions.csv", tracked)
    if replay:
        write_predictions(destination / "detection_team_predictions.csv", observations)
        expected = sum(len(frame) for frame in detections[metrics["classification_start"]:metrics["classification_end"]])
        if len(observations) != expected:
            raise RuntimeError("Human detection classification count differs from source cache.")
    visualize(destination, selected, labels, centers, observations, refs)
    mark = time.perf_counter()
    frames = render_video(destination / "annotated.mp4", metrics, tracked)
    render = time.perf_counter() - mark
    report = {
        "phase1_run": str(detection_dir), "phase2_run": str(tracking_dir),
        "phase1_metrics_sha256": sha256(detection_dir / "metrics.json"),
        "phase1_detections_sha256": sha256(detection_dir / "detections.csv"),
        "phase2_metrics_sha256": sha256(tracking_dir / "metrics.json"),
        "phase2_tracks_sha256": sha256(tracking_dir / "tracks.csv"),
        "source_sha256": metrics["source_sha256"], "model_sha256": metrics["model_sha256"],
        "device": "cpu", "opencv": cv2.__version__, "numpy": np.__version__,
        "processed_frames": frames, "output_fps": metrics["output_fps"], "output_size": metrics["output_size"],
        "fit_samples": len(selected), "fit_frames": len({r["output_frame"] for r in selected}),
        "fit_track_ids": len({r["track_id"] for r in selected}),
        "fit_counts": dict(Counter(TEAMS[i] for i in labels)),
        "centroids_lab": {team: (center / FEATURE_SCALE).tolist() for team, center in zip(TEAMS, centers)},
        "feature_scale": FEATURE_SCALE.tolist(), "centroid_separation": separation, "kmeans_compactness": compactness,
        "distance_limits": dict(zip(TEAMS, limits)), "minimum_margin": MIN_MARGIN,
        "role_reference_lab": {key: (vec / FEATURE_SCALE).tolist() for key, vec in refs.items()},
        "role_reference_counts": ref_counts,
        "minimum_votes": MIN_VOTES, "minimum_vote_fraction": MIN_VOTE_FRACTION,
        "extraction_seconds": extract, "fit_and_vote_seconds": classify,
        "render_and_verify_seconds": render, "experiment_seconds": time.perf_counter() - start,
        **evaluate(tracked),
    }
    if replay:
        players = [row for row in observations if row["class"] == "player"]
        raw_counts = Counter(row["raw_team"] for row in players)
        report.update(start_frame=metrics["classification_start"], end_frame_exclusive=metrics["classification_end"],
                      all_human_detection_rows=len(observations), unassociated_rows=len(observations)-len(tracked),
                      all_player_detection_rows=len(players), all_player_raw_counts=dict(raw_counts),
                      all_player_raw_assignment_rate=sum(raw_counts[t] for t in TEAMS)/len(players) if players else None,
                      detector_role_counts=dict(Counter(row["class"] for row in observations)),
                      possible_role_counts=dict(Counter(row["possible_role"] for row in observations if row["possible_role"])),
                      conservative_current_color_gate=True)
    (destination / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-dir", type=Path, default=Path("outputs/phase1-match"))
    parser.add_argument("--phase2-dir", type=Path, default=Path("outputs/phase2-match"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase3a-match"))
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output already exists: {args.output_dir}")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temp:
        destination = Path(temp) / "result"
        destination.mkdir()
        run(args.phase1_dir, args.phase2_dir, destination)
        destination.rename(args.output_dir)
