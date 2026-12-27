"""Model-independent diagnostics. Read estimates only after both methods freeze decisions."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from map_pitch import project
from pitch_pilot import FRAMES, SIZE, SOURCE, require, sha256
from pitch_report import summary

DENSE = Path("outputs/pnl-pilot-25s/A")
AUDIT = Path("outputs/pitch-audit-25s")
READINGS = AUDIT/"markings.json"
READINGS_SHA = "66f725855331ddc109a1cd93422402872dc50b9475ae4cbaae817ed5883ac63e"
# Coarse scene windows from original footage, independent of calibration decisions.
WINDOWS = [("opening_midfield", 1339, 1373), ("right_partial", 1373, 1420),
           ("midfield_pan", 1420, 1478), ("left_end", 1478, 1552),
           ("return_pan", 1552, 1586), ("right_end", 1586, 1618)]


def read(path):
    return json.loads(path.read_text())


def load(directory):
    config = read(directory/"calibration.json")
    metrics = read(directory/"metrics.json")
    require(config["source_sha256"] == SOURCE and config["image_size"] == list(SIZE)
            and config["sampling_stride"] == 3 and config["pitch_length_m"] == 105
            and config["pitch_width_m"] == 68 and
            sha256(directory/"calibration.json") == metrics["calibration_config_sha256"],
            "Mismatched calibration config")
    with (directory/"calibration_frames.csv").open() as f:
        rows = list(csv.DictReader(f))
    matrices = read(directory/"homographies.json")
    require(len(rows) == len(matrices) == len(FRAMES), "Missing pilot frames")
    result = {}
    for i, row, matrix in zip(FRAMES, rows, matrices):
        require(int(row["output_frame"]) == i and int(row["source_frame"]) == 3*i
                and abs(float(row["timestamp_ms"])-i*1000/11.158771210496434) < .001
                and row["valid"] == str(matrix is not None), "Frame / calibration mismatch")
        if matrix is not None:
            matrix = np.asarray(matrix, float)
            require(matrix.shape == (3, 3) and np.isfinite(matrix).all()
                    and np.linalg.matrix_rank(matrix) == 3, "Invalid matrix")
        result[i] = row, matrix
    return result


def marking(name):
    if name == "halfway":
        return np.array([[0, -34], [0, 34]])
    if name in ("far_cross", "near_cross"):
        return np.array([[0, -9.15 if name == "far_cross" else 9.15]])
    if name == "circle":
        t = np.linspace(0, np.pi*2, 721)
        return 9.15*np.column_stack((np.cos(t), np.sin(t)))
    side, feature = name.split("_", 1)
    sign = {"left": -1, "right": 1}[side]
    if feature == "arc":
        limit = np.arccos(5.5/9.15)
        t = np.linspace(-limit, limit, 241)
        return np.column_stack((sign*(41.5-9.15*np.cos(t)), 9.15*np.sin(t)))
    if feature == "box":
        return np.array([[sign*36, 20.16]])
    return np.array([[sign*52.5, {"far_post": -3.66, "near_post": 3.66}[feature]]])


def distances(points, curve):
    if len(curve) == 1:
        return np.linalg.norm(points-curve[0], axis=1)
    d = np.diff(curve, axis=0)
    delta = points[:, None, :]-curve[:-1]
    fraction = np.clip(np.sum(delta*d, axis=2)/np.maximum(np.sum(d*d, axis=1), 1e-15), 0, 1)
    return np.min(np.linalg.norm(delta-fraction[:, :, None]*d, axis=2), axis=1)


def check_markings(h, labels):
    """Distances to the *named* painted feature, never to the nearest arbitrary white pixel."""
    inv = np.linalg.inv(h)
    errors = {}
    for name, coords in labels.items():
        pixels = (np.array(coords, float)+[0, 150])*2
        curve = marking(name)
        path = project(curve, inv)
        if not np.isfinite(path).all() or (curve @ inv[2, :2]+inv[2, 2] <= 0).any():
            errors[name] = {"reason": "behind_camera"}
            continue
        error = distances(pixels, path)
        errors[name] = {"px": error.tolist(), "within_10px": int((error <= 10).sum())}
    return errors


def diagnostics(data, scope=FRAMES):
    valid = [i for i in scope if data[i][1] is not None]
    stats = dict(frames=len(scope), accepted=len(valid),
                 coverage_pct=100*len(valid)/len(scope) if scope else None,
                 rejection_counts=Counter(data[i][0]["reason"] for i in scope if data[i][1] is None))
    for key in ("reprojection_px", "paint_median_px", "flow_delta_m"):
        stats[key] = summary(float(data[i][0][key]) for i in valid if data[i][0].get(key))
    if not READINGS.exists():
        return dict(stats, marking_checks="private readings missing")
    require(sha256(READINGS) == READINGS_SHA, "Changed marking readings")
    labels = read(READINGS)
    stats["review_frames"] = sum(str(i) in labels for i in scope)
    checks = {str(i): check_markings(data[i][1], labels[str(i)]) for i in valid if str(i) in labels}
    errors = defaultdict(list)
    for observations in checks.values():
        for name, measurement in observations.items():
            if "px" not in measurement:
                continue
            group = ("halfway_intersections" if name.endswith("_cross") else name
                     if name in ("circle", "halfway") else "penalty_area")
            errors[group].extend(measurement["px"])
            errors["all"].extend(measurement["px"])
    stats["readings_px"] = {k: dict(summary(v), within_10px=sum(d <= 10 for d in v))
                            for k, v in errors.items()}
    stats["review_frames_accepted"] = len(checks)
    stats["by_frame"] = checks
    return stats


def player_checks(directory, frames):
    """Measure on a common denominator. Track displacement includes true player motion."""
    scope = set(frames)
    players, steps = {}, []
    with (directory/"positions.csv").open() as f:
        for r in csv.DictReader(f):
            i, track = int(r["output_frame"]), int(r["track_id"])
            if i not in scope or r["class"] not in ("player", "goalkeeper"):
                continue
            require((i, track) not in players, "Duplicate track within a frame")
            xy = None if not r["pitch_x_m"] else np.array([float(r["pitch_x_m"]), float(r["pitch_y_m"])])
            players[i, track] = (xy, r["out_of_bounds"] == "True", r["clipped_foot_or_side"] == "True")
    for (i, track), (xy, outside, clipped) in players.items():
        previous = players.get((i-1, track))
        if (xy is not None and not outside and not clipped and previous is not None
                and previous[0] is not None and not any(previous[1:])):
            steps.append(np.linalg.norm(xy-previous[0]))
    return dict(rows=len(players), mapped=sum(p[0] is not None for p in players.values()),
                outside=sum(p[1] for p in players.values()), consecutive_step_m=summary(steps))


def comparison(other=None):
    runs = {"PnLCalib": load(DENSE)}
    if other:
        runs["Roboflow"] = load(other)
    common = [i for i in FRAMES if all(run[i][1] is not None for run in runs.values())]
    out = {}
    for name, data in runs.items():
        report = diagnostics(data)
        directory = DENSE if name == "PnLCalib" else other
        report["players"] = player_checks(directory, FRAMES)
        report["windows"] = {label: diagnostics(data, range(start, end))
                             for label, start, end in WINDOWS}
        if other:
            report["both_accepted"] = diagnostics(data, common)
            report["both_accepted"]["players"] = player_checks(directory, common)
            # Restrict temporal agreement to pairs where both have adjacent valid frames.
            report["both_adjacent_delta_m"] = summary(float(data[i][0]["flow_delta_m"])
                for i in common if i-1 in common and data[i][0].get("flow_delta_m"))
        out[name] = report
    return out
