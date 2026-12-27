"""Import completed soccer experiment caches into a versioned SQLite database."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import statistics
import time

from cache_validation import validate_detection_metadata

SCHEMA = Path(__file__).resolve().parents[1] / "sql/schema.sql"
BOX = ("x1", "y1", "x2", "y2")
TRACK_KEY = ("output_frame", "track_id")
TEAM_LABELS = {"team_1", "team_2"}
TABLES = (
    "matches", "teams", "clips", "detection_runs", "frames", "detection_classes",
    "detections", "tracking_runs", "tracks", "track_observations",
    "classification_runs", "team_clusters", "team_observations", "mapping_runs",
    "calibration_frames", "positions",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def load_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                f"Missing or duplicate columns in {path}")
        rows = list(reader)
        require(all(None not in row and None not in row.values() for row in rows),
                f"Inconsistent CSV row width in {path}")
        return rows


def real(value):
    number = float(value)
    require(math.isfinite(number), f"Non-finite numeric value: {value}")
    return number


def flag(value):
    require(value in ("True", "False"), f"Invalid boolean: {value}")
    return int(value == "True")


def nullable(convert, value):
    return None if value == "" else convert(value)


def team(value):
    require(value in TEAM_LABELS or value == "unknown", f"Invalid team label: {value}")
    return None if value == "unknown" else value


def typed_fields(row, groups):
    return {key: convert(row[key]) for convert, keys in groups for key in keys.split()}


def checked_index(rows, keys):
    indexed = {tuple(row[key] for key in keys): row for row in rows}
    require(len(indexed) == len(rows), f"Duplicate cache key: {keys}")
    return indexed


def same_parent(child_rows, parent_rows, keys):
    """Check all inherited CSV fields against their originating stage."""
    child = checked_index(child_rows, keys)
    parent = checked_index(parent_rows, keys)
    require(child.keys() == parent.keys(), f"Observation keys differ: {keys}")
    for key, row in child.items():
        require(all(row[field] == value for field, value in parent[key].items()),
                f"Source fields differ at observation {key}")


def artifacts(directory, *names):
    return {name: digest(directory / name) for name in ("metrics.json", *names)}


def run_id(stage, parent, hashes):
    return hashlib.sha256(encode([stage, parent, hashes]).encode()).hexdigest()


def metadata_row(identifier, hashes, metrics):
    return {"run_id": identifier, "artifact_hashes": encode(hashes), "metrics_json": encode(metrics)}


def validate_hashes(metrics, expected):
    for key, value in expected.items():
        require(metrics[key] == value, f"Cache provenance mismatch: {key}")


def connect(path):
    db = sqlite3.connect(path, timeout=30)
    try:
        db.execute("PRAGMA foreign_keys = ON")
        require(db.execute("PRAGMA foreign_keys").fetchone()[0] == 1, "Foreign keys unavailable")
        db.execute("BEGIN IMMEDIATE")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            require(not db.execute("SELECT 1 FROM sqlite_master WHERE type='table'").fetchone(),
                    "Refusing to initialize an existing unversioned database")
            statement = ""
            for line in SCHEMA.read_text().splitlines(keepends=True):
                statement += line
                if sqlite3.complete_statement(statement):
                    db.execute(statement)
                    statement = ""
            require(not statement.strip(), "Incomplete schema SQL")
        else:
            require(version in (1, 2), f"Unsupported schema version {version}")
        db.commit()
    except BaseException:
        db.close()
        raise
    return db


def store(db, table, rows, scope):
    """Insert a new immutable scope, or verify every stored value on a repeat."""
    where = " AND ".join(f"{key} = ?" for key in scope)
    params = tuple(scope.values())
    if not rows:
        require(db.execute(f"SELECT COUNT(*) FROM {table} WHERE {where}", params).fetchone()[0] == 0,
                f"Unexpected existing rows in {table}")
        return
    columns = tuple(rows[0])
    require(all(tuple(row) == columns for row in rows), f"Inconsistent fields for {table}")
    values = [tuple(row.values()) for row in rows]
    select = f"SELECT {', '.join(columns)} FROM {table} WHERE {where}"
    existing = db.execute(select, params).fetchall()
    if not existing:
        marks = ", ".join("?" for _ in columns)
        db.executemany(f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({marks})", values)
        existing = db.execute(select, params).fetchall()
    require(len(existing) == len(values) and set(existing) == set(values),
            f"Stored {table} differs from source rows")


def one(db, table, row, scope):
    store(db, table, [row], scope)


def get_clip(db, match_id, metrics):
    source_hash = metrics["source_sha256"]
    # Source assets need not be present for an offline import. Existing local
    # assets are checked against the producer's recorded hashes.
    for key in ("source", "model"):
        path = Path(metrics[key])
        if path.exists():
            require(digest(path) == metrics[f"{key}_sha256"], f"Original {key} hash mismatch")
    db.execute("INSERT INTO matches(match_id,label) VALUES (?,?) ON CONFLICT DO NOTHING", (match_id, match_id))
    for slot in (1, 2):
        db.execute("INSERT INTO teams(match_id,slot) VALUES (?,?) ON CONFLICT DO NOTHING", (match_id, slot))
    existing = db.execute("SELECT clip_id,match_id,source_fps,source_width,source_height FROM clips WHERE source_sha256=?",
                          (source_hash,)).fetchone()
    details = (match_id, metrics["source_fps"], *metrics["source_size"])
    if existing:
        require(existing[1:] == details, "Source hash already belongs to a different match or geometry")
        return existing[0]
    return db.execute(
        "INSERT INTO clips(match_id,source_sha256,source_path,source_fps,source_width,source_height) VALUES (?,?,?,?,?,?)",
        (match_id, source_hash, metrics["source"], *details[1:])).lastrowid


def import_detections(db, match_id, directory):
    hashes = artifacts(directory, "detections.csv")
    metrics = load_json(directory / "metrics.json")
    validate_detection_metadata(metrics)
    clip = get_clip(db, match_id, metrics)
    identifier = run_id("detection", metrics["source_sha256"], hashes)
    scope = {"detection_run_id": identifier}
    width, height = metrics["output_size"]
    count, stride, fps = metrics["processed_frames"], metrics["sample_stride"], metrics["source_fps"]
    one(db, "detection_runs", {
        **metadata_row(identifier, hashes, metrics), "clip_id": clip,
        "output_width": width, "output_height": height, "sample_stride": stride,
        "sampled_fps": metrics["output_fps"], "frame_count": count,
        "decoded_seconds": metrics["source_seconds_decoded"], "model_sha256": metrics["model_sha256"],
        "device": metrics["device_actual"],
    }, {"run_id": identifier})
    timestamps = [round(i * stride * 1000 / fps, 3) for i in range(count)]
    rows = read_csv(directory / "detections.csv")
    converted = []
    for index, row in enumerate(rows, 1):
        frame, cls = int(row["output_frame"]), int(row["class_id"])
        confidence = real(row["confidence"])
        box = [real(row[k]) for k in BOX]
        require(0 <= frame < count and int(row["source_frame"]) == frame * stride
                and abs(real(row["timestamp_ms"]) - frame * stride * 1000 / fps) <= .001
                and metrics["classes"][str(cls)] == row["class"]
                and metrics["confidence_threshold"] <= confidence <= 1
                and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height,
                f"Invalid detection row {index}")
        timestamps[frame] = real(row["timestamp_ms"])
        converted.append({**scope, "detection_row": index, "frame_index": frame,
                          "class_id": cls, "confidence": confidence, **dict(zip(BOX, box))})
    require(all(real(row["timestamp_ms"]) == timestamps[int(row["output_frame"])] for row in rows),
            "Inconsistent timestamps within a frame")
    counts = Counter(row["class"] for row in rows)
    require(counts == Counter({k: v["count"] for k, v in metrics["detections_per_class"].items()}),
            "Detection class counts differ from metrics")
    store(db, "frames", [{**scope, "frame_index": i, "source_frame": i * stride,
                           "timestamp_ms": stamp} for i, stamp in enumerate(timestamps)], scope)
    store(db, "detection_classes", [{**scope, "class_id": int(k), "class_name": v}
                                    for k, v in metrics["classes"].items()], scope)
    store(db, "detections", converted, scope)
    return identifier, hashes, metrics, rows


def import_tracking(db, directory, detection):
    parent, previous_hashes, dm, detections = detection
    hashes = artifacts(directory, "tracks.csv", "track_summary.csv")
    metrics = load_json(directory / "metrics.json")
    replay = "provenance" in metrics
    common = {"phase1_metrics_sha256": previous_hashes["metrics.json"],
              "phase1_detections_sha256": previous_hashes["detections.csv"],
              "source_sha256": dm["source_sha256"]}
    if replay:
        validate_hashes(metrics["provenance"], {**common, **{k: dm[k] for k in
                                                          ("output_size", "output_fps", "sample_stride")}})
        start, end = metrics["start_frame"], metrics["end_frame_exclusive"]
        require(0 <= start < end <= dm["processed_frames"] and end-start == metrics["processed_frames"]
                and metrics["tracks_csv_sha256"] == hashes["tracks.csv"], "Invalid replay scope or tracks")
        counts_by_class = {dm["classes"][k]: v for k, v in metrics["associated_boxes_by_class_id"].items()}
        minimum = 3  # frozen tracking_experiments.py summary contract
    else:
        validate_hashes(metrics, {**common, "model_sha256": dm["model_sha256"],
                                 "detection_device": dm["device_actual"]})
        start, end = 0, dm["processed_frames"]
        require(metrics["processed_frames"] == metrics["verified_frames_per_output_video"] == end
                and all(dm[k] == v for k, v in metrics["detection_configuration"].items()),
                "Tracking sampling configuration mismatch")
        counts_by_class = metrics["tracked_boxes_by_class"]
        minimum = metrics["temporal_filter"]["minimum_observations"]
    identifier = run_id("tracking", parent, hashes)
    scope = {"tracking_run_id": identifier}
    one(db, "tracking_runs", {**metadata_row(identifier, hashes, metrics), "detection_run_id": parent},
        {"run_id": identifier})
    rows = read_csv(directory / "tracks.csv")
    checked_index(rows, TRACK_KEY)
    checked_index(rows, ("detection_row",))
    groups = defaultdict(list)
    converted = []
    for row in rows:
        index = int(row["detection_row"])
        require(1 <= index <= len(detections), "Tracking detection row outside cache")
        require(start <= int(row["output_frame"]) < end, "Track outside run")
        original = detections[index - 1]
        require(all(real(row[k]) == real(original[k]) for k in
                    ("output_frame", "source_frame", "timestamp_ms", "class_id", "confidence"))
                and row["class"] == original["class"] and row["class"] in {"player", "goalkeeper", "referee"}
                and all(real(row["det_" + k]) == real(original[k]) for k in BOX),
                "Tracking row differs from its matched detection")
        track = int(row["track_id"])
        groups[track].append(row)
        converted.append({**scope, "track_id": track, "frame_index": int(row["output_frame"]),
                          "detection_run_id": parent, "detection_row": index,
                          **{k: real(row[k]) for k in BOX}})
    require(len(rows) == metrics["associated_boxes"] and len(groups) == metrics["unique_track_ids"]
            and Counter(r["class"] for r in rows) == Counter(counts_by_class),
            "Tracking counts differ from metrics")
    summaries = checked_index(read_csv(directory / "track_summary.csv"), ("track_id",))
    require(len(summaries) == len(groups), "Track summary count mismatch")
    track_records = []
    for track, observations in groups.items():
        summary = summaries[(str(track),)]
        frames = sorted(int(r["output_frame"]) for r in observations)
        gaps = [b - a - 1 for a, b in zip(frames, frames[1:]) if b - a > 1]
        retained = flag(summary["retained_by_temporal_filter"])
        centers_x = [(real(r["x1"]) + real(r["x2"])) / 2 for r in observations]
        centers_y = [(real(r["y1"]) + real(r["y2"])) / 2 for r in observations]
        require(all(flag(r["retained_by_temporal_filter"]) == retained for r in observations)
                and retained == int(len(frames) >= minimum)
                and len(frames) == int(summary["observations"])
                and (frames[0], frames[-1]) == (int(summary["first_frame"]), int(summary["last_frame"]))
                and len(gaps) == int(summary["gap_count"])
                and sum(gaps) == int(summary["missing_frames_within_span"])
                and max(gaps, default=0) == int(summary["longest_gap"])
                and Counter(r["class"] for r in observations) == Counter(json.loads(summary["class_counts"]))
                and math.isclose(real(summary["span_seconds"]), (frames[-1]-frames[0]+1)/dm["output_fps"])
                and math.isclose(real(summary["observed_seconds"]), len(frames)/dm["output_fps"])
                and math.isclose(real(summary["mean_confidence"]), statistics.fmean(real(r["confidence"]) for r in observations))
                and math.isclose(real(summary["center_span_px"]), math.hypot(max(centers_x)-min(centers_x), max(centers_y)-min(centers_y)))
                and math.isclose(real(summary["median_box_height_px"]), statistics.median(real(r["y2"])-real(r["y1"]) for r in observations)),
                f"Track summary mismatch for ID {track}")
        track_records.append({**scope, "track_id": track, "retained_by_temporal_filter": retained})
    store(db, "tracks", track_records, scope)
    store(db, "track_observations", converted, scope)
    return identifier, hashes, metrics, rows


def optional_real(value):
    return nullable(real, value)


def optional_int(value):
    return nullable(int, value)


def optional_flag(value):
    return nullable(flag, value)


def optional_text(value):
    return value or None


def same_window(metrics, parent):
    return (metrics["processed_frames"] == parent["processed_frames"]
            and all(metrics.get(k, default) == parent.get(k, default)
                    for k, default in (("start_frame", 0), ("end_frame_exclusive", parent["processed_frames"]))))


def import_classification(db, directory, detection, tracking, match_id, slots):
    parent, previous_hashes, _, tracks = tracking
    _, dh, dm, _ = detection
    hashes = artifacts(directory, "team_predictions.csv")
    metrics = load_json(directory / "metrics.json")
    validate_hashes(metrics, {"phase1_metrics_sha256": dh["metrics.json"],
                             "phase1_detections_sha256": dh["detections.csv"],
                             "phase2_metrics_sha256": previous_hashes["metrics.json"],
                             "phase2_tracks_sha256": previous_hashes["tracks.csv"],
                             "source_sha256": dm["source_sha256"], "model_sha256": dm["model_sha256"]})
    require(same_window(metrics, tracking[2])
            and metrics["output_size"] == dm["output_size"]
            and math.isclose(metrics["output_fps"], dm["output_fps"]), "Classification geometry mismatch")
    identifier = run_id("classification", parent, hashes)
    scope = {"classification_run_id": identifier}
    one(db, "classification_runs", {**metadata_row(identifier, hashes, metrics), "tracking_run_id": parent},
        {"run_id": identifier})
    require(set(metrics["centroids_lab"]) == TEAM_LABELS, "Expected two run-local cluster labels")
    clusters = []
    for label, center in metrics["centroids_lab"].items():
        slot = slots.get(label)
        if slot is not None:
            team_id = db.execute("SELECT team_id FROM teams WHERE match_id=? AND slot=?", (match_id, slot)).fetchone()
        else:
            team_id = db.execute("SELECT team_id FROM team_clusters WHERE classification_run_id=? AND cluster_label=?",
                                 (identifier, label)).fetchone()
        clusters.append({**scope, "cluster_label": label, "team_id": team_id[0] if team_id else None,
                         **dict(zip(("lab_l", "lab_a", "lab_b"), map(real, center), strict=True))})
    store(db, "team_clusters", clusters, scope)
    rows = read_csv(directory / "team_predictions.csv")
    same_parent(rows, tracks, TRACK_KEY)
    require(len(rows) == metrics["tracked_rows"], "Classification row count mismatch")
    players = [r for r in rows if r["class"] == "player"]
    require(len(players) == metrics["player_rows"]
            and Counter(r["raw_team"] for r in players) == Counter(metrics["raw_counts"])
            and Counter(r["aggregated_team"] for r in players) == Counter(metrics["aggregated_counts"]),
            "Classification label counts differ from metrics")
    converted = [{**scope, "tracking_run_id": parent, "track_id": int(row["track_id"]),
                  "frame_index": int(row["output_frame"]),
                  **typed_fields(row, (
                      (str, "crop_status raw_status aggregate_status"),
                      (optional_real, "coverage overlap_fraction lab_l lab_a lab_b nearest_distance distance_margin majority_fraction"),
                      (flag, "role_overlap edge_box fit_sample prior_majority_conflict mixed_team_votes uncertain"),
                      (team, "nearest_team raw_team cumulative_majority aggregated_team"),
                      (optional_text, "possible_role"),
                      (int, "votes_team_1 votes_team_2"),
                  ))} for row in rows]
    store(db, "team_observations", converted, scope)
    return identifier, hashes, metrics, rows


def import_mapping(db, directory, config_path, detection, classification):
    parent, previous_hashes, _, predictions = classification
    _, _, dm, _ = detection
    hashes = artifacts(directory, "positions.csv", "calibration_frames.csv", "homographies.json")
    hashes["calibration_config"] = digest(config_path)
    metrics, config = load_json(directory / "metrics.json"), load_json(config_path)
    validate_hashes(metrics, {"phase3a_metrics_sha256": previous_hashes["metrics.json"],
                             "phase3a_predictions_sha256": previous_hashes["team_predictions.csv"],
                             "calibration_config_sha256": hashes["calibration_config"],
                             "source_sha256": dm["source_sha256"]})
    require(same_window(metrics, classification[2])
            and config["source_sha256"] == dm["source_sha256"]
            and config["sampling_stride"] == dm["sample_stride"]
            and config["image_size"] == dm["output_size"]
            and metrics["pitch_length_m_assumed"] == config["pitch_length_m"]
            and metrics["pitch_width_m_assumed"] == config["pitch_width_m"]
            and metrics["dimensions_verified"] == config["dimensions_verified"],
            "Pitch calibration metadata mismatch")
    identifier = run_id("mapping", parent, hashes)
    scope = {"mapping_run_id": identifier}
    one(db, "mapping_runs", {**metadata_row(identifier, hashes, metrics), "classification_run_id": parent,
                            "calibration_config_json": encode(config),
                            "pitch_length_m": real(config["pitch_length_m"]), "pitch_width_m": real(config["pitch_width_m"]),
                            "dimensions_verified": int(config["dimensions_verified"]),
                            "coordinate_convention": metrics["coordinate_convention"]}, {"run_id": identifier})
    calibration = read_csv(directory / "calibration_frames.csv")
    matrices = load_json(directory / "homographies.json")
    frames = {int(row["output_frame"]): row for row in calibration}
    start = metrics.get("start_frame", 0)
    require(len(frames) == len(calibration) == len(matrices) == metrics["processed_frames"]
            and set(frames) == set(range(start, start+len(matrices))), "Calibration frames do not cover sampled clip")
    calibration_records = []
    automatic = config.get("upstream") is not None
    if automatic:
        require(db.execute("PRAGMA user_version").fetchone()[0] >= 2,
                "Use a fresh schema v2 pilot database for automatic calibration")
    for i, matrix in enumerate(matrices, start):
        if matrix is not None:
            require(len(matrix) == 3 and all(len(r) == 3 for r in matrix), "Invalid homography shape")
            for line in matrix:
                for v in line:
                    real(v)
        quality = {}
        if automatic:
            row = frames[i]
            require(int(row["source_frame"]) == i*dm["sample_stride"] and
                    abs(real(row["timestamp_ms"])-i*1000/dm["output_fps"]) <= .001 and
                    flag(row["valid"]) == (matrix is not None) and
                    (row["confidence_band"] == "unavailable") == (matrix is None) and
                    bool(row["reason"]) == (matrix is None), "Automatic calibration quality mismatch")
            quality = dict(confidence_band=row["confidence_band"], rejection_reason=row["reason"] or None)
        calibration_records.append({**scope, **quality, "frame_index": i,
                                    **typed_fields(frames[i], (
                                        (str, "status"), (int, "anchor_distance_frames"),
                                        (optional_int, "nearest_check_frame matches inliers"),
                                        (optional_real, "center_x_px center_y_px inlier_ratio median_residual_px median_motion_px local_scale"),
                                        (optional_flag, "accepted"),
                                    )), "homography_json": encode(matrix) if matrix is not None else None})
    store(db, "calibration_frames", calibration_records, scope)
    rows = read_csv(directory / "positions.csv")
    same_parent(rows, predictions, TRACK_KEY)
    require(len(rows) == metrics["tracked_observations"]
            and Counter(r["position_reliability"] for r in rows) == Counter(metrics["position_reliability_counts"])
            and sum(r["out_of_bounds"] == "True" for r in rows) == metrics["out_of_bounds_count"]
            and sum(r["extrapolated_beyond_2x_circle"] == "True" for r in rows) == metrics["extrapolated_count"],
            "Position counts differ from metrics")
    converted = []
    width, height = dm["output_size"]
    sw, sh = dm["source_size"]
    for row in rows:
        frame = int(row["output_frame"])
        if automatic:
            require(row["calibration_confidence"] == frames[frame]["confidence_band"]
                    and row["calibration_reason"] == frames[frame]["reason"]
                    and row["calibration_valid"] == frames[frame]["valid"], "Inconsistent position quality")
        px, py = real(row["pixel_x"]), real(row["pixel_y"])
        clipped = py >= height - 1 or real(row["det_x1"]) <= 1 or real(row["det_x2"]) >= width - 1
        require(row["calibration_status"] == frames[frame]["status"]
                and math.isclose(px, (real(row["det_x1"]) + real(row["det_x2"]))/2)
                and math.isclose(py, real(row["det_y2"]))
                and math.isclose(real(row["source_pixel_x"]), px * sw / width)
                and math.isclose(real(row["source_pixel_y"]), py * sh / height)
                and flag(row["clipped_foot_or_side"]) == int(clipped),
                "Position geometry or calibration status differs")
        if row["pitch_x_m"] and row["pitch_y_m"]:
            x, y = real(row["pitch_x_m"]), real(row["pitch_y_m"])
            matrix = matrices[frame-start]
            require(matrix is not None, "Mapped position is missing its homography")
            projected = [sum(a*b for a, b in zip(line, (px, py, 1))) for line in matrix]
            require(abs(projected[2]) > 1e-8 and math.isclose(x, projected[0]/projected[2], abs_tol=1e-8)
                    and math.isclose(y, projected[1]/projected[2], abs_tol=1e-8), "Position disagrees with homography")
            outside = abs(x) > config["pitch_length_m"]/2 or abs(y) > config["pitch_width_m"]/2
            extrapolated = math.hypot(x, y) > 2 * config["center_circle_radius_m"]
            require(flag(row["out_of_bounds"]) == int(outside)
                    and flag(row["extrapolated_beyond_2x_circle"]) == int(extrapolated),
                    "Bounds/extrapolation flags disagree with assumed geometry")
            status = ("unreliable_calibration" if row["calibration_status"] == "failed_nearby_field_check"
                      else "outside_assumed_pitch" if outside else "clipped_bbox" if clipped
                      else "extrapolated_estimate" if extrapolated else "local_estimate")
        else:
            status = "unavailable"
        require(row["position_reliability"] == status, "Position quality status disagrees with flags")
        if row["class"] in {"goalkeeper", "referee"}:
            require(row["refined_role"] == row["class"], "Known detector role was changed")
        converted.append({**scope, "classification_run_id": parent, "track_id": int(row["track_id"]),
                          "frame_index": frame,
                          **typed_fields(row, (
                              (str, "refined_role role_reason position_reliability"),
                              (flag, "role_uncertain team_uncertain clipped_foot_or_side"),
                              (team, "refined_raw_team refined_team"),
                              (int, "refined_votes_team_1 refined_votes_team_2"),
                              (real, "pixel_x pixel_y source_pixel_x source_pixel_y"),
                              (optional_real, "pitch_x_m pitch_y_m"),
                              (optional_flag, "out_of_bounds extrapolated_beyond_2x_circle"),
                          ))})
    store(db, "positions", converted, scope)
    return identifier


def counts(db):
    return {table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] for table in TABLES}


def import_experiment(db, args):
    # An immediate transaction serializes concurrent importers and rolls back
    # every stage if a later validation fails.
    db.execute("BEGIN IMMEDIATE")
    try:
        before = counts(db)
        detection = import_detections(db, args.match_key, args.phase1_dir)
        imported = {"detection": detection[0]}
        if args.phase2_dir:
            tracking = import_tracking(db, args.phase2_dir, detection)
            imported["tracking"] = tracking[0]
        if args.phase3a_dir:
            classification = import_classification(db, args.phase3a_dir, detection, tracking,
                                                   args.match_key, args.team_slots)
            imported["classification"] = classification[0]
        if args.phase3b_dir:
            imported["mapping"] = import_mapping(db, args.phase3b_dir, args.calibration, detection, classification)
        require(db.execute("PRAGMA foreign_key_check").fetchall() == [], "Foreign key check failed")
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "SQLite integrity check failed")
        after = counts(db)
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return {"run_ids": imported, "inserted": {k: after[k]-before[k] for k in before}, "row_counts": after}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", type=Path, default=Path("outputs/phase4/soccer.sqlite"))
    parser.add_argument("--match-key", required=True, help="Stable local match identifier")
    parser.add_argument("--phase1-dir", type=Path, required=True)
    parser.add_argument("--phase2-dir", type=Path)
    parser.add_argument("--phase3a-dir", type=Path)
    parser.add_argument("--phase3b-dir", type=Path)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--team-1-slot", type=int, choices=(1, 2))
    parser.add_argument("--team-2-slot", type=int, choices=(1, 2))
    args = parser.parse_args()
    if not args.match_key.strip():
        parser.error("Match key must be nonempty.")
    if (args.phase3a_dir and not args.phase2_dir) or (args.phase3b_dir and (not args.phase3a_dir or not args.calibration)):
        parser.error("Classification requires tracking; mapping requires classification and calibration config.")
    if args.calibration and not args.phase3b_dir:
        parser.error("Calibration is used only with mapping.")
    args.team_slots = {k: v for k, v in (("team_1", args.team_1_slot), ("team_2", args.team_2_slot)) if v is not None}
    if (args.team_slots and not args.phase3a_dir) or len(set(args.team_slots.values())) != len(args.team_slots):
        parser.error("Team slots require classification and must be distinct.")
    args.database.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    db = connect(args.database)
    try:
        result = import_experiment(db, args)
    finally:
        db.close()
    result.update({"database": str(args.database), "database_bytes": args.database.stat().st_size,
                   "sqlite_version": sqlite3.sqlite_version, "elapsed_seconds": time.perf_counter()-start})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
