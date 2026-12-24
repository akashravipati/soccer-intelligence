"""Associate verified Phase 1 detections with ByteTrack and review their continuity."""

import argparse
from collections import Counter, defaultdict
import csv
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import statistics
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np

from detect_clip import sha256
from cache_validation import validate_detection_metadata, source_frame_index


TRACKER_CONFIG = {
    "track_high_thresh": 0.5,
    "track_low_thresh": 0.25,
    "new_track_thresh": 0.5,
    "track_buffer": 10,
    "match_thresh": 0.8,
    "fuse_score": True,
}
MIN_OBSERVATIONS = 3
BOX_KEYS = ("x1", "y1", "x2", "y2")
TRACK_FIELDS = (
    "output_frame", "source_frame", "timestamp_ms", "track_id", "class_id",
    "class", "confidence", *BOX_KEYS, "detection_row",
    "det_x1", "det_y1", "det_x2", "det_y2", "retained_by_temporal_filter",
)
SUMMARY_FIELDS = (
    "track_id", "observations", "first_frame", "last_frame", "span_seconds",
    "observed_seconds", "gap_count", "missing_frames_within_span", "longest_gap",
    "class_counts", "mean_confidence", "center_span_px", "median_box_height_px",
    "retained_by_temporal_filter",
)


def load_phase1(run):
    """Validate cached detections and their source/weight provenance."""
    files = run / "metrics.json", run / "detections.csv"
    metrics = json.loads(files[0].read_text())
    validate_detection_metadata(metrics)
    if "detections_sha256" in metrics and sha256(files[1]) != metrics["detections_sha256"]:
        raise ValueError("Detection CSV SHA-256 changed.")
    for key in ("source", "model"):
        if sha256(Path(metrics[key])) != metrics[f"{key}_sha256"]:
            raise ValueError(f"Phase 1 {key} SHA-256 changed.")

    width, height = metrics["output_size"]
    frame_count = metrics["processed_frames"]
    by_frame = [[] for _ in range(frame_count)]
    counts = Counter()
    with files[1].open(newline="") as file:
        reader = csv.DictReader(file)
        required_fields = {"output_frame", "source_frame", "timestamp_ms", "class_id",
                           "class", "confidence", *BOX_KEYS}
        if not required_fields.issubset(reader.fieldnames or []):
            raise ValueError("Detection CSV is missing required columns.")
        for row_number, row in enumerate(reader, start=1):
            frame = int(row["output_frame"])
            class_id = int(row["class_id"])
            confidence = float(row["confidence"])
            coords = [float(row[key]) for key in BOX_KEYS]
            x1, y1, x2, y2 = coords
            source_frame = source_frame_index(metrics, frame)
            timestamp = source_frame * 1000 / metrics["source_fps"]
            if (
                not 0 <= frame < frame_count
                or int(row["source_frame"]) != source_frame
                or not math.isclose(float(row["timestamp_ms"]), timestamp, rel_tol=0, abs_tol=0.001)
                or metrics["classes"].get(str(class_id)) != row["class"]
                or not metrics["confidence_threshold"] <= confidence <= 1
                or not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
            ):
                raise ValueError(f"Invalid cached detection at data row {row_number}.")
            counts[row["class"]] += 1
            # Keep all human roles together so a role-score change need not reset an ID.
            if row["class"] in {"player", "goalkeeper", "referee"}:
                by_frame[frame].append((row_number, class_id, confidence, coords))
    if counts != Counter({name: item["count"] for name, item in metrics["detections_per_class"].items()}):
        raise ValueError("Cached detection class counts disagree with Phase 1 metrics.")
    return metrics, by_frame, counts


def associate(by_frame, metrics, tracker, boxes_type):
    """Call the native ByteTrack implementation once for every sampled frame."""
    width, height = metrics["output_size"]
    rows = []
    elapsed = 0.0
    for frame, detections in enumerate(by_frame):
        data = np.asarray(
            [[*coords, score, class_id] for _, class_id, score, coords in detections],
            dtype=np.float32,
        ).reshape(-1, 6)
        start = time.perf_counter()
        tracks = tracker.update(boxes_type(data, orig_shape=(height, width)))
        elapsed += time.perf_counter() - start
        source_frame = source_frame_index(metrics, frame)
        seen_ids, seen_indices = set(), set()
        for track in tracks:
            x1, y1, x2, y2, track_id, score, class_id, index = track
            track_id, index, class_id = int(track_id), int(index), int(class_id)
            if (
                not 0 <= index < len(detections)
                or track_id <= 0
                or track_id in seen_ids
                or index in seen_indices
            ):
                raise RuntimeError(f"Invalid or duplicate association in frame {frame}.")
            seen_ids.add(track_id)
            seen_indices.add(index)
            detection_row, det_class, det_confidence, measured = detections[index]
            if class_id != det_class or not math.isclose(float(score), det_confidence, abs_tol=1e-6):
                raise RuntimeError("ByteTrack detection index does not match its class/confidence.")
            if not (all(math.isfinite(x) for x in (x1, y1, x2, y2)) and x1 < x2 and y1 < y2):
                raise RuntimeError("Invalid tracked bounding box.")
            rows.append(dict(zip(TRACK_FIELDS[:-1], (
                frame, source_frame, round(source_frame * 1000 / metrics["source_fps"], 3),
                track_id, class_id, metrics["classes"][str(class_id)], det_confidence,
                float(x1), float(y1), float(x2), float(y2), detection_row, *measured,
            ))))
    return rows, elapsed


def summarize(rows, fps):
    groups = defaultdict(list)
    for row in rows:
        groups[row["track_id"]].append(row)
    summaries = []
    for track_id, observations in sorted(groups.items()):
        frames = sorted(row["output_frame"] for row in observations)
        gaps = [b - a - 1 for a, b in zip(frames, frames[1:]) if b - a > 1]
        centers_x = [(row["x1"] + row["x2"]) / 2 for row in observations]
        centers_y = [(row["y1"] + row["y2"]) / 2 for row in observations]
        classes = Counter(row["class"] for row in observations)
        summaries.append({
            "track_id": track_id,
            "observations": len(frames),
            "first_frame": frames[0],
            "last_frame": frames[-1],
            "span_seconds": (frames[-1] - frames[0] + 1) / fps,
            "observed_seconds": len(frames) / fps,
            "gap_count": len(gaps),
            "missing_frames_within_span": sum(gaps),
            "longest_gap": max(gaps, default=0),
            "class_counts": json.dumps(dict(classes), sort_keys=True),
            "mean_confidence": statistics.fmean(row["confidence"] for row in observations),
            "center_span_px": math.hypot(max(centers_x) - min(centers_x), max(centers_y) - min(centers_y)),
            "median_box_height_px": statistics.median(row["y2"] - row["y1"] for row in observations),
            "retained_by_temporal_filter": len(frames) >= MIN_OBSERVATIONS,
        })
    retained = {item["track_id"] for item in summaries if item["retained_by_temporal_filter"]}
    for row in rows:
        row["retained_by_temporal_filter"] = row["track_id"] in retained
    return summaries


def write_csv(path, fields, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def draw_tracks(frame, rows):
    for row in rows:
        track_id = row["track_id"]
        color = (70 + track_id * 53 % 185, 90 + track_id * 97 % 165, 80 + track_id * 31 % 175)
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (round(row[key]) for key in BOX_KEYS)
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"#{track_id} {row['class']} {row['confidence']:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        lx, ly = min(x1, max(0, width - tw - 4)), max(th + 3, y1 - 3)
        cv2.rectangle(frame, (lx, ly - th - 3), (lx + tw + 4, ly + baseline), color, -1)
        cv2.putText(frame, label, (lx + 2, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


def render_review(metrics, rows, destination):
    """Render matching original frames with raw and persistence-filtered IDs."""
    by_frame = defaultdict(list)
    for row in rows:
        by_frame[row["output_frame"]].append(row)
    fps, size = metrics["output_fps"], tuple(metrics["output_size"])
    frame_count, stride = metrics["processed_frames"], metrics["sample_stride"]
    decoded_frames = round(metrics["source_seconds_decoded"] * metrics["source_fps"])
    capture = cv2.VideoCapture(metrics["source"])
    paths = [destination / name for name in ("annotated.mp4", "annotated_filtered.mp4")]
    writers = [cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size) for path in paths]
    start = time.perf_counter()
    try:
        if not capture.isOpened() or not all(writer.isOpened() for writer in writers):
            raise RuntimeError("Could not open source video or output writers.")
        if not math.isclose(capture.get(cv2.CAP_PROP_FPS), metrics["source_fps"], rel_tol=1e-6):
            raise RuntimeError("Source FPS differs from detection metadata.")
        source_size = (int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if source_size != tuple(metrics["source_size"]):
            raise RuntimeError("Source resolution differs from detection metadata.")
        offset = metrics.get("source_frame_start", 0)
        for _ in range(offset):
            if not capture.grab():
                raise RuntimeError("Source ended before cached interval.")
        for source_index in range(decoded_frames):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Source decode stopped at {source_index}.")
            if source_index % stride:
                continue
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            raw = by_frame[source_index // stride]
            filtered = [row for row in raw if row["retained_by_temporal_filter"]]
            for writer, selected in zip(writers, (raw, filtered)):
                annotated = frame.copy()
                draw_tracks(annotated, selected)
                writer.write(annotated)
    finally:
        capture.release()
        for writer in writers:
            writer.release()
    elapsed = time.perf_counter() - start
    for path in paths:
        video = cv2.VideoCapture(str(path))
        count = 0
        try:
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                if (frame.shape[1], frame.shape[0]) != size:
                    raise RuntimeError(f"Incorrect output resolution: {path}")
                count += 1
        finally:
            video.release()
        if count != frame_count:
            raise RuntimeError(f"Decoded {count}/{frame_count} output frames: {path}")
    return elapsed


def experiment(run, destination):
    start = time.perf_counter()
    metrics, by_frame, counts = load_phase1(run)
    os.environ["YOLO_CONFIG_DIR"] = str(Path(__file__).resolve().parents[1] / ".cache" / "ultralytics")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

    import lap  # verify the native assignment dependency before importing the tracker
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker

    tracker = BYTETracker(SimpleNamespace(**TRACKER_CONFIG))
    rows, association_seconds = associate(by_frame, metrics, tracker, Boxes)
    summaries = summarize(rows, metrics["output_fps"])
    write_csv(destination / "tracks.csv", TRACK_FIELDS, rows)
    write_csv(destination / "track_summary.csv", SUMMARY_FIELDS, summaries)
    render_seconds = render_review(metrics, rows, destination)
    kept = [item for item in summaries if item["retained_by_temporal_filter"]]
    frame_counts = Counter(row["output_frame"] for row in rows)
    observed = [item["observations"] for item in summaries]
    frame_count = metrics["processed_frames"]
    report = {
        "phase1_run": str(run),
        "phase1_metrics_sha256": sha256(run / "metrics.json"),
        "phase1_detections_sha256": sha256(run / "detections.csv"),
        "source_sha256": metrics["source_sha256"],
        "model_sha256": metrics["model_sha256"],
        "detection_device": metrics["device_actual"],
        "detection_configuration": {key: metrics[key] for key in (
            "imgsz", "precision", "confidence_threshold", "nms_iou_threshold",
            "sample_stride", "source_fps", "output_fps", "source_size", "output_size",
            "source_seconds_decoded", "output_seconds",
        )},
        "tracker": "Ultralytics BYTETracker",
        "tracking_device": "cpu",
        "versions": {"ultralytics": version("ultralytics"), "lap": version("lap"), "opencv": cv2.__version__},
        "tracker_config": TRACKER_CONFIG,
        "processed_frames": frame_count,
        "verified_frames_per_output_video": frame_count,
        "input_detection_counts": dict(counts),
        "human_input_boxes": sum(map(len, by_frame)),
        "associated_boxes": len(rows),
        "unique_track_ids": len(summaries),
        "track_observations_min": min(observed, default=None),
        "track_observations_median": statistics.median(observed) if observed else None,
        "track_observations_max": max(observed, default=None),
        "tracks_with_gaps": sum(item["gap_count"] > 0 for item in summaries),
        "within_id_gap_count": sum(item["gap_count"] for item in summaries),
        "missing_frames_within_ids": sum(item["missing_frames_within_span"] for item in summaries),
        "tracks_with_multiple_predicted_classes": sum(len(json.loads(item["class_counts"])) > 1 for item in summaries),
        "frames_with_tracks": len(frame_counts),
        "tracks_per_frame_mean": len(rows) / frame_count,
        "tracks_per_frame_min": min(frame_counts.get(i, 0) for i in range(frame_count)),
        "tracks_per_frame_max": max(frame_counts.get(i, 0) for i in range(frame_count)),
        "tracked_boxes_by_class": dict(Counter(row["class"] for row in rows)),
        "temporal_filter": {
            "minimum_observations": MIN_OBSERVATIONS,
            "mode": "retrospective total matched observations; no displacement criterion",
            "retained_track_ids": len(kept),
            "removed_track_ids": len(summaries) - len(kept),
            "retained_boxes": sum(item["observations"] for item in kept),
            "removed_boxes": sum(item["observations"] for item in summaries if not item["retained_by_temporal_filter"]),
            "threshold_comparison": {
                str(n): {"track_ids": sum(item["observations"] >= n for item in summaries),
                         "boxes": sum(item["observations"] for item in summaries if item["observations"] >= n)}
                for n in (1, 3, 5, 10)
            },
        },
        "association_seconds": association_seconds,
        "association_fps": frame_count / association_seconds,
        "render_two_videos_seconds": render_seconds,
        "phase1_prediction_seconds": metrics["prediction_seconds_including_first_frame"],
        "phase1_processing_seconds": metrics["processing_seconds"],
        "association_overhead_pct_of_phase1_prediction": 100 * association_seconds / metrics["prediction_seconds_including_first_frame"],
        "estimated_prediction_plus_association_seconds": metrics["prediction_seconds_including_first_frame"] + association_seconds,
        "tracking_experiment_seconds": time.perf_counter() - start,
    }
    (destination / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-dir", type=Path, default=Path("outputs/phase1-mps"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase2-bytetrack"))
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temp:
        destination = Path(temp) / "result"
        destination.mkdir()
        experiment(args.phase1_dir, destination)
        destination.rename(args.output_dir)
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
