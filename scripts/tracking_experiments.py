"""Controlled tracker-only replays and diagnostics over a frozen Phase 1 cache."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import resource
import statistics
import tempfile
import time
from types import SimpleNamespace

import cv2
import numpy as np

from detect_clip import sha256
from cache_validation import source_frame_index
from track_clip import (BOX_KEYS, SUMMARY_FIELDS, TRACKER_CONFIG, TRACK_FIELDS,
                        draw_tracks, load_phase1, summarize, write_csv)

DEFAULT_PHASE1 = Path("outputs/phase1-extended")
DEFAULT_BASELINE = Path("outputs/phase2-extended")
GMC_FIELDS = ("output_frame", "a00", "a01", "a02", "a10", "a11", "a12",
              "identity", "background_inliers", "background_inlier_ratio",
              "background_before_px", "background_after_px", "background_fit_px")
SUPPRESSION_FIELDS = ("output_frame", "removed_row", "kept_row", "removed_class_id",
                      "kept_class_id", "removed_confidence", "kept_confidence",
                      "iou", "center_offset_fraction", "reason")
CONFIGS = ("A", "A-dedup", "B2", "B3", "B-high", "B", "B-dedup", "C-no-gmc", "C", "D")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def provenance(directory, metrics):
    return {
        "source_sha256": metrics["source_sha256"],
        "phase1_metrics_sha256": sha256(directory / "metrics.json"),
        "phase1_detections_sha256": sha256(directory / "detections.csv"),
        "output_size": metrics["output_size"],
        "output_fps": metrics["output_fps"],
        "sample_stride": metrics["sample_stride"],
    }


def interval(args, metrics):
    start = args.start
    end = args.end if args.end is not None else metrics["processed_frames"]
    require(0 <= start < end <= metrics["processed_frames"], "Invalid sampled-frame interval")
    require(math.isfinite(args.pre_roll_seconds) and args.pre_roll_seconds >= 0, "Invalid pre-roll")
    warm = max(0, start - round(args.pre_roll_seconds * metrics["output_fps"]))
    return start, end, warm


def progress(stage, i, n, started):
    elapsed = time.perf_counter() - started
    if i == n or i == 1 or i % 100 == 0:
        print(f"{stage}: {i}/{n} ({i/n:.1%}) | {elapsed:.1f}s | {i/max(elapsed, 1e-9):.1f} frames/s", flush=True)


def sampled_images(metrics, start, end):
    """Decode sequentially in original stream order, including pre-roll.

    Grab skipped frames, retrieve only the required sampled images. Coordinates
    match Phase 1's INTER_AREA resize and source frame index contract.
    """
    capture = cv2.VideoCapture(metrics["source"])
    stride = metrics["sample_stride"]
    width, height = metrics["output_size"]
    try:
        require(capture.isOpened(), "Cannot open source")
        require((int(capture.get(3)), int(capture.get(4))) == tuple(metrics["source_size"])
                and math.isclose(capture.get(5), metrics["source_fps"], rel_tol=1e-6),
                "Source geometry or FPS differs from Phase 1")
        offset = metrics.get("source_frame_start", 0)
        for source_index in range(source_frame_index(metrics, end - 1) + 1):
            if not capture.grab():
                raise RuntimeError(f"Source decode failed at frame {source_index}")
            if source_index < source_frame_index(metrics, start) or (source_index-offset) % stride:
                continue
            ok, image = capture.retrieve()
            require(ok and image is not None, f"Cannot retrieve frame {source_index}")
            if image.shape[1::-1] != (width, height):
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            yield (source_index-offset) // stride, image
    finally:
        capture.release()


def iou_matrix(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    overlap = np.maximum(np.minimum(a[:, None, 2:], b[None, :, 2:])
                         - np.maximum(a[:, None, :2], b[None, :, :2]), 0).prod(axis=2)
    union = ((a[:, 2:] - a[:, :2]).prod(axis=1)[:, None]
             + (b[:, 2:] - b[:, :2]).prod(axis=1)[None, :] - overlap)
    return np.divide(overlap, union, out=np.zeros_like(overlap), where=union > 0)


def duplicate_pairs(detections, threshold):
    boxes = np.asarray([d[3] for d in detections], dtype=float).reshape(-1, 4)
    overlaps = iou_matrix(boxes, boxes)
    return [(i, j, float(overlaps[i, j])) for i, j in zip(*np.where(np.triu(overlaps >= threshold, 1)))
            if detections[i][1] != detections[j][1]]


def suppress_duplicates(detections, frame, threshold=0.90, center_limit=0.10):
    """Greedy direct cross-role duplicate candidates, with auditable decisions.

    Highest score wins; row number breaks ties. Each suppressed row must
    overlap a retained winner directly. Same-role pairs never suppress each other.
    """
    if threshold is None:
        return detections[:], []
    boxes = np.asarray([d[3] for d in detections], dtype=float).reshape(-1, 4)
    overlap = iou_matrix(boxes, boxes)
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    sizes = boxes[:, 2:] - boxes[:, :2]
    order = sorted(range(len(detections)), key=lambda i: (-detections[i][2], detections[i][0]))
    kept = []
    decisions = []
    for i in order:
        row, cls, confidence, _ = detections[i]
        for j in kept:
            other_row, other_cls, other_confidence, _ = detections[j]
            if cls == other_cls or overlap[i, j] < threshold:
                continue
            relative_center = float(np.max(np.abs(centers[i] - centers[j]) / np.minimum(sizes[i], sizes[j])))
            if relative_center <= center_limit:
                decisions.append(dict(zip(SUPPRESSION_FIELDS, (
                    frame, row, other_row, cls, other_cls, confidence, other_confidence,
                    float(overlap[i, j]), relative_center, "cross_role_near_duplicate_candidate",
                ))))
                break
        else:
            kept.append(i)
    return [detections[i] for i in sorted(kept)], decisions


def prepare_frames(by_frame, threshold, center_limit):
    filtered, decisions = [], []
    for frame, detections in enumerate(by_frame):
        kept, removed = suppress_duplicates(detections, frame, threshold, center_limit)
        filtered.append(kept)
        decisions.extend(removed)
    return filtered, decisions


def quantiles(values):
    if not values:
        return {key: None for key in ("min", "p25", "median", "p75", "p95", "max")}
    return dict(zip(("min", "p25", "median", "p75", "p95", "max"),
                    (float(x) for x in np.quantile(values, [0, .25, .5, .75, .95, 1]))))


def describe(rows, original, supplied, start, end, fps):
    summaries = summarize(rows, fps)
    by_id = defaultdict(list)
    for row in rows:
        by_id[row["track_id"]].append(row)
    transitions = Counter()
    for group in by_id.values():
        ordered = sorted(group, key=lambda r: r["output_frame"])
        transitions.update(f"{a['class']}->{b['class']}" for a, b in zip(ordered, ordered[1:])
                           if a["class"] != b["class"])
    original_count = sum(map(len, original[start:end]))
    supplied_count = sum(map(len, supplied[start:end]))
    input_class = Counter(d[1] for frame in original[start:end] for d in frame)
    matched_class = Counter(r["class_id"] for r in rows)
    metrics = {
        "processed_frames": end - start,
        "original_human_boxes": original_count,
        "supplied_human_boxes": supplied_count,
        "suppressed_human_boxes": original_count - supplied_count,
        "associated_boxes": len(rows),
        "association_yield_original": len(rows) / original_count if original_count else None,
        "association_yield_supplied": len(rows) / supplied_count if supplied_count else None,
        "input_boxes_by_class_id": input_class,
        "associated_boxes_by_class_id": matched_class,
        "unique_track_ids": len(summaries),
        "tracks_at_most_two_observations": sum(x["observations"] <= 2 for x in summaries),
        "observations_per_track": quantiles([x["observations"] for x in summaries]),
        "observed_seconds_per_track": quantiles([x["observed_seconds"] for x in summaries]),
        "span_seconds_per_track": quantiles([x["span_seconds"] for x in summaries]),
        "tracks_with_gaps": sum(x["gap_count"] > 0 for x in summaries),
        "within_id_gap_count": sum(x["gap_count"] for x in summaries),
        "missing_frames_within_ids": sum(x["missing_frames_within_span"] for x in summaries),
        "longest_gap_samples": max((x["longest_gap"] for x in summaries), default=0),
        "tracks_with_multiple_predicted_roles": sum(len(json.loads(x["class_counts"])) > 1 for x in summaries),
        "successive_observed_role_changes": sum(transitions.values()),
        "role_transitions": transitions,
        "frames_with_tracks": len({r["output_frame"] for r in rows}),
    }
    return metrics, summaries


def baseline_rows(directory, by_frame, facts, metrics):
    report = json.loads((directory / "metrics.json").read_text())
    for key in ("source_sha256", "phase1_metrics_sha256", "phase1_detections_sha256"):
        require(report[key] == facts[key], f"Baseline provenance differs: {key}")
    require(report["tracker_config"] == TRACKER_CONFIG, "Baseline tracker settings changed")
    return read_validated_tracks(directory / "tracks.csv", by_frame, metrics, report), report


def read_validated_tracks(path, by_frame, metrics, report):
    source = {d[0]: (i, d) for i, detections in enumerate(by_frame) for d in detections}
    rows, seen, matches = [], set(), set()
    with path.open(newline="") as file:
        for raw in csv.DictReader(file):
            row = {k: (int(raw[k]) if k in ("output_frame", "source_frame", "track_id", "class_id", "detection_row")
                       else raw[k] if k == "class" else float(raw[k]))
                   for k in TRACK_FIELDS[:-1]}
            frame = row["output_frame"]
            index = row["detection_row"]
            key = frame, row["track_id"]
            require(index in source and key not in seen and index not in matches, "Invalid baseline observation key")
            detected_frame, (_, cls, confidence, box) = source[index]
            require(frame == detected_frame and row["class_id"] == cls
                    and math.isclose(row["confidence"], confidence, abs_tol=1e-7)
                    and all(math.isclose(row["det_" + k], v, abs_tol=1e-6) for k, v in zip(BOX_KEYS, box))
                    and row["class"] == metrics["classes"][str(cls)]
                    and row["source_frame"] == source_frame_index(metrics, frame)
                    and math.isclose(row["timestamp_ms"], row["source_frame"] * 1000 / metrics["source_fps"], abs_tol=.001)
                    and all(math.isfinite(row[k]) for k in BOX_KEYS)
                    and row["x1"] < row["x2"] and row["y1"] < row["y2"], "Baseline row does not match detection")
            seen.add(key)
            matches.add(index)
            rows.append(row)
    require(len(rows) == report["associated_boxes"]
            and len({r["track_id"] for r in rows}) == report["unique_track_ids"], "Baseline count mismatch")
    return rows


def config_for(name, fps, args):
    config = dict(TRACKER_CONFIG)
    if name not in ("A", "A-dedup"):
        seconds = 2.0 if name == "B2" else 3.0
        config["track_buffer"] = max(1, round(seconds * fps))
        if name == "B-high":
            config["track_high_thresh"] = .40
        if name in ("B", "B-dedup", "C-no-gmc", "C", "D"):
            config.update(track_buffer=max(1, round(args.retention_seconds * fps)),
                          track_high_thresh=args.high_threshold, match_thresh=args.match_threshold)
    if name.startswith(("C", "D")):
        config.update(gmc_method="none" if name == "C-no-gmc" else args.gmc_method,
                      proximity_thresh=args.proximity_threshold, appearance_thresh=args.appearance_threshold,
                      with_reid=name == "D", model="auto")
    return config


def motion_diagnostic(previous, current, detections):
    """Independent forward/backward checked background points and affine fit."""
    a = cv2.resize(cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5)
    b = cv2.resize(cv2.cvtColor(current, cv2.COLOR_BGR2GRAY), None, fx=.5, fy=.5)
    mask = np.full(a.shape, 255, np.uint8)
    for _, _, _, box in detections:
        x1, y1, x2, y2 = np.asarray(box) * .5
        cv2.rectangle(mask, (int(x1)-5, int(y1)-5), (int(x2)+5, int(y2)+5), 0, -1)
    points = cv2.goodFeaturesToTrack(a, 500, .01, 8, mask=mask)
    if points is None:
        return None
    matched, ok, _ = cv2.calcOpticalFlowPyrLK(a, b, points, None)
    if matched is None:
        return None
    back, ok2, _ = cv2.calcOpticalFlowPyrLK(b, a, matched, None)
    if back is None:
        return None
    keep = ok.ravel().astype(bool) & ok2.ravel().astype(bool) & (np.linalg.norm(points-back, axis=2).ravel() < 1.5)
    p, q = points.reshape(-1, 2)[keep] * 2, matched.reshape(-1, 2)[keep] * 2
    if len(p) < 12:
        return None
    fit, inliers = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if fit is None or inliers is None:
        return None
    selected = inliers.ravel().astype(bool)
    ratio = float(selected.mean())
    if selected.sum() < 12 or ratio < .65:
        return None
    return p[selected], q[selected], fit, ratio


def point_residual(a, b, warp):
    predicted = a @ warp[:, :2].T + warp[:, 2]
    return float(np.median(np.linalg.norm(predicted-b, axis=1)))


class GMCMonitor:
    """Record the actual native affine transforms at the tracker boundary."""

    def __init__(self, native, by_frame, sample_every):
        self.native_apply = native.apply
        native.apply = self.apply
        self.by_frame = by_frame
        self.sample_every = sample_every
        self.records = []
        self.previous = None
        self.frame_index = None
        self.error = None
        self.native_seconds = 0.0
        self.diagnostic_seconds = 0.0

    def apply(self, image, detections=None):
        try:
            started = time.perf_counter()
            warp = np.asarray(self.native_apply(image, detections), dtype=float)
            self.native_seconds += time.perf_counter() - started
            started = time.perf_counter()
            require(warp.shape == (2, 3) and np.isfinite(warp).all()
                    and abs(np.linalg.det(warp[:, :2])) > 1e-8, "Invalid native GMC transform")
            record = dict(zip(GMC_FIELDS[:7], (self.frame_index, *warp.ravel().tolist())))
            record["identity"] = int(np.allclose(warp, np.eye(2, 3), atol=1e-3, rtol=0))
            if self.previous is not None and self.frame_index % self.sample_every == 0:
                check = motion_diagnostic(self.previous, image, self.by_frame[self.frame_index-1])
                if check is not None:
                    p, q, fit, ratio = check
                    record.update(background_inliers=len(p), background_inlier_ratio=ratio,
                                  background_before_px=point_residual(p, q, np.eye(2, 3)),
                                  background_after_px=point_residual(p, q, warp),
                                  background_fit_px=point_residual(p, q, fit))
            self.previous = image.copy()
            self.records.append(record)
            self.diagnostic_seconds += time.perf_counter() - started
            return warp
        except Exception as exc:
            self.error = str(exc)
            raise


def validate_gmc(gmc_class, method):
    rng = np.random.default_rng(42)
    gray = rng.integers(0, 256, (360, 640), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    for _ in range(60):
        center = tuple(map(int, rng.integers([30, 30], [610, 330])))
        cv2.circle(gray, center, 5, 255, -1)
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    expected = np.float32([[1, 0, 12], [0, 1, -8]])
    shifted = cv2.warpAffine(image, expected, (640, 360))
    gmc = gmc_class(method=method)
    gmc.apply(image, np.empty((0, 4)))
    actual = np.asarray(gmc.apply(shifted, np.empty((0, 4))), dtype=float)
    require(actual.shape == (2, 3) and np.isfinite(actual).all(), "Native GMC synthetic check failed")
    sample = np.array([[100, 100], [320, 180], [500, 250]], dtype=float)
    expected_points = sample @ expected[:, :2].T + expected[:, 2]
    residual = point_residual(sample, expected_points, actual)
    require(residual < 3.0, f"Native GMC synthetic translation error: {residual:.2f}px")
    return {"expected": expected.tolist(), "actual": actual.tolist(), "median_error_px": residual}


def gmc_summary(records):
    samples = [r for r in records if "background_before_px" in r]
    moving = [r for r in samples if r["background_before_px"] >= 2.0]
    return {"calls": len(records), "identity_warps": sum(r["identity"] for r in records),
            "nonidentity_warps": sum(not r["identity"] for r in records),
            "independent_samples": len(samples), "moving_samples": len(moving),
            "moving_samples_improved": sum(r["background_after_px"] < r["background_before_px"] for r in moving),
            "moving_before_px": quantiles([r["background_before_px"] for r in moving]),
            "moving_after_px": quantiles([r["background_after_px"] for r in moving]),
            "moving_fit_px": quantiles([r["background_fit_px"] for r in moving])}


def load_embeddings(directory, facts, required_rows):
    manifest = json.loads((directory / "manifest.json").read_text())
    require(manifest["provenance"] == facts, "Appearance cache provenance mismatch")
    require(manifest["architecture"] == "osnet_x1_0" and manifest["checkpoint_kind"] == "soccernet",
            "Expected SoccerNet OSNet cache")
    for name in ("features.npy", "detection_rows.npy"):
        require(sha256(directory / name) == manifest["files"][name], f"Appearance cache changed: {name}")
    features = np.load(directory / "features.npy", allow_pickle=False)
    ids = np.load(directory / "detection_rows.npy", allow_pickle=False)
    require(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer) and len(ids) == len(set(ids.tolist()))
            and features.ndim == 2 and features.shape == (len(ids), manifest["embedding_dimension"])
            and features.dtype == np.float32 and np.isfinite(features).all()
            and np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4),
            "Malformed appearance cache")
    lookup = dict(zip(ids.tolist(), features))
    require(set(required_rows).issubset(lookup), "Appearance cache lacks requested detections (including pre-roll)")
    return lookup, manifest


def tracker_rows(result, detections, frame, metrics):
    rows, seen, matched = [], set(), set()
    index_source = source_frame_index(metrics, frame)
    for item in result:
        require(len(item) == 8, "Unexpected native track output shape")
        x1, y1, x2, y2, track_id, score, cls, index = item
        require(all(math.isfinite(float(x)) for x in item)
                and all(float(x).is_integer() for x in (track_id, cls, index)), "Invalid native track result")
        track_id, cls, index = int(track_id), int(cls), int(index)
        require(0 <= index < len(detections) and track_id > 0
                and track_id not in seen and index not in matched and x1 < x2 and y1 < y2,
                "Invalid/duplicate matching index or box")
        detection_row, det_cls, confidence, box = detections[index]
        require(cls == det_cls and math.isclose(float(score), confidence, abs_tol=1e-6),
                "Native association differs from original detection row")
        seen.add(track_id)
        matched.add(index)
        rows.append(dict(zip(TRACK_FIELDS[:-1], (
            frame, index_source, round(index_source * 1000 / metrics["source_fps"], 3),
            track_id, cls, metrics["classes"][str(cls)], confidence,
            float(x1), float(y1), float(x2), float(y2), detection_row, *box,
        ))))
    return rows


def render(metrics, rows, start, end, path, title):
    groups = defaultdict(list)
    for row in rows:
        groups[row["output_frame"]].append(row)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), metrics["output_fps"],
                             tuple(metrics["output_size"]))
    require(writer.isOpened(), "Video writer did not open")
    started = time.perf_counter()
    try:
        for frame, image in sampled_images(metrics, start, end):
            draw_tracks(image, groups[frame])
            cv2.rectangle(image, (0, 0), (min(image.shape[1], 850), 32), (25, 25, 25), -1)
            cv2.putText(image, f"{title} | source frame {source_frame_index(metrics, frame)} | {source_frame_index(metrics, frame)/metrics['source_fps']:.2f}s | ID colors",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 1, cv2.LINE_AA)
            writer.write(image)
            progress(f"render {title}", frame-start+1, end-start, started)
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(path))
    count = 0
    try:
        require(math.isclose(capture.get(cv2.CAP_PROP_FPS), metrics["output_fps"], rel_tol=.001),
                "Rendered FPS differs from cached sampling rate")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            require(frame.shape[1::-1] == tuple(metrics["output_size"]), "Rendered size differs")
            count += 1
    finally:
        capture.release()
    require(count == end-start, f"Rendered {count}/{end-start} frames")
    return time.perf_counter()-started


def replay(name, args, metrics, original, facts, start, end, warm, destination):
    # Imported here so audit/annotation/cache comparison work without torch.
    import lap
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.utils.gmc import GMC

    started = time.perf_counter()
    config = config_for(name, metrics["output_fps"], args)
    threshold = args.dedup_iou if name.endswith("-dedup") else None
    supplied, decisions = prepare_frames(original, threshold, args.center_limit)
    config_args = SimpleNamespace(**config)
    is_bot = name.startswith(("C", "D"))
    tracker = BOTSORT(config_args) if is_bot else BYTETracker(config_args)
    require(tracker.max_frames_lost == config["track_buffer"], "Effective native retention differs")
    needs_images = is_bot and config["gmc_method"] != "none"
    monitor = None
    synthetic = None
    if needs_images:
        synthetic = validate_gmc(GMC, config["gmc_method"])
        monitor = GMCMonitor(tracker.gmc, original, args.gmc_check_every)
    embeddings, appearance = None, None
    if name == "D":
        if args.appearance_alpha != .9:
            native_init_track = tracker.init_track

            def scaled_init_track(results, img=None):
                tracks = native_init_track(results, img)
                for track in tracks:
                    require(track.alpha == .9, "Unexpected native appearance smoothing default")
                    track.alpha = args.appearance_alpha
                return tracks

            tracker.init_track = scaled_init_track
        needed = [d[0] for detections in supplied[warm:end] for d in detections]
        embeddings, appearance = load_embeddings(args.embeddings, facts, needed)
        verification = appearance["device_verification"]
        require(appearance["embedding_dimension"] == 512 and appearance["precision"] == "fp32"
                and appearance["device"] in ("cpu", "mps")
                and verification["forward_calls"] > 0
                and verification["input_device"] == verification["output_device"] == appearance["device"],
                "Appearance cache does not record verified native FP32 OSNet execution")
        require(config["with_reid"] and tracker.encoder is not None, "Native appearance path disabled")
        native_encoder = tracker.encoder
        encoded = [0]

        def checked_encoder(features, boxes):
            require(len(features) == len(boxes), "Native feature/detection count mismatch")
            encoded[0] += len(features)
            return native_encoder(features, boxes)

        tracker.encoder = checked_encoder
        expected_encoded = 0
    rows = []
    association_seconds = decode_seconds = 0.0
    images = iter(sampled_images(metrics, warm, end)) if needs_images else None
    width, height = metrics["output_size"]
    for frame in range(warm, end):
        detections = supplied[frame]
        image = None
        if images is not None:
            tick = time.perf_counter()
            decoded_frame, image = next(images)
            decode_seconds += time.perf_counter()-tick
            require(decoded_frame == frame, "Source iterator frame mismatch")
        data = np.asarray([[*d[3], d[2], d[1]] for d in detections], dtype=np.float32).reshape(-1, 6)
        kwargs = {}
        if needs_images:
            kwargs["img"] = image
            monitor.frame_index = frame
        if embeddings is not None:
            kwargs["feats"] = np.asarray([embeddings[d[0]] for d in detections], dtype=np.float32).reshape(
                -1, appearance["embedding_dimension"])
            # Mirror the installed native masks, including float32 scores.
            expected_encoded += int(np.count_nonzero((data[:, 4] >= config["track_high_thresh"])
                                                     | ((data[:, 4] > config["track_low_thresh"])
                                                        & (data[:, 4] < config["track_high_thresh"]))))
        tick = time.perf_counter()
        result = tracker.update(Boxes(data, orig_shape=(height, width)), **kwargs)
        association_seconds += time.perf_counter()-tick
        if monitor:
            require(monitor.error is None and len(monitor.records) == frame-warm+1, "Native GMC failed or was bypassed")
        converted = tracker_rows(result, detections, frame, metrics)
        if frame >= start:
            rows.extend(converted)
        progress(name, frame-warm+1, end-warm, started)
    if images is not None:
        images.close()
    require(tracker.frame_id == end-warm, "Native update count differs from sampled-frame interval")
    if name == "D":
        require(encoded[0] == expected_encoded and encoded[0] > 0, "Appearance path did not consume expected rows")
    summary, tracks = describe(rows, original, supplied, start, end, metrics["output_fps"])
    write_csv(destination / "tracks.csv", TRACK_FIELDS, rows)
    write_csv(destination / "track_summary.csv", SUMMARY_FIELDS, tracks)
    write_csv(destination / "suppression.csv", SUPPRESSION_FIELDS,
              [r for r in decisions if warm <= r["output_frame"] < end])
    if monitor:
        write_csv(destination / "gmc.csv", GMC_FIELDS, monitor.records)
    before_render = time.perf_counter()-started
    render_seconds = render(metrics, rows, start, end, destination / "annotated.mp4", name) if args.render else None
    report = {**summary, "provenance": facts, "configuration": name, "tracker_config": config,
              "tracker": type(tracker).__name__, "effective_retention_frames": tracker.max_frames_lost,
              "effective_retention_seconds": tracker.max_frames_lost / metrics["output_fps"],
              "start_frame": start, "end_frame_exclusive": end, "pre_roll_start": warm,
              "dedup_iou": threshold, "dedup_center_limit": args.center_limit if threshold else None,
              "association_seconds_including_gmc": association_seconds,
              "gmc_native_seconds": monitor.native_seconds if monitor else None,
              "gmc_diagnostic_seconds": monitor.diagnostic_seconds if monitor else None,
              "association_fps_including_pre_roll": (end-warm)/max(association_seconds, 1e-9),
              "source_decode_seconds_including_pre_roll": decode_seconds,
              "seconds_before_render": before_render, "render_and_readback_seconds": render_seconds,
              "total_seconds": time.perf_counter()-started,
              "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "gmc_synthetic_translation": synthetic,
              "gmc": gmc_summary(monitor.records) if monitor else None,
              "appearance_rows_consumed": encoded[0] if name == "D" else 0,
              "appearance_ema_alpha": args.appearance_alpha if name == "D" else None,
              "tracks_csv_sha256": sha256(destination / "tracks.csv"),
              "appearance_manifest": appearance, "versions": {"ultralytics": version("ultralytics"),
                                                                 "opencv": cv2.__version__, "lap": version("lap")}}
    write_json(destination / "metrics.json", report)
    return report


def audit(args, metrics, original, facts):
    args.output_dir.mkdir(parents=True, exist_ok=False)
    rows, saved = baseline_rows(args.baseline, original, facts, metrics)
    summary, _ = describe(rows, original, original, 0, len(original), metrics["output_fps"])
    summary.update(provenance=facts, configuration="A-saved", start_frame=0, end_frame_exclusive=len(original),
                   pre_roll_start=0, effective_retention_frames=TRACKER_CONFIG["track_buffer"],
                   effective_retention_seconds=TRACKER_CONFIG["track_buffer"]/metrics["output_fps"],
                   tracker_config=TRACKER_CONFIG, association_seconds_including_gmc=saved["association_seconds"],
                   tracks_csv_sha256=sha256(args.baseline / "tracks.csv"),
                   render_and_readback_seconds=None, original_two_video_render_seconds=saved["render_two_videos_seconds"],
                   total_seconds=saved["tracking_experiment_seconds"])
    write_json(args.output_dir / "metrics.json", summary)
    matched = {r["detection_row"] for r in rows}
    variants = []
    for threshold in (.85, .90, .95):
        filtered, decisions = prepare_frames(original, threshold, args.center_limit)
        before = [len(duplicate_pairs(d, threshold)) for d in original]
        after = [len(duplicate_pairs(d, threshold)) for d in filtered]
        result = {"iou": threshold, "center_limit": args.center_limit,
                  "cross_role_pairs_before": sum(before), "cross_role_pairs_after": sum(after),
                  "frames_with_pairs_before": sum(v > 0 for v in before),
                  "frames_with_pairs_after": sum(v > 0 for v in after),
                  "suppressed_rows": len(decisions),
                  "suppressed_rows_matched_in_frozen_A": sum(r["removed_row"] in matched for r in decisions),
                  "both_rows_matched_in_frozen_A": sum(r["removed_row"] in matched and r["kept_row"] in matched
                                                      for r in decisions),
                  "suppressed_classes": Counter(r["removed_class_id"] for r in decisions),
                  "retained_classes": Counter(r["kept_class_id"] for r in decisions)}
        variants.append(result)
        write_csv(args.output_dir / f"suppression-{threshold:.2f}.csv", SUPPRESSION_FIELDS, decisions)
    write_json(args.output_dir / "preprocessing_metrics.json", variants)
    print(json.dumps({"baseline": summary, "preprocessing": variants}, indent=2), flush=True)


def compare(paths, destination):
    reports = [json.loads((path / "metrics.json").read_text()) for path in paths]
    key = ("provenance", "start_frame", "end_frame_exclusive", "pre_roll_start")
    require(all(all(report[k] == reports[0][k] for k in key) for report in reports),
            "Comparison requires identical provenance, interval and pre-roll")
    records = []
    for path, report in zip(paths, reports):
        records.append({"run": str(path), **{k: report.get(k) for k in (
            "configuration", "unique_track_ids", "associated_boxes", "original_human_boxes",
            "supplied_human_boxes", "suppressed_human_boxes", "association_yield_original",
            "association_yield_supplied", "tracks_with_gaps", "within_id_gap_count",
            "missing_frames_within_ids", "tracks_with_multiple_predicted_roles",
            "successive_observed_role_changes", "effective_retention_seconds",
            "association_seconds_including_gmc", "source_decode_seconds_including_pre_roll",
            "total_seconds", "render_and_readback_seconds", "peak_process_rss_bytes")},
            "median_observed_seconds": report["observed_seconds_per_track"]["median"],
            "median_span_seconds": report["span_seconds_per_track"]["median"]})
    require(not destination.exists(), f"Comparison already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_csv(destination, tuple(records[0]), records)
    print(json.dumps(records, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "audit"):
        sub = subs.add_parser(command)
        sub.add_argument("--phase1-dir", type=Path, default=DEFAULT_PHASE1)
        sub.add_argument("--output-dir", type=Path, required=True)
        sub.add_argument("--center-limit", type=float, default=.10)
    au = subs.choices["audit"]
    au.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    run = subs.choices["run"]
    run.add_argument("--configs", nargs="+", choices=CONFIGS, required=True)
    run.add_argument("--start", type=int, default=0)
    run.add_argument("--end", type=int)
    run.add_argument("--pre-roll-seconds", type=float, default=5)
    run.add_argument("--retention-seconds", type=float, default=3)
    run.add_argument("--high-threshold", type=float, default=.5)
    run.add_argument("--match-threshold", type=float, default=.85)
    run.add_argument("--dedup-iou", type=float, default=.90)
    run.add_argument("--gmc-method", choices=("sparseOptFlow", "orb", "ecc"), default="sparseOptFlow")
    run.add_argument("--gmc-check-every", type=int, default=10)
    run.add_argument("--proximity-threshold", type=float, default=.20)
    run.add_argument("--appearance-threshold", type=float, default=.90)
    run.add_argument("--appearance-alpha", type=float, default=.9, help="Per-update BoT-SORT appearance EMA weight")
    run.add_argument("--embeddings", type=Path)
    run.add_argument("--render", action="store_true")
    cmp = subs.add_parser("compare")
    cmp.add_argument("--runs", nargs="+", type=Path, required=True)
    cmp.add_argument("--output", type=Path, required=True)
    video = subs.add_parser("render", help="Render an existing replay without reassociating detections")
    video.add_argument("--phase1-dir", type=Path, default=DEFAULT_PHASE1)
    video.add_argument("--run", type=Path, required=True)
    video.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "compare":
        compare(args.runs, args.output)
        return
    if args.command == "render":
        require(args.output.suffix == ".mp4" and not args.output.exists(), "Choose a new .mp4 output")
        metrics, original, _ = load_phase1(args.phase1_dir)
        facts = provenance(args.phase1_dir, metrics)
        report = json.loads((args.run / "metrics.json").read_text())
        require(report["provenance"] == facts, "Replay provenance mismatch")
        require(sha256(args.run / "tracks.csv") == report["tracks_csv_sha256"], "Replay CSV changed")
        rows = read_validated_tracks(args.run / "tracks.csv", original, metrics, report)
        start, end = report["start_frame"], report["end_frame_exclusive"]
        require(0 <= start < end <= len(original) and all(start <= r["output_frame"] < end for r in rows),
                "Replay interval mismatch")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
            destination = Path(temp) / "annotated.mp4"
            elapsed = render(metrics, rows, start, end, destination, report["configuration"])
            destination.rename(args.output)
        print(json.dumps({"video": str(args.output), "frames": end-start, "render_seconds": elapsed}), flush=True)
        return
    require(0 <= args.center_limit <= .5, "Invalid center offset limit")
    metrics, original, _ = load_phase1(args.phase1_dir)
    facts = provenance(args.phase1_dir, metrics)
    if args.command == "audit":
        audit(args, metrics, original, facts)
        return
    require(len(set(args.configs)) == len(args.configs), "Duplicate configuration")
    require(0 < args.retention_seconds <= 30 and .25 < args.high_threshold <= .5
            and 0 < args.match_threshold <= 1 and .85 <= args.dedup_iou <= 1
            and 0 <= args.proximity_threshold <= 1 and 0 <= args.appearance_threshold <= 1
            and 0 < args.appearance_alpha < 1
            and args.gmc_check_every > 0, "Invalid tracking parameter")
    if "D" in args.configs:
        require(args.embeddings is not None, "D requires a verified appearance cache")
    start, end, warm = interval(args, metrics)
    os.environ["YOLO_CONFIG_DIR"] = str(Path(__file__).resolve().parents[1] / ".cache" / "ultralytics")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    require(version("ultralytics") == "8.4.254", "Tracker API must match the verified installed version")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in args.configs:
        require(not (args.output_dir/name).exists(), f"Output already exists: {args.output_dir/name}")
    for name in args.configs:
        print(f"Replay {name}, scoring [{start}, {end}), starting at {warm}", flush=True)
        with tempfile.TemporaryDirectory(dir=args.output_dir) as temp:
            destination = Path(temp)/"result"
            destination.mkdir()
            replay(name, args, metrics, original, facts, start, end, warm, destination)
            destination.rename(args.output_dir/name)
        print(f"Saved {args.output_dir/name}", flush=True)


if __name__ == "__main__":
    main()
