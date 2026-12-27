"""Pilot outputs and diagnostics. All predictions and geometry remain estimates."""
from collections import Counter, defaultdict
from itertools import groupby
from time import perf_counter

import cv2
import numpy as np

from map_pitch import color_for, map_positions, project, write_rows
from pitch_geometry import LINES, PERIOD, RETRY, visible_lines
from pitch_pilot import END, FRAMES, SIZE, SOURCE, START, TEAM, require, save, sha256
from pnl_model import PIN, SCALE, THRESHOLDS

CONFIG = dict(source_sha256=SOURCE, sampling_stride=3, image_size=list(SIZE), pitch_length_m=105,
              pitch_width_m=68, dimensions_verified=False, center_circle_radius_m=9.15,
              upstream=PIN, thresholds=THRESHOLDS, period=PERIOD, retry=RETRY)


def summary(values):
    data = [float(v) for v in values if v is not None and np.isfinite(v)]
    return dict(n=len(data), median=float(np.median(data)), p95=float(np.percentile(data, 95)),
                maximum=max(data)) if data else dict(n=0)


def spot_checks(i, h):
    # Approximate reads from half-scale original frames before any model inference.
    # Do not use these to choose or change H. The 1551 near point is occluded.
    circles = {1395: [(20, 350), (141, 335), (229, 317), (183, 272)],
               1551: [(685, 240), (785, 269)],
               1562: [(515, 248), (692, 263), (754, 260)]}
    intersections = {1551: [(868, 227)], 1562: [(638, 216), (635, 262)]}
    if i not in circles:
        return {}
    world = project(np.array(circles[i])*2, h)
    result = dict(circle_radial_residual_m=np.abs(np.linalg.norm(world, axis=1)-9.15).tolist())
    if i in intersections:
        xy = project(np.array(intersections[i])*2, h)
        result["halfway_circle_residual_m"] = np.linalg.norm(xy-np.array([[0, -9.15], [0, 9.15]])[:len(xy)], axis=1).tolist()
    return result


def observations(group, meta, i, h, info):
    rows = [dict(r) for r in group]
    map_positions(rows, meta, {i: h}, {i: info}, CONFIG)
    for r in rows:
        r.update(refined_role=r["class"], role_reason="detector",
                 role_uncertain=(bool(r["possible_role"]) or r["role_overlap"] == "True"
                                 or r["aggregate_status"] == "role_uncertain"),
                 refined_raw_team=r["raw_team"], refined_team=r["aggregated_team"],
                 refined_votes_team_1=r["votes_team_1"], refined_votes_team_2=r["votes_team_2"],
                 team_uncertain=r["uncertain"] == "True" or r["aggregated_team"] == "unknown",
                 calibration_valid=h is not None, calibration_confidence=info["confidence_band"],
                 calibration_reason=info.get("reason", ""), position_uncertain=(info["confidence_band"] != "moderate"
                                     or r["position_reliability"] != "local_estimate"))
    return rows


class Report:
    def __init__(self, name, meta):
        self.name, self.meta = name, meta
        self.rows, self.frames, self.matrices = [], [], []
        self.checks, self.steps, self.last = {}, [], {}
        self.runtime = Counter()
        self.memory = []
        self.render_s = 0.

    def record(self, i, group, h, stats, raw, step, age, elapsed):
        start = perf_counter()
        auto = raw is not None
        status = ("unavailable_calibration" if h is None else
                  "automatic_reference" if auto else "propagated_estimate")
        band = ("unavailable" if h is None else "moderate" if auto and
                stats["paint_within_10px"] >= .65 and stats["inlier_points"] >= 6 else "low")
        flow = {k: step.get(k) for k in ("matches", "inliers", "inlier_ratio", "median_residual_px",
                                          "median_motion_px", "local_scale", "accepted")}
        info = dict({**flow, **stats}, output_frame=i, source_frame=i*3, timestamp_ms=group[0]["timestamp_ms"],
                    status=status, confidence_band=band, anchor_distance_frames=age,
                    nearest_check_frame=None, center_x_px=None, center_y_px=None,
                    requested=auto, valid=h is not None, reason=stats.get("reason", ""))
        if h is not None:
            center = project([[0, 0]], np.linalg.inv(h))[0]
            if np.isfinite(center).all():
                info.update(center_x_px=center[0], center_y_px=center[1])
            if check := spot_checks(i, h):
                self.checks[str(i)] = check
        if auto:
            info.update(forward_s=raw["forward_s"], prediction_s=raw["prediction_s"])
            info.update(detected_points=len(raw["points"]), detected_lines=len(raw["lines"]))
            self.runtime["forward_s"] += raw["forward_s"]
            self.runtime["prediction_s"] += raw["prediction_s"]
            self.runtime["geometry_s"] += stats["geometry_s"]
            if raw["mps_driver_bytes"] is not None:
                self.memory.append(raw["mps_driver_bytes"])
        if self.name == "B":
            self.runtime["motion_s"] += step.get("seconds", 0.)
        rows = observations(group, self.meta, i, h, info)
        current = {r["track_id"]: np.array([r["pitch_x_m"], r["pitch_y_m"]]) for r in rows
                   if r["class"] == "player" and r["out_of_bounds"] is False and not r["clipped_foot_or_side"]}
        self.steps.extend(np.linalg.norm(current[k]-self.last[k]) for k in current.keys() & self.last.keys())
        self.last = current
        self.rows.extend(rows)
        self.frames.append(info)
        self.matrices.append(h)
        self.runtime["decision_and_mapping_s"] += elapsed + (perf_counter()-start)
        return rows, info

    def export(self, directory, provenance):
        directory.mkdir()
        save(directory/"calibration.json", dict(CONFIG, configuration=self.name, **provenance))
        save(directory/"homographies.json", self.matrices)
        write_rows(directory/"calibration_frames.csv", self.frames)
        write_rows(directory/"positions.csv", self.rows)
        fps = self.meta["output_fps"]
        n = len(self.frames)
        require(n == len(FRAMES), "Incomplete pilot")
        missing = [not f["valid"] for f in self.frames]
        outages = [len(list(g)) for bad, g in groupby(missing) if bad]
        mapped = [r for r in self.rows if r["pitch_x_m"] is not None]
        players = [r for r in mapped if r["class"] in ("player", "goalkeeper")]
        compute = sum(v for k, v in self.runtime.items() if k != "forward_s")
        stats = {key: summary(f.get(key) for f in self.frames) for key in
                 ("reprojection_px", "paint_median_px", "paint_within_10px", "reset_delta_m",
                  "flow_delta_m", "dense_delta_m", "detected_points", "detected_lines",
                  "solver_error_px", "forward_s", "geometry_s")}
        by_age = defaultdict(list)
        for f in self.frames:
            if f.get("dense_delta_m") is not None:
                by_age[str(f["anchor_distance_frames"])].append(f["dense_delta_m"])
        conditions = {}
        for label, predicate in {
            "fast_pan": lambda f: (f["median_motion_px"] or 0) >= 30,
            "scale_change": lambda f: abs((f["local_scale"] or 1)-1) >= .01,
            "few_points_on_request": lambda f: f["requested"] and f["detected_points"] < 6,
            "no_lines_on_request": lambda f: f["requested"] and not f["detected_lines"],
        }.items():
            subset = [f for f in self.frames if predicate(f)]
            conditions[label] = dict(frames=len(subset), valid=sum(f["valid"] for f in subset),
                                     paint_px=summary(f.get("paint_median_px") for f in subset))
        metrics = dict(conditions=conditions,
            configuration=self.name, processed_frames=n, start_frame=START, end_frame_exclusive=END,
            phase3a_metrics_sha256=sha256(TEAM/"metrics.json"), source_sha256=SOURCE,
            phase3a_predictions_sha256=sha256(TEAM/"team_predictions.csv"),
            calibration_config_sha256=sha256(directory/"calibration.json"),
            pitch_length_m_assumed=105, pitch_width_m_assumed=68, dimensions_verified=False,
            coordinate_convention="metres from center, x right, y near touchline, orientation assumed",
            tracked_observations=len(self.rows), mapped_observations=len(mapped),
            position_reliability_counts=Counter(r["position_reliability"] for r in self.rows),
            out_of_bounds_count=sum(r["out_of_bounds"] for r in mapped),
            mapped_players=len(players), outside_players=sum(r["out_of_bounds"] for r in players),
            outside_players_pct=(100*sum(r["out_of_bounds"] for r in players)/len(players) if players else None),
            extrapolated_count=sum(r["extrapolated_beyond_2x_circle"] for r in mapped),
            valid_frames=n-sum(missing), coverage_pct=100*(n-sum(missing))/n,
            rejected_frames=sum(missing), rejected_pct=100*sum(missing)/n,
            rejection_reasons=Counter(f["reason"] for f in self.frames if not f["valid"]),
            requests=sum(f["requested"] for f in self.frames),
            failed_requests=sum(f["requested"] and not f["valid"] for f in self.frames),
            triggers=Counter(f["trigger"] for f in self.frames if f.get("trigger")),
            status_counts=Counter(f["status"] for f in self.frames),
            outages_frames=outages, recovered=len(outages)-int(missing[-1]), still_missing=missing[-1],
            recovered_outage_seconds=summary(k/fps for k in (outages[:-1] if missing[-1] else outages)),
            consecutive_track_step_m=summary(self.steps), model_diagnostics=stats,
            dense_delta_by_age_m={k: summary(v) for k, v in by_age.items()},
            visual_spot_checks=self.checks, stage_seconds=self.runtime,
            estimated_compute_s=compute, estimated_90min_compute_hours=compute/n*fps*1.5,
            sampled_mps_driver_peak_bytes=max(self.memory, default=None), render_submit_s=self.render_s)
        save(directory/"metrics.json", metrics)
        return metrics


def render(frame, name, rows, info, raw, h):
    video = frame.copy()
    panel = np.full((SIZE[1], 600, 3), (32, 28, 23), np.uint8)
    offset = [300, 600]
    if h is not None:
        for line in visible_lines(h):
            cv2.polylines(video, [line], False, (0, 220, 255), 2, cv2.LINE_AA)
    if raw is not None:
        for v in raw["lines"].values():
            a, b = [np.int32(SCALE*[v["x_"+k], v["y_"+k]]) for k in ("1", "2")]
            cv2.line(video, a, b, (255, 255, 0), 2, cv2.LINE_AA)
        for v in raw["points"].values():
            cv2.drawMarker(video, np.int32(SCALE*[v["x"], v["y"]]), (255, 255, 0), cv2.MARKER_CROSS, 16, 3)
    cv2.rectangle(panel, (38, 430), (562, 770), (52, 87, 42), -1)
    for line in LINES:
        cv2.polylines(panel, [np.int32(line*5+offset)], False, (183, 201, 189), 1, cv2.LINE_AA)
    for row in rows:
        c = color_for(row)
        x, y, r, s = [round(float(row["det_"+k])) for k in ("x1", "y1", "x2", "y2")]
        cv2.rectangle(video, (x, y), (r, s), c, 2)
        tag = {"referee": "R", "goalkeeper": "GK"}.get(row["class"],
                {"team_1": "T1", "team_2": "T2", "unknown": "?"}[row["refined_team"]])
        label = tag+" "+row["track_id"]
        for color, thick in [((0, 0, 0), 4), (c, 2)]:
            cv2.putText(video, label, (x, y-4), 0, .58, color, thick, cv2.LINE_AA)
        if row["pitch_x_m"] is not None:
            xy = np.array([row["pitch_x_m"], row["pitch_y_m"]])*5 + offset
            if 8 < xy[0] < 592 and 405 < xy[1] < 795:
                cv2.drawMarker(panel, np.int32(xy), c, cv2.MARKER_TILTED_CROSS if row["out_of_bounds"]
                               else cv2.MARKER_DIAMOND if tag == "GK" else cv2.MARKER_SQUARE, 11, 3)
                cv2.putText(panel, row["track_id"], np.int32(xy+[6,-6]), 0, .42, (235, 235, 235), 1)
    paint = info.get("paint_within_10px")
    lines = [f"{name}   {float(info['timestamp_ms'])/1000:.2f} s    frame {info['output_frame']}",
             info["status"].upper(), info["reason"] or f"Confidence: {info['confidence_band']} / unverified",
             f"Reference age: {info['anchor_distance_frames']} samples",
             f"Paint within 10px: {paint:.0%}" if paint is not None else "No paint score",
             f"Points {len(raw['points'])} / lines {len(raw['lines'])}" if raw else "Flow only / no new detections"]
    for j, text in enumerate(lines):
        cv2.putText(panel, text, (30, 54+57*j), 0, .83,
                    (110, 120, 255) if h is None else (236, 234, 229), 2, cv2.LINE_AA)
    for j, text in enumerate(["Assumed 105 x 68 m / X outside", "Cyan: detected    Gold: projected",
                              "Blue T1   Red T2   Grey unknown", "GK diamond / R referee / IDs temporary"]):
        cv2.putText(panel, text, (30, 845+53*j), 0, .74, (225, 222, 209), 1, cv2.LINE_AA)
    return np.hstack((video, panel))
