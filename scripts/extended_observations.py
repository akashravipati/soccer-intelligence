"""Full-recording D-p10-a80 inputs for the reviewed keeper and outfield baseline."""
import csv
import json
from pathlib import Path

import cv2
import numpy as np

from classify_teams import (BOX_KEYS, FEATURE_SCALE, TEAMS, jersey_feature, load_inputs,
                            predict_and_vote, write_predictions)
from keeper_context import ROLES, assign, ball_direction, infer_ends, views
from pitch_pilot import DETECT, SIZE, SOURCE, TEAM, TRACK, cached, require, sha256
from track_clip import load_phase1
from tracking_experiments import provenance, sampled_images

FULL = Path("outputs/extended-tracking/D")
EMBED = Path("outputs/extended-osnet")
PILOT = Path("outputs/team-pilot-osnet-25s")
FEATURES = Path("outputs/extended-cache/jerseys.json")


def read(path):
    return json.loads(path.read_text())


def validate_source(meta):
    require(meta["source_sha256"] == SOURCE and meta["processed_frames"] == 3538
            and tuple(meta["output_size"]) == SIZE and meta["sample_stride"] == 3
            and abs(meta["output_fps"] - 11.15877) < .0001, "Expected match_extended at stride 3")
    require(read(ROLES/"metrics.json")["provenance"] == provenance(DETECT, meta),
            "Role feature cache mismatch")


def jerseys(meta, detections):
    """Cache missing crop quality and Lab fields. No vote history or images in the cache."""
    validate_source(meta)
    identity = [provenance(DETECT, meta), sha256(Path(__file__).with_name("classify_teams.py")),
                cv2.__version__, np.__version__]

    def extract():
        result = {}
        for i, image in sampled_images(meta, 0, len(detections)):
            for key, cls, _, box in detections[i]:
                p = {"detection_row": key, "class": meta["classes"][str(cls)],
                     **dict(zip(("det_"+k for k in BOX_KEYS), box))}
                item = jersey_feature(image, p, detections[i], meta["classes"])
                item.pop("crop")
                result[str(key)] = item
            if i % 500 == 0:
                print(f"Jersey features {i}/{len(detections)}", flush=True)
        return result

    features = cached(FEATURES, identity, extract)
    require(len(features) == sum(map(len, detections)), "Incomplete jersey evidence")
    return features


def validate_tracker(meta, report, detections):
    validate_source(meta)
    pilot = read(TRACK/"metrics.json")
    appearance = report["appearance_manifest"]
    require(report["configuration"] == "D" and report["tracker_config"] == pilot["tracker_config"]
            and report["appearance_ema_alpha"] == pilot.get("appearance_ema_alpha", .9)  # Native default in 8.4.254
            and report["start_frame"] == report["pre_roll_start"] == 0
            and report["end_frame_exclusive"] == len(detections)
            and report["dedup_iou"] is None and report["appearance_rows_consumed"] > 0,
            "Expected continuous D-p10-a80 from frame zero")
    require(appearance == read(EMBED/"manifest.json")
            and appearance["provenance"] == provenance(DETECT, meta)
            and appearance["detection_count"] == sum(map(len, detections))
            and appearance["reused_embeddings"] == read(PILOT/"manifest.json")["detection_count"]
            and all(appearance[k] == pilot["appearance_manifest"][k] for k in
                    ("checkpoint_sha256", "preprocessing", "precision", "device", "embedding_dimension"))
            and all(sha256(EMBED/name) == digest for name, digest in appearance["files"].items()),
            "Unexpected OSNet cache")


def classify(meta, detections, tracks):
    features = jerseys(meta, detections)
    spec = read(TEAM/"metrics.json")
    require(spec["phase1_detections_sha256"] == sha256(DETECT/"detections.csv")
            and spec["feature_scale"] == FEATURE_SCALE.tolist() and spec["conservative_current_color_gate"],
            "Expected fixed pilot team classifier")
    rows = []
    for i, frame in enumerate(detections):
        matched = {r["detection_row"]: r for r in tracks[i]}
        for key, cls, confidence, box in frame:
            p = matched.get(key)
            if p is None:
                p = dict(output_frame=i, source_frame=3*i, timestamp_ms=round(i*1000/meta["output_fps"], 3),
                         track_id=None, detection_row=key, class_id=cls, confidence=confidence,
                         **{"class": meta["classes"][str(cls)]},
                         **dict(zip(("det_"+k for k in BOX_KEYS), box)))
            item = features.pop(str(key))
            if item["feature"] is not None:
                item["feature"] = np.array(item["feature"], dtype=np.float32)
            rows.append(dict(p, **item, fit_sample=False))
    centers = np.asarray([spec["centroids_lab"][t] for t in TEAMS])*FEATURE_SCALE
    limits = [spec["distance_limits"][t] for t in TEAMS]
    refs = {k: np.asarray(v)*FEATURE_SCALE for k, v in spec["role_reference_lab"].items()}
    predict_and_vote(rows, centers, limits, refs, conservative=True)
    return rows


def prepare(folder):
    meta, _, report, detections, tracks = load_inputs(DETECT, FULL)
    validate_tracker(meta, report, detections)
    predictions = folder/"team_predictions.csv"
    write_predictions(predictions, classify(meta, detections, tracks))
    # Read the same CSV types as the 25-second baseline. Only use cached color cues,
    # never the earlier mixed ByteTrack/D identifiers, historical votes or role decisions.
    groups = {i: [] for i in range(len(tracks))}
    people = {i: [] for i in groups}
    with predictions.open() as file, (ROLES/"roles.csv").open() as source:
        for row, old in zip(csv.DictReader(file), csv.DictReader(source), strict=True):
            require(all(row[k] == old[k] for k in ("output_frame", "detection_row", "class"))
                    and all(float(row["det_"+k]) == float(old["det_"+k]) for k in BOX_KEYS)
                    and row["raw_team"] == old["baseline_raw_team"], "Color or detection mismatch")
            if not row["track_id"]:
                continue
            i = int(row["output_frame"])
            groups[i].append(row)
            xy = np.array([(float(row["det_x1"])+float(row["det_x2"]))/4, float(row["det_y2"])/2])
            people[i].append(dict(row, frame=i, xy=xy, baseline_raw_team=row["raw_team"],
                                  baseline_aggregated_team=row["aggregated_team"],
                                  **{k: old[k] for k in ("color_role", "role_lab_l_scaled",
                                                        "role_lab_a", "role_lab_b")}))
    require(sum(map(len, groups.values())) == report["associated_boxes"], "Missing track rows")
    goals = views(meta)
    fps = meta["output_fps"]
    period = infer_ends(people, goals, 0, len(groups), fps)
    period["ball_motion_after_proximity"] = ball_direction(people, 0, len(groups), fps)
    decisions, evidence = assign(people, goals, period, fps)
    return meta, groups, list(map(len, detections)), decisions, dict(
        period=period, evidence=evidence, decisions=decisions, views=goals)


if __name__ == "__main__":
    meta, detections, _ = load_phase1(DETECT)
    print("Jerseys verified", len(jerseys(meta, detections)))
