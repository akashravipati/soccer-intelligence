"""Create offline dense identity review windows and score complete references."""

import argparse
import csv
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np

from track_clip import load_phase1, BOX_KEYS
from detect_clip import sha256
from tracking_experiments import (DEFAULT_PHASE1, iou_matrix, progress, provenance,
                                  require, sampled_images, write_json)

ROLES = {"player", "goalkeeper", "referee", "unknown"}
SCOPE = "all visible on-field players, goalkeepers and officials; no ball"


def prepare(args):
    metrics, frames, _ = load_phase1(args.phase1_dir)
    require(0 <= args.start < args.end <= metrics["processed_frames"], "Invalid annotation interval")
    require(not args.output_dir.exists(), "Annotation package already exists")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temp:
        out = Path(temp)/"result"
        out.mkdir()
        (out/"frames").mkdir()
        review = []
        for frame, image in sampled_images(metrics, args.start, args.end):
            filename = f"frames/{frame:06d}.jpg"
            require(cv2.imwrite(str(out/filename), image, [cv2.IMWRITE_JPEG_QUALITY, 94]), "Image write failed")
            observations = [{"detection_row": row, "suggested_role": metrics["classes"][str(cls)],
                             "confidence": score, "status": "pending", "reference_id": None, "role": None,
                             **dict(zip(BOX_KEYS, box))}
                            for row, cls, score, box in frames[frame]]
            review.append({"output_frame": frame, "source_frame": frame * metrics["sample_stride"],
                           "timestamp_ms": round(frame * metrics["sample_stride"] * 1000 / metrics["source_fps"], 3),
                           "image": filename, "reviewed": False, "observations": observations})
            progress("annotation frames", frame-args.start+1, args.end-args.start, started)
        package = {"schema_version": 1, "provenance": provenance(args.phase1_dir, metrics),
                   "start_frame": args.start, "end_frame_exclusive": args.end,
                   "scope": SCOPE, "frames": review}
        write_json(out/"reference-template.json", package)
        html = (Path(__file__).with_name("annotation_review.html")).read_text()
        (out/"annotation.html").write_text(html.replace("__DATA__", json.dumps(package).replace("<", "\\u003c")))
        out.rename(args.output_dir)
    print(f"Open {args.output_dir/'annotation.html'}; {args.end-args.start} frames, "
          f"{sum(len(f['observations']) for f in review)} detector suggestions.", flush=True)


def reference_rows(data):
    require(data["schema_version"] == 1, "Unknown annotation format")
    start, end = data["start_frame"], data["end_frame_exclusive"]
    require(type(start) is int and type(end) is int and 0 <= start < end, "Invalid reference interval")
    frames = data["frames"]
    require([f["output_frame"] for f in frames] == list(range(start, end)), "Reference frames incomplete")
    require(data["scope"] == SCOPE, "Unexpected label scope")
    width, height = data["provenance"]["output_size"]
    result = []
    for frame in frames:
        require(frame["reviewed"] is True, f"Frame {frame['output_frame']} has not been fully reviewed")
        reviewed, seen = [], set()
        for obs in frame["observations"]:
            require(obs["status"] in ("confirmed", "removed"), f"Unresolved box in frame {frame['output_frame']}")
            if obs["status"] == "removed":
                continue
            ident = obs["reference_id"]
            require(type(ident) is int and ident > 0 and ident not in seen and obs["role"] in ROLES,
                    f"Invalid or duplicate reference ID in frame {frame['output_frame']}")
            x1, y1, x2, y2 = map(float, (obs[k] for k in BOX_KEYS))
            require(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height, "Invalid reference box")
            seen.add(ident)
            reviewed.append((ident, [x1, y1, x2, y2]))
        result.append(reviewed)
    require(any(result), "No confirmed reference observations")
    return result


def metric_inputs(reference, predictions):
    require(len(reference) == len(predictions), "Metric frame count mismatch")
    gt_map = {ident: i for i, ident in enumerate(sorted({r[0] for frame in reference for r in frame}))}
    pred_map = {ident: i for i, ident in enumerate(sorted({r[0] for frame in predictions for r in frame}))}
    return {
        "num_timesteps": len(reference), "num_gt_ids": len(gt_map), "num_tracker_ids": len(pred_map),
        "num_gt_dets": sum(map(len, reference)), "num_tracker_dets": sum(map(len, predictions)),
        "gt_ids": [np.asarray([gt_map[r[0]] for r in frame], dtype=int) for frame in reference],
        "tracker_ids": [np.asarray([pred_map[r[0]] for r in frame], dtype=int) for frame in predictions],
        "similarity_scores": [iou_matrix([r[1] for r in gt], [r[1] for r in pred])
                              for gt, pred in zip(reference, predictions)],
    }


def score(args):
    data = json.loads(args.reference.read_text())
    reference = reference_rows(data)  # Refuse incomplete labels before importing TrackEval.
    start, end = data["start_frame"], data["end_frame_exclusive"]
    template = json.loads(args.template.read_text())
    for key in ("provenance", "start_frame", "end_frame_exclusive", "scope"):
        require(template[key] == data[key], f"Reference template differs: {key}")
    require(len(template["frames"]) == len(data["frames"]), "Reference template frame count differs")
    # Every original suggestion must have a recorded decision. Added boxes have null row.
    for f, before in zip(data["frames"], template["frames"]):
        require(f["output_frame"] == before["output_frame"], "Reference template frame differs")
        original = [o["detection_row"] for o in before["observations"]]
        reviewed = [o["detection_row"] for o in f["observations"] if o["detection_row"] is not None]
        require(sorted(original) == sorted(reviewed), "Reference lost detection suggestions")
    pred_metrics = json.loads((args.run/"metrics.json").read_text())
    require(data["provenance"] == pred_metrics["provenance"], "Reference and tracker provenance mismatch")
    require(pred_metrics["start_frame"] <= start and pred_metrics["end_frame_exclusive"] >= end,
            "Tracker does not cover the reference window")
    predictions = [[] for _ in reference]
    seen = set()
    fields = ["det_"+k for k in BOX_KEYS] if args.boxes == "measured" else BOX_KEYS
    tracks_path = args.tracks if args.tracks else args.run/"tracks.csv"
    require(sha256(tracks_path) == pred_metrics["tracks_csv_sha256"], "Tracker CSV changed")
    with tracks_path.open(newline="") as file:
        for row in csv.DictReader(file):
            frame = int(row["output_frame"])
            if not start <= frame < end:
                continue
            ident = int(row["track_id"])
            key = (frame, ident)
            coords = [float(row[k]) for k in fields]
            require(ident > 0 and key not in seen and np.isfinite(coords).all()
                    and coords[2] > coords[0] and coords[3] > coords[1], "Invalid tracker observation")
            seen.add(key)
            predictions[frame-start].append((ident, coords))
    inputs = metric_inputs(reference, predictions)
    from trackeval.metrics import HOTA, CLEAR, Identity
    hota = HOTA().eval_sequence(inputs)
    clear = CLEAR({"THRESHOLD": .5, "PRINT_CONFIG": False}).eval_sequence(inputs)
    identity = Identity({"THRESHOLD": .5, "PRINT_CONFIG": False}).eval_sequence(inputs)
    require(not args.output.exists(), "Evaluation already exists")
    report = {"reference_sha256": sha256(args.reference), "tracker_csv_sha256": sha256(tracks_path),
              "configuration": pred_metrics["configuration"], "source_provenance": data["provenance"],
              "start_frame": start, "end_frame_exclusive": end, "boxes": args.boxes,
              "ground_truth_ids": inputs["num_gt_ids"], "ground_truth_boxes": inputs["num_gt_dets"],
              "tracker_ids": inputs["num_tracker_ids"], "tracker_boxes": inputs["num_tracker_dets"],
              "iou_threshold_clear_identity": .5, "class_agnostic_human_evaluation": True,
              **{key: float(np.mean(hota[key])) for key in ("HOTA", "DetA", "AssA", "LocA")},
              **{key: float(identity[key]) for key in ("IDF1", "IDP", "IDR")},
              **{key: int(clear[key]) for key in ("IDSW", "Frag", "CLR_TP", "CLR_FP", "CLR_FN")},
              **{key: float(clear[key]) for key in ("CLR_Pr", "CLR_Re")}}
    write_json(args.output, report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--phase1-dir", type=Path, default=DEFAULT_PHASE1)
    prep.add_argument("--start", type=int, required=True)
    prep.add_argument("--end", type=int, required=True)
    prep.add_argument("--output-dir", type=Path, required=True)
    ev = sub.add_parser("score")
    ev.add_argument("--reference", type=Path, required=True)
    ev.add_argument("--template", type=Path, required=True)
    ev.add_argument("--run", type=Path, required=True)
    ev.add_argument("--tracks", type=Path, help="Use a verified external CSV, e.g. the frozen baseline")
    ev.add_argument("--boxes", choices=("measured", "estimated"), default="measured")
    ev.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
