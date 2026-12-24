"""Conservative offline stitching of short-window D tracklets from cached evidence."""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import time

import cv2
import lap
import numpy as np

from tracking_experiments import (load_embeddings, load_phase1, provenance, read_validated_tracks,
                                  sampled_images, require, sha256, write_json)


PROPOSAL_FIELDS = ("from_track_id", "to_track_id", "from_last_frame", "to_first_frame", "gap_frames",
                   "gap_seconds", "from_dominant_class", "to_dominant_class", "appearance_cosine",
                   "raw_endpoint_px", "gmc_endpoint_px",
                   "mean_player_height_px", "gmc_distance_heights", "spatial_allowance_heights",
                   "appearance_cost", "spatial_cost", "gap_cost", "total_cost",
                   "source_margin", "target_margin", "status", "decision_reason")
TRACK_FIELDS = ("stitched_id", "original_track_id", "component_length")


def unit_mean(vectors):
    value = np.asarray(vectors, dtype=np.float64).mean(axis=0)
    norm = np.linalg.norm(value)
    return None if not np.isfinite(norm) or norm < 1e-12 else value / norm


def dominant_class(rows):
    counts = defaultdict(int)
    for row in rows:
        counts[int(row["class_id"])] += 1
    return min(counts, key=lambda cls: (-counts[cls], cls))


def transform_point(point, start_frame, end_frame, warps):
    """Apply GMC frame transforms in chronological order from start to end."""
    value = np.asarray(point, dtype=np.float64)
    for frame in range(start_frame + 1, end_frame + 1):
        warp = warps.get(frame)
        if warp is None:
            return None
        value = warp[:, :2] @ value + warp[:, 2]
    return value


def candidate_evidence(a, b, features, warps, fps, max_gap):
    last, first = a[-1], b[0]
    gap = first["output_frame"] - last["output_frame"] - 1
    if gap < 0 or gap > max_gap:
        return None
    fa = unit_mean([features[r["detection_row"]] for r in a[-5:]])
    fb = unit_mean([features[r["detection_row"]] for r in b[:5]])
    pa = np.array([(last["det_x1"] + last["det_x2"]) / 2, last["det_y2"]])
    pb = np.array([(first["det_x1"] + first["det_x2"]) / 2, first["det_y2"]])
    warped = transform_point(pa, last["output_frame"], first["output_frame"], warps)
    if fa is None or fb is None or warped is None:
        return {"gap": gap, "valid": False, "reason": "missing_feature_or_gmc"}
    similarity = float(np.clip(fa @ fb, -1, 1))
    raw_px = float(np.linalg.norm(pb - pa))
    gmc_px = float(np.linalg.norm(pb - warped))
    height = max(1.0, (last["det_y2"]-last["det_y1"] + first["det_y2"]-first["det_y1"]) / 2)
    distance_heights = gmc_px / height
    # Broad motion allowance grows with elapsed samples because player speed is not known in pixels.
    allowance = .75 + .35 * (gap + 1)
    app_cost = (1 - similarity) / 2
    spatial_cost = min(1.0, distance_heights / allowance)
    gap_cost = gap / max(1, max_gap)
    total = .65 * app_cost + .25 * spatial_cost + .10 * gap_cost
    return {"gap": gap, "gap_seconds": gap / fps, "appearance": similarity, "raw_px": raw_px,
            "gmc_px": gmc_px, "height": height, "distance_heights": distance_heights,
            "allowance": allowance, "app_cost": app_cost, "spatial_cost": spatial_cost,
            "gap_cost": gap_cost, "cost": total, "valid": True}


def best_margin(cost, alternatives):
    other = sorted(float(c) for c in alternatives if np.isfinite(c))
    if not other:
        return 1.0
    best = other[0]
    if cost > best + 1e-9:
        return best - cost
    remaining = [value for value in other if value > best + 1e-9]
    return min(1.0, remaining[0] - best) if remaining else 1.0


def assign_stitches(track_ids, proposals, score_limit=.60, margin_limit=.05):
    """Conservative one-predecessor/one-successor assignment; chronology prevents cycles."""
    ids = sorted(track_ids)
    index = {track_id: i for i, track_id in enumerate(ids)}
    eligible = [p for p in proposals if p["status"] == "eligible" and p.get("gap_frames", 0) >= 0]
    outgoing = defaultdict(list)
    incoming = defaultdict(list)
    for p in eligible:
        outgoing[p["from_track_id"]].append(p["total_cost"])
        incoming[p["to_track_id"]].append(p["total_cost"])
    for p in eligible:
        if p["total_cost"] > score_limit:
            p["status"], p["decision_reason"] = "rejected_cost", "combined_cost_above_limit"
            continue
        p["source_margin"] = best_margin(p["total_cost"], outgoing[p["from_track_id"]])
        p["target_margin"] = best_margin(p["total_cost"], incoming[p["to_track_id"]])
        if min(p["source_margin"], p["target_margin"]) < margin_limit:
            p["status"], p["decision_reason"] = "rejected_ambiguous", "runner_up_cost_within_margin"
    candidates = [p for p in eligible if p["status"] == "eligible"]
    costs = np.full((len(ids), len(ids)), 1e6, dtype=np.float64)
    best = {}
    for p in candidates:
        key = (index[p["from_track_id"]], index[p["to_track_id"]])
        if p["total_cost"] < costs[key]:
            costs[key] = p["total_cost"]
            best[key] = p
    if candidates:
        _, x, _ = lap.lapjv(costs, extend_cost=True, cost_limit=score_limit, return_cost=True)
        chosen = {(ids[i], ids[j]) for i, j in enumerate(x) if j >= 0 and costs[i, j] <= score_limit}
    else:
        chosen = set()
    accepted = []
    for p in candidates:
        if (p["from_track_id"], p["to_track_id"]) in chosen:
            p["status"], p["decision_reason"] = "accepted", "one_to_one_assignment"
            accepted.append(p)
        else:
            p["status"], p["decision_reason"] = "rejected_one_to_one", "global_assignment_selected_other_edge"
    predecessor = {p["to_track_id"]: p["from_track_id"] for p in accepted}
    successor = {p["from_track_id"]: p["to_track_id"] for p in accepted}
    mapping = {}
    lengths = {}
    for track_id in ids:
        root = track_id
        while root in predecessor:
            root = predecessor[root]
        node, chain = root, []
        while True:
            chain.append(node)
            if node not in successor:
                break
            node = successor[node]
        for member in chain:
            mapping[member] = root
            lengths[member] = len(chain)
    return accepted, mapping, lengths


def gmc_warps(path, start, end):
    warps = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            frame = int(row["output_frame"])
            if start <= frame < end:
                matrix = np.array([[float(row[k]) for k in ("a00", "a01", "a02")],
                                   [float(row[k]) for k in ("a10", "a11", "a12")]], dtype=np.float64)
                require(np.isfinite(matrix).all() and abs(np.linalg.det(matrix[:, :2])) > 1e-8,
                        f"Invalid GMC transform at frame {frame}")
                warps[frame] = matrix
    return warps


def render_video(metrics, rows, output, title):
    by_frame = defaultdict(list)
    for row in rows:
        by_frame[row["output_frame"]].append(row)
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), metrics["output_fps"],
                             tuple(metrics["output_size"]))
    require(writer.isOpened(), "Video writer did not open")
    start, end = min(r["output_frame"] for r in rows), max(r["output_frame"] for r in rows) + 1
    try:
        for frame, image in sampled_images(metrics, start, end):
            for row in by_frame[frame]:
                sid, original_id = row["stitched_id"], row["track_id"]
                color = (int((sid * 67) % 220 + 30), int((sid * 131) % 220 + 30), int((sid * 197) % 220 + 30))
                x1, y1, x2, y2 = (int(round(row[k])) for k in ("x1", "y1", "x2", "y2"))
                cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
                label = f"S{sid}/D{original_id} {row['class']}"
                cv2.putText(image, label, (x1, max(14, y1-5)), cv2.FONT_HERSHEY_SIMPLEX,
                            .48, color, 2, cv2.LINE_AA)
            cv2.putText(image, f"{title} | frame {frame}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        .7, (255, 255, 255), 2, cv2.LINE_AA)
            writer.write(image)
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(output))
    count = 0
    try:
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            count += 1
    finally:
        cap.release()
    require(count == end-start, f"Annotated video has {count} frames, expected {end-start}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-dir", type=Path, default=Path("outputs/phase1-extended"))
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-gap-frames", type=int, default=11)
    parser.add_argument("--appearance-min", type=float, default=.86)
    parser.add_argument("--margin-min", type=float, default=.05)
    parser.add_argument("--cost-max", type=float, default=.60)
    args = parser.parse_args()
    started = time.perf_counter()
    require(not args.output_dir.exists(), f"Refusing to overwrite {args.output_dir}")
    metrics, original, _ = load_phase1(args.phase1_dir)
    facts = provenance(args.phase1_dir, metrics)
    report = json.loads((args.run_dir/"metrics.json").read_text())
    require(report["configuration"] == "D" and report["start_frame"] == 1339
            and report["end_frame_exclusive"] == 1450, "Expected the D pilot window [1339,1450)")
    require(report["provenance"] == facts and sha256(args.run_dir/"tracks.csv") == report["tracks_csv_sha256"],
            "D track CSV provenance or integrity mismatch")
    rows = read_validated_tracks(args.run_dir/"tracks.csv", original, metrics, report)
    needed = [r["detection_row"] for r in rows]
    features, manifest = load_embeddings(args.embeddings, facts, needed)
    warps = gmc_warps(args.run_dir/"gmc.csv", report["pre_roll_start"], report["end_frame_exclusive"])
    groups = defaultdict(list)
    for row in rows:
        groups[row["track_id"]].append(row)
    for group in groups.values():
        group.sort(key=lambda r: r["output_frame"])
    ids = sorted(groups)
    proposals = []
    for source in ids:
        for target in ids:
            if source == target:
                continue
            evidence = candidate_evidence(groups[source], groups[target], features, warps,
                                          metrics["output_fps"], args.max_gap_frames)
            if evidence is None:
                continue
            if not evidence["valid"]:
                proposal = {"from_track_id": source, "to_track_id": target,
                            "from_last_frame": groups[source][-1]["output_frame"],
                            "to_first_frame": groups[target][0]["output_frame"], "gap_frames": evidence["gap"],
                            "status": "rejected_data", "decision_reason": evidence["reason"]}
            else:
                ok_app = evidence["appearance"] >= args.appearance_min
                ok_space = evidence["distance_heights"] <= evidence["allowance"]
                source_role = dominant_class(groups[source])
                target_role = dominant_class(groups[target])
                role_ok = source_role == target_role
                if not role_ok:
                    status, reason = "rejected_role_conflict", "predicted_role_conflict"
                elif not ok_app:
                    status, reason = "rejected_gate", "appearance_below_min"
                elif not ok_space:
                    status, reason = "rejected_gate", "gmc_spatial_residual_above_allowance"
                else:
                    status, reason = "eligible", "passes_role_appearance_and_spatial_gates"
                proposal = {"from_track_id": source, "to_track_id": target,
                            "from_last_frame": groups[source][-1]["output_frame"],
                            "to_first_frame": groups[target][0]["output_frame"],
                            "gap_frames": evidence["gap"], "gap_seconds": evidence["gap_seconds"],
                            "from_dominant_class": source_role, "to_dominant_class": target_role,
                            "appearance_cosine": evidence["appearance"], "raw_endpoint_px": evidence["raw_px"],
                            "gmc_endpoint_px": evidence["gmc_px"], "mean_player_height_px": evidence["height"],
                            "gmc_distance_heights": evidence["distance_heights"],
                            "spatial_allowance_heights": evidence["allowance"],
                            "appearance_cost": evidence["app_cost"], "spatial_cost": evidence["spatial_cost"],
                            "gap_cost": evidence["gap_cost"], "total_cost": evidence["cost"],
                            "source_margin": "", "target_margin": "", "status": status,
                            "decision_reason": reason}
            proposals.append(proposal)
    eligible_count = sum(p["status"] == "eligible" for p in proposals)
    accepted, mapping, lengths = assign_stitches(ids, proposals, args.cost_max, args.margin_min)
    args.output_dir.mkdir(parents=True)
    stitched_rows = [{**r, "stitched_id": mapping[r["track_id"]],
                      "original_track_id": r["track_id"], "component_length": lengths[r["track_id"]]} for r in rows]
    with (args.output_dir/"stitched_tracks.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=tuple(rows[0]) + TRACK_FIELDS)
        writer.writeheader(); writer.writerows(stitched_rows)
    with (args.output_dir/"merge_proposals.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=PROPOSAL_FIELDS, extrasaction="ignore")
        writer.writeheader(); writer.writerows(proposals)
    video = args.output_dir/"annotated_stitched.mp4"
    render_video(metrics, stitched_rows, video, "Offline tracklet stitching")
    stitched_groups = defaultdict(list)
    for row in stitched_rows:
        stitched_groups[row["stitched_id"]].append(row)
    observed = [len(g) / metrics["output_fps"] for g in stitched_groups.values()]
    spans = [(max(r["output_frame"] for r in g)-min(r["output_frame"] for r in g)+1)
             / metrics["output_fps"] for g in stitched_groups.values()]
    internal_gaps = sum(max(r["output_frame"] for r in g)-min(r["output_frame"] for r in g)+1-len(g)
                        for g in stitched_groups.values())
    mixed_role = sum(len({r["class_id"] for r in g}) > 1 for g in stitched_groups.values())
    duration_stats = lambda values: {k: float(v) for k, v in zip(("min", "median", "p95", "max"),
                         np.quantile(values, [0, .5, .95, 1]))}
    accepted_evidence = [{k: p.get(k) for k in PROPOSAL_FIELDS} for p in accepted]
    statuses = defaultdict(int)
    for proposal in proposals:
        statuses[proposal["status"]] += 1
    result = {"baseline_run": str(args.run_dir), "baseline_tracks_sha256": sha256(args.run_dir/"tracks.csv"),
              "appearance_cache_sha256": manifest["files"], "processed_frames": report["processed_frames"],
              "baseline_tracklets": len(ids), "chronological_candidate_pairs": len(proposals),
              "eligible_before_assignment": eligible_count,
              "accepted_merges": len(accepted), "stitched_id_count": len(set(mapping.values())),
              "proposal_status_counts": dict(statuses),
              "observations_preserved": len(stitched_rows), "max_gap_frames": args.max_gap_frames,
              "observed_seconds_per_stitched_id": duration_stats(observed),
              "span_seconds_per_stitched_id": duration_stats(spans),
              "missing_samples_within_stitched_spans": int(internal_gaps),
              "stitched_ids_with_multiple_roles": int(mixed_role),
              "appearance_min_cosine": args.appearance_min, "minimum_ambiguity_margin": args.margin_min,
              "combined_cost_max": args.cost_max, "accepted_merge_evidence": accepted_evidence,
              "limitations": ["No manually verified identity ground truth; merge accuracy is unknown.",
                              "Pixel motion allowance is an uncalibrated heuristic despite GMC compensation.",
                              "No detector or embedding inference was performed."],
              "elapsed_seconds_including_video_render": time.perf_counter()-started}
    write_json(args.output_dir/"metrics.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
