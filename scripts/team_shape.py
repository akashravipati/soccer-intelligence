"""Visible outfield shape in the image plane, using only the frozen 25-second pilot."""
from collections import Counter
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from classify_teams import TEAMS, read_csv
from map_pitch import write_rows
from pitch_pilot import (DETECT, END, FRAMES, SIZE, SOURCE, START, TEAM, TRACK,
                         images, inputs, require, save, sha256)

DEST = Path("outputs/team-shape-25s")
CONTEXT_DEST = Path("outputs/team-shape-keepers-25s")
PANEL = 500
VIDEO_SIZE = (SIZE[0]+PANEL, SIZE[1])
COLORS = {"team_1": (255, 174, 46), "team_2": (86, 83, 255), "unknown": (205, 209, 214)}
INK, TEXT, MUTED = (28, 21, 16), (245, 245, 245), (193, 178, 162)
KEEPER = (255, 255, 255)


def image_feet(row, size):
    """Bottom center of detector box in the sampled image, origin at upper left."""
    x1, y1, x2, y2 = (float(row["det_"+k]) for k in ("x1", "y1", "x2", "y2"))
    w, h = size
    require(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h, "Invalid detector box")
    return ((x1+x2)/2)/w, y2/h


def shape(points):
    """Geometry in the caller's coordinate system. Missing spread and hulls stay null."""
    result = dict(n=len(points), center_x=None, center_y=None, span_x=None, span_y=None,
                  sd_x=None, sd_y=None, hull_area=None, hull=None)
    if not points:
        return result
    xy = np.asarray(points, dtype=float)
    require(xy.shape == (len(points), 2) and np.isfinite(xy).all(), "Invalid positions")
    result["center_x"], result["center_y"] = xy.mean(axis=0)
    if len(xy) >= 2:
        result["span_x"], result["span_y"] = np.ptp(xy, axis=0)
        result["sd_x"], result["sd_y"] = xy.std(axis=0)
    if len(xy) >= 3:
        hull = cv2.convexHull(xy.astype(np.float32))
        area = cv2.contourArea(hull)
        if area > 1e-9:
            result.update(hull=hull.reshape(-1, 2).tolist(), hull_area=area)
    return result


def analyze(rows, size=SIZE, decisions=None):
    """Keep all observations, separating team assignment from eligibility for shape."""
    people = []
    for row in rows:
        role = row["class"]
        if decisions is not None:
            decision = decisions.get(row["detection_row"], {})
            role = decision.get("role", role)
            team = decision.get("team", row["aggregated_team"] if role == "player" else "unknown")
            row = dict(row, final_role=role, final_team=team,
                       baseline_aggregated_team=row["aggregated_team"],
                       keeper_team=team if role == "goalkeeper" else "unknown",
                       keeper_end=decision.get("side"),
                       keeper_confidence=decision.get("confidence", "unknown"),
                       keeper_reason=decision.get("reason", ""),
                       keeper_candidate=row["class"] == "player" and role == "goalkeeper")
            if role == "player" and row["class"] == "goalkeeper":
                row.update(aggregated_team=team, uncertain="True")
        # Outfield votes are not goalkeeper team evidence. Mask labels only on
        # this observation, preserving the original cache and other track rows.
        if role == "goalkeeper" or (row["class"] == "goalkeeper" and role == "referee"):
            row = dict(row, raw_team="unknown", nearest_team="unknown",
                       cumulative_majority="unknown", aggregated_team="unknown",
                       uncertain="True")
        team = row["aggregated_team"]
        require(team in (*TEAMS, "unknown") and role in ("player", "referee", "goalkeeper"),
                "Unexpected label")
        x, y = image_feet(row, size)
        uncertain = row["uncertain"] == "True"
        if role != "player":
            reason = role
        elif row["possible_role"] or row["role_overlap"] == "True":
            reason = "ambiguous_role"
        elif team == "unknown":
            reason = "unknown_team"
        elif uncertain:
            reason = "uncertain_assignment"
        elif row["edge_box"] == "True":
            reason = "edge_box"
        else:
            reason = ""
        people.append(dict(row, x_norm=x, y_norm=y, shape_exclusion=reason,
                           dx_from_team_center=None, dy_from_team_center=None))
    roles = Counter(p.get("final_role", p["class"]) for p in people)
    players = [p for p in people if p.get("final_role", p["class"]) == "player"]
    teams = {}
    for team in TEAMS:
        assigned = [p for p in players if p["aggregated_team"] == team]
        stats = shape([(p["x_norm"], p["y_norm"]) for p in assigned if not p["shape_exclusion"]])
        teams[team] = dict(stats, assigned=len(assigned),
                           uncertain_assigned=sum(p["uncertain"] == "True" for p in assigned))
        if stats["n"]:
            for p in assigned:
                p["dx_from_team_center"] = p["x_norm"]-stats["center_x"]
                p["dy_from_team_center"] = p["y_norm"]-stats["center_y"]
    n = len(players)
    known = sum(t["assigned"] for t in teams.values())
    used = sum(t["n"] for t in teams.values())
    counts = dict(player_rows=n, assigned=known, unknown=n-known, shape_used=used,
                  uncertain_assigned=sum(t["uncertain_assigned"] for t in teams.values()),
                  ambiguous_role=sum(p["shape_exclusion"] == "ambiguous_role" for p in players),
                  referees=roles["referee"], goalkeepers=roles["goalkeeper"],
                  classification_coverage=known/n if n else None, shape_coverage=used/n if n else None)
    for team, t in teams.items():
        counts[team+"_assigned"] = t["assigned"]
        counts[team+"_used"] = t["n"]
    if decisions is not None:
        counts["keeper_candidates"] = sum(p["keeper_candidate"] for p in people)
        for team in (*TEAMS, "unknown"):
            counts["keeper_"+team] = sum(p["keeper_team"] == team for p in people
                                         if p["final_role"] == "goalkeeper")
    return counts, teams, people


def text(im, label, x, y, scale=.7, color=TEXT, weight=1):
    cv2.putText(im, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, weight, cv2.LINE_AA)


def pixel(x, y):
    return round(x*SIZE[0]), round(y*SIZE[1])


def draw_keeper(frame, x, y, person):
    """Use only separate goalkeeper evidence. Keep the diamond visible over the hull."""
    team = person.get("keeper_team", "unknown")
    label = "GK  |  Team unknown"
    if team in TEAMS:
        label = f"GK  |  T{team[-1]} defends {person['keeper_end']}  |  {person['keeper_confidence']}"
    (w, h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .65, 2)
    left = max(8, min(x-w//2, frame.shape[1]-w-8))
    bottom = y+20+h if y+28+h+baseline < frame.shape[0] else y-22
    cv2.rectangle(frame, (left-7, bottom-h-6), (left+w+7, bottom+baseline+4), INK, -1)
    text(frame, label, left, bottom, .65, KEEPER, 2)
    for thickness, color in ((10, INK), (6, COLORS[team] if team in TEAMS else KEEPER)):
        cv2.drawMarker(frame, (x, y), color, cv2.MARKER_DIAMOND, 24, thickness, cv2.LINE_AA)


def draw_field(frame, teams, people):
    for team, t in teams.items():
        if t["hull"]:
            outline = np.rint(np.array(t["hull"])*SIZE).astype(np.int32)
            layer = frame.copy()
            cv2.fillConvexPoly(layer, outline, COLORS[team])
            cv2.addWeighted(frame, .84, layer, .16, 0, dst=frame)
            cv2.polylines(frame, [outline], True, COLORS[team], 4, cv2.LINE_AA)
    for p in people:
        x, y = pixel(p["x_norm"], p["y_norm"])
        if p.get("final_role", p["class"]) == "goalkeeper":
            continue
        if p.get("final_role", p["class"]) == "referee":
            text(frame, "REF", x-17, y+21, .6, INK, 4)
            text(frame, "REF", x-17, y+21, .6, TEXT, 1)
            continue
        c = COLORS[p["aggregated_team"]]
        uncertain = bool(p["shape_exclusion"])
        cv2.circle(frame, (x, y), 10, INK, 6 if uncertain else -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 9, c, 3 if uncertain else -1, cv2.LINE_AA)
    for team, t in teams.items():
        if t["n"]:
            pt = pixel(t["center_x"], t["center_y"])
            for thickness, color in [(9, INK), (5, COLORS[team])]:
                cv2.drawMarker(frame, pt, color, cv2.MARKER_CROSS, 36, thickness, cv2.LINE_AA)
            cv2.circle(frame, pt, 4, TEXT, -1, cv2.LINE_AA)
    for p in people:
        if p.get("final_role", p["class"]) == "goalkeeper":
            draw_keeper(frame, *pixel(p["x_norm"], p["y_norm"]), p)


def pct(value):
    return f"{value:.0%}" if value is not None else "--"


def panel(frame, teams, timeline, index):
    im = np.full((SIZE[1], PANEL, 3), INK, np.uint8)
    stamp = float(frame["timestamp_ms"])/1000
    text(im, "VISIBLE OUTFIELD", 28, 52, 1.05, TEXT, 2)
    text(im, f"{int(stamp//60):02d}:{stamp%60:05.2f}   /   Frame {frame['output_frame']}", 30, 94, .77, MUTED)
    for j, team in enumerate(TEAMS):
        t, c, top = teams[team], COLORS[team], 126+204*j
        cv2.rectangle(im, (24, top), (476, top+185), (47, 37, 29), -1)
        cv2.rectangle(im, (24, top), (30, top+185), c, -1)
        text(im, f"TEAM {j+1}", 48, top+44, .88, c, 2)
        text(im, f"{t['assigned']} assigned   /   {t['n']} used", 203, top+43, .66)
        text(im, f"Center     x {pct(t['center_x'])}     y {pct(t['center_y'])}", 48, top+88)
        text(im, f"Span        x {pct(t['span_x'])}     y {pct(t['span_y'])}", 48, top+124)
        label = f"Hull   {t['hull_area']:.1%} of image" if t["hull"] else "Hull unavailable"
        text(im, label, 48, top+163, .65, MUTED)
    text(im, "ASSIGNED PLAYERS", 30, 567, .69, TEXT, 2)
    top_count = max(10, max(t[k+"_assigned"] for t in timeline for k in TEAMS))
    for value in (0, top_count//2, top_count):
        y = 719-round(120*value/top_count)
        cv2.line(im, (66, y), (466, y), (70, 58, 48))
        text(im, str(value), 28, y+5, .53, MUTED)
    for team in TEAMS:
        path = np.array([(66+round(400*j/(len(timeline)-1)),
                          719-round(120*t[team+"_assigned"]/top_count))
                         for j, t in enumerate(timeline[:index+1])], np.int32)
        cv2.polylines(im, [path], False, COLORS[team], 2, cv2.LINE_AA)
        cv2.circle(im, path[-1], 5, COLORS[team], -1, cv2.LINE_AA)
    text(im, "02:00", 60, 747, .55, MUTED)
    text(im, "02:25", 412, 747, .55, MUTED)
    text(im, f"Team coverage    {frame['assigned']}/{frame['player_rows']}   {pct(frame['classification_coverage'])}",
         28, 800, .78, TEXT, 2)
    text(im, f"Unknown   {frame['unknown']}      Uncertain assigned   {frame['uncertain_assigned']}", 29, 841, .65)
    text(im, "Solid = used     Ring = excluded", 29, 892, .68, MUTED)
    hint = "GK team estimated    + = centroid" if "keeper_candidates" in frame else "Gray = unknown     + = centroid"
    text(im, hint, 29, 928, .68, MUTED)
    cv2.line(im, (28, 954), (470, 954), (70, 58, 48))
    text(im, "APPROXIMATE IMAGE SPACE", 29, 997, .74, (128, 210, 255), 2)
    text(im, "Partial view / perspective-dependent", 29, 1038, .65, MUTED)
    return im


def render(meta, records, timeline, path):
    fps = meta["output_fps"]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, VIDEO_SIZE)
    try:
        require(writer.isOpened(), "Cannot create MP4")
        for j, (i, image) in enumerate(images(meta)):
            require(i == START+j and i in records, "Video alignment failure")
            _, teams, people = records[i]
            draw_field(image, teams, people)
            writer.write(np.hstack((image, panel(timeline[j], teams, timeline, j))))
    finally:
        writer.release()
    capture = cv2.VideoCapture(str(path))
    try:
        require(capture.isOpened() and abs(capture.get(cv2.CAP_PROP_FPS)-fps) < .01, "FPS mismatch")
        for _ in FRAMES:
            ok, image = capture.read()
            require(ok and image.shape[:2] == VIDEO_SIZE[::-1], "Missing or invalid video frame")
        require(not capture.grab(), "Extra video frames")
    finally:
        capture.release()


def main(use_context=False, dest=None):
    dest = dest or (CONTEXT_DEST if use_context else DEST)
    require(not dest.exists(), f"Preserving existing {dest}")
    start = perf_counter()
    meta, groups, _ = inputs()
    analysis_start = perf_counter()
    decisions = None
    if use_context:
        from keeper_context import context
        decisions, evidence = context(meta, groups)
    records = {i: analyze(groups[i], decisions=decisions) for i in FRAMES}
    timeline, team_rows, people = [], [], []
    for i, (counts, teams, rows) in records.items():
        key = {k: rows[0][k] for k in ("output_frame", "source_frame", "timestamp_ms")}
        timeline.append({**key, **counts})
        for name, t in teams.items():
            team_rows.append({**key, "team": name, **t, "hull": json.dumps(t["hull"]) if t["hull"] else None})
        people.extend(rows)
    totals = Counter()
    for row in timeline:
        totals.update({k: v for k,v in row.items() if isinstance(v, int)})
    summary = dict(source_sha256=SOURCE, source=meta["source"], start_frame=START, end_exclusive=END,
                   sampled_fps=meta["output_fps"], frames=len(timeline), observations=len(people),
                   sampled_size=SIZE, coordinate_space="normalized_image_xy_top_left_right_down",
                   limitation="Approximate, perspective-dependent, visible subset only. No physical distances.",
                   inputs={str(p): sha256(p) for p in
                           (DETECT/"detections.csv", TRACK/"tracks.csv", TEAM/"team_predictions.csv")},
                   totals=totals, classification_coverage=totals["assigned"]/totals["player_rows"],
                   shape_coverage=totals["shape_used"]/totals["player_rows"],
                   teams={name: dict(mean_assigned=totals[name+"_assigned"]/len(timeline),
                                     hull_frames=sum(r["hull"] is not None for r in team_rows if r["team"] == name))
                          for name in TEAMS}, analysis_s=perf_counter()-analysis_start)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        if use_context:
            from evaluate_keepers import compare
            report = compare(decisions, meta)
            save(folder/"keeper_evaluation.json", report)
            summary["keeper_evaluation_sha256"] = sha256(folder/"keeper_evaluation.json")
            evidence["decisions"] = decisions
            save(folder/"keeper_evidence.json", evidence)
            summary["keeper_evidence_sha256"] = sha256(folder/"keeper_evidence.json")
            summary["defending_teams"] = evidence["period"]["mapping"]
            summary["defending_confidence"] = evidence["period"]["confidence"]
        for name, rows in (("frames", timeline), ("teams", team_rows), ("players", people)):
            write_rows(folder/f"{name}.csv", rows)
            require(len(read_csv(folder/f"{name}.csv")) == len(rows), "CSV count mismatch")
        render(meta, records, timeline, folder/"visible_shape.mp4")
        summary.update(total_s=perf_counter()-start, video_frames_verified=len(FRAMES))
        save(folder/"summary.json", summary)
        require(not dest.exists(), "Destination already exists")
        folder.rename(dest)
        print(dest, summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keeper-context", action="store_true", help="Use segment-level defending-end evidence")
    parser.add_argument("--output-dir", type=Path, help="New directory for this run")
    args = parser.parse_args()
    main(args.keeper_context, args.output_dir)
