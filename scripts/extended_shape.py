"""Build a local, video-free image-space report for match_extended."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate_keepers import metrics
from evaluate_person_annotations import evaluate, validate_reference
from extended_observations import (DETECT, EMBED, FEATURES, FULL, ROLES, TEAM, TEAMS,
                                   prepare, read, require, sha256)
from map_pitch import write_rows
from pitch_pilot import save
from team_shape import analyze

DEST = Path("outputs/extended-shape")
TEMPLATE = Path(__file__).with_name("shape_dashboard.html")
SPATIAL = ("center_x", "center_y", "span_x", "span_y", "sd_x", "sd_y", "hull_area")
COUNTS = ("assigned", "n", "uncertain_assigned", "keepers")
GLOBAL = ("player_rows", "assigned", "unknown", "uncertain_assigned", "shape_used",
          "goalkeepers", "referees", "detections", "tracked")
NOTE = ("Perspective-dependent image space only. Coordinates are fractions of the image from "
        "top left, right and down. Hull area is a fraction of the frame. No physical distances.")


def ratio(a, b):
    return a/b if b else None


def summarize(rows, global_counts=False):
    keys = GLOBAL if global_counts else COUNTS
    result = {"frames": len(rows)}
    for key in keys:
        total = sum(row[key] for row in rows)
        result[key+"_total"] = total
        result[key+"_mean"] = ratio(total, len(rows))
    result["uncertainty_rate"] = ratio(result["uncertain_assigned_total"], result["assigned_total"])
    if global_counts:
        result["classification_coverage"] = ratio(result["assigned_total"], result["player_rows_total"])
        result["shape_coverage"] = ratio(result["shape_used_total"], result["player_rows_total"])
        result["tracking_yield"] = ratio(result["tracked_total"], result["detections_total"])
    else:
        for key in SPATIAL:
            available = [r[key] for r in rows if r[key] is not None]
            result[key+"_mean"] = ratio(math.fsum(available), len(available))
            result[key+"_frames"] = len(available)
    return result


def rolling(frames, teams, fps):
    """Trailing (t-5s, t], clipped at zero, with no rounded timestamp comparisons."""
    width = math.ceil(fps*5)
    result = []
    for i, f in enumerate(frames):
        start = max(0, i+1-width)
        window = slice(start, i+1)
        row = dict(output_frame=i, timestamp_ms=f["timestamp_ms"], first_frame=start,
                   partial=i/fps < 5, **summarize(frames[window], True))
        for team in TEAMS:
            row.update({team+"_"+key: val for key, val in summarize(teams[team][window]).items()})
        result.append(row)
    return result


def calculate(meta, groups, detections, decisions):
    frames, players = [], []
    teams = {t: [] for t in TEAMS}
    for i in range(meta["processed_frames"]):
        time = dict(output_frame=i, source_frame=i*meta["sample_stride"],
                    timestamp_ms=round(i*1000/meta["output_fps"], 3))
        counts, shapes, people = analyze(groups[i], decisions=decisions)
        players.extend(people)
        frames.append(dict(**time, **counts, detections=detections[i], tracked=len(people),
                           tracking_yield=ratio(len(people), detections[i]),
                           uncertainty_rate=ratio(counts["uncertain_assigned"], counts["assigned"])))
        for t in TEAMS:
            s = shapes[t]
            teams[t].append(dict(**time, team=t, **s, keepers=counts["keeper_"+t],
                                 uncertainty_rate=ratio(s["uncertain_assigned"], s["assigned"])))
    return frames, players, teams


def check_labels(folder, decisions):
    """Evaluate the new continuous D pass, preserving the original person matching."""
    package = Path("outputs/person-annotation-10")
    frozen = read(Path("outputs/person-evaluation-10"))
    require(sha256(package/"reference.json") == frozen["reference_sha256"]
            and sha256(package/"predictions.json") == frozen["prediction_package_sha256"],
            "Changed annotation package")
    pairs = validate_reference(read(package/"predictions.json"), read(package/"reference.json"))
    frames = {f["output_frame"] for f, _ in pairs}
    with (folder/"team_predictions.csv").open() as file:
        predictions = {r["detection_row"]: r for r in csv.DictReader(file) if int(r["output_frame"]) in frames}
    for f, _ in pairs:
        for p in f["predictions"]:
            key = str(p["detection_row"])
            row, d = predictions[key], decisions.get(key, {})
            p.update(role=d.get("role", row["class"]), raw_team=row["raw_team"],
                     aggregated_team=d.get("team", row["aggregated_team"]))
    report = evaluate(pairs)
    def keys(r):
        return [(m["annotation_id"],m["detection_row"],m["output_frame"]) for m in r["matches"]]
    require(keys(report) == keys(frozen) and report["detection"] == frozen["detection"],
            "Reference matching changed")
    result = metrics(report)
    result["keeper_examples"] = [dict(output_frame=m["output_frame"], detection_row=m["detection_row"],
                                      reference=m["reference_category"], role=m["predicted_role"],
                                      team=m["aggregated_team"]) for m in report["matches"]
                                 if m["reference_category"].endswith("_goalkeeper")]
    return result


def dashboard(folder, summary, frames, teams, windows, players):
    # Compact, self-contained arrays. File URLs need no server or cross-origin reads.
    def pack(rows, fields):
        return [[round(r[k], 6) if isinstance(r[k], float) else r[k] for k in fields] for r in rows]

    fields = [*GLOBAL, "classification_coverage", "uncertainty_rate", "shape_coverage", "keeper_unknown"]
    team_fields = [*COUNTS, *SPATIAL, "uncertainty_rate"]
    series = {t: pack(teams[t], team_fields) for t in TEAMS}
    series["all"] = pack(frames, fields)
    means = {t: pack(windows, [t+"_"+k+("_mean" if k != "uncertainty_rate" else "")
                               for k in team_fields]) for t in TEAMS}
    means["all"] = pack(windows, [k+"_mean" if k in GLOBAL else k for k in fields[:-1]])
    points = [[] for _ in frames]
    for p in players:
        points[int(p["output_frame"])].append([
            round(p["x_norm"], 5), round(p["y_norm"], 5), int(p["track_id"]),
            {"team_1":1,"team_2":2,"unknown":0}[p["final_team"]],
            p["final_role"][0], p["shape_exclusion"], p["keeper_confidence"] if p["final_role"]=="goalkeeper" else "",
            int(p["detection_row"])])
    data = dict(summary=summary, fields=fields, teamFields=team_fields, raw=series, rolling=means,
                points=points, hulls={t: [r["hull"] for r in teams[t]] for t in TEAMS})
    payload = json.dumps(data, separators=(",",":"), allow_nan=False).replace("<", "\\u003c")
    template = TEMPLATE.read_text()
    require(template.count("__SHAPE_DATA__") == 1, "Dashboard template mismatch")
    (folder/"dashboard.html").write_text(template.replace("__SHAPE_DATA__", payload))


def build(folder):
    meta, groups, detections, decisions, evidence = prepare(folder)
    save(folder/"keeper_evidence.json", evidence)
    frames, players, teams = calculate(meta, groups, detections, decisions)
    windows = rolling(frames, teams, meta["output_fps"])
    aggregate = {t: summarize(teams[t]) for t in TEAMS}
    report = read(FULL/"metrics.json")
    summary = dict(source=meta["source"], source_sha256=meta["source_sha256"], baseline="eba5428",
                   sampled_fps=meta["output_fps"], sample_stride=meta["sample_stride"],
                   duration_s=meta["output_seconds"], size=meta["output_size"], measurement=NOTE,
                   tracker=report["tracker_config"], track_ids=report["unique_track_ids"],
                   defending_ends=evidence["period"]["mapping"], end_confidence=evidence["period"]["confidence"],
                   rolling="Trailing (t-5 s, t], partial at start. Means use available frames. Rates pool counts.",
                   overall=summarize(frames, True), teams=aggregate, ten_frame_check=check_labels(folder, decisions),
                   exclusions=Counter(p["shape_exclusion"] or "used" for p in players),
                   inputs={str(p):sha256(p) for p in (DETECT/"detections.csv", FULL/"metrics.json",
                           FULL/"tracks.csv", EMBED/"manifest.json", TEAM/"metrics.json", FEATURES,
                           ROLES/"roles.csv", Path("outputs/keeper-context-cache/goals.json"),
                           Path("outputs/person-annotation-10/reference.json"),
                           Path("outputs/person-annotation-10/predictions.json"))})
    write_rows(folder/"frames.csv", frames)
    write_rows(folder/"players.csv", players)
    write_rows(folder/"teams.csv", [dict(r, hull=json.dumps(r["hull"]) if r["hull"] else None)
                                    for pair in zip(*teams.values(), strict=True) for r in pair])
    write_rows(folder/"rolling_5s.csv", windows)
    write_rows(folder/"aggregate_teams.csv", [dict(team=t, **aggregate[t]) for t in TEAMS])
    dashboard(folder, summary, frames, teams, windows, players)
    summary["files"] = {p.name:sha256(p) for p in folder.iterdir()}
    save(folder/"summary.json", summary)


def validate(folder):
    summary = read(folder/"summary.json")
    for paths, base in [(summary["files"],folder),(summary["inputs"],Path("."))]:
        for name, digest in paths.items():
            require(sha256(base/name) == digest, f"Changed file {name}")
    def rows(name):
        with (folder/(name+".csv")).open() as file:
            yield from csv.DictReader(file)
    n = summary["overall"]["frames"]
    require(n == 3538 and not list(folder.glob("*.mp4")), "Unexpected interval or video")
    by_frame = [Counter() for _ in range(n)]
    keys = set()
    eligible = {t: [[] for _ in range(n)] for t in TEAMS}
    for r in rows("players"):
        i, key = int(r["output_frame"]), r["detection_row"]
        require(key not in keys and int(r["source_frame"]) == 3*i and
                all(0 <= float(r[k]) <= 1 for k in ("x_norm","y_norm")), "Bad observation key or location")
        keys.add(key)
        team, role = r["final_team"], r["final_role"]
        c = by_frame[i]
        c["tracked"] += 1
        if role == "player":
            c["player_rows"] += 1
            if team in TEAMS:
                c["assigned"] += 1
                c[team+"_assigned"] += 1
                c["uncertain_assigned"] += r["uncertain"] == "True"
        if role == "goalkeeper":
            require(team == "unknown" or team == summary["defending_ends"][r["keeper_end"]],
                    "Keeper end mismatch")
            c["goalkeepers"] += 1
        if not r["shape_exclusion"]:
            require(role == "player" and team in TEAMS and r["uncertain"] == "False", "Invalid shape row")
            c["shape_used"] += 1
            c[team+"_used"] += 1
            eligible[team][i].append((float(r["x_norm"]),float(r["y_norm"])))
    require(keys == {r["detection_row"] for r in rows("team_predictions") if r["track_id"]},
            "Track membership changed")
    fs, ts, ws = list(rows("frames")), list(rows("teams")), list(rows("rolling_5s"))
    require(len(fs)==len(ws)==n and len(ts)==2*n and len(list(rows("aggregate_teams")))==2,
            "Incomplete tables")
    def check_value(actual, expected):
        require((actual == "" if expected is None else
                 actual != "" and math.isclose(float(actual), expected, abs_tol=1e-8)),
                "Exported measurement mismatch")
    for i,(f,w,c) in enumerate(zip(fs,ws,by_frame,strict=True)):
        require(int(f["output_frame"]) == int(w["output_frame"]) == i and
                all(int(f[k])==c[k] for k in ("tracked","player_rows","assigned","uncertain_assigned",
                                               "goalkeepers","shape_used")), "Frame count mismatch")
        check_value(f["classification_coverage"], ratio(c["assigned"], c["player_rows"]))
        check_value(f["uncertainty_rate"], ratio(c["uncertain_assigned"], c["assigned"]))
        for j,t in enumerate(TEAMS):
            r = ts[2*i+j]
            require(r["team"]==t and int(r["output_frame"])==i and int(r["n"])==c[t+"_used"]
                    and int(r["assigned"])==c[t+"_assigned"] and bool(r["center_x"])==(int(r["n"])>0)
                    and bool(r["span_x"])==(int(r["n"])>=2), "Invalid team geometry")
            points = eligible[t][i]
            for k, axis in enumerate("xy"):
                values = [p[k] for p in points]
                mean = ratio(sum(values), len(values))
                check_value(r["center_"+axis], mean)
                check_value(r["span_"+axis], max(values)-min(values) if len(values)>1 else None)
                check_value(r["sd_"+axis], (sum((x-mean)**2 for x in values)/len(values))**.5
                            if len(values)>1 else None)
            if r["hull"]:
                hull = json.loads(r["hull"])
                check_value(r["hull_area"], abs(sum(a[0]*b[1]-a[1]*b[0]
                            for a,b in zip(hull,hull[1:]+hull[:1])))/2)
        first = int(w["first_frame"])
        require(0 <= first <= i and (i-first)/summary["sampled_fps"] < 5
                and (not first or (i-first+1)/summary["sampled_fps"] >= 5)
                and int(w["assigned_total"])==sum(int(p["assigned"]) for p in fs[first:i+1]),
                "Rolling count mismatch")
        check_value(w["classification_coverage"], ratio(int(w["assigned_total"]), int(w["player_rows_total"])))
        check_value(w["uncertainty_rate"], ratio(int(w["uncertain_assigned_total"]), int(w["assigned_total"])))
    for row in rows("aggregate_teams"):
        t = row["team"]
        subset = [r for r in ts if r["team"] == t]
        for k in (*SPATIAL,*COUNTS):
            values = [float(r[k]) for r in subset if r[k]]
            check_value(row[k+"_mean"], ratio(sum(values),len(values)))
            require(summary["teams"][t][k+"_mean"] == (float(row[k+"_mean"]) if values else None),
                    "Aggregate CSV and summary disagree")
    require(len(keys)==summary["overall"]["tracked_total"] and
            sum(int(f["detections"]) for f in fs)==summary["overall"]["detections_total"],
            "Aggregate mismatch")
    print("Verified", n, "frames,", len(keys), "tracked observations,", len(ws), "windows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEST)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    dest = args.output_dir
    if args.verify:
        validate(dest)
    else:
        require(not dest.exists(), f"Preserving {dest}. Choose a new --output-dir or use --verify.")
        with TemporaryDirectory(dir=dest.parent) as temp:
            folder = Path(temp)/"report"
            folder.mkdir()
            build(folder)
            validate(folder)
            folder.rename(dest)
    print(dest/"dashboard.html")
