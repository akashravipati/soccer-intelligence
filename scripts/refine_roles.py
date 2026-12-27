"""Offline role refinement using immutable detections and cached track IDs."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

from classify_teams import (BOX_KEYS, FEATURE_SCALE, TEAMS, jersey_feature,
                            load_inputs, predict_and_vote, iou)
from detect_clip import sha256
from evaluate_person_annotations import (ROLES, evaluate, validate_reference,
                                         decode_category, ratio, confusion)
from tracking_experiments import sampled_images, provenance

SPECIAL = ("goalkeeper", "referee")
ROOT = Path("outputs")


def role_feature(image, box, detections, index):
    """Reject locally grass-colored pixels, retaining contrasting green/yellow cloth."""
    x, y, X, Y = box
    w, h = X - x, Y - y
    if w < 10 or h < 30:
        return None, 0.0
    left, right = round(x + .25*w), round(X - .25*w)
    top, bottom = round(y + .18*h), round(y + .48*h)
    crop = image[top:bottom, left:right]
    if crop.size < 120:
        return None, 0.0
    # Estimate grass from adjacent strips at torso height, excluding other boxes.
    a, b = max(0, round(x-w)), min(image.shape[1], round(X+w))
    surround = image[top:bottom, a:b]
    valid = np.ones(surround.shape[:2], bool)
    overlap = np.zeros(crop.shape[:2], bool)
    for other, _, score, bounds in detections:
        if score < .5:
            continue
        u, v, U, V = map(round, bounds)
        lo, hi = max(top, v), min(bottom, V)
        if lo >= hi:
            continue
        if max(a,u) < min(b,U):
            valid[lo-top:hi-top, max(a,u)-a:min(b,U)-a] = False
        if other != index and iou(box, bounds) < .65 and max(left,u) < min(right,U):
            overlap[lo-top:hi-top, max(left,u)-left:min(right,U)-left] = True
    valid[:, max(0, round(x)-a):min(b-a, round(X)-a)] = False
    hsv = cv2.cvtColor(surround, cv2.COLOR_BGR2HSV)
    grass = valid & (hsv[:,:,0] >= 25) & (hsv[:,:,0] <= 90) & (hsv[:,:,1] >= 60)
    lab = cv2.cvtColor(crop.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
    if grass.sum() < 20:
        return None, 0.0
    bg = cv2.cvtColor(surround.astype(np.float32)/255, cv2.COLOR_BGR2LAB)
    reference = np.median(bg[grass], axis=0)
    # Retain pixels distinguishable from local turf in chroma or brightness.
    delta = (lab - reference) * np.array([.7, 1., 1.])
    keep = (np.linalg.norm(delta, axis=2) >= 15) & ~overlap
    coverage = float(keep.mean())
    if keep.sum() < 20 or coverage < .30:
        return None, coverage
    return np.median(lab[keep], axis=0) * FEATURE_SCALE, coverage


def fit_prototypes(rows, centers):
    """Fit several detector-seeded prototypes, using no reference annotations."""
    result = {}
    for role in SPECIAL:
        samples = []
        last = {}
        for row in rows:
            feature = row["role_feature"]
            track = row["track_id"]
            frame = row["output_frame"]
            if (row["class"] != role or row["confidence"] < .75 or feature is None
                    or track is None or row["role_coverage"] < .4
                    or np.min(np.linalg.norm(centers-feature, axis=1)) < 12
                    or frame-last.get(track, -100) < 8):
                continue
            last[track] = frame
            samples.append((feature, track))
        if len(samples) < 6:
            result[role] = []
            continue
        data = np.asarray([f for f, _ in samples], np.float32)
        cv2.setRNGSeed(42)
        _, labels, prototypes = cv2.kmeans(data, min(3,len(data)//6), None,
            (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, .01),
            10, cv2.KMEANS_PP_CENTERS)
        result[role] = [
            {"center": center.tolist(), "samples": int((labels[:,0]==i).sum()),
             "tracks": len({t for (_,t), label in zip(samples, labels[:,0]) if label==i})}
            for i, center in enumerate(prototypes)
            if (labels[:,0]==i).sum() >= 6
            and len({t for (_,t), label in zip(samples,labels[:,0]) if label==i}) >= 2
            and np.min(np.linalg.norm(centers-center,axis=1)) >= 12
        ]
    return result


def color_role(feature, centers, prototypes):
    if feature is None:
        return None
    distances = sorted((min(np.linalg.norm(feature-p["center"]) for p in ps), role)
                       for role, ps in prototypes.items() if ps)
    if not distances:
        return None
    distance, role = distances[0]
    team_distance = np.min(np.linalg.norm(centers-feature, axis=1))
    if distance <= 16 and distance+4 < team_distance:
        if len(distances)>1 and distances[1][0]-distance < 4:
            return "unknown"
        return role
    return None


def apply_roles(rows, centers, prototypes, fps):
    # Track-local history is reset on gaps or sudden movement/color changes.
    histories = {}
    for row in rows:
        track = row["track_id"]
        frame = row["output_frame"]
        feature = row["role_feature"]
        direct = row["class"]
        candidate = color_role(feature, centers, prototypes)
        box = np.asarray([row["det_"+k] for k in BOX_KEYS], float)
        history = histories.get(track, []) if track is not None else []
        if history:
            previous = history[-1]
            gap = frame-previous[0]
            height = max(1., box[3]-box[1], previous[1][3]-previous[1][1])
            displacement = np.linalg.norm((box[:2]+box[2:])-(previous[1][:2]+previous[1][2:]))/2
            if (gap > 2 or displacement > .75*height
                    or (feature is not None and previous[2] is not None
                        and np.linalg.norm(feature-previous[2]) > 18)):
                history = []
        recent = [h for h in history if frame-h[0] <= round(1.1*fps)]
        votes = Counter(h[3] for h in recent if h[3] in SPECIAL)
        historical = next((r for r in SPECIAL if votes[r]>=2 and votes[r]>votes[SPECIAL[1-SPECIAL.index(r)]]), None)
        role, reason = direct, "detector"
        if direct in SPECIAL:
            if candidate in SPECIAL and candidate != direct:
                role, reason = "unknown", "conflicting_special_color"
        elif candidate in SPECIAL:
            if historical and historical != candidate:
                role, reason = "unknown", "conflicting_history"
            else:
                role, reason = candidate, "special_color"
        elif candidate == "unknown":
            role, reason = "unknown", "ambiguous_color"
        elif historical:
            # Require present color consistent with the prior special evidence.
            support = [h[2] for h in recent if h[3]==historical and h[2] is not None]
            if feature is not None and support and min(np.linalg.norm(feature-v) for v in support)<=12:
                role, reason = historical, "recent_role_and_color"
            else:
                role, reason = "unknown", "recent_role_uncertain"
        evidence = direct if direct in SPECIAL and row["confidence"]>=.65 and candidate in (None,direct) else (
            candidate if candidate in SPECIAL and direct=="player" else None)
        if track is not None:
            histories[track] = recent+[(frame, box, feature, evidence)]
        row.update(refined_role=role, role_reason=reason, color_role=candidate or "",
                   role_uncertain=role=="unknown")


def scored(report):
    pairs = [(decode_category(m["reference_category"])[0],m["predicted_role"])
             for m in report["matches"] if decode_category(m["reference_category"])[0]]
    matrix = confusion(ROLES, (*ROLES,"unknown"), pairs)
    return {"accuracy": ratio(sum(a==b for a,b in pairs),len(pairs)),
            "confusion_matrix": matrix, "per_role": {
                role: {"precision": ratio(matrix[role][role],sum(matrix[r][role] for r in ROLES)),
                       "recall": ratio(matrix[role][role],sum(matrix[role].values()))}
                for role in ROLES}, "team": report["team"]}


def run(destination):
    start = time.perf_counter()
    detection = ROOT/"phase1-extended"
    baseline = ROOT/"phase2-extended"
    pilot = ROOT/"team-pilot-tracking-25s/D"
    metrics, _, _, detections, tracks = load_inputs(detection,baseline)
    _, _, _, _, d_tracks = load_inputs(detection,pilot)
    # Keep D inside its complete scored window, ByteTrack elsewhere. Namespace IDs.
    ids = {}
    for frame, entries in enumerate(tracks):
        chosen = d_tracks[frame] if 1339<=frame<1618 else entries
        prefix = "D" if 1339<=frame<1618 else "A"
        for row in chosen:
            ids[int(row["detection_row"])] = f"{prefix}:{row['track_id']}"
    team = json.loads((ROOT/"team-pilot-classification-25s/metrics.json").read_text())
    centers = np.asarray([team["centroids_lab"][t] for t in TEAMS])*FEATURE_SCALE
    limits = [team["distance_limits"][t] for t in TEAMS]
    refs = {r:np.asarray(v)*FEATURE_SCALE for r,v in team["role_reference_lab"].items()}
    rows = []
    for frame,image in sampled_images(metrics,0,len(detections)):
        for index,cls,confidence,box in detections[frame]:
            row = {"output_frame":frame,"detection_row":index,"class":metrics["classes"][str(cls)],
                   "confidence":confidence,"track_id":ids.get(index),
                   **dict(zip(("det_"+k for k in BOX_KEYS),box))}
            original = jersey_feature(image,row,detections[frame],metrics["classes"])
            feature,coverage = role_feature(image,box,detections[frame],index)
            row.update({k:v for k,v in original.items() if k!="crop"},
                       role_feature=feature, role_coverage=coverage)
            rows.append(row)
        if (frame+1)%500==0:
            print(f"Extracted {frame+1}/{len(detections)} frames",flush=True)
    assert len(rows)==sum(map(len,detections))
    extraction = time.perf_counter()-start
    mark = time.perf_counter()
    predict_and_vote(rows,centers,limits,refs,conservative=True)
    baseline_time = time.perf_counter()-mark
    before = {r["detection_row"]:(r["class"],r["raw_team"],r["aggregated_team"]) for r in rows}
    mark = time.perf_counter()
    prototypes = fit_prototypes(rows,centers)
    apply_roles(rows,centers,prototypes,metrics["output_fps"])
    # Reuse existing outfield feature extractor and fixed team centroids.
    # Split vote histories whenever special-role evidence interrupts a track.
    votes = []
    generations = Counter()
    for row in rows:
        track = row["track_id"]
        if row["refined_role"]!="player" and track is not None:
            generations[track]+=1
        votes.append({**row,"class":row["refined_role"],
                      "track_id":(track,generations[track]) if track is not None else None})
    predict_and_vote(votes,centers,limits,refs,conservative=True)
    after = {}
    for row,vote in zip(rows,votes):
        row.update(raw_team=vote["raw_team"],aggregated_team=vote["aggregated_team"])
        after[row["detection_row"]]=(row["refined_role"],row["raw_team"],row["aggregated_team"])
    refinement_time = time.perf_counter()-mark
    # Freeze predictions before opening the manual reference.
    fields = ["output_frame","detection_row","track_id","class","confidence",*("det_"+k for k in BOX_KEYS),
              "refined_role","role_reason","role_uncertain","color_role","role_coverage",
              "baseline_raw_team","baseline_aggregated_team","raw_team","aggregated_team",
              "role_lab_l_scaled","role_lab_a","role_lab_b"]
    with (destination/"roles.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            feature=row["role_feature"]
            writer.writerow({**row,"baseline_raw_team":before[row["detection_row"]][1],
                "baseline_aggregated_team":before[row["detection_row"]][2],
                **(dict(zip(fields[-3:],map(float,feature))) if feature is not None else {})})
    package=ROOT/"person-annotation-10"
    original=json.loads((package/"predictions.json").read_text())
    assert original["provenance"]==provenance(detection,metrics)
    reference=json.loads((package/"reference.json").read_text())
    pairs=validate_reference(original,reference)
    def score(predictions):
        return evaluate([({**f,"predictions":[{**p,**dict(zip(("role","raw_team","aggregated_team"),
                        predictions[p["detection_row"]]))} for p in f["predictions"]]},g) for f,g in pairs])
    a,b=score(before),score(after)
    corrected=[]; introduced=[]; abstained=[]
    for old,new in zip(a["matches"],b["matches"]):
        assert old["detection_row"]==new["detection_row"]
        truth=decode_category(old["reference_category"])[0]
        if not truth: continue
        was,now=old["predicted_role"],new["predicted_role"]
        item={"row":old["detection_row"],"frame":old["output_frame"],"truth":truth,"baseline":was,"improved":now}
        if was!=truth and now==truth:corrected.append(item)
        if was==truth and now!=truth:introduced.append(item)
        if now=="unknown":abstained.append(item)
    result={"frames":len(detections),"human_rows":len(rows),"prototypes":prototypes,
            "tracking":"D within [1339,1618), cached ByteTrack elsewhere; separate ID namespaces",
            "provenance":provenance(detection,metrics),
            "track_hashes":{str(p):sha256(p/"tracks.csv") for p in (baseline,pilot)},
            "reference_sha256":sha256(package/"reference.json"),
            "baseline":scored(a),"improved":scored(b),"corrected":corrected,"introduced":introduced,"abstained":abstained,
            "original_saved_team":evaluate(pairs)["team"],
            "extraction_seconds_shared":extraction,"baseline_vote_seconds":baseline_time,
            "refinement_and_vote_seconds":refinement_time,"seconds_before_render":time.perf_counter()-start,
            "role_reasons":dict(Counter(r["role_reason"] for r in rows))}
    # Render the two variants on exactly the existing 25-second interval.
    writers={key:cv2.VideoWriter(str(destination/f"{key}.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),
                               metrics["output_fps"],tuple(metrics["output_size"])) for key in ("baseline","improved")}
    assert all(writer.isOpened() for writer in writers.values())
    by_frame=defaultdict(list)
    for row in rows:
        if 1339<=row["output_frame"]<1618:by_frame[row["output_frame"]].append(row)
    colors={"player":(240,240,240),"goalkeeper":(220,70,230),"referee":(0,220,255),"unknown":(160,160,160),
            "team_1":(245,155,45),"team_2":(55,55,240)}
    mark=time.perf_counter()
    try:
        for frame,image in sampled_images(metrics,1339,1618):
            for name,lookup in (("baseline",before),("improved",after)):
                canvas=image.copy()
                for row in by_frame[frame]:
                    role,raw,agg=lookup[row["detection_row"]]
                    x,y,X,Y=(round(row["det_"+k]) for k in BOX_KEYS)
                    label=agg if agg in TEAMS else raw
                    color=colors[label] if role=="player" and label in TEAMS else colors[role]
                    cv2.rectangle(canvas,(x,y),(X,Y),color,2)
                    cv2.putText(canvas,f"{row['track_id'] or '-'} {role}",(x,max(12,y-3)),0,.4,color,1)
                cv2.putText(canvas,name,(20,35),0,1,(255,255,255),2)
                writers[name].write(canvas)
    finally:
        for writer in writers.values():writer.release()
    for name in writers:
        reader=cv2.VideoCapture(str(destination/f"{name}.mp4"))
        count=0
        while reader.grab():count+=1
        reader.release()
        assert count==279,(name,count)
    result["render_and_verify_seconds"]=time.perf_counter()-mark
    result["total_seconds"]=time.perf_counter()-start
    (destination/"metrics.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"role-refinement-extended")
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=False)
    run(args.output_dir)
