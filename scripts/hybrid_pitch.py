"""Offline manual-reference calibration and synchronized tactical review of 120–145s."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.optimize import least_squares

from pitch_pilot import FRAMES, START, END, SIZE, SOURCE, inputs, images, save, require, fingerprint, sha256
from pitch_checks import READINGS, READINGS_SHA, marking as original_marking, distances
from pitch_geometry import valid, alignment, paint_map, visible_lines
from map_pitch import project
from team_shape import COLORS

DEST = Path("outputs/hybrid-pitch-25s")
PILOT = Path("outputs/team-shape-keepers-25s")
MOTION = Path("outputs/pitch-cache-25s/motion.json")
# Independent inspection frames are excluded from the reference fit.
FIT = (1339, 1352, 1423, 1447, 1474, 1505, 1551, 1586, 1596, 1617)
ANCHORS = (1352, 1474, 1596)
SCALE = np.diag([960., 960., 1.])
WORLD = np.diag([52.5, 52.5, 1.])


def marking(name):
    """Additional named field boundaries for manually refining the nominal model."""
    if name in ("far_touchline","near_touchline"):
        y=-34 if name=="far_touchline" else 34
        return np.array([[-52.5,y],[52.5,y]])
    if name in ("left_goal_line","right_goal_line"):
        x=-52.5 if name.startswith("left") else 52.5
        return np.array([[x,-34],[x,34]])
    if name in ("left_far_box","right_far_box"):
        x=-36 if name.startswith("left") else 36
        return np.array([[x,-20.16]])
    return original_marking(name)


def read(path):
    return json.loads(path.read_text())


def flows():
    record = read(MOTION)
    require(record["identity"][:4] == [SOURCE, START, END, sha256(Path("outputs/phase1-extended/detections.csv"))]
            and fingerprint([record["identity"], record["value"]]) == record["sha256"], "Motion cache mismatch")
    steps = record["value"]
    transforms = {START: np.eye(3)}
    for i in FRAMES[1:]:
        step = steps[str(i)]
        transforms[i] = (None if not step["accepted"] or transforms[i-1] is None else
                         np.array(step["transform"]) @ transforms[i-1])
    return transforms


def transfer(transforms, a, b):
    """Image a to image b."""
    return transforms[b] @ np.linalg.inv(transforms[a])


def plane(parameters):
    return SCALE @ np.r_[parameters, 1.].reshape(3,3) @ np.linalg.inv(WORLD)


def parameters(matrix):
    normalized = np.linalg.inv(SCALE) @ matrix @ WORLD
    return (normalized / normalized[2,2]).ravel()[:8]


def labels_for(path=None):
    if path:
        edited = read(path)
        require(edited["source_sha256"] == SOURCE and edited["image_size"] == list(SIZE),
                "Reference package mismatch")
        return {int(i): {name: np.asarray(points, float) for name, points in group.items()}
                for i, group in edited["labels"].items()}
    require(sha256(READINGS) == READINGS_SHA, "Changed audit readings")
    return {int(i): {name: (np.asarray(coords)+[0,150])*2 for name, coords in group.items()}
            for i,group in read(READINGS).items()}


def fit_reference(anchor, selected, labels, transforms, seeds):
    """Jointly fit named point and curve constraints from nearby manual frames."""
    entries = [(transfer(transforms, anchor, i), marking(name), points, name)
               for i in selected for name, points in labels[i].items()]
    def residual(p):
        h = plane(p)
        errors = []
        for motion, curve, pixels, name in entries:
            projected = project(curve, motion @ h)
            if not np.isfinite(projected).all():
                errors.extend([1e5]*len(pixels))
            elif name in ("near_touchline","far_touchline","left_goal_line","right_goal_line"):
                a,b=projected
                direction=b-a
                relative=pixels-a
                errors.extend(np.abs(relative[:,0]*direction[1]-relative[:,1]*direction[0])
                              / max(np.linalg.norm(direction),1e-9))
            elif len(curve)==1:
                errors.extend(np.linalg.norm(pixels-projected[0], axis=1))
            else:
                errors.extend(distances(pixels, projected))
        return np.asarray(errors)
    candidates = []
    for seed_frame,h in seeds:
        initial = transfer(transforms, seed_frame, anchor) @ np.linalg.inv(h)
        solution = least_squares(residual, parameters(initial), loss="soft_l1", f_scale=5,
                                 max_nfev=180, diff_step=1e-5)
        fitted = np.linalg.inv(plane(solution.x))
        if valid(fitted):
            candidates.append((float(solution.cost), fitted, residual(solution.x)))
    require(candidates, f"No plausible reference at {anchor}")
    _, h, errors = min(candidates, key=lambda item:item[0])
    return h, dict(frame=anchor, fit_frames=selected, median_px=float(np.median(errors)),
                   p90_px=float(np.percentile(errors,90)), max_px=float(errors.max()))


def named_errors(h, group):
    result = {}
    for name, points in group.items():
        curve = marking(name)
        projected = project(curve, np.linalg.inv(h))
        err = distances(points, projected)
        result[name] = err.tolist() if np.isfinite(err).all() else [100000.]*len(points)
    return result


def good_named(errors):
    return all(np.median(v)<=9 and max(v)<=20 for v in errors.values())


def run(dest, manual=None, improved=False):
    meta, groups, boxes = inputs()
    transforms = flows()
    require(all(t is not None for t in transforms.values()), "Broken flow chain; additional manual references required")
    labels = labels_for(manual)
    require(set(FIT).issubset(labels) and len(set(labels)-set(FIT))>=4, "Missing fit or check frames")
    for i, group in labels.items():
        require(i in FRAMES and group, "Invalid manual frame")
        for name, points in group.items():
            require(points.ndim==2 and points.shape[1]==2 and len(points)>0
                    and np.isfinite(points).all() and ((points>=0)&(points<SIZE)).all(), "Invalid landmark pixels")
            marking(name)
    from pitch_checks import load
    auto = [matrix for _, matrix in load(Path("outputs/pnl-pilot-25s/A")).values()]
    seeds = [(i,np.array(auto[i-START])) for i in (1339,1352,1436,1447,1596,1604)
             if auto[i-START] is not None]
    coverage = None
    if improved:
        from hybrid_coverage import Coverage, named_errors as coverage_errors
        coverage = Coverage(labels, transforms, manual)
        for i,image in images(meta):
            coverage.choose(i,paint_map(image,boxes[i]))
        coverage.plan()
        refs = {a:h for a,h in coverage.refs.values()}
        diagnostics = []
        held = coverage.held
        checks = {}
        matrices = {}
    else:
        refs, diagnostics = {}, []
        for anchor in ANCHORS:
            selected = sorted(sorted(FIT,key=lambda i:abs(i-anchor))[:5])
            refs[anchor], evidence = fit_reference(anchor,selected,labels,transforms,seeds)
            diagnostics.append(evidence)
            print(evidence,flush=True)
        checks = {}
        matrices = {}
        reference_checks = {a:{i:named_errors(h @ transfer(transforms,i,a), g)
                                for i,g in labels.items()} for a,h in refs.items()}
        for i in FRAMES:
            anchor = min(ANCHORS,key=lambda a:abs(i-a))
            h = refs[anchor] @ transfer(transforms,i,anchor)
            matrices[i] = h
            if i in labels:
                checks[i] = named_errors(h,labels[i])
        # Reject stretches whose nearest held-out marking check disagrees. No automatic
        # model is allowed to override a failed manual check.
        held = sorted(set(labels)-set(FIT))
        print("Held-out marking checks",[(i,good_named(checks[i]),round(max(max(v) for v in checks[i].values()),1)) for i in held],flush=True)
    summary=read(PILOT/"summary.json")
    require(summary["source_sha256"]==SOURCE and summary["frames"]==len(FRAMES), "Keeper pilot mismatch")
    people={i:[] for i in FRAMES}
    with (PILOT/"players.csv").open() as file:
        for row in csv.DictReader(file):
            people[int(row["output_frame"])].append(row)
    expected={r["detection_row"] for rows in groups.values() for r in rows}
    require(expected=={r["detection_row"] for rows in people.values() for r in rows}, "Keeper cache keys differ")
    writer=cv2.VideoWriter(str(dest/"review.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),meta["output_fps"],(1920,600))
    require(writer.isOpened(),"Video writer unavailable")
    frame_rows=[]; positions=[]; exported={}
    try:
        for i, image in images(meta):
            if coverage is not None:
                chosen, reasons, paint, method = coverage.result(i)
                anchor=min(ANCHORS,key=lambda a:abs(i-a))
                # Keep a diagnostic candidate for rejected-frame overlays only.
                h=chosen if chosen is not None else next(iter(coverage.refs.values()))[1] @ transfer(
                    transforms,i,next(iter(coverage.refs.values()))[0])
                nearest=coverage.audit[i]["nearest"]
                accepted=chosen is not None
                agreement=None
                if i in labels:
                    checks[i]=coverage_errors(h,labels[i])
            else:
                h=matrices[i]
                nearest=min(held,key=lambda j:abs(i-j))
                # Manual reference itself must also project all named features consistently.
                reasons=[]
                if not valid(h): reasons.append("orientation")
                anchor=min(ANCHORS,key=lambda a:abs(i-a))
                if abs(i-nearest)>30 or not good_named(reference_checks[anchor][nearest]): reasons.append("manual_check")
                if i in checks and not good_named(checks[i]): reasons.append("named_markings")
                paint=alignment(h,paint_map(image,boxes[i]))
                if paint.get("reason") or paint.get("paint_within_10px",0)<.45: reasons.append("paint")
                # Automatic estimates may only corroborate a manually supported solution.
                automatic=auto[i-START]
                if automatic is not None:
                    automatic=np.asarray(automatic,float)
                agreement=None
                if automatic is not None:
                    grid=np.array([[x,y] for x in range(200,1800,200) for y in (450,600,750,900)])
                    eye=project(grid,h)
                    keep=(np.abs(eye)<[52.5,34]).all(axis=1)
                    if keep.sum()>=4:
                        delta=np.linalg.norm(eye[keep]-project(grid[keep],automatic),axis=1)
                        if np.isfinite(delta).all():
                            agreement=float(np.max(delta))
                accepted=not reasons
                method="manual_flow"
                if accepted and agreement is not None and agreement <= .5 and valid(automatic):
                    auto_paint=alignment(automatic,paint_map(image,boxes[i]))
                    if (not auto_paint.get("reason") and auto_paint.get("paint_within_10px",0)>=.45
                            and auto_paint["paint_median_px"] < paint["paint_median_px"]
                            and (i not in labels or good_named(named_errors(automatic,labels[i])))):
                        h=automatic
                        paint=auto_paint
                        method="corroborated_automatic"
            exported[str(i)]=h.tolist() if accepted else None
            panel=np.full((600,1920,3),(24,30,34),np.uint8)
            panel[45:582,:960]=cv2.resize(image,(960,537))
            pitch=panel[:,960:]
            def pixel(xy):
                return tuple(np.rint(np.asarray(xy)*7.5+[480,310]).astype(int))
            cv2.rectangle(pitch,pixel([-52.5,-34]),pixel([52.5,34]),(60,106,49),-1)
            white=(224,233,221)
            cv2.rectangle(pitch,pixel([-52.5,-34]),pixel([52.5,34]),white,2)
            cv2.line(pitch,pixel([0,-34]),pixel([0,34]),white,2)
            cv2.circle(pitch,pixel([0,0]),69,white,2)
            cv2.circle(pitch,pixel([0,0]),3,white,-1)
            for side in (-1,1):
                for depth,width in ((16.5,20.16),(5.5,9.16)):
                    cv2.rectangle(pitch,pixel([side*52.5,-width]),pixel([side*(52.5-depth),width]),white,2)
                arc=np.array([pixel(v) for v in marking("left_arc" if side==-1 else "right_arc")])
                cv2.polylines(pitch,[arc],False,white,2,cv2.LINE_AA)
                cv2.circle(pitch,pixel([side*41.5,0]),3,white,-1)
            if i in labels:
                overlay=image.copy()
                for line in visible_lines(h):
                    cv2.polylines(overlay,[line],False,(0,220,255),2,cv2.LINE_AA)
                for points in labels[i].values():
                    for point in points:
                        cv2.circle(overlay,tuple(np.rint(point).astype(int)),5,(255,255,0),2)
                cv2.imwrite(str(dest/f"markings-{i}.jpg"),cv2.resize(overlay,(960,537)))
            mapped=0
            for row in people[i]:
                role,team=row["final_role"],row["final_team"]
                if role=="referee": continue
                xy=project([[float(row["x_norm"])*SIZE[0],float(row["y_norm"])*SIZE[1]]],h)[0]
                reason=";".join(reasons)
                if not reason and (row["edge_box"]=="True" or not np.isfinite(xy).all() or (np.abs(xy)>[52.5,34]).any()):
                    reason="clipped_or_outside"
                if not reason:
                    pt=pixel(xy)
                    color=COLORS[team]
                    if role=="goalkeeper":
                        cv2.drawMarker(pitch,pt,color,cv2.MARKER_DIAMOND,19,4,cv2.LINE_AA)
                    else:
                        cv2.circle(pitch,pt,6,(25,34,29),-1)
                        cv2.circle(pitch,pt,5,color,-1,cv2.LINE_AA)
                    mapped+=1
                positions.append(dict(frame=i,detection_row=row["detection_row"],role=role,team=team,
                                      x_m=None if reason else float(xy[0]),y_m=None if reason else float(xy[1]),reason=reason))
            def title(text,x,y,color=white):
                cv2.putText(panel,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.65,color,2,cv2.LINE_AA)
            title(f"Original footage   {i/meta['output_fps']:.2f}s",20,30)
            title("Nominal 105 x 68 m | "+("calibration supported" if accepted else "WITHHELD: "+", ".join(reasons)),980,30)
            title("Blue T1  /  Red T2  /  Gray unknown  /  Diamond GK",990,590)
            if not accepted:
                title("Insufficient calibration evidence",1160,300,(80,210,255))
            writer.write(panel)
            frame_rows.append(dict(frame=i,valid=accepted,reason=";".join(reasons),anchor=min(ANCHORS,key=lambda a:abs(i-a)),
                                   nearest_holdout=nearest,method=method,mapped=mapped,automatic_max_delta_m=agreement,**{k:v for k,v in paint.items() if k!="reason"}))
    finally:
        writer.release()
    capture=cv2.VideoCapture(str(dest/"review.mp4"))
    for i in FRAMES:
        ok,frame=capture.read()
        require(ok and frame.shape[:2]==(600,1920),"Incomplete video")
    require(not capture.grab(),"Extra video frames")
    capture.release()
    for name,rows in [("frames",frame_rows),("positions",positions)]:
        with (dest/(name+".csv")).open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            writer.writeheader();writer.writerows(rows)
    save(dest/"homographies.json",exported)
    save(dest/"summary.json",dict(source_sha256=SOURCE,frames=len(FRAMES),accepted=sum(r["valid"] for r in frame_rows),
         mapped=sum(r["mapped"] for r in frame_rows),reference_diagnostics=diagnostics,fit_frames=coverage.fit if coverage is not None else FIT,
         held_out_checks={i:checks[i] for i in held},nominal_pitch_m=[105,68],
         automatic_policy="Automatic estimates accepted only with manual-flow agreement within 0.5 m on visible grid, improved paint score and named checks when available",
         inputs={"motion":sha256(MOTION),"manual":sha256(manual or READINGS),"players":sha256(PILOT/"players.csv")}))
    if coverage is not None:
        save(dest/"coverage_audit.json",dict(frames=coverage.audit,blends=coverage.blend_checks))
    print(read(dest/"summary.json")["accepted"],"/",len(FRAMES),"frames accepted")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=DEST)
    parser.add_argument("--manual",type=Path)
    parser.add_argument("--coverage",action="store_true",help="Test forward, backward and combined references")
    args=parser.parse_args()
    require(not args.output_dir.exists(),"Choose a fresh output directory")
    with TemporaryDirectory(dir=args.output_dir.parent) as temp:
        folder=Path(temp)/"result";folder.mkdir()
        run(folder,args.manual,args.coverage)
        folder.rename(args.output_dir)
