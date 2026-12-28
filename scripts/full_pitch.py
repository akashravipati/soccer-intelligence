"""Resumable full-recording hybrid pitch review. Run locally, with existing caches."""
import argparse
import base64
from collections import Counter, defaultdict
import csv
from itertools import groupby
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from check_pitch_flow import features, direct_matches
from hybrid_coverage import Coverage, delta, named_errors, error_stats, blend
from hybrid_pitch import (marking, fit_reference, good_named, labels_for, read, transfer,
                          valid, alignment, paint_map, project, sha256, require, save)
from pitch_pilot import (DETECT, SOURCE, SIZE, START, END, field_gray, cached, fingerprint,
                         CACHE as PILOT_CACHE)
from map_pitch import motion_step
from pitch_geometry import PERIOD, reference
from tracking_experiments import sampled_images
from track_clip import load_phase1
from team_shape import COLORS

CACHE = Path("outputs/full-pitch-cache")
DEST = Path("outputs/full-pitch")
PILOT = Path("outputs/hybrid-owner-reviewed-25s")
MANUAL = Path("outputs/hybrid-coverage-cache/pitch-1479-1492-reviewed.json")
PEOPLE = Path("outputs/extended-shape")
CHUNK = 128
MAX_AGE = 30
VIDEO_SIZE = (1920, 600)
STATES = ("accepted", "provisional", "rejected")


def ranges(n):
    return [range(i, min(i + CHUNK, n)) for i in range(0, n, CHUNK)]


def inputs():
    meta, detections, _ = load_phase1(DETECT)
    summary = read(PEOPLE/"summary.json")
    require(meta["source_sha256"] == summary["source_sha256"] == SOURCE
            and meta["processed_frames"] == 3538 and tuple(meta["output_size"]) == SIZE
            and meta["sample_stride"] == 3 and abs(meta["output_fps"]-11.158771210496434)<1e-8,
            "Unexpected recording or sampling")
    for name in ("players.csv", "frames.csv"):
        require(sha256(PEOPLE/name)==summary["files"][name],f"Changed {name}")
    tracks=Path("outputs/extended-tracking/D/tracks.csv")
    require(sha256(tracks)==summary["inputs"][str(tracks)]
            and sha256(DETECT/"detections.csv")==summary["inputs"][str(DETECT/"detections.csv")],
            "Changed detection or tracking inputs")
    tracker=read(tracks.with_name("metrics.json"))
    require(tracker["configuration"]=="D" and tracker["start_frame"]==0
            and tracker["end_frame_exclusive"]==3538
            and tracker["tracker_config"]==read(Path("outputs/team-pilot-tracking-25s/D/metrics.json"))["tracker_config"],
            "Unexpected tracking configuration")
    lookup={str(k):(i,meta["classes"][str(cls)],conf,box)
            for i,items in enumerate(detections) for k,cls,conf,box in items}
    track_keys={}
    with tracks.open() as f:
        for row in csv.DictReader(f):
            track_keys[row["detection_row"]]=(row["output_frame"],row["track_id"])
    groups=defaultdict(list)
    with (PEOPLE/"players.csv").open() as f:
        for row in csv.DictReader(f):
            key=row["detection_row"];i=int(row["output_frame"])
            source,role,conf,box=lookup[key]
            require(track_keys.pop(key)==(row["output_frame"],row["track_id"])
                    and i==source and row["class"]==role and int(row["source_frame"])==3*i
                    and abs(float(row["timestamp_ms"])-i*1000/meta["output_fps"])<.001
                    and np.allclose([float(row["det_"+k]) for k in ("x1","y1","x2","y2")],box,atol=1e-6,rtol=0)
                    and row["final_role"] in ("player","goalkeeper","referee")
                    and row["final_team"] in COLORS,"Observation linkage mismatch")
            groups[i].append(row)
    require(not track_keys and sum(map(len,groups.values()))==56471,"Incomplete continuous observations")
    boxes={i:[dict(zip(("x1","y1","x2","y2"),d[3])) for d in items]
           for i,items in enumerate(detections)}
    return meta,groups,boxes


def pilot_inputs():
    comparison=read(PILOT/"comparison_to_88_89.json")
    summary=read(PILOT/"summary.json")
    require(summary["source_sha256"]==SOURCE and summary["inputs"]["manual"]==sha256(MANUAL),
            "Changed owner-reviewed pilot")
    h={int(i):None if v is None else np.asarray(v,float)
       for i,v in read(PILOT/"homographies.json").items()}
    require(set(h)==set(range(START,END)) and sum(v is not None for v in h.values())==258,
            "Incomplete reviewed pilot")
    provisional=set(comparison["provisional_frames"])
    require(len(provisional)==10 and all(h[i] is not None for i in provisional),"Missing pilot flags")
    labels=labels_for(MANUAL)
    held=set(labels)-set(read(MANUAL)["fit_frames"])
    gallery={i:h[i] for i in held if h[i] is not None and i not in provisional}
    require(len(gallery)==17,"Unexpected validated gallery")
    return h,provisional,labels,held,gallery


def identity(discover=False):
    paths=[DETECT/"metrics.json",DETECT/"detections.csv",PEOPLE/"players.csv",
           PILOT/"homographies.json",PILOT/"comparison_to_88_89.json",MANUAL,
           PILOT_CACHE/"motion.json"]
    paths += [Path(__file__).with_name(name) for name in (
        "full_pitch.py","hybrid_coverage.py","hybrid_pitch.py","pitch_geometry.py",
        "pitch_pilot.py","map_pitch.py","check_pitch_flow.py","pnl_model.py")]
    if discover:
        paths += [Path("models/pnl/manifest.json"),Path("configs/pnl-requirements.txt")]
    return dict(files={str(p):sha256(p) for p in paths},opencv=cv2.__version__,numpy=np.__version__)


def normalize(h):
    """Fix homogeneous sign without changing the projected coordinates."""
    h=np.asarray(h,float)
    if not np.isfinite(h).all() or h.shape!=(3,3):
        return None
    norm=np.linalg.norm(h)
    if not norm:
        return None
    h=h/norm
    return h if h[2]@[960,645,1]>0 else -h


def feature_record(image,boxes):
    points,desc=features(image,boxes)
    return dict(points=[k.pt for k in points],descriptors=None if desc is None else desc.tolist())


def as_features(record):
    return ([cv2.KeyPoint(float(x),float(y),1) for x,y in record["points"]],
            None if record["descriptors"] is None else np.asarray(record["descriptors"],np.float32))


def gallery_features(meta,boxes,gallery,root,key):
    folder=root/"gallery"
    requested=set(gallery)
    paths={i:folder/f"{i}.json" for i in requested}
    missing={i for i,path in paths.items() if not path.exists()}
    if missing:
        for i,image in sampled_images(meta,min(missing),max(missing)+1):
            if i in missing:
                cached(paths[i],[key,i],lambda:feature_record(image,boxes[i]))
    return {i:as_features(cached(path,[key,i],lambda:require(False,"Missing gallery feature")))
            for i,path in paths.items()}


def relocalize(image,boxes,gallery,descriptors,paint):
    """Direct static-turf view registration. Two spatially consistent gallery matches."""
    target=as_features(feature_record(image,boxes))
    matches=[]
    for i,h in gallery.items():
        pair=direct_matches(descriptors[i],target)
        if pair is None: continue
        p,q=pair
        if (np.ptp(q,axis=0)<[380,120]).any(): continue
        transform,_=cv2.findHomography(p,q,0)
        if transform is None or not np.isfinite(transform).all() or np.linalg.cond(transform)>1e9: continue
        forward=np.linalg.norm(project(p,transform)-q,axis=1)
        backward=np.linalg.norm(project(q,np.linalg.inv(transform))-p,axis=1)
        if not good_named({"registration":forward,"reverse":backward}): continue
        candidate=normalize(h@np.linalg.inv(transform))
        if candidate is None or not valid(candidate): continue
        world=project(q,candidate)
        keep=np.isfinite(world).all(axis=1)&(np.abs(world)<=[52.5,34]).all(axis=1)
        if keep.sum()<12 or cv2.contourArea(cv2.convexHull(world[keep].astype(np.float32)))<15: continue
        score=alignment(candidate,paint)
        if score.get("reason") or score["paint_within_10px"]<.45: continue
        matches.append(dict(frame=i,h=candidate,registration_median=float(np.median(forward)),inliers=len(p),paint=score))
    pairs=[]
    for j,a in enumerate(matches):
        for b in matches[j+1:]:
            if abs(a["frame"]-b["frame"])<PERIOD: continue
            disagreement=max(delta(a["h"],b["h"]),delta(b["h"],a["h"]))
            if disagreement<=2:
                pairs.append((disagreement,a,b))
    if not pairs:
        return dict(h=None,reason="no_agreeing_reviewed_views",matches=len(matches))
    d,a,b=min(pairs,key=lambda p:(p[0],-min(p[1]["inliers"],p[2]["inliers"])))
    selected=min((a,b),key=lambda p:p["paint"]["paint_median_px"])
    return dict(h=selected["h"],reason="",matches=len(matches),
                gallery=[a["frame"],b["frame"]],agreement_m=d,paint=selected["paint"])


def evidence(meta,boxes,gallery,root,key,discover):
    """Cache motion and sparse anchors by atomic blocks. Reuse the pilot LK steps."""
    source_motion=read(PILOT_CACHE/"motion.json")
    require(source_motion["sha256"]==fingerprint([source_motion["identity"],source_motion["value"]])
            and source_motion["identity"][:4]==[SOURCE,START,END,sha256(DETECT/"detections.csv")],
            "Pilot motion mismatch")
    known=source_motion["value"]
    n=meta["processed_frames"]
    desc=gallery_features(meta,boxes,gallery,root,key)
    backend=None
    all_motion,anchors={},{}
    stream=iter(sampled_images(meta,0,n))
    previous=None
    for block in ranges(n):
        path=root/"evidence"/f"{block.start:04d}.json"
        # Decode to the next block, and retain only the boundary image for missing computation.
        if path.exists():
            for expected in block:
                i,im=next(stream)
                require(i==expected,"Frame stream mismatch")
            previous=field_gray(im)
            value=cached(path,[key,block.start,block.stop,discover],lambda:require(False,"Missing evidence"))
        else:
            motion,sparse={},{}
            for expected in block:
                i,im=next(stream);require(i==expected,"Frame stream mismatch")
                gray=field_gray(im)
                if i:
                    if str(i) in known:
                        step=known[str(i)]
                    else:
                        transform,stats=motion_step(previous,gray,boxes[i-1],.5,.5)
                        step=dict(stats,transform=transform)
                    motion[str(i)]=step
                previous=gray
                if i%PERIOD==0 and not START<=i<END:
                    paint=paint_map(im,boxes[i])
                    row=relocalize(im,boxes[i],gallery,desc,paint)
                    row["automatic"]=None
                    # Existing model is a fit seed and annotation suggestion only.
                    if row["h"] is None and discover:
                        if backend is None:
                            from pnl_model import Backend
                            backend=Backend("mps")
                        _,camera=backend.get(i,im)
                        guess,stats=reference(camera)
                        if guess is not None:
                            stats.update(alignment(guess,paint))
                            if not stats.get("reason") and stats["paint_within_10px"]>=.45:
                                row["automatic"]=guess
                        row["automatic_stats"]=stats
                    sparse[str(i)]=row
            value=cached(path,[key,block.start,block.stop,discover],lambda:dict(motion=motion,anchors=sparse))
            print(f"Evidence {block.stop}/{n}",flush=True)
        all_motion.update({int(i):v for i,v in value["motion"].items()})
        anchors.update({int(i):v for i,v in value["anchors"].items()})
    require(set(all_motion)==set(range(1,n)),"Incomplete motion")
    return all_motion,anchors


def components(motion,n):
    """Restart coordinates at a failed/ill-conditioned flow edge."""
    transforms={0:np.eye(3)}; ids={0:0}; starts=[0]
    for i in range(1,n):
        step=motion[i];matrix=step.get("transform")
        chained=None
        if step["accepted"] and matrix is not None:
            chained=np.asarray(matrix,float)@transforms[i-1]
            norm=np.linalg.norm(chained)
            if norm: chained/=norm
            if not np.isfinite(chained).all() or np.linalg.cond(chained)>1e9: chained=None
        if chained is None:
            starts.append(i);transforms[i]=np.eye(3);ids[i]=i
        else:
            transforms[i]=chained;ids[i]=ids[i-1]
    return transforms,ids,[range(a,b) for a,b in zip(starts,starts[1:]+[n])]


def extra_labels(path,n):
    if path is None:return {},set()
    raw=read(path);labels=labels_for(path)
    labels={i:g for i,g in labels.items() if g}
    fit=set(raw.get("fit_frames",[]))&set(labels)
    require(all(i in range(n) and not START<=i<END for i in labels),
            "Additional full-recording labels must be outside frozen pilot")
    for i,g in labels.items():
        for name,pts in g.items():
            marking(name)
            require(pts.ndim==2 and pts.shape[1]==2 and len(pts)>0
                    and np.isfinite(pts).all() and ((pts>=0)&(pts<SIZE)).all(),"Invalid manual pixels")
    return labels,fit


def manual_references(labels,fit,anchors,transforms,ids,root,key):
    """Fit local groups using automatic/relocalized seeds or a four-point manual seed."""
    def calculate():
        result={}
        for i in sorted(fit):
            pool=sorted((j for j in fit if ids[j]==ids[i] and abs(j-i)<=60),key=lambda j:abs(j-i))[:5]
            if not pool:continue
            seeds=[]
            for j,row in sorted(anchors.items(),key=lambda p:abs(p[0]-i)):
                if ids[j]!=ids[i] or abs(j-i)>30:continue
                for field in ("h","automatic"):
                    if row.get(field) is not None:seeds.append((j,np.asarray(row[field],float)))
                if len(seeds)>=3:break
            for j in pool:
                world,image=[],[]
                for name,pts in labels[j].items():
                    curve=marking(name)
                    if len(curve)==1 and len(pts)==1:
                        world.append(curve[0]);image.append(pts[0])
                if len(world)>=4:
                    plane,_=cv2.findHomography(np.asarray(world),np.asarray(image),0)
                    if plane is not None and np.linalg.matrix_rank(plane)==3:
                        h=normalize(np.linalg.inv(plane))
                        if h is not None and valid(h):seeds.append((j,h))
            count=sum(len(pts)*(2 if len(marking(name))==1 else 1)
                      for j in pool for name,pts in labels[j].items())
            if count<8 or not seeds:continue
            try:
                h,stats=fit_reference(i,pool,labels,transforms,seeds[:4])
            except (ValueError,np.linalg.LinAlgError,cv2.error):
                continue
            if all(good_named(named_errors(h@transfer(transforms,j,i),labels[j])) for j in pool):
                result[str(i)]=dict(h=h,stats=stats)
        return result
    return {int(i):v for i,v in cached(root/"manual-fits.json",key,calculate).items()}


def spatial_check(group):
    """Require a meaningful named check before accepting a new interval."""
    points=np.vstack(list(group.values()))
    return len(group)>=2 and len(points)>=4 and np.ptp(points[:,0])>=160 and np.ptp(points[:,1])>=25


def classify_candidate(i,h,anchor,labels,held,transforms,ids,paint,kind):
    if h is None or not valid(h):return None
    stats=alignment(h,paint)
    if stats.get("reason") or stats["paint_within_10px"]<.45:return None
    checks=[j for j in held if ids[j]==ids[i] and abs(i-j)<=MAX_AGE]
    score=(0.,0.)
    if i in labels and not good_named(named_errors(h,labels[i])):return None
    if checks:
        nearest=min(checks,key=lambda j:abs(i-j))
        if not START<=nearest<END and not spatial_check(labels[nearest]):return None
        errors=named_errors(h@transfer(transforms,nearest,i),labels[nearest])
        if not good_named(errors):return None
        score=error_stats(errors)
        status="accepted"
    else:
        nearest=None
        status="provisional"
    method=f"{status}_{kind}_{anchor}"
    return dict(method=method,h=h,anchor=anchor,score=list(score),paint=stats,
                nearest=nearest,status=status)


def candidates(meta,boxes,anchors,manual,pilot,provisional,labels,held,transforms,ids,root,key):
    n=meta["processed_frames"]
    sources=[(i,np.asarray(row["h"],float),"view") for i,row in anchors.items() if row.get("h") is not None]
    sources.extend((i,np.asarray(row["h"],float),"manual") for i,row in manual.items())
    sources.extend((i,h,"pilot") for i,h in pilot.items() if h is not None and i not in provisional)
    # Frozen pilot entries retain the reviewed calibration status and geometry.
    stream=iter(sampled_images(meta,0,n));all_options={};diagnostics={}
    with (PILOT/"frames.csv").open() as f:
        pilot_stats={int(r["frame"]):r for r in csv.DictReader(f)}
    for block in ranges(n):
        path=root/"options"/f"{block.start:04d}.json"
        if path.exists():
            for expected in block:
                i,_=next(stream);require(i==expected,"Frame alignment")
            value=cached(path,[key,block.start,block.stop],lambda:require(False,"Missing options"))
        else:
            value={}
            for expected in block:
                i,image=next(stream);require(i==expected,"Frame alignment")
                if i in pilot:
                    h=pilot[i];status="provisional" if i in provisional else "accepted"
                    row=pilot_stats[i]
                    paint={name:float(row[name]) for name in ("paint_samples","paint_median_px","paint_within_10px") if row.get(name)}
                    opts=[] if h is None else [dict(h=h,anchor=i,method=f"{status}_frozen_pilot",
                        status=status,score=[0,0],paint=paint,nearest=int(row["nearest_holdout"]))]
                    value[str(i)]=dict(options=opts,reason=row["reason"] if h is None else "")
                    continue
                # An unvalidated cut cannot carry a continuous map across its boundary.
                if i and ids[i]!=ids[i-1]:
                    value[str(i)]=dict(options=[],reason="flow_boundary");continue
                paint=paint_map(image,boxes[i])
                options=[]
                near=[(j,h,kind) for j,h,kind in sources if ids[j]==ids[i] and abs(i-j)<=MAX_AGE]
                for j,ref,kind in near:
                    h=normalize(ref@transfer(transforms,i,j))
                    c=classify_candidate(i,h,j,labels,held,transforms,ids,paint,kind)
                    if c:options.append(c)
                left=[c for c in options if c["anchor"]<=i];right=[c for c in options if c["anchor"]>i]
                if left and right:
                    a=max(left,key=lambda c:c["anchor"]);b=min(right,key=lambda c:c["anchor"])
                    if max(delta(a["h"],b["h"]),delta(b["h"],a["h"]))<=2:
                        w=(i-a["anchor"])/(b["anchor"]-a["anchor"])
                        h=blend(a["h"],b["h"],w,i,transforms,i,i)
                        c=classify_candidate(i,h,i,labels,held,transforms,ids,paint,"blend")
                        if c:options.append(c)
                value[str(i)]=dict(options=options,reason="" if options else
                                   "no_reference_within_30_samples" if not near else "named_or_paint_gate")
            value=cached(path,[key,block.start,block.stop],lambda:value)
            print(f"Candidates {block.stop}/{n}",flush=True)
        all_options.update({int(i):v["options"] for i,v in value.items()})
        diagnostics.update({int(i):v["reason"] for i,v in value.items()})
    return all_options,diagnostics


def select(options,transforms,sections,pilot,motion):
    planner=Coverage.__new__(Coverage)
    planner.options={i:[(c["method"],np.asarray(c["h"],float),c["anchor"],c["score"],c["paint"])
                         for c in rows] for i,rows in options.items()}
    planner.baseline={i:None for i in options}
    planner.transforms=transforms;planner.path={};planner.audit={i:{} for i in options}
    fixed={i for i,h in pilot.items() if h is not None}
    for section in sections:
        planner.plan(section,fixed)
    rows={}
    for i,c in planner.path.items():
        if c is None:
            rows[i]=dict(status="rejected",h=None,reason="continuity" if options[i] else "insufficient_marking_support")
        else:
            # Match the exact selected option (method may repeat for alternatives).
            selected=next(r for r in options[i] if r["method"]==c[0] and np.array_equal(r["h"],c[1]))
            reason="" if selected["status"]=="accepted" else "local_named_check_required"
            if selected["method"]=="provisional_frozen_pilot":reason="prior_corner_check_failed"
            rows[i]=dict(selected,reason=reason)
            if selected["method"].endswith("_frozen_pilot"):
                rows[i]["score"]=None  # fixed, no new candidate scoring
    require(all(pilot[i] is None or np.array_equal(rows[i]["h"],pilot[i]) for i in pilot),
            "Frozen reviewed pilot changed")
    boundaries={r.start for r in sections[1:]}
    for i in sorted(rows):
        if i-1 not in rows or rows[i]["h"] is None or rows[i-1]["h"] is None:
            continue
        step=motion[i]
        d=float("inf")
        if step.get("accepted") and step.get("transform") is not None:
            transform=np.asarray(step["transform"],float)
            if np.isfinite(transform).all() and np.linalg.cond(transform)<=1e9:
                d=delta(rows[i]["h"],rows[i-1]["h"]@np.linalg.inv(transform))
        if i in boundaries and d>2.00001:
            # The components were optimized separately; explicitly withhold a
            # boundary observation if the cross-component edge cannot be checked.
            discard=i if i not in fixed else i-1
            require(discard not in fixed,"Frozen pilot continuity failed")
            rows[discard]=dict(status="rejected",h=None,reason="flow_boundary")
        else:
            require(d<=2.00001,"Continuity gate failed")
    return rows


def missing_intervals(rows):
    intervals=[]
    for status,group in groupby(sorted(rows),key=lambda i:rows[i]["status"]):
        indices=list(group)
        intervals.append(dict(status=status,first=indices[0],last=indices[-1],frames=len(indices)))
    return intervals


def suggest(rows,anchors,ids,labels,budget=12):
    """Greedy annotation pairs ranked by unsupported coverage near a check."""
    uncovered={i for i,r in rows.items() if r["status"]!="accepted" and not START<=i<END}
    eligible={i for i in anchors if i in uncovered and i not in labels}
    result=[]
    while eligible and len(result)+2<=budget:
        proposals=[]
        for check in eligible:
            fits=[j for j in eligible if ids[j]==ids[check] and 8<=abs(j-check)<=30]
            if not fits:continue
            def has_seed(j):
                return int(anchors[j].get("h") is not None or anchors[j].get("automatic") is not None)
            fit=max(fits,key=lambda j:(has_seed(j),-abs(abs(j-check)-PERIOD)))
            support={i for i in uncovered if ids[i]==ids[check] and abs(i-check)<=MAX_AGE}
            if support:proposals.append((len(support),has_seed(fit),fit,check,support))
        if not proposals:break
        _,seed,a,b,support=max(proposals,key=lambda p:(p[0],p[1],-p[3]))
        result.extend([dict(frame=a,role="fit",seed_available=bool(seed),
                            potential_frames=len(support),interval=[min(support),max(support)]),
                       dict(frame=b,role="validation",potential_frames=len(support),interval=[min(support),max(support)])])
        uncovered-=support
        eligible-=support|{a,b}
    return result


def report(rows,fps):
    intervals=missing_intervals(rows)
    counts=Counter(r["status"] for r in rows.values())
    def stats(keys):
        count=Counter(rows[i]["status"] for i in keys)
        return {s:count[s] for s in STATES}|{"frames":len(keys),"accepted_pct":100*count["accepted"]/len(keys)}
    segments=[]
    for _,items in groupby(sorted(rows),key=lambda i:int(i/fps//30)):
        keys=list(items)
        segments.append(dict(first=keys[0],last=keys[-1],start_s=keys[0]/fps,end_s=(keys[-1]+1)/fps,**stats(keys)))
    missing=[r|{"duration_s":r["frames"]/fps} for r in intervals if r["status"]=="rejected"]
    unsupported=[]
    for good,g in groupby(sorted(rows),key=lambda i:rows[i]["status"]=="accepted"):
        indices=list(g)
        if not good:unsupported.append(dict(first=indices[0],last=indices[-1],frames=len(indices),duration_s=len(indices)/fps))
    return dict(**stats(list(rows)),provisional_pct=100*counts["provisional"]/len(rows),
                rejected_pct=100*counts["rejected"]/len(rows),segments=segments,intervals=intervals,
                longest_rejected=max(missing,key=lambda r:r["frames"],default=None),
                longest_without_accepted=max(unsupported,key=lambda r:r["frames"],default=None),
                nominal_pitch_m=[105,68],sampling_fps=fps,
                limitations="Accepted = local named gate supported or frozen reviewed pilot; provisional = reviewed-view registration/flow or fit without local independent gate (including ten frozen pilot flags). No surveyed accuracy.")


def pixel(xy):
    return tuple(np.rint(np.asarray(xy)*7.5+[480,310]).astype(int))


def mapped_rows(i,people,result):
    rows=[]
    h=result["h"]
    for p in people:
        if p["final_role"]=="referee":continue
        xy=None;reason=result["reason"]
        if h is not None:
            point=project([[float(p["x_norm"])*SIZE[0],float(p["y_norm"])*SIZE[1]]],h)[0]
            if p["edge_box"]=="True" or not np.isfinite(point).all() or (np.abs(point)>[52.5,34]).any():
                reason="clipped_or_outside"
            else:xy=point.tolist()
        rows.append(dict(frame=i,detection_row=p["detection_row"],role=p["final_role"],team=p["final_team"],
                         status=result["status"],reason=reason,x_m=None if xy is None else xy[0],y_m=None if xy is None else xy[1]))
    return rows


def draw(image,i,fps,result,points):
    panel=np.full((600,1920,3),(24,30,34),np.uint8)
    panel[45:582,:960]=cv2.resize(image,(960,537))
    pitch=panel[:,960:];white=(224,233,221)
    cv2.rectangle(pitch,pixel([-52.5,-34]),pixel([52.5,34]),(60,106,49),-1)
    cv2.rectangle(pitch,pixel([-52.5,-34]),pixel([52.5,34]),white,2)
    cv2.line(pitch,pixel([0,-34]),pixel([0,34]),white,2)
    cv2.circle(pitch,pixel([0,0]),69,white,2)
    cv2.circle(pitch,pixel([0,0]),3,white,-1)
    for side in (-1,1):
        for depth,width in ((16.5,20.16),(5.5,9.16)):
            cv2.rectangle(pitch,pixel([side*52.5,-width]),pixel([side*(52.5-depth),width]),white,2)
        cv2.polylines(pitch,[np.array([pixel(v) for v in marking("left_arc" if side==-1 else "right_arc")])],False,white,2)
        cv2.circle(pitch,pixel([side*41.5,0]),3,white,-1)
    for p in points:
        if p["x_m"] is None:continue
        pt=pixel([p["x_m"],p["y_m"]]);color=COLORS[p["team"]]
        if p["role"]=="goalkeeper":cv2.drawMarker(pitch,pt,color,cv2.MARKER_DIAMOND,19,4,cv2.LINE_AA)
        else:
            cv2.circle(pitch,pt,6,(25,34,29),-1);cv2.circle(pitch,pt,5,color,-1,cv2.LINE_AA)
    def text(s,x,y,c=white):cv2.putText(panel,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,.65,c,2,cv2.LINE_AA)
    text(f"Original footage   {i/fps:.2f}s",20,30)
    status=result["status"]
    label=f"{status.upper()} | Nominal 105 x 68 m"
    if result["reason"]=="prior_corner_check_failed":label="PROVISIONAL | Prior corner check failed"
    text(label,980,30,white if status=="accepted" else (80,210,255))
    if status=="rejected":text("Insufficient calibration evidence",1160,300,(80,210,255))
    text("Blue T1 / Red T2 / Gray unknown / Diamond GK",990,590)
    return panel


def verify_video(path,count,fps):
    cap=cv2.VideoCapture(str(path))
    try:
        require(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-fps)<.001,"Invalid video FPS")
        for _ in range(count):
            ok,im=cap.read();require(ok and im.shape[:2]==VIDEO_SIZE[::-1],"Missing video frame")
        require(not cap.grab(),"Extra video frames")
    finally:cap.release()


def render(meta,groups,rows,root,key,dest,suggestions,labels,fit):
    fps=meta["output_fps"];n=meta["processed_frames"]
    root.mkdir(parents=True,exist_ok=True)
    stream=iter(sampled_images(meta,0,n));parts=[]
    # Source stills for the annotation editor are independently cached.
    wanted={s["frame"] for s in suggestions};stills={}
    positions={i:mapped_rows(i,groups[i],rows[i]) for i in rows}
    for block in ranges(n):
        path=root/f"{block.start:04d}.mp4";record=path.with_suffix(".json")
        reuse=record.exists()
        if reuse:
            info=read(record)
            require(info["key"]==[key,block.start,block.stop] and sha256(path)==info["sha256"],"Render cache mismatch")
        else:
            tmp=path.with_suffix(".partial.mp4")
            writer=cv2.VideoWriter(str(tmp),cv2.VideoWriter_fourcc(*"mp4v"),fps,VIDEO_SIZE)
            require(writer.isOpened(),"Cannot open local video writer")
        try:
            for expected in block:
                i,image=next(stream);require(i==expected,"Video alignment")
                if i in wanted:
                    ok,encoded=cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,97])
                    require(ok,"Reference preview failed")
                    stills[i]="data:image/jpeg;base64,"+base64.b64encode(encoded).decode()
                if not reuse:writer.write(draw(image,i,fps,rows[i],positions[i]))
        finally:
            if not reuse:writer.release()
        if not reuse:
            verify_video(tmp,len(block),fps);tmp.replace(path)
            save(record,dict(key=[key,block.start,block.stop],sha256=sha256(path)))
            print(f"Rendered {block.stop}/{n}",flush=True)
        parts.append(path)
    writer=cv2.VideoWriter(str(dest/"review.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),fps,VIDEO_SIZE)
    require(writer.isOpened(),"Cannot assemble video")
    try:
        for part,block in zip(parts,ranges(n),strict=True):
            cap=cv2.VideoCapture(str(part))
            try:
                for _ in block:
                    ok,image=cap.read();require(ok,"Missing chunk frame");writer.write(image)
                require(not cap.grab(),"Extra chunk frame")
            finally:cap.release()
    finally:writer.release()
    verify_video(dest/"review.mp4",n,fps)
    # Existing manual work is preserved in the export. New suggested frames are empty.
    extra={i:{name:v.tolist() for name,v in g.items()} for i,g in labels.items()}
    for s in suggestions:extra.setdefault(s["frame"],{})
    data=dict(labels=extra,images=stills,fit=sorted(set(fit)|{s["frame"] for s in suggestions if s["role"]=="fit"}),
              priority=[s["frame"] for s in suggestions],source_sha256=SOURCE,image_size=SIZE,fps=fps,
              reviewOnly=False,magnify=True,downloadName="pitch-full-references.json")
    if suggestions:
        (dest/"manual-editor.html").write_text(Path(__file__).with_name("calibration_editor.html").read_text().replace("__PACKAGE__",json.dumps(data)))
    with (dest/"positions.csv").open("w",newline="") as f:
        fields=["frame","detection_row","role","team","status","reason","x_m","y_m"]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        writer.writerows(r for i in sorted(positions) for r in positions[i])
    with (dest/"frames.csv").open("w",newline="") as f:
        fields=["frame","timestamp_s","status","reason","method","anchor","nearest","mapped"]
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for i,r in sorted(rows.items()):
            writer.writerow(dict(frame=i,timestamp_s=i/fps,status=r["status"],reason=r["reason"],
                method=r.get("method"),anchor=r.get("anchor"),nearest=r.get("nearest"),
                mapped=sum(p["x_m"] is not None for p in positions[i])))
    return Counter(p["status"] for ps in positions.values() for p in ps if p["x_m"] is not None)


def verify_report(dest,meta):
    summary=read(dest/"summary.json")
    require(summary["source_sha256"]==SOURCE and summary["frames"]==meta["processed_frames"],
            "Unexpected report provenance")
    for name,digest in summary["files"].items():
        require(sha256(dest/name)==digest,f"Changed output {name}")
    rows=read(dest/"calibration_status.json")
    require(set(map(int,rows))==set(range(meta["processed_frames"])),"Incomplete output frames")
    for row in rows.values():
        require(row["status"] in STATES and (row["h"] is None)==(row["status"]=="rejected"),
                "Inconsistent calibration state")
    with (dest/"positions.csv").open() as f:
        for row in csv.DictReader(f):
            known=rows[row["frame"]]["status"]
            require(row["status"]==known,"Position status mismatch")
            if row["x_m"]:
                require(known!="rejected" and abs(float(row["x_m"]))<=52.5 and abs(float(row["y_m"]))<=34,
                        "Invalid mapped position")
    verify_video(dest/"review.mp4",meta["processed_frames"],meta["output_fps"])
    print("Verified complete local result",dest,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",type=Path,default=DEST)
    parser.add_argument("--manual",type=Path,help="Additional full-recording manual JSON exported by the editor")
    parser.add_argument("--discover-pnl",action="store_true",help="Use existing sparse PnLCalib for annotation/fit seeds where relocalization fails")
    parser.add_argument("--preflight",action="store_true",help="Validate inputs only; no video decode or model inference")
    args=parser.parse_args()
    meta,groups,boxes=inputs()
    pilot,provisional,labels,held,gallery=pilot_inputs()
    key=identity(args.discover_pnl)
    additional,fit=extra_labels(args.manual,meta["processed_frames"])
    if args.preflight:
        print("Verified 3538 sampled frames, 56471 observations, 258 frozen pilot maps and 17 gallery references.")
        return
    require(args.output_dir.resolve().is_relative_to(Path("outputs").resolve()),
            "Choose an ignored output directory")
    if args.output_dir.exists():
        stored=read(args.output_dir/"summary.json")
        require(stored["inputs"]==key and stored["manual_sha256"]==(sha256(args.manual) if args.manual else None)
                and stored["discover_pnl"]==args.discover_pnl,"Choose a fresh output directory for changed inputs")
        verify_report(args.output_dir,meta)
        return
    # Use a separate evidence identity for each optional discovery setting.
    evidence_key=fingerprint([key,args.discover_pnl])
    root=CACHE/evidence_key
    motion,anchors=evidence(meta,boxes,gallery,root,evidence_key,args.discover_pnl)
    transforms,ids,sections=components(motion,meta["processed_frames"])
    run_key=fingerprint([evidence_key,sha256(args.manual) if args.manual else None])
    run_root=root/run_key
    manual=manual_references(additional,fit,anchors,transforms,ids,run_root,run_key)
    labels.update(additional);held.update(set(additional)-fit)
    options,diagnostics=candidates(meta,boxes,anchors,manual,pilot,provisional,labels,held,
                       transforms,ids,run_root,run_key)
    rows=select(options,transforms,sections,pilot,motion)
    for i,r in rows.items():
        if r["status"]=="rejected" and not options[i] and diagnostics[i]:
            r["reason"]=diagnostics[i]
    suggestions=suggest(rows,anchors,ids,labels)
    summary=report(rows,meta["output_fps"])
    manual_gate_results={}
    for j in sorted(held):
        r=rows[j]
        if r["h"] is not None:
            errors=named_errors(r["h"],labels[j])
            manual_gate_results[str(j)]=dict(status=r["status"],passed=good_named(errors),errors=errors)
        else:
            manual_gate_results[str(j)]=dict(status="rejected",passed=False)
    summary.update(rejection_reasons=dict(Counter(r["reason"] for r in rows.values() if r["status"]=="rejected")),
                   named_gate_results=manual_gate_results,discover_pnl=args.discover_pnl,source_sha256=SOURCE,inputs=key,manual_sha256=sha256(args.manual) if args.manual else None,
                   motion_components=len(sections),sparse_anchor_frames=len(anchors),
                   relocalized_anchors=sum(r["h"] is not None for r in anchors.values()),
                   automatic_seeds=sum(r.get("automatic") is not None for r in anchors.values()),
                   manual_fits=len(manual),annotation_suggestions=suggestions,
                   cache=str(run_root))
    args.output_dir.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        dest=Path(tmp)/"result";dest.mkdir()
        save(dest/"homographies.json",{i:r["h"] for i,r in rows.items()})
        save(dest/"calibration_status.json",rows)
        save(dest/"manual-review.json",suggestions)
        summary["mapped_observations"]=render(meta,groups,rows,run_root/"render",run_key,dest,suggestions,additional,fit)
        with (dest/"segments.csv").open("w",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(summary["segments"][0]))
            writer.writeheader();writer.writerows(summary["segments"])
        summary["files"]={p.name:sha256(p) for p in dest.iterdir() if p.is_file()}
        save(dest/"summary.json",summary)
        verify_report(dest,meta)
        dest.rename(args.output_dir)
    print(json.dumps({k:summary[k] for k in ("frames",*STATES,"accepted_pct","longest_rejected","longest_without_accepted")},indent=2))
    print(args.output_dir/"review.mp4")


if __name__=="__main__":main()
