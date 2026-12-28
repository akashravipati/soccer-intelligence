"""Reversible role/participant review using the completed full-recording caches."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from full_pitch import (inputs, read, require, sha256, save, project, SIZE, SOURCE, COLORS,
                        draw as base_draw, verify_video)
from team_shape import shape
from classify_teams import TEAMS, FEATURE_SCALE

PITCH = Path("outputs/full-pitch")
ROLE = Path("outputs/role-refinement-extended")
TEAMS_SPEC = Path("outputs/team-pilot-classification-25s/metrics.json")
PEOPLE = Path("outputs/extended-shape")
PILOT_INTERVALS = [(60,85),(120,145),(250,275)]
YELLOW = (0,220,255)


def csv_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def feature(row,fields):
    if any(row.get(k) in ("",None) for k in fields):
        return None
    x=np.asarray([float(row[k]) for k in fields])
    return x if np.isfinite(x).all() else None


def yellow_appearance(vec,prototypes):
    """Discard the red-contaminated official prototype from the old experiment."""
    return bool(vec is not None and vec[1]<=15 and vec[2]>=35 and
                min(np.linalg.norm(vec-p) for p in prototypes)<=16)


def team_appearance(row,centers,limits):
    vec=feature(row,("lab_l","lab_a","lab_b"))
    if vec is None or float(row.get("coverage") or 0)<.4 or row["role_overlap"]=="True":
        return "unknown"
    distances=np.linalg.norm(centers-vec*FEATURE_SCALE,axis=1)
    a,b=np.argsort(distances)
    margin=(distances[b]-distances[a])/max(distances.sum(),1e-9)
    return TEAMS[a] if distances[a]<=limits[a] and margin>=.20 else "unknown"


def load():
    meta,groups,_=inputs()
    report=read(PITCH/"summary.json")
    require(report["source_sha256"]==SOURCE and report["frames"]==meta["processed_frames"]
            and abs(report["sampling_fps"]-meta["output_fps"])<1e-8,"Pitch cache mismatch")
    for name in ("homographies.json","calibration_status.json","positions.csv","review.mp4"):
        require(sha256(PITCH/name)==report["files"][name],f"Changed pitch cache {name}")
    source_summary=read(PEOPLE/"summary.json")
    require(sha256(ROLE/"roles.csv")==source_summary["inputs"][str(ROLE/"roles.csv")]
            and sha256(TEAMS_SPEC)==source_summary["inputs"][str(TEAMS_SPEC)],"Changed role/color evidence")
    role={p["detection_row"]:p for p in csv_rows(ROLE/"roles.csv")}
    matrices=read(PITCH/"homographies.json");status=read(PITCH/"calibration_status.json")
    require(set(matrices)==set(status)==set(map(str,range(meta["processed_frames"]))),"Missing calibration")
    spec=read(TEAMS_SPEC)
    centers=np.asarray([spec["centroids_lab"][t] for t in TEAMS])*FEATURE_SCALE
    limits=[spec["distance_limits"][t] for t in TEAMS]
    prototypes=[np.asarray(p["center"]) for p in read(ROLE/"metrics.json")["prototypes"]["referee"]
                if p["center"][1]<=15 and p["center"][2]>=35]
    require(len(prototypes)==2,"Expected the two yellow official prototypes")
    baseline={p["detection_row"]:p for p in csv_rows(PITCH/"positions.csv")}
    observations=[]
    for i in range(meta["processed_frames"]):
        st=status[str(i)]["status"]
        h=None if matrices[str(i)] is None else np.asarray(matrices[str(i)],float)
        require((h is None)==(st=="rejected"),"Calibration state mismatch")
        for p in groups[i]:
            key=p["detection_row"];cue=role[key]
            require(int(cue["output_frame"])==i and all(float(cue["det_"+k])==float(p["det_"+k])
                    for k in ("x1","y1","x2","y2")),"Role cue detection linkage")
            xy=None
            feet=np.array([float(p["x_norm"])*SIZE[0],float(p["y_norm"])*SIZE[1]])
            box=np.array([float(p["det_"+k]) for k in ("x1","y1","x2","y2")])
            # Test ground-contact clipping directly; old edge_box also includes torso crop flags.
            clipped=p["edge_box"]=="True" or box[0]<=1 or box[2]>=SIZE[0]-1 or box[3]>=SIZE[1]-1
            if h is not None and not clipped:
                projected=project([feet],h)[0]
                # Reject horizon crossings or physically implausible extrapolation.
                if ((h[2]@[feet[0],feet[1],1])*(h[2]@[960,645,1])>0
                        and np.isfinite(projected).all() and (np.abs(projected)<[110,80]).all()):
                    xy=projected
            lab=feature(cue,("role_lab_l_scaled","role_lab_a","role_lab_b"))
            color_team=team_appearance(p,centers,limits)
            old=baseline.get(key)
            require((old is None)==(p["final_role"]=="referee"),"Old map role mismatch")
            if old is not None:
                require(int(old["frame"])==i and old["role"]==p["final_role"] and old["team"]==p["final_team"]
                        and old["status"]==st,"Old map linkage mismatch")
            observations.append(dict(raw=p,i=i,key=key,track=p["track_id"],xy=xy,feet=feet,box=box,
                                     clipped=clipped,status=st,lab=lab,yellow=yellow_appearance(lab,prototypes),
                                     color_team=color_team,old=old,turf=None,
                                     baseline_role=p["final_role"],baseline_team=p["final_team"]))
    require(len(observations)==56471,"Observation count mismatch")
    return meta,observations,status,report


def segments(observations,fps):
    tracks=defaultdict(list)
    for p in observations:tracks[p["track"]].append(p)
    for track,rows in tracks.items():
        group=[]
        for p in rows:
            if group:
                q=group[-1];gap=p["i"]-q["i"]
                changed=(p["lab"] is not None and q["lab"] is not None and np.linalg.norm(p["lab"]-q["lab"])>28)
                jump=(p["xy"] is not None and q["xy"] is not None and np.linalg.norm(p["xy"]-q["xy"])>5)
                if gap>round(.75*fps) or (changed and (jump or gap>2)):
                    yield group
                    group=[]
            group.append(p)
        if group:yield group


def window(group,p,fps,seconds):
    return [q for q in group if abs(q["i"]-p["i"])<=round(seconds*fps)]


def role_decision(p,recent):
    """Only yellow appearance can promote intermittent officials in this recording."""
    role=p["baseline_role"];team=p["baseline_team"]
    yellow=sum(q["yellow"] for q in recent)
    direct=sum(q["baseline_role"]=="referee" for q in recent)
    player=sum(q["baseline_role"]=="player" for q in recent)
    votes=Counter(q["color_team"] for q in recent if q["baseline_role"]=="player" and q["color_team"] in TEAMS)
    common,n=votes.most_common(1)[0] if votes else ("unknown",0)
    if role=="goalkeeper" and not (p["yellow"] and direct>=3):
        return role,team,"reviewed_keeper"
    # A nonyellow detector referee amidst consistent team-colored outfield evidence.
    if role=="referee" and not p["yellow"] and yellow<=1 and player>=3 and n>=3 and n>=.75*sum(votes.values()) and p["color_team"]==common:
        return "player",common,"outfield_appearance_and_history"
    if role=="referee":
        return "referee","unknown","detector_official"
    if role=="player" and not p["yellow"] and p["color_team"]=="unknown" and yellow>=5 and direct>=3 and yellow>=.75*len(recent) and n<=1:
        return "referee","unknown","yellow_history_appearance_lapse"
    if p["yellow"] and yellow>=3 and direct>=2 and yellow>=.45*len(recent):
        return "referee","unknown","yellow_and_detector_history"
    # Strong distinctive yellow clothing with sustained visibility in the playing area.
    inside=sum(q["xy"] is not None and abs(q["xy"][0])<50 and -26<q["xy"][1]<30 for q in recent)
    if p["yellow"] and yellow>=5 and yellow>=.75*len(recent) and inside>=5:
        return "referee","unknown","yellow_infield_history"
    if p["yellow"] and yellow>=3 and yellow>=.6*len(recent):
        return "uncertain_official","unknown","yellow_role_uncertain"
    return role,team,"baseline_role"


def depth(p):
    """Signed distance beyond the nearest nominal pitch boundary."""
    if p["xy"] is None:return None
    x,y=p["xy"]
    return float(max(abs(x)-52.5,abs(y)-34))


def deep(p):
    return p["xy"] is not None and abs(p["xy"][0])<49.5 and -26<p["xy"][1]<31


def far_band(p):
    return p["xy"] is not None and p["xy"][1]<=(-30 if p["status"]=="accepted" else -27.5)


def outside_margin(p):
    d=depth(p)
    return d is not None and d>(2 if p["status"]=="accepted" else 4)


def membership(p,recent,fps):
    role=p["role"]
    eligible=[q for q in recent if q["xy"] is not None and q["role"] in ("player","goalkeeper")]
    interior=sum(deep(q) for q in eligible)
    has_interior=interior>=3
    geometries=[q for q in recent if q["xy"] is not None]
    duration=(recent[-1]["i"]-recent[0]["i"])/fps if recent else 0
    if role=="referee":
        # Assistant referees can stand or move along the touchline.
        touch=sum(q["xy"] is not None and abs(abs(q["xy"][1])-34)<=5 and abs(q["xy"][0])<57 for q in geometries)
        farout=sum(outside_margin(q) for q in geometries)
        if len(geometries)>=8 and duration>=1 and farout/len(geometries)>=.85 and touch<.3*len(geometries):
            return "nonparticipant","official_far_outside_history",""
        subtype="assistant_candidate" if len(geometries)>=5 and touch>=.6*len(geometries) else "official"
        return "official","official_role",subtype
    if role=="uncertain_official":
        return "uncertain","possible_official",""
    if role=="goalkeeper":
        return "active","reviewed_keeper",""
    if p["xy"] is None:
        if has_interior:return "active","recent_infield_history",""
        return "uncertain","unavailable_ground_position",""
    # Do not remove a plausible continuous player temporarily outside the boundary.
    if has_interior:
        return "active","recent_infield_history" if depth(p)>=0 or far_band(p) else "infield_player",""
    if len(eligible)>=8 and duration>=1.0:
        outside=sum(outside_margin(q) for q in eligible)
        far=sum(far_band(q) for q in eligible)
        if outside>=.8*len(eligible) and outside_margin(p):
            supported=sum(q["status"]=="accepted" and outside_margin(q) for q in eligible)>=3
            turf=[q["turf"] for q in eligible if q["turf"] is not None]
            supported |= len(turf)>=4 and np.median(turf)<.35
            if supported:
                return "nonparticipant","persistent_outside_boundary",""
            return "uncertain","provisional_outside_unconfirmed",""
        if far>=.8*len(eligible) and far_band(p):
            xy=np.asarray([q["xy"] for q in eligible])
            span=np.percentile(xy,90,axis=0)-np.percentile(xy,10,axis=0)
            stable=np.linalg.norm(span)<=2.5
            team_support=sum(q["color_team"] in TEAMS for q in eligible)/len(eligible)
            turf=[q["turf"] for q in eligible if q["turf"] is not None]
            nongrass=len(turf)>=4 and np.median(turf)<.35
            # Corroborated stationary sideline staff/bench evidence; provisional
            # geometry alone is insufficient for a positive exclusion.
            if duration>=1.5 and stable and (nongrass or team_support<.30):
                return "nonparticipant","stationary_sideline_nonkit_or_nongrass",""
            # Persistent sideline-only track without evidence of entering play.
            return "uncertain","sideline_membership_unresolved",""
    if depth(p)>0:
        if depth(p)<=3:
            return "active","possible_boundary_restart",""
        return "uncertain","outside_without_infield_history",""
    if far_band(p) and p["color_team"]=="unknown" and p["baseline_team"]=="unknown":
        return "uncertain","unresolved_far_boundary",""
    return "active","visible_infield_candidate",""


def turf_fraction(image,p):
    """Approximate surface immediately beneath measured detector feet (half-scale image)."""
    x,y=np.rint(p["feet"]/2).astype(int)
    width=max(2,min(12,round((p["box"][2]-p["box"][0])/8)))
    height=max(2,min(7,round((p["box"][3]-p["box"][1])/12)))
    if p["clipped"] or y+height>=image.shape[0]:return None
    patch=image[y+1:y+height+1,max(0,x-width):min(image.shape[1],x+width+1)]
    if patch.size==0:return None
    hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
    return float(((hsv[:,:,0]>=22)&(hsv[:,:,0]<=90)&(hsv[:,:,1]>=35)&(hsv[:,:,2]>=30)).mean())


def read_frames(path,intervals,fps):
    c=cv2.VideoCapture(str(path))
    try:
        require(c.isOpened() and abs(c.get(cv2.CAP_PROP_FPS)-fps)<.001 and int(c.get(cv2.CAP_PROP_FRAME_COUNT))==3538,
                "Mismatched cached composite")
        for first,end in intervals:
            require(c.set(cv2.CAP_PROP_POS_FRAMES,first),"Cannot seek cached review")
            for i in range(first,end):
                ok,im=c.read()
                require(ok and im.shape[:2]==(600,1920) and round(c.get(cv2.CAP_PROP_POS_FRAMES))==i+1,
                        "Cached review frame mismatch")
                yield i,im
    finally:c.release()


def add_foot_evidence(observations,intervals,fps):
    groups=defaultdict(list)
    for p in observations:groups[p["i"]].append(p)
    mask=set()
    for a,b in intervals:mask.update(range(max(0,a-round(5*fps)),min(3538,b+round(5*fps))))
    blocks=[]
    for i in sorted(mask):
        if not blocks or i!=blocks[-1][1]:blocks.append([i,i+1])
        else:blocks[-1][1]=i+1
    for i,im in read_frames(PITCH/"review.mp4",blocks,fps):
        image=im[45:582,:960]
        for p in groups[i]:p["turf"]=turf_fraction(image,p)


def classify(observations,fps):
    for group in segments(observations,fps):
        # Restrict local evidence to existing D track fragments; no identity relinking.
        for p in group:
            p["role"],p["team"],p["role_reason"]=role_decision(p,window(group,p,fps,1.25))
        for p in group:
            recent=window(group,p,fps,4.)
            p["membership"],p["participant_reason"],p["official_subtype"]=membership(p,recent,fps)
            p["display"]=None
            if p["membership"] in ("active","official") and p["xy"] is not None:
                x,y=p["xy"]
                if abs(x)<=57 and abs(y)<=37.5:p["display"]=[float(x),float(y)]
            p["analytics_eligible"]=(p["membership"]=="active" and p["role"]=="player" and p["team"] in TEAMS)
    return observations


def draw_filtered(image,i,fps,status,people):
    result=status[str(i)]
    panel=base_draw(image,i,fps,result,[])
    pitch=panel[:,960:]
    # Leave a visible buffer outside the touchlines for restarts and assistants.
    pitch[574:]=(24,30,34)
    pitch[40:574]=cv2.warpAffine(pitch, np.array([[.94,0,28.8],[0,.94,8.6]]), (960,600), borderValue=(24,30,34))[40:574]
    for p in people:
        if p["display"] is None:continue
        xy=tuple(np.rint(np.asarray(p["display"])*7.05+[480,300]).astype(int))
        color=YELLOW if p["membership"]=="official" else COLORS[p["team"]]
        if p["membership"]=="official":
            x,y=xy
            cv2.rectangle(pitch,(x-6,y-6),(x+6,y+6),(25,34,29),-1)
            cv2.rectangle(pitch,(x-5,y-5),(x+5,y+5),color,-1)
        elif p["role"]=="goalkeeper":cv2.drawMarker(pitch,xy,color,cv2.MARKER_DIAMOND,19,4,cv2.LINE_AA)
        else:
            cv2.circle(pitch,xy,6,(25,34,29),-1)
            cv2.circle(pitch,xy,5,color,-1,cv2.LINE_AA)
    cv2.rectangle(panel,(960,574),(1919,599),(24,30,34),-1)
    cv2.putText(panel,"Team circles | GK diamonds | Yellow officials",(980,592),
                cv2.FONT_HERSHEY_SIMPLEX,.64,(240,240,240),2,cv2.LINE_AA)
    return panel


def write_csv(path,rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def output_row(p):
    xy=p["xy"];display=p["display"];old=p["old"]
    return dict(frame=p["i"],detection_row=p["key"],track_id=p["track"],detector_role=p["raw"]["class"],
                baseline_role=p["baseline_role"],baseline_team=p["baseline_team"],role=p["role"],team=p["team"],
                membership=p["membership"],role_reason=p["role_reason"],participant_reason=p["participant_reason"],
                official_subtype=p["official_subtype"],calibration=p["status"],foot_x=p["feet"][0],foot_y=p["feet"][1],
                edge_clipped=p["clipped"],turf_fraction=p["turf"],yellow_appearance=p["yellow"],color_team=p["color_team"],
                raw_pitch_x=None if xy is None else xy[0],raw_pitch_y=None if xy is None else xy[1],
                signed_boundary_m=depth(p),display_x=None if display is None else display[0],
                display_y=None if display is None else display[1],
                previous_map=bool(old and old["x_m"]),analytics_eligible=p["analytics_eligible"])


def statistics(chosen,intervals,fps):
    groups=defaultdict(list)
    for p in chosen:groups[p["i"]].append(p)
    frames=[];teams=[]
    for first,end in intervals:
        for i in range(first,end):
            rows=groups[i]
            counts=Counter(p["membership"] for p in rows)
            frames.append(dict(frame=i,timestamp_s=i/fps,observations=len(rows),
                               active=counts["active"],official=counts["official"],
                               nonparticipant=counts["nonparticipant"],uncertain=counts["uncertain"]))
            for team in TEAMS:
                selected=[p for p in rows if p["analytics_eligible"] and p["team"]==team]
                supported=[p for p in selected if p["raw"]["shape_exclusion"]==""
                           or p["role_reason"]=="outfield_appearance_and_history"]
                image=[(float(p["raw"]["x_norm"]),float(p["raw"]["y_norm"])) for p in supported if not p["clipped"]]
                accepted=[p["xy"] for p in supported if p["status"]=="accepted" and p["xy"] is not None
                          and depth(p)<=0]
                result=dict(frame=i,timestamp_s=i/fps,team=team,assigned=len(selected),
                            keepers=sum(p["membership"]=="active" and p["role"]=="goalkeeper" and p["team"]==team for p in rows),
                            accepted_geometry=len(accepted),provisional_team_rows=sum(p["status"]=="provisional" for p in selected),
                            rejected_team_rows=sum(p["status"]=="rejected" for p in selected))
                for prefix,coords in (("image",image),("nominal",accepted)):
                    result.update({prefix+"_"+k:v for k,v in shape(coords).items() if k!="hull"})
                teams.append(result)
    return frames,teams


def summary(chosen,intervals,fps):
    def count(rows):
        old=[p for p in rows if p["old"] and p["old"]["x_m"]]
        excluded=[p for p in old if p["membership"] not in ("active","official")]
        official=[p for p in old if p["membership"]=="official"]
        return dict(observations=len(rows),old_mapped=len(old),
                    filtered_mapped=sum(p["display"] is not None for p in rows),
                    baseline_map_nonparticipants=sum(p["membership"]=="nonparticipant" for p in excluded),
                    baseline_map_uncertain=sum(p["membership"]=="uncertain" for p in excluded),
                    old_team_marker_now_official=len(official),
                    baseline_map_removed_reasons=dict(Counter(p["participant_reason"] for p in excluded)),
                    participant_reasons=dict(Counter(p["participant_reason"] for p in rows)),
                    role_corrections=dict(Counter(p["role_reason"] for p in rows if p["role"]!=p["baseline_role"])),
                    displayed_officials=sum(p["membership"]=="official" and p["display"] is not None for p in rows),
                    displayed_assistant_candidates=sum(p["official_subtype"]=="assistant_candidate" and p["display"] is not None for p in rows),
                    active_outside_preserved=sum(p["membership"]=="active" and p["display"] is not None and depth(p)>0 for p in rows),
                    membership_by_calibration={s:dict(Counter(p["membership"] for p in rows if p["status"]==s))
                                               for s in ("accepted","provisional","rejected")})
    report=count(chosen)
    report["intervals"]=[dict(first=a,last_exclusive=b,start_s=a/fps,end_s=b/fps,**count([p for p in chosen if a<=p["i"]<b]))
                         for a,b in intervals]
    report["team_analytics"]="Only active assigned outfield observations. Image-space geometry applies prior uncertainty exclusions; nominal geometry uses accepted calibration and in-bounds feet only."
    report["limitations"]="Heuristic estimates; no new participant annotations. Unresolved membership withheld separately. Provisional positions displayed with calibration flag; rejected coordinates unavailable. Assistant subtype is a candidate, not validated."
    return report


def run(dest,full):
    meta,observations,status,report=load()
    fps=meta["output_fps"]
    intervals=[(0,meta["processed_frames"])] if full else [(round(a*fps),round(b*fps)) for a,b in PILOT_INTERVALS]
    add_foot_evidence(observations,intervals,fps)
    classify(observations,fps)
    chosen=[p for p in observations if any(a<=p["i"]<b for a,b in intervals)]
    groups=defaultdict(list)
    for p in chosen:groups[p["i"]].append(p)
    frame_rows,team_rows=statistics(chosen,intervals,fps)
    write_csv(dest/"participants.csv",[output_row(p) for p in chosen])
    write_csv(dest/"frames.csv",frame_rows);write_csv(dest/"teams.csv",team_rows)
    aggregates=[]
    for team in TEAMS:
        rows=[r for r in team_rows if r["team"]==team]
        aggregate=dict(team=team,frames=len(rows))
        for key in rows[0]:
            if key in ("team","frame","timestamp_s"):continue
            vals=[r[key] for r in rows if r[key] is not None]
            aggregate[key+"_mean"]=float(np.mean(vals)) if vals else None
            aggregate[key+"_frames"]=len(vals)
        aggregates.append(aggregate)
    write_csv(dest/"aggregate_teams.csv",aggregates)
    result=summary(chosen,intervals,fps)
    result.update(source_sha256=SOURCE,full=full,inputs={"players":sha256(PEOPLE/"players.csv"),
        "roles":sha256(ROLE/"roles.csv"),"pitch":sha256(PITCH/"calibration_status.json"),
        "review":report["files"]["review.mp4"]})
    # Reconcile every original tracked observation in the selected time range.
    require(len({p["key"] for p in chosen})==len(chosen),"Duplicate decisions")
    require(all(p["display"] is None for p in chosen if p["membership"] in ("nonparticipant","uncertain") or p["status"]=="rejected"),
            "Ineligible marker escaped")
    path=dest/("review.mp4" if full else "comparison.mp4")
    writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"mp4v"),fps,(1920,600))
    require(writer.isOpened(),"Cannot create review")
    try:
        for i,im in read_frames(PITCH/"review.mp4",intervals,fps):
            filtered=draw_filtered(im[45:582,:960],i,fps,status,groups[i])
            if full:panel=filtered
            else:
                panel=np.full((600,1920,3),(24,30,34),np.uint8)
                panel[:,:960]=im[:,:960]
                panel[70:370,960:1440]=cv2.resize(im[:,960:],(480,300))
                panel[70:370,1440:]=cv2.resize(filtered[:,960:],(480,300))
                cv2.putText(panel,"Previous",(980,40),0,.8,(240,240,240),2)
                cv2.putText(panel,"Filtered",(1460,40),0,.8,(240,240,240),2)
                c=Counter(p["membership"] for p in groups[i])
                for j,line in enumerate((f"Calibration: {status[str(i)]['status']}",
                     f"Active {c['active']}   Officials {c['official']}",
                     f"Excluded {c['nonparticipant']}   Unresolved {c['uncertain']}",
                     "Yellow squares: officials | Diamonds: keepers",
                     "Unresolved membership withheld from map and counts")):
                    cv2.putText(panel,line,(980,410+j*32),0,.63,(235,235,235),1,cv2.LINE_AA)
            writer.write(panel)
    finally:writer.release()
    verify_video(path,sum(b-a for a,b in intervals),fps)
    result["video_frames_verified"]=sum(b-a for a,b in intervals)
    save(dest/"summary.json",result)
    print(result,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full",action="store_true",help="Render the entire cached recording")
    parser.add_argument("--output-dir",type=Path)
    args=parser.parse_args()
    dest=args.output_dir or Path("outputs/participant-full" if args.full else "outputs/participant-pilot")
    require(dest.resolve().is_relative_to(Path("outputs").resolve()) and not dest.exists(),
            "Choose fresh ignored output directory")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder=Path(tmp)/"result";folder.mkdir()
        run(folder,args.full)
        folder.rename(dest)
    print(dest)
