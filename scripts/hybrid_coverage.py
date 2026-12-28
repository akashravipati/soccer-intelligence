"""Evaluate multiple manual reference solutions in a common optical-flow coordinate system."""
from pathlib import Path
from itertools import combinations
import hashlib

import cv2
import numpy as np

from hybrid_pitch import (ANCHORS, FIT, FRAMES, START, fit_reference, flows, good_named,
                          labels_for, named_errors as original_errors, marking, transfer, read, save, valid, require,
                          sha256, MOTION, READINGS, SIZE, project, alignment, paint_map)
from pitch_checks import load

PREVIOUS = Path("outputs/hybrid-pitch-review-25s")
CACHE = Path("outputs/hybrid-coverage-cache")
GRID = np.array([(x,y) for x in range(100,1900,200) for y in (450,600,750,900,1000)])


def named_errors(h, group):
    """Clip new boundary segments at the camera horizon before measuring pixel residuals."""
    boundaries={"near_touchline","far_touchline","left_goal_line","right_goal_line"}
    errors=original_errors(h,{name:pts for name,pts in group.items() if name not in boundaries})
    from pitch_checks import distances
    plane=np.linalg.inv(h)
    for name,points in group.items():
        if name not in boundaries: continue
        a,b=marking(name)
        world=np.linspace(a,b,1001)
        depth=world@plane[2,:2]+plane[2,2]
        keep=depth*plane[2,2]>0
        curve=project(world[keep],plane)
        err=distances(points,curve) if len(curve)>1 else np.full(len(points),1e5)
        errors[name]=err.tolist()
    return errors


def blend(first, second, weight, frame, transforms, a, b):
    """Combine propagated ground-to-image projections, using a shared homogeneous scale."""
    p = transfer(transforms,a,frame) @ np.linalg.inv(first)
    q = transfer(transforms,b,frame) @ np.linalg.inv(second)
    p, q = p/p[2,2], q/q[2,2]
    return np.linalg.inv((1-weight)*p+weight*q)


def references(labels, transforms, auto, manual=None, fit=FIT):
    source = manual or READINGS
    fit_source = Path(__file__).with_name("hybrid_pitch.py").read_text().split("def run(",1)[0]
    key = [sha256(source),sha256(MOTION),hashlib.sha256(fit_source.encode()).hexdigest(),
           list(fit), list(ANCHORS)]
    cache = CACHE/("references-"+sha256(source)[:16]+".json")
    if cache.exists():
        data=read(cache)
        legacy = [key[0],key[1],"a90b6f92021711a2bfd9ac7b979bf9794846f978b7e422974baab590c4e4e70d",*key[3:]]
        # The first reference cache was created before the renderer-only refactor.
        require(data["key"]==key or (data["key"]==legacy and key[2]=="528801dff4a02553e66dac0ddbdbd597e476fd033d35e845ba2b49da4a08ec15"),"Reference cache mismatch")
        return {name:(v["anchor"],np.array(v["h"])) for name,v in data["references"].items()}
    seeds=[(i,h) for i,h in auto.items() if h is not None]
    result={}
    if manual and read(manual).get("parent_manual"):
        spec=read(manual)
        parent=Path(spec["parent_manual"])
        original=read(parent)
        require(all(original["labels"][str(i)]==spec["labels"][str(i)] for i in original["fit_frames"]),
                "Changed parent fit readings; create a new standalone fit")
        parent_cache=read(CACHE/("references-"+sha256(parent)[:16]+".json"))
        require(parent_cache["key"][0]==sha256(parent) and parent_cache["key"][1]==sha256(MOTION),
                "Parent reference cache mismatch")
        result.update(parent_cache["references"])
        for selected in spec["reference_sets"]:
            anchor=selected[len(selected)//2]
            near=sorted(seeds,key=lambda a:abs(a[0]-anchor))[:4]
            h, stats=fit_reference(anchor,selected,labels,transforms,near)
            name="local_"+"_".join(map(str,selected))
            result[name]=dict(anchor=anchor,h=h,stats=stats)
            print(name,stats["median_px"],flush=True)
        save(cache,dict(key=key,references=result))
        return {k:(v["anchor"],np.array(v["h"])) for k,v in result.items()}
    # Three original five-frame references plus small, local and global fits.
    for anchor in sorted(set(fit)|set(ANCHORS)):
        for count in ((2,3,5) if anchor in fit else (5,)):
            selected=sorted(sorted(fit,key=lambda i:abs(i-anchor))[:count])
            near=sorted(seeds,key=lambda a:abs(a[0]-anchor))[:3]
            h, stats=fit_reference(anchor,selected,labels,transforms,near)
            name=f"ref_{anchor}_{count}"
            result[name]=dict(anchor=anchor,h=h,stats=stats)
            print(name,stats["median_px"],flush=True)
    anchor=1474
    h,stats=fit_reference(anchor,list(fit),labels,transforms,sorted(seeds,key=lambda a:abs(a[0]-anchor))[:3])
    result["global"]=dict(anchor=anchor,h=h,stats=stats)
    save(cache,dict(key=key,references=result))
    return {k:(v["anchor"],np.array(v["h"])) for k,v in result.items()}


def error_stats(errors):
    return max(np.median(v) for v in errors.values()),max(max(v) for v in errors.values())


def delta(a,b):
    xy=project(GRID,a)
    other=project(GRID,b)
    keep=(np.abs(xy)<[52.5,34]).all(axis=1)&np.isfinite(other).all(axis=1)
    return float(np.max(np.linalg.norm(xy[keep]-other[keep],axis=1))) if keep.sum()>=4 else float("inf")


class Coverage:
    def __init__(self,labels,transforms,manual=None):
        self.labels=labels
        self.transforms=transforms
        self.fit = tuple(read(manual).get("fit_frames",FIT)) if manual else FIT
        require(set(self.fit).issubset(labels) and len(set(labels)-set(self.fit))>=4,"Invalid fit/check split")
        self.held=sorted(set(labels)-set(self.fit))
        self.baseline={int(k):np.array(v) if v is not None else None
                       for k,v in read(PREVIOUS/"homographies.json").items()}
        self.automatic={name:{i:h for i,(_,h) in load(path).items()}
                        for name,path in (("pnl",Path("outputs/pnl-pilot-25s/A")),
                                          ("roboflow",Path("outputs/pitch-comparison-25s/B")))}
        refs=references(labels,transforms,self.automatic["pnl"],manual,self.fit)
        self.refs=refs
        self.checks={}
        for name,(a,h) in refs.items():
            self.checks[name]={i:named_errors(h@transfer(transforms,i,a),group) for i,group in labels.items()}
        # Test combinations only for checks missing support from individual references.
        # A separate marking gate scores each blend; weights are selected on these gates.
        self.blend_checks={}
        for i in self.held:
            if any(good_named(checks[i]) for checks in self.checks.values()):
                continue
            def rank(h):
                med,worst=error_stats(named_errors(h,labels[i]))
                return max(med/9,worst/20)
            nearby=sorted([(name,h@transfer(transforms,i,a)) for name,(a,h) in refs.items()],
                          key=lambda item:rank(item[1]))[:12]
            best=None
            for (a,h),(b,k) in combinations(nearby,2):
                if delta(h,k)>3: continue
                for weight in np.linspace(.1,.9,9):
                    candidate=blend(h,k,weight,i,transforms,i,i)
                    score=rank(candidate)
                    if valid(candidate) and score<=1 and (best is None or score<best[0]):
                        best=(score,a,b,float(weight),candidate)
            if best:
                _,a,b,weight,h=best
                name=f"blend_{i}"
                refs[name]=(i,h)
                self.checks[name]={j:named_errors(h@transfer(transforms,j,i),group) for j,group in labels.items()}
                self.blend_checks[name]=dict(first=a,second=b,weight=weight,gate=i)
        print("Named gate support", {i:sum(good_named(c[i]) for c in self.checks.values()) for i in self.held},flush=True)
        self.audit={}
        self.options={}
        self.path={}

    def support(self,i,h,nearest):
        if not valid(h) or abs(i-nearest)>30:
            return None
        check=named_errors(h@transfer(self.transforms,nearest,i),self.labels[nearest])
        if not good_named(check):
            return None
        if i in self.labels and not good_named(named_errors(h,self.labels[i])):
            return None
        return error_stats(check)

    def choose(self,i,paint):
        nearest=min(self.held,key=lambda j:abs(i-j))
        baseline=self.baseline[i]
        candidates=[]
        for name,(anchor,ref) in self.refs.items():
            h=ref@transfer(self.transforms,i,anchor)
            checks=self.checks[name]
            if (valid(h) and abs(i-nearest)<=30 and good_named(checks[nearest])
                    and (i not in checks or good_named(checks[i]))):
                candidates.append((name,h,anchor,error_stats(checks[nearest])))
        # Combine the nearest passing reference on either side. Consensus is
        # checked again at the held-out frame and on current markings.
        left=[c for c in candidates if c[2]<=i]
        right=[c for c in candidates if c[2]>i]
        if left and right:
            a=max(left,key=lambda c:c[2]);b=min(right,key=lambda c:c[2])
            if delta(a[1],b[1])<=2:
                w=(i-a[2])/(b[2]-a[2])
                h=blend(a[1],b[1],w,i,self.transforms,i,i)
                check=self.support(i,h,nearest)
                if check is not None:
                    candidates.append(("combined",h,i,check))
        accepted=[]
        for name,h,anchor,check in candidates:
            stats=alignment(h,paint)
            if not stats.get("reason") and stats["paint_within_10px"]>=.45:
                accepted.append((name,h,anchor,check,stats))
        # Store every validated alternative for offline sequence selection.
        if baseline is not None:
            check=self.support(i,baseline,nearest)
            baseline_paint=alignment(baseline,paint)
            if check is not None and not baseline_paint.get("reason") and baseline_paint["paint_within_10px"]>=.45:
                accepted.append(("reviewed_baseline",baseline,i,check,baseline_paint))
        for name,run in self.automatic.items():
            h=run[i]
            if h is None or not valid(h): continue
            check=self.support(i,h,nearest)
            if check is None: continue
            stats=alignment(h,paint)
            if stats.get("reason") or stats["paint_within_10px"]<.45: continue
            if any(delta(c[1],h)<=.5 and stats["paint_median_px"] < c[4]["paint_median_px"]
                   for c in accepted):
                accepted.append((name,h,i,check,stats))
        self.options[i]=accepted
        self.audit[i]=dict(nearest=nearest,geometric_candidates=len(candidates),paint_candidates=len(accepted),
                           forward=any(c[2]<=i for c in accepted if c[0]!="combined"),
                           backward=any(c[2]>i for c in accepted if c[0]!="combined"),
                           combined=any(c[0]=="combined" or c[0].startswith("blend_") for c in accepted),
                           candidate_names=[c[0] for c in accepted],
                           automatic=any(c[0] in self.automatic for c in accepted))

    def plan(self, frames=FRAMES, fixed=()):
        """Maximize supported frames while rejecting discontinuous adjacent projections."""
        # Withholding a frame is always available. Every accepted-to-accepted
        # transition must agree with the optical-flow prediction within 2 m.
        # A large missing-frame cost prioritizes coverage over secondary scores.
        back={}
        old_options=[None]
        old_cost=np.array([0.])
        for i in frames:
            current=self.options[i]+[None]
            costs=np.full(len(current),np.inf)
            previous=np.zeros(len(current),int)
            if i>frames.start:
                motion=transfer(self.transforms,i,i-1)
                prev_xy=np.stack([project(GRID,c[1]@motion) if c else np.full(GRID.shape,np.nan)
                                  for c in old_options])
            for j,c in enumerate(current):
                if c is None:
                    k=int(np.argmin(old_cost))
                    costs[j]=old_cost[k]+(1e9 if i in fixed else 1000)
                    previous[j]=k
                    continue
                score=c[3][0]/9+.1*c[4]["paint_median_px"]/20
                if c[0].startswith("provisional_"):
                    score+=10
                if c[0]!="reviewed_baseline" and self.baseline[i] is not None:
                    score+=1
                transitions=old_cost.copy()
                if i>frames.start:
                    xy=project(GRID,c[1])
                    keep=(np.abs(xy)<[52.5,34]).all(axis=1)
                    if keep.sum()<4:
                        transitions[:-1]=np.inf
                    elif len(old_options)>1:
                        difference=np.linalg.norm(prev_xy[:-1,keep]-xy[keep],axis=2)
                        ranges=np.max(difference,axis=1)
                        transitions[:-1]+=np.where(np.isfinite(ranges)&(ranges<=2),ranges*.5,np.inf)
                k=int(np.argmin(transitions))
                costs[j]=transitions[k]+score
                previous[j]=k
            back[i]=previous
            old_cost,old_options=costs,current
        j=int(np.argmin(old_cost))
        for i in reversed(frames):
            options=self.options[i]
            c=options[j] if j<len(options) else None
            self.path[i]=c
            self.audit[i]["method"]=c[0] if c else "withheld"
            j=back[i][j]
        print("Continuity-aware accepted",sum(self.path[i] is not None for i in frames),flush=True)

    def result(self,i):
        selected=self.path[i]
        if selected is None:
            reason=("continuity" if self.options[i] else
                    "named_markings" if not self.audit[i]["geometric_candidates"] else "paint")
            return None,[reason],{},"withheld"
        return selected[1],[],selected[4],selected[0]
