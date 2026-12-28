"""One consolidated tactical review, with conservative assistant-supported calibration checks."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import full_pitch as fp
import participant_filter as pf
import temporal_teams as tt
from pitch_geometry import LINES, alignment, paint_map, valid
from pitch_pilot import cached, fingerprint, START, END
from hybrid_coverage import delta
from tracking_experiments import sampled_images

CACHE = Path('outputs/assistant-calibration-cache')
DEST = Path('outputs/final-review')
TEMPORAL = Path('outputs/temporal-teams-final')


def assistant_evidence(people, fps):
    """A far-side, yellow official moving predominantly along the touchline.

    Existing assistant subtype is a candidate only. Require local continuous
    motion, appearance and role agreement before even proposing a correction.
    """
    tracks = defaultdict(list)
    for p in people:
        if p['role']=='referee' and p['membership']=='official' and p['xy'] is not None:
            tracks[p['track']].append(p)
    result = defaultdict(list)
    for track, rows in tracks.items():
        for p in rows:
            i, xy = p['i'], p['xy']
            if p['official_subtype']!='assistant_candidate' or not p['yellow'] or xy[1]>=-28 or abs(xy[0])>=55:
                continue
            if p['status']!='provisional' or START<=i<END:
                continue
            q = [r for r in rows if abs(r['i']-i)<=round(1.5*fps) and r['yellow']
                 and abs(r['xy'][0])<55 and -40<r['xy'][1]<-27]
            if len(q)<8 or q[-1]['i']-q[0]['i']<8 or max(np.diff([r['i'] for r in q]))>7:
                continue
            if sum(r['raw']['class']=='referee' for r in q)<.4*len(q):
                continue
            locations=np.asarray([r['xy'] for r in q]); xspan,yspan=np.percentile(locations,90,axis=0)-np.percentile(locations,10,axis=0)
            y=float(np.median(locations[:,1]))
            if xspan>=1.2 and yspan<=3 and xspan>=.8*yspan and -33.5<y<-28:
                result[i].append(dict(key=p['key'],track=track,feet=p['feet'],y=float(xy[1]),history_y=y,
                                      observations=len(q),along_span=float(xspan),cross_span=float(yspan)))
    return dict(result)


def soft_error(points, h):
    """Penalty outside a broad band around the far line; zero within the band."""
    y=fp.project([p['feet'] for p in points],h)[:,1]
    if not np.isfinite(y).all():
        return float('inf')
    return float(np.mean(np.maximum(y+33.5,0)+np.maximum(-36-y,0)))


def y_adjust(h, amount):
    """One global homography, with the near touchline fixed in nominal space."""
    scale=1+amount/68
    return np.array([[1,0,0],[0,scale,34*(1-scale)],[0,0,1]])@h


def line_samples(h, line):
    inv=np.linalg.inv(h)
    xy=fp.project(line,inv)
    positive=(line@inv[2,:2]+inv[2,2]>0)
    keep=positive & np.isfinite(xy).all(axis=1) & (xy>=0).all(axis=1) & (xy<fp.SIZE).all(axis=1)
    return np.unique(xy[keep].astype(int),axis=0)


def line_errors(h,line,paint):
    distance,turf=paint
    pts=line_samples(h,line)
    if not len(pts):return np.empty(0),pts
    x,y=pts.T
    keep=turf[y,x]>0
    return distance[y[keep],x[keep]],pts[keep]


FAR=np.linspace([-52.5,-34],[52.5,-34],1001)
OTHER=LINES[1:]+[np.linspace(a,b,400) for a,b in (
    ([-52.5,-34],[-52.5,34]), ([52.5,-34],[52.5,34]), ([-52.5,34],[52.5,34]))]


def error_stats(residual):
    if not len(residual):return None
    residual=np.asarray(residual)
    return dict(n=len(residual),median=float(np.median(residual)),support=float(np.mean(residual<=10)))


def far_compare(a,b,paint):
    """Use the same visible horizontal bins for both hypotheses to prevent masking gains."""
    def bins(h):
        errors,points=line_errors(h,FAR,paint)
        groups=defaultdict(list)
        for e,p in zip(errors,points):groups[int(p[0])//8].append(float(e))
        return {k:float(np.median(v)) for k,v in groups.items()}
    x,y=bins(a),bins(b); shared=sorted(x.keys()&y.keys())
    if len(shared)<40 or (shared[-1]-shared[0])*8<400:return None
    return error_stats([x[k] for k in shared]),error_stats([y[k] for k in shared])


def other_compare(a,b,paint):
    """Retain support on the rest of the painted pitch, including individual visible lines."""
    old,new=[],[]
    for line in OTHER:
        x,_=line_errors(a,line,paint);y,_=line_errors(b,line,paint)
        if len(x)<25:continue
        if len(y)<.9*len(x) or not len(y):return False,None,None
        p,q=error_stats(x),error_stats(y)
        if q['median']>p['median']+1 or q['support']<p['support']-.02:return False,None,None
        old.extend(x);new.extend(y)
    if len(old)<50:return False,None,None
    p,q=error_stats(old),error_stats(new)
    return q['median']<=p['median']+.5 and q['support']>=p['support']-.01,p,q


def proposals(i,h,points,paint,alternatives):
    base=alignment(h,paint)
    initial=soft_error(points,h)
    far_base=far_compare(h,h,paint)
    audit=dict(frame=i,assistants=[p['key'] for p in points],before_soft=initial,
               baseline_far=None if far_base is None else far_base[0],baseline_paint=base,
               attempts=[],selected=None)
    if 'reason' in base or base['paint_within_10px']<.45:
        audit['reason']='baseline_paint_unverified';return audit
    candidates=[(f'far_offset_{m}',y_adjust(h,m)) for m in (.5,1.,1.5,2.)]
    candidates += [(c['method'],np.asarray(c['h'],float)) for c in alternatives if c['status']=='provisional']
    acceptable=[]
    for name,c in candidates:
        change=max(delta(c,h),delta(h,c))
        soft=soft_error(points,c)
        if not valid(c) or not np.isfinite(change) or change>2 or initial-soft<.25:continue
        far=far_compare(h,c,paint)
        if far is None:
            audit['attempts'].append(dict(method=name,reason='far_paint_unobservable'));continue
        a,b=far
        attempt=dict(method=name,before_far=a,after_far=b,after_soft=soft,grid_change=change)
        audit['attempts'].append(attempt)
        if b['support']<.45 or b['median']>a['median']-1 or b['support']<a['support']:
            attempt['reason']='far_paint_no_improvement';continue
        overall=alignment(c,paint)
        if ('reason' in overall or overall['paint_within_10px']<.45 or
            overall['paint_within_10px']<base['paint_within_10px']-.01 or
            overall['paint_median_px']>base['paint_median_px']+.5):
            attempt['reason']='overall_paint_regression';continue
        okay,old,new=other_compare(h,c,paint)
        if not okay:
            attempt['reason']='other_marking_regression';continue
        attempt.update(reason='paint_and_assistant_supported',other_before=old,other_after=new,overall=overall)
        # Paint dominates selection; assistant evidence is only a small tie-breaker.
        acceptable.append((b['median']+.1*soft,-b['support'],change,c,attempt))
    if acceptable:
        _,_,_,hnew,stats=min(acceptable,key=lambda x:x[:3]);audit['selected']=dict(h=hnew,**stats)
        audit['reason']='candidate_supported'
    else:audit['reason']='no_jointly_supported_candidate'
    return audit


def load_motion_options(report, interested):
    root=Path(report['cache']);motion={}; options={}
    for path in sorted((root.parent/'evidence').glob('*.json')):
        r=pf.read(path);pf.require(r['sha256']==fingerprint([r['identity'],r['value']]),'Motion cache checksum')
        motion.update({int(i):v for i,v in r['value']['motion'].items()})
    for path in sorted((root/'options').glob('*.json')):
        start=int(path.stem)
        if not any(start<=i<start+fp.CHUNK for i in interested):continue
        r=pf.read(path);pf.require(r['sha256']==fingerprint([r['identity'],r['value']]),'Option cache checksum')
        options.update({int(i):v['options'] for i,v in r['value'].items() if int(i) in interested})
    pf.require(set(motion)==set(range(1,report['frames'])) and set(options)==set(interested),'Incomplete motion/options')
    return motion,options


def continuity_filter(baseline,audits,motion):
    chosen={i:np.asarray(r['selected']['h'],float) for i,r in audits.items() if r['selected'] is not None}
    def runs():
        groups=[]
        for i in sorted(chosen):
            if not groups or i!=groups[-1][-1]+1:groups.append([])
            groups[-1].append(i)
        return groups
    # Only contiguous support is used, and all corrected and unchanged boundaries retain the old gate.
    while True:
        reject={i for g in runs() if len(g)<3 for i in g}
        for i in sorted({j for k in chosen for j in (k,k+1)}):
            if i not in motion or baseline.get(i) is None or baseline.get(i-1) is None:continue
            step=motion[i]
            if not step['accepted'] or step['transform'] is None:
                reject.update(k for k in (i-1,i) if k in chosen);continue
            a=chosen.get(i-1,baseline[i-1]);b=chosen.get(i,baseline[i])
            d=delta(b,a@np.linalg.inv(np.asarray(step['transform'],float)))
            if d>2.00001:reject.update(k for k in (i-1,i) if k in chosen)
        if not reject:break
        for i in reject:
            chosen.pop(i,None);audits[i]['reason']='temporal_or_continuity_gate'
    return chosen


def load_inputs():
    meta,people,status,report=pf.load()
    fps=meta['output_fps'];n=meta['processed_frames']
    people=tt.overlay_inputs(people,[(0,n)],fps,True)
    # Use the exact visually approved full team estimate, which was saved even in pilot mode.
    team_path=TEMPORAL/'team_observations.csv'
    cache=pf.read(TEMPORAL/'summary.json')
    for name,digest in cache['input_hashes'].items():
        pf.require(pf.sha256(Path(name))==digest,f'Temporal input changed: {name}')
    rows={r['detection_row']:r for r in pf.csv_rows(team_path)}
    pf.require(set(rows)=={p['key'] for p in people},'Temporal team cache incomplete')
    for p in people:
        r=rows[p['key']]
        pf.require(int(r['frame'])==p['i'] and r['track_id']==p['track'] and r['role']==p['baseline_role'] and r['baseline_team']==p['baseline_team'],
                   'Temporal decision linkage mismatch')
    people=[tt.apply_team(p,rows[p['key']]) for p in people]
    baseline={int(i):None if r['h'] is None else np.asarray(r['h'],float) for i,r in status.items()}
    _,_,boxes=fp.inputs()
    return meta,people,status,report,baseline,boxes


def audit(meta,people,status,report,baseline,boxes,pilot):
    evidence=assistant_evidence(people,meta['output_fps'])
    interested=set(evidence)
    if pilot:interested={i for i in interested if 70<=i/meta['output_fps']<100}
    motion,options=load_motion_options(report,interested)
    identity=dict(code=pf.sha256(Path(__file__)),pitch=report['files']['calibration_status.json'],
                  participants=pf.sha256(tt.FULL_PARTICIPANTS/'participants.csv'),teams=pf.sha256(TEMPORAL/'team_observations.csv'),
                  detections=pf.sha256(fp.DETECT/'detections.csv'),source=fp.SOURCE)
    folder=CACHE/fingerprint(identity);folder.mkdir(parents=True,exist_ok=True)
    audits={}
    missing=[]
    for i in sorted(interested):
        path=folder/f'{i:04d}.json'
        if path.exists():audits[i]=cached(path,[identity,i],lambda:pf.require(False,'Missing audit'))
        else:missing.append(i)
    if missing:
        selected=set(missing)
        for i,image in sampled_images(meta,min(missing),max(missing)+1):
            if i not in selected:continue
            paint=paint_map(image,boxes[i])
            audits[i]=cached(folder/f'{i:04d}.json',[identity,i],lambda:proposals(i,baseline[i],evidence[i],paint,options[i]))
    chosen=continuity_filter(baseline,audits,motion)
    result=dict(scope='70–100 s pilot' if pilot else 'full recording',assistant_candidate_frames=len(evidence),
                evaluated_frames=len(audits),accepted_corrections=len(chosen),reasons=dict(Counter(r['reason'] for r in audits.values())),
                proposal_rejections=dict(Counter(a['reason'] for r in audits.values() for a in r['attempts'])),
                baseline_far_observable=sum(r['baseline_far'] is not None for r in audits.values()),
                baseline_far_paint_support=[r['baseline_far']['support'] for r in audits.values() if r['baseline_far'] is not None],
                kept_frames=sorted(chosen),cache=str(folder),calibration_states=dict(Counter(r['status'] for r in status.values())),
                measurements='Nominal pitch metres, unverified physical dimensions. Painted line proxy uses original-resolution frames.')
    if chosen:
        result['correction_metrics']=[dict(frame=i,**{k:v for k,v in audits[i]['selected'].items() if k!='h'},before_soft=audits[i]['before_soft']) for i in sorted(chosen)]
    return chosen,result


def update_positions(people,corrections):
    for p in people:
        if p['i'] not in corrections or p['xy'] is None:continue
        point=fp.project([p['feet']],corrections[p['i']])[0]
        pf.require(np.isfinite(point).all(),'Corrected ground-contact projection invalid')
        p['xy']=point
        # Keep original membership and display eligibility; never manufacture a missing observation.
        if p['display'] is not None:
            p['display']=point.tolist() if abs(point[0])<=57 and abs(point[1])<=37.5 else None


def image_marker(panel,p):
    if p['membership'] not in ('active','official'):return
    x,y=np.rint(p['feet']/2).astype(int);y+=45
    if not (0<=x<960 and 45<=y<582):return
    color=pf.YELLOW if p['membership']=='official' else pf.COLORS[p['team']]
    # Small ground-contact symbols preserve the source image and work for rejected calibration too.
    cv2.drawMarker(panel,(x,y),(20,25,25),cv2.MARKER_DIAMOND,15,3,cv2.LINE_AA) if p['role']=='goalkeeper' else None
    if p['role']=='goalkeeper':cv2.drawMarker(panel,(x,y),color,cv2.MARKER_DIAMOND,13,2,cv2.LINE_AA)
    elif p['membership']=='official':
        cv2.rectangle(panel,(x-4,y-4),(x+4,y+4),(20,25,25),-1)
        cv2.rectangle(panel,(x-3,y-3),(x+3,y+3),color,-1)
    else:
        cv2.circle(panel,(x,y),5,(20,25,25),-1,cv2.LINE_AA)
        cv2.circle(panel,(x,y),4,color,-1,cv2.LINE_AA)


def render(dest,meta,people,status,corrections):
    fps=meta['output_fps'];n=meta['processed_frames'];groups=defaultdict(list)
    for p in people:groups[p['i']].append(p)
    writer=cv2.VideoWriter(str(dest/'review.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1920,600))
    pf.require(writer.isOpened(),'Cannot open review writer')
    try:
        # Reuse the original footage in the existing synchronized composite.
        for i,im in pf.read_frames(pf.PITCH/'review.mp4',[(0,n)],fps):
            panel=pf.draw_filtered(im[45:582,:960],i,fps,status,groups[i])
            for p in groups[i]:image_marker(panel,p)
            if i in corrections:
                cv2.putText(panel,'Paint + assistant support',(1380,49),0,.52,(80,210,255),1,cv2.LINE_AA)
            writer.write(panel)
    finally:writer.release()
    pf.verify_video(dest/'review.mp4',n,fps)
    return n


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit-only',action='store_true',help='Evaluate 70–100 s; no video')
    parser.add_argument('--output-dir',type=Path,default=DEST)
    args=parser.parse_args()
    meta,people,status,report,baseline,boxes=load_inputs()
    corrections,result=audit(meta,people,status,report,baseline,boxes,args.audit_only)
    if args.audit_only:
        path=CACHE/'pilot-summary.json';pf.save(path,result);print(result);return
    pf.require(args.output_dir.resolve().is_relative_to(Path('outputs').resolve()) and not args.output_dir.exists(),'Choose fresh ignored output directory')
    update_positions(people,corrections)
    with TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        dest=Path(tmp)/'result';dest.mkdir()
        result['video_frames_verified']=render(dest,meta,people,status,corrections)
        pf.save(dest/'summary.json',result)
        pf.save(dest/'homographies.json',{i:corrections.get(i,h) for i,h in baseline.items()})
        dest.rename(args.output_dir)
    print(result)


if __name__=='__main__':main()
