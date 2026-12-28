"""Conservative offline participation decisions from the complete cached track histories."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import final_review as review
import participant_filter as pf

DEST=Path('outputs/retrospective-review')


def protected_role(p):
    # Even a transient official label is protected when corroborated by the existing pass.
    return (p['role'] in ('referee','uncertain_official') or
            p['role']=='goalkeeper' and (p['team'] in pf.TEAMS or p['raw']['keeper_confidence'] in ('low','moderate')))


def inside(p):
    """Conservative interior evidence, allowing extra uncertainty on provisional maps."""
    if p['xy'] is None or p['membership']!='active' or p['role'] not in ('player','goalkeeper'):
        return False
    x,y=p['xy'];margin=4 if p['status']=='accepted' else 8
    return abs(x)<52.5-margin and abs(y)<34-margin


def reliable_play(rows,fps):
    evidence=[p for p in rows if inside(p)]
    result={p['i'] for p in evidence if p['status']=='accepted'}
    for p in evidence:
        if sum(abs(p['i']-q['i'])<=round(.5*fps) for q in evidence)>=4:
            result.add(p['i'])
    return result


def far_side(p):
    if p['xy'] is None:return False
    x,y=p['xy']
    return abs(x)<55 and y<=(-30 if p['status']=='accepted' else -27)


def strongly_outside(p):
    if p['xy'] is None:return False
    margin=2 if p['status']=='accepted' else 4
    return pf.depth(p)>margin


def group_distances(people):
    """Distance to two nearest confident interior outfield observations, supporting only."""
    groups=defaultdict(list)
    for p in people:
        if inside(p) and p['role']=='player' and p['team_confidence'] in ('high','moderate'):
            groups[p['i']].append(p)
    result={}
    for p in people:
        if p['xy'] is None:continue
        others=[q['xy'] for q in groups[p['i']] if q['track']!=p['track']]
        if len(others)<4:continue
        coords=np.asarray(others);dist=np.sort(np.linalg.norm(coords-p['xy'],axis=1))
        result[p['key']]=(float(np.mean(dist[:2])),float(np.min(coords[:,1])-p['xy'][1]))
    return result


def residual_motion(rows,motion):
    """Local frame-to-frame foot displacement after cached field flow, in box heights/frame."""
    result=[]
    for a,b in zip(rows,rows[1:]):
        gap=b['i']-a['i']
        if not 0<gap<=5 or a['clipped'] or b['clipped']:continue
        transform=np.eye(3)
        for i in range(a['i']+1,b['i']+1):
            step=motion.get(i)
            if not step or not step['accepted'] or step['transform'] is None:
                transform=None;break
            transform=np.asarray(step['transform'],float)@transform
        if transform is None:continue
        predicted=pf.project([a['feet']],transform)[0]
        height=np.mean([a['box'][3]-a['box'][1],b['box'][3]-b['box'][1]])
        if height>0 and np.isfinite(predicted).all():
            result.append(float(np.linalg.norm(predicted-b['feet'])/(height*gap)))
    return result


def profile(rows,distances,motion,fps):
    geo=[p for p in rows if p['xy'] is not None]
    if not geo:return None
    xy=np.asarray([p['xy'] for p in geo]);xspan,yspan=np.percentile(xy,90,axis=0)-np.percentile(xy,10,axis=0)
    turf=[p['turf'] for p in geo if p['turf'] is not None]
    d=[distances[p['key']] for p in geo if p['key'] in distances]
    residual=residual_motion(rows,motion)
    n=len(geo)
    return dict(observations=len(rows),geometry=n,first=rows[0]['i'],last=rows[-1]['i'],
                duration=(rows[-1]['i']-rows[0]['i'])/fps,observed_seconds=n/fps,
                far_fraction=sum(far_side(p) for p in geo)/n,
                outside_fraction=sum(strongly_outside(p) for p in geo)/n,
                accepted_outside=sum(p['status']=='accepted' and strongly_outside(p) for p in geo),
                accepted_geometry=sum(p['status']=='accepted' for p in geo),
                median_x=float(np.median(xy[:,0])),median_y=float(np.median(xy[:,1])),
                xspan=float(xspan),yspan=float(yspan),
                kit_fraction=sum(p['color_team'] in pf.TEAMS for p in geo)/n,
                turf_samples=len(turf),nongrass_fraction=float(np.mean(np.asarray(turf)<.35)) if turf else None,
                previous_nonparticipant=sum(p['membership']=='nonparticipant' for p in geo)/n,
                previous_withheld=sum(p['membership'] in ('nonparticipant','uncertain') for p in geo)/n,
                group_samples=len(d),group_q20=float(np.percentile([v[0] for v in d],20)) if d else None,
                group_far_gap=float(np.median([v[1] for v in d])) if d else None,
                motion_samples=len(residual),motion_median=float(np.median(residual)) if residual else None)


def evidence_reason(s,has_play=False):
    """Positive evidence required; a lack of entry/association alone is never a rule."""
    if not s or s['geometry']<12 or s['observed_seconds']<1 or s['duration']<1.5:return None
    if s['geometry']<.65*s['observations']:return None
    nonkit=s['kit_fraction']<.25
    nongrass=s['turf_samples']>=8 and s['nongrass_fraction']>=.65
    outside=s['outside_fraction']>=.85 and (s['accepted_outside']>=8 or nongrass)
    if outside and s['duration']>=2.5:return 'sustained_corroborated_outside'
    # For people observed in play, only the stronger physical outside evidence may
    # remove a separate earlier/later episode. A wide player can linger at the line.
    if has_play:return None
    if s['group_samples']<.65*s['geometry'] or s['group_q20']<8 or s['group_far_gap']<1:return None
    static=(s['xspan']<=1.25 and s['yspan']<=3.5 and s['motion_samples']>=8 and s['motion_median']<=.10)
    if s['far_fraction']>=.85 and static and s['group_far_gap']>=3 and s['duration']>=2 and s['previous_nonparticipant']>=.35 and (nonkit or nongrass):
        return 'persistent_stationary_sideline_nonkit'
    # Static technical-area objects and people can look like either kit, so require
    # long repeated observations, camera-compensated stationarity and separated play.
    if (s['far_fraction']>=.90 and static and s['duration']>=5 and s['observed_seconds']>=1.7
            and abs(s['median_x'])<=38 and s['median_y']<=-27.5 and s['group_q20']>=12):
        return 'persistent_static_technical_area'
    # Sustained along-line movement with little cross-line excursion and repeated
    # prior withheld decisions; lower kit evidence corroborates a staff/warm-up cue.
    if (s['far_fraction']>=.85 and s['duration']>=7 and s['observed_seconds']>=4 and s['xspan']>=4
            and s['yspan']<=5 and s['group_far_gap']>=3 and s['previous_withheld']>=2/3 and s['median_y']<=-29
            and (nonkit or s['previous_withheld']>=.90)):
        return 'sustained_sideline_only_movement'
    return None


def episodes(rows,play,fps):
    """Keep complete nonparticipation history, splitting potential entry/exit intervals.

    Same-ID static evidence can span short gaps. Never join different track IDs;
    a large break with incompatible location/appearance is a new evidence episode.
    """
    part=[]
    for p in rows:
        if part:
            q=part[-1];gap=p['i']-q['i']
            xy_jump=p['xy'] is not None and q['xy'] is not None and np.linalg.norm(p['xy']-q['xy'])>5
            appearance_jump=p['lab'] is not None and q['lab'] is not None and np.linalg.norm(p['lab']-q['lab'])>28
            # Repeated stationary same-ID observations can support a decision across a gap.
            if gap>round(3*fps) or (gap>round(.75*fps) and (xy_jump or appearance_jump)) or (xy_jump and appearance_jump):
                yield part;part=[]
        if any(abs(p['i']-t)<=round(3*fps) for t in play):
            if part:yield part;part=[]
            continue
        part.append(p)
    if part:yield part


def continuation_veto(part,starts,ends,fps):
    """Only a protective check for fragmented IDs; no identity linkage is emitted."""
    for p,lookup,sign in ((part[0],ends,-1),(part[-1],starts,1)):
        if p['xy'] is None or p['team'] not in pf.TEAMS or p['lab'] is None:continue
        for j in range(1,round(fps)+1):
            for q in lookup.get(p['i']+sign*j,[]):
                if q['track']==p['track'] or q['team']!=p['team'] or q['xy'] is None or q['lab'] is None:continue
                if np.linalg.norm(p['xy']-q['xy'])<=3 and np.linalg.norm(p['lab']-q['lab'])<=15:
                    return True
    return False


def corroborated_special_history(rows):
    # Protect earlier role flicker when later/earlier official evidence is sustained.
    yellow=[p for p in rows if p['role']=='referee' and p['membership']=='official' and p['yellow']]
    keepers=[p for p in rows if p['role']=='goalkeeper' and protected_role(p)]
    return (len(yellow)>=5 and yellow[-1]['i']-yellow[0]['i']>=4) or bool(keepers)


def retrospect(people,motion,fps):
    tracks=defaultdict(list)
    for p in people:tracks[p['track']].append(p)
    distances=group_distances(people)
    plays={track:reliable_play(rows,fps) for track,rows in tracks.items()}
    starts,ends=defaultdict(list),defaultdict(list)
    for track,rows in tracks.items():
        if plays[track]:
            for part in pf.segments(rows,fps):
                if any(p['i'] in plays[track] for p in part):
                    starts[part[0]['i']].append(part[0]);ends[part[-1]['i']].append(part[-1])
    decisions={}; audit=[]
    for track,rows in tracks.items():
        play=plays[track]
        possible_play=[p['i'] for p in rows if inside(p)]
        for part in episodes(rows,play,fps):
            if not any(p['membership']=='active' for p in part):continue
            s=profile(part,distances,motion,fps)
            reason=evidence_reason(s,bool(play))
            if not reason:continue
            entry=dict(track=track,**s,reason=reason,ever_reliable_play=bool(play),
                       prior_active=sum(p['membership']=='active' for p in part),
                       protected_role=sum(protected_role(p) for p in part),excluded=0)
            if corroborated_special_history(rows):
                entry['reason']='protected_special_role_history';audit.append(entry);continue
            if continuation_veto(part,starts,ends,fps):
                entry['reason']='possible_active_fragment_continuation';audit.append(entry);continue
            # Exclude retrospective active/uncertain observations only when they
            # are in this evidenced interval. Individual credible inside or special
            # role rows cannot be suppressed, even if a track was mixed.
            for p in part:
                if p['membership'] not in ('active','uncertain') or protected_role(p) or inside(p):continue
                if any(abs(p['i']-i)<=round(fps) for i in possible_play):continue
                # Never suppress a clear infield observation based solely on history.
                if p['xy'] is not None and not far_side(p) and not strongly_outside(p):
                    if p['xy'][1]>-25.5 or reason=='sustained_corroborated_outside':continue
                decisions[p['key']]=reason
                entry['excluded']+=1
            audit.append(entry)
    return decisions,audit


def apply(people,decisions):
    updated=[]
    for p in people:
        row=dict(p,prior_membership=p['membership'],prior_participant_reason=p['participant_reason'],
                 prior_participant_confidence=p['participant_confidence'],retrospective_reason=decisions.get(p['key'],''))
        if p['key'] in decisions:
            row.update(membership='nonparticipant',participant_reason=decisions[p['key']],
                       participant_confidence='supported_estimate',display=None,analytics_eligible=False)
        updated.append(row)
    return updated


def reference_check(before,after):
    """Reuse frozen person matches; no box rematching and no new labels."""
    frozen=pf.read(review.tt.FROZEN)
    pf.require(pf.sha256(review.tt.ANNOTATIONS/'reference.json')==frozen['reference_sha256'] and
               pf.sha256(review.tt.ANNOTATIONS/'predictions.json')==frozen['prediction_package_sha256'],
               'Changed development reference')
    a={p['key']:p for p in before};b={p['key']:p for p in after}
    known=[m for m in frozen['matches'] if m['reference_category']!='unknown']
    tracked=[m for m in known if str(m['detection_row']) in a]
    changed=[]
    for m in tracked:
        key=str(m['detection_row']);p,q=a[key],b[key]
        if p['membership'] in ('active','official') and q['membership']=='nonparticipant':
            changed.append(dict(frame=m['output_frame'],detection_row=key,reference=m['reference_category'],reason=q['retrospective_reason']))
    return dict(known_matches=len(known),tracked_known=len(tracked),newly_excluded_known=changed)


def results(before,after,audit,meta):
    changed=[(p,q) for p,q in zip(before,after,strict=True) if q['retrospective_reason']]
    visible=[(p,q) for p,q in changed if p['membership']=='active']
    table=[]
    for reason in sorted({q['retrospective_reason'] for p,q in changed}):
        pairs=[(p,q) for p,q in changed if q['retrospective_reason']==reason]
        table.append(dict(reason=reason,new_nonparticipant=len(pairs),previously_active=sum(p['membership']=='active' for p,q in pairs),
                          previous_map_markers=sum(p['display'] is not None for p,q in pairs),
                          previous_analytics=sum(p['analytics_eligible'] for p,q in pairs)))
    report=dict(scope='retrospective full recording',frames=meta['processed_frames'],observations=len(before),
                new_nonparticipants=len(changed),previously_active=len(visible),previously_uncertain=len(changed)-len(visible),
                new_map_exclusions=sum(p['display'] is not None for p,q in changed),
                new_team_analytics_exclusions=sum(p['analytics_eligible'] for p,q in changed),
                active_exclusions_by_role=dict(Counter(p['role'] for p,q in visible)),by_reason=table,
                before_membership=dict(Counter(p['membership'] for p in before)),after_membership=dict(Counter(p['membership'] for p in after)),
                before_markers=review.tt.visual_counts(before),after_markers=review.tt.visual_counts(after),
                reference=reference_check(before,after),tracklet_audit=audit,
                limitations='Heuristic participation labels; unannotated staff/substitutes, no measured precision/recall. Provisional positions and track IDs can be unreliable. Role, team and calibrated geometry unchanged. Uncertain membership stays withheld.')
    return report


def run(dest,render_video):
    meta,people,status,pitch_report,baseline,_=review.load_inputs()
    fps=meta['output_fps'];n=meta['processed_frames']
    # Keep the exact owner-approved review geometry, including its rejected frames.
    frozen=pf.read(Path('outputs/final-review/homographies.json'))
    pf.require(set(frozen)==set(map(str,baseline)),'Final review frame mismatch')
    corrections={i:np.asarray(frozen[str(i)],float) for i,h in baseline.items()
                 if h is not None and not np.array_equal(h,frozen[str(i)])}
    pf.require(all((h is None)==(frozen[str(i)] is None) for i,h in baseline.items()),'Final calibration status changed')
    review.update_positions(people,corrections)
    motion,_=review.load_motion_options(pitch_report,set())
    decisions,audit=retrospect(people,motion,fps)
    after=apply(people,decisions)
    pf.require(len({p['key'] for p in after})==len(people),'Lost or duplicate detection rows')
    pf.require(all((p['role'],p['team'],p['status'])==(q['role'],q['team'],q['status']) for p,q in zip(people,after,strict=True)),
               'Role, team or calibration changed')
    pf.require(all(not protected_role(p) and not inside(p) and q['display'] is None and not q['analytics_eligible']
                   for p,q in zip(people,after) if q['retrospective_reason']),'Protected observation excluded')
    report=results(people,after,audit,meta)
    report['inputs']={str(p):pf.sha256(p) for p in (Path('outputs/final-review/homographies.json'),pf.PITCH/'calibration_status.json',
                     review.tt.FULL_PARTICIPANTS/'participants.csv',review.TEMPORAL/'team_observations.csv',pf.PEOPLE/'players.csv')}
    rows=[dict(pf.output_row(p),pre_temporal_team=p['pre_temporal_team'],team_confidence=p['team_confidence'],
               team_reason=p['team_reason'],role_confidence=p['role_confidence'],participant_confidence=p['participant_confidence'],
               prior_membership=p['prior_membership'],prior_participant_reason=p['prior_participant_reason'],
               prior_participant_confidence=p['prior_participant_confidence'],retrospective_reason=p['retrospective_reason']) for p in after]
    pf.write_csv(dest/'participants.csv',rows)
    frames,teams=pf.statistics(after,[(0,n)],fps)
    pf.require(sum(r['assigned'] for r in teams)==sum(p['analytics_eligible'] for p in after),'Analytics count mismatch')
    pf.write_csv(dest/'frames.csv',frames);pf.write_csv(dest/'teams.csv',teams)
    aggregates=[]
    for team in pf.TEAMS:
        selected=[r for r in teams if r['team']==team];row=dict(team=team,frames=len(selected))
        for key in selected[0]:
            if key in ('team','frame','timestamp_s'):continue
            values=[r[key] for r in selected if r[key] is not None]
            row[key+'_mean']=float(np.mean(values)) if values else None
            row[key+'_frames']=len(values)
        aggregates.append(row)
    pf.write_csv(dest/'aggregate_teams.csv',aggregates)
    if render_video:report['video_frames_verified']=review.render(dest,meta,after,status,corrections)
    pf.save(dest/'summary.json',report)
    print(report,flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=DEST)
    parser.add_argument('--audit-only',action='store_true',help='Write observations and analytics without video')
    args=parser.parse_args()
    pf.require(args.output_dir.resolve().is_relative_to(Path('outputs').resolve()) and not args.output_dir.exists(),'Choose a fresh ignored output directory')
    with TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        stage=Path(tmp)/'result';stage.mkdir()
        run(stage,not args.audit_only)
        stage.rename(args.output_dir)


if __name__=='__main__':main()
