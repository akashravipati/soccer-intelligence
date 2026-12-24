"""Roster-constrained identity hypotheses over cached team and tracking observations."""
import argparse
from collections import Counter, defaultdict, deque
import csv
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np

from classify_teams import TEAMS, COLORS, read_csv, load_inputs
from tracking_experiments import (load_embeddings, provenance, require, sampled_images,
                                  sha256, write_json, quantiles)

MATCH_MIN = .86
MARGIN = .05
NOVELTY_MAX = .78
CONTINUATION_MIN = .80
INIT_FRAMES = 3
HISTORY_MAX_AGE = 5
CONTINUITY_MAX_AGE = 2


def pool_for(row, keeper_teams):
    """Return a reviewed/estimated compatible pool and whether evidence permits a new ID."""
    role = row['class']
    if row['possible_role'] or row['role_overlap'] == 'True':
        return None, False
    if role == 'referee':
        return 'official', float(row['confidence']) >= .75
    if role == 'goalkeeper':
        team = keeper_teams.get(int(row['track_id']))
        return (team + ':keeper', float(row['confidence']) >= .75) if team else (None, False)
    if role != 'player':
        return None, False
    raw, aggregate = row['raw_team'], row['aggregated_team']
    if raw in TEAMS and aggregate in TEAMS and raw != aggregate:
        return None, False
    if row['mixed_team_votes'] == 'True' or row['prior_majority_conflict'] == 'True':
        return None, False
    if aggregate in TEAMS:
        return aggregate + ':player', raw == aggregate and row['uncertain'] == 'False'
    return None, False


class Registry:
    def __init__(self, variant='baseline'):
        self.variant = variant
        self.delayed = variant in ('delayed', 'combined')
        self.historical = variant in ('history', 'combined')
        self.bridge = variant in ('continuity', 'combined')
        self.identities = {}
        self.bindings = {}
        self.counts = Counter()
        self.events = []
        self.track_evidence = defaultdict(lambda: deque(maxlen=INIT_FRAMES))

    def update_track_evidence(self, row, pool, strong, feature):
        """Recent raw team/role evidence, independent of registry assignments."""
        track, frame = int(row['track_id']), int(row['output_frame'])
        history = self.track_evidence[track]
        raw = row['raw_team']
        role = row['class']
        if row['possible_role'] or row['role_overlap'] == 'True' or row['prior_majority_conflict'] == 'True':
            history.clear()
            return history
        # Accepted raw jersey votes can rebuild local evidence after older mixed votes.
        raw_pool = raw + ':player' if role == 'player' and raw in TEAMS else None
        evidence_pool = pool if strong else raw_pool if self.historical else None
        if history and (frame - history[-1]['frame'] > HISTORY_MAX_AGE
                        or history[-1]['role'] != role
                        or (evidence_pool is not None and evidence_pool != history[-1]['pool'])):
            history.clear()
        if evidence_pool and float(row['confidence']) >= .65:
            if self.delayed and not self.historical and history and frame != history[-1]['frame'] + 1:
                history.clear()
            history.append({'frame': frame, 'pool': evidence_pool, 'role': role,
                            'feature': feature, 'detection_row': int(row['detection_row'])})
        return history

    @staticmethod
    def consistent_tracklet(history, pool, frame, consecutive=False):
        if len(history) < INIT_FRAMES or any(e['pool'] != pool for e in history):
            return False
        frames = [e['frame'] for e in history]
        if consecutive and frames != list(range(frame-INIT_FRAMES+1, frame+1)):
            return False
        return min(float(a['feature'] @ b['feature']) for a in history for b in history) >= MATCH_MIN

    def historical_pool(self, row, history, feature):
        if not self.historical or len(history) < INIT_FRAMES or row['class'] != 'player':
            return None
        frame = int(row['output_frame'])
        pool = history[-1]['pool']
        team = pool.split(':')[0]
        if (not pool.endswith(':player') or frame-history[-1]['frame'] > HISTORY_MAX_AGE
                or frame-history[0]['frame'] > 2*HISTORY_MAX_AGE
                or row['raw_team'] not in ('unknown', team)
                or row['aggregated_team'] not in ('unknown', team)
                or row['possible_role'] or row['role_overlap'] == 'True'
                or row['prior_majority_conflict'] == 'True'
                or not self.consistent_tracklet(history, pool, frame)):
            return None
        if min(float(feature @ e['feature']) for e in history) < MATCH_MIN:
            return None
        return pool

    @staticmethod
    def bridge_allowed(row, item, feature, sim):
        frame = int(row['output_frame'])
        team = item['pool'].split(':')[0]
        if (not item['pool'].endswith(':player') or row['class'] != 'player'
                or row['raw_team'] != 'unknown' or row['aggregated_team'] not in ('unknown', team)
                or row['possible_role'] or row['role_overlap'] == 'True'
                or row['mixed_team_votes'] == 'True' or row['prior_majority_conflict'] == 'True'
                or frame != item['last_frame']+1 or frame-item.get('last_reliable_frame', -100) > CONTINUITY_MAX_AGE
                or sim < MATCH_MIN or float(feature @ item['last_feature']) < MATCH_MIN):
            return False
        position = np.array([(float(row['det_x1'])+float(row['det_x2']))/2, float(row['det_y2'])])
        height = (float(row['det_y2'])-float(row['det_y1'])+item['last_height'])/2
        return np.linalg.norm(position-item['last_position_px']) <= .75*height

    def allocate(self, pool):
        limit = 1 if pool.endswith(':keeper') else 10 if pool.endswith(':player') else float('inf')
        if self.counts[pool] >= limit:
            return None
        self.counts[pool] += 1
        prefix = {'team_1:player': 'T1-P', 'team_2:player': 'T2-P',
                  'team_1:keeper': 'T1-GK', 'team_2:keeper': 'T2-GK', 'official': 'OFF'}[pool]
        identity = f'{prefix}{self.counts[pool]:02d}'
        self.identities[identity] = {'pool': pool, 'history': [], 'prototype': None}
        return identity

    def observe(self, identity, row, feature, learn):
        track = int(row['track_id'])
        item = self.identities[identity]
        previous = item.get('last_track_id')
        if previous is not None and self.bindings.get(previous) == identity:
            del self.bindings[previous]
        self.bindings[track] = identity
        if learn or item['prototype'] is None:
            # Retain the cached embedding row history and a normalized running appearance mean.
            item['history'].append(int(row['detection_row']))
            total = item.get('feature_sum', np.zeros_like(feature)) + feature
            item['feature_sum'] = total
            item['prototype'] = total / np.linalg.norm(total)
        item.update(last_track_id=track, last_frame=int(row['output_frame']),
                    last_timestamp_ms=float(row['timestamp_ms']), status='visible',
                    last_feature=feature, last_height=float(row['det_y2'])-float(row['det_y1']),
                    last_position_px=[(float(row['det_x1']) + float(row['det_x2'])) / 2,
                                      float(row['det_y2'])])
        if learn:
            item['last_reliable_frame'] = int(row['output_frame'])

    def process_frame(self, rows, features, keeper_teams):
        visible_tracks = {int(row['track_id']) for row in rows}
        used = set()
        pending = []
        output = []
        for item in self.identities.values():
            item['status'] = 'missing'

        def finish(row, identity, reason, pool, candidates, similarity=None, learn=False, evidence=None):
            track = int(row['track_id'])
            former = self.identities[identity].get('last_track_id') if identity else None
            if identity:
                require(identity not in used, 'Persistent identity assigned twice in one frame')
                used.add(identity)
                self.observe(identity, row, features[int(row['detection_row'])], learn)
            event = {'output_frame': row['output_frame'], 'timestamp_ms': row['timestamp_ms'],
                     'detection_row': row['detection_row'], 'track_id': track,
                     'persistent_id': identity, 'previous_owner_track_id': former,
                     'pool': pool, 'decision': reason, 'cosine_similarity': similarity,
                     'raw_team': row['raw_team'], 'aggregated_team': row['aggregated_team'],
                     'team_margin': row['distance_margin'], 'team_vote_fraction': row['majority_fraction'],
                     'appearance_history_updated': bool(identity and learn), 'candidates': candidates,
                     'additional_evidence': evidence or {}}
            self.events.append(event)
            output.append({**row, 'persistent_id': identity or '', 'identity_pool': pool or '',
                           'identity_decision': reason, 'identity_similarity': similarity})

        # Reserve continuing tracks first. A contradictory role/team or appearance abstains.
        for row in rows:
            track, frame = int(row['track_id']), int(row['output_frame'])
            feature = features[int(row['detection_row'])]
            pool, strong = pool_for(row, keeper_teams)
            history = self.update_track_evidence(row, pool, strong, feature)
            historical = False
            if not strong:
                recovered_pool = self.historical_pool(row, history, feature)
                if recovered_pool:
                    pool, historical = recovered_pool, True
            evidence = {'historical_team': historical,
                        'tracklet_detection_rows': [e['detection_row'] for e in history]}
            bound = self.bindings.get(track)
            if bound:
                item = self.identities[bound]
                sim = float(feature @ item['prototype'])
                if self.bridge and not strong and not historical and self.bridge_allowed(row, item, feature, sim):
                    finish(row, bound, 'uncertain_continuation', item['pool'], [], sim, False,
                           {**evidence, 'last_reliable_frame': item['last_reliable_frame'],
                            'previous_feature_similarity': float(feature @ item['last_feature'])})
                    continue
                if pool != item['pool'] or sim < CONTINUATION_MIN:
                    finish(row, None, 'bound_track_conflict_or_uncertainty', pool,
                           [{'identity': bound, 'similarity': sim, 'pool': item['pool']}], sim)
                    continue
                if frame == item['last_frame'] + 1:
                    finish(row, bound, 'historical_continuation' if historical else 'continuation', pool, [], sim, strong, evidence)
                    continue
            if not strong and not historical:
                finish(row, None, 'insufficient_team_or_role_evidence', pool, [])
                continue
            pending.append((row, pool, feature, strong, evidence))

        # Evaluate all missing candidates against the same frame state, before making assignments.
        proposals = []
        contenders = defaultdict(list)
        for row, pool, feature, strong, evidence in pending:
            track = int(row['track_id'])
            candidates = []
            for identity, item in self.identities.items():
                if item['pool'] != pool or identity in used:
                    continue
                if item['last_track_id'] in visible_tracks and item['last_track_id'] != track:
                    continue
                candidates.append({'identity': identity, 'similarity': float(feature @ item['prototype']),
                                   'last_track_id': item['last_track_id'], 'last_frame': item['last_frame'],
                                   'last_timestamp_ms': item['last_timestamp_ms']})
            candidates.sort(key=lambda c: (-c['similarity'], c['identity']))
            proposals.append((row, pool, candidates, strong, evidence))
            for candidate in candidates:
                if candidate['similarity'] >= NOVELTY_MAX:
                    contenders[candidate['identity']].append((candidate['similarity'], track))

        for row, pool, candidates, strong, evidence in sorted(proposals, key=lambda p: (-float(p[0]['confidence']), int(p[0]['track_id']))):
            track = int(row['track_id'])
            best = candidates[0] if candidates else None
            similarity = best['similarity'] if best else None
            if best and similarity >= MATCH_MIN:
                other = candidates[1]['similarity'] if len(candidates) > 1 else -1.0
                rivals = [score for score, tid in contenders[best['identity']] if tid != track]
                rival = max(rivals, default=-1.0)
                evidence = {**evidence, 'runner_up_similarity': other, 'rival_similarity': rival,
                            'assignment_margin': similarity-max(other,rival)}
                if (similarity - max(other, rival) >= MARGIN and best['identity'] not in used):
                    finish(row, best['identity'], 'reacquire' if best['last_track_id'] == track else 'reassign',
                           pool, candidates, similarity, strong, evidence)
                else:
                    finish(row, None, 'ambiguous_missing_identity', pool, candidates, similarity, evidence=evidence)
            elif best and similarity >= NOVELTY_MAX:
                finish(row, None, 'insufficient_reid_separation', pool, candidates, similarity)
            elif track in self.bindings:
                finish(row, None, 'bound_identity_not_reacquired', pool, candidates, similarity)
            elif not strong:
                finish(row, None, 'historical_team_no_safe_match', pool, candidates, similarity, evidence=evidence)
            elif self.delayed and not self.consistent_tracklet(self.track_evidence[track], pool, int(row['output_frame']), consecutive=True):
                finish(row, None, 'awaiting_reliable_tracklet', pool, candidates, similarity, evidence=evidence)
            else:
                identity = self.allocate(pool)
                finish(row, identity, 'allocate' if identity else 'roster_capacity', pool, candidates, similarity, bool(identity), evidence)
                if identity and self.delayed:
                    tracklet = self.track_evidence[track]
                    item = self.identities[identity]
                    item['history'] = [e['detection_row'] for e in tracklet]
                    item['feature_sum'] = np.sum([e['feature'] for e in tracklet], axis=0)
                    item['prototype'] = item['feature_sum']/np.linalg.norm(item['feature_sum'])
        return output


def continuity(rows, id_field, fps):
    groups = defaultdict(list)
    for row in rows:
        if row[id_field]:
            groups[row[id_field]].append(int(row['output_frame']))
    gaps = [b-a-1 for frames in groups.values() for a,b in zip(sorted(frames), sorted(frames)[1:]) if b-a>1]
    return {'unique_ids': len(groups), 'assigned_rows': sum(map(len, groups.values())),
            'observed_seconds': quantiles([len(g)/fps for g in groups.values()]),
            'gap_intervals': len(gaps), 'missing_samples_within_ids': sum(gaps)}


def render(path, metrics, rows, start, end):
    by_frame = defaultdict(list)
    for row in rows:
        by_frame[int(row['output_frame'])].append(row)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), metrics['output_fps'], tuple(metrics['output_size']))
    require(writer.isOpened(), 'Video writer unavailable')
    try:
        for frame, image in sampled_images(metrics, start, end):
            for row in by_frame[frame]:
                pool = row['identity_pool']
                color = COLORS.get(pool.split(':')[0], COLORS['unknown']) if row['persistent_id'] else COLORS['unknown']
                if pool == 'official': color = (40, 220, 240)
                if row['class'] == 'goalkeeper': color = (220, 75, 210)
                x1,y1,x2,y2 = [round(float(row[k])) for k in ('x1','y1','x2','y2')]
                cv2.rectangle(image,(x1,y1),(x2,y2),color,2)
                label = f"{row['persistent_id'] or '?'} / D{row['track_id']}"
                cv2.putText(image,label,(max(0,x1),max(15,y1-4)),0,.48,color,2,cv2.LINE_AA)
            writer.write(image)
    finally:
        writer.release()
    cap = cv2.VideoCapture(str(path)); count = 0
    try:
        while True:
            ok, image = cap.read()
            if not ok: break
            require(image.shape[1::-1] == tuple(metrics['output_size']), 'Render geometry mismatch')
            count += 1
    finally:
        cap.release()
    require(count == end-start, 'Render frame count mismatch')


def run(args, dest):
    started = time.perf_counter()
    metrics, _, tracking, detections, by_frame = load_inputs(args.phase1_dir, args.tracking_dir)
    start, end = tracking['start_frame'], tracking['end_frame_exclusive']
    require((start,end)==(1339,1618) and Path(metrics['source']).name=='match_extended.mov', 'Expected existing 25-second pilot')
    require(tracking['configuration']=='D' and tracking['tracker_config']['proximity_thresh']==.10
            and tracking['tracker_config']['appearance_thresh']==.80, 'Expected D-p10-a80')
    team = json.loads((args.team_dir/'metrics.json').read_text())
    require(team['phase2_tracks_sha256']==tracking['tracks_csv_sha256']
            and team['phase2_metrics_sha256']==sha256(args.tracking_dir/'metrics.json')
            and team['phase1_detections_sha256']==sha256(args.phase1_dir/'detections.csv')
            and team['phase1_metrics_sha256']==sha256(args.phase1_dir/'metrics.json')
            and (team['start_frame'],team['end_frame_exclusive'])==(start,end), 'Team cache provenance mismatch')
    rows = read_csv(args.team_dir/'team_predictions.csv')
    original = {r['detection_row']:r for frame in by_frame for r in frame}
    require(len(rows)==len(original)==team['tracked_rows'], 'Team observation count mismatch')
    seen=set()
    for row in rows:
        key=int(row['detection_row']); source=original.get(key)
        require(source is not None and key not in seen and all(float(row[k])==float(source[k]) for k in
                ('output_frame','source_frame','timestamp_ms','track_id','class_id','confidence','x1','y1','x2','y2','det_x1','det_y1','det_x2','det_y2'))
                and row['class']==source['class'], 'Team observation does not match tracking row')
        seen.add(key)
    features, manifest=load_embeddings(args.embeddings,provenance(args.phase1_dir,metrics),seen)
    require(manifest==tracking['appearance_manifest'], 'Embedding cache differs from D replay')
    keeper_teams={}
    for value in args.keeper_team:
        track, team_name=value.split('=',1)
        require(team_name in TEAMS and int(track) not in keeper_teams, 'Invalid keeper team mapping')
        require(any(int(r['track_id'])==int(track) and r['class']=='goalkeeper' for r in rows), 'Unknown keeper track')
        keeper_teams[int(track)]=team_name
    registry=Registry(args.variant); grouped=defaultdict(list); output=[]
    for row in rows: grouped[int(row['output_frame'])].append(row)
    for frame in range(start,end): output.extend(registry.process_frame(grouped[frame],features,keeper_teams))
    require(len(output)==len(rows) and len({(r['output_frame'],r['persistent_id']) for r in output if r['persistent_id']})==sum(bool(r['persistent_id']) for r in output), 'Registry observation integrity failed')
    for team_name in TEAMS:
        require(sum(item['pool'].startswith(team_name+':') for item in registry.identities.values())<=11,'Roster limit violated')
    with (dest/'identity_observations.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(output[0])); writer.writeheader(); writer.writerows(output)
    with (dest/'decisions.jsonl').open('w') as f:
        for event in registry.events: f.write(json.dumps(event,allow_nan=False)+'\n')
    snapshot={identity:{**{k:v for k,v in item.items() if k not in ('feature_sum','prototype','last_feature')},
                        'prototype':item['prototype'].tolist()} for identity,item in registry.identities.items()}
    write_json(dest/'registry.json',snapshot)
    elapsed=time.perf_counter()-started
    if not args.no_render:
        render(dest/'annotated.mp4',metrics,output,start,end)
    assigned=[r for r in output if r['persistent_id']]
    report={'variant':args.variant,'start_frame':start,'end_frame_exclusive':end,'processed_frames':end-start,
            'source_sha256':metrics['source_sha256'],'baseline_tracks_sha256':tracking['tracks_csv_sha256'],
            'team_predictions_sha256':sha256(args.team_dir/'team_predictions.csv'),'appearance_files':manifest['files'],
            'identity_observations_sha256':sha256(dest/'identity_observations.csv'),
            'settings':{'players_per_team':11,'outfield_per_team':10,'keeper_per_team':1,'match_min':MATCH_MIN,
                        'margin':MARGIN,'novelty_max':NOVELTY_MAX,'continuation_min':CONTINUATION_MIN,'keeper_teams':keeper_teams,
                        'initialization_frames':INIT_FRAMES,'historical_max_age_frames':HISTORY_MAX_AGE,
                        'uncertain_continuation_max_age_frames':CONTINUITY_MAX_AGE},
            'baseline_D':continuity(rows,'track_id',metrics['output_fps']),
            'baseline_D_on_registry_assigned_rows':continuity(assigned,'track_id',metrics['output_fps']),
            'registry':continuity(output,'persistent_id',metrics['output_fps']),
            'identity_counts_by_pool':dict(registry.counts),'decision_counts':dict(Counter(r['identity_decision'] for r in output)),
            'coverage_by_detector_role':{role:{'rows':sum(r['class']==role for r in output),'assigned':sum(r['class']==role and bool(r['persistent_id']) for r in output)} for role in sorted({r['class'] for r in output})},
            'assignment_coverage':len(assigned)/len(rows),'registry_and_validation_seconds':elapsed,
            'render_seconds':None if args.no_render else time.perf_counter()-started-elapsed,'total_seconds':time.perf_counter()-started}
    write_json(dest/'metrics.json',report); print(json.dumps(report,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase1-dir',type=Path,default=Path('outputs/phase1-extended'))
    parser.add_argument('--tracking-dir',type=Path,default=Path('outputs/team-pilot-tracking-25s/D'))
    parser.add_argument('--team-dir',type=Path,default=Path('outputs/team-pilot-classification-25s'))
    parser.add_argument('--embeddings',type=Path,default=Path('outputs/team-pilot-osnet-25s'))
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--variant',choices=('baseline','delayed','history','continuity','combined'),default='baseline')
    parser.add_argument('--no-render',action='store_true')
    parser.add_argument('--render-existing',type=Path,help='Render a completed registry run without reassignment')
    parser.add_argument('--keeper-team',action='append',default=[],metavar='TRACK_ID=team_1')
    args=parser.parse_args()
    if args.render_existing:
        directory=args.render_existing
        report=json.loads((directory/'metrics.json').read_text())
        rows_path=directory/'identity_observations.csv'
        metrics, _, _, _, _=load_inputs(args.phase1_dir,args.tracking_dir)
        require(report['source_sha256']==metrics['source_sha256'] and sha256(rows_path)==report['identity_observations_sha256'], 'Render input provenance mismatch')
        require(not (directory/'annotated.mp4').exists(),'Annotated video already exists')
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            path=Path(temp)/'annotated.mp4'
            render(path,metrics,read_csv(rows_path),report['start_frame'],report['end_frame_exclusive'])
            path.rename(directory/'annotated.mp4')
        return
    require(args.output_dir is not None,'--output-dir is required for a registry run')
    require(not args.output_dir.exists(),'Choose a fresh output directory')
    args.output_dir.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temp:
        dest=Path(temp)/'result'; dest.mkdir(); run(args,dest); dest.rename(args.output_dir)


if __name__=='__main__': main()
