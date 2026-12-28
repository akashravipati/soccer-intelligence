"""Offline bidirectional jersey-team estimates using the fixed full-recording caches."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

import participant_filter as pf

TEAMS = pf.TEAMS
UNKNOWN = 'unknown'
BASE = pf.PEOPLE
PILOT = Path('outputs/participant-pilot-reviewed')
FULL_PARTICIPANTS = Path('outputs/participant-full')
ANNOTATIONS = Path('outputs/person-annotation-10')
FROZEN = Path('outputs/person-evaluation-10')


def role_blocked(row):
    return bool(row['possible_role'] or row['role_overlap'] == 'True')


def anchor(row):
    # Exactly the frozen K-means acceptance gate; never use aggregate votes as evidence.
    if row['final_role'] == 'player' and not role_blocked(row) and row['raw_status'] == 'accepted':
        return row['raw_team']
    return UNKNOWN


def fragments(rows, fps):
    """Bound continuity by an observed gap or a frozen special-role observation."""
    by_track = defaultdict(list)
    for row in rows:
        by_track[row['track_id']].append(row)
    for track in by_track.values():
        part = []
        for row in track:
            if part and (row['final_role'] != 'player' or
                         int(row['output_frame']) - int(part[-1]['output_frame']) > round(.75*fps)):
                yield part
                part = []
            if row['final_role'] == 'player':
                part.append(row)
        if part:
            yield part


def directional(rows, fps, reverse=False):
    """Two anchors establish a state; four opposite anchors spanning at least 0.35 s must sustain a switch.

    A state can only support nearby observations. No votes survive as global counts.
    Both directions apply the same rule on the original accepted jersey evidence.
    """
    state = UNKNOWN
    last = None
    candidate = UNKNOWN
    pending = []
    results = {}
    for row in reversed(rows) if reverse else rows:
        time = int(row['output_frame']) * (-1 if reverse else 1)
        if last is not None and time-last > round(1.5*fps):
            state, last = UNKNOWN, None
        label = anchor(row)
        if label in TEAMS:
            if label == state:
                last = time
                candidate, pending = UNKNOWN, []
            else:
                if label != candidate or (pending and time-pending[-1] > round(.55*fps)):
                    candidate, pending = label, []
                pending.append(time)
                pending = [t for t in pending if time-t <= round(.9*fps)]
                needed = 2 if state == UNKNOWN else 4
                sustained = state == UNKNOWN or time-pending[0] >= round(.35*fps)
                if len(pending) >= needed and sustained:
                    state, last = label, time
                    candidate, pending = UNKNOWN, []
        age = None if last is None else time-last
        results[row['detection_row']] = (state if age is not None and age <= round(1.5*fps) else UNKNOWN, age)
    return results


def combine(row, forward, backward):
    if role_blocked(row):
        return UNKNOWN, 'unresolved', 'special_role_evidence'
    a, b = forward[0], backward[0]
    raw = anchor(row)
    if a in TEAMS and b in TEAMS and a != b:
        return UNKNOWN, 'unresolved', 'opposing_local_states'
    label = a if a in TEAMS else b
    if label == UNKNOWN:
        return UNKNOWN, 'unresolved', 'insufficient_local_evidence'
    if raw in TEAMS and raw != label:
        if a == b:
            return label, 'moderate', 'isolated_contradictory_jersey'
        return UNKNOWN, 'unresolved', 'one_sided_conflict'
    if a == b:
        return label, 'high' if raw == label else 'moderate', 'bidirectional_support'
    return label, 'moderate', 'one_sided_support'


def estimates(rows, fps):
    results = {}
    for row in rows:
        if row['final_role'] != 'player':
            team = row['final_team']
            results[row['detection_row']] = dict(team=team, team_confidence=(row['keeper_confidence'] if team in TEAMS else
                                                                               'unresolved' if row['final_role']=='goalkeeper' else 'not_applicable'),
                                                   team_reason='frozen_special_role', forward=UNKNOWN, backward=UNKNOWN,
                                                   forward_age=None, backward_age=None)
    for part in fragments(rows, fps):
        forward, backward = directional(part, fps), directional(part, fps, True)
        for row in part:
            key = row['detection_row']
            a, b = forward[key], backward[key]
            team, confidence, reason = combine(row, a, b)
            results[key] = dict(team=team, team_confidence=confidence, team_reason=reason,
                                forward=a[0], backward=b[0], forward_age=a[1], backward_age=b[1])
    pf.require(len(results) == len(rows), 'Missing temporal decisions')
    return results


def stability(rows, lookup):
    groups = defaultdict(list)
    for row in rows:
        groups[row['track_id']].append(row)
    counts = Counter()
    for group in groups.values():
        last_known = None
        unknown_run = 0
        prev = None
        for row in group:
            label = lookup(row)
            counts['observations'] += 1
            counts['assigned'] += label in TEAMS
            counts['unknown'] += label not in TEAMS
            if prev is not None and int(row['output_frame']) == int(prev['output_frame'])+1:
                old = lookup(prev)
                counts['adjacent_pairs'] += 1
                counts['assigned_to_unknown'] += old in TEAMS and label not in TEAMS
                counts['adjacent_team_changes'] += old in TEAMS and label in TEAMS and old != label
            if label in TEAMS:
                if last_known is not None:
                    counts['successive_assigned_pairs'] += 1
                    counts['successive_assigned_team_changes'] += last_known != label
                    if unknown_run:
                        counts['temporary_unknown_sequences'] += 1
                        counts['temporary_unknown_rows'] += unknown_run
                        counts['temporary_unknown_same_team'] += last_known == label
                last_known, unknown_run = label, 0
            elif last_known is not None:
                unknown_run += 1
            prev = row
    counts['coverage'] = counts['assigned']/counts['observations']
    return dict(counts)


def decode_category(category):
    if category == 'unknown':
        return None, None
    if category == 'referee':
        return 'referee', None
    team, role = category.rsplit('_', 1)
    return role, team


def evaluate_reference(rows, decisions, summary):
    frozen = pf.read(FROZEN)
    pf.require(pf.sha256(ANNOTATIONS/'reference.json') == frozen['reference_sha256'] and
               pf.sha256(ANNOTATIONS/'predictions.json') == frozen['prediction_package_sha256'],
               'Reference changed')
    people = {row['detection_row']: row for row in rows}
    original = {row['detection_row']: row for row in pf.csv_rows(BASE/'team_predictions.csv')}
    keeper = pf.read(BASE/'keeper_evidence.json')['decisions']
    results = {}
    detail = []
    for match in frozen['matches']:
        key = str(match['detection_row'])
        row = original[key]
        d = keeper.get(key, {})
        role, team = d.get('role', row['class']), d.get('team', row['aggregated_team'])
        if key in people:
            pf.require((role, team) == (people[key]['final_role'], people[key]['final_team']), 'Frozen role/team mismatch')
        after = decisions[key]['team'] if key in decisions else team
        detail.append(dict(frame=match['output_frame'], detection_row=key, reference=match['reference_category'],
                           role=role, before=team, after=after, tracked=key in people))
    for name in ('before','after'):
        team_rows = [(decode_category(d['reference'])[1], d[name]) for d in detail if decode_category(d['reference'])[1]]
        assigned = sum(b in TEAMS for a,b in team_rows)
        correct = sum(a == b for a,b in team_rows)
        role_correct = sum(decode_category(d['reference'])[0] == d['role'] for d in detail if decode_category(d['reference'])[0])
        k = [d for d in detail if decode_category(d['reference'])[0] == 'goalkeeper']
        refs = [d for d in detail if d['reference'] == 'referee']
        results[name] = dict(known_team_reference=len(team_rows), assigned=assigned, correct=correct,
                             accuracy_when_assigned=correct/assigned, correct_fraction=correct/len(team_rows),
                             role_correct=role_correct, known_role_reference=sum(bool(decode_category(d['reference'])[0]) for d in detail),
                             keeper_role_and_team_correct=sum(d['role']=='goalkeeper' and d[name]==decode_category(d['reference'])[1] for d in k),
                             keeper_reference=len(k), referee_role_correct=sum(d['role']=='referee' for d in refs), referee_reference=len(refs),
                             referee_assigned_team=sum(d[name] in TEAMS for d in refs))
    old = summary['ten_frame_check']
    pf.require(results['before']['correct']==old['team']['correct'] and results['before']['assigned']==old['team']['assigned'] and
               results['before']['role_correct']==old['role']['correct'] and results['before']['keeper_role_and_team_correct']==old['keepers']['role_and_team_correct'],
               'Existing ten-frame scores did not reproduce')
    results['changes'] = [d for d in detail if d['before'] != d['after']]
    return results


def team_report(rows, decisions):
    players = [r for r in rows if r['final_role']=='player']
    before = stability(players, lambda r:r['final_team'])
    after = stability(players, lambda r:decisions[r['detection_row']]['team'])
    changes = Counter((r['final_team'],decisions[r['detection_row']]['team']) for r in players)
    return dict(before=before,after=after,transitions={f'{a}_to_{b}':n for (a,b),n in changes.items()},
                reasons=dict(Counter(decisions[r['detection_row']]['team_reason'] for r in players)),
                confidence=dict(Counter(decisions[r['detection_row']]['team_confidence'] for r in players)))


def role_confidence(raw, role, reason):
    if role == 'uncertain_official':
        return 'unresolved'
    if role == 'goalkeeper':
        return raw['keeper_confidence']
    if reason in ('yellow_and_detector_history', 'yellow_history_appearance_lapse',
                  'yellow_infield_history', 'outfield_appearance_and_history'):
        return 'corroborated'
    if role_blocked(raw):
        return 'unresolved'
    return 'baseline_estimate' if raw['class'] == role else 'refined_estimate'


def participation_confidence(p):
    if p['membership'] == 'uncertain':
        return 'unresolved'
    if p['membership'] == 'nonparticipant':
        return 'supported_estimate'
    if p['participant_reason'] in ('infield_player', 'recent_infield_history', 'reviewed_keeper'):
        return 'supported_estimate'
    return 'tentative_estimate'


def overlay_inputs(observations, intervals, fps, full):
    """Reuse the exact reviewed participant pilot, or run existing full participant filtering."""
    chosen = [p for p in observations if any(a <= p['i'] < b for a,b in intervals)]
    cache = FULL_PARTICIPANTS if full else PILOT
    if full and not cache.exists():
        pf.add_foot_evidence(observations, intervals, fps)
        pf.classify(observations, fps)
        return chosen
    report = pf.read(cache/'summary.json')
    pf.require(report['full']==full and report['source_sha256']==pf.SOURCE and
               report['inputs']=={'players':pf.sha256(BASE/'players.csv'),
                   'roles':pf.sha256(pf.ROLE/'roles.csv'), 'pitch':pf.sha256(pf.PITCH/'calibration_status.json'),
                   'review':pf.read(pf.PITCH/'summary.json')['files']['review.mp4']}, 'Participant cache provenance changed')
    cached = {r['detection_row']:r for r in pf.csv_rows(cache/'participants.csv')}
    pf.require(set(cached) == {p['key'] for p in chosen}, 'Participant observation coverage changed')
    for p in chosen:
        r = cached[p['key']]
        pf.require(int(r['frame']) == p['i'] and r['track_id'] == p['track'] and
                   r['baseline_role'] == p['baseline_role'] and r['baseline_team'] == p['baseline_team'] and
                   r['calibration'] == p['status'], 'Participant cache linkage changed')
        for key in ('role','team','role_reason','membership','participant_reason','official_subtype'):
            p[key] = r[key]
        p['display'] = [float(r['display_x']),float(r['display_y'])] if r['display_x'] else None
        p['turf'] = float(r['turf_fraction']) if r['turf_fraction'] else None
        p['analytics_eligible'] = r['analytics_eligible'] == 'True'
    return chosen


def apply_team(p, decision):
    updated = dict(p, pre_temporal_team=p['team'])
    # Role and participation are frozen by design. Keep the participant pass's
    # explicitly restored outfield assignments, keeper affiliations and officials.
    if p['role'] == p['baseline_role'] == 'player':
        updated['team'] = decision['team']
        confidence, reason = decision['team_confidence'], decision['team_reason']
    elif p['role'] == 'goalkeeper':
        confidence = p['raw']['keeper_confidence'] if p['team'] in TEAMS else 'unresolved'
        reason = 'frozen_keeper'
    elif p['role'] == 'player':
        confidence, reason = 'moderate', 'frozen_restored_outfield'
    else:
        confidence, reason = 'not_applicable', 'frozen_official_role'
    updated.update(team_confidence=confidence, team_reason=reason,
                   role_confidence=role_confidence(p['raw'],p['role'],p['role_reason']),
                   participant_confidence=participation_confidence(p))
    updated['analytics_eligible'] = (updated['membership']=='active' and updated['role']=='player' and updated['team'] in TEAMS)
    # Recompute only the team-confidence portion of the previous geometry gate.
    # Moderate team labels are shown/countable but withhold geometry.
    if updated['role']=='player' and updated['role_reason']!='outfield_appearance_and_history':
        raw = dict(p['raw'])
        if raw['shape_exclusion'] in ('','unknown_team','uncertain_assignment'):
            raw['shape_exclusion'] = '' if confidence=='high' else 'temporal_team_uncertainty'
        updated['raw'] = raw
    return updated


def visual_counts(people):
    mapped = [p for p in people if p['display'] is not None]
    return dict(markers=len(mapped), outfield_known=sum(p['role']=='player' and p['team'] in TEAMS for p in mapped),
                outfield_unknown=sum(p['role']=='player' and p['team']==UNKNOWN for p in mapped),
                keepers=sum(p['role']=='goalkeeper' for p in mapped), officials=sum(p['membership']=='official' for p in mapped))


def render(dest, before, after, intervals, fps, status, full):
    old_groups, new_groups = defaultdict(list), defaultdict(list)
    for old,new in zip(before,after,strict=True):
        old_groups[old['i']].append(old)
        new_groups[new['i']].append(new)
    path = dest/('review.mp4' if full else 'comparison.mp4')
    writer = cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(1920,600))
    pf.require(writer.isOpened(), 'Cannot create review')
    try:
        for i,im in pf.read_frames(pf.PITCH/'review.mp4',intervals,fps):
            footage = im[45:582,:960]
            new = pf.draw_filtered(footage,i,fps,status,new_groups[i])
            if full:
                panel = new
            else:
                old = pf.draw_filtered(footage,i,fps,status,old_groups[i])
                panel = np.full((600,1920,3),(24,30,34),np.uint8)
                panel[:,:960] = im[:,:960]
                panel[70:370,960:1440] = cv2.resize(old[:,960:],(480,300))
                panel[70:370,1440:] = cv2.resize(new[:,960:],(480,300))
                cv2.putText(panel,'Cumulative votes',(980,40),0,.8,(240,240,240),2)
                cv2.putText(panel,'Bidirectional local votes',(1460,40),0,.8,(240,240,240),2)
                a,b = visual_counts(old_groups[i]),visual_counts(new_groups[i])
                for j,line in enumerate((f"Outfield assigned: {a['outfield_known']} -> {b['outfield_known']}",
                                        f"Outfield unknown: {a['outfield_unknown']} -> {b['outfield_unknown']}",
                                        f"Calibration: {status[str(i)]['status']}",
                                        'Identical participation, role and position decisions',
                                        'Yellow squares: officials | Diamonds: keepers')):
                    cv2.putText(panel,line,(980,410+j*32),0,.63,(235,235,235),1,cv2.LINE_AA)
            writer.write(panel)
    finally:
        writer.release()
    count = sum(b-a for a,b in intervals)
    pf.verify_video(path,count,fps)
    return count


def run(dest, full):
    meta, observations, status, pitch_report = pf.load()
    fps = meta['output_fps']
    summary = pf.read(BASE/'summary.json')
    for name in ('team_predictions.csv','keeper_evidence.json'):
        pf.require(pf.sha256(BASE/name)==summary['files'][name], f'Changed {name}')
    rows = [p['raw'] for p in observations]
    decisions = estimates(rows,fps)
    stats = team_report(rows,decisions)
    evaluation = evaluate_reference(rows,decisions,summary)
    intervals = [(0,meta['processed_frames'])] if full else [(round(a*fps),round(b*fps)) for a,b in pf.PILOT_INTERVALS]
    before = overlay_inputs(observations,intervals,fps,full)
    after = [apply_team(p,decisions[p['key']]) for p in before]
    pf.require(all((a['role'],a['membership'],a['display']) == (b['role'],b['membership'],b['display']) for a,b in zip(before,after,strict=True)),
               'Team pass changed roles, participation or coordinates')
    pf.require(all(a['team']==b['team'] for a,b in zip(before,after) if a['role']!='player'), 'Special role team changed')
    # Full-recording classification decisions always exported, even for the pilot.
    overlay = {p['key']:p for p in after}
    decision_rows = []
    for row in rows:
        key = row['detection_row']; d = decisions[key]; p = overlay.get(key)
        decision_rows.append(dict(frame=row['output_frame'],detection_row=key,track_id=row['track_id'],
                                  role=row['final_role'],baseline_team=row['final_team'],raw_team=row['raw_team'],
                                  raw_status=row['raw_status'],**d,
                                  role_confidence=role_confidence(row,row['final_role'],'baseline_role'),
                                  participant_status=p['membership'] if p else 'not_evaluated',
                                  participant_confidence=p['participant_confidence'] if p else 'not_evaluated'))
    pf.write_csv(dest/'team_observations.csv',decision_rows)
    pf.write_csv(dest/'participants.csv',[dict(pf.output_row(p),pre_temporal_team=p['pre_temporal_team'],
                                               team_confidence=p['team_confidence'],team_reason=p['team_reason'],
                                               role_confidence=p['role_confidence'],participant_confidence=p['participant_confidence']) for p in after])
    frames,teams = pf.statistics(after,intervals,fps)
    pf.write_csv(dest/'frames.csv',frames)
    pf.write_csv(dest/'teams.csv',teams)
    result = dict(full_recording_team_metrics=stats,ten_frame_reference=evaluation,
                  overlay_before=visual_counts(before),overlay_after=visual_counts(after),
                  overlay_intervals=[dict(start_s=a/fps,end_s=b/fps,
                     before=visual_counts([p for p in before if a<=p['i']<b]),
                     after=visual_counts([p for p in after if a<=p['i']<b])) for a,b in intervals],
                  input_hashes={str(p):pf.sha256(p) for p in (BASE/'players.csv',BASE/'team_predictions.csv',BASE/'keeper_evidence.json',pf.TEAMS_SPEC,FROZEN,pf.PITCH/'calibration_status.json')},
                  video_source=pitch_report['files']['review.mp4'],full_video=full,
                  confidence_note='Ordinal evidence labels, not calibrated probabilities. Team/role/participation are distinct. Image geometry perspective-dependent; nominal geometry accepted-calibration only.',
                  scope='Full-recording team estimates retain frozen role assignments; overlay holds participant pilot/full participant decisions fixed. No identity relinking.')
    participant_cache = FULL_PARTICIPANTS if full else PILOT
    if participant_cache.exists():
        path = participant_cache/'participants.csv'
        result['input_hashes'][str(path)] = pf.sha256(path)
    result['video_frames_verified'] = render(dest,before,after,intervals,fps,status,full)
    pf.save(dest/'summary.json',result)
    print(result,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full',action='store_true',help='Render full recording and calculate all participant statuses locally')
    parser.add_argument('--output-dir',type=Path)
    args = parser.parse_args()
    dest = args.output_dir or Path('outputs/temporal-teams-full' if args.full else 'outputs/temporal-teams-pilot')
    pf.require(dest.resolve().is_relative_to(Path('outputs').resolve()) and not dest.exists(),'Choose a fresh ignored output directory')
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/'result'
        stage.mkdir()
        run(stage,args.full)
        stage.rename(dest)
    print(dest)
