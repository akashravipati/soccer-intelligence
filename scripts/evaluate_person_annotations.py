"""Score complete independent-frame person annotations against immutable cached predictions."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import lap
import numpy as np

from person_annotations import CATEGORIES, digest
from tracking_experiments import iou_matrix, require, write_json
from detect_clip import sha256

TEAMS=('team_1','team_2')
ROLES=('player','goalkeeper','referee')


def validate_reference(package, data):
    require(package['package_id']==digest({k:v for k,v in package.items() if k!='package_id'}),'Original prediction package changed')
    require(data['schema_version']==package['schema_version']==1 and data['provenance']==package['provenance']
            and data['team_provenance']==package['team_provenance'],'Reference provenance mismatch')
    require(len(data['frames'])==len(package['frames']),'Reference frame coverage incomplete')
    width,height=package['provenance']['output_size']
    originals={f['output_frame']:f for f in package['frames']}; seen=set(); result=[]
    for f in data['frames']:
        key=f['output_frame']; original=originals.get(key)
        require(original is not None and key not in seen and f['frame_key']==original['frame_key']
                and original['frame_key']==digest({k:v for k,v in original.items() if k!='frame_key'}),'Reference frame mismatch')
        require(f['complete'] is True,f'Frame {key} not completed')
        seen.add(key); ids=set(); origins=set(); pred_ids={p['detection_row'] for p in original['predictions']}
        for a in f['annotations']:
            ident=a['id']; source=a['source_detection_row']; box=a['box']
            require(isinstance(ident,str) and ident and ident not in ids and a['category'] in CATEGORIES,'Invalid or duplicate annotation')
            require(len(box)==4 and all(isinstance(x,(float,int)) and math.isfinite(x) for x in box)
                    and 0<=box[0]<box[2]<=width and 0<=box[1]<box[3]<=height,'Invalid annotation geometry')
            require(source is None or (source in pred_ids and source not in origins),'Invalid original prediction link')
            ids.add(ident)
            if source is not None: origins.add(source)
        result.append((original,f))
    return result


def match_boxes(ground_truth, predictions, threshold):
    """Maximize eligible match count, then total IoU, with explicit unmatched choices."""
    n,m=len(ground_truth),len(predictions)
    if not n or not m: return []
    ious=iou_matrix([g['box'] for g in ground_truth],[p['box'] for p in predictions])
    cost=np.zeros((n+m,n+m))
    cost[:n,:m]=np.where(ious>=threshold,-(max(n,m)+1+ious),0)
    _, assignment,_=lap.lapjv(cost)
    return [(i,int(j),float(ious[i,j])) for i,j in enumerate(assignment[:n]) if 0<=j<m and ious[i,j]>=threshold]


def ignored_prediction(box, regions, minimum=.5):
    a=np.asarray(box); area=(a[2]-a[0])*(a[3]-a[1])
    return any(float(np.maximum(np.minimum(a[2:],r[2:])-np.maximum(a[:2],r[:2]),0).prod()/area)>=minimum for r in regions)


def decode_category(category):
    if category=='unknown': return None,None
    if category=='referee': return 'referee',None
    team,role=category.rsplit('_',1)
    return role,team


def ratio(a,b): return a/b if b else None


def confusion(rows,columns,pairs):
    counts=Counter(pairs)
    return {row:{column:counts[row,column] for column in columns} for row in rows}


def evaluate(pairs, threshold=.5):
    totals=Counter(); role_pairs=[]; team_pairs={'raw_team':[],'aggregated_team':[]}; frame_reports=[]; matches=[]
    for original,reference in pairs:
        gt=[a for a in reference['annotations'] if a['category']!='ignore']; ignore=[a['box'] for a in reference['annotations'] if a['category']=='ignore']; pred=original['predictions']
        matched=match_boxes(gt,pred,threshold); gi={i for i,j,s in matched}; pj={j for i,j,s in matched}
        nignore=sum(ignored_prediction(p['box'],ignore) for j,p in enumerate(pred) if j not in pj)
        counts=Counter(tp=len(matched),fp=len(pred)-len(pj)-nignore,fn=len(gt)-len(gi),ignored_predictions=nignore,
                       unknown_reference_people=sum(a['category']=='unknown' for a in gt),ignore_regions=len(ignore),ground_truth_people=len(gt),original_predictions=len(pred))
        totals.update(counts)
        frame_reports.append({'output_frame':original['output_frame'],**counts,'precision':ratio(counts['tp'],counts['tp']+counts['fp']),'recall':ratio(counts['tp'],counts['tp']+counts['fn'])})
        for i,j,iou in matched:
            g,p=gt[i],pred[j]; role,team=decode_category(g['category'])
            if role: role_pairs.append((role,p['role']))
            if team:
                for field in team_pairs:
                    label=p[field] if p[field] in TEAMS else 'unavailable' if p[field] is None else 'unknown'
                    team_pairs[field].append((team,label))
            matches.append({'output_frame':original['output_frame'],'annotation_id':g['id'],'detection_row':p['detection_row'],'iou':iou,'reference_category':g['category'],'predicted_role':p['role'],'raw_team':p['raw_team'],'aggregated_team':p['aggregated_team']})
    team_reports={}
    for field,labels in team_pairs.items():
        available=sum(b!='unavailable' for a,b in labels); assigned=sum(b in TEAMS for a,b in labels); correct=sum(a==b for a,b in labels)
        team_reports[field]={'matched_known_team_reference':len(labels),'prediction_available':available,'unavailable':len(labels)-available,
                            'assigned':assigned,'abstained':available-assigned,'correct':correct,
                            'coverage_when_available':ratio(assigned,available),'accuracy_when_assigned':ratio(correct,assigned),
                            'correct_fraction_when_available':ratio(correct,available),'confusion_matrix':confusion(TEAMS,(*TEAMS,'unknown','unavailable'),labels)}
    role_correct=sum(a==b for a,b in role_pairs)
    return {'frames':len(pairs),'iou_threshold':threshold,'ignore_prediction_area_threshold':.5,'detection':{**totals,
                'precision':ratio(totals['tp'],totals['tp']+totals['fp']),'recall':ratio(totals['tp'],totals['tp']+totals['fn'])},
            'role':{'matched_known_role_reference':len(role_pairs),'correct':role_correct,'accuracy':ratio(role_correct,len(role_pairs)),
                    'confusion_matrix':confusion(ROLES,ROLES,role_pairs)},'team':team_reports,'per_frame':frame_reports,'matches':matches,
            'policy':{'scope':'Human detection only, class-agnostic matching; ball and off-field staff excluded.',
                      'unknown_reference':'Counts as a person for detection; excluded from role/team accuracy.',
                      'ignore':'Real reference people match first; unmatched predictions overlapping an ignore region by at least 50% of their own area are excluded from FP. Ignore regions are not people.',
                      'classification':'Accuracy conditional on matched, known reference labels. Unavailable team predictions are reported separately; unknown available predictions are abstentions. Team accuracy among assigned and correct fraction including abstentions are both reported.'}}


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--package',type=Path,default=Path('outputs/person-annotation-10')); p.add_argument('--reference',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--iou',type=float,default=.5); args=p.parse_args()
    require(0<args.iou<=1 and not args.output.exists(),'Invalid IoU threshold or output already exists')
    source=args.package/'predictions.json'; package=json.loads(source.read_text()); data=json.loads(args.reference.read_text())
    report=evaluate(validate_reference(package,data),args.iou)
    report.update(reference_sha256=sha256(args.reference),prediction_package_sha256=sha256(source))
    args.output.parent.mkdir(parents=True,exist_ok=True); write_json(args.output,report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('matches','per_frame')},indent=2))


if __name__=='__main__': main()
