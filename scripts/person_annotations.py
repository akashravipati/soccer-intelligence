"""Prepare and serve local, independent-frame soccer person annotations."""
import argparse
import csv
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from functools import partial
import json
from pathlib import Path
import tempfile
import webbrowser

import cv2
import numpy as np

from cache_validation import source_frame_index
from track_clip import load_phase1
from tracking_experiments import provenance, require, sha256, write_json

CATEGORIES = ('team_1_player', 'team_2_player', 'team_1_goalkeeper', 'team_2_goalkeeper',
              'referee', 'unknown', 'ignore')
PILOT_SECONDS = (15, 45, 75, 105, 125, 140, 175, 215, 255, 300)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def choose_frames(metrics, count):
    require(10 <= count <= metrics['processed_frames'], 'Choose at least 10 and at most all sampled frames')
    fps = metrics['output_fps']
    selected = {min(metrics['processed_frames']-1, round(s*fps)) for s in PILOT_SECONDS}
    if count > len(selected):
        # Preserve pilot frames, then fill the largest temporal gaps, including the endpoints.
        while len(selected) < count:
            points = [-1, *sorted(selected), metrics['processed_frames']]
            a,b = max(zip(points, points[1:]), key=lambda p:p[1]-p[0])
            selected.add((a+b)//2)
    return sorted(selected)


def team_predictions(directory, facts):
    report = json.loads((directory/'metrics.json').read_text())
    for key in ('source_sha256','phase1_metrics_sha256','phase1_detections_sha256'):
        require(report[key]==facts[key], f'Team cache differs: {key}')
    path=directory/'detection_team_predictions.csv'
    result={}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            key=int(row['detection_row'])
            require(key not in result,'Duplicate team prediction row')
            result[key]=row
    require(len(result)==report['all_human_detection_rows'],'Team cache row count mismatch')
    return result, {'metrics_sha256':sha256(directory/'metrics.json'), 'predictions_sha256':sha256(path)}


def prepare(args):
    metrics, frames, _=load_phase1(args.phase1_dir)
    require(Path(metrics['source']).name=='match_extended.mov' and metrics['sample_stride']==3,'Expected extended 11.16 FPS cache')
    facts=provenance(args.phase1_dir,metrics)
    teams, team_facts=team_predictions(args.team_dir,facts)
    selected=choose_frames(metrics,args.count)
    require(not args.output_dir.exists(),'Choose a fresh package directory')
    args.output_dir.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as tmp:
        dest=Path(tmp)/'package'; dest.mkdir(); (dest/'frames').mkdir()
        package={'schema_version':1,'provenance':facts,'team_provenance':team_facts,
                 'categories':list(CATEGORIES),'scope':'Visible on-field players, goalkeepers and officials; exclude ball and off-field spectators/staff.', 'frames':[]}
        capture=cv2.VideoCapture(metrics['source'])
        require(capture.isOpened() and (int(capture.get(3)),int(capture.get(4)))==tuple(metrics['source_size'])
                and abs(capture.get(5)-metrics['source_fps'])<1e-6,'Source video metadata differs')
        indexes={source_frame_index(metrics,f):f for f in selected}
        try:
            for source in range(max(indexes)+1):
                require(capture.grab(),f'Source ended at {source}')
                if source not in indexes: continue
                frame=indexes[source]; ok,image=capture.retrieve()
                require(ok and image is not None,'Cannot retrieve selected frame')
                if image.shape[1::-1]!=tuple(metrics['output_size']):
                    image=cv2.resize(image,tuple(metrics['output_size']),interpolation=cv2.INTER_AREA)
                name=f'frames/{frame:06d}.jpg'
                require(cv2.imwrite(str(dest/name),image,[cv2.IMWRITE_JPEG_QUALITY,96]),'Cannot write image')
                predictions=[]
                for row,cls,confidence,box in frames[frame]:
                    role=metrics['classes'][str(cls)]; team=teams.get(row)
                    if team:
                        require(int(team['output_frame'])==frame and int(team['class_id'])==cls
                                and abs(float(team['confidence'])-confidence)<1e-7
                                and all(abs(float(team['det_'+k])-v)<1e-6 for k,v in zip(('x1','y1','x2','y2'),box)), 'Team prediction differs from detection')
                    raw=team['raw_team'] if team else None
                    aggregate=team['aggregated_team'] if team else None
                    suggested='referee' if role=='referee' else f'{raw}_{role}' if role=='player' and raw in ('team_1','team_2') else 'unknown'
                    predictions.append({'detection_row':row,'box':box,'role':role,'confidence':confidence,
                                        'raw_team':raw,'aggregated_team':aggregate,'suggested_category':suggested})
                entry={'output_frame':frame,'source_frame':source,'timestamp_ms':round(source*1000/metrics['source_fps'],3),
                       'image':name,'predictions':predictions}
                entry['frame_key']=digest(entry)
                package['frames'].append(entry)
                print(f'Prepared {len(package["frames"])}/{len(selected)} at {source/metrics["source_fps"]:.1f}s',flush=True)
        finally: capture.release()
        require(len(package['frames'])==len(selected),'Incomplete package')
        package['package_id']=digest(package)
        write_json(dest/'predictions.json',package)
        html=Path(__file__).with_name('person_annotation.html').read_text()
        (dest/'annotation.html').write_text(html.replace('__PACKAGE__',json.dumps(package).replace('<','\\u003c')))
        dest.rename(args.output_dir)
    print(f'Package: {args.output_dir}; {sum(len(f["predictions"]) for f in package["frames"])} person suggestions')


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare'); p.add_argument('--phase1-dir',type=Path,default=Path('outputs/phase1-extended')); p.add_argument('--team-dir',type=Path,default=Path('outputs/team-pilot-classification-25s')); p.add_argument('--count',type=int,default=10); p.add_argument('--output-dir',type=Path,required=True)
    s=sub.add_parser('serve'); s.add_argument('--package',type=Path,default=Path('outputs/person-annotation-10')); s.add_argument('--port',type=int,default=8765); s.add_argument('--no-open',action='store_true')
    args=parser.parse_args()
    if args.command=='prepare': prepare(args)
    else:
        require((args.package/'annotation.html').is_file(),'Annotation package missing')
        handler=partial(SimpleHTTPRequestHandler,directory=str(args.package.resolve()))
        with ThreadingHTTPServer(('127.0.0.1',args.port),handler) as server:
            url=f'http://127.0.0.1:{args.port}/annotation.html'; print(url,flush=True)
            if not args.no_open: webbrowser.open(url)
            try: server.serve_forever()
            except KeyboardInterrupt: pass


if __name__=='__main__': main()
