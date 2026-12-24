"""Compare the fixed 25-second D replay at its original and full source sampling rates."""
import argparse
import json
from pathlib import Path

from cache_validation import source_frame_index
from tracking_experiments import (describe, load_phase1, provenance, read_validated_tracks,
                                  require, sha256, write_csv)


def load_run(detection_dir, tracking_dir):
    metrics, frames, _ = load_phase1(detection_dir)
    run = json.loads((tracking_dir/'metrics.json').read_text())
    require(run['provenance'] == provenance(detection_dir, metrics)
            and sha256(tracking_dir/'tracks.csv') == run['tracks_csv_sha256'], 'Tracking cache mismatch')
    rows = read_validated_tracks(tracking_dir/'tracks.csv', frames, metrics, run)
    require(all(run['start_frame'] <= r['output_frame'] < run['end_frame_exclusive'] for r in rows), 'Track outside scored interval')
    return metrics, frames, run, rows


def summarize(report, fps):
    missing = report['missing_frames_within_ids']
    return {'unique_ids': report['unique_track_ids'],
            'median_observed_seconds': report['observed_seconds_per_track']['median'],
            'association_coverage_pct': 100*report['association_yield_original'],
            'associated_boxes_per_frame': report['associated_boxes']/report['processed_frames'],
            'gap_intervals': report['within_id_gap_count'], 'total_gap_track_seconds': missing/fps,
            'mean_gap_seconds': missing/fps/report['within_id_gap_count'] if report['within_id_gap_count'] else 0,
            'longest_gap_seconds': report['longest_gap_samples']/fps,
            'missing_fraction_within_spans': missing/(missing+report['associated_boxes'])}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full-detections',type=Path,default=Path('outputs/fps-full-detections-25s'))
    parser.add_argument('--full-tracking',type=Path,default=Path('outputs/fps-full-tracking-25s/D'))
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    require(not args.output.exists(),'Choose a fresh comparison output')
    low, low_frames, a, low_rows=load_run(Path('outputs/phase1-extended'),Path('outputs/team-pilot-tracking-25s/D'))
    high, high_frames, b, high_rows=load_run(args.full_detections,args.full_tracking)
    for key in ('source_sha256','model_sha256','source_size','output_size','source_fps','imgsz','precision',
                'confidence_threshold','nms_iou_threshold','device_actual','versions'):
        require(low[key]==high[key],f'Detector settings differ: {key}')
    require(low['device_actual']=='mps' and low['sample_stride']==3 and high['sample_stride']==1,'Expected stride 3/1 MPS runs')
    def source_interval(m,r):
        return tuple(source_frame_index(m,r[k]) for k in ('pre_roll_start','start_frame','end_frame_exclusive'))
    require(source_interval(low,a)==source_interval(high,b)==(3849,4017,4854),'Source intervals differ')
    require(high['processed_frames']==1005 and high['source_frame_start']==3849 and high['source_frame_end_exclusive']==4854,'Full-rate detection cache must cover the exact interval')
    require(a['configuration']==b['configuration']=='D' and a['versions']==b['versions'],'Tracker configuration/version differs')
    require(a['tracker_config']['track_buffer']*3 == b['tracker_config']['track_buffer'] and
            {k:v for k,v in a['tracker_config'].items() if k!='track_buffer'}=={k:v for k,v in b['tracker_config'].items() if k!='track_buffer'},'Tracker settings differ')
    require(abs(b['appearance_ema_alpha']**3-a.get('appearance_ema_alpha',.9))<1e-8,'Appearance smoothing duration differs')
    ea,eb=a['appearance_manifest'],b['appearance_manifest']
    for key in ('architecture','checkpoint_sha256','device','precision','preprocessing','versions'):
        require(ea[key]==eb[key],f'Appearance settings differ: {key}')
    require(ea['device']=='mps','Expected MPS appearance inference')
    # Also compare both trackers at the original 279 source instants. Counts use each detector's own boxes.
    start=a['start_frame']; end=a['end_frame_exclusive']; high_start=b['start_frame']
    aligned=[{**row,'output_frame':row['source_frame']//3-start} for row in high_rows if row['source_frame']%3==0]
    aligned_frames=high_frames[high_start:b['end_frame_exclusive']:3]
    require(len(aligned_frames)==end-start,'Aligned frame count mismatch')
    aligned_report,_=describe(aligned,aligned_frames,aligned_frames,0,end-start,low['output_fps'])
    low_result=summarize(a,low['output_fps']); full_result=summarize(b,high['output_fps'])
    common=summarize(aligned_report,low['output_fps'])
    records=[{'metric':key,'original_11fps':value,'full_33fps':full_result[key],'full_on_original_instants':common[key]} for key,value in low_result.items()]
    def add(key,x,y): records.append(dict(metric=key,original_11fps=x,full_33fps=y,full_on_original_instants=None))
    add('sampled_fps',low['output_fps'],high['output_fps'])
    add('warm_and_scored_frames',335,1005)
    add('retention_seconds',a['effective_retention_seconds'],b['effective_retention_seconds'])
    add('detector_prediction_seconds_estimate_low_measured_high',low['prediction_seconds_including_first_frame']*335/low['processed_frames'],high['prediction_seconds_including_first_frame'])
    add('detector_prediction_ms_per_sample',1000*low['prediction_seconds_including_first_frame']/low['processed_frames'],1000*high['prediction_seconds_including_first_frame']/high['processed_frames'])
    add('detector_processing_seconds_estimate_low_measured_high',low['processing_seconds']*335/low['processed_frames'],high['processing_seconds'])
    pilot=json.loads(Path('outputs/phase4.5b-osnet-pilot/manifest.json').read_text())
    require(pilot['new_embeddings']+ea['new_embeddings']==ea['detection_count'] and ea['reused_embeddings']==pilot['new_embeddings'],'Baseline appearance timing cannot be reconciled')
    add('osnet_inference_seconds',pilot['embedding_seconds']+ea['embedding_seconds'],eb['embedding_seconds'])
    add('osnet_total_seconds_two_runs_low_one_high',pilot['total_seconds']+ea['total_seconds'],eb['total_seconds'])
    add('osnet_crops',ea['detection_count'],eb['detection_count'])
    add('tracking_association_seconds',a['association_seconds_including_gmc'],b['association_seconds_including_gmc'])
    add('tracking_association_ms_per_update',1000*a['association_seconds_including_gmc']/335,1000*b['association_seconds_including_gmc']/1005)
    add('tracking_decode_seconds',a['source_decode_seconds_including_pre_roll'],b['source_decode_seconds_including_pre_roll'])
    add('tracking_total_excluding_render_seconds',a['seconds_before_render'],b['seconds_before_render'])
    add('full_detector_peak_RSS_MiB_low_entire_recording',low['peak_process_rss_bytes']/2**20,high['peak_process_rss_bytes']/2**20)
    add('detector_peak_MPS_driver_MiB_low_entire_recording',low['sampled_peak_mps_driver_bytes']/2**20,high['sampled_peak_mps_driver_bytes']/2**20)
    add('OSNet_peak_RSS_MiB',max(pilot['peak_process_rss_bytes'],ea['peak_process_rss_bytes'])/2**20,eb['peak_process_rss_bytes']/2**20)
    add('OSNet_peak_MPS_driver_MiB',max(pilot['sampled_peak_mps_driver_bytes'],ea['sampled_peak_mps_driver_bytes'])/2**20,eb['sampled_peak_mps_driver_bytes']/2**20)
    add('tracker_peak_RSS_MiB',a['peak_process_rss_bytes']/2**20,b['peak_process_rss_bytes']/2**20)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_csv(args.output,tuple(records[0]),records)
    print(json.dumps(records,indent=2))


if __name__=='__main__': main()
