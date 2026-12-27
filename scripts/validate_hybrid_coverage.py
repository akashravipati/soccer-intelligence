"""Verify the pilot output and summarize coverage, named marking errors and continuity."""
import argparse
import csv
from collections import Counter
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

from hybrid_coverage import delta, named_errors, PREVIOUS
from hybrid_pitch import FRAMES, START, flows, transfer, labels_for, good_named, read, save, require, sha256


def validate(folder, manual):
    matrices=read(folder/"homographies.json")
    baseline=read(PREVIOUS/"homographies.json")
    summary=read(folder/"summary.json")
    require(summary["inputs"]["manual"]==sha256(manual), "Manual labels differ")
    labels=labels_for(manual)
    with (folder/"frames.csv").open() as f:
        frames=list(csv.DictReader(f))
    require([int(r["frame"]) for r in frames]==list(FRAMES),"Missing frame")
    require(all((r["valid"]=="True") == (matrices[r["frame"]] is not None) for r in frames),
            "Validity mismatch")
    accepted={i for i in FRAMES if matrices[str(i)] is not None}
    prior={i for i in FRAMES if baseline[str(i)] is not None}
    require(len(accepted)==summary["accepted"],"Coverage mismatch")
    gate_errors={}
    for i in accepted & labels.keys():
        e=named_errors(np.array(matrices[str(i)]),labels[i])
        require(good_named(e),f"Failed accepted marking check at {i}")
        gate_errors[i]=e
    held=set(labels)-set(summary["fit_frames"])
    transforms=flows()
    steps=[delta(np.array(matrices[str(i)]),np.array(matrices[str(i-1)])@
                 transfer(transforms,i,i-1)) for i in sorted(accepted) if i-1 in accepted]
    require(max(steps,default=0)<=2.00001,"Continuity gate failed")
    with (folder/"positions.csv").open() as f:
        positions=list(csv.DictReader(f))
    require(len(positions)==3680 and len({r["detection_row"] for r in positions})==3680,"Changed observation set")
    mapped=[r for r in positions if r["x_m"]]
    require(len(mapped)==summary["mapped"] and all(int(r["frame"]) in accepted and
            abs(float(r["x_m"]))<=52.5 and abs(float(r["y_m"]))<=34 for r in mapped),"Mapping mismatch")
    capture=cv2.VideoCapture(str(folder/"review.mp4"))
    try:
        require(abs(capture.get(cv2.CAP_PROP_FPS)-11.15877)<.001,"Wrong playback rate")
        for i in FRAMES:
            ok,frame=capture.read()
            require(ok and frame.shape[:2]==(600,1920),"Video frame missing")
        require(not capture.grab(),"Extra video frames")
    finally:
        capture.release()
    regions=[]
    for valid,rows in groupby(frames,key=lambda row:row["valid"]):
        group=list(rows)
        if valid=="False":
            regions.append(dict(first=int(group[0]["frame"]),last=int(group[-1]["frame"]),
                                frames=len(group),reasons=dict(Counter(r["reason"] for r in group))))
    errors=[v for i,g in gate_errors.items() if i in held for values in g.values() for v in values]
    audit=read(folder/"coverage_audit.json")
    result=dict(frames=len(FRAMES),accepted=len(accepted),coverage=len(accepted)/len(FRAMES),
                previous_accepted=len(prior),recovered=len(accepted-prior),previous_lost=len(prior-accepted),
                mapped=len(mapped),player_keeper_rows=len(positions),
                mapped_roles=dict(Counter(r["role"] for r in mapped)),
                held_out_gate_frames=len(held),passing_gate_frames=len(accepted&held),
                gate_pixel_median=float(np.median(errors)),gate_pixel_p95=float(np.percentile(errors,95)),
                gate_pixel_max=float(max(errors)),adjacent_pairs=len(steps),
                adjacent_delta_m_p95=float(np.percentile(steps,95)),adjacent_delta_m_max=float(max(steps)),
                supporting_methods=dict(Counter(r["method"] for r in frames if r["valid"]=="True")),
                candidate_coverage={k:sum(v[k] for v in audit["frames"].values())
                                    for k in ("forward","backward","combined","automatic")},
                missing=regions,manual_quality="Approximate visual markings used as fit or selection gates, nominal pitch dimensions.")
    save(folder/"validation.json",result)
    print(result)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--manual",type=Path,required=True)
    args=parser.parse_args()
    validate(args.folder,args.manual)
