"""Compare PnLCalib dense vs causal sparse on the locked 25 s development window."""
import argparse
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2

from pitch_geometry import Sparse, alignment, disagreement, paint_map, propagate, reference
from pitch_pilot import (CACHE, FRAMES, SIZE, START, flow_cache, images, inputs, require, save, sha256)
from pitch_report import Report, render
from pnl_model import Backend

DEFAULT = Path("outputs/pnl-pilot-25s")
VIDEO_SIZE = (SIZE[0]+600, SIZE[1])


def evaluate(camera, paint):
    start = perf_counter()
    h, stats = reference(camera)
    if h is not None:
        stats.update(alignment(h, paint))
        if "reason" in stats:
            h = None
    stats.update(geometry_s=camera["geometry_s"], solver_error_px=camera.get("solver_error_px"),
                 solver_detail=camera.get("detail", ""))
    return h, stats, perf_counter()-start


def compare(meta, groups, boxes, motion, model, reports, writers, stream):
    sparse = Sparse()
    decode_s = 0.
    stream = iter(stream)
    for expected in FRAMES:
        start = perf_counter()
        i, image = next(stream)
        decode_s += perf_counter()-start
        require(i == expected and image.shape == (SIZE[1], SIZE[0], 3), "Misaligned video")
        raw, camera = model.get(i, image)
        step = motion.get(i, {})
        start = perf_counter()
        paint = paint_map(image, boxes[i])
        paint_s = perf_counter()-start
        dense, evidence, check_s = evaluate(camera, paint)
        start = perf_counter()
        light, stats = sparse.advance(i, step, paint, lambda: (dense, evidence))
        sparse_s = perf_counter()-start
        asked = bool(stats.get("trigger"))
        # Diagnostics calculated only after sparse decisions. No dense lookahead.
        stats["dense_delta_m"] = disagreement(dense, light)
        for name, h, details, requested, age, elapsed in (
                ("A", dense, dict(evidence, trigger="dense"), True, 0, check_s),
                ("B", light, stats, asked, i-sparse.anchor if light is not None else 0,
                 sparse_s + (check_s if asked else 0))):
            report = reports[name]
            if report.matrices and requested:
                details["flow_delta_m"] = disagreement(propagate(report.matrices[-1], step), h)
            report.runtime["paint_s"] += paint_s
            rows, info = report.record(i, groups[i], h, details, raw if requested else None,
                                       step, age, elapsed)
            if name in writers:
                start = perf_counter()
                writers[name].write(render(image, name, rows, info, raw if requested else None, h))
                report.render_s += perf_counter()-start
        if i == START or (i-START+1) % 10 == 0 or i == FRAMES[-1]:
            print(f"{i-START+1}/{len(FRAMES)}  A: {evidence.get('reason','accepted')}  "
                  f"B: {stats.get('reason',stats.get('trigger','flow'))}", flush=True)
    return decode_s


def check_video(path, fps):
    cap = cv2.VideoCapture(str(path))
    try:
        require(cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS)-fps) < .01, "Bad output FPS")
        for _ in FRAMES:
            ok, im = cap.read()
            require(ok and im.shape[:2] == VIDEO_SIZE[::-1], "Bad video frame")
        require(not cap.grab(), "Unexpected extra frames")
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    dest = args.output.resolve()
    require(dest.is_relative_to(Path("outputs").resolve()) and not dest.exists(),
            "Choose a new directory under outputs/")
    start = perf_counter()
    meta, groups, boxes = inputs()
    model = Backend(args.device)
    motion = flow_cache(meta, boxes)
    reports = {k: Report(k, meta) for k in ("A", "B")}
    fps = meta["output_fps"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as work:
        path = Path(work)
        writers = {}
        try:
            if not args.no_video:
                for k in reports:
                    writers[k] = cv2.VideoWriter(str(path/f"{k}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 fps, VIDEO_SIZE)
                    require(writers[k].isOpened(), "Cannot open MP4 writer")
            decode_s = compare(meta, groups, boxes, motion, model, reports, writers, images(meta))
        finally:
            for writer in writers.values():
                writer.release()
        for name in writers:
            check_video(path/f"{name}.mp4", fps)
        provenance = dict(checkpoints=model.manifest, device=args.device, versions=model.versions,
                          evidence_cache=str(model.base), motion_cache_sha256=sha256(CACHE/"motion.json"),
                          implementation={p: sha256(Path(__file__).with_name(p+".py")) for p in
                                          ("pitch_pilot", "pitch_geometry", "pnl_model", "calibrate_pilot", "pitch_report")})
        for name, report in reports.items():
            stats = report.export(path/name, provenance)
            if not stats["valid_frames"]:
                print("WARNING: no valid calibration. Review rejection reasons and solver_detail.")
            print(name, {k: stats[k] for k in ("coverage_pct", "requests", "rejection_reasons",
                                              "mapped_players", "outside_players", "estimated_compute_s")})
        shared = dict(new_prediction_frames=model.new_frames, decode_s=decode_s,
                      load_seconds=model.load_seconds, actual_joint_wall_s=perf_counter()-start,
                      peak_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                      (1 if sys.platform == "darwin" else 1024), videos_verified=list(writers))
        save(path/"comparison.json", shared)
        require(not dest.exists(), "Refusing to replace results")
        path.rename(dest)
        print(dest, shared)


if __name__ == "__main__":
    main()
