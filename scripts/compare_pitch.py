"""Run Roboflow once on the frozen 25 s window. Reuse dense A and its existing video."""
import argparse
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from calibrate_pilot import VIDEO_SIZE, check_video
from pitch_checks import DENSE, comparison, read
from pitch_geometry import disagreement, paint_map, propagate
from pitch_pilot import (CACHE, DETECT, FRAMES, SIZE, START, TEAM, cached, fingerprint,
                         flow_cache, images, inputs, require, save, sha256)
from pitch_report import Report, render
from pnl_model import SCALE
from rf_pitch_geometry import MIN_INLIERS, POINT_CONF, RANSAC_PX, estimate, select_points
from rf_pitch_model import BOX_CONF, SIDE, Roboflow

OUTPUT = Path("outputs/pitch-comparison-25s")


def render_input(raw):
    # The frozen renderer expects 960x540 coordinates and scales each axis back separately.
    pts = {k: dict(x=p["x"]/SCALE[0], y=p["y"]/SCALE[1], p=p["p"])
           for k, p in select_points(raw).items()}
    return dict(points=pts, lines={}, forward_s=raw["forward_s"],
                prediction_s=raw["prediction_s"], mps_driver_bytes=raw["mps_driver_bytes"])


def validate_baseline():
    m = read(DENSE/"metrics.json")
    require(m["phase3a_predictions_sha256"] == sha256(TEAM/"team_predictions.csv")
            and m["phase3a_metrics_sha256"] == sha256(TEAM/"metrics.json"),
            "The PnLCalib pilot used different observations")
    comparison()  # validate the full frozen timeline before any inference


def process(model, meta, groups, boxes, motion, stream, writer):
    report = Report("Roboflow", meta)
    code = {k: sha256(Path(__file__).with_name(k+".py")) for k in
            ("pitch_pilot", "pitch_geometry", "pitch_report", "rf_pitch_geometry", "rf_pitch_model",
             "compare_pitch", "map_pitch")}
    # Changing evaluation or rendering does not invalidate pose predictions.
    key = [code["pitch_geometry"], code["rf_pitch_geometry"], code["map_pitch"],
           sha256(DETECT/"detections.csv"), cv2.__version__]
    cache = model.base/"calibration"/fingerprint(key)
    decode_s = 0.
    iterator = iter(stream)
    architecture = None
    for expected in FRAMES:
        start = perf_counter()
        i, frame = next(iterator)
        decode_s += perf_counter()-start
        require(i == expected and frame.shape == (SIZE[1], SIZE[0], 3), "Wrong frame or size")
        raw = model.get(i, frame)
        if architecture is None:
            architecture = raw["architecture"]
        require(architecture == raw["architecture"], "Pose architecture changed during pilot")

        def compute():
            start = perf_counter()
            paint = paint_map(frame, boxes[i])
            paint_s = perf_counter()-start
            return dict(estimate(raw, paint), paint_s=paint_s)

        record = cached(cache/f"{i}.json", [*key, i, fingerprint(raw)], compute)
        report.runtime["paint_s"] += record["paint_s"]
        h = None if record["matrix"] is None else np.asarray(record["matrix"], float)
        stats = dict(record["stats"])
        require((h is None) == bool(stats.get("reason")), "Mismatched calibration state")
        step = motion.get(i, {})
        if report.matrices:
            stats["flow_delta_m"] = disagreement(propagate(report.matrices[-1], step), h)
        visible = render_input(raw)
        rows, info = report.record(i, groups[i], h, stats, visible, step, 0, 0.)
        if writer is not None:
            start = perf_counter()
            writer.write(render(frame, "B", rows, info, visible, h))
            report.render_s += perf_counter()-start
        if i == START or (i-START+1) % 10 == 0 or i == FRAMES[-1]:
            print(f"{i-START+1}/{len(FRAMES)}  MPS  {len(visible['points'])} eligible points  "
                  f"{info['reason'] or 'accepted'}", flush=True)
    provenance = dict(upstream="roboflow/sports/examples/soccer", checkpoint=model.manifest,
                      device="mps", architecture=architecture, versions=model.versions, implementation=code,
                      evidence_cache=str(model.base), calibration_cache=str(cache),
                      thresholds=dict(pose=BOX_CONF, point=POINT_CONF, ransac_px=RANSAC_PX,
                                      minimum_inliers=MIN_INLIERS),
                      period=None, retry=None, stretch=[SIDE, SIDE], motion_cache_sha256=sha256(CACHE/"motion.json"))
    return report, provenance, decode_s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-video", action="store_true", help="Write metrics to a separate review directory")
    args = parser.parse_args()
    dest = OUTPUT if not args.no_video else Path("outputs/pitch-comparison-review-25s")
    require(not dest.exists(), f"Refusing to overwrite {dest}")
    start = perf_counter()
    validate_baseline()
    meta, groups, boxes = inputs()
    model = Roboflow()
    motion = flow_cache(meta, boxes)
    fps = meta["output_fps"]
    with TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp)
        video = path/"B.mp4"
        writer = None
        try:
            if not args.no_video:
                writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), fps, VIDEO_SIZE)
                require(writer.isOpened(), "Cannot open MP4 writer")
            report, provenance, decode = process(model, meta, groups, boxes, motion, images(meta), writer)
        finally:
            if writer is not None:
                writer.release()
        if not args.no_video:
            check_video(video, fps)
        metrics = report.export(path/"B", provenance)
        checks = comparison(path/"B")
        result = dict(diagnostics=checks, rf_wall_s=perf_counter()-start, rf_decode_s=decode,
                      rf_load_s=model.load_seconds, new_rf_predictions=model.new_frames,
                      rf_verified_mps_forwards=model.verified_forwards, video_verified=not args.no_video,
                      rf_process_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                      (1 if sys.platform == "darwin" else 1024),
                      dense_path=str(DENSE), dense_metrics_sha256=sha256(DENSE/"metrics.json"),
                      methods={"PnLCalib": read(DENSE/"metrics.json"), "Roboflow": metrics})
        save(path/"comparison.json", result)
        require(not dest.exists(), "Destination already exists")
        path.rename(dest)
    for name, stats in result["methods"].items():
        print(name, {k: stats[k] for k in ("coverage_pct", "rejection_reasons", "mapped_players",
                                            "outside_players_pct", "estimated_compute_s")})
        print("Reviewed markings", checks[name].get("readings_px"))
        print("Both accepted", checks[name]["both_accepted"].get("readings_px"))
    print(dest)


if __name__ == "__main__":
    main()
