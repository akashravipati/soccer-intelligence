# Proposed architecture

Status: Phase 1 detection path verified on the target Mac. Phase 2 cached-detection ByteTrack path verified on the target Mac, with native CPU association and lap 0.5.14. Downstream components remain proposed.

## Stack

- Native Python 3.13.5 with uv-managed project .venv, verified PyTorch 2.16.0, OpenCV 5.1.0, Ultralytics 8.4.254 and the pretrained soccer checkpoint. See README for tested direct dependency versions.
- OpenCV for frame decoding, cropping and homography; PyTorch + Ultralytics for local pretrained soccer detections on MPS or CPU.
- Current detector uses native Ultralytics Results and OpenCV to save annotated MP4 and a frame-level CSV plus metrics JSON. Phase 2 uses the installed Ultralytics BYTETracker directly on NumPy-backed cached boxes, with lap for assignment. This avoids adding Supervision or re-running MPS inference.
- NumPy/pandas for transforms and quality checks, SQLite + SQL for durable analysis, scikit-learn only if simple team-clustering is needed.
- Local review page (candidate: Streamlit if needed and compatible) and a generated HTML report with plotted pitch and video timestamps; start with a CLI and annotated video. No server or database service is needed initially.

## Data flow

```text
Video + provenance -> sampled frames -> detection cache -> tracking
      |                                  |                 |
      |                                  v                 v
      |                             quality checks    team labels
      |                                                    |
      |                                  pitch calibration v
      +--------------> timestamped frames <--------- pitch positions
                                   |
                       SQLite ETL + validation
                                   |
                        SQL metrics + evidence
                           |                |
                    annotated review    tactical report
```

An importer for authoritative tracking/event samples feeds the same analytical coordinate and time contract. Analytics can be validated while CV quality improves. Rendering reads cached data.

## Module layout (future)

```text
src/soccer_intelligence/
    ingest/        source metadata, decoding, sampling
    vision/        detection, tracking, team classification
    spatial/       calibration, projection, quality
    storage/       SQLite schema, importers, cache manifests
    analytics/     SQL, metric definitions, event inference
    review/        rendering, timeline, reports
    cli.py         explicit stage entry points
tests/             small synthetic or approved fixtures
configs/           reproducible processing parameters
data/              ignored raw, intermediate and processed resources
models/            ignored checkpoints
outputs/           ignored review videos, reports and logs
docs/              persistent documentation
```

## Proposed analytical schema

| Table | Grain / key | Important fields |
|---|---|---|
| matches | match_id | source, teams, pitch dimensions, attribution |
| clips | clip_id | match_id, source hash, period, start time, FPS, duration |
| runs | run_id | clip_id, versions, checkpoint hash, config, status, source type |
| frames | run_id + frame_index | source frame index, timestamp_ms, frame quality |
| detections | run_id + frame_index + detection_id | box pixels, raw class, confidence |
| tracks | run_id + frame_index + track_id | associated detection, role, team, team confidence |
| positions | run_id + frame_index + track_id | x_m, y_m, calibration reference, projection quality |
| events | event_id | run_id, type, start/end ms, team, source, confidence |
| findings | finding_id | metric/version, observed value, sample size, qualifying definition |
| evidence | finding_id + event_id | referenced time interval and review state |

Use foreign keys, transactions, and indexes on frame/time and track keys. Use nullable fields for unknown ball, team, or position. Track IDs are run/clip-scoped. Store model outputs and imported ground truth with explicit provenance. Each timestamp is relative to the decoded clip, with period/source offset kept in metadata; preserve source presentation times when available, validate any constant-FPS approximation. Canonical pitch meters use center origin, x positive to camera right, y positive toward near touchline for the fixed-view experiment; store the source transform and attacking direction separately.

## Caching and local performance

Stream batches of one frame initially (float32). Save compact structured detections keyed by media hash, sampling, model hash, version and inference configuration. Downstream cache keys incorporate their input artifact IDs and stage settings. Stage output commits only on successful completion; a repeated run with identical keys reuses verified results. Never cache decoded frames wholesale. Persist calibration and team-label parameters independently, so changing a metric or report avoids re-inference.

Phase 1 verified MPS FP32 at inference size 1280 and stride 3, sampling 29.97 FPS video at 9.99 FPS. 100 frames took 15.82 seconds in prediction (6.32 FPS) and 17.49 seconds in decode/predict/render/encode (5.72 FPS). A 90-minute clip at the same stride would require approximately 53,946 sampled frames and ~157 minutes of processing at measured throughput. This is an extrapolation from a short clip. CPU comparison, video domain shift, confidence threshold and resolution tuning, sustained throughput and labeled tracking accuracy are unverified. The CSV uses coordinates in the resized output image and source-frame based timestamps, as recorded in the metrics JSON. Phase 2 now validates and reuses the existing detection cache, with source/weight hashes, sample stride and frame/timestamp alignment checked before tracking. ByteTrack runs separately on CPU; its output retains the source detection row and both measured and estimated track boxes. Raw and persistence-filtered overlays share the same associations. Track gaps indicate unobserved samples; identity switches require manually verified trajectories or ground truth. The 100-frame Phase 2 run produced 1,089 matched rows across 24 IDs in 0.059 s association time (0.37% of Phase 1 prediction time). Separate two-video rendering took 2.35 s. All outputs and source provenance were checked. Raw baseline and retrospective three-observation overlay are preserved; the filter removed three matched rows but retained persistent grass/goal errors. No general-purpose cache system is implemented yet.

## Quality gates

- Verify timestamps, source-offset mapping and overlay alignment visually.
- Compare detection to manually labeled frames (IoU-based matching, class precision/recall); use ID switches and track fragmentation on visible trajectories.
- Check team labels on representative crops; leave ambiguous cases unknown.
- For homography use at least four non-collinear known points and verify holdout landmarks in meters. Reject poor calibrations; moving cameras need recalibration.
- Compute metrics only on eligible observations with documented coverage and validate against hand calculations or reference tracking. Keep the report linked to source evidence.
