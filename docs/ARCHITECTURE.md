# Proposed architecture

Status: planning recommendation. Validate each component on the target Mac before committing.

## Stack

- Python 3.13 (native installation observed) with uv-managed project .venv, pinned tested dependencies. Consider Python 3.12 if the required wheels or checkpoints fail.
- OpenCV for frame decoding, cropping and homography; PyTorch + Ultralytics for local pretrained soccer detections on MPS or CPU.
- Supervision for common detection representation and annotation; a ByteTrack-compatible tracker for sequential association. Confirm tracker API at the pinned package version.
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

Start at 640 input resolution, compare 1280 if small people are missed, preserving aspect ratio. Process source-rate frames for the brief test when practical; benchmark a 5–10 FPS sample for scaling while evaluating association loss. Record device, input size, processed FPS, end-to-end time, peak memory and quality. A 90-minute match sampled at 5 FPS contains 27,000 frames; e.g. 5 processed FPS implies about 90 minutes of inference before decoding and other stages. This is an illustrative calculation, not a benchmark.

## Quality gates

- Verify timestamps, source-offset mapping and overlay alignment visually.
- Compare detection to manually labeled frames (IoU-based matching, class precision/recall); use ID switches and track fragmentation on visible trajectories.
- Check team labels on representative crops; leave ambiguous cases unknown.
- For homography use at least four non-collinear known points and verify holdout landmarks in meters. Reject poor calibrations; moving cameras need recalibration.
- Compute metrics only on eligible observations with documented coverage and validate against hand calculations or reference tracking. Keep the report linked to source evidence.
