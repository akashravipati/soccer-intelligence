# Roadmap

## Phase 0 gate — initialization

Research and documentation complete. Git initialization remains blocked by workspace permissions; see [progress tracker](PROGRESS_TRACKER.md). Owner approval is required before Phase 1. All future phases below are proposals.

## Winter break MVP — 15 hours of owner active time

Assistant implementation and unattended compute can run asynchronously. Budget covers collaboration, hands-on learning and validation after Phase 0. Stop or simplify at each timebox if the gate fails.

| Phase | Hours | Deliverable and gate |
|---|---:|---|
| 1. Environment and smoke test | 2 | Choose rights-cleared clip and tactical question, create isolated environment, load one checkpoint, run 10 seconds on CPU and MPS, record FPS/memory and a visual result. Owner inspects model inputs/outputs. |
| 2. Tracking and quality | 3 | Persist detections, track one continuous clip, annotate video, score 10 sampled frames and follow five visible players. Add team colors if distinct. Retain a usable detection-only overlay if associations fail. |
| 3. Data pipeline and pitch | 3 | Create SQLite schema, import clip frames/detections/tracks and reference sample if needed, verify counts, keys and timestamps; try fixed-view homography and measure holdout error. Owner writes an ETL check and SQL join. |
| 4. Tactical metric | 3 | Owner defines comparable episodes, manually tags phase/context, writes CTE/window-function query to compute team width or agreed alternative. Validate against hand-reviewed frames/reference data; produce plot and timestamped examples. |
| 5. Demo and validation | 3 | Local playback and report with one quantified observation, coverage, limitations and at least three reviewed episodes where available; check evidence seeks and rerun from cache. Owner rehearses a brief coaching walkthrough. |
| Contingency | 1 | Resolve environment/data/quality bottlenecks or polish demo with owner approval. |
| Total | 15 | |

## Proposed acceptance criteria

- Reproducible local environment and a 10-second successful smoke run with recorded speed, memory and configuration; choose device using measurements.
- One annotated 10–30 s continuous clip with visible detection/tracking quality. Aspirational initial target on 10 manually labeled frames: at least 80% person precision and recall at IoU >= 0.5; review five trajectories with at most one observed ID switch per trajectory. Report actual results and sample sizes, including role/ball limitations.
- If team classification is used, review at least 20 labeled crops and target 90% agreement. If mapping is used, target <= 2 m error on independent landmarks with clearly recorded coverage. Treat thresholds as initial small-sample acceptance targets, not validated performance claims.
- SQL pipeline reruns without duplicates; second identical run reuses detections. Verify at least three timestamped evidence links manually against the right footage.
- One coaching-oriented metric across at least three comparable reviewed intervals, with definition, numerator/denominator or sample count, chart, and uncertainty or limitations. If evidence supports only a single observation, label that and show a separate reference-data analysis.
- A five-minute local demonstration showing the footage, matching timeline and a concise finding; no full-match processing required to meet this gate.

## After winter break

1. Validate generalization using separate matches, different teams and camera perspectives; improve detection, ball tracking and team IDs.
2. Extend calibration to dynamic cameras and add quality-gated space/time metrics.
3. Introduce possession inference, transitions, set-piece spotting, build-up and final-third entries with labeled evaluation intervals.
4. Scale to complete matches using chunked processing, continuity handling and measured performance.
5. Add individual analytics, repeated routines, multi-match scouting, coach-configurable metrics and richer reports. Obtain appropriate permission for Purdue footage.
