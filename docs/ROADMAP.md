# Roadmap

## Phase 0 gate — initialization

Research and documentation complete. The owner initialized and pushed local Git, and approved Phase 1 on 2026-12-23. See [progress tracker](PROGRESS_TRACKER.md) for current verification and blockers. Phase 1 detection smoke test completed on 2026-12-23, verified through its output files and visual review. The planned matched CPU comparison is deferred because the sandbox prevents PyTorch import and the successful MPS baseline meets the current smoke-test goal. Phase 2 completed on 2026-12-23 using the verified Phase 1 cache; baseline frozen after evaluation. The owner considers the results sufficient to continue, with formal labeled tracking evaluation deferred to longer and more representative footage. Phase 3A team classification approved and completed on the newer 114-frame clip. Phase 3B goalkeeper refinement and manual moving-camera pitch mapping are now verified on the same clip. Automatic calibration subsequently advanced to the pilot below. Absolute spatial validation remains open. Phase 4 database integration was subsequently approved and verified on both clips. The owner then postponed tactical analytics because the extended 317-second baseline fragmented player tracks. Phase 4.5A research and diagnosis are complete. Phase 4.5B was approved; nine motion-only replays and the short-window D SoccerNet OSNet MPS experiment are complete. The appearance sweep, team pilot, registry comparisons, FPS comparison and 10-frame person evaluation are complete. Full-length candidate comparisons and identity scoring remain deferred.

## Current gate — visible outfield analytics

The 120–145 s image-space team shape pilot is complete. Review visible counts, confidence exclusions and perspective effects before extending the analysis. Pitch experiments are paused, including the Roboflow comparison. Dense PnLCalib remains the preferred experimental calibration and is excluded from analytics.

## Hybrid calibration review

Owner approved a 25-second hybrid calibration investigation. Reference fits and synchronized playback are implemented. Manual review and additional landmark corrections are the current gate for reliable real-world spacing.

## Full-recording tactical calibration — execution gate

Prepared local resumable discovery and gated calibration. Next run the native command, review coverage by segment, then annotate prioritized gaps and validate newly supported intervals before physical-spacing analytics.

## Full recording milestone — complete

Following visual approval, use `eba5428` as the provisional keeper baseline. The full recording now uses continuous D-p10-a80, fixed outfield voting and a local dashboard. Longer observation histories changed one of five labeled keeper decisions. Review the [full-run evidence](PROGRESS_TRACKER.md#december-27--full-recording-analysis) before generalizing to other footage.

## Winter break MVP — 15 hours of owner active time

Keep the 11.16 FPS D-p10-a80 baseline. The [10-frame reference](PROGRESS_TRACKER.md#ground-truth-evaluation) is sufficient for preliminary development. The role review is complete. Retain the baseline and use the [verified keeper pass](PROGRESS_TRACKER.md#december-27--goalkeeper-roles-and-defending-teams) for this recording. It recovered five labeled keepers without losing outfield accuracy. Verify on independent footage before wider use. Use at least 20 seconds of footage in subsequent tests, and at most two configurations in each identical-footage visual comparison.

Assistant implementation and unattended compute can run asynchronously. Budget covers collaboration, hands-on learning and validation after Phase 0. Stop or simplify at each timebox if the gate fails.

| Phase | Hours | Deliverable and gate |
|---|---:|---|
| 1. Environment and smoke test (complete) | 2 | Verified isolated environment, rights-cleared clip, checkpoint, 10-second MPS run, FPS/memory, annotated video, structured data and owner visual review. CPU comparison deferred. |
| 2. Tracking and quality (complete, baseline) | 3 | Verified ByteTrack on same 10 seconds, 24 IDs, 1,089 matched observations, raw/filtered overlays and continuity summaries. Owner reviewed playback. Formal labeled evaluation, longer/challenging footage and team classification deferred. |
| 3A. Team classification (complete) | 1 | Reuse detection/tracking caches, fit one color-cluster model, compare raw and cumulative team predictions, export video, CSV and visualizations; labeled evaluation deferred. |
| 3B. Goalkeeper roles and pitch (complete, baseline) | 2 | Reuse cached observations, withhold outfield votes from goalkeeper hypotheses, manually calibrate pitch, propagate camera motion and export quality-gated approximate coordinates and review videos. Formal accuracy and automatic calibration deferred. |
| 4. Database integration and ETL (complete) | 1 | Normalize matches, tracks, observations and processing runs; reuse both cache chains; verify keys, counts, duplicate imports and SQL examples. |
| 4.5A. Tracking reliability research (complete) | — | Verify extended baseline, diagnose fragmentation, compare published tracking/ReID options and define evaluation. |
| 4.5B. Controlled tracking experiments (pilots complete) | TBD | Retain D-p10-a80 and downstream team voting. Separate frame-level evaluation from unresolved identity accuracy. Full-length testing requires owner approval. |
| 5. Tactical metric (postponed) | 2 | Owner defines comparable episodes, manually tags phase/context, writes CTE/window-function query to compute team width or agreed alternative. Validate against hand-reviewed frames/reference data; produce plot and timestamped examples. |
| 6. Demo and validation | 3 | Local playback and report with one quantified observation, coverage, limitations and at least three reviewed episodes where available; check evidence seeks and rerun from cache. Owner rehearses a brief coaching walkthrough. |
| Contingency | 1 | Resolve environment/data/quality bottlenecks or polish demo with owner approval. |
| Total | 15 | |

Phase 3's original three-hour allocation is provisionally split into one hour for 3A and two for 3B to keep the 15-hour active-time budget. These are planning allocations, with owner time unmeasured. The owner revised Phase 3B to focus on pitch mapping and goalkeeper roles. The owner approved database integration as Phase 4, separately from tactical metric development. Provisionally allocate one of the original three tactical-metric hours to database/SQL work, leaving two for the separately approved Phase 5. Actual owner time is unmeasured. Phase 4.5 is a temporary priority change requested by the owner. The 15 hours in the table retain the original planning allocations; Phase 4.5B labeling and validation time are TBD. Revisit available active time and contingency allocation with the owner before expanding experimentation.

## Proposed acceptance criteria

- Reproducible local environment and a 10-second successful smoke run with recorded speed, memory and configuration; choose device using measurements.
- One annotated 10–30 s continuous clip with visible detection/tracking quality. Aspirational initial target on 10 manually labeled frames: at least 80% person precision and recall at IoU >= 0.5; review five trajectories with at most one observed ID switch per trajectory. Report actual results and sample sizes, including role/ball limitations.
- Phase 4.5B provisional gate: evaluate held-out densely labeled windows with IDF1, HOTA/AssA/DetA, IDSW and coverage. Aim for +5 pp IDF1, +3 pp AssA, fewer identity breaks and ≤2 pp detection-quality decline versus comparable frozen control; tune only on a separate window. These targets require owner review.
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
