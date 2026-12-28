# Proposed architecture

Status: Phase 1 detection path verified on the target Mac. Phase 2 cached-detection ByteTrack path verified on the target Mac, with native CPU association and lap 0.5.14. Phase 3A fixed team-color clustering and causal vote aggregation verified on the newer match clip. Phase 3B goalkeeper-role refinement and manual moving-camera pitch mapping verified on the newer match clip. Phase 4 SQLite schema and cache ETL verified on both source clips. Phase 4.5B replay and appearance-cache tools implemented; frozen A, nine motion-only short replays and D SoccerNet OSNet MPS replay verified; threshold sweep complete, full-length candidate evaluation pending. The visible outfield pilot uses normalized image coordinates. Physical pitch metrics remain deferred.

## Hybrid tactical pitch calibration

`hybrid_pitch.py` fits image-to-pitch homographies through named point and curve constraints from five neighboring manual frames per reference. Cached image-to-image optical flow transfers the observations. The three references use the nearest anchor in time and propagate both directions through the accepted flow chain. PnLCalib matrices initialize the least-squares optimizer. A direct automatic estimate can replace an accepted manual estimate only with ≤0.5 m maximum disagreement on visible grid points, stronger paint alignment and passing named checks if available. Withholding uses per-reference checks within 30 samples, per-frame paint and orientation. The held-out readings act as quality gates, so they do not provide an untouched test set. All positions are estimates on a nominal pitch.

`prepare_calibration_editor.py` packages cached previews and named readings for manual refinement. The composite renderer uses the existing reviewed 25-second keeper and outfield rows, excludes clipped or out-of-field positions, and writes a single synchronized video. Output coordinates are centered on the nominal pitch in metres, positive X right and positive Y toward the near side.

### Full-recording calibration extension

`full_pitch.py` preserves frozen pilot calibration states, uses continuous D observations and caches motion, sparse repeated-view registration, candidate selection and video blocks. It tests local references from accepted named-check views using static turf correspondences, with two-view agreement, bounded motion propagation and the existing named/paint/continuity gates. Geometry without a local held-out marking check is provisional. Sparse PnLCalib estimates supply only optional fitting seeds. Full-recording manual references are separate from the frozen pilot; the editor prioritizes fit/check pairs in unsupported intervals. Full-recording evaluation is pending native execution.

## Full recording analysis

`scripts/run_extended.sh` reuses the stride-three detector cache, fills missing FP32 SoccerNet OSNet embeddings from the same model on MPS and runs one continuous D-p10-a80 pass. Each stage has its own output. `extended_observations.py` validates replay linkage and caches jersey quality and LAB evidence without images. It applies the pilot centers, distance limits and conservative voting to the new D tracks. All raw decisions must agree with the cached raw teams. Only the per-detection keeper color evidence is reused from the earlier mixed-tracker pass. Defending ends and role decisions are recalculated with the reviewed rules on continuous D observations.

`extended_shape.py` calls the pilot analysis for every sample, including empty frames. The dashboard embeds the data for offline use. The CSVs and JSON files stay next to it under `outputs/extended-shape/`.

- `team_predictions.csv` holds all human boxes before keeper refinement. Blank track IDs have no association. `players.csv` holds every tracked person including keepers and officials, with detector role, final role and team, uncertainty, normalized feet, and exclusion reasons. Join by one-based detection row including ball rows in the source numbering. Track IDs are local.
- `frames.csv` includes tracking yield and outfield counts. Classification and shape coverage divide assigned and eligible outfield observations respectively by all tracked outfield observations. Uncertainty divides uncertain assignments by all assigned outfield observations. Counts include repeats. Keeper confidence is separate.
- `teams.csv` gives frame-level geometry per team. `rolling_5s.csv` has one trailing window (t − 5 s, t] per sampled frame, with partial starts flagged. `aggregate_teams.csv` summarizes the full recording. Both use frame means with separate valid-frame counts for each spatial metric. Rates divide pooled counts. Missing geometry stays blank. The field `n` counts eligible observations.
- `keeper_evidence.json` retains end votes and decision evidence. `summary.json` records settings, provenance, hashes, pooled counts and the known-label check. Run `.venv/bin/python scripts/extended_shape.py --verify` and `node tests/test_shape_dashboard.js` to verify the report. The original source, private inputs, caches and derived results stay local.

## Visible team shape

`scripts/team_shape.py` reads the frozen pilot through `pitch_pilot.inputs()` and `images()`. Only the detection, tracking and baseline team caches and video are required. No calibration output is read. Each row is scoped to its sampled frame and temporary D track. The chart counts player-coded observations with a baseline cumulative assignment. The denominator for team coverage includes unknown and possible special-role player rows and excludes identified officials and keepers. Untracked detections and offscreen players are absent.

`image_feet()` estimates detector bottom center and divides x by sampled width and y by height. Origin is top left, x increases right, y increases down. `shape(points)` takes positions separately from their source so a future validated coordinate adapter could feed it with separate units, validity gates and rendering. Team statistics include only assigned, unflagged outfield rows without role ambiguity or edge clipping. The flags cover mixed votes, vote conflicts and reliance on historical color evidence. Offsets subtract the corresponding eligible team mean from each assigned player's position when available.

The centroid needs one point. Horizontal and vertical ranges and population standard deviations need two. Hull vertices and area fraction of the image require at least three non-collinear positions. Missing results are blank. These approximate, perspective-dependent measurements change with camera movement, role errors and incomplete visibility. They do not establish a formation or physical team spread. Pitch experiments are paused and no PnLCalib positions are trusted.

### Goalkeeper evidence

With `--keeper-context`, `keeper_context.py` reads the cached baseline predictions and locally grass-masked LAB features from `role-refinement-extended`. It uses D within sampled frames [1339,1618) and namespaced ByteTrack observations elsewhere. The discarded broad role experiment supplies color cues only. No manual person categories enter the prediction functions. This offline method can use future frames.

`goal_views.py` matches five manually chosen views of the goal structures at three scales in 960 × 537 previews. Goal offsets use apparent goal widths. These are approximate image measurements. Median left-to-right ordering of players whose raw and cumulative team votes agree supplies ten-second votes. Agreement with the relative proximity of the two closest reliable players per team at **both** goals is required. A sustained reversal or inadequate consensus leaves teams unknown. A separate ball-motion diagnostic has no vote.

A local fragment ends after a gap above four samples or a jump above 125 preview pixels. Repeated, stable goal proximity and keeper colors plus detector support establish kit examples. Other near-goal fragments require corroboration from a separate interval. When a goal is cropped or a keeper has advanced, require a distinct kit match against examples from at least two tracks on that end and sustained outer-quartile position among at least four reliable outfield observations. Very brief glimpses require consistent color and close spatial support within 0.3 s of a goal-supported fragment. Same-end competition prevents assignment. Strong local outfield or official evidence can overturn an isolated detector keeper label. Missing boxes remain missing.

The renderer keeps the original detector class and track key. The final keeper team comes from the defended end, with low or moderate confidence as a qualitative flag. Keeper rows mask outfield labels and never enter counts, offsets or geometry. The baseline cache and votes are unchanged. `evaluate_keepers.py` applies decisions to the ten-frame package after inference and checks the original matching and baseline before reporting scores.

## Automatic pitch pilot

[Runbook and evidence](PITCH_PILOT.md). The Phase 3B manual path remains intact. `pitch_pilot.py` verifies source and sampled D/team lineage and caches masked optical flow. `pnl_model.py` isolates the pinned upstream networks and per-frame CPU camera solver. `pitch_geometry.py` gates fresh estimates and propagates accepted ones causally. `calibrate_pilot.py` shares neural evidence across A/B, with sparse access by request only. `pitch_report.py` preserves role and vote fields, maps detector feet, renders and exports for SQLite. `check_pitch_flow.py` independently matches anchor images. No persistent identities or tactical aggregates required.

### Dense comparison

[Audit and comparison contract](PITCH_COMPARISON.md). Frozen dense A is read in place. `audit_pnl.py` verifies upstream CPU solves and projection parity from cached evidence. `rf_pitch_model.py` isolates acquisition, MPS inference and full-resolution scored landmark caches. `rf_pitch_geometry.py` fits a ground-to-image homography using pixel RANSAC and inverts only validated estimates. `compare_pitch.py` reuses the exact D/team observations, motion diagnostics, report and renderer. It writes only the new B video. `pitch_checks.py` measures named field-feature alignment and matched-frame comparisons after fitting. Local visual readings never enter fitting or gates. Private inputs and outputs remain ignored.

## Stack

- Native Python 3.13.5 with uv-managed project .venv, verified PyTorch 2.16.0, OpenCV 5.1.0, Ultralytics 8.4.254 and the pretrained soccer checkpoint. See README for tested direct dependency versions.
- OpenCV for frame decoding, cropping and homography; PyTorch + Ultralytics for local pretrained soccer detections on MPS or CPU.
- Current detector uses native Ultralytics Results and OpenCV to save annotated MP4 and a frame-level CSV plus metrics JSON. Phase 2 uses the installed Ultralytics BYTETracker directly on NumPy-backed cached boxes, with lap for assignment. This avoids adding Supervision or re-running MPS inference.
- NumPy for transforms and quality checks; OpenCV float LAB and K-means (K=2) for the team-color baseline, avoiding added dependencies. SQLite + SQL provide durable local storage through Python’s standard library.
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

## Implemented analytical schema (Phase 4)

See [database design, keys, data contracts and SQL exercises](DATABASE.md) and the executable [schema](../sql/schema.sql). Matches contain clips and two anonymous team slots. Each immutable detection run has frames, classes and detections; each tracking run references its detection run and owns local tracks and matched observations. Classification runs own fixed color clusters and observation-level raw/aggregate votes. Mapping runs own calibration frame matrices and position/role observations. The composite foreign keys constrain observations to the correct upstream run, sampled frame and track. A cluster can be explicitly linked to a match-team slot. No real-world athlete identity is assigned.

The standard-library ETL validates metadata and cache linkage and hashes artifact bytes, transforms CSV values into typed SQLite columns, preserves complete stage JSON settings and independently checks stored rows before commit. Each import is atomic and idempotent, including concurrent writer serialization. SQL views expose joined detection/tracking rows and a unified processing-run list. Unknown labels and unavailable values use NULL. Both original and newer clip caches are loaded. Source video/weights are checked when available; no CV decoding or prediction is required for ETL. Future match event, finding and evidence tables are deferred until their definitions are authorized.

## Caching and local performance

Stream batches of one frame initially (float32). Save compact structured detections keyed by media hash, sampling, model hash, version and inference configuration. Downstream cache keys incorporate their input artifact IDs and stage settings. Stage output commits only on successful completion; a repeated run with identical keys reuses verified results. Never cache decoded frames wholesale. Persist calibration and team-label parameters independently, so changing a metric or report avoids re-inference.

Phase 1 verified MPS FP32 at inference size 1280 and stride 3, sampling 29.97 FPS video at 9.99 FPS. 100 frames took 15.82 seconds in prediction (6.32 FPS) and 17.49 seconds in decode/predict/render/encode (5.72 FPS). A 90-minute clip at the same stride would require approximately 53,946 sampled frames and ~157 minutes of processing at measured throughput. This is an extrapolation from a short clip. CPU comparison, video domain shift, confidence threshold and resolution tuning, sustained throughput and labeled tracking accuracy are unverified. The CSV uses coordinates in the resized output image and source-frame based timestamps, as recorded in the metrics JSON. Phase 2 validates and reuses a completed detection cache, with source/weight hashes, source/output dimensions, FPS, stride, processed and independently verified frame counts, decoded source duration, output duration, class counts, bounding box bounds and frame/timestamp alignment checked before tracking. The sampling contract uses the recorded source duration and FPS to recover decoded frame count, requires ceiling(decoded frames / stride) sampled frames, and requires output FPS = source FPS / stride. This permits variable clip lengths and sampling configurations, including CPU detector output, without changing the original tracking configuration. ByteTrack runs separately on CPU; its output retains the source detection row and both measured and estimated track boxes. Raw and persistence-filtered overlays share the same associations. Track gaps indicate unobserved samples; identity switches require manually verified trajectories or ground truth. The 100-frame Phase 2 run produced 1,089 matched rows across 24 IDs in 0.059 s association time (0.37% of Phase 1 prediction time). Separate two-video rendering took 2.35 s. All outputs and source provenance were checked. Raw baseline and retrospective three-observation overlay are preserved; the filter removed three matched rows but retained persistent grass/goal errors. No general-purpose cache system is implemented yet.

## Phase 3A team-color implementation

`scripts/classify_teams.py` validates Phase 1 and Phase 2 cache hashes and row linkage, then decodes the resized original (unannotated) frames to derive median masked LAB torso features from the measured detector boxes. One offline fit over the segment uses spaced high-confidence, role-clean track samples; LAB lightness has weight 0.35, a*/b* retain unit weights. Stable cluster IDs are ordered by a*, and the fitted centroids/reference parameters are saved with provenance. Reuse these within the run. Cross-clip application of persisted centroids has not been implemented. Each player's individual prediction uses the same centers and distance/margin gates, with possible special-role and poor-crop cases left uncertain. Every tracked row is exported, including excluded roles.

Votes are keyed by run-local track ID and updated in frame order only for accepted player observations: two accepted observations and at least 75% agreement are required for the aggregate, ties and current conflicts abstain. Strong historical votes can fill a missing raw label with an explicit uncertainty flag, while known/suspected roles are abstained. Mixed team votes remain flagged. Calibration uses the entire clip offline; this is causal voting conditional on a fixed, offline-fit model, not an online training pipeline. Track fragmentation may reset evidence, and an identity switch can carry stale votes. The baseline preserves raw/aggregate labels and distances separately. No pitch or real-world coordinate estimates are produced.

The extended-recording adapter accepts verified tracking replay windows, retains absolute sampled frame numbers and exports raw color evidence for every human detection, including those without track IDs. Unassociated detections have no vote history. Replay classification withholds historical assignments when the crop has insufficient clean pixels. Team classification remains a downstream stage while its quality is reviewed. Native execution of the 25-second D-p10-a80 integration has completed.

The experimental `scripts/temporal_teams.py` pass consumes the immutable full-recording raw jersey classifications and fixed profiles. It establishes directional team states with two accepted anchors, requires four contradictory anchors spanning at least 0.35 s in a 0.9 s window to switch, and expires support at 1.5 s. Track gaps >0.75 s and special roles split fragments. Forward/backward disagreement and special-role evidence abstain. The overlay retains the participant pass's positions, roles and membership decisions; team confidence, role confidence and participation confidence are distinct ordinal evidence labels. The original cumulative labels remain available for comparison. Full-cache evaluation and the visual pilot are recorded in the checkpoint; owner review is pending.

The 25-second D-p10-a80 team run subsequently completed. `scripts/identity_registry.py` introduces a downstream chronological registry of anonymous identities, with 10 outfield slots and one reserved keeper slot per team, plus a separate official pool. It uses raw and cumulative team evidence and cached OSNet similarity with explicit abstention, checks competing candidates across each frame, and reserves current track owners. Identity history references immutable embedding rows and stores the normalized appearance mean, last measured box bottom-center, timestamp and visibility. Keeper team labels require separately verified evidence (`--keeper-team TRACK_ID=team_1` or `team_2`); the default run leaves them unknown. Thresholds (0.86 reacquisition, 0.05 ambiguity margin, 0.78 novelty cutoff and 0.80 continuation) are exploratory. The initial run retained 49.49% identity coverage and increased internal missing samples on matched support; review before further use. Source D IDs, team predictions, decisions and final registry state are exported.

Independent registry options add a three-observation initialization gate, recent raw team evidence for matching existing missing identities, or short uncertain continuity on an already bound track. The continuity variant is selected for visual review because it preserves all original assigned observations and recovers 94 additional rows. The bridge uses stricter appearance evidence against the prototype and previous observation, a two-sample age limit and a measured image-space displacement guard. Bridged and historical-only observations do not update appearance prototypes. All options preserve unknown states and roster limits. Identity accuracy remains unmeasured.

## Extended role refinement (experimental)

`scripts/refine_roles.py` uses local background contrast to preserve green/yellow kit evidence, fits multiple special-role prototypes from detector outputs, and uses short track-local history with explicit abstention. It keeps source detection rows and uses namespaced cached tracking IDs. The first full-recording evaluation recovered special roles but substantially reduced outfield recall and team coverage. Retain original detector roles and team classification as the working baseline. See the December 24 progress entry.

## Phase 3B role and spatial implementation

`scripts/map_pitch.py` verifies the Phase 3A cache against Phase 1/2 provenance and each original tracking observation, preserving all previous fields. Keeper role evidence (detector labels and fixed color reference) abstains from team voting, clears outfield vote history and informs a short track-local memory. Conflicting role evidence remains uncertain. The keeper team is unknown; role and team are distinct fields.

A source-specific manual calibration JSON records frame/sampling geometry, circle pixels and holdout checks. A projective circle fit estimates the pixel-to-meter homography at frame 85. Optical flow with detection masking and robust adjacent-frame homographies propagates it through the pan; rejected transforms break the chain and failed nearby marking checks flag the estimate. This is an offline calibration with reference-dependent motion propagation. Camera cuts, large changes in scale and nonplanar background can invalidate it. Automatic semantic marking detection remains a candidate future stage.

`positions.csv` preserves measured box bottom-center in resized and source pixels, projected center-origin pitch meters, role/team hypotheses and independent bounds, extrapolation, clipping and calibration flags. Missing or unreliable geometry remains explicit. Nominal field dimensions (105 × 68 m, 9.15 m circle) are assumptions; orientation is relative to the calibration view. No attacking direction is inferred. Store frame-level matrices and quality separately for repeatable coordinate transforms. The overhead template visually distinguishes extrapolated/clipped points and withholds outside/unreliable points while retaining their CSV rows. See the progress tracker for numerical diagnostics and limitations.

## Phase 4.5 tracking reliability follow-up

The extended cache shows fragile anonymous identities over 317 seconds despite intact box provenance. The proposed stage boundary remains detector observations → tracker association, with an optional independent per-detection appearance-feature cache keyed by detection run/hash, detector row, crop geometry, encoder weights, model version and preprocessing. Provide original sampled images for global motion compensation. The installed BoT-SORT and Deep OC-SORT implementations accept cached boxes and supplied embeddings. The approved experiment runner supports A, B, C and D with identical sampled cache inputs and run-local identifiers. It records effective buffer duration, source row correspondence, per-variant suppression decisions, actual GMC warp instrumentation, progress, optional rendering and association diagnostics. The appearance stage uses explicit FP32 MPS/CPU, strict checkpoint coverage and hashed per-detection feature caches. Manual reference-label packages and a TrackEval adapter support independent quality evaluation. The owner ran nine short-window native motion-only variants and D with SoccerNet OSNet features on MPS. C and D show mixed but promising descriptive continuity signals. The sandbox still blocks native execution. A short appearance/proximity sweep is prepared using cached features; direct counts of appearance-influenced assignments are not yet implemented. Full-length comparisons remain pending. See [tracking experiments](TRACKING_EXPERIMENTS.md). Calibrated team, role and pitch cues remain future independent soft constraints; the extended clip has not been imported into the Phase 4 database.

## Quality gates

- Verify timestamps, source-offset mapping and overlay alignment visually.
- Compare detection to manually labeled frames (IoU-based matching, class precision/recall); use ID switches and track fragmentation on visible trajectories.
- Check team labels on representative crops; leave ambiguous cases unknown.
- For homography use at least four non-collinear known points and verify holdout landmarks in meters. Reject poor calibrations; moving cameras need recalibration.
- Compute metrics only on eligible observations with documented coverage and validate against hand calculations or reference tracking. Keep the report linked to source evidence.
