# Soccer Intelligence

A local-first soccer video intelligence project by a Purdue undergraduate studying Data Science and Applied Statistics, drawing on semi-professional refereeing experience.

## Full-recording tactical calibration

Run `bash scripts/run_full_pitch.sh` in native Terminal (existing caches and PnL environment required). The resumable pipeline produces `outputs/full-pitch/playback.m4v`, a frame-status/position report, 30-second coverage summaries and a targeted manual editor when needed. Geometry outside independently checked intervals is provisional or rejected. See [checkpoint](docs/SESSION_CHECKPOINT.md) for the refinement command and current validation status.

## Hybrid tactical pitch pilot

Open the synchronized 120–145 s review with `open outputs/hybrid-pitch-review-25s/playback.m4v`. The original footage and estimated pitch positions share a single video timeline with native playback, pause and seeking. Calibration failures withhold the dots. Dimensions are nominal 105 × 68 m.

For more accurate references, open `outputs/hybrid-reference-editor/editor.html`, refine the painted feature readings and download JSON. The existing PnL environment provides SciPy 1.18.1 for the fit. Run from the project root:

```bash
outputs/pnl-env/bin/python scripts/prepare_calibration_editor.py
outputs/pnl-env/bin/python -u scripts/hybrid_pitch.py --manual ~/Downloads/pitch-references.json --output-dir outputs/hybrid-pitch-refined
open outputs/hybrid-pitch-refined/review.mp4
```

The runner also accepts the original readings if `--manual` is omitted. Review the gold marking overlays and frame-level failure reasons before trusting coordinates.

## Full recording dashboard

Open the offline report with `open outputs/extended-shape/dashboard.html`. It covers all 317.06 s at 11.1588 FPS. Drag the timeline, switch between individual frames and trailing five-second means, or jump to the next keeper observation sequence. The camera plot always shows one sampled frame. It starts near 125 s, inside the reviewed pilot. Shape, centroids and spread are **perspective-dependent image-space measurements**.

From the project root in the existing Mac environment, run the following to resume missing stages or verify a completed report.

```bash
bash scripts/run_extended.sh
open outputs/extended-shape/dashboard.html
```

This uses the existing encoder environment, OSNet weights, pilot embeddings, fixed team model, cached extended detections, goalkeeper features, goal views, original recording and ten-frame package. It creates no video. For a new report from completed caches, choose a fresh directory with `.venv/bin/python scripts/extended_shape.py --output-dir outputs/extended-shape-review`. See the [data definitions](docs/ARCHITECTURE.md#full-recording-analysis) and [validation results](docs/PROGRESS_TRACKER.md#december-27--full-recording-analysis). Continuous tracking preserved four of five labeled keeper roles and teams.

## Visible team shape

The first analytics module covers 120–145 s of the extended recording. View the keeper-aware video with `open outputs/team-shape-keepers-25s/visible_shape.mp4`. Blue and red are the baseline team clusters. Solid dots contribute to the centroid and convex hull. Hollow rings show excluded player observations. Gray means unknown team. The timeline counts assigned observations including uncertain assignments.

A diamond marks a goalkeeper. The label gives the estimated defending team, end and confidence. In this recording Team 1 (blue) defends left and Team 2 (red) defends right. The keeper kits are green and gray respectively. Unknown affiliations stay white. All keeper rows are excluded from outfield counts and geometry.

The keeper pass uses cached goal views, role features, tracks and team votes. It scored both role and team correctly on 5/5 labeled keepers in the [development sample](docs/PROGRESS_TRACKER.md#december-27--goalkeeper-roles-and-defending-teams). Run `.venv/bin/python scripts/team_shape.py --keeper-context --output-dir outputs/team-shape-keepers-25s-rerun` with the existing local caches, source and ten-frame annotation package. Inspect `keeper_evaluation.json` for the comparison and `keeper_evidence.json` for decisions. In `players.csv`, read `final_role` and `final_team` for the overlay, and `class` and `baseline_aggregated_team` for the original predictions.

For the detector-only role baseline, run `.venv/bin/python scripts/team_shape.py` from the project root with the cached D-p10-a80 and baseline team runs present and an unused `outputs/team-shape-25s/` directory. It preserves completed results. The folder also contains `frames.csv` (counts and coverage), `teams.csv` (centroid, spread and hull per team per frame), `players.csv` (role-aware labels, estimated feet, centroid offsets and exclusions) and `summary.json` (provenance, totals and timing).

Measurements describe the visible camera image and depend on perspective, crop and zoom. They cannot establish physical distances or verified formations. Calibration experiments are paused. Dense PnLCalib remains the preferred experimental model. Its coordinates are excluded. See [measurement definitions](docs/ARCHITECTURE.md#visible-team-shape).

## Goal

Demonstrate actionable, evidence-backed match analysis to the Purdue women's soccer coaching staff and earn an opportunity to contribute as a data analyst. The long-term product combines interactive footage review with automated tactical reporting. A secondary goal is a technically credible portfolio and independent learning.

## Initial MVP proposal

Process a short, authorized soccer clip locally, show player tracks and a simple pitch view where calibration is dependable, and demonstrate one quantified tactical pattern with timestamped video evidence across several reviewed examples. Start with pretrained detection and lightweight tracking. Use SQLite for reproducible analytical queries.

## Status

Phase 1 detection experiment completed on 2026-12-23 using the owner's normal Terminal. Native ARM64 Python 3.13.5 and PyTorch MPS successfully processed 100 sampled frames of soccer footage (10.01 seconds) in 17.49 seconds, producing a verified annotated video and 1,324 detection rows. The restricted Codex terminal still aborts during PyTorch import. CPU comparison and labeled accuracy evaluation remain untested. Phase 1 was committed and pushed by the owner (local main tracks origin/main at `32f1a11`). Phase 2 completed on the same cached 100-frame clip: ByteTrack produced 24 run-local IDs and 1,089 matched rows, with 0.059 seconds of CPU association time. The owner's qualitative review found generally consistent visible-player IDs, with persistent background errors. Phase 3A team classification completed on the newer 114-frame match clip; Phase 3B goalkeeper refinement and manual moving-camera pitch mapping completed on that same clip. Phase 4 SQLite integration and repeatable ETL completed using both clips. Phase 4.5A investigated the extended 317-second ByteTrack baseline and soccer-specific tracking/ReID options. Visible outfield summaries are available for the 25-second pilot. Identity scoring remains deferred. Automatic calibration is paused. The [10-frame person evaluation](docs/PROGRESS_TRACKER.md#ground-truth-evaluation) is complete.

See [Progress tracker](docs/PROGRESS_TRACKER.md) for the current gate.

## Phase 1 local experiment

Use the native Python environment at `.venv`. The following commands are intended for a Terminal with internet access. They install dependencies only in the project environment and acquire one pretrained model and one short clip. These packages were installed successfully by the owner. Their installed versions and runtime verification are recorded in the progress tracker.

```bash
cd /Users/akashravipati/Projects/soccer-intelligence
test -d .venv || uv venv --python /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 .venv
uv pip install --python .venv/bin/python torch==2.16.0 torchvision==0.29.2 ultralytics==8.4.254 opencv-python==5.1.0.95 gdown==7.0.1
mkdir -p models data
.venv/bin/gdown 'https://drive.google.com/uc?id=17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q' -O models/football-player-detection.pt
curl -fL 'https://upload.wikimedia.org/wikipedia/commons/b/ba/Amateurfu%C3%9Fball_Torschuss_von_oben.webm' -o data/soccer_sample.webm
```

Verify the original clip with `shasum -a 1 data/soccer_sample.webm` (expected `0b2eb0e6537ac8af748ae88b7eeaaeac39cd43d5`). Check the fallback video's source and attribution in [Research](docs/RESEARCH.md). The preferred dataset for a subsequent labeled evaluation remains SoccerTrack v2. The Roboflow model is published under AGPL-3.0.

Run each device separately using the same defaults (10 seconds, approximately 10 sampled FPS, 1280 inference size, confidence threshold 0.25, FP32).

```bash
.venv/bin/python scripts/detect_clip.py --source data/soccer_sample.webm --model models/football-player-detection.pt --device mps --output-dir outputs/phase1-mps
.venv/bin/python scripts/detect_clip.py --source data/soccer_sample.webm --model models/football-player-detection.pt --device cpu --output-dir outputs/phase1-cpu
```

Each successful run publishes an annotated MP4, a CSV of frame-level boxes and confidence, and a metrics JSON with checkpoint/source hashes, device, package versions, timing and memory readings. An existing output directory is rejected to preserve previous results; choose a new name for a rerun. MPS runs verify the actual predictor/backend and the model parameters before inference and after prediction, fail explicitly on mismatch, and print the verified device on the first frame. CPU runs require a functioning PyTorch import too. The annotated video is silent. No tracking is performed. License and attribution for the input and modified video are documented in Research.

The verified MPS run is available locally:

```bash
open outputs/phase1-mps/annotated.mp4
```

The run recorded 6.32 prediction FPS, 5.72 processing FPS and 1.26 GiB peak process RSS. It produced 1,309 player, 12 ball, 3 referee and zero goalkeeper boxes. These are retained per-frame predictions, with repeated instances and false positives. The absence of goalkeeper output and sparse ball output do not establish recall. Confidence describes retained prediction scores; evaluate precision and recall separately using ground-truth boxes.

See [Phase 1 benchmark and evaluation](docs/PROGRESS_TRACKER.md#phase-1-benchmark-and-evaluation--verified-2026-12-23) for full results, confidence distributions, representative errors, and the estimated processing time for 90 minutes of footage (~157 minutes at observed throughput).

## Phase 2 player tracking experiment

Reuse a completed detection run's detections, video, and checkpoint. The installed Ultralytics ByteTrack implementation (CPU Kalman prediction and IoU-based assignment) consumes those cached detections directly. Source/checkpoint SHA-256, class counts, frame alignment, verified frame count, recorded device, and sampling/duration relationships are checked before association. Video resolution, frame counts, FPS, stride and duration come from each run; the original baseline remains unchanged. This avoids decoding/inferencing footage again for detection and holds the inputs constant for comparison. Ball boxes stay in Phase 1 data; the initial tracker takes human-role predictions (player, goalkeeper and referee).

Run in the normal project Terminal because importing the Ultralytics tracker also imports PyTorch, which aborts in the restricted Codex terminal. The native assignment library `lap` is the single additional dependency.

```bash
uv pip install --python .venv/bin/python lap==0.5.14
.venv/bin/python -u scripts/track_clip.py --phase1-dir outputs/phase1-mps --output-dir outputs/phase2-bytetrack
```

For the new match footage already processed in `outputs/phase1-match/`, reuse the cache without invoking YOLO:

```bash
.venv/bin/python -u scripts/track_clip.py --phase1-dir outputs/phase1-match --output-dir outputs/phase2-match
```

The new cache's 114 frames (11.3805 sampled FPS) passed validation. The new native ByteTrack run still requires normal Terminal execution. Existing output paths are rejected. The tracker configuration remains fixed across clips, including the lost-track buffer of ten sampled frames (its duration in seconds therefore varies with the clip's sampling rate).

The verified baseline run in `outputs/phase2-bytetrack/` contains:

- `annotated.mp4` — native ByteTrack IDs and class/score overlay.
- `annotated_filtered.mp4` — same tracks with IDs observed fewer than three times hidden retrospectively (no movement threshold).
- `tracks.csv` — raw matched records, output/source frames, timestamps, run-scoped track IDs, detector classes/confidence, tracked box plus corresponding Phase 1 bounding box/detection row and temporal-filter flag.
- `track_summary.csv` — observed frame counts, first/last frame, durations, gaps, predicted classes and center span for visual review.
- `metrics.json` — detection provenance, tracker configuration, counts, continuity and timing.

Open the output videos with `open outputs/phase2-bytetrack/annotated.mp4` or `open outputs/phase2-bytetrack/annotated_filtered.mp4`. Choose a new output directory to rerun. Raw Phase 1 and Phase 2 outputs are preserved. Association timings describe the CPU tracking stage; the combined serial detection-plus-association estimate is calculated from measured Phase 1 prediction time and measured tracking time. The separate two-video rendering cost is reported. IDs represent anonymous track hypotheses; ground-truth tracking accuracy remains unmeasured. The raw baseline retained 1,089 of 1,312 human-role boxes (83.0% association yield), and all 100 frames contained tracks. The three-observation filter retained 22 of 24 IDs and 1,086 boxes, including persistent grass and goalpost errors; short visible-person observations were also removed. Keep the raw baseline for future comparisons. See [Phase 2 benchmark and evaluation](docs/PROGRESS_TRACKER.md#phase-2-benchmark-and-evaluation--verified-2026-12-23).

The detection runner's ten-second duration, target sampling FPS, inference size and confidence threshold are configurable CLI defaults. The detector currently fixes FP32 precision, NMS IoU 0.7, a maximum 1920-pixel long edge for annotated output, and an integer frame stride. Timestamps approximate source time from reported FPS/frame index (variable-frame-rate exact timestamp support is deferred). CPU and MPS are the supported execution devices. The detector imposes no fixed 100-frame count. These settings were reviewed and left unchanged to preserve the baseline.

Run the tracking cache regression tests without PyTorch inference:

```bash
PYTHONPATH=scripts .venv/bin/python -m unittest discover -s tests -v
```

## Phase 3A — Team classification

The newer match footage has visually distinct red and dark/navy-white kits. The classifier reuses verified `outputs/phase1-match/` and `outputs/phase2-match/`, crops jerseys from original unannotated source frames, and fits one two-cluster K-means model over representative samples using OpenCV and NumPy. No detector or tracker reruns or new dependencies were needed. The complete calibration window is used to fit the fixed centers; voting only uses accepted observations through the current frame. Team labels are arbitrary within this experiment (T1 = dark/navy, T2 = red), not named teams or individual identities.

Verified baseline:

```bash
open outputs/phase3a-match/annotated.mp4
open outputs/phase3a-match/jersey_samples.png
open outputs/phase3a-match/cluster_features.png
```

| Artifact | Contents |
|---|---|
| `team_predictions.csv` | All 1,679 matched observations, raw detector role, track/detection coordinates, crop quality, nearest cluster, accepted raw assignment, cumulative votes and majority, gated aggregate assignment, uncertainty/conflict |
| `annotated.mp4` | 114 frames, blue T1/red T2, gray unknown or detector-role labels; the asterisk indicates uncertainty |
| `jersey_samples.png` | Representative fit crops, labeled with sampled frame and track ID |
| `cluster_features.png` | LAB a*/b* projection, fixed centers, predictions and role-reference markers |
| `metrics.json` | Input hashes, fit configuration, centroids, agreement, consistency and timings |

For a fresh output directory, the reproducible command is:

```bash
.venv/bin/python -u scripts/classify_teams.py --phase1-dir outputs/phase1-match --phase2-dir outputs/phase2-match --output-dir outputs/phase3a-match-rerun
```

Among 1,410 player-coded observations, raw assignments cover 79.9%, and the gated cumulative vote covers 84.6%. There were six IDs with accepted votes for both teams. This demonstrates classification consistency and flags plausible track/crop conflicts; accuracy remains unmeasured. Keeper/referee classes are excluded from fitting and voting, but upstream role mistakes persist. See [Phase 3A evaluation](docs/PROGRESS_TRACKER.md#phase-3a--team-classification-verified-2026-12-23).

## Phase 3B — Goalkeeper roles and pitch mapping

This experiment reuses the newer match's detection, tracking and team caches. It keeps goalkeeper roles distinct and uses short track-local color/role evidence to suppress outfield assignments. Thirteen prior outfield assignments on keeper-evidence tracks were withheld. Seven detector goalkeeper observations and 65 goalkeeper candidates are exported separately; the role accuracy remains unmeasured.

A manual center-circle/halfway reference and robust optical flow estimate a moving-camera homography. The overhead pitch assumes 105 × 68 m and a 9.15 m center circle. Its dimensions and positioning error remain unverified. All 114 frames were processed, with 1,679 positions, 31 outside the assumed bounds and 799 flagged as extrapolated. Total CPU runtime was 4.35 s. Yellow field overlays are projected manual-reference geometry. Automatic pitch landmark model execution was blocked by unavailable weights and sandbox restrictions.

```bash
open outputs/phase3b-match/annotated.mp4
open outputs/phase3b-match/overhead.mp4
open outputs/phase3b-match/calibration_reference.png
```

The ignored outputs include `positions.csv` (original and refined roles/teams, pixel and pitch coordinates, reliability flags), `calibration_frames.csv`, `homographies.json`, `metrics.json`, and `overhead.png`. Magenta squares mark goalkeepers/candidates; hollow points indicate extrapolation or clipping. The CSV retains positions outside the nominal pitch and the overhead display excludes them.

Reproduce with the existing environment and a new output directory:

```bash
.venv/bin/python -u scripts/map_pitch.py --output-dir outputs/phase3b-match-rerun
```

See [Phase 3B evaluation](docs/PROGRESS_TRACKER.md#phase-3b--goalkeeper-roles-and-pitch-mapping-verified-2026-12-23). Phase 4 subsequently imported these outputs into SQLite. Tactical metrics await owner approval.

## Phase 4 — SQLite database and ETL

The local database `outputs/phase4/soccer.sqlite` contains both match samples and their existing processing runs, with 3,494 detections, 64 run-local track IDs, 2,768 matched observations, 1,679 team observations and 1,679 pitch positions. All original observations and quality flags are retained. Repeated imports insert zero rows. No computer vision experiments were repeated.

Import the original and newer caches (or repeat these exact commands to verify the database):

```bash
.venv/bin/python scripts/import_experiment.py --match-key original-sample --phase1-dir outputs/phase1-mps --phase2-dir outputs/phase2-bytetrack
.venv/bin/python scripts/import_experiment.py --match-key match-sample --phase1-dir outputs/phase1-match --phase2-dir outputs/phase2-match --phase3a-dir outputs/phase3a-match --phase3b-dir outputs/phase3b-match --calibration configs/match_sample_calibration.json --team-1-slot 1 --team-2-slot 2
```

Open and query the database with the installed SQLite CLI:

```bash
sqlite3 -readonly -header -column outputs/phase4/soccer.sqlite < sql/examples.sql
sqlite3 -readonly outputs/phase4/soccer.sqlite
```

The [database documentation](docs/DATABASE.md) explains the schema, keys, units, provenance and eight SQL examples. The database and execution outputs are Git-ignored. The schema and ETL code are project files. Tactical metric development awaits owner approval.

## Phase 4.5A — Tracking reliability research

The [25-second tracking and team pilot](docs/TRACKING_EXPERIMENTS.md#extended-recording-team-classification-pilot) and full-rate comparison are complete. Keep D-p10-a80 at 11.16 FPS with downstream team voting as the working baseline. The [local annotation guide](docs/PERSON_ANNOTATION.md) covers the completed 10-frame reference and its limitations.

The owner supplied `data/match_extended.mov` and existing `outputs/phase1-extended/` and `outputs/phase2-extended/`. The 317.06-second baseline has 3,538 sampled frames, 50,946 matched observations and 1,173 emitted track IDs (median six observations per ID). The owner observed frequent ID changes even for visible players. Review found a short lost-track retention window, unmatched high-confidence boxes, competing player/referee/goalkeeper predictions and substantial background motion during some pans. Track colors represent local track IDs and repeat periodically.

See [tracking reliability research, diagnosis and proposed evaluation](docs/TRACKING_RELIABILITY.md). The recommended next experiment is cached-detection BoT-SORT with camera-motion compensation and soccer-trained OSNet appearance, with a tuned ByteTrack control. Phase 4.5B was approved and the replay, appearance cache and manual evaluation tools are implemented. Frozen A, cross-role duplicate audit and independent motion diagnostics are verified. Nine native short-window motion-only runs and D with SoccerNet OSNet appearance features on MPS subsequently completed in the owner Terminal. C and D show mixed descriptive continuity results. The appearance/proximity sweep using cached features is complete. Full-length comparisons and labeled identity evaluation remain deferred. See [Phase 4.5B results, exact commands and pilot annotation workflow](docs/TRACKING_EXPERIMENTS.md). Physical pitch metrics remain deferred.

## Project documentation

- [Development instructions](AGENTS.md)
- [Product vision](docs/PRODUCT_VISION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Database and SQL learning](docs/DATABASE.md)
- [Tracking reliability research](docs/TRACKING_RELIABILITY.md)
- [Roadmap and success criteria](docs/ROADMAP.md)
- [Progress tracker](docs/PROGRESS_TRACKER.md)
- [Learning tracker](docs/LEARNING_TRACKER.md)
- [Dataset and model research](docs/RESEARCH.md)
