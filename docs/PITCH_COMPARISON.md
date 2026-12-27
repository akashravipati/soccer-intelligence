# Dense calibration comparison on the extended pilot

## Current result

Keep the frozen PnLCalib dense video as A. The [initial pilot](PITCH_PILOT.md) ran natively with 279 new MPS prediction pairs. Dense covered 94/279 frames (33.69%) and the old sparse variant covered 132/279 (47.31%). The owner judged dense visually better when available and found frequent misalignment in both. Neither is approved for tactical use. The new B is Roboflow dense, distinct from the original sparse B.

## Reproduce

From native macOS Terminal, in the existing ARM64 environment with Ultralytics 8.4.254, Torch 2.16.0, OpenCV 5.1.0.95, NumPy 2.5.5 and gdown 7.0.1 installed. No PnLCalib inference, player detection, appearance or tracking rerun is needed.

```bash
cd /Users/akashravipati/Projects/soccer-intelligence
.venv/bin/python scripts/rf_pitch_model.py && \
  PYTORCH_ENABLE_MPS_FALLBACK=0 .venv/bin/python -u scripts/compare_pitch.py
```

The first command requests only the official Drive asset and checks its container before saving. Subsequent invocations validate the local SHA-256. The second command verifies the actual loaded architecture and MPS execution, measures and renders B, and reads A. It refuses to replace completed comparison results. Rerun the same command after interruption to reuse completed frames. For a later metrics-only replay use `.venv/bin/python scripts/compare_pitch.py --no-video` once with an unused `outputs/pitch-comparison-review-25s/` directory.

```bash
open outputs/pnl-pilot-25s/A.mp4 outputs/pitch-comparison-25s/B.mp4
.venv/bin/python -m json.tool outputs/pitch-comparison-25s/B/metrics.json
```

Both videos use 120–145 seconds of `data/match_extended.mov`, [1339,1618) at 11.158771 samples/s. Read gold projections against original paint. Cyan marks show eligible detections. The overhead graphic uses temporary D IDs and baseline teams. Invalid estimates leave positions blank. For SQLite import use the [pilot ETL arguments](PITCH_PILOT.md#optional-sqlite-import-after-review) with the mapping and config directories pointing to `outputs/pitch-comparison-25s/B` for Roboflow. Automatic runs require schema v2.

The restricted shell failed to resolve drive.google.com, and importing Torch aborted with an Xbyak error. Roboflow file availability, actual hash, loaded architecture, device execution, metrics and video remain pending. Synthetic results are excluded from the comparison.

## Audit of A

Run `outputs/pnl-env/bin/python scripts/audit_pnl.py` to check the complete native caches against the local pinned CPU solver. The audit checks the original code fingerprints, source and parent rows, checkpoint hashes, per-frame cache checksums, native device records and dense video readback. It writes `outputs/pitch-audit-25s/audit.json` and requires the completed native pilot. It imports the geometric routines without running Torch inference.

| Stage | Evidence |
|---|---|
| Input | Compared adapter with upstream inference.py. Both convert BGR to RGB FP32 [0,1], resize to 960 × 540 using bilinear antialiasing and use no mean/std transform. The pilot starts from the shared 1920 × 1074 sampling image. No fresh tensor-level equivalence test here. |
| Decoder | Same last-channel removal, 2× peak coordinate scale, one-based IDs, thresholds 0.3434 and 0.7867. Both line endpoints must pass. Zero accepted lines across all 279 frames, median two keypoints. Subthreshold heatmaps were never saved. |
| Geometry | With no retained lines, upstream completion sorts and normalizes x/960 and y/540. The audit replays all cached points using a shared upstream FramebyFrameCalib with line refinement. All 106 solutions matched and 173 returned no solution. Elevated corners 12, 15, 16 and 19 stay out of plane diagnostics. |
| Coordinates and overlay | Centered 105 × 68 m assumption, x right, y near side, ground z = 0. Projecting 713 direct ground correspondences in 94 accepted frames with the official pinhole formula agreed with the inverse saved mapping to under 5 × 10⁻¹¹ px. Round trips recovered the world inputs. Raw and rendered views checked visually, including 1352 and 1604. No confirmed adapter or drawing bug. |

### What failed

- Of 185 rejected frames, 173 lacked four direct ground points, five had invalid cameras, three failed orientation/scale, two failed the paint gate and two failed reprojection.
- On 58/94 accepted frames all direct ground detections were within the central ±10 m square. On 72/94 no landmark outside that square fit within 24 px. A plausible circle fit gives weak constraints away from midfield.
- On 18/94 accepted frames at least one predicted landmark missed its own projection by over 100 px. Ten of these still received moderate confidence. The original inlier-fraction, median and generic white-paint gates can overlook spatially concentrated errors.
- At 143.74 s (frame 1604), six center points fit within 6 px while landmark IDs 14 and 22 disagreed by 716 and 430 px. The visible penalty-area corner appears near predicted ID 22, whose official meaning is a goal-area corner. This is evidence of a likely semantic error. At frame 1474 the inferred left post ID 13 lies near the opposite post in the raw image. These are visual diagnoses, not verified model error counts.
- The absence of accepted lines prevents line-assisted recovery here. The reason for the low endpoint confidence remains open. Camera-model mismatch, virtual pan/stitching, venue geometry and distortion are possible additional causes. No threshold changes to A.

| Approximate scene window, sampled indices | Valid A |
|---|---:|
| Opening midfield 1339–1372 | 32/34 |
| Partial right 1373–1419 | 0/47 |
| Midfield pan 1420–1477 | 53/58 |
| Left end 1478–1551 | 0/74 |
| Return pan 1552–1585 | 0/34 |
| Right end 1586–1617 | 9/32 |

These are descriptive windows informed by the footage and failure runs. They do not isolate the causal effect of pan speed. The longest missing run lasted 108 samples, about 9.68 seconds.

### Checks independent of network landmarks

187 approximate image readings on 18 selected original frames are local in `outputs/pitch-audit-25s/markings.json`. They are held out of fitting and gating. Each point is read on a 960 × 537 preview cropped from y = 150, mapped back to 1920 × 1074. Compare each reading to its **named** projected feature, using distance to the segment or arc, or Euclidean distance to an intersection, penalty-area corner or post base. Projections outside the image still count. A feature behind the camera is flagged separately. The 10 px tolerance is descriptive. These sparse, clustered observations are subject to reading error, particularly on distant features. They do not establish absolute metric accuracy.

| A, 11 accepted review frames, 128 readings | Median px | Within 10 px |
|---|---:|---:|
| Center circle | 2.54 | 49/50 |
| Halfway line | 3.56 | 24/31 |
| Circle/halfway intersections | 4.41 | 15/17 |
| Penalty arcs, area corners and post bases | 120.77 | 6/30 |

The accepted-frame median of model-landmark median residuals is 2.69 px and generic paint distance is 4.00 px. These internal measures miss severe distant misalignment. Adjacent camera versus propagated-grid disagreement has median 0.62 m and p95 4.24 m across 79 pairs. Of 3,688 outfield or keeper observations, 1,332 mapped and one was outside. Adjacent unclipped in-bounds player/keeper displacement has median 0.58 m, p95 2.51 m and maximum 18.16 m per sample. It mixes camera error, movement and track changes. Bounds alone give little assurance.

Dense compute estimate 119.48 s including 110.63 s prediction (98.74 s forward), 3.14 s solver and 5.48 s paint. MPS driver memory peaked at 3.80 GB sampled. The original dense+sparse joint wall time was 171.70 s and process peak RSS 1.58 GB. These joint numbers are not isolated dense measurements. MPS allocation and RSS overlap.

## Roboflow design and review

The [official setup](https://github.com/roboflow/sports/blob/main/examples/soccer/setup.sh) lists [football-pitch-detection.pt](https://drive.google.com/uc?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf). The [soccer README](https://github.com/roboflow/sports/tree/main/examples/soccer) identifies the YOLO models as AGPL-3.0. The [Sports library](https://github.com/roboflow/sports) is MIT, [Universe dataset](https://universe.roboflow.com/roboflow-jvuqo/football-field-detection-f07vi) lists CC BY 4.0, and [Ultralytics](https://www.ultralytics.com/license) has separate AGPL/enterprise terms. Keep local. Review obligations separately before distribution or network use. No official checksum was found. ZIP CRC, pose metadata and a locally recorded first-download hash detect corruption and subsequent change, without independently authenticating the first download.

The [training tutorial](https://roboflow.com/blog/camera-calibration-sports-computer-vision) describes YOLOv8x-pose and square stretching. Checkpoint loading requires restricted loading, YOLOv8-style backbone, single-class Pose head and 32 × 3 keypoint output. Record scale, channels and parameter count. Require MPS availability, predictor/backend/parameter agreement and an actual MPS input and output through the native model hook with automatic fallback disabled. CPU handles geometry.

- Stretch to 640 × 640, undo each axis independently, retain all per-pose scores and all 32 triples per returned instance. Use the top pitch pose at confidence ≥0.25 and landmarks >0.50 away from clipped edges. Follow [Sports vertex order](https://github.com/roboflow/sports/blob/main/sports/configs/soccer.py) on the same nominal 105 × 68 m template as A. Use 16.5 m penalty depth and 40.32 m width. Keep the repository's goal-area half-width convention for inner penalty-edge IDs 11/12/19/20. Check their semantics visually against arc intersections if they cause systematic errors.
- Fit world-to-image with 12 px RANSAC, require five inliers and ≥65% consensus, spread and non-collinearity after dropping any one support point. Check depth, orientation, local scale and the original paint gate. Invert for player positions. The fifth inlier requirement excludes minimally determined four-point solutions, including circle-only sets. Report coverage loss. Different solvers and gates make this a pipeline comparison.
- Raw and geometry caches are separate under `outputs/pitch-cache-25s/roboflow/`. The config records exact paths. `outputs/pitch-comparison-25s/comparison.json` contains per-method metrics and diagnostics including the common accepted subset, common adjacent-pair stability and scene windows. Use common-frame named features first, then review unique acceptances, outages, plausibility and cost. Missing private readings are explicitly reported. The two methods' forward timers use different instrumentation. Compare stage estimates with full wall time and memory caveats intact.

Do not choose a baseline on coverage alone. If B is also spatially unreliable, prioritize checking landmark semantics and requiring agreement in distinct visible pitch regions before attempting denser inference or temporal smoothing. Stop at the pilot review.
