# Automatic pitch calibration pilot

**Status on December 24** — The owner completed this original run on native MPS. Dense covered 94/279 and sparse 132/279. Both failed the visual spatial review. Preserve this run. Use the [new comparison instructions](PITCH_COMPARISON.md) for Roboflow. The setup below is historical.

## Original run from native macOS Terminal

Use the existing ARM64 Python 3.13.5 installation, project .venv interpreter, uv, Git and curl. All commands start at the project root. Setup creates or completes the separate outputs/pnl-env, keeping the player pipeline and Conda unchanged.

```bash
cd /Users/akashravipati/Projects/soccer-intelligence
bash scripts/setup_pnl.sh && \
  PYTORCH_ENABLE_MPS_FALLBACK=0 outputs/pnl-env/bin/python -u scripts/calibrate_pilot.py --device mps
```

The first invocation requires network access for missing packages, the pinned repository and about 506 MB of checkpoints. Rerun the same command after an interrupted run. Completed per-frame evidence files are verified and reused. A successful final directory is immutable to the runner. For a later diagnostic replay use a fresh directory and suppress more videos with `--no-video --output outputs/pnl-review-25s`. If native MPS fails, preserve the traceback. An explicitly requested CPU diagnosis after setup is `outputs/pnl-env/bin/python -u scripts/calibrate_pilot.py --device cpu --no-video --output outputs/pnl-cpu-25s`. It has a separate cache and incurs new inference.

```bash
open outputs/pnl-pilot-25s/{A,B}.mp4
for f in outputs/pnl-pilot-25s/{comparison,A/metrics,B/metrics}.json; do
  outputs/pnl-env/bin/python -m json.tool "$f"
done
```

## Model and rights

- Gutiérrez-Pérez and Agudo, [PnLCalib](https://github.com/mguti97/PnLCalib/tree/8c87391d6f4ea40c5e4d65e61529916c7a49ce62). Clean detached checkout in `.cache/PnLCalib` at `8c87391d6f4ea40c5e4d65e61529916c7a49ce62`. The [upstream license notes](https://github.com/mguti97/PnLCalib#license) specify GPL-2.0-or-later for code, MIT for Microsoft HRNet derivatives and separate terms for SoccerNet evaluation code, which the adapter does not import. Preserve copyright, notices and applicable source obligations when distributing integrated software. Keep recording rights and private derived data separate.
- Official single-view [SV_kp](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_kp) and [SV_lines](https://github.com/mguti97/PnLCalib/releases/download/v1.0.0/SV_lines) from v1.0.0. Attribute the authors and paper, link [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and disclose changes when sharing weights. No model modifications planned.
- Verified local SHA-256 values in `models/pnl/manifest.json` against both downloaded files. SV_kp is `7ea78fa76aaf94976a8eca428d6e3c59697a93430cba1a4603e20284b61f5113`. SV_lines is `d72f4ed71734a2e3df9fa084f666e9b8adaef21bf69bac8952d6d3f970ff7455`. Neither upstream asset supplied a digest. These pin the owner's original HTTPS downloads locally.

- [Pinned environment](../configs/pnl-requirements.txt) includes Torch 2.16.0, torchvision 0.29.2, NumPy 2.5.5, OpenCV 5.1.0.95, SciPy 1.18.1, PyYAML, Matplotlib and Shapely. The native pilot used Shapely 2.1.2. Upstream training, benchmarking and CUDA packages are excluded.
- [Inference contract](https://github.com/mguti97/PnLCalib/blob/8c87391d6f4ea40c5e4d65e61529916c7a49ce62/inference.py) uses RGB FP32 in [0,1] resized to 960 × 540. Two HRNet-W48 models output 58 and 24 channels including background. Require all parameters, buffers, inputs and both outputs on the specified device. MPS timings synchronize around forward calls. CPU handles resizing, peak extraction, line completion, OpenCV/SciPy camera estimation and refinement, validation, motion, mapping and video. Both networks passed the native MPS checks.

## Experimental contract

Only `data/match_extended.mov`, SHA-256 `c89e9c1f287e54661a48eb7017eaa8e9dde4dfdc61ce86bdcb86ae0cc4a799e5`. Sampled indices [1339,1618), 279 samples starting at 119.995 s, stride 3, 11.158771 FPS. The decoder grabs earlier frames for stream alignment. Only the pilot is analyzed. Reuse phase1-extended, team-pilot-tracking-25s/D and team-pilot-classification-25s. No player models or association rerun. Preserve all 3,829 tracking rows including officials, uncertain teams and special roles. Unassociated boxes help mask motion and paint, and lack D observations.

Raw detected points and line endpoints retain confidences after upstream thresholds 0.3434 and 0.7867. Under `outputs/pitch-cache-25s/<fingerprint>/`, `raw/` contains network pixels, `camera/` stores estimated parameters or failure and direct correspondences. Cache keys bind the source, sample, code, device, versions and weights. Motion has its own checked cache. Final matrices are stored per configuration. Changing downstream gates allows replay without model recomputation.

**A** independently creates a camera per frame with line refinement. Convert the estimated projection K R [I | −C] to an image-to-ground homography by inverting columns 0, 1 and 3. Ground z = 0. The assumed 105 × 68 m template uses centered metres, x positive toward image right and y toward the near touchline. Camera z is negative. The center circle radius is assumed 9.15 m. No verified venue dimensions, distortion correction, attack direction or persistent athlete identity. The 1920 × 1074 observations preserve source-pixel equivalents for 2080 × 1164.

Initial gates are hypotheses. Require plausible pose, scale, positive depth, finite matrices, four well-spread direct ground landmarks excluding elevated goal corners, inlier hulls ≥15 m² and ≥0.3% image area, median residual ≤12 px and ≥65% within 24 px. Compare projected field markings against local brightness and desaturation over turf outside detection masks. Require 25 samples, ≥35% within 10 px and median ≤20 px. Faint paint, turf texture, shadows and partial visibility can cause both false rejection and false support. Confidence is ordinal. Moderate requires a fresh accepted camera, six inliers and ≥65% paint support. Other accepted estimates are low confidence.

**B** requests the same cached automatic estimate every 11 samples after a successful anchor, 26 nominal requests. It propagates forward using H_previous × inverse(previous-to-current motion). Sparse decisions cannot read intervening dense estimates. Request earlier on failed motion, median motion >75 px, local scale change >2%, or failed paint check. On rejection withhold coordinates, discard the anchor and retry every three samples. Failures are never backfilled. The two methods share inference to avoid duplicate work. A and B use identical votes and detector bottom centers.

## Evaluation and review gate

- Each directory A or B contains `positions.csv`, `calibration_frames.csv`, `homographies.json` (index zero maps to frame 1339), `calibration.json` and `metrics.json`. Frame validity and motion acceptance are separate. Out-of-bounds positions remain unclamped. The inherited twice-circle-radius flag measures distance from center only and does not describe automatic landmark extent.
- Compare coverage, rejection reasons, missing runs, recovery and player-only outside rates. Conditions split out pan, scale change, few points and missing lines. Look for false acceptance, particularly in partial views. Inspect gold projected lines against real paint and cyan detected evidence. Sparse flow-only frames display no new network detections. The overhead panel is blank of players on failures. Verify orientation and pitch side throughout each pan.
- Reprojection and paint residuals are internal checks. Adjacent same-track displacement mixes real motion, identity breaks and calibration noise. Flow disagreement compares fresh solutions against propagation on a common screen grid. Reset disagreement measures accumulated discrepancy before a new accepted anchor. Inspect B versus A by age especially between anchors. Shared anchors trivially agree. Neither configuration provides ground truth.
- Approximate visual readings at frames 1395, 1551 and 1562 were selected before inference. Check radial distance to the circle and the two halfway intersections where visible. These image observations are independent of model output, share underlying scene features and assume regulation geometry. Partial occlusion and pixel reading errors limit precision. For a stronger check, freeze parameters, inspect additional unambiguous penalty-box corners or halfway intersections on held-out frames, exclude ambiguous readings and report residuals by near/far region with ±3 px sensitivity. A visible line constrains only perpendicular distance. Confirm venue dimensions before absolute distance claims.
- Per-method compute estimates sum requested prediction time (including forward), solver, paint, decisions, mapping and B motion. The 90-minute estimate assumes similar difficulty and request rates. It excludes startup, decoding, cache I/O, visualization and other CV stages. `comparison.json` contains actual joint elapsed time including validation, rendering and readback, cache misses and shared peak process RSS. Sampled MPS driver allocation is a separate indicator, not additive on unified memory. Neither separate cold wall-clock runs nor isolated memory peaks have been measured.
- Prefer B only if inspection and held-out checks support similar spatial reliability and recovery with meaningful savings. Prefer A if B shows sustained drift and A remains credible. With weak evidence in both, investigate raw detections, pose and paint rejection separately before a fallback. No longer run or tactical features before owner review.

## Reproduce local checks

```bash
outputs/pnl-env/bin/python scripts/pitch_pilot.py
outputs/pnl-env/bin/python scripts/check_pitch_flow.py
PYTHONPATH=scripts PITCH_LOCAL_TEST=1 .venv/bin/python -m unittest discover -s tests
node --test tests/test_person_annotation_ui.js
```

Motion was checked against direct 11-step SIFT descriptor matches on masked lower turf, ratio <0.75 and separate 3 px RANSAC. All 25 pairs met the minimum count and spread checks, with 30–204 inliers per pair. Median pair displacement was 123.47 px, maximum 553.71 px. Median, p95 and maximum of pair median endpoint errors were 0.45, 0.89 and 0.97 px. This diagnostic shares the footage, covers only matched texture and cannot bound player error. See `outputs/pitch-cache-25s/flow_audit.json`.

## Optional SQLite import after review

Use a fresh local schema v2 database. Both mappings share one detection, tracking and classification lineage. The importer validates the existing source CSV for provenance without running video processing.

```bash
for k in A B; do
  .venv/bin/python scripts/import_experiment.py \
    --database outputs/pnl-pilot-25s/pilot.sqlite --match-key extended \
    --phase1-dir outputs/phase1-extended --phase2-dir outputs/team-pilot-tracking-25s/D \
    --phase3a-dir outputs/team-pilot-classification-25s \
    --phase3b-dir "outputs/pnl-pilot-25s/$k" \
    --calibration "outputs/pnl-pilot-25s/$k/calibration.json" || break
done
```
