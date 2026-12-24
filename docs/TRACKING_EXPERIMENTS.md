# Phase 4.5B — controlled tracking experiments

## Controlled full-source FPS experiment

Compare the existing 11.158771 FPS D-p10-a80 replay with stride-one sampling at 33.476314 FPS. Both score exactly source frames [4017,4854) (25.003 s) and warm up from 3849 (5.018 s). Preserve resized 1920 × 1074 output geometry, YOLO FP32 MPS at imgsz 1280/confidence 0.25/IoU 0.7 and the same SoccerNet OSNet checkpoint/preprocessing. Full rate requires 1,005 new YOLO predictions and a matching appearance cache. Keep the native D thresholds and sparse optical-flow GMC. Use 99 lost-track updates instead of 33, preserving 2.957315 s, and EMA alpha `0.9**(1/3)` to preserve nominal smoothing over time; the native two-hit confirmation and per-update Kalman dynamics remain sampling-dependent. The diagnostic cadence is scaled to 30 updates. No new detector or tracker algorithm is introduced.

Run in the normal Terminal from the project root:

```bash
.venv/bin/python -u scripts/detect_clip.py \
  --source data/match_extended.mov --model models/football-player-detection.pt \
  --device mps --imgsz 1280 --confidence 0.25 --sample-fps 33.476313631489305 \
  --start-source-frame 3849 --end-source-frame 4854 --no-render \
  --output-dir outputs/fps-full-detections-25s

outputs/phase4.5b-encoder-env/bin/python -u scripts/cache_appearance.py \
  --phase1-dir outputs/fps-full-detections-25s --checkpoint models/osnet-soccernet.safetensors \
  --expected-sha256 "$(awk '{print $1}' models/osnet-soccernet.sha256)" --device mps \
  --start 0 --end 1005 --output-dir outputs/fps-full-osnet-25s

.venv/bin/python -u scripts/tracking_experiments.py run \
  --phase1-dir outputs/fps-full-detections-25s --configs D --start 168 --end 1005 \
  --pre-roll-seconds 5.018473713962691 --retention-seconds 2.957314867156586 \
  --high-threshold 0.50 --match-threshold 0.85 --gmc-method sparseOptFlow --gmc-check-every 30 \
  --proximity-threshold 0.10 --appearance-threshold 0.80 --appearance-alpha 0.9654893846056297 \
  --embeddings outputs/fps-full-osnet-25s --output-dir outputs/fps-full-tracking-25s

.venv/bin/python scripts/compare_fps.py --output outputs/fps-full-tracking-25s/comparison.csv

.venv/bin/python scripts/tracking_experiments.py render \
  --phase1-dir outputs/fps-full-detections-25s --run outputs/fps-full-tracking-25s/D \
  --output outputs/fps-full-tracking-25s/D/annotated.mp4
```

The detector and tracker use cache-local output frame indices with absolute source-frame timestamps. The comparison validates common source/model/encoder hashes, interval, resolution/settings and tracker configuration. It reports gap duration in track-seconds, observation coverage as a fraction of available detections, and the full-rate result downsampled to the 279 original sampling instants. Detection prediction timing for the old interval is estimated using the original 3,538-frame run's per-sample average; its total processing time includes video rendering, unlike the full-rate detection-only cache. Old OSNet timings combine the two measured cache generation runs; memory is compared by stage, with the original detector peak measured across the entire extended recording. Tracker timing excludes rendering. The existing team-classified D video at `outputs/team-pilot-classification-25s/annotated.mp4` provides the original 25-second playback with D IDs; the new video shows D IDs with its native ID colors. No labeled identities are available for an accuracy claim. Both runs are complete. See the [comparison on common sampling instants](PROGRESS_TRACKER.md#completed-tracking-and-sampling-comparisons) for the decision to retain 11.16 FPS.

## Extended-recording team classification pilot

Use `data/match_extended.mov` for subsequent development. Test video intervals must be at least 20 seconds, and visual comparisons may contain at most two configurations on identical footage. The selected scored interval is [1339,1618), 279 sampled frames (25.003 s, approximately 120–145 s). Six source frames were inspected across this interval: light-blue and red outfield kits, yellow officials, a green goalkeeper, contested midfield play and substantial camera pans are visible. Keep the existing D-p10-a80 configuration and its pre-roll beginning at 1283. The completed window used 5,302 human appearance features, reusing 3,350 and computing 1,952 more. There are 4,266 scored human detections. Run in the project Terminal, using fresh output directories.

```bash
outputs/phase4.5b-encoder-env/bin/python -u scripts/cache_appearance.py \
  --checkpoint models/osnet-soccernet.safetensors \
  --expected-sha256 "$(awk '{print $1}' models/osnet-soccernet.sha256)" \
  --device mps --start 1283 --end 1618 \
  --reuse-cache outputs/phase4.5b-osnet-pilot \
  --output-dir outputs/team-pilot-osnet-25s

.venv/bin/python -u scripts/tracking_experiments.py run \
  --configs D --start 1339 --end 1618 --pre-roll-seconds 5 \
  --retention-seconds 3 --high-threshold 0.50 --match-threshold 0.85 \
  --gmc-method sparseOptFlow --proximity-threshold 0.10 --appearance-threshold 0.80 \
  --embeddings outputs/team-pilot-osnet-25s --output-dir outputs/team-pilot-tracking-25s

.venv/bin/python -u scripts/classify_teams.py \
  --phase1-dir outputs/phase1-extended --phase2-dir outputs/team-pilot-tracking-25s/D \
  --output-dir outputs/team-pilot-classification-25s

open outputs/team-pilot-classification-25s/annotated.mp4
open outputs/team-pilot-classification-25s/jersey_samples.png
```

The first command computes only missing OSNet features. The second replays the same tracker configuration from the same warm-up, extending its state through the scored window. No YOLO inference is needed. The third uses CPU LAB torso features and one fixed K=2 model fitted to clean, spaced tracked samples. `team_predictions.csv` retains each associated observation and its raw and cumulative assignment. `detection_team_predictions.csv` includes all scored human detections, including unmatched rows with blank IDs and unknown cumulative assignments. The detector confidence, jersey distance margin (a relative separation score, not a calibrated probability), nearest centroid distance, and historical vote fraction are saved separately. Known role detections and possible special-role color matches abstain from team voting. Insufficient clean pixels also prevent historical assignment in replay mode. Keep classification downstream of association. Report agreement among assigned labels and abstention separately. `metrics.json` reports tracked and all-human coverage, conflicting votes, role counts and runtime. The pilot completed with 79.35% raw and 86.85% cumulative coverage among tracked player observations. [Reference results](PROGRESS_TRACKER.md#ground-truth-evaluation) cover two frames in this window.

Status on 2026-12-23: implementation, frozen-baseline verification, duplicate preprocessing audit, annotation pilot and nine native short-window motion-only replays are complete. The owner subsequently downloaded and checksum-verified the SoccerNet OSNet checkpoint, fixed strict loading of its training classifier, and completed D on the same short window. D used verified MPS embeddings. Full-length candidate runs remain pending. The restricted terminal still aborts with `bad err=11 in Xbyak::Error` on `import torch`, and DNS for `storage.googleapis.com` is blocked. No new detections were computed.

## Verified results so far

- D used cached features and detections on the same scored window as A/B/C. It associated 2,062/2,314 boxes (89.11%), emitted 45 IDs, median observed duration 2.688 s, 34 within-ID gaps, 165 missing samples, 10 mixed-role IDs and 55 role changes. A has 102 IDs/68.54% yield/0.448 s median observed duration/104 gaps/389 missing samples/33 role changes; B has 77/73.34%/0.896 s/158/927/38; C has 44/88.42%/3.540 s/39/267/52. Relative to C, D has one more ID (+2.3%), +0.69 percentage points association yield, 24.1% shorter median observed duration, five fewer gap intervals and 102 fewer missing samples, with three more role changes. These are descriptive stability and association results, not identity accuracy. D total time 12.700 s is near C's 12.634 s; both include ~11.1 s source decode. OSNet cache generation was separately measured at 22.63 s for 3,350 pilot crops on MPS and is not part of D replay time. See the comparison tables below.
- The frozen A extended baseline reconciles all 50,946 associated rows to the original measured detections and reproduces 1,173 IDs, median 6 observations (0.538 s), median track span 0.896 s, 470 tracks with gaps, 964 gap intervals, 2,994 missing samples within spans, 185 mixed-role tracks and 1,192 observed role changes. Association yield 81.31% of 62,655 human boxes. Report: `outputs/phase4.5b-audit/metrics.json`.
- A retains up to 10 sampled updates, nominally 0.896 s at 11.1588 FPS. Proposed B2/B3 buffers are 22/33 updates (1.972/2.957 s). The native installed source uses `max_frames_lost = args.track_buffer`; replay verifies that property and total update count. Native A/B/C/D short-window experiments subsequently completed. See the comparison below.
- Conservative cross-role duplicate suppression is an independent preprocessing experiment. It sorts by descending detector confidence (original row number breaks ties), suppresses only lower-confidence **different-role** boxes that directly overlap a retained higher-confidence box at the selected IoU and have center-axis offset no more than 10% of the smaller box dimensions. Greedy direct matching avoids transitive or same-role suppression. The original detections remain intact.

| IoU threshold | Cross-role pairs before | Pairs after | Candidate rows removed | Removed rows matched in frozen A | Both rows matched in A |
|---:|---:|---:|---:|---:|---:|
| 0.85 | 1,146 | 0 | 1,145 | 110 | 73 |
| 0.90 | 1,098 | 0 | 1,097 | 105 | 71 |
| 0.95 | 937 | 0 | 936 | 88 | 61 |

At 0.90, 61,558 of 62,655 human detections remain. The 105 suppressed matched observations may include legitimate boxes. Seventy-one winner/loser pairs both produced tracks in frozen A. The inspected example at frame 2880, when two role predictions overlapped a yellow official, retains the higher-confidence referee box. These counts measure preprocessing behavior; actual post-suppression identity/recall effects are unmeasured. Full candidate decisions in `outputs/phase4.5b-audit/suppression-0.90.csv`; compare the 20-frame [local duplicate-only video](../outputs/phase4.5b-audit/duplicate-review.mp4) and [frame 2880](../outputs/phase4.5b-audit/duplicate-review-frame2880.jpg). The underlying footage and results are Git-ignored. Replay A-dedup vs A and B-dedup vs B as separate variants, reporting association yield against both original and supplied denominators.

- **Camera-motion diagnostic:** independent OpenCV masked forward/backward LK and robust affine fit recovered a synthetic 12/−8 px translation with ~0.044 px median error. Across 44 consecutive pilot image pairs, all 44 independent fits passed the inlier gate; median raw background displacement 7.322 px, median residual after fitted warp 0.304 px, median inlier ratio 97.2%. These fitted-inlier residuals are diagnostic, with JPEG review frames and no independent landmark ground truth. This verifies the standalone motion-check code, while actual native tracker GMC was subsequently verified in configuration C, as reported below. Output `outputs/phase4.5b-audit/independent_motion_check.json`. In an approved native replay, instrument the actual `tracker.gmc.apply` call, test its known synthetic translation, record every applied affine warp and independently sampled background residual before/after the actual warp. Catch invalid transforms/exceptions and count identity warps, even if native internals use identity because estimation was inconclusive. Native sparseOptFlow uses no detection mask; the independent check masks cached boxes. Identity warp on a still frame is legitimate. Inspect residuals, nonidentity rate and C-no-gmc versus C.
- Annotation pilot prepared for sampled frames [1350, 1395) (~121–125 s, inclusive start/exclusive end), 45 images and 996 human-detection suggestions, currently zero reviewed. No formal HOTA/IDF1/IDSW available. All 20 Python regression tests pass, seven specific new checks for suppression, replay configuration, detection linkage, normalized feature manifests, motion geometry and reference validation. Node syntax check passes for the annotation HTML. Incomplete annotation score command correctly refuses frame 1350 before importing TrackEval.

## Exact commands for the owner's Terminal

Run from the project root. Existing output paths are immutable; use a fresh path or append only configurations that do not already exist in a replay directory. Every native run reads and verifies the detector cache; no detector inference or tracking-prediction API is invoked.

```bash
cd /Users/akashravipati/Projects/soccer-intelligence
PYTHONPATH=scripts .venv/bin/python -m unittest discover -s tests -v
```

### 1. Short tuning replay, no appearance model needed

Reproduction command for the nine already completed motion-only candidates on the same [1339,1450) interval (111 scored frames, 56 sampled-frame pre-roll starting at 1283), with optional rendering omitted. A is the exact original settings; B2 and B3 vary retention only; B-high varies high confidence with B3 retention; B increases matching cost limit to 0.85 with high threshold 0.50. C-no-gmc matches B settings, switches motion model to BoT-SORT with GMC disabled, then C adds sparse optical-flow GMC. A-dedup and B-dedup test suppression independently from replacement tracking.

```bash
.venv/bin/python -u scripts/tracking_experiments.py run --configs A B2 B3 B-high B C-no-gmc C A-dedup B-dedup --start 1339 --end 1450 --output-dir outputs/phase4.5b-tune
```

The default B settings are provisional (3 s, high 0.50, low 0.25, new 0.50, first association cost limit 0.85, score fusion on). Override the final B/C/D shared settings with `--retention-seconds`, `--high-threshold`, `--match-threshold` after comparing the tuning replay; e.g. 2 s/0.40/0.80 if supported by review. B2/B3/B-high are fixed comparison controls, and A remains the original configuration. C and D share B's selected motion settings; C + D default to sparseOptFlow GMC, with D using external features and conservative native proximity 0.20/appearance 0.90. These are exploratory parameters, not tuned ground-truth claims. The installed native min-fusion uses half cosine distance, so thresholds differ from Roboflow's independent tracker. Do not select a winner from unique ID count alone.

```bash
.venv/bin/python scripts/tracking_experiments.py compare --runs outputs/phase4.5b-tune/A outputs/phase4.5b-tune/B2 outputs/phase4.5b-tune/B3 outputs/phase4.5b-tune/B-high outputs/phase4.5b-tune/B outputs/phase4.5b-tune/C-no-gmc outputs/phase4.5b-tune/C outputs/phase4.5b-tune/A-dedup outputs/phase4.5b-tune/B-dedup --output outputs/phase4.5b-tune/comparison-motion.csv
```

Each run exports tracks.csv (original detection row and measured box, estimated box, run-local ID, source frame and clip timestamp), track_summary.csv, suppression.csv, metrics.json and gmc.csv when applicable. Tracker association timing includes native GMC and the independent diagnostic overhead (also reported separately). Source decode, rendering/readback and end-to-end time are separate. Peak RSS is a process high-water mark, thus cumulative across configurations in the same process. Each progress message reports processed updates including warm-up; scored metrics exclude pre-roll. Run directories publish only on successful completion. Resume a failed suite by supplying only still-missing configurations under the same output root.

### 2. SoccerNet checkpoint and appearance cache

The [Roboflow alias catalog](https://github.com/roboflow/re-ID/blob/main/src/reid/catalog.py) and [model docs](https://reid.roboflow.com/guides/loading/) publish the SoccerNet-trained OSNet x1.0 safetensors model. Code is [Apache-2.0](https://github.com/roboflow/re-ID/blob/main/LICENSE); the publisher's model-specific weight terms/checksum are not stated in the materials examined. [SoccerNet FAQ](https://www.soccer-net.org/faq) describes footage rights and research purposes. Use the checkpoint locally for research evaluation subject to those terms; avoid publishing weights or assuming commercial redistribution rights. No binary download or local MPS inference was possible in the sandbox. The following commands obtain the published checkpoint and record its digest in the normal Terminal. The local digest establishes byte integrity/provenance for later loads; it is not an independently published checksum.

```bash
curl --fail --location --retry 2 'https://storage.googleapis.com/com-roboflow-marketing/trackers/trackers_reid_finetuned_encoders/reid_soccernet_osnet_x1_0/weights.safetensors' -o models/osnet-soccernet.safetensors.part
mv models/osnet-soccernet.safetensors.part models/osnet-soccernet.safetensors
shasum -a 256 models/osnet-soccernet.safetensors
```

Keep encoder dependencies isolated so the verified detector/tracker environment is preserved. Create a Python 3.13 environment under ignored outputs. Roboflow [reid package](https://pypi.org/project/reid/) uses torch, torchvision, Supervision, timm and related libraries; these pinned runtime versions are the recorded project versions.

```bash
uv venv --python /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 outputs/phase4.5b-encoder-env
uv pip install --python outputs/phase4.5b-encoder-env/bin/python 'torch==2.16.0' 'torchvision==0.29.2' 'opencv-python==5.1.0.95' 'numpy==2.5.5' 'reid==0.1.0'
```

Extract only the full pre-roll plus tune window first:

```bash
outputs/phase4.5b-encoder-env/bin/python -u scripts/cache_appearance.py --checkpoint models/osnet-soccernet.safetensors --expected-sha256 "$(shasum -a 256 models/osnet-soccernet.safetensors | awk '{print $1}')" --device mps --start 1283 --end 1450 --output-dir outputs/phase4.5b-osnet-pilot
```

The downloaded checkpoint contains a training classifier with 1,032 logits over the 512-dimensional embedding. The loader excludes exactly `classifier.weight` and `classifier.bias` after checking their dimensions and the classifier-free inference architecture, then uses strict loading for all remaining OSNet embedding parameters, including the FC projection and batch-normalization buffers. The loader checks the local SHA-256 and finite safetensors state, verifies an MPS tensor operation, checks FP32 parameter placement and uses a forward hook checking actual encoder input/output device, precision, eval mode and a batch × 512 output. It disables CPU fallback; if MPS fails, investigate traceback and explicitly repeat with `--device cpu --output-dir outputs/phase4.5b-osnet-pilot-cpu`. Use the resulting CPU cache explicitly. No random or incomplete weights used. Feature vectors must be finite, normalized 512-dimensional float32 arrays, with a unique original detection-row key for every human crop. The manifest records source/CSV/metadata hash, encoder checkpoint hash, architecture, preprocessing, versions, device, precision, actual forward count, measured timing and memory where available. It also hashes array contents; D refuses mismatched or incomplete cache including pre-roll. The tracker wraps the supplied embedding encoder and checks the expected number of inputs was consumed by the native high/low split, preventing silent no-ReID operation.

```bash
.venv/bin/python -u scripts/tracking_experiments.py run --configs D --start 1339 --end 1450 --embeddings outputs/phase4.5b-osnet-pilot --output-dir outputs/phase4.5b-tune
.venv/bin/python scripts/tracking_experiments.py compare --runs outputs/phase4.5b-tune/A outputs/phase4.5b-tune/B outputs/phase4.5b-tune/C outputs/phase4.5b-tune/D --output outputs/phase4.5b-tune/comparison-abcd.csv
```

D uses the same source/row order and GMC configuration as C, with appearance features added. The owner verified OSNet forward execution on MPS. The feature cache contains 3,350 keyed 512-dimensional FP32 unit vectors for the pilot interval and pre-roll. The D replay consumed 3,350 rows through the tracker encoder path. This confirms feature delivery, but is not a count of pairwise association decisions influenced by appearance.

#### D results and native threshold semantics

On the shared [1339,1450) scored window, A→B→C→D associated 1,586→1,697→2,046→2,062 boxes and emitted 102→77→44→45 IDs. D versus C had +16 associated boxes (+0.69 percentage points of original detections), 5 fewer gap intervals (39→34) and 102 fewer missing samples (267→165), but median observed duration decreased from 3.540 to 2.688 seconds and role changes rose from 52 to 55. D is a promising appearance ablation with mixed descriptive signals, not demonstrated better identity accuracy. All four use 2,314 original detections; D had no suppression. Full A/B/C/D records are in the per-run `metrics.json` files. No reference identities exist for this window.

The installed Ultralytics 8.4.254 source was inspected locally. OSNet output vectors are L2-normalized in the cache; `BOTrack.update_features` normalizes incoming vectors and its exponential moving average again. `matching.embedding_distance` computes cosine distance from track-smoothed and current detection features, clamps the normalized-feature distance to [0,2], then BoT-SORT divides by two to get a [0,1] cost. Missing features are assigned maximum cost. Thus normalization and cosine distance are internally consistent; no second normalization bug was found.

`proximity_thresh` means a minimum IoU eligibility gate, not a distance cap: `iou_distance > 1 - proximity_thresh` blocks the pair from appearance matching. At 0.20, appearance is eligible only when IoU is at least 0.20. `appearance_thresh` is implemented as a maximum normalized cosine-distance gate (`distance <= 1 - threshold`), so a larger value is stricter. At 0.90, cosine similarity must be at least 0.80. After score fusion, native BoT-SORT chooses the lower of the fused IoU cost and accepted appearance cost, then applies the normal assignment threshold. The current 0.90 therefore is restrictive, but existing metrics cannot show how often this gate rejected candidates or changed a final association.

`appearance_rows_consumed=3350` verifies D passed all expected high/low-score detections to the native feature encoder across warm-up and scored frames. It does not count candidate pairs, appearance-gate passes, winning appearance costs or changed assignments. A controlled diagnostic should wrap `BOTSORT.get_dists` and record, by association stage, candidate-pair counts after the IoU eligibility mask, appearance-gate pass counts, pairs where appearance cost is lower than score-fused IoU cost, and assignments that differ when solving the same cost matrix with appearance disabled. This instrumentation must preserve the production assignment path and use the exact same track/detection lists. Do not infer influence from D-versus-C aggregate differences alone.

#### Short-window appearance/proximity sweep (complete)

Run the 3 × 3 grid below on the same [1339,1450) window and 56-frame pre-roll. The existing D at proximity 0.20/appearance 0.90 is the center/high-restrictiveness reference. The eight new cells vary only proximity and appearance. Lower appearance thresholds accept less similar embeddings; higher proximity thresholds require more box overlap before appearance can contribute. Keep retention, high score, matching cost and sparse optical-flow GMC fixed. These runs load only cached detections and the existing OSNet feature array; neither YOLO nor OSNet inference runs again. Render is omitted during tuning. Each output path is new and the existing experiments are preserved.

```bash
cd /Users/akashravipati/Projects/soccer-intelligence
while read -r tag proximity appearance; do
  .venv/bin/python -u scripts/tracking_experiments.py run \
    --configs D --start 1339 --end 1450 --pre-roll-seconds 5 \
    --retention-seconds 3 --high-threshold 0.50 --match-threshold 0.85 \
    --gmc-method sparseOptFlow --proximity-threshold "$proximity" \
    --appearance-threshold "$appearance" \
    --embeddings outputs/phase4.5b-osnet-pilot \
    --output-dir "outputs/phase4.5b-appearance-sweep/$tag"
done <<'SWEEP'
D-p10-a70 0.10 0.70
D-p10-a80 0.10 0.80
D-p10-a90 0.10 0.90
D-p20-a70 0.20 0.70
D-p20-a80 0.20 0.80
D-p30-a70 0.30 0.70
D-p30-a80 0.30 0.80
D-p30-a90 0.30 0.90
SWEEP
```

The original D-p20-a90 is retained as a control. D-p10-a80 is the working baseline. Since native distance is `(1 − cosine_similarity) / 2`, the appearance gates 0.70, 0.80 and 0.90 correspond to cosine-similarity floors 0.40, 0.60 and 0.80. The sweep spans permissive to conservative gates.

Compare all cells to A/C and current D. The existing compare tool reads the same metrics fields and makes no new associations:

```bash
.venv/bin/python scripts/tracking_experiments.py compare \
  --runs outputs/phase4.5b-tune/A outputs/phase4.5b-tune/B \
  outputs/phase4.5b-tune/C outputs/phase4.5b-tune/D \
  outputs/phase4.5b-appearance-sweep/D-p10-a70/D \
  outputs/phase4.5b-appearance-sweep/D-p10-a80/D \
  outputs/phase4.5b-appearance-sweep/D-p10-a90/D \
  outputs/phase4.5b-appearance-sweep/D-p20-a70/D \
  outputs/phase4.5b-appearance-sweep/D-p20-a80/D \
  outputs/phase4.5b-appearance-sweep/D-p30-a70/D \
  outputs/phase4.5b-appearance-sweep/D-p30-a80/D \
  outputs/phase4.5b-appearance-sweep/D-p30-a90/D \
  --output outputs/phase4.5b-appearance-sweep/comparison.csv
```

Inspect identity continuity and false merges in comparable windows before choosing settings. Lowering the appearance threshold may recover visually similar players but also accept more wrong identities. Raising proximity may prevent nonlocal identity recovery during pans; lowering it permits appearance to bridge low-overlap boxes and may increase identity swaps. These are hypotheses until manually labeled comparisons are available. An instrumentation change is required to quantify appearance's direct decision frequency; metrics-only sweeps cannot provide that count.

#### Team and role cues; offline stitching

Do not add hard team/role constraints to the initial sweep. Existing labels are imperfect, D has 55 observed role transitions and 10 mixed-role IDs, and Phase 3A team estimates inherit unreliable track IDs. After the appearance sweep, evaluate team/role as soft costs or high-confidence gates with abstention: require repeated stable evidence, preserve an unknown state, and allow a controlled cross-team/role override for classification mistakes. Compare a no-cue control and each cue separately on manually labeled identities; report rejected true matches and wrong-class links. The current detection CSV provides class IDs but not calibrated role probability. Track-specific team labels and confidence can be joined by source detection row, but should not be treated as truth.

The [offline stitching pilot](PROGRESS_TRACKER.md#offline-tracklet-stitching-pilot-d-p10-a80) accepted one chronological link using appearance, camera-compensated image coordinates and a role check. Its correctness is unresolved. Keep original D IDs.

Comparable annotated short-window videos can be rendered from saved CSVs without rerunning detections, embedding inference or association:

```bash
.venv/bin/python scripts/tracking_experiments.py render --phase1-dir outputs/phase1-extended --run outputs/phase4.5b-tune/A --output outputs/phase4.5b-review/A.mp4
.venv/bin/python scripts/tracking_experiments.py render --phase1-dir outputs/phase1-extended --run outputs/phase4.5b-tune/C --output outputs/phase4.5b-review/C.mp4
.venv/bin/python scripts/tracking_experiments.py render --phase1-dir outputs/phase1-extended --run outputs/phase4.5b-tune/D --output outputs/phase4.5b-review/D.mp4
```

The appearance-sweep candidates can be rendered with the same subcommand after reviewing the metrics, substituting the selected run directory and a distinct output path. This is a video decode/render only, no neural network or association work.

### 3. Complete 317-second clip comparison after short tuning

Reuse the pilot embeddings when expanding to the entire source. This computes only human boxes with missing feature rows and writes a new immutable cache:

```bash
outputs/phase4.5b-encoder-env/bin/python -u scripts/cache_appearance.py --checkpoint models/osnet-soccernet.safetensors --expected-sha256 "$(shasum -a 256 models/osnet-soccernet.safetensors | awk '{print $1}')" --device mps --reuse-cache outputs/phase4.5b-osnet-pilot --output-dir outputs/phase4.5b-osnet-full
```

Replay A/B/C using the selected parameters for every B/C/D run. For default provisional settings use the following; if tuning supports different settings, append identical options to B/C/D commands.

```bash
.venv/bin/python -u scripts/tracking_experiments.py run --configs A B C B-dedup --output-dir outputs/phase4.5b-full
.venv/bin/python -u scripts/tracking_experiments.py run --configs D --embeddings outputs/phase4.5b-osnet-full --output-dir outputs/phase4.5b-full
.venv/bin/python scripts/tracking_experiments.py compare --runs outputs/phase4.5b-audit outputs/phase4.5b-full/A outputs/phase4.5b-full/B outputs/phase4.5b-full/C outputs/phase4.5b-full/D outputs/phase4.5b-full/B-dedup --output outputs/phase4.5b-full/comparison.csv
```

A-saved is the original verified run and A is the replay. Compare their counts and actual associations to ensure same native behavior. The full run from source frame zero permits continuity evaluation across the entire 317.06 s. Held-out reference intervals can be scored within the full replay. If tuning has not determined parameters, label full B/C/D as provisional comparison. The optional B-dedup variant is distinct from the raw A–D comparison.

Render candidate videos directly from saved result CSVs after choosing configurations; rendering incurs no tracker or encoder recomputation:

```bash
.venv/bin/python scripts/tracking_experiments.py render --run outputs/phase4.5b-full/B --output outputs/phase4.5b-full/B/annotated.mp4
.venv/bin/python scripts/tracking_experiments.py render --run outputs/phase4.5b-full/C --output outputs/phase4.5b-full/C/annotated.mp4
.venv/bin/python scripts/tracking_experiments.py render --run outputs/phase4.5b-full/D --output outputs/phase4.5b-full/D/annotated.mp4
open outputs/phase4.5b-full/C/annotated.mp4
```

Render only selected candidates if storage/time is limited. A's existing video is `outputs/phase2-extended/annotated.mp4`. Each replay video displays configuration, absolute sampled-frame index and clip timestamp. Colors encode run-local IDs, so cross-run colors need not match. Rendering validates decoded count, resolution and FPS.

## Manual identity annotation and metrics

A **fully local** offline annotation page is ready. Start with the 45-frame pilot (~4.0 s) to gauge labeling time. No prior tracker IDs are shown. Detector boxes are editable suggestions:

```bash
open outputs/phase4.5b-annotations/pilot/annotation.html
```

Click a box or select its row in the side list. Assign an anonymous positive-integer reference ID and verified role, adjust coordinates if needed, confirm. Use the same ID across frames only when it is visibly the same person; label all visible on-field players, goalkeepers and officials. Remove false positives/duplicates and draw missed people. Staff/spectators outside the pitch are outside this evaluation scope; detections of them count as false positives. Mark each frame reviewed after resolving all suggestions and adding missing people. Avoid certifying frames where an identity cannot be reliably resolved; prepare another fully reviewable contiguous interval if needed. Export JSON periodically and resume using the file picker. Put the exported file in the ignored annotation directory (e.g. `reference-1350-1395.json`). The viewer works on local JPEGs drawn from the original video, with no upload, credentials, network requests or reference-ID assignment by the model.

For the proposed held-out evaluation windows (111 sampled frames each) generate packages after the pilot:

```bash
.venv/bin/python scripts/tracking_annotations.py prepare --start 3090 --end 3201 --output-dir outputs/phase4.5b-annotations/pan
.venv/bin/python scripts/tracking_annotations.py prepare --start 2835 --end 2946 --output-dir outputs/phase4.5b-annotations/roles
```

Only score complete reviewed contiguous windows. Label IDs independently of the candidate outputs, record uncertainty in review, and leave unreviewable frames out by choosing a narrower dense interval. The 996 pilot box suggestions illustrate annotation workload; actual reviewed count and identity accuracy unknown. TrackEval official MIT implementation computes HOTA/DetA/AssA/LocA (averaged IoU thresholds), IDF1/IDP/IDR, CLEAR IDSW/Frag, TP/FP/FN and precision/recall at 0.5 IoU. The evaluator converts IDs to local contiguous integers, uses class-agnostic human matching to separate role errors from identity errors and computes IoU from XYXY. Primary metric uses original measured detector boxes; `--boxes estimated` evaluates predicted tracker boxes on the same labels. Report fractions (×100 for percentage), integer switch counts, GT counts and scope. [TrackEval](https://github.com/JonathonLuiten/TrackEval).

Once the reference is complete, install TrackEval in its own ignored environment and score the pilot against existing frozen A without a native tracker replay:

```bash
uv venv --python /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 outputs/phase4.5b-eval-env
uv pip install --python outputs/phase4.5b-eval-env/bin/python 'trackeval==1.3.0' 'opencv-python==5.1.0.95'
outputs/phase4.5b-eval-env/bin/python scripts/tracking_annotations.py score --reference outputs/phase4.5b-annotations/pilot/reference-1350-1395.json --template outputs/phase4.5b-annotations/pilot/reference-template.json --run outputs/phase4.5b-audit --tracks outputs/phase2-extended/tracks.csv --output outputs/phase4.5b-annotations/pilot/score-A.json
```

Use the same reference and template with `--run outputs/phase4.5b-full/B` (omit the `--tracks` option; its run directory contains the CSV) and separate score outputs for C/D and each held-out window. The scorer verifies frame coverage, reviewed flags, every original suggestion's resolution, positive unique per-frame reference IDs, source provenance, box bounds and tracker CSV hash. Results remain pending until the user supplies actual annotations. Do not infer measured identity reliability from merely fewer emitted IDs.



## Native short-window results (2026-12-23)

All nine native motion-only runs returned completed metrics; provenance, installed versions, 111 scored frames [1339,1450), 56 pre-roll frames [1283,1339), 11.1588 sampled FPS, and 2,314 original human detections match. All rendering was disabled. A-dedup and B-dedup each suppressed 41 boxes in the scored interval, leaving 2,273 supplied. Median observed duration sums matched samples per track; span includes within-ID gaps. Role conflicts report IDs with multiple predicted classes and changes between successive observed roles. Execution includes replay preparation, association, source decode where required, and exports, including pre-roll; it excludes detector inference and rendering. Association yields use the original human box denominator for comparability.

| Variant | Parameters differing from A | IDs | Median observed / span s | Yield (% original) | Gaps (IDs / intervals / missing samples) | Role conflicts (mixed IDs / changes) | Total s |
|---|---|---:|---:|---:|---:|---:|---:|
| A | 10 frames, 0.50 high, 0.80 match | 102 | 0.448 / 0.807 | 68.54% | 49 / 104 / 389 | 12 / 33 | 0.177 |
| B2 | 22-frame buffer | 92 | 0.538 / 1.523 | 69.49% | 50 / 140 / 835 | 11 / 35 | 0.180 |
| B3 | 33-frame buffer | 102 | 0.538 / 1.748 | 69.75% | 65 / 181 / 1205 | 16 / 39 | 0.189 |
| B-high | 33-frame buffer, high 0.40 | 95 | 0.538 / 1.703 | 70.22% | 56 / 156 / 1187 | 15 / 45 | 0.187 |
| B | 33-frame buffer, match 0.85 | 77 | 0.896 / 2.061 | 73.34% | 55 / 158 / 927 | 15 / 38 | 0.182 |
| C-no-gmc | B parameters, BoT-SORT, GMC off | 77 | 0.717 / 2.151 | 73.29% | 54 / 161 / 1082 | 16 / 45 | 0.179 |
| C | C-no-gmc + sparseOptFlow | 44 | 3.540 / 5.108 | 88.42% | 22 / 39 / 267 | 9 / 52 | 12.634 |
| A-dedup | A + duplicate suppression at IoU 0.90 | 102 | 0.403 / 0.762 | 68.50% | 48 / 103 / 384 | 11 / 31 | 0.318 |
| B-dedup | B + duplicate suppression at IoU 0.90 | 77 | 0.896 / 2.061 | 73.12% | 53 / 148 / 870 | 14 / 39 | 0.332 |

Relative change from A, calculated as 100 × (variant/A − 1). Negative counts denote reductions; positive timing is extra cost. Yield changes are relative percent, separate from percentage-point changes.

| Variant | IDs | Observed duration / span | Yield | Gaps (IDs / intervals / missing) | Role conflicts (mixed IDs / changes) | Total time |
|---|---:|---:|---:|---:|---:|---:|
| B2 | -9.8% | +20.0% / +88.9% | +1.4% | +2.0% / +34.6% / +114.7% | -8.3% / +6.1% | +1.9% |
| B3 | +0.0% | +20.0% / +116.7% | +1.8% | +32.7% / +74.0% / +209.8% | +33.3% / +18.2% | +7.2% |
| B-high | -6.9% | +20.0% / +111.1% | +2.5% | +14.3% / +50.0% / +205.1% | +25.0% / +36.4% | +5.7% |
| B | -24.5% | +100.0% / +155.6% | +7.0% | +12.2% / +51.9% / +138.3% | +25.0% / +15.2% | +2.8% |
| C-no-gmc | -24.5% | +60.0% / +166.7% | +6.9% | +10.2% / +54.8% / +178.1% | +33.3% / +36.4% | +1.6% |
| C | -56.9% | +690.0% / +533.3% | +29.0% | -55.1% / -62.5% / -31.4% | -25.0% / +57.6% | +7051.6% |
| A-dedup | +0.0% | -10.0% / -5.6% | -0.1% | -2.0% / -1.0% / -1.3% | -8.3% / -6.1% | +79.9% |
| B-dedup | -24.5% | +100.0% / +155.6% | +6.7% | +8.2% / +42.3% / +123.7% | +16.7% / +18.2% | +87.8% |

### A/B/C/D comparison including appearance

Configuration D was run afterward on the same cache, interval and pre-roll with OSNet embeddings. It adds a useful appearance comparison to the motion-only table above.

| Configuration | IDs | Median observed duration | Yield | Gap intervals / missing samples | Mixed-role IDs / role changes | Total seconds |
|---|---:|---:|---:|---:|---:|---:|
| A | 102 | 0.448 s | 68.54% | 104 / 389 | 12 / 33 | 0.177 |
| B | 77 | 0.896 s | 73.34% | 158 / 927 | 15 / 38 | 0.182 |
| C | 44 | 3.540 s | 88.42% | 39 / 267 | 9 / 52 | 12.634 |
| D | 45 | 2.688 s | 89.11% | 34 / 165 | 10 / 55 | 12.700 |

Relative to A, D emits 55.9% fewer IDs, has 500% longer median observed duration, +20.57 percentage points yield and 57.6% fewer missing samples. Relative to B, D emits 41.6% fewer IDs, has 200% longer median observed duration, +15.77 percentage points yield and 82.2% fewer missing samples. Relative to C, D emits one additional ID, has 24.1% shorter median observed duration, +0.69 percentage points yield, five fewer gap intervals and 38.2% fewer missing samples. D has three more role changes than C. Runtime is effectively the same as C because source decode dominates both. These values describe tracker output stability/coverage only; none estimates IDF1, HOTA or true identity switches.

### Controlled comparisons

- **Retention only:** A→B2 reduces emitted IDs by 9.8% and increases observed median duration 20%, but missing samples rise 114.7%. B2→B3 leaves observed median unchanged, adds ten IDs, and adds 370 missing samples. Extending the buffer alone enables longer gaps and does not establish continuity.
- **Thresholds:** B3→B-high (high threshold 0.50→0.40, same 33-frame buffer) removes seven emitted IDs and adds 11 matches (+0.48 pp yield), with six additional role changes. B3→B (match cost limit 0.80→0.85; high stays 0.50) reduces IDs by 25 (24.5%), increases median observed duration 66.7%, adds 83 matches (+3.59 pp), and reduces gap intervals 12.7%. B remains a useful tuned control; its missing samples are 138.3% above A.
- **Camera motion:** B→C-no-gmc changes tracker with comparable parameters, same 77 IDs and only one fewer associated box, median observed duration declines from 0.896 to 0.717 s. C-no-gmc→C isolates sparse optical-flow GMC. IDs fall 77→44 (42.9%), observed median increases 0.717→3.540 s (+393.8%), matched boxes rise 1,696→2,046 (+350, +15.13 pp association yield), gap intervals fall 161→39 (75.8%), missing samples fall 1,082→267 (75.3%), and mixed-role IDs fall 16→9. Native synthetic warp error 0.00784 px, GMC invoked 167 times with 166 nonidentity warps; all 16 sampled moving-background diagnostics improved and median displacement 12.725→0.814 px (93.6% residual reduction). In C's 12.634 s total, source decoding from frame zero consumed 11.093 s, association incl. GMC 1.476 s, including native GMC 1.093 s and independent diagnostics 0.207 s. The late-window decode overhead should not be multiplied linearly by clip duration.
- **Duplicate removal:** A→A-dedup keeps 102 IDs, removes one association, and changes gap intervals 104→103 and role changes 33→31. B→B-dedup keeps 77 IDs, loses five associations, improves gap intervals 158→148 and missing samples 927→870, but increases observed role changes 38→39. Conditional yield among supplied boxes is 69.73% and 74.44% respectively; against the original 2,314 boxes yields are 68.50% and 73.12%, slightly below parents. No consistent large stability gain validated.
- **Countervailing role result:** C has 52 observed role changes vs 33 in A (+57.6%); per 100 adjacent observed pairs C 2.60 vs A 2.22. Mixed-role track fraction is 20.45% vs 11.76% even though absolute mixed-track count falls. Longer tracked histories allow more opportunities for role changes. This may reflect detector role noise or incorrect links; there are no reference identities. C's missing fraction within track spans is 11.54% versus A 19.70% and B 35.33%, a useful descriptive coverage check rather than accuracy.

### Advancement recommendation

Advance C as leading motion configuration, B as tuned inexpensive ByteTrack control, and retain frozen full A (optionally replay with identical configuration to confirm parity). B-dedup is an optional separate full-clip ablation if duplicate competition remains a question; no default suppression on C/D, and no combined GMC/dedup result exists. B2/B3/B-high and C-no-gmc establish the effects of the changes and need not be repeated over five minutes for the first comparison. D has now run on this exact tuning interval with C's settings held fixed. The subsequent appearance/proximity sweep used cached features. Decision-level influence counters and reference identity scores remain unavailable.

The nine source reports are under `outputs/phase4.5b-tune/<variant>/metrics.json`.

## Gate

The working baseline is D-p10-a80 at 11.16 FPS. The [session handoff](PROGRESS_TRACKER.md#session-handoff--2026-12-23) records the sampling decision, reference results and limitations. The independent frames provide no cross-frame identity ground truth. Full-length comparisons and tactical work remain deferred.
