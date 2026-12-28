# Progress tracker

Last updated 2026-12-28.

## December 28 — retrospective participant filtering

Full cached evaluation: 340 newly estimated nonparticipants, including 136 previously displayed active observations and 204 already withheld unresolved. Excluded 93 assigned outfield rows from team analytics. No additional known reference people removed on the ten-frame sample (163 tracked known matches). Preserved approved roles, team labels and homographies; two sustained official histories and plausible active boundary observations protected. Five focused tests pass. Consolidated 3,538-frame review generated with reversible participant decisions and filtered analytics. See [checkpoint](SESSION_CHECKPOINT.md).

## December 28 — consolidated review and assistant evidence

Owner approved temporal team classifier provisionally. Audited 36 eligible far-assistant frames (70–100 s), 180 bounded or cached alternative proposals; zero jointly supported by painted line evidence, so every original matrix and calibration status retained. Four focused tests passed. One consolidated full review generated and all 3,538 native playback frames verified; uses existing participant and temporal team caches, annotated source footage and synchronized pitch map. See [checkpoint](SESSION_CHECKPOINT.md).

## December 28 — bidirectional team classification

Tested bounded local team evidence with frozen jersey profiles, role and participation decisions. Full cached outfield coverage 85.45%→92.62%; 1,155→132 adjacent assigned-to-unknown transitions; 1,201→161 temporary unknown sequences; zero direct adjacent team changes in both. Across-gap/abstention changes 8→29, unverified identities. Ten-frame 136/136→148/148 correct assigned (153 known), role 164/171, keeper joint 4/5, referee roles 12/18 unchanged. Pilot comparison 1,461→311 gray outfield markers on identical maps (836 frames); five new tests and four participant tests pass. Full participant dry-run reconciled, full video local execution pending. See [checkpoint](SESSION_CHECKPOINT.md).

## December 28 — participant filtering pilot

Owner approved full-map positions visually. Full calibration has 273 accepted, 3,174 provisional and 91 rejected frames. Tested reversible participant filtering on three 25 s intervals (836 frames, 13,710 observations). 70 estimated nonparticipants, 524 unresolved; 385 previous map markers withheld and 332 switched to officials. 937 yellow official markers including 109 assistant candidates; six active outside-boundary observations retained. Filtered analytics exclude nonparticipants, officials and unresolved membership. Four focused tests and full comparison decode passed; sampled visual checks show improved bench/referee behavior. Owner review and full local run pending. See [checkpoint](SESSION_CHECKPOINT.md).

## December 28 — full-recording hybrid pipeline prepared

Owner approved the pilot review as provisional baseline. Prepared resumable full pipeline using existing static-turf registration, optical flow, named marking and continuity gates, sparse existing PnL seeds, continuous D observations and frozen pilot states. Outputs distinguish accepted/provisional/rejected, report 30 s coverage and missing runs, and propose targeted annotation pairs. Preflight and five focused tests passed, plus 15 existing pitch tests (three skipped). Full processing deliberately pending owner Terminal execution via `bash scripts/run_full_pitch.sh`. See [checkpoint](SESSION_CHECKPOINT.md).

## December 28 — owner-reviewed pilot rerun

Validated and stored corrected JSON under the ignored hybrid coverage cache. Reused all 58 reference fits. Revised gates accept 258/279 (92.47%), retaining all 248 prior matrices and mapped rows exactly. The ten newly accepted frames 1486–1495 are provisional because the removed 1492 corner still fails the earlier check (20.76 px). Comparable conservative coverage stays 88.89%. All thresholds passed on the revised label set; 18/19 gate frames pass, median/p95/max residual 3.13/13.58/17.66 px, maximum adjacent disagreement 1.999 nominal m. Verified regenerated playback at `outputs/hybrid-owner-reviewed-25s/playback.m4v` with provisional flags. See [session checkpoint](SESSION_CHECKPOINT.md) and local comparison report.

## December 28 — focused owner landmark review

Inspected frames 1479 and 1492 using the existing 58 reference candidates and two full-resolution stills. Confirmed the 1479 corner reading is visibly offset. A source-only alternate point still failed the unchanged gates. Prepared and tested `outputs/hybrid-focused-review/editor.html` for owner corrections, with 4× detail and immutable parent-cache reuse on export. Awaiting reviewed JSON. Coverage remains 248/279 (88.89%). See [session checkpoint](SESSION_CHECKPOINT.md).

## December 27 — hybrid calibration coverage checkpoint

Verified the expanded pilot at **248/279 frames (88.89%)**, 128 recovered and two previously accepted withheld. 3,360/3,680 player/keeper observations mapped. Named-feature gates unchanged; 17/19 selection gate frames pass, median 3.12 px, p95 13.14 px, maximum 17.66 px. Adjacent flow-compensated grid disagreement max 1.999 nominal m. Forward/backward candidates cover 228/176 frames, combinations 100; no direct automatic replacements qualified. Earlier 90%+ trials had continuity or independent marking failures. Final video and all 279 converted frames verified. Review `outputs/hybrid-coverage-reviewed-25s/playback.m4v`; priority editor frames 1479 and 1492 cover the 22-frame principal gap. Complete resume instructions, cache inventory, limitations and unfinished work in [session checkpoint](SESSION_CHECKPOINT.md).

## December 27 — hybrid tactical pitch pilot

Reopened calibration for 120–145 s only. Reused the named audit readings (ten fitting frames, eight held-out gate frames), cached optical flow and reviewed keeper labels. Three reference fits at sampled frames 1352, 1474 and 1596 gave median residuals 2.28, 2.11 and 3.99 px. Four of eight held-out frames met the named-feature gate (per-feature median ≤9 px and worst ≤20 px). The final run used consistent reference-specific validation, accepted 122/279 frames (43.73%) and withheld 157. Mapped 1,859/3,680 player/keeper observations, including 46 keeper rows. No automatic candidate met the combined replacement criteria. All 279 composite frames and native-converted playback frames decoded at 11.159 FPS. Fifteen existing pitch tests passed, three optional local tests skipped.

Output `outputs/hybrid-pitch-review-25s/playback.m4v` and per-frame geometric audit images, CSVs, homographies and summary. Visible offsets remain, including the near touchline at 1532. Venue dimensions are assumed. The offline editor at `outputs/hybrid-reference-editor/editor.html` permits corrections and additional touchline/box/goal-line readings. Owner reference review is required before approving physical spacing metrics. No full-recording calibration.

## December 27 — full recording analysis

Owner visually approved `eba5428` as the provisional keeper baseline. Completed the [offline dashboard](../README.md#full-recording-dashboard) for 317.06 s, 3,538 samples at 11.1588 FPS. Reused 5,302 embeddings, filled 57,353 on MPS (215 s) and ran continuous D-p10-a80 (84 s). Tracked 56,471/62,655 human detections. Of 51,917 outfield observations, 44,364 had teams (85.45%), 15,935 of those were uncertain (35.92%) and 28,429 contributed to shape (54.76%). Keeper estimates assigned 1,059 to Team 1 and 296 to Team 2, with 232 unknown.

Checked all frames, 7,076 team rows, 3,538 trailing windows, aggregate means and dashboard controls. All 28 targeted Python tests passed. Ten-frame check on continuous D yielded 164/171 correct roles, 136/136 correct assigned teams among 153 known and 4/5 correct keeper roles with teams. At 214.99 s, a longer fragment failed the unchanged position gate. The earlier mixed-tracker result was 5/5. No new tuning, video or calibration.

## December 27 — goalkeeper roles and defending teams

Completed the keeper-specific offline pass. Preserved both prior shape runs, including the unfinished context version. Reused the 317 s detection and role caches, the 106 cached template matches, existing team votes and local tracks. No training, association, persistent identity work or pitch mapping. The original proposal required repeated goal views, which were insufficient for four of the five labeled keepers. [The revised method](ARCHITECTURE.md#goalkeeper-evidence) also checks kit similarity and sustained position relative to visible outfield players.

| Ten-frame development sample | Frozen baseline | Keeper context |
|---|---:|---:|
| Correct roles among known matches | 160/171 (93.57%) | 165/171 (96.49%) |
| Keeper precision | Undefined (no predictions) | 5/5 |
| Keeper recall | 0/5 | 5/5 |
| Correct keeper role and team | 0/5 | 5/5 |
| Correct cumulative teams among assigned | 131/133 (98.50%) | 136/136 (100%) |
| Coverage among known teams | 133/153 (86.93%) | 136/153 (88.89%) |

`evaluate_keepers.py` verified annotation hashes, identical one-to-one matches at IoU ≥ 0.5 (177), and the cached baseline scores. This comparison uses the full-recording baseline votes in `role-refinement-extended/roles.csv`. The earlier two-frame team subset has a different denominator. All 148 known outfield roles stayed correct. Six of 18 officials remain classified as players. The six unknown people are excluded from role scoring. The labels informed development, so these results do not measure performance on independent footage.

The model inferred Team 1 defending left (green keeper at 14.97, 44.99 and 214.99 s) and Team 2 defending right (gray keeper at 125.01 and 300.03 s). Baseline team voting abstained on the three green examples and assigned the two gray examples to Team 1. The estimate assumes one continuous orientation. All 28 decisive ten-second blocks agreed, as did nine left and two right goal-proximity votes. These are correlated observations. Ball motion after proximity was mixed and did not determine the result.

Verified `outputs/team-shape-keepers-25s/visible_shape.mp4` at 279 frames, 11.159 FPS, 120–145 s. All 3,829 original frame, box and track keys matched. Of 23 detector keeper rows, six retained that role, nine became uncertain outfield assignments and eight became officials. Another 181 player rows became keeper estimates. The 187 total (117 Team 1 and 70 Team 2) are repeated observations, with 49 previously entering outfield geometry. Shape now uses 2,523/3,493 outfield rows. Reviewed frames 1395, 1524 and 1577. Missing tracks still cause gaps, including frames 1574–1576 and 1578. No imputation. CPU run including render and verification took 18.10 s. All 15 keeper, shape and person evaluation tests passed. The video, CSVs, evaluation and evidence remain local.

**Decision** — Keep the baseline intact and use the keeper overlay for review on this recording only. Independent validation across kits and orientations remains open.

## December 24 — goalkeeper labels in the visible shape pilot

Regenerated `outputs/team-shape-25s/visible_shape.mp4` from the unchanged caches. All 23 goalkeeper observations were already excluded from outfield counts and shape, with unknown final teams. Fifteen still carried a cumulative outfield majority. Analytics now masks those labels on goalkeeper rows and draws a white diamond with `GK | Team unknown`. Vote counts remain historical diagnostics. No reliable goalkeeper team evidence is available.

Verified all 279 video frames and reviewed edge and midfield examples. Both `frames.csv` and `teams.csv` match the previous run byte for byte. All 3,806 non-goalkeeper rows are unchanged. All five targeted tests passed. The previous output remains in `outputs/team-shape-25s-before-keeper-label/`.

**Limitation** — The label follows the detector on each frame. Track 114 shows the green keeper as goalkeeper on frame 1523 and player on 1524, where the red assignment returns. Applying one role to the entire track would change existing outfield results and could propagate identity switches. No tracking or upstream classification was changed.

## December 24 — visible team shape complete for the pilot

**Decision** — Pause pitch calibration work. Retain dense PnLCalib as the preferred experimental model only. Its coordinates are unreliable and unused. This is an approximate, perspective-dependent description of visible tracked observations. No verified formations or physical distances.

**Run** — `scripts/team_shape.py` reused the extended 120–145 s segment, D-p10-a80 and baseline cumulative team predictions. No new inference, calibration or annotations. Verified one video and 279 frame, 558 team-frame and 3,829 observation records under `outputs/team-shape-25s/`. Analysis took 0.036 s. Validation, analysis, rendering and readback took 15.68 s total.

| Result | Team 1 | Team 2 |
|---|---:|---:|
| Assigned observations | 1,676 | 1,507 |
| Mean assigned per frame | 6.01 | 5.40 |
| Used for shape | 1,434 | 1,138 |
| Frames with a hull | 253 | 182 |

Both hulls were available on 166/279 frames. Of 3,665 player-coded rows, 3,183 had an assigned team (86.85%), 482 remained unknown and 611 assigned rows were uncertain. Shape used 2,572 rows (70.18%). The 141 referee and 23 goalkeeper labels were excluded. Offscreen players, missed detections, track changes and role errors can shift the visible center or shrink the hull. At 142.22 s a blue-shirted player appears labeled REF (track 148), so the cached role may incorrectly exclude that observation. This is a visual flag only.

**Validation** — Four new tests passed. The Python suite ran 52 tests with 49 passing and three opt-in integration checks skipped. Independently matched every source row, normalized foot point, frame count, team centroid, axis standard deviation and available hull area against the exports using standard statistics and the existing SciPy installation for the hull cross-check. All 279 video frames decoded at the intended size and sample rate. Reviewed representative frames. Generated files remain ignored.

**Next review** — Open `outputs/team-shape-25s/visible_shape.mp4` and compare the assigned and used counts before interpreting a change in shape. Keep calibration paused.

## December 24 — earlier dense PnLCalib audit and Roboflow comparison

The owner observed frequent misalignment and preferred dense when available. The proposed Roboflow follow-up below is paused.

**Verified** — Native PnLCalib MPS results show dense 94/279 (33.69%) and sparse 132/279 (47.31%). Rechecked both weight hashes, 279 raw/camera cache pairs and dense video. The pinned CPU solver reproduced 106 estimates and 173 failures. Projection agreed within 5 × 10⁻¹¹ px. No confirmed integration bug. No line survived both endpoint thresholds. Insufficient direct landmarks caused 173/185 dense rejections. On 72/94 accepts there was no inlier outside the central ±10 m square. Among 128 approximate independent image readings on 11 accepted frames, 49/50 circle positions but only 6/30 penalty-area or goal positions aligned within 10 px. See local `outputs/pitch-audit-25s/audit.json`.

**Implemented, pending native verification** — Roboflow acquisition and model/device checks, 32-point confidence cache, robust homographies, quality flags, synchronized B video and joint comparison on matched frames. Google Drive DNS failed and Torch import aborts here. No Roboflow weights, inference result, scores or video have been verified. 48 Python and 3 UI tests passed including a temporary mock-pose comparison with the real D/team rows. No previous experiments, detections or person annotations changed.

### Initial optical-flow and integration checks

**Verified here.** The [runbook](PITCH_PILOT.md) covers the pinned adapter, dense A, sparse B, caches, quality checks, two synchronized renderers and schema v2 import. Verified the extended source, D-p10-a80 and fixed team cache across 279 sampled frames (120–145 s), 76 IDs, 3,829 observations (3,665 outfield, 23 goalkeeper and 141 referee predictions). No player inference or association rerun. The manual calibration and private labels are unchanged.

All 278 motion steps passed. Median inlier count 1,063.5, median inlier ratio 96.78%, median residual 0.170 px, maximum step median 0.673 px. Motion work took 4.92 s excluding decode and initial grayscale. Local scale ranged from 0.9887 to 1.0172. Across 25 direct SIFT checks spanning 11 steps each, median pair transfer residual was 0.45 px, maximum pair median 0.97 px. This supports a sparse trial. It establishes no absolute positioning accuracy or response to cuts.

40 Python tests including local checks and 3 Node tests passed. The isolated interpreter also passed all 10 pitch tests. Real observation rows with simulated camera solutions and failures round-tripped through SQLite for both configurations. Repeat import added zero rows. Temporary codec test passed. No simulated results are pilot scores.

The initial setup blockers were resolved by the owner's native run. See the audit above for current blockers.

## December 24 — extended role-refinement experiment

Completed the requested 317-second offline experiment in `scripts/refine_roles.py`. No new detector, embedding inference, association, pitch mapping or dependencies. All 62,655 human detections across 3,538 frames were retained. Both variants use namespaced D-p10-a80 IDs within [1339,1618) and frozen ByteTrack IDs elsewhere (full-recording D is unavailable). The baseline uses existing fixed team centroids, crop and voting logic across the full recording. The improved pass compares the torso to nearby grass, fits multiple detector-seeded special-role LAB prototypes (two goalkeeper, three referee), and uses 1.1-second track-local evidence with gap, displacement and color-change guards. Team voting resets on special-role interruptions. Reference labels were opened only after predictions were frozen; no label-driven threshold tuning.

| Matched known-role metric | Baseline | Experimental |
|---|---:|---:|
| Accuracy (171) | 160/171 (93.57%) | 138/171 (80.70%) |
| Outfield precision / recall | 93.08% / 100% | 99.15% / 78.38% |
| Goalkeeper precision / recall | Undefined / 0% | 45.45% / 100% |
| Referee precision / recall | 100% / 66.67% | 50.00% / 94.44% |
| Raw team accuracy / coverage | 131/133 (98.50%) / 133/153 (86.93%) | 104/104 (100%) / 104/153 (67.97%) |
| Cumulative team accuracy / coverage | 131/133 (98.50%) / 133/153 (86.93%) | 103/103 (100%) / 103/153 (67.32%) |

Confusion matrices (rows true player, goalkeeper, referee; columns predicted player, goalkeeper, referee, unknown):

- Baseline: [148,0,0,0]; [5,0,0,0]; [6,0,12,0].
- Experimental: [116,6,17,9]; [0,5,0,0]; [1,0,17,0].

Ten of eleven original errors recovered through color (five keepers, five referees); the occluded referee at 255 seconds remains missed. Thirty-two previously correct outfield labels were lost, including 23 incorrectly reassigned and nine abstentions. Direct color caused 15 false reassignments, history caused eight and nine historical conflicts abstained. One referee prototype is strongly red in LAB (a* +34.3), indicating possible detector-seed contamination. Color distances also compare locally masked features against team centers derived with the original mask. Both issues warrant review before using these predictions downstream. Team accuracy among assigned improves at substantial coverage cost. The full-recording baseline team scores are a new comparable replay of existing classification logic; the original saved team score used only two frames with team predictions. Detection boxes and matching are identical.

Timing on CPU: shared validation/decode/feature extraction 42.83 s, baseline voting 0.53 s, prototype fitting/refinement/voting 1.75 s, 45.61 s before rendering and 61.59 s total. Both videos were verified at 279 frames (120–145 s). Outputs are local under `outputs/role-refinement-extended/` (`roles.csv`, `metrics.json`, `baseline.mp4`, `improved.mp4`). Synthetic foreground/background and prototype checks passed. All 62,655 output detection keys are unique.

**Decision:** retain the December 23 baseline. The experimental refinement fails the overall accuracy comparison despite markedly better special-role recall. Next review detector-seeded prototype purity and consistent feature representations before designing a conservative role gate, using the frozen results. Additional annotation remains deferred until needed for a specific validation.

## Session handoff — 2026-12-23

**Working baseline.** Use `data/match_extended.mov` and the cached 11.16 FPS detections (stride 3, YOLO FP32 MPS, image size 1280, confidence 0.25, NMS IoU 0.70). Keep D-p10-a80 BoT-SORT with sparse optical-flow camera compensation, SoccerNet OSNet, proximity 0.10, appearance 0.80, high/new 0.50, low 0.25, match 0.85 and 33 updates of retention (2.957 s). Use fixed LAB jersey clusters and gated cumulative voting downstream, retaining raw labels and abstentions. Keep original D IDs. Stitching and the roster registry remain experimental.

**Next session — recommended first action.** Audit the 11 matched role errors in `outputs/person-evaluation-10` under `matches`. Use `detection_row` as the one-based data row in `outputs/phase1-extended/detections.csv` (exclude the header, count ball rows). Inspect the six-digit `output_frame` JPEG in `outputs/person-annotation-10/frames/`. Summarize the five goalkeeper and six referee errors by visible cause or unknown before proposing any role change. Use the current labels and cached results.

**Annotation decision.** The 10 completed frames are sufficient for preliminary development. Defer additional annotation until a specific analytic validation question requires it. These independent frames cover one recording and were reviewed with model suggestions. They cannot establish generalization, identity persistence, IDF1, HOTA, identity switches or pitch accuracy. Tactical analytics remain paused.

### Ground-truth evaluation

The [local editor](PERSON_ANNOTATION.md) supports full-frame correction, multi-selection, bulk edits, undo, autosave and JSON backup. Three UI handler tests and three evaluator tests passed during development. All 10 frames (15–300 s) are marked complete. Frame keys and provenance match. The saved report's SHA-256 values match both `outputs/person-annotation-10/reference.json` and `outputs/person-annotation-10/predictions.json`. Keep these files, images and `outputs/person-evaluation-10` local and unchanged.

| Measure | Saved result | Scope |
|---|---|---|
| Person detection | 94.65% precision (177/187), 97.79% recall (177/181) | One-to-one IoU ≥ 0.50. Of 190 predictions, 177 matched, 10 were false positives and 3 were ignored. Four people were missed. |
| Detector role | 93.57% correct (160/171) | Matched known roles only. Correct outfield 148/148, referee 12/18, goalkeeper 0/5. All 11 errors were labeled outfield by the detector. |
| Raw team | 32/33 correct when assigned (96.97%) | 33/38 assigned, 5 abstentions, 32/38 correct overall when available (84.21%). |
| Cumulative team | 33/34 correct when assigned (97.06%) | 34/38 assigned, 4 abstentions, 33/38 correct overall when available (86.84%). |

Six unknown people count for detection only. Three ignore regions excluded unmatched predictions with ≥50% of their own area inside a region. Of 153 matched people with known team, only 38 had team outputs available, all near 125 and 140 s in the classifier's own fitting window. The other 115 are unavailable. The single extra correct assignment is preliminary evidence. Role scores describe the original detector, before any role refinement.

### Completed tracking and sampling comparisons

The short A/B/C/D runs, 3 × 3 appearance sweep, conservative stitching pilot, 25-second team and registry comparisons, and full-rate sampling comparison are complete. Both rates covered the same 120–145 s source interval [4017,4854) with pre-roll [3849,4017). Both used MPS detection and OSNet. Retention stayed at 2.957 s (33 vs 99 updates), with appearance smoothing adjusted for elapsed time.

| D-p10-a80 | Scored frames | IDs | Median observed | Association coverage | Gap intervals | Total gap track-seconds |
|---|---:|---:|---:|---:|---:|---:|
| 11.16 FPS | 279 | 76 | 3.226 s | 89.76% | 68 | 27.33 |
| 33.48 FPS | 837 | 100 | 0.717 s | 92.17% | 164 | 37.22 |
| 33.48 FPS viewed at original instants | 279 | 89 | 1.703 s | 92.03% | 85 | 30.38 |

Full rate gained 2.27 percentage points of coverage at common instants but yielded shorter tracks, more gaps and higher cost. Tracking before render took 16.68 vs 30.77 s. Detector prediction took an estimated 53.12 vs measured 158.17 s including warm-up. The largest recorded stage peak RSS was 1,282 vs 1,499 MiB. This favors the lower-cost 11.16 FPS baseline for development. Fragmentation, role changes and ambiguous reassignments remain unresolved. See `outputs/fps-full-tracking-25s/comparison.csv` and [measurement caveats](TRACKING_EXPERIMENTS.md#controlled-full-source-fps-experiment).

### Team and identity pilot details

Registry ablation (same 279 frames, cached inputs) — delayed initialization, recent historical team evidence and short uncertain continuity evaluated independently, plus combined. Original: 1,895 assigned rows (49.49%), 86 gaps/1,213 missing samples. Delayed: 1,851 (48.34%), 84/1,248; history: 2,012 (52.55%), 72/1,251; continuity: 1,989 (51.95%), 66/1,160; combined: 2,000 (52.23%), 64/1,270. Continuity preserves every original assigned observation, adds 94, and reduces gaps by 23.3%; history loses 169 original assignments and increases ambiguity (706→929). Delayed uses three consecutive compatible observations before allocation; history requires three recent consistent raw team/appearance observations, forbids historical-only allocation and learning; continuity permits at most two samples since reliable evidence, with existing track, compatible role/team, cosine ≥0.86 against prototype and last feature, and endpoint displacement ≤0.75 box heights. No threshold relaxation, roster violations, duplicate simultaneous IDs or dropped source observations. On common assigned rows each variant has the same missing-sample count as the original; higher coverage and shorter gaps do not establish correct identity. Only continuity was rendered (279 frames verified). Outputs and numerical comparison: `outputs/identity-registry-improvements-25s/`. Reproduce variants with `--variant delayed|history|continuity|combined --no-render --output-dir <fresh path>`; render selected run with `--render-existing <run path>`. Identity ground truth remains pending.

Roster identity registry pilot — complete on the existing 279-frame (25.003 s) D-p10-a80 window, using verified cached tracks, team predictions and OSNet features. The team classifier produced 79.35% raw and 86.85% aggregate player coverage, with eight IDs receiving mixed votes. The registry preserves all 3,829 rows and original IDs. It assigns 1,895 rows (49.49%), with 10 outfield identities per team and four official hypotheses, 18 cross-track reassignments and 71 same-track reacquisitions. The 23 goalkeeper observations remain unknown because team affiliation is unavailable; each team retains one reserved keeper slot. On the same 1,895 assigned rows, D has 34 IDs/494 missing samples and the registry has 24 IDs/1,213 missing samples. The coverage loss and longer gaps require review; identity accuracy is unmeasured. All original CSV fields were reconciled, no simultaneous duplicate persistent IDs were found, and the 279-frame video passed readback. Total CPU stage runtime 14.80 s including rendering. Outputs: `outputs/team-pilot-identity-registry-25s/`. Reproduce with `.venv/bin/python -u scripts/identity_registry.py --output-dir outputs/team-pilot-identity-registry-25s-rerun`. No neural inference or tracker replay was needed.

Extended-recording team pilot — integration code prepared for D-p10-a80 on the 25.003 s window [1339,1618), with the original pre-roll from 1283. Source-frame inspection confirms both kits, camera movement and player interactions. Cache audit confirms 4,266 scored human detections and 5,302 required appearance rows (3,350 reusable, 1,952 missing). Native expansion, association and team classification subsequently completed in the owner Terminal. Commands and review criteria are in [tracking experiments](TRACKING_EXPERIMENTS.md#extended-recording-team-classification-pilot). Team labels remain independent of association. Further development uses the extended recording, minimum 20-second tests and at most two configurations per identical-footage visual comparison.

Phase 4.5B — owner completed nine native motion-only configurations and D on the native MPS path using SoccerNet OSNet embeddings. C and D have promising but mixed short-window continuity results; B remains the tuned ByteTrack control. The owner completed the short appearance/proximity sweep. A conservative offline stitch pilot over D-p10-a80 is implemented and run; appearance decision-influence instrumentation remains unimplemented. Full-length replays and formal IDF1/HOTA/IDSW await later approval and reference annotations. Tactical analytics remain postponed.

## Phase 0 history

| Phase 0 task | Status | Evidence |
|---|---|---|
| Inspect environment | Complete | Native ARM64 and tool inventory |
| Initialize Git repository | Complete | Owner initialized, connected private remote and pushed; local main at 8da4bc6, tracks origin/main with 0 ahead / 0 behind and clean worktree at start of Phase 1. Live remote lookup blocked by DNS. |
| Research four proposed resources | Complete | Primary-source findings in RESEARCH.md |
| Recommend CV foundation | Complete (proposal) | Soccer-specific player checkpoint path and published MPS support |
| Propose modular architecture | Complete (proposal) | ARCHITECTURE.md |
| Establish 15-hour MVP roadmap | Complete (proposal) | ROADMAP.md |
| Create persistent documentation and ignore rules | Complete | Nine requested files created; git check-ignore confirms local environment, videos, weights and output paths ignored |
| Identify smallest test sample | Complete (proposal) | SoccerTrack MOT 118577 with paired labels |

## Phase 1 work

| Task | Status | Evidence |
|---|---|---|
| Recover context and verify Git status | Complete | Read all documentation, verified local initial commit and upstream |
| Isolate Python environment | Complete | uv created .venv using native CPython 3.13.5, arm64 |
| Install detection dependencies | Complete | Owner installed in .venv; package metadata verified (torch 2.16.0, torchvision 0.29.2, OpenCV 5.1.0.95, Ultralytics 8.4.254, gdown 7.0.1). Torch import blocked in sandbox. |
| Verify MPS | Complete | External run metrics report MPS built/available, successful MPS tensor test and device_requested=device_actual=mps; corrected runner verifies active backend before and after inference. |
| Identify suitable alternative clip | Complete (source reviewed) | SoccerTrack gated; Wikimedia amateur soccer aerial clip CC BY-SA 4.0, source details in RESEARCH.md |
| Acquire soccer checkpoint and clip | Complete | Owner acquired both; SHA checks, checkpoint archive CRC, static metadata and successful video decode verified. |
| Prepare detection runner | Complete | scripts/detect_clip.py passed CLI, compilation, simulated device checks and full external MPS run. |
| Process ten seconds on MPS | Complete | 100 sampled frames, 10.01 seconds, 17.49 seconds processing time, 5.72 processed FPS; CPU comparison remains deferred. |
| Annotated video and metrics | Complete | 100/100 output frames independently decoded; 1,324 valid CSV rows reconcile with metrics JSON; representative frame review complete. |
| Commit and push Phase 1 | Complete | Owner reports push; local main at 32f1a11 tracks origin/main with clean tree at start of Phase 2. |

## Environment inventory

| Item | Verified local observation |
|---|---|
| Git | 2.54.0 (Apple Git-157), branch main, owner-configured origin |
| OS / CPU architecture | macOS 27.3 (26C62), Darwin ARM64, native Python arm64 |
| CPU / RAM | M4 Pro, 12 CPU cores, 24 GB unified memory reported by owner; sysctl denied in Phase 0 |
| Available storage | Approximately 61 GiB available |
| Python | 3.13.5, native framework interpreter; isolated .venv verified |
| uv | 0.13.12 |
| SQLite | 3.54.0 |
| Homebrew / developer tools | brew on PATH; Xcode command line tools present |
| ffmpeg, ffprobe, gh | Not found on PATH in Phase 0 |
| MPS | Successful corrected external MPS detector run verified from outputs; CPU comparison untested |
| Internet | Web research works; local terminal DNS failures for PyPI, GitHub, Google Drive, Wikimedia |

## Verified input assets

- Checkpoint: `models/football-player-detection.pt`, SHA-256 `75b09c377fbf9d0791d23f6cfb689f5aed6eaa43a6818bd1fb884cf7507fffaf`. ZIP integrity check passed across 605 entries. Static pickle opcode inspection (without deserialization) shows YOLOv8x training base, version 8.2.11, four classes (ball, goalkeeper, player, referee), task detect, AGPL-3.0.
- Video: `data/soccer_sample.webm`, SHA-1 `0b2eb0e6537ac8af748ae88b7eeaaeac39cd43d5` matches Wikimedia. OpenCV decoded 3840 × 2160 frames at 29.970 FPS, 959 frames reported (31.999 seconds). Initial aerial frame contains very small players, two small goals, and people/objects outside the active playing area. This is a challenging viewpoint and not representative of Purdue footage.
- Representative source and annotated frames saved into ignored `outputs/phase1-review/`; see qualitative review below.

## Decisions

- Use the upstream Roboflow Sports soccer-player detector candidate for Phase 1, without Sports/Supervision dependencies. Use OpenCV and Ultralytics/PyTorch only for the experiment, plus gdown for download.
- Use one small genuinely licensed Wikimedia clip for smoke testing; reserve SoccerTrack v2 for labeled evaluation following gated access.
- Sample approximately 10 FPS for the first 10 seconds at model resolution 1280. Record the output dimensions, frame stride, hashes and actual device. MPS established as the working local baseline. CPU comparison deferred because the sandbox cannot import PyTorch and the owner requested finalization after the successful MPS run.
- Owner directs the future tactical question. Tracking, pitch mapping and tactical analytics are deferred.

## 2026-12-23 — inference device verification fix

The owner reported that running in a normal Terminal successfully imports PyTorch, calculates a tensor on MPS, loads the detector and reports class IDs 0=ball, 1=goalkeeper, 2=player, 3=referee. The first prediction then raised `RuntimeError: Requested mps, got cpu` from the runner's device check. No successful output directory was published.

Root cause verified from the installed Ultralytics 8.4.254 source: `BasePredictor.setup_model` deep-copies the checkpoint into an AutoBackend. The native PyTorch backend transfers its copy to the selected device and actually runs that copy's forward method. The original `YOLO.model` can remain on CPU, so the old parameter check could not establish an inference device mismatch. The predictor preprocesses frames onto its own device. The corrected runner verifies the predictor's selected device, backend device and all active native-model parameter devices in the `on_predict_start` callback before warmup/frame inference and again after prediction. It fails on a mismatch, keeps MPS fallback disabled, and prints the verified device after the first successful prediction. The unified `quantize=32` option replaces the deprecated `half=False` and preserves FP32 computation.

Source inspected: installed `ultralytics/engine/predictor.py` (setup_model, preprocess, inference, on_predict_start), `ultralytics/nn/autobackend.py`, `ultralytics/nn/backends/pytorch.py`, and `ultralytics/cfg/__init__.py` (deprecated half flag and quantize values). Source logic, syntax and simulated device cases were initially checked; the owner subsequently executed this command successfully:

```bash
.venv/bin/python -u scripts/detect_clip.py --source data/soccer_sample.webm --model models/football-player-detection.pt --device mps --output-dir outputs/phase1-mps
```

The resulting metrics confirm device_actual=mps and precision=fp32. CPU benchmark remains pending.

## Phase 1 benchmark and evaluation — verified 2026-12-23

External run artifacts (ignored by Git):

- `outputs/phase1-mps/annotated.mp4` — 1920 × 1080, silent, 100 frames at approximately 9.99 FPS, 10.01 seconds; all frames independently decoded.
- `outputs/phase1-mps/detections.csv` — 1,324 rows, one retained detection per row, coordinates in 1920 × 1080 output pixels. Source-frame indices and timestamps verified against stride and source FPS; class IDs, confidence bounds and box coordinates verified.
- `outputs/phase1-mps/metrics.json` — run settings, SHA-256 inputs, device/versions, class summaries and performance. Input hashes independently recomputed and all class counts, mean, median, minimum and maximum independently reconciled with CSV.
- `outputs/phase1-review/` — local extracted review frames (source and overlay).

Configuration: pretrained YOLOv8x-based soccer detector; native PyTorch 2.16.0 on Apple MPS, FP32, Ultralytics 8.4.254, OpenCV 5.1.0, Python 3.13.5 arm64. Source 3840 × 2160 at 29.970 FPS, every third frame sampled, output 1920 × 1080, inference size 1280, confidence threshold 0.25, NMS IoU 0.7.

| Metric | Actual measured result |
|---|---:|
| Source footage processed | 10.01 s |
| Frames processed / decoded output | 100 / 100 |
| Model load time | 0.078 s |
| Prediction time (includes first-frame setup and pre/postprocessing) | 15.82 s |
| Prediction throughput | 6.32 FPS |
| Processing time (decode, prediction, drawing and encoding) | 17.49 s |
| Processing throughput | 5.72 FPS |
| Reported peak process RSS | 1.26 GiB |
| Sampled peak MPS tensor allocation | 0.26 GiB |
| Sampled peak MPS driver allocation | 1.31 GiB |

Memory readings overlap on unified memory and should not be summed. MPS allocation snapshots may miss transient peaks. Processing time excludes checkpoint loading, output re-decode and input hashing. CPU FPS and MPS speedup over CPU are unknown.

### Retained detections and confidence

| Class | Boxes | Frames with at least one box | Mean | Median | Min | Max | [0.25, 0.50) | [0.50, 0.75) | [0.75, 1] |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Player | 1,309 | 100/100 | 0.653 | 0.712 | 0.251 | 0.905 | 296 | 479 | 534 |
| Ball | 12 | 12/100 | 0.412 | 0.379 | 0.274 | 0.822 | 10 | 1 | 1 |
| Referee | 3 | 3/100 | 0.379 | 0.373 | 0.295 | 0.469 | 3 | 0 | 0 |
| Goalkeeper | 0 | 0/100 | — | — | — | — | 0 | 0 | 0 |

Player detections average 13.09 per sampled frame (median 13, range 8–18). Player confidence quartiles are 0.521, 0.712, 0.801; 296/1,309 (22.6%) fall below 0.50 and 534/1,309 (40.8%) reach 0.75. These are box-level score distributions, with repeat observations of the same people, possible false positives and duplicate classifications. Ball appears in 12% of sampled frames as a model prediction, usually at low scores. The goalkeeper role was never predicted; goalkeeper presence/identity is not labeled. Referee predictions likewise do not establish referee presence. No ground-truth labels, measured precision/recall, or calibrated correctness probabilities exist for this clip.

### Qualitative frame review

Owner reviewed playback and reported generally good player detection with occasional grass false positives. Assistant inspected annotated frames 0, 16, 30, 45, 60 and 90 (source frames 0, 48, 90, 135, 180 and 270), including matched source review. Observations:

- At 0.0 s, boxes align with many visible people; two partially overlapping player predictions occur near the right-side action. People outside the main play area are also detected.
- At 1.6 s, the strongest ball prediction (0.822) is a small box at approximately (1042, 473)–(1051, 481). It is a plausible ball candidate; its correctness is not ground-truth verified.
- At 3.0 s, a player prediction at (1209, 52)–(1234, 82), confidence 0.814, encloses grass with no apparent person. Both goals are labeled player (0.320 and 0.630), and the miniature goal near the upper left also receives a player box (0.276). This confirms that high scores do not guarantee correctness.
- At 4.5 s, the blue figure near (894, 496)–(907, 526) is simultaneously predicted as player (0.549) and referee (0.469). Its actual role is unclear. A small light object resembling the ball is visible near the moving players with no ball output in this frame.
- At 6.0 s, the orange-shirted figure around (1080, 410) and gray figure around (1345, 430) appear without boxes, suggesting missed person detections; a small white object resembling a ball is visible but not labeled. At 9.0 s, boxes again cover goals/grass and a ball candidate is labeled 0.314.
- Large overlapping labels obstruct some small players in the annotated preview. The source/CSV comparison is clearer for review.

This is a convenience sample of frames with visible errors, not a systematic annotated evaluation. The steep aerial camera, tiny people/ball and small-sided game differ from expected Purdue footage. Do not infer a measured false-positive rate, recall, role accuracy, or transferability. Evaluate ground-truth labels from a separate match and tune thresholds/resolution later.

### Full-match estimate

Assuming a 90-minute video, the same 29.97 FPS source and stride 3 would yield about 53,946 sampled frames. At the observed prediction throughput (6.323 FPS), prediction alone would take ~142 minutes (2 h 22 min). At measured processing throughput (5.716 FPS), decoding, prediction, overlay and encoding would take ~157 minutes (2 h 37 min, about 1.75× footage duration). This extrapolation from one short run is illustrative, not a measured full-match benchmark. Scene complexity, actual sampling, sustained thermal behavior, disk/codec cost, and future processing stages could change it.

## Remaining limitations and next gate

- The external MPS run and evaluation satisfy the Phase 1 detection smoke test. CPU comparison is deferred, so no measured MPS speedup claim. The restricted terminal still fails to import PyTorch because of denied CPU feature sysctl reads ([Codex issue #69472](https://github.com/openai/codex/issues/69472)).
- Formal player/ball/role accuracy, representative match evaluation, model threshold selection, longer-run performance and tracking remain unverified. Phase 2 tracking baseline completed; quantitative tracking accuracy remains unverified.
- Git writes require the owner's local Terminal in this workspace because .git/index.lock creation was denied. Videos, weights, generated outputs, caches, and .venv are Git-ignored. Phase 1 was committed and pushed by the owner; Phase 2 has separate working-tree changes.

## Phase 2 work — 2026-12-23

| Task | Status | Evidence |
|---|---|---|
| Verify Phase 1 commit and input cache | Complete | main tracks origin/main at 32f1a11. Verified input hashes, 100 sampled frames/stride 3, exact MPS FP32 inference settings, box bounds, classes, timing and counts. |
| Inspect ByteTrack and dependency | Complete | Installed Ultralytics 8.4.254 native BYTETracker accepts NumPy-backed detection boxes and requires lap>=0.5.12. |
| Integrate and prepare tracking runner | Complete | `scripts/track_clip.py` reuses Phase 1 cache, records native tracker config and detected-box row provenance. CLI, syntax, simulated gap/filter checks and actual 100-frame external run passed. |
| Install lap | Complete | External run reports lap 0.5.14. |
| Execute native ByteTrack | Complete | External run processed 100 cached MPS frames using CPU ByteTrack. Restricted terminal still cannot import PyTorch. |
| Export/inspect actual raw and filtered tracking data/video | Complete | Both MP4s independently decoded to 100 frames; 1,089 track rows verified against original cache; 24 summary records independently reconciled. |
| Measure continuity, false positives and performance | Complete (baseline descriptive evaluation) | Measured timing and continuity, owner and assistant reviewed overlay. Labeled accuracy and challenging-motion testing deferred. |
| Commit/push Phase 2 | Blocked in sandbox | Reviewed changes and ignored output paths; exact manual commands below. |

### Experimental decisions

- Exact same 100 sampled frames, with no new inference; uses 1,309 player + 3 referee predictions (1,312 human boxes), goalkeeper 0. Exclude 12 ball predictions from tracking, leaving Phase 1 intact. Detector and tracker stages remain separate (verified cached MPS detections, ByteTrack CPU association).
- Track high/new score threshold 0.50, low threshold 0.25, score fusion, match cost threshold 0.80, 10-sample lost buffer (~1 s). Original detection threshold limits low-score recovery. No team classification, field mapping, appearance ReID or training.
- Output track IDs are run-local. Matched rows preserve original class and confidence, measured detection coordinates and smoothed tracker coordinates. Advance tracker for every sampled frame even with no detections. No fabricated detections are exported for unmatched frames.
- Offline persistence filter hides IDs with fewer than three matched observations from filtered video; raw records and overlay retained. It has no movement requirement, so a stationary track can pass. Stable false positives can persist; short true appearances can be lost. Compare thresholds 1, 3, 5, 10 (counts only). Review potential ID switches qualitatively against source; descriptive gaps do not establish real-world identity-switch counts.

### Pre-tracking false-positive persistence check — verified from Phase 1 CSV

Used three small, manually selected image-space regions from the Phase 1 visual review. Counted cached player boxes whose centers fall inside each fixed rectangle in 1920 × 1080 pixels; frames are distinct sampled frames, and consecutive runs are computed from frame index. These are region-level observations, with no inferred tracking IDs.

| Region (x1, y1, x2, y2) | Boxes | Distinct frames | Longest consecutive run | Median score | Boxes >= 0.50 |
|---|---:|---:|---:|---:|---:|
| Grass patch (1200, 45, 1240, 95) | 73 | 73/100 | 55 | 0.779 | 65 |
| Right goal (1410, 350, 1460, 460) | 78 | 78/100 | 46 | 0.440 | 23 |
| Slow-moving blue person near left mini-goal (350, 210, 400, 260) | 101 | 100/100 | 100 | 0.745 | 100 |

Source frame 90 (3.0 s) visually supports the grass/goal false-positive interpretation; the blue person's presence is evident across the sampled review frames, but playing role cannot be verified. These selected regions demonstrate why permanence and high confidence alone cannot identify human vs background, and why rejecting stationary tracks would risk losing a real person. A three-observation filter may suppress brief false alarms, but persistent background detections are likely to survive. The subsequent track-level review below confirms persistent background errors survive the filter.

### External execution (completed)

```bash
uv pip install --python .venv/bin/python lap==0.5.14
.venv/bin/python -u scripts/track_clip.py --phase1-dir outputs/phase1-mps --output-dir outputs/phase2-bytetrack
```

## Phase 2 benchmark and evaluation — verified 2026-12-23

Preserved baseline: `outputs/phase2-bytetrack/`. All rows in `tracks.csv` matched their original Phase 1 detection row (frame/source frame/timestamp, raw class, confidence and measured box). Unique frame/track and input detection keys verified. Independently recomputed all 24 track summaries, duration/gap counts, confidence, center spans and temporal flags. SHA-256 source/weights/Phase 1 metrics/CSV matched. Both `annotated.mp4` and `annotated_filtered.mp4` independently decoded to 100 frames at 1920 × 1080, 9.99 FPS; source segment 10.01 s. Review snapshots in ignored `outputs/phase2-review/`. No tracker or detector settings changed after the experiment.

### Performance

| Component | Measured result |
|---|---:|
| Phase 1 MPS prediction | 15.815 s (6.32 FPS) |
| Phase 1 full detection processing loop | 17.494 s (5.72 FPS) |
| Phase 2 CPU association (100 frames) | 0.0587 s |
| Association throughput | 1,703 sampled FPS |
| Association cost per frame | 0.587 ms |
| Render both Phase 2 videos | 2.354 s |
| Total cached Phase 2 experiment, including preparation and output verification | 3.905 s |
| Estimated serial prediction + association | 15.874 s |

Association alone adds 0.371% of Phase 1 prediction time, or 0.336% relative to Phase 1 processing-loop time. The cached tracking experiment's 3.905 s includes rendering two outputs and does not represent pure per-frame tracker overhead. Combined 15.874 s adds the observed prediction and association durations from separate runs, excluding video rendering/other pipeline work. A full integrated processing benchmark has not been performed. Actual lap 0.5.14, Ultralytics 8.4.254, OpenCV 5.1.0; verified cached detection device MPS, tracking device CPU.

### Continuity and temporal filtering

| Metric | Actual result |
|---|---:|
| Eligible human-role detections | 1,312 |
| Matched track observations | 1,089 (83.0% of eligible boxes) |
| Emitted unique IDs | 24 |
| Frames containing tracks | 100/100 |
| Tracks per frame (mean; median; range) | 10.89; 11; 7–13 |
| Observations per ID (min; median; max) | 1; 40.5; 100 |
| Median observed duration | 4.054 s |
| Median first-to-last span (frame-inclusive) | 4.054 s |
| IDs spanning both first and last sampled frames | 4 (#2, #3, #4, #5) |
| IDs observed on every sampled frame | 2 (#3, #4) |
| IDs with at least one within-ID gap | 10/24 |
| Total within-ID gaps | 18 |
| Total missing samples inside each ID's first-to-last span | 47 |
| Longest individual gap | 8 sampled frames (~0.80 s) |
| Observed fraction within emitted ID spans | 1,089/1,136 = 95.9% |
| IDs with multiple predicted classes | 0 |

All matched rows carry detector class player. Three referee-coded and zero goalkeeper-coded detections did not yield tracked roles; ball is excluded by design. Association yield is a fraction of model boxes, including false positives, rather than a measured recall. Within-ID gap counts include lost/reacquired output and do not measure switches or fragmentation of real athletes. IDs may split or merge, and the same background patch can receive successive IDs. No reference identities, IDF1, HOTA, identity-switch count or player-level precision/recall were computed.

| Minimum total observations per ID (retrospective) | IDs retained | Boxes retained |
|---|---:|---:|
| 1 (raw baseline) | 24 | 1,089 |
| 3 (filtered baseline) | 22 | 1,086 |
| 5 (count comparison only) | 21 | 1,083 |
| 10 (count comparison only) | 16 | 1,045 |

Three-observation filter removed 2 IDs (8.3%) and 3 matched boxes (0.28%); 99.72% of matched boxes remain. Removed ID #8 has two observations at frames 0–1, ID #33 has one at 99. These rows are still preserved in `tracks.csv`. Visual review at frames 0 and 99 shows that both removed IDs cover apparent visible orange-clad people; short-track suppression can discard legitimate observations. The counts at 5/10 were computed in the original run and do not represent evaluated filters.

### Qualitative visual findings

Owner watched the tracking videos and reported generally consistent tracking IDs and good tracking of visible players, limited intense player movement, goalposts incorrectly tracked as players, occasional grass false positives, and promising results sufficient to continue development. These observations are the owner's qualitative assessment of this clip; there is no quantitative accuracy claim.

Assistant inspected raw/filtered overlays at sampled frames 0, 30, 45, 60, 90 and 99. IDs #3 and #4 consistently cover visible slow-moving people near the left miniature goal; both recur on all 100 frames. ID #4's box center span was only 6.58 px across the clip. The grass patch has ID #14 (54 observations) and later #26 (8, two gaps); the right goal has IDs #18 (40 observations) and #23 (6), and the left goal ID #27 (17). All these region-associated rows pass the persistence filter. The box covering the grass at sample 30 has score ~0.81, and at sample 90 its new ID #26 still covers the patch. At sample 60, an orange figure and gray figure are visible without tracking boxes, indicating possible missed detections/associations. At 0, 30 and 99, the orange figure near the right-center area appears under #8, #17 and #33 respectively, suggesting a candidate for fragmented identity review; no verified real-person identity link or switch count was established. Most inspected visible people appear plausibly associated, but the aerial clip has relatively little intensive overlap or movement.

### Future improvements (deferred, no tuning now)

- Pitch boundaries: later use quality-checked playing-area geometry with margin and contextual exceptions for sideline/restart activity and officials. A mask may reduce off-pitch grass predictions but cannot alone remove goals or false positives within the pitch.
- Spatial patterns: flag repeatedly occupied fixed background regions and known goal geometry; compare across camera motion and context. A fixed pixel mask can fail after a pan/zoom.
- Appearance: evaluate person crop texture, shape/size, color and appearance embeddings to distinguish humans/equipment/grass and support association in crowded crossings. Tiny aerial crops may limit appearance reliability.
- Track-level filtering: combine confidence distributions, duration, box geometry, location, context, appearance and gaps with explicit uncertainty. Evaluate true-person losses and background suppression against labels before changing the baseline.
- Stationary tracks remain eligible. A defending player maintaining shape, a goalkeeper waiting, an official standing or a player preparing a restart can be legitimately stationary. Movement magnitude is affected by frame sampling, camera and scale. Observations #3/#4 and persistent grass/goal examples demonstrate that duration and motion alone cannot reliably decide human validity.
- Test on a longer and more representative match clip with intense sprints, close marking/crossings, prolonged occlusion, entries/exits, set pieces and camera movement when available. Use labeled independent clips for detection precision/recall, track fragmentation, HOTA/IDF1 and identity switches. Evaluate sustained compute separately. No tuning, team classification or pitch mapping performed in this phase.

## Phase 2 gate and manual Git commands

Initial tracking experiment complete and reviewed; keep the current configuration and both detection/tracking outputs as the baseline. Phase 3 must wait for owner approval. Git staging remains blocked by protected `.git/index.lock`. Git ignore verification confirms local environments, caches, input videos, models and output files are excluded.

```bash
git add README.md docs/ARCHITECTURE.md docs/LEARNING_TRACKER.md docs/PROGRESS_TRACKER.md docs/RESEARCH.md docs/ROADMAP.md scripts/track_clip.py
git diff --cached --check
git diff --cached --stat
git commit -m "Complete Phase 2 ByteTrack baseline and evaluation"
git push origin main
```

## Phase 2 compatibility maintenance — new match footage (2026-12-23)

The owner provided new soccer footage with consistent team uniforms and generated a detection cache at `outputs/phase1-match/`. Local main tracks the locally recorded origin/main at `1d0ac55` (Phase 2 ByteTrack). New footage rights for redistribution remain unverified.

| Recorded input/output | Original cache | New match cache |
|---|---:|---:|
| Source resolution | 3840 × 2160 | 2080 × 1090 |
| Source FPS | 29.97003 | 34.14146 |
| Sample stride | 3 | 3 |
| Sampled FPS | 9.99001 | 11.38049 |
| Source frames decoded | 300 | 342 |
| Source duration (s) | 10.01000 | 10.01714 |
| Processed / verified frames | 100 / 100 | 114 / 114 |
| Output resolution | 1920 × 1080 | 1920 × 1006 |
| Detection rows | 1,324 | 2,170 |
| Eligible human-role rows | 1,312 | 1,931 |

Root cause: the old loader required both processed and verified frame counts to equal 100. The new clip has 114 of each due to its source FPS; its duration remains within the old 0.01-second tolerance and all other original settings match. The new CSV contains 1,620 player, 300 referee, 11 goalkeeper and 239 ball rows across all 114 frames. These are predicted box counts, not role accuracy.

Fixed `scripts/track_clip.py`: derive clip-specific timing/shape from recorded metadata and validate internally consistent frame counts, positive dimensions/FPS/stride/durations, decoded-source and output sampling relationships, supported timestamp method, recorded requested/actual device consistency, source/checkpoint SHA-256, required CSV fields, row timestamps/class IDs/confidence/box bounds, and class totals. Rendering checks recorded source resolution and FPS, decodes the recorded source segment, samples the correct frames, renders at the recorded output size/FPS, and verifies frame counts and dimensions. Empty valid detections/tracks can produce empty CSVs, null track-length summaries and unannotated review videos. Tracker settings and original temporal filter preserved.

Verified: both real caches load successfully with matching hashes and counts. Simulated associations and actual OpenCV rendering/readback exercised every sampled frame for both clips in temporary ignored output folders (100 and 114 frames respectively, expected resolutions/FPS). Five regression tests passed covering different device/settings/stride/duration, empty detections, invalid metadata, invalid row data, and inconsistent counts. Syntax and CLI checks passed. Native ByteTrack execution of the new clip subsequently succeeded in the owner's Terminal; its cache was independently validated during Phase 3A. No YOLO rerun or baseline output changes. This is compatibility maintenance within Phase 2, not Phase 3.

Use the existing lap 0.5.14 environment in the normal Terminal:

```bash
.venv/bin/python -u scripts/track_clip.py --phase1-dir outputs/phase1-match --output-dir outputs/phase2-match
```

The new output directory was checked to be available. Prior outputs are never overwritten by the runner.

Detector review: `detect_clip.py` already derives source dimensions/FPS, uses configurable duration, target sample FPS, inference size and confidence, and validates encoded output against actual processed frames. No fixed frame-count check. Remaining deliberate constraints/defaults are 1920-pixel output long-edge cap, FP32, 0.7 NMS IoU, CPU/MPS device choices, frame-index/FPS timestamps (approximate for VFR), and a clip starting at frame zero with integer stride. No detector changes were made during compatibility maintenance. Phase 3A subsequently approved.


## Phase 3A — team classification (verified 2026-12-23)

### Baseline and provenance

Owner reports newer footage has consistent uniforms and more representative movement, promising player/referee detection, and frequent tracking ID changes. These are qualitative observations. The new tracked clip has 114 sampled frames (10.017 s at 11.3805 FPS), 1,679 human-role track observations across 40 emitted IDs, 14 IDs with within-ID gaps, 29 gap intervals, 56 missing samples inside ID spans and 11 IDs with multiple predicted roles. These are descriptive tracking observations rather than measured identity switches. Raw detection/track caches and source/checkpoint hashes were verified; each tracking row was reconciled with its Phase 1 detection row. Phase 1 match contains 2,170 detections. No YOLO or ByteTrack run was repeated. Rights of the supplied footage for redistribution remain unverified.

| Task | Status |
|---|---|
| Validate and reuse new caches | Complete; checked hashes, keys, frame and detection-row correspondence |
| Investigate color features and fit one K-means model | Complete (136 accepted calibration crops over 72 frames, 18 IDs) |
| Individual predictions and causal voting | Complete; all 1,679 rows exported, independent vote reconstruction verified |
| Render annotated video and visualizations | Complete; 114 output frames decoded, crop montage and feature plot inspected |
| Evaluate consistency and review representative frames | Complete; quantitative descriptive metrics and qualitative findings below |
| Labeled classification accuracy or identity-switch evaluation | Deferred; no verified team/player annotations |
| Pitch mapping | Awaiting separate approval |

### Method and color representation

OpenCV 5.1.0 and NumPy 2.5.5 already support the needed CPU processing. RGB is simple and interpretable but channels covary with exposure. HSV separates hue/saturation/value; reds can cross the hue wrap and hue becomes unstable for dark or near-neutral navy/white pixels. LAB separates lightness L* from opponent color axes a*/b*, yielding a useful approximately perceptual Euclidean feature space. Use median masked float LAB with weights [0.35, 1, 1], reducing the effect of shade/exposure without discarding lightness. The observed dark cluster has low chroma; the red cluster has large positive a* and b*. HSV is still used to mask grass. No alternative color-model refits or accuracy claims.

Use measured detector boxes from the tracking rows, central horizontal 25–75% and vertical 18–48% of the box (upper torso). This avoids most head/arms/shorts; exclude green/olive HSV pixels (OpenCV hue 25–90, saturation >=60) and high-confidence overlapping human boxes. Ignore near-duplicates with IoU >=0.65 while flagging overlap with a detector-labeled official/keeper. Abstain for very small, edge-truncated or heavily overlapping crops and crops with fewer than 20 retained pixels or 30% clean coverage. Skin/white numbers, grass and interacting players can still contaminate samples.

Calibration uses player-only IDs with at least three observations and no referee/goalkeeper observations anywhere in the calibration clip, quality OK, >=40% clean pixels, score >=0.65, at least eight sampled frames between fit samples within an ID. All fit samples feed one K=2 OpenCV K-means fit (fixed seed, 10 initialization attempts selecting one final model). Centers ordered by a* define T1/T2 permanently within the run. Both teams are visually represented. Fit used 136 samples (46 T1, 90 T2) across 72 frames and 18 IDs.

| Team label | Visual reference | LAB centroid (L*, a*, b*) |
|---|---|---|
| T1 | Dark/navy with white details, blue overlay | (22.59, 1.01, 1.78) |
| T2 | Red kit, red overlay | (26.55, 31.01, 27.80) |

Weighted centroid separation 39.73. Individual predictions choose the nearest centroid, accepting only quality-gated observations at relative distance margin >=0.20 and within cluster-specific limits (18.96 / 17.45 weighted units, determined from fit distances). Preserve nearest candidate even when raw output is unknown. Known detector roles never enter team fit or voting. Special-role reference colors estimated from high-confidence, role-labeled observations well separated from both centers (28 referee and 7 goalkeeper samples); a sufficiently close role reference, closer than the team centroid by >=4, causes abstention. These are conservative color heuristics, not a proven role classifier. Detector-labeled roles may themselves be mistaken.

Cumulative vote is sorted by sampled frame and each ID is advanced only for accepted raw player predictions. Aggregate requires >=2 accepted votes and >=75% majority fraction. When the current accepted raw vote conflicts with that majority, or the vote is tied/weak, abstain; a strong historical majority can fill a raw uncertain observation with a flag; known/suspected roles are withheld. Record prior-majority conflict, mixed votes, raw/aggregate statuses and uncertainty. Votes use only observations through that frame, conditional on the single offline model fitted on the entire calibration clip. No future vote contributions. ID fragmentation resets evidence; ID switches may corrupt accumulated votes. Cluster maps for other clips/unseen footage are untested.

### Verified outcomes

| Metric | Result |
|---|---:|
| Frames / tracked rows | 114 / 1,679 |
| Player-coded rows / excluded non-player role rows | 1,410 / 269 (262 referees, 7 goalkeepers) |
| Raw T1 / T2 / unknown | 469 / 657 / 284 |
| Raw assignment coverage | 1,126/1,410 (79.86%) |
| Aggregate T1 / T2 / unknown | 526 / 667 / 217 |
| Aggregate assignment coverage | 1,193/1,410 (84.61%) |
| Accepted raw/ungated cumulative majority agreements | 1,079/1,123 (96.08%) |
| Accepted raw/gated aggregate agreements | 1,041/1,041 (100%, by conflict abstention rule) |
| Historical-vote assignments on raw-uncertain rows | 152 |
| Current accepted vote opposed to prior majority | 47 rows |
| IDs with accepted votes for both teams | 6 |
| Uncertain player rows (raw/aggregate/conflict flags) | 411 |
| Raw team changes between successive accepted labels | 9/1,094 pairs (6 IDs) |
| Aggregate team changes between successive accepted labels | 1/1,169 pairs (1 ID) |

Pair denominators differ due to rejected observations and historical-vote coverage; the change counts measure label stability, not actual switches or accuracy. Raw unknown statuses: 151 insufficient clean pixels, 51 possible special roles, 41 overlapping persons, 24 edge boxes, 8 overlapping roles, 6 ambiguous colors, 3 color outliers. Aggregate unknown statuses: 87 insufficient votes, 71 role-uncertain, 32 current-observation conflicts and 27 weak/conflicting votes.

| CPU stage | Time |
|---|---:|
| Source decode and features | 0.588 s |
| K-means fit and voting | 0.019 s |
| Overlay render and decode verification | 1.188 s |
| Total experiment (including validation and exports) | 2.030 s (~56.2 sampled frames/s) |

### Qualitative examples and limitations

Assistant inspected source/overlay frames 0, 57 and 104, crop montage and a*/b* plot. Red and dark kits generally separate visually. At frame 57 (~5 s), ID #4 has pink keeper kit despite detector class player; a role reference rejects it as unknown. Across the clip, 49 of ID #4's player-coded rows are flagged possible special role, but 11 raw and 13 aggregate T2 assignments leak through, demonstrating incomplete misclassification handling. At the same frame #3 is detector-labeled referee despite appearing dark/white, so strict role exclusion also discards legitimate-looking players. No role accuracy claim. At frame 57 ID #37 appears dark with T1, at frame 104 (~9.1 s) it appears red and raw T2 while aggregate abstains (42 prior/current T1 votes vs 15 T2). This is a candidate identity switch or association/crop error; no verified identity-switch count. Six mixed-vote IDs (12, 13, 37, 61, 71, 122) are review candidates. For example #71 switches between accepted aggregate T2 and T1 after conflicting evidence. Dark crop contamination and white kit details remain visible in sample montage. No labeled assessment of false positives, role accuracy, classification accuracy, or reliable real-person identities was performed.

### Outputs and next gate

All ignored files under `outputs/phase3a-match/`: annotated.mp4 (114 frames), team_predictions.csv (1,679 rows), jersey_samples.png, cluster_features.png, metrics.json. The class/status counts and raw/aggregate agreements were independently checked against CSV; cumulative votes reconstructed in chronological order, non-player labels confirmed excluded, all input hashes verified, and seven regression tests passed including prefix-invariance of voting and role rejection. Outputs are local. Reproduce into a new directory with:

```bash
.venv/bin/python -u scripts/classify_teams.py --phase1-dir outputs/phase1-match --phase2-dir outputs/phase2-match --output-dir outputs/phase3a-match-rerun
```

No new dependency or external Terminal execution needed. The original and newer Phase 1/2 caches remain unchanged. Preserve this as the initial baseline; future labeled comparison with more footage, robust role handling and track reliability are unresolved. Pitch mapping and Phase 3B have not begun.

## Phase 3B — goalkeeper roles and pitch mapping (verified 2026-12-23)

Owner approved this scope and reported that Phase 3A teams generally looked decent, with occasional goalkeeper assignments to outfield teams. Database integration and tactical metrics are explicitly deferred. The experiment reused the same 114 sampled frames (10.017 s, 11.3805 FPS, 1920 × 1006), all 1,679 Phase 3A rows, and the source video. Phase 1/2 provenance and original Phase 3A observation fields were checked by frame/track key. Previous caches remain intact. No model inference, clustering refit, tracking rerun, training or dependency installation was required.

| Task | Status |
|---|---|
| Investigate automatic pitch calibration | Complete research; pretrained weights unavailable locally, network and PyTorch import blocked in sandbox |
| Goalkeeper role refinement and before/after comparison | Complete, CSV and regression checks verified |
| Manual homography and moving-camera propagation | Complete on this clip; all 114 transformations computed |
| Field-overlay video, overhead video and coordinate exports | Complete, decoded all 114 frames of each video |
| Independent spatial/role accuracy | Deferred; no surveyed landmarks, measured player positions or role annotations |
| Database and tactical metrics | Awaiting owner approval |

### Goalkeeper evaluation

Keep detector-labeled goalkeepers distinct. Use existing Phase 3A goalkeeper color reference (seven eligible reference observations), possible-role labels and a 1.1 s memory window (13 sampled frames) following keeper evidence on the same track. A recent track observation is a goalkeeper candidate if its torso is unavailable or compatible with the keeper reference (weighted LAB distance <=24 and at most eight units worse than the nearest team); inconsistent color becomes uncertain role. Direct color candidates also refresh memory. Clear outfield vote history on keeper evidence or recent conflicting keeper role, and withhold current outfield votes/assignments from any non-outfield role. Ordinary player voting retains the two-vote, 75% majority and conflict-abstention rules. Team membership of a goalkeeper is unknown. Role flags are estimates based on the fixed Phase 3A color model and chronological evidence; track IDs may change or associate different people.

| Observation metric | Phase 3A | Phase 3B |
|---|---:|---:|
| Detector goalkeeper rows assigned either outfield team | 0/7 | 0/7 |
| Outfield assignments on IDs with keeper evidence (#4, #16, 74 rows) | 13/74 | 0/74 |
| T1 assignments (all rows) | 526 | 526 |
| T2 assignments (all rows) | 667 | 654 |
| Unknown team (all rows) | 486 | 499 |

Refined roles: 1,325 player, 262 referee, 7 detector goalkeeper, 65 goalkeeper candidate (53 color reference, 12 recent evidence), 8 referee candidate, 12 uncertain role (10 role-overlap and 2 conflicting keeper histories). At frames 0 and 57 the pink keeper #4 is visibly marked GK? in the new video. These counts quantify withheld assignments and model hypotheses, with no verified role accuracy or identity counts. A dark/white player still appears with referee ID #3. Different keeper kits, role-labeled false positives, fragmented IDs, and significant jersey overlap remain unresolved. Spatial position near a goal could support future role review only with reliable geometry; distance to a goal alone cannot establish role or team.

### Calibration and camera motion

Manual reference at sampled frame 85 (~7.47 s): center mark, halfway-line/circle crossings, and 24 traced circle pixels. Use alternate trace points to fit a conic and the projective halfway vanishing point to derive the other two circle diameter endpoints; fit pixel-to-meter homography with the four cardinal points and center. The other 12 trace pixels check fit consistency. The nominal 9.15 m circle radius and assumed 105 × 68 m pitch follow a standard-sized template; actual dimensions and circle radius are unverified. Center origin, +x toward reference-image right, +y toward near touchline. No inferred attacking direction.

OpenCV sparse optical flow uses grid-distributed features in half-resolution frames with cached detection boxes masked, forward/backward agreement and RANSAC adjacent-frame homographies. Propagate from frame 85 both ways. Background features can be off-pitch or nonplanar, particularly with camera translation or perspective changes. Thresholds require at least 50 inliers, 65% inlier ratio, 2.5 px median residual or less in resized output coordinates, sufficient spatial coverage and inter-frame local scale within 0.85–1.15. Failed steps break the propagation chain; nearby failed field checks flag unreliable calibration. The scale measures image transformation, rather than optical zoom. Independent recalibration for cuts, major zoom or sparse field markings remains deferred.

| Calibration diagnostic | Measured result |
|---|---:|
| Accepted adjacent transforms | 113/113 |
| Median step inlier ratio | 94.15% |
| Median step inlier residual | 0.349 px |
| Median step motion | 17.48 px |
| Local scale range per sampled step | 0.99893–1.00549 |
| Frame calibration states | 1 manual reference, 113 propagated estimates |
| Reference fitted-point max residual | 0.022 m |
| Reference held-out circle trace radial median / max | 0.070 / 0.399 m |
| Far halfway/touchline intersection check | x 0.009, y −34.467 m (assumed touchline y −34 m) |

| Check frame | Median circle radial residual (m) | Max (m) | Center mark residual (m) |
|---:|---:|---:|---:|
| 0 | 0.102 | 0.599 | — |
| 28 | 0.118 | 0.350 | — |
| 57 | 0.170 | 0.648 | 0.190 |
| 85 | 0.070 | 0.399 | 0.022 (fit point) |
| 113 | 0.391 | 0.627 | 0.651 |

All five manual checks pass exploratory gates of median radial error <=1.5 m and center error <=2 m when a mark is available. This measures consistency with hand-traced markings under the assumed circle geometry. It does not establish surveyed field accuracy, ground-position error or performance away from the circle. The RANSAC inlier residual is an image-space motion diagnostic. Overlay review at frames 0, 28, 57, 85 and 113 shows plausible circle alignment through the pan, with visible rightward drift of the projected halfway line by frame 113. The nominal full-pitch template also places the visible keeper substantially inside the assumed goal line at frame 0; actual playing-area length is unknown and distant projections are weakly constrained. No automatically detected field landmarks are available; the yellow overlay shows projected manual-reference geometry.

### Position coverage and outputs

Use each matched detection box's bottom-center in sampled-image pixels (also export corresponding original source pixels), then project without clamping. All 1,679 observations have finite estimates in this clip. Local estimate denotes distance <=18.3 m from the center under the model, with no clipping or out-of-bounds flag. It is still approximate.

| Position quality (exclusive primary status) | Rows |
|---|---:|
| Local estimate | 856 |
| Extrapolated estimate | 758 |
| Clipped foot/side box | 34 |
| Outside assumed pitch | 31 |
| Unavailable/unreliable calibration | 0 |

799 rows have the separate extrapolation flag (including some with other primary statuses). Outside points remain in CSV and are omitted from overhead video; extrapolated and clipped points use hollow symbols. False-positive boxes, occlusion, hidden feet, perspective distortion, unknown pitch size, and camera-motion drift can yield inaccurate coordinates. No ball mapping was attempted; the tracking cache covers human roles only.

CPU timing: 0.004 s role refinement, 1.796 s calibration and mapping, 2.324 s rendering and readback, 4.351 s total (~26.2 sampled frames/s). Both videos decode at 114 frames and 11.38 FPS; annotated 1920 × 1006, overhead 1080 × 746. Output files in `outputs/phase3b-match/`: `annotated.mp4`, `overhead.mp4`, `overhead.png`, `calibration_reference.png`, `positions.csv`, `calibration_frames.csv`, `homographies.json`, `metrics.json`. The configuration is `configs/match_sample_calibration.json`. CSV checks confirm original fields preserved by key, no non-outfield role assigned a team, keeper votes cleared, bottom-center and bounds consistent. Nine regression tests pass, including synthetic projective geometry and keeper vote exclusion/recovery. Git ignores local videos, weights, generated outputs, caches and virtual environments.

Reproduce into a fresh directory:

```bash
.venv/bin/python -u scripts/map_pitch.py --output-dir outputs/phase3b-match-rerun
```

Phase 3B baseline is complete, with manual calibration and role uncertainty retained. Automatic field detection and spatial/role accuracy validation remain unresolved. No database integration or tactical metric work begun. Await owner review and approval.

## Phase 4 — database integration and ETL (verified 2026-12-23)

Owner approved database integration, SQL learning examples and evaluation, with tactical metric development deferred. Owner reviewed Phase 3B and reports generally good-looking pitch mapping, but continued tracking fragmentation and temporary referee/player identity switches. These are qualitative observations without reference identity labels or audited counts. Store the original and refined roles and run-local tracking IDs to make review possible.

| Task | Status |
|---|---|
| Normalized SQLite schema with match, team, clip, run and observation relationships | Complete; schema version 1, primary/foreign keys, unique associations, checks, indexes and views |
| ETL of original Phase 1/2 and newer Phase 1/2/3A/3B experiment outputs | Complete; no CV stage repeated |
| Source provenance, record values, frame and observation relationships | Complete; source/weight hashes matched local files, cache hashes checked, all original CSV observation fields verified by joined queries |
| Duplicate imports, new run support, constraint and rollback checks | Complete; identical repeats added zero rows; synthetic new run with same clip and rollback verified |
| SQL examples | Complete; all eight queries executed on populated database |
| Owner independent SQL exercise | Pending owner demonstration |
| Tactical metric development | Awaiting owner approval |

### Results

Database: `outputs/phase4/soccer.sqlite`, 5,001,216 bytes (~4.77 MiB); Python SQLite 3.49.1, system CLI 3.54.0. Two local match keys identify the clips; four anonymous participant slots, with match-sample T1 dark/navy mapped to slot 1 and T2 red to slot 2. Team names and athlete identities are unverified. The original sample has no team/pitch stage.

| Table / record type | Original sample | Newer match | Total |
|---|---:|---:|---:|
| Matches / clips | 1 / 1 | 1 / 1 | 2 / 2 |
| Team slots | 2 | 2 | 4 |
| Detection / tracking runs | 1 / 1 | 1 / 1 | 2 / 2 |
| Classification / mapping runs | 0 / 0 | 1 / 1 | 1 / 1 |
| Sampled frames | 100 | 114 | 214 |
| Detection classes | 4 | 4 | 8 |
| Detections | 1,324 | 2,170 | 3,494 |
| Track IDs (run-scoped) | 24 | 40 | 64 |
| Matched track observations | 1,089 | 1,679 | 2,768 |
| Cluster labels | 0 | 2 | 2 |
| Team observations | 0 | 1,679 | 1,679 |
| Calibration frames | 0 | 114 | 114 |
| Mapped positions | 0 | 1,679 | 1,679 |

All quality classifications, including 31 outside assumed bounds, 799 separately flagged extrapolated positions and 34 clipped positions in the primary quality status, remain available. All observed detector/refined roles and team abstentions are retained. Track IDs are scoped by tracking run, which identifies its clip and match. No inferred athlete identity is added.

Fresh database benchmark using identical inputs, including schema creation, hashing, transformation, inserts, readback and integrity checks: 0.146 s original and 0.279 s newer match (0.425 s total). Repeat into that same database: 0.145 s and 0.231 s (0.376 s total), zero inserted rows for every table and unchanged database size. These are short-clip measurements. The benchmark and per-table insert counts are in ignored `outputs/phase4/etl_metrics.json`.

Verified each detector and track CSV field against joined SQL records by data row / frame-track key; likewise every Phase 3A team and Phase 3B position CSV field and all 114 calibration diagnostics. Projection coordinates rechecked against frame homographies and quality flags; summary CSV fields checked against track observations. `PRAGMA integrity_check` returned `ok` and `PRAGMA foreign_key_check` returned no rows. An in-memory copy rejected duplicate track keys, invalid confidence, an orphan track, a goalkeeper team assignment and a cross-match cluster mapping. Synthetic tests confirmed same numeric track ID in different runs, rejection of cross-run detection association, new run on same clip, repeat import and rollback on invalid counts or wrong match key. All 13 regression tests passed. The source hashes/caches were unchanged. No new dependency or external terminal execution required. SQLite and other generated outputs are Git-ignored; project source files remain uncommitted.

### Deliverables and next gate

- `sql/schema.sql`, `scripts/import_experiment.py`, shared metadata checks in `scripts/cache_validation.py`
- `sql/examples.sql`, `docs/DATABASE.md` with schema relationship diagram, conventions, eight practical SQL exercises and an independent exercise
- `tests/test_import_experiment.py` with four synthetic database regression tests
- `outputs/phase4/soccer.sqlite`, `etl_metrics.json` and `sql_examples.txt` (local ignored data)

Exact reproducible import and interactive SQL commands are in README and [Database](DATABASE.md). Phase 4 complete. Full-match ETL memory and sustained performance, ground-truth role/identity/spatial evaluation and tactical metric development remain deferred. Await owner's approval before moving to Phase 5.

## Phase 4.5A — tracking reliability research and extended baseline diagnosis (verified 2026-12-23)

Owner supplied `data/match_extended.mov`, `outputs/phase1-extended/` and `outputs/phase2-extended/`. Owner visually confirms that even continuously visible players frequently get new IDs, so tactical analytics are temporarily postponed. No YOLO rerun, tracker replay, installation, checkpoint download, model training or new database import performed. Existing experiments preserved.

| Task | Status |
|---|---|
| Verify extended cache provenance, frame sampling and original association linkage | Complete; source/model and detector metadata/CSV hashes matched, all 50,946 rows reconciled |
| Diagnose tracker implementation, inspect selected source-frame sequences and camera movement | Complete; installed version reviewed, continuity examples and near-duplicate/role findings recorded |
| Research open-source and soccer-specific pretrained tracking/ReID options | Complete; candidate sources, download references, code/weight terms and compatibility gaps documented |
| Rank candidates and propose controlled evaluation | Complete; native BoT-SORT + GMC + soccer OSNet, tuned ByteTrack control, Deep OC-SORT backup |
| Local replacement tracker or encoder execution | Awaiting owner approval; sandbox DNS/PyTorch restrictions and weight license verification outstanding |
| Formal tracking accuracy, labeled reference identities | Pending approved evaluation |

### Extended baseline and diagnosis

- 317.06 s (5 min 17 s), source 2080 × 1164 at reported 33.4763 FPS; 3,538 sampled frames, stride 3, 11.1588 FPS, 1920 × 1074.
- 66,160 detection rows (62,655 human-role boxes and 3,505 ball), 50,946 matches (81.31% of human boxes), 1,173 emitted IDs, median six observations (0.538 s), median inclusive span 0.896 s. 451 IDs have at most two observations, 470 IDs with gaps, 964 gap intervals, 2,994 missing samples within ID spans. 185 IDs contain multiple detector roles. The observation filter retains 722 IDs and 50,344 rows. These are unlabeled descriptive quantities.
- 6,776 high-confidence human boxes (≥0.5) are unmatched, including 3,598 ≥0.8. Existing source linkage validates the implementation's coordinate convention; no evidence of swapped dimensions. The installed ByteTrack constructor takes args only, not frame rate, and `track_buffer=10` means ten sampled updates (~0.90 s). First match score-fused cost, tentative confirmation and lack of GMC can contribute to fragmentation. Longer buffer alone will not fix links lost inside this window.
- 1,146 cross-role human detection pairs at IoU ≥0.85 across 1,011 frames; 73 pairs both emitted tracks. Source frames 2880–2884 show plausible duplicate predictions on a continually visible yellow official. Frames 1366–1368 show a red/dark player with ID 1724, an unmatched 0.66-score box, then ID 1999 despite remaining visible. A false spatial candidate at frames 3412–3415 demonstrates that overlap alone cannot establish identity. Sampled background motion ranges up to 22.7 px per sampled step, substantial relative to median box width 32.7 px. No measured identity-switch number or ground-truth recall/accuracy.
- Tracking boxes use deterministic ID-based BGR colors, periodic every 185 IDs. The colors are unrelated to team, role or confidence; historical team visualization uses different semantics.
- Runtime: 560.96 s MPS YOLO prediction, 655.34 s overall detector processing, 2.73 s CPU association, 110.75 s two-video rendering, 119.61 s tracking experiment. Existing cached detection eliminates expensive detector inference for the next comparison.

### Recommendation and next gate

[Detailed tracking reliability report](TRACKING_RELIABILITY.md) ranks native Ultralytics BoT-SORT and Deep OC-SORT with externally cached embeddings, Roboflow Trackers, BoxMOT, Sportsreid/PRTreID, Deep-EIoU and MixSort. Published Roboflow SoccerNet-trained OSNet checkpoint identified and linked; binary download, weight rights and local MPS/CPU inference remain unverified. Native tracker source accepts external feature arrays and current image without YOLO. Compare a longer-buffer ByteTrack control, BoT-SORT GMC off/on and the same BoT-SORT with soccer-specific appearance, using fixed detection inputs and a separately scored near-duplicate suppression candidate. Short densely annotated tuning/held-out windows, IDF1, HOTA/AssA/DetA, IDSW, gaps, precision/recall and separate runtime/memory profiling proposed. Estimated computation and annotation burden documented. Team, role and pitch cues may help after independent validation, but are deferred for initial replay. Git excludes the footage, caches and review crops.

Phase 4.5A complete. Phase 4.5B tracking implementation, download/installation and labeled evaluation require owner approval. Tactical metric development remains postponed.

## Phase 4.5B — tracking experiments (short-window A/B/C/D completed; 2026-12-23)

Owner approved A/B/C/D and controlled duplicate preprocessing, with tactical analytics deferred. Reused extended Phase 1 cache and frozen Phase 2 outputs. No YOLO inference or training performed.

| Task | Status |
|---|---|
| Verify original A baseline and cache provenance | Complete; 50,946 matched observations, 1,173 IDs, 0.538 s median observed duration, 81.31% yield |
| Controlled preprocessing audit | Complete; 0.85/0.90/0.95 threshold decisions and baseline match overlap exported, 20-frame duplicate-only video readback verified |
| Replay A/B/C/D runner and nine motion-only configurations | Complete; external short-window metrics reviewed |
| Camera motion diagnostics | Independent synthetic check and native GMC instrumentation verified in C and D |
| SoccerNet OSNet checkpoint/license and feature cache | Checkpoint downloaded, locally checksum-verified and loaded with strict embedding parameter checks; 3,350 512-D features generated on MPS and reused by D. Weight-specific redistribution terms/publisher hash unresolved |
| Annotation pilot and TrackEval scoring | Prepared offline 45-frame, 996-suggestion pilot; zero frames reviewed; rejects incomplete reference. IDF1/HOTA/IDSW pending complete user labels and metric dependency |
| Short-window review videos | A, C, D and D-tuned files present in `outputs/phase4.5b-review/`. Compare at most two at a time. |
| D-p10-a80 offline stitching pilot | Complete on 111 frames; cached detections/features reused, 1 role-compatible merge accepted, all source rows preserved; accuracy unmeasured |
| Full candidate comparison | Pending; no full-length run authorized in this step |

Local sandbox `import torch` again failed with `bad err=11 in Xbyak::Error` and published weight HEAD request failed DNS. All 20 Python regression tests passed; annotation JavaScript syntax validated. A-saved audit verifies exact cache linkage and before/after preprocessing decisions, with 1,097 candidate suppressions at IoU 0.90 and center fraction ≤0.10, 105 of which were matched in frozen A and 71 winner/loser pairs both matched. No claimed improved ID accuracy. Original cache denominator retained in comparisons. Audit, duplicate review video and annotation package under ignored outputs. All prior runs retained.

See [Phase 4.5B experiments and exact external commands](TRACKING_EXPERIMENTS.md). The cached appearance/proximity sweep subsequently completed. Direct counts of assignments changed by appearance remain unavailable.

### Phase 4.5B native short-window results (owner run, verified from all nine metrics reports)

All nine reports under `outputs/phase4.5b-tune/` have identical provenance, runtime versions, 111 scored frames [1339,1450), pre-roll from 1283 and original denominator of 2,314 human boxes. A reports 102 emitted IDs, median observed duration 0.448 s, 68.54% association yield, 104 gap intervals and 389 missing samples, 12 mixed-role tracks/33 role changes, and 0.177 s execution. C reports 44 IDs (−56.9%), median 3.540 s (+690%), 88.42% yield (+19.88 percentage points, +29.0% relative), 39 gaps (−62.5%) and 267 missing samples (−31.4%), nine mixed-role tracks (−25%) but 52 role changes (+57.6%). C-no-gmc controls for BoT-SORT at B settings and produces 77 IDs/73.29% yield; GMC reduces emitted IDs 42.9% and improves yield +15.13 pp over C-no-gmc. Actual native GMC synthetic translation error 0.00784 px; 167 calls, 166 nonidentity warps, all 16 sampled moving-background diagnostics improve, median 12.725→0.814 px. C time 12.634 s includes 11.093 s source decode, 1.476 s association including GMC and diagnostic work. Higher match cost limit (B versus B3) yields strongest ByteTrack variant; longer buffer alone increases missing samples. Dedup variants each remove 41 boxes, with identical ID counts to respective raw parents and modest gaps/role effects. Review complete [side-by-side counts, percentage differences and isolated effects](TRACKING_EXPERIMENTS.md#native-short-window-results-2026-12-23).

Recommend C as motion-only stability candidate and B as inexpensive ByteTrack control; D is an appearance candidate with mixed descriptive results. Full frozen A remains reference. No reference identities or IDF1/HOTA/IDSW are available. Full-length testing remains pending.


### OSNet checkpoint loading and D follow-up

Owner downloaded and checksum-verified the SoccerNet OSNet checkpoint. Safe inspection confirmed its training classifier keys and the 512-D embedding projection. The inference backbone returns the post-pooling FC/BN/ReLU embedding; the loader excludes exactly the classifier weight/bias and strictly validates all remaining keys. Regression tests passed, and the owner verified native MPS inference in D.

On the same 111 scored frames as A/B/C, D associates 2,062 of 2,314 human detections (89.11%), emits 45 IDs and has 2.688 s median observed duration, 34 gap intervals/165 missing samples, 10 mixed-role tracks and 55 successive role changes. Compared with C it associates 16 more boxes (+0.69 percentage points), has five fewer gap intervals and 102 fewer missing samples, but its median observed duration is 24.1% lower and role changes are three higher. This is mixed descriptive continuity evidence, not verified identity accuracy. D total runtime was 12.700 s vs C 12.634 s, each including ~11.1 s decode. OSNet cache creation separately took 22.63 s for 3,350 crops on MPS.

Installed Ultralytics 8.4.254 source confirms cached and EMA appearance features are L2-normalized. It calculates cosine distance and divides it by two. The appearance gate is `distance <= 1 - appearance_thresh`, equivalent to cosine similarity `>= 2 * appearance_thresh - 1`; current 0.90 means similarity ≥0.80. `proximity_thresh=0.20` means IoU must be at least 0.20 before appearance can compete. Accepted appearance cost is min-combined with score-fused IoU cost, followed by the ordinary assignment threshold. `appearance_rows_consumed=3350` confirms feature delivery, not pairwise influence or changed assignments. The 3×3 sweep used the original D and eight additional runs. D-p10-a80 yielded 40 IDs and 2,079/2,314 associations. The subsequent stitching pilot is documented below. Team and role labels remain downstream of D.

### Offline tracklet stitching pilot (D-p10-a80)

No existing offline stitcher was found in the project. The pilot reuses installed LAP assignment plus cached D-p10-a80 tracks, GMC transforms and OSNet feature vectors; it runs no detector or embedding model. It compares normalized tracklet endpoint appearance (mean of up to five tail/head observations), temporal gap and bottom-center spatial residual after composing the saved GMC transforms. Matching is chronological and one-to-one, with one predecessor/successor maximum, an ambiguity margin and abstention. A dominant predicted-role mismatch also rejects a proposal while retaining its evidence because the role labels may themselves be wrong.

The conservative pilot used an 11-sample maximum gap (~0.99 s), cosine similarity ≥0.86, combined-cost limit 0.60 and ambiguity margin ≥0.05. On 111 frames, it evaluated 75 chronological pairs, rejected 16 for predicted-role conflicts and accepted one link: track 106→110, with a one-sample (~0.09 s) gap, cosine 0.863, 72.1 px raw endpoint displacement versus 38.6 px after GMC and a 1.11-box-height residual. The unique ID count changed from 40 to 39 while all 2,079 observations and original IDs were preserved. Median observed duration changed from 4.346 s to 4.839 s; missing samples within stitched spans changed from 211 to 212. These are descriptive results, not measured identity accuracy. A more permissive earlier pass proposed a player-to-referee merge (110→111); this motivated the role-conflict abstention. The assumed pixel-motion allowance remains uncalibrated.

Outputs are under ignored `outputs/phase4.5b-stitch-D-p10-a80-role-safe/`: `stitched_tracks.csv` retains original IDs alongside stitched IDs, `merge_proposals.csv` records accepted and rejected candidates with evidence, `metrics.json` summarizes decisions and continuity, and `annotated_stitched.mp4` was read back as 111 frames. Six focused regression tests pass for GMC composition, appearance normalization, temporal ordering, role-conflict detection, ambiguity rejection and one-to-one chaining.

### December 24 — pretrained pitch calibration research

Research completed. Recommend PnLCalib single-view keypoint/line networks, with Roboflow Sports local YOLOv8 pitch detector as fallback. Public PnLCalib release lists both 253 MB weights and explicit CC BY 4.0 weight terms. MPS compatibility and performance require native verification. Reuse existing optical-flow propagation with automatic re-anchors and quality gates, testing 120–145 s of `data/match_extended.mov`. See [research and integration plan](RESEARCH.md#automatic-pitch-calibration-shortlist--2026-12-24). No implementation or experiments started.
