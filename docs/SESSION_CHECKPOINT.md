# Session checkpoint — December 27, 2026

## December 28 — retrospective participant filtering

Owner approved the consolidated review visually overall. `scripts/retrospective_participants.py` reuses the exact approved temporal teams, full participant rows, optical flow and final homographies. Complete same-ID evidence episodes support retrospective decisions, including short stationary gaps; split incompatible/large gaps, never join IDs. Positive sideline evidence combines sustained position, camera-compensated foot stationarity or along-line movement, appearance, prior withholding and separation from the active group. Distance is supporting evidence only. Provisional geometry has wider interior/outside margins, rejected coordinates supply no spatial evidence. Credible entry/exit and isolated interior sightings receive protective time buffers; sustained keeper/official history and possible active fragment continuations veto exclusion. Prior membership, reasons, roles, teams, raw rows and calibration are preserved.

Full 56,471 observations: 340 newly estimated nonparticipants (136 previously active/map-visible, 204 already unresolved and withheld). Prior nonparticipant count 345→685, active 50,245→50,109; 93 assigned outfield rows removed from analytics. New visible exclusions: 96 persistent static technical-area, 34 sustained sideline-only movement, six stationary non-kit sideline. 106 were player-coded and 30 unknown-team goalkeeper-coded with no corroborated keeper identity; official markers and known keeper assignments unchanged. Six track histories account for the 136 removed markers, with a seventh reclassified only from unresolved. Two sustained official histories vetoed and two ambiguous active observations at ~68.6 s protected near isolated interior evidence. Existing ten-frame reference has 171 known matches, 163 tracked; zero additional labeled people excluded. Spot-checked all six visible removal histories (including equipment near practice goal at 155–164/245–265 s and black-clad coach at 168–180 s); no clear legitimate player exclusion identified in these samples. No new participant ground truth, so false exclusion rate unmeasured; ambiguous near-line players, including a possible warm-up track at ~43 s, remain visible. No verified substitution interval established by this run.

Generated `outputs/retrospective-review/review.m4v` in the existing synchronized format. All 3,538 frames decoded at 11.159 FPS, five new tests passed; all 56,471 rows reconciled with original role/team/calibration, filtered frame/team/aggregate analytics and `summary.json` saved. `participants.csv` preserves prior membership and confidence plus retrospective reason. One native review video; previous baseline artifacts remain ignored. To rerun in a fresh directory:

```bash
outputs/pnl-env/bin/python -u scripts/retrospective_participants.py --output-dir outputs/retrospective-rerun
avconvert --source outputs/retrospective-rerun/review.mp4 --preset PresetHighestQuality --output outputs/retrospective-rerun/review.m4v
open outputs/retrospective-rerun/review.m4v
```

Next: owner review the updated consolidated video and spot-check remaining ambiguous sideline detections before more exclusion tuning.

## December 28 — consolidated review and assistant-referee calibration audit

Owner visually approved `2d00bc7` temporal team classification as provisional baseline. Tested far-side assistant support on 70–100 s (all 36 eligible frames across the full recording). A candidate needs a yellow official with consistent local track history, primarily along-touchline motion, and an inside-line offset; central referees, rejected calibration, accepted maps and the frozen pilot are ineligible. The existing assistant subtype is only a coarse candidate. Compared bounded whole-homography far-line adjustments (near line anchored) and existing provisional alternatives against original-resolution paint. Assistant feet receive a soft band penalty, never a landmark equality. Existing 45%/10 px marking gate, local named/frozen status and 2 nominal-m continuity gate remain; shared far-line bins must improve and other markings must not regress. Candidate corrections require at least three contiguous supported samples.

**Result:** 180 proposals on 36 frames, zero corrections supported by painted far-line evidence. Original far-line paint proxy median 6.70 px (median across frames), best candidate per-frame median change +0.13 px overall; assistant median soft-band discrepancy 4.29 nominal m. All 180 failed the far-paint improvement gate, so other markings and all 3,538 original matrices/statuses remain exactly preserved (273 accepted, 3,174 provisional, 91 rejected). Visible assistant feet inside the nominal line at ~74–76 s may indicate ground-contact/role error or locally weak geometry; no independent surveyed ground truth. No forcing player positions. Four focused tests passed. Cache `outputs/assistant-calibration-cache/`, pilot report `pilot-summary.json`.

Consolidated `scripts/final_review.py` reads approved temporal `outputs/temporal-teams-final/team_observations.csv`, full participant `outputs/participant-full/participants.csv`, existing full pitch video and matrices. Draws small ground-contact circles/squares/diamonds over the original left footage and matching tactical map on right, including gray unknown teams, omitting unresolved/nonparticipants; rejected maps remain empty with confidence warning. No individual IDs or inference. Full source caches remain unchanged.

```bash
# One native-playable full review, using existing evidence caches:
bash scripts/run_final_review.sh
open outputs/final-review/review.m4v
# Re-run evidence-only audit if needed (no video):
outputs/pnl-env/bin/python -u scripts/final_review.py --audit-only
```

Full render completed locally; all 3,538 MP4 and native playback frames verified at 11.159 FPS, with exact homography equality. Spot-checked accepted, provisional and rejected frames. Final review output `outputs/final-review/` contains one native playback file, calibration summary and homographies. Next: owner review the consolidated video; only pursue additional named touchline evidence if accurately painted features become observable. Do not use assistant feet alone to shift the map. Nominal 105 × 68 m dimensions remain unverified.

## December 28 — bidirectional temporal team classification (tested pilot)

Added `scripts/temporal_teams.py` and five focused tests. Fixed K-means profiles and raw acceptance gates are unchanged. New estimates use nearby accepted jersey cues within each observed D fragment, split on >0.75 s gaps or frozen special roles. Two agreeing anchors establish a directional label; four opposite anchors over ≥0.35 s within 0.9 s permit a switch. Evidence expires after 1.5 s; agreement between directions bridges poor crops, conflicting directions or special-role evidence abstain. Team, role and participation evidence are separate ordinal fields. Raw and cumulative team labels, roles, positions and previous participant decisions are preserved. No identity linking, inference or calibration replay.

Full cached classification (51,917 outfield observations): assigned 44,364→48,083 (85.45%→92.62%); unknown 7,553→3,834; adjacent assigned→unknown 1,155→132; temporary unknown sequences 1,201→161; direct adjacent team changes 0→0. Successive assigned changes across gaps/abstentions rose 8→29 (61 prior assigned observations change team, 616 become unknown, 4,335 unknowns assigned). Their correctness is unverified outside the development reference. Frozen ten-frame matching reproduced 136/136 assigned correct of 153 known teams; revised 148/148 correct, gaining 14 correct assignments and abstaining on two previously correct rows. Roles remain 164/171, keeper joint 4/5, referee roles 12/18. One reference referee already has a team assignment and remains so. No population accuracy estimate from this small sample.

Final comparison `outputs/temporal-teams-final/` covers the same 60–85, 120–145 and 250–275 s clips, 836 frames. 1,461→311 gray outfield markers, identical 12,797 total markers, 249 keepers and 937 officials. Spot check 122.77 s resolves all eight previously gray dots. All 13,710 pilot role/membership/position rows and 56,471 full team decisions reconciled. Five new and four participant tests pass. Full cached participant dry-run (no full render): 4,891→1,423 gray markers, 43,591→47,194 assigned active outfield observations, 3,538 frames and 7,076 team rows reconciled. Full existing participant results reused where available; pilot holds the exact reviewed pilot decisions. Full rendering pending owner execution.

```bash
open outputs/temporal-teams-final/playback.m4v
# Full run from project root; existing full participant CSV reused automatically.
outputs/pnl-env/bin/python -u scripts/temporal_teams.py --full
avconvert --source outputs/temporal-teams-full/review.mp4 --preset PresetHighestQuality --output outputs/temporal-teams-full/playback.m4v
open outputs/temporal-teams-full/playback.m4v
# Fresh pilot rerun if needed:
outputs/pnl-env/bin/python -u scripts/temporal_teams.py --output-dir outputs/temporal-teams-rerun
```

Outputs: `team_observations.csv` (all full tracked observations and original/current labels, direction-specific evidence ages), `participants.csv` (rendered interval decisions and three distinct confidence fields), filtered `frames.csv`/`teams.csv`, `summary.json` and verified video. Pilot-only participation outside its intervals is explicitly unevaluated in the full team CSV. Geometry uses high team confidence and existing role/clipping gates; nominal geometry still requires accepted calibration, image geometry perspective-dependent. Next: owner compare the pilot, then run full and visually audit residual across-gap changes; no extra annotation required now.

## December 28 — participant filtering pilot (tested, full run pending)

Owner visually approved the full pitch map overall. Actual full calibration: 273 accepted, 3,174 provisional, 91 rejected of 3,538 frames. Added `scripts/participant_filter.py`, reusing full pitch matrices/status, existing video, D-p10-a80 rows, team LAB evidence and role-color prototypes. Prior renderer omitted referees; intermittent referee→player labels appeared as team dots. The red-contaminated referee color prototype is excluded. Local fragment history bridges short yellow appearance lapses and retains reviewed keepers. Role/participation decisions are keyed by original detection row; no changes to raw caches, tracks or calibration. Pitch-boundary checks use bottom-center feet, with wider uncertainty margins for provisional calibration, temporal infield evidence to preserve restarts, and a grass patch/non-kit cue for stationary sideline exclusions. Unsupported membership is withheld separately. Assistant candidates use touchline history and are always outside team analytics. Rejected calibration never yields a marker.

Tested 60–85, 120–145 and 250–275 s (836 frames, 13,710 observations). Final comparison in `outputs/participant-pilot-reviewed/`: 70 estimated nonparticipants (59 stationary sideline non-kit/non-grass, 11 persistently outside), 524 unresolved (399 sideline history, 55 possible official, 31 far boundary, 21 unavailable feet, 18 outside without infield evidence). Of 12,558 previous mapped observations, 55 estimated nonparticipants and 330 unresolved removed, and 332 previous team markers switched to official. 937 yellow official markers (109 assistant candidates); six outside-pitch active markers preserved. 10,358 assigned active outfield observations in filtered analytics. Verified all frames and row/count reconciliation, four focused tests passed, spot-checked comparisons at 78.86 and 259.26 s: warm-up/bench dots disappear and central referee is yellow. First trial missed the referee at 78.86 s during a transient appearance lapse; revised temporal rule recovered it. No participant ground truth, so exclusions and assistants remain heuristic; uncertain rows may include legitimate players. Full-run outputs and precision/recall are unverified. Image shape stays perspective-dependent; nominal geometry only on accepted frames, assumed pitch dimensions. Original dashboard remains historical.

```bash
# Open the comparison with a local player (MP4V) or convert in native Terminal.
open outputs/participant-pilot-reviewed/playback.m4v
# Full run, after reviewing the pilot. No detector/model inference or calibration replay.
outputs/pnl-env/bin/python -u scripts/participant_filter.py --full
avconvert --source outputs/participant-full/review.mp4 --preset PresetHighestQuality --output outputs/participant-full/playback.m4v
open outputs/participant-full/playback.m4v
```

A fresh `--output-dir outputs/<name>` permits repeat runs. `participants.csv` retains all selected tracked rows with evidence and membership/role reasons; `frames.csv`, `teams.csv`, `aggregate_teams.csv` are filtered analytics; `summary.json` records comparison counts. Full input caches remain under `outputs/full-pitch`, `outputs/extended-shape`, `outputs/role-refinement-extended`, `outputs/team-pilot-classification-25s`. Next: owner review across the three clips and run full filtering if acceptable. Native conversion succeeded outside the sandbox; all 836 playback frames verified at 11.159 FPS.

## December 28 — full-recording calibration prepared (local execution pending)

Owner visually approved the current hybrid pilot as provisional baseline. Frozen calibration state is 248 accepted, 10 provisional and 21 rejected samples. Prepared `scripts/full_pitch.py` and `scripts/run_full_pitch.sh` for all 3,538 samples, reusing the full D-p10-a80 detection/tracking/team/keeper CSV (56,471 observations) and the reviewed pilot homographies. Full D rows are used consistently, including inside the pilot. No expensive full-recording stage was run in Codex.

**Run in native Terminal from the project:**

```bash
bash scripts/run_full_pitch.sh
```

The command uses existing PnL environment/checkpoints and cached inputs. Completed evidence, candidate and rendered 128-frame blocks are saved under `outputs/full-pitch-cache/` and reused on restart. The first run will create `outputs/full-pitch/playback.m4v`, `review.mp4`, frame status/positions/homographies, `summary.json`, `segments.csv` (30 s segments), and an annotation-priority report/editor when suggested frames exist. No measured full-recording coverage yet.

Scaling policy: attempt direct static-turf SIFT registration at the existing 11-sample cadence to the 17 accepted named-check views. Require two distinct agreeing gallery registrations, bidirectional image residual and spatial-spread checks, then use short forward/backward motion chains and existing blend/continuity selection. Existing PnLCalib sparse inference is only an optional seed where direct relocalization fails (enabled in the Terminal script); it cannot establish mapping on its own. Outside the frozen pilot, acceptance requires a local named check within 30 samples, per-feature median <=9 px and maximum <=20 px, original paint support (>=45% within 10 px) and adjacent flow-compensated discrepancy <=2 nominal m. Otherwise supported geometry is provisional or withheld. Failed motion breaks the chain. Additional user manual checks must include multiple spatially separated visible features. The pipeline prioritizes up to six fit/check pairs for the largest unsupported stretches. These are suggestions, and the full coverage and registration reliability are unverified pending local run.

If the first output includes `manual-editor.html`, open it, select/confirm visible paint features on the suggested fit and separate validation frames, and save the downloaded JSON under ignored outputs. Then use a fresh directory:

```bash
bash scripts/run_full_pitch.sh outputs/pitch-full-references.json outputs/full-pitch-refined
```

Verified preflight with existing inputs and optional PnL discovery flag, five targeted tests (frozen pilot replay, gate behavior, continuity at failed flow, coverage reports and annotation budget), 15 existing pitch tests passed/3 skipped, syntax checks. Source/stage cache keys and output hashes are checked; private full outputs remain ignored. Next step is the owner's local first run and review of the coverage/status report and annotation editor, followed by targeted manual validation where needed. Actual physical dimensions and independent full-recording spatial accuracy remain open.

## December 28 — owner-reviewed pilot rerun

Located and validated the owner's export. Stored the exact JSON at `outputs/hybrid-coverage-cache/pitch-1479-1492-reviewed.json` (SHA-256 `2018f6cc50726bc94c820332f9e8aec590fcb46694d7694f26ab56413603b642`). Frame 1479's corner was corrected, and frame 1492's left_box reading was removed. All other 37 labeling frames and 20 fitting frames are identical to the parent, so the replay reused the 58 cached reference fits and existing flow/automatic caches without refitting.

Owner-edited gates accepted 258/279 frames (92.47%, +10 or +3.58 percentage points over 248/279). Retained all 248 previous homographies and their mapped observation rows exactly. Mapped 3,441/3,680 rows, including 167 keeper rows. Of 19 held-out-from-fit gate frames, 18 pass. Accepted gate residual median/p95/max 3.13/13.58/17.66 px versus 3.12/13.14/17.66 px. Adjacent nominal-metre disagreement p95/max 1.147/1.999 versus 1.102/1.999. All thresholds unchanged. Frame 1479 still fails. All ten gains, frames 1486–1495, depend on the omitted 1492 corner. The prior approximate corner reading disagrees by 20.76 px on each of those propagated estimates. The 92.47% is conditional on the owner's revised evidence. Comparable conservative coverage remains 248/279 (88.89%) pending confirmation of the omitted feature and spatial alignment. No prior accepted frame regressed.

The regenerated output is `outputs/hybrid-owner-reviewed-25s/`, including `playback.m4v` (the ten provisional frames explicitly flagged), original `review.mp4`, homographies, positions, marking previews, validation report and `comparison_to_88_89.json`. Rejected frames under the revised labels: 1474–1485, 1447, 1456, 1505, 1518, 1540, 1545, 1551, 1558, 1586 (21 total). Verified 279 frames at the retained sampling rate and unchanged thresholds. The conservative 248-frame baseline is preserved.

Resume from the current cached results:

```bash
open outputs/hybrid-owner-reviewed-25s/playback.m4v
outputs/pnl-env/bin/python scripts/validate_hybrid_coverage.py outputs/hybrid-owner-reviewed-25s --manual outputs/hybrid-coverage-cache/pitch-1479-1492-reviewed.json
```

If regeneration is needed, use a fresh output directory with `outputs/pnl-env/bin/python -u scripts/hybrid_pitch.py --coverage --manual outputs/hybrid-coverage-cache/pitch-1479-1492-reviewed.json --output-dir outputs/hybrid-owner-rerun`. The comparison report records provisional frames; the audited playback adds a visible warning over their original render. Next step: visually review the flagged interval, clarify whether the 1492 corner was deliberately omitted, and acquire separate named check evidence before adopting higher coverage for spacing analysis. Nominal 105 × 68 m dimensions remain unverified. No new models, training or full-recording calibration.

## December 28 — focused landmark review (completed)

Resumed cleanly from 0a01562. Inspected the two cached source frames and scored the 58 existing reference candidates only at 1479 and 1492. The strongest candidates still fail the named-feature gate, particularly the near penalty-area corner (11.70 px and 14.85 px respective errors). Full-resolution source stills confirm that the 1479 saved marker is below the painted corner. A source-only trial at approximately (243,479) in 1920 × 1074 coordinates still produced zero passing cached candidates. Frame 1492's corner appears close to the paint. Do not move markers to match model projections.

Created the focused editor at `outputs/hybrid-focused-review/editor.html` with only the two validation frames editable, full-resolution stills checked against existing previews, and a magnified placement view. Tested display in Firefox, zoom-to-source coordinate conversion and JSON export preserving the other 37 frames, original fit set and parent-cache linkage. The previous 248/279 review remains the latest validated result. No reference-fitting or calibration replay was run.

**Owner step:** Open the focused editor. On frame 1479, the preselected left box marker is wrong; click the actual V-shaped near penalty-area corner in the detail view. Verify the front goalpost bases, halfway/circle and near touchline. On frame 1492, check the same visible features and change only inaccurate points. Click the overview to center the zoom and the detail to place a point. For a straight or curved line, clear the existing feature only if it needs resampling, then place multiple samples along the visible paint. Download `pitch-1479-1492-reviewed.json` and provide its location. Both frames remain validation frames.

```bash
open outputs/hybrid-focused-review/editor.html
# After saving the edited JSON, run in a new output directory using the existing reference cache:
outputs/pnl-env/bin/python -u scripts/hybrid_pitch.py --coverage --manual ~/Downloads/pitch-1479-1492-reviewed.json --output-dir outputs/hybrid-owner-reviewed-25s
outputs/pnl-env/bin/python scripts/validate_hybrid_coverage.py outputs/hybrid-owner-reviewed-25s --manual ~/Downloads/pitch-1479-1492-reviewed.json
```

Rebuild if needed: `outputs/pnl-env/bin/python scripts/prepare_calibration_editor.py --manual outputs/hybrid-coverage-cache/all-checks-manual.json --priority 1479 1492 --review-only --output-dir outputs/hybrid-focused-review`. The downloaded package references the immutable parent and requests no new reference fits. If corrected checks still fail, investigate local model geometry with owner-approved fit readings and separate validation, retaining all thresholds.

## Current objective

Improve the reviewed hybrid calibration from commit e882c35 on the existing 120–145 s pilot (sampled frames 1339–1617 inclusive, stride 3, 11.158771 FPS). The owner visually confirmed the 122/279 accepted baseline frames. Target at least 90% supported coverage while retaining the original marking thresholds and preserving spatial continuity. Keep the existing keeper-aware pilot detections, team labels and video sampling. No new models or full-recording calibration.

## Completed and verified

- Original rejection audit: 148 frames failed the nearby manual check alone and nine failed both the nearby check and their own named markings. All 278 optical-flow steps were accepted in the existing cache. The original accepted regions were 1339–1403, 1424–1446 and 1502–1535.
- Tested forward and backward propagation from local two-, three- and five-reading fits and a global fit. Existing fits alone could not pass the four critical original check frames. Reused the existing motion and automatic PnLCalib/Roboflow calibration caches. Additional local references and named visual readings were selected on the cached source previews. These are manually estimated image points, with no surveyed field dimensions.
- Added horizon-aware projected line checking for visible boundary segments. A projected segment crossing the camera horizon had previously produced misleading endpoint-to-segment errors. Verified the corrected geometry on the actual near-touchline samples. Also corrected several front-post readings after zooming the source.
- Combined nearby reference homographies after normalizing their common-frame projections. The accepted blend at check 1498 is recorded in the final coverage audit. Added an offline sequence selection pass that maximizes coverage while limiting adjacent flow-compensated grid disagreement to 2 nominal metres. Both automatic models were checked, with zero direct automatic replacements meeting all requirements.
- Final conservative output: **248/279 frames (88.89%)**, up from 122/279 (43.73%). Recovered 128 previously withheld frames and withheld two previously accepted frames under the expanded evidence. 3,360/3,680 player/keeper observations mapped, including 157 keeper rows. All 17 displayed gate frames passed the existing named-feature thresholds (per-feature median <=9 px, worst <=20 px). There were 19 held-out-from-fit gate frames, with 1479 and 1492 withheld. Across accepted gate readings, median 3.12 px, p95 13.14 px, maximum 17.66 px. Adjacent accepted flow-compensated grid disagreement p95 1.10 nominal m, maximum 1.999 m across 237 adjacent pairs. These are selection gates, not an independent accuracy test.
- Verified all 279 rendered frames and all 279 native-converted playback frames at 11.159 FPS. Validated frame/position linkage, no mapped rows on withheld frames, bounds, gate errors and continuity. Existing pitch suite: 15 passed, three optional local tests skipped. Editor JavaScript syntax checked.

## Experiments and failed approaches

| Experiment | Result |
|---|---|
| Original hybrid baseline | 122/279, approved visually |
| Existing references in both directions | Same four critical original marking checks failed, so motion propagation alone is insufficient |
| Expanded references and blend, local selection | 253/279 marking-gated, but adjacent transfer disagreements up to 7.58 nominal m |
| Continuity-aware selection | 252/279 (90.32%) before expanded spot checks |
| Five additional manual spot checks | Initially 2/5 passed; zoomed source rereading and visible boundary checks gave 4/5, with 1479 failing (near-touchline median 68.4 px). These were added as gates |
| Added two targeted local reference frames | 255/279 (91.40%), but another three independent-from-selection spot checks at 1492, 1550, 1582 failed. The far post at 1582 disagreed by 49.7 px; the first two failures were much smaller |
| All accumulated checks and continuity gate | **248/279 (88.89%)**. This is the recommended review, pending owner validation. Earlier 90%+ versions are experimental |
| Last targeted reference at 1494 | Two candidate fits evaluated; still no passing 1492 candidate. Cache saved. No extra video generated; final reviewed output remains 248/279 |

All thresholds remain in force. The final gate set includes checks that were previously independent and later used to select candidates, so a fresh held-out evaluation is still needed. No genuinely unobservable interval has been established. Visible field markings remain in the principal rejected span. The evidence indicates recoverable calibration uncertainty, model geometry or annotation error, and possible local projection distortion rather than an optical-flow outage.

## Files created or modified in this session

- `scripts/hybrid_coverage.py` — multiple reference fitting/cache reuse, named boundary checks, reference blends, per-frame gate candidates, continuity-aware selection.
- `scripts/hybrid_pitch.py` — optional `--coverage` pipeline using existing renderer and nominal pitch; retains original mode. Added boundary-line fitting.
- `scripts/validate_hybrid_coverage.py` — validates actual exported video, matrices, positions and gate coverage; writes `validation.json`.
- `scripts/calibration_editor.html`, `scripts/prepare_calibration_editor.py` — full-frame editor, priority-frame dropdown labels, fit/reference checkbox, JSON import/export including fit set.
- `docs/SESSION_CHECKPOINT.md`, `docs/PROGRESS_TRACKER.md` — resumable state. Other documentation and calibration/database implementation changes that existed before this coverage session are older working-tree changes, preserved in the requested checkpoint. They have not all been revalidated this session.

## Local artifacts and caches (Git-ignored)

| Path | Contents |
|---|---|
| `outputs/hybrid-coverage-reviewed-25s/` | **Recommended final review**. `playback.m4v`, `review.mp4`, `frames.csv`, `positions.csv`, `homographies.json`, `coverage_audit.json`, `summary.json`, `validation.json`, marking overlays |
| `outputs/hybrid-coverage-editor/editor.html` | Ready-to-use full-frame manual editor, preloaded with accumulated readings and priority 1479, 1492 |
| `outputs/hybrid-coverage-cache/all-checks-manual.json` | Exact inputs for recommended review. Preserve this file and all its parent manual/cache files |
| `outputs/hybrid-coverage-cache/last-manual.json` | Latest additional attempted 1494 fit, not adopted; candidate cache present |
| `outputs/hybrid-coverage-cache/` | All intermediate manual packages and reference fit JSONs. Parent packages and cache hashes enable reuse. Do not delete |
| `outputs/hybrid-coverage-25s/` | Intermediate 253-frame experiment, discontinuous |
| `outputs/hybrid-coverage-continuous-25s/` | Intermediate 252-frame continuous experiment |
| `outputs/hybrid-coverage-validated-25s/` | Intermediate 240-frame experiment |
| `outputs/hybrid-coverage-final-25s/` | Intermediate 255-frame result, superseded by all-checks review |
| `outputs/hybrid-pitch-review-25s/` | Original visually approved 122-frame baseline |
| `outputs/pitch-cache-25s/motion.json`, `flow_audit.json` | Original flow and audits |
| `outputs/pitch-audit-25s/markings.json`, `views/` | Original approximate named landmark data and previews |
| `outputs/pnl-pilot-25s/A/`, `outputs/pitch-comparison-25s/B/` | Existing automatic homographies |
| `outputs/keeper-context-review/`, `outputs/team-shape-keepers-25s/` | Cached source previews and reviewed role/team observations |
| `outputs/pnl-env/bin/python` | Existing Python environment with SciPy 1.18.1, OpenCV 5.1.0 and NumPy 2.5.5; use for hybrid tasks |

All source footage, private readings, player outputs, model weights, preview images and videos remain ignored by Git. Keep the local outputs tree intact across sessions.

## Exact commands to resume

Use Terminal from the project root.

```bash
cd /Users/akashravipati/Projects/soccer-intelligence
open outputs/hybrid-coverage-reviewed-25s/playback.m4v
outputs/pnl-env/bin/python scripts/validate_hybrid_coverage.py outputs/hybrid-coverage-reviewed-25s --manual outputs/hybrid-coverage-cache/all-checks-manual.json
open outputs/hybrid-coverage-editor/editor.html
```

Regenerate the current review from the existing caches into a fresh directory, if necessary:

```bash
outputs/pnl-env/bin/python -u scripts/hybrid_pitch.py --coverage --manual outputs/hybrid-coverage-cache/all-checks-manual.json --output-dir outputs/hybrid-coverage-rerun
outputs/pnl-env/bin/python scripts/validate_hybrid_coverage.py outputs/hybrid-coverage-rerun --manual outputs/hybrid-coverage-cache/all-checks-manual.json
avconvert --source outputs/hybrid-coverage-rerun/review.mp4 --preset PresetHighestQuality --output outputs/hybrid-coverage-rerun/playback.m4v
```

Rebuild the editor if needed:

```bash
outputs/pnl-env/bin/python scripts/prepare_calibration_editor.py --manual outputs/hybrid-coverage-cache/all-checks-manual.json --priority 1479 1492 --output-dir outputs/hybrid-coverage-editor
```

After owner edits and downloads an updated JSON file (using a new filename/path and fresh output directory):

```bash
outputs/pnl-env/bin/python -u scripts/hybrid_pitch.py --coverage --manual ~/Downloads/pitch-references.json --output-dir outputs/hybrid-owner-refined-25s
outputs/pnl-env/bin/python scripts/validate_hybrid_coverage.py outputs/hybrid-owner-refined-25s --manual ~/Downloads/pitch-references.json
avconvert --source outputs/hybrid-owner-refined-25s/review.mp4 --preset PresetHighestQuality --output outputs/hybrid-owner-refined-25s/playback.m4v
open outputs/hybrid-owner-refined-25s/playback.m4v
```

The editor export is standalone and may refit the selected reference frames; the exact current manual package uses parent fit caches. Use a new output directory to preserve earlier experiments. Expensive stages have completed, so no active background computation remains.

## Next concrete development step / unfinished work

1. Ask owner to review the recommended video and use the editor at frames 1479 (~132.54 s) and 1492 (~133.71 s). These are the two critical gate failures in the contiguous 1474–1495 gap (22 of 31 withheld frames). Carefully verify front post bases, near penalty-box corner, halfway/circle and near-touchline samples. Add clear far-side landmarks when visible. Keep these as validation frames initially; if promoted to fitting, add fresh neighboring validation frames. The editor supports the fitting checkbox.
2. Refit on corrected evidence and re-run continuity-aware selection. Four additional accepted frames are needed to reach >=252/279 (90.32%). Do not relax gates. The other nine withheld frames are isolated, including one continuity failure at 1447.
3. Reserve additional source-view readings for a genuinely independent final check and owner visual review. The current output remains a provisional calibration review. Field length/width are assumed 105 × 68 m and remain unverified. Clipped feet, occlusion, homography extrapolation and virtual camera distortion can still cause position error. No physical-spacing approval or full-recording calibration yet.
