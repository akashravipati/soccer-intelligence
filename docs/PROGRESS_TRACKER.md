# Progress tracker

Last updated 2026-12-23.

## Current phase

Phase 1 — detection experiment and evaluation complete. The owner successfully ran the corrected MPS experiment in their normal Terminal; outputs, counts, input hashes and annotated video independently verified. CPU comparison remains untested and is deferred. Git commit/push requires the owner's Terminal. Phase 2 awaits explicit approval.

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
| Commit and push Phase 1 | Blocked | git add failed to create .git/index.lock (Operation not permitted); GitHub DNS lookup failed |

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
- Formal player/ball/role accuracy, representative match evaluation, model threshold selection, longer-run performance and tracking remain unverified. Phase 2 requires owner approval.
- Git writes require the owner's local Terminal in this workspace because .git/index.lock creation was denied. Videos, weights, generated outputs, caches, and .venv are Git-ignored. Only reviewed scripts and documentation are intended for this commit.

Manual Git commands:

```bash
git add README.md docs/ARCHITECTURE.md docs/LEARNING_TRACKER.md docs/PROGRESS_TRACKER.md docs/RESEARCH.md docs/ROADMAP.md scripts/detect_clip.py
git diff --cached --check
git diff --cached --stat
git commit -m "Complete Phase 1 local MPS soccer detection experiment"
git push origin main
```
