# Soccer Intelligence

A local-first soccer video intelligence project by a Purdue undergraduate studying Data Science and Applied Statistics, drawing on semi-professional refereeing experience.

## Goal

Demonstrate actionable, evidence-backed match analysis to the Purdue women's soccer coaching staff and earn an opportunity to contribute as a data analyst. The long-term product combines interactive footage review with automated tactical reporting. A secondary goal is a technically credible portfolio and independent learning.

## Initial MVP proposal

Process a short, authorized soccer clip locally, show player tracks and a simple pitch view where calibration is dependable, and demonstrate one quantified tactical pattern with timestamped video evidence across several reviewed examples. Start with pretrained detection and lightweight tracking. Use SQLite for reproducible analytical queries.

## Status

Phase 1 detection experiment completed on 2026-12-23 using the owner's normal Terminal. Native ARM64 Python 3.13.5 and PyTorch MPS successfully processed 100 sampled frames of soccer footage (10.01 seconds) in 17.49 seconds, producing a verified annotated video and 1,324 detection rows. The restricted Codex terminal still aborts during PyTorch import. CPU comparison and labeled accuracy evaluation remain untested. Phase 2 awaits owner approval.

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

## Project documentation

- [Development instructions](AGENTS.md)
- [Product vision](docs/PRODUCT_VISION.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Roadmap and success criteria](docs/ROADMAP.md)
- [Progress tracker](docs/PROGRESS_TRACKER.md)
- [Learning tracker](docs/LEARNING_TRACKER.md)
- [Dataset and model research](docs/RESEARCH.md)
