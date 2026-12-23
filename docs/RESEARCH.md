# Research and technical evaluation

Reviewed 2026-12-23. **Verified** means a published primary source was inspected, or a command was executed locally. It does not imply a successful download or inference. **Proposed** means a design or experiment requiring validation. Links were accessible through web research; gated files and downloads were not accessed.

## Resource comparison

| Resource | Published evidence | Relevance and decision |
|---|---|---|
| SoccerTrack v2 | University soccer, ten panoramic 4K matches, synchronized player roles, identities, pitch positions, event labels and an annotated MOT subset | Preferred evaluation dataset and coaching-domain reference; access a single annotated clip |
| Roboflow Sports | Soccer example, pretrained YOLO checkpoints, tracking, team classifier and field projection | Preferred starting implementation reference; test player detector first, adopt components selectively |
| SoccerNet | Broadcast video and task-specific datasets, including 30-second tracking snippets, action spotting and game-state benchmarks | Later evaluation on broadcast views; access and use restrictions add friction |
| Metrica Sports sample-data | Anonymous tracking and aligned event data for three games, CSV or EPTS | Optional analytics and SQL reference on cleaned tracking, decoupled from CV |

## SoccerTrack v2

Verified:

- The canonical Hugging Face dataset card lists v1.2, about 145 GB total, and gated file access requiring an account and acceptance of access conditions. The project site also links a Drive mirror. The full release exceeds the approximately 61 GiB available on this disk.
- The MOT folder provides four-minute paired video and box/ID labels. The release fixes timing issues in earlier versions. The dataset card identifies test matches 128057 and 132831. The project landing page's example split differs, so use the pinned dataset card for evaluation splits.
- The separate ball track is reconstructed between annotated actions, with some boundaries clamped. It cannot establish frame-level visual ball-detection accuracy. The dataset uses a centered metric pitch coordinate system; inspect source metadata for each camera.
- Publisher lists dataset CC BY 4.0 and repository code MIT. Attribute source and paper, indicate modifications and review access conditions before use.
- Baseline/loader and evaluation code are published; Apple MPS operation and availability of runnable baseline weights were not established. These are research references rather than a dependency for the first experiment.

Sources: [Project](https://atomscott.github.io/SoccerTrack-v2/), [paper](https://arxiv.org/abs/2508.01802), [repository](https://github.com/AtomScott/SoccerTrack-v2), [dataset card](https://huggingface.co/datasets/atomscott/soccertrack-v2), [MOT video listing](https://huggingface.co/datasets/atomscott/soccertrack-v2/tree/main/mot/clips), [annotation listing](https://huggingface.co/datasets/atomscott/soccertrack-v2/tree/main/mot).

## Roboflow Sports

Verified:

- The soccer example's setup script references three direct Google Drive checkpoint downloads: football-player-detection.pt, football-ball-detection.pt and football-pitch-detection.pt, along with five MP4 demos. The player model's code expects ball, goalkeeper, player and referee classes. The example uses 1280-pixel player inference, ByteTrack and separate team/radar steps.
- The current package metadata specifies Python >=3.11 and MIT; dependencies include torch, supervision, OpenCV, numpy, scikit-learn, tqdm, transformers, sentencepiece, protobuf and umap-learn. The soccer requirements and setup also use ultralytics and gdown. The example's documented MPS flag is a useful compatibility signal.
- The demo README documents the YOLO model's AGPL-3.0 terms. The Sports and Supervision code is MIT. Its proposed RF-DETR soccer port is experimental and has no published soccer checkpoints at the time of review. RF-DETR's permissive models are worth revisiting if distribution terms become important.
- The script establishes checkpoint URLs, with no proof of download availability, file sizes, hashes, checkpoint architecture/version compatibility, or exact training-data license lineage. Demo-video reuse rights were not established. Check these before acquiring or publishing assets. Ultralytics also documents AGPL terms and an enterprise alternative.

Proposed: download only the player checkpoint after approval, check source and file metadata, run with MPS and CPU. PyTorch checkpoints can contain executable serialized content; obtain only the identified trusted upstream artifact. Verify actual classes from checkpoint metadata. Keep pitch/ball weights and embedding classifier optional. A simpler jersey-color classifier can start with cropped torso colors. The local .pt execution path avoids paid inference endpoints.

Sources: [Soccer example and terms](https://github.com/roboflow/sports/tree/main/examples/soccer), [setup script](https://github.com/roboflow/sports/blob/main/examples/soccer/setup.sh), [example code](https://github.com/roboflow/sports/blob/main/examples/soccer/main.py), [package metadata](https://github.com/roboflow/sports/blob/main/pyproject.toml), [requirements](https://github.com/roboflow/sports/blob/main/examples/soccer/requirements.txt), [Ultralytics license guidance](https://docs.ultralytics.com/modes/train/).

## SoccerNet

Verified: task-specific datasets are hosted on Hugging Face, some require account approval and NDA. Tracking task describes 100 clips of 30 seconds at 1080p with player, referee, ball and other role annotations, plus HOTA evaluation. Website FAQ describes research-only use of the dataset, restricted redistribution of video and attribution for research presentation excerpts. Check each specific dataset's conditions and algorithm license before use. Raw broadcast footage and large benchmark downloads are deferred.

Proposed: use a single tracking clip for domain-shift evaluation after the fixed-view pipeline works. Published baselines may be research-oriented; model weights and dependency/MPS behavior for a specific baseline are unresolved. This is not the first model source.

Sources: [SoccerNet](https://www.soccer-net.org/), [data access](https://www.soccer-net.org/data), [tracking](https://www.soccer-net.org/tasks/tracking), [FAQ](https://www.soccer-net.org/faq).

## Metrica Sports

Verified: public repo includes two anonymized CSV games and a third with EPTS tracking and JSON events. CSV coordinates are normalized with origin at the upper-left and examples use 105 x 68 m pitches. Tracking and events share timing. Publisher asks for responsible use and credit for public work; no standard explicit data license appeared in the inspected repository listing/README. Repository provides tracking/events rather than downloadable synchronized raw footage for CV. Separate Metrica service describes sample-game video access; rights and synchronization through that service were not verified.

Proposed: use Sample Game 1 home/away tracking and event CSVs for a local SQL/feature-engineering exercise if required, after verifying file sizes and terms. Transform coordinates into the canonical convention with explicit orientation. Use SoccerTrack for any public evidence-linked demonstration where suitable.

Sources: [Sample data](https://github.com/metrica-sports/sample-data), [Friends of Tracking tutorial code](https://github.com/Friends-of-Tracking-Data-FoTD/LaurieOnTracking), [sample video workflow](https://www.metrica-sports.com/blog/data-driven-video-analysis).

## Hardware and foundation

Verified local environment is native ARM64, Python 3.13.5, macOS 27.3, uv 0.13.12, SQLite 3.54.0. See [Progress tracker](PROGRESS_TRACKER.md) for the full inventory. The owner reports M4 Pro and 24 GB unified memory; sandbox blocked independent sysctl CPU and RAM checks.

Published evidence: PyTorch provides a native CPython 3.13 macOS ARM64 wheel (2.16.0 listing observed), documented MPS support and runtime device checks. Ultralytics supports device="mps" for native .pt prediction. PyPI lists Python >=3.8 for Ultralytics, >=3.10 for Supervision; Python 3.13 is a plausible common target. The exact locked transitive dependencies and OpenCV video codec support have not been resolved or tested. ByteTrack APIs can change; inspect pinned versions.

Recommendation: native Python with uv, PyTorch and Ultralytics using the soccer player checkpoint, OpenCV, Supervision and lightweight association on CPU. Run a smoke test for Apple MPS first, compare CPU, and keep settings explicit. MPS can lack operators and precision modes, so start float32. Use small initial resolution, batch one, sequential processing and cached output; seek higher resolution only if quality demands it. Avoid full embedding or multi-model passes until the detection and track quality justify them. Core ML export is a later measured optimization.

Source links: [Apple PyTorch/Metal](https://developer.apple.com/metal/pytorch/), [MPS documentation](https://docs.pytorch.org/docs/main/notes/mps.html), [Ultralytics prediction](https://docs.ultralytics.com/modes/predict/), [PyTorch wheels](https://pypi.org/project/torch/), [Ultralytics package](https://pypi.org/project/ultralytics/), [Supervision package](https://pypi.org/project/supervision/).

## Smallest useful first experiment

Preferred reproducible sample: SoccerTrack v2, one MOT clip `mot/clips/118577.mp4` (listed 270 MB, smallest video in the ten-file listing) and its `mot/118577.txt` labels (listed 6.25 MB), using the v1.2 release or a recorded revision. This is a train-split match; reserve 128057 or 132831 for an eventual independent test.

After approval, accept access conditions and acquire only these two files if allowed. Select the first 10 continuous seconds containing visible players and a ball when possible; preserve exact frame offset into the label file and verify label indexing/duration. If the selected interval has a cut or poor visibility choose a contiguous alternative and record the start offset. Smoke-test only ten seconds; compare boxes against labels in ten frames and follow five tracks. Then extend to 30 seconds or additional intervals if needed.

If access is slow, a rights-cleared owner-provided 10–30 s wide-angle, steady sideline clip is the smallest practical input (manual labels for ten frames). Roboflow's example script lists `2e57b9_0.mp4` but its size, current download and reuse rights are unresolved. Use it only after confirming these details. No file was downloaded in Phase 0.

## Phase 1 access and inputs (2026-12-23)

- SoccerTrack v2's canonical dataset card still requires Hugging Face sign-in and agreement to access conditions. The file listing currently retains the CC BY 4.0 designation. No access agreement was accepted or data downloaded.
- Roboflow Sports' upstream script still points to the player checkpoint at `https://drive.google.com/uc?id=17PXFNlx-jI7VjVo_vQnB1sONjRyvoB-q`. The example names YOLOv8 and AGPL-3.0. This candidate was subsequently downloaded and verified, and successfully used on MPS. No assertion of individual training-data rights or exact checkpoint architecture can be made until additional provenance is available. [Upstream setup](https://github.com/roboflow/sports/blob/main/examples/soccer/setup.sh), [example license](https://github.com/roboflow/sports/tree/main/examples/soccer).
- Fallback chosen: Maximilian Schönherr, *Amateurfußball Torschuss von oben*, 5 February 2022, approximately 32 seconds, 3840 x 2160, 23.74 MiB (24,894,974 bytes). The author's Wikimedia Commons file page declares own work and CC BY-SA 4.0; it provides the original file and the published SHA-1 `0b2eb0e6537ac8af748ae88b7eeaaeac39cd43d5`. The license permits use and modification with attribution and share-alike when distributing a modified version. Any shared annotated derivative should credit the author, link the source and license, and describe the modifications (trimmed, sampled, resized, silent, detection overlays). This aerial viewpoint was suitable for a mechanics smoke test, with observed grass/goal false positives and small-object limitations. The smaller sample does not have ground-truth boxes. [Source file and attribution](https://commons.wikimedia.org/wiki/File:Amateurfu%C3%9Fball_Torschuss_von_oben.webm), [license](https://creativecommons.org/licenses/by-sa/4.0/).
- Terminal DNS failed for PyPI, Google Drive, Wikimedia upload and GitHub. Web metadata research is available; package and media files could not be fetched by the local terminal. A search of existing uv caches did not find the required packages.

Experiment configuration proposal: 10 decoded seconds sampled at approximately 10 FPS (uniform integer frame stride), 1280 inference size, 0.25 confidence, 0.7 NMS IoU, FP32, separate MPS and CPU runs. Resize decoded frames down to at most 1920 pixels on the long axis for output; record actual source/output shapes. The runner uses only torch, Ultralytics and OpenCV (plus their dependencies), with gdown for checkpoint acquisition. Supervision and the full Sports repository are deferred to later stages. Inspect class names from the loaded checkpoint. [Ultralytics detection outputs](https://docs.ultralytics.com/tasks/detect/), [prediction settings](https://docs.ultralytics.com/modes/predict/).

The measured outputs will report pipeline wall time including decoding, prediction, plotting and encoding; prediction time includes first-frame setup, and MPS is synchronized before timing ends. Peak process RSS is the macOS high-water mark (bytes). MPS allocations are sampled after predictions and may miss transient peaks. GPU driver allocation and process RSS can overlap due to unified memory; they should not be added. Confidence summaries describe retained boxes, including repeated observations across frames, and cannot establish accuracy without labels.

### Download and runtime follow-up

The owner manually installed dependencies and obtained the two files. The video SHA-1 matches the published Wikimedia checksum. OpenCV 5.1.0 decodes the original 3840 × 2160, 29.970 FPS, 959-frame WebM. The first frame shows an amateur small-sided game from a steep aerial viewpoint, with small figures and some nearby people outside the playing area.

The 130 MiB-class checkpoint (SHA-256 `75b09c377fbf9d0791d23f6cfb689f5aed6eaa43a6818bd1fb884cf7507fffaf`) passes the ZIP archive CRC check. Static inspection of the serialized metadata identifies YOLOv8x as the training base, Ultralytics 8.2.11 as the checkpoint version, creation date 2024-05-08, four classes (ball, goalkeeper, player, referee), detection task, AGPL-3.0 and training data path referring to football-players-detection-9. This confirms published checkpoint metadata without executing its pickle contents. Exact training-image rights remain unresolved.

Installed package metadata: native Python 3.13.5, PyTorch 2.16.0, torchvision 0.29.2, Ultralytics 8.4.254, OpenCV 5.1.0.95, gdown 7.0.1. The restricted terminal aborts on PyTorch import with `bad err=11 in Xbyak::Error`, exit 134. Both MPS and CPU experiments abort before checkpoint load. Local sysctl reads for the two CPU features cited in the matching [Codex bug report](https://github.com/openai/codex/issues/69472) are denied. This is evidence of a sandbox import issue rather than a determination of whether the host GPU works. The owner subsequently used their normal Terminal to load and execute the checkpoint successfully on MPS. The earlier sandbox restriction remains.

### Phase 1 benchmark outcome

Verified external run artifacts show native MPS, FP32, 100 frames sampled at 9.99 FPS, 1280 inference size, 0.25 confidence and 0.7 NMS IoU. Model input/asset hashes matched local files. The independently decoded annotated video was 1920 × 1080, 10.01 s. Prediction took 15.82 s (6.32 FPS) and the processing loop took 17.49 s (5.72 FPS). Peak process RSS was 1.26 GiB; sampled peak GPU tensor/driver allocations were 0.26/1.31 GiB. No CPU benchmark succeeded; relative MPS speedup is unknown.

This verifies the soccer checkpoint and the chosen native local inference pipeline as a working foundation. The 1,309 player predictions had median confidence 0.712. Ball produced 12 boxes across 12 frames, referee three boxes across three frames, goalkeeper zero. Review confirms background grass and goal-frame false positives (including high confidence), overlapping role predictions, apparent missed people and an obstructive overlay. The small-sided aerial footage lacks labeled roles and boxes; quantitative accuracy and transferability are unresolved. See [Progress tracker](PROGRESS_TRACKER.md#phase-1-benchmark-and-evaluation--verified-2026-12-23) for detailed metrics and timestamps. A 90-minute clip under the same conditions is estimated at ~157 minutes end-to-end; sustained performance has not been measured.
