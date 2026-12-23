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
