# Progress tracker

Last updated 2026-12-23.

## Current phase

Phase 0 — research and planning complete; Git initialization blocked. Phase 1 pending explicit owner approval.

| Phase 0 task | Status | Evidence |
|---|---|---|
| Inspect environment | Complete | Local commands confirmed tools and native ARM64; hardware details partly owner-reported |
| Initialize Git repository | Blocked | git init -b main returned .git: Operation not permitted; git status found no repository |
| Research four proposed resources | Complete | Primary-source findings and limitations in RESEARCH.md |
| Recommend CV foundation | Complete (proposal) | Existing soccer player checkpoint path, local MPS/CPU compatibility evidence, unresolved runtime checks |
| Propose modular architecture | Complete (proposal) | ARCHITECTURE.md |
| Establish 15-hour MVP roadmap | Complete (proposal) | ROADMAP.md |
| Create persistent documentation and ignore rules | Complete | All nine requested files created and inspected; Git ignore behavior will be verified when Git is initialized |
| Identify smallest test sample | Complete (proposal) | SoccerTrack MOT 118577, 10-second experiment with paired labels |

## Environment inventory

| Item | Verified local observation |
|---|---|
| Project | Initially empty directory; no pre-existing repo |
| OS / CPU architecture | macOS 27.3 (26C62), Darwin ARM64, native Python arm64 |
| CPU / RAM | M4 Pro, 12 CPU cores, 24 GB unified memory reported by owner; sysctl denied |
| Available storage | Approximately 61 GiB available, from df -h . |
| Python | 3.13.5 at /Library/Frameworks/Python.framework/Versions/3.13/bin/python3 |
| uv | 0.13.12 at /opt/homebrew/bin/uv |
| Git | 2.54.0 (Apple Git-157) |
| SQLite | 3.54.0 at /usr/bin/sqlite3 |
| Homebrew / developer tools | brew on PATH; Xcode command line tools at /Library/Developer/CommandLineTools |
| ffmpeg, ffprobe, gh | Not found on PATH |
| Python package discovery | numpy and pandas discoverable in base interpreter; torch, ultralytics, supervision, cv2 and sklearn not found |
| MPS | Not yet runtime-tested; PyTorch absent |
| Internet | Research web access worked; no payload downloads attempted |

## Decisions proposed for owner approval

- Use Roboflow Sports as reference, initially only a soccer-specific player checkpoint. Native Python and local MPS/CPU benchmark before committing versions.
- Evaluate on one SoccerTrack v2 annotated MOT clip, use Metrica sample for independent analytics only if needed.
- SQLite for structured data and user-led advanced SQL. A local review/report reads cached CV stages.
- Focus on one owner-approved tactical finding and supporting intervals. Hold full-match automation for later.
- Candidate first metric is manually contextualized defensive width. Confirm with owner before implementation.

## Current blockers and unresolved decisions

- Workspace permission profile protects .git against writes. Initialization failed, no local repository created. Owner can initialize using their Terminal in this project with `git init -b main`. Verify success via `git status --short --branch` in Phase 1.
- SoccerTrack gated access and exact checkpoint downloads/compatibility pending. Data/weight/video rights require asset-specific verification before use or publishing.
- Dependency lock, MPS performance, codec support, small-ball recall, occlusion, team separation, calibration and timestamp alignment are untested.
- Need owner agreement on coaching question and access to representative footage. Final demo license/distribution model is unresolved.

## Next step

Owner initializes Git locally from the project directory, then approves Phase 1. Phase 1 starts with environment setup and a one-checkpoint, ten-second benchmark. No implementation or dependency setup has started.
