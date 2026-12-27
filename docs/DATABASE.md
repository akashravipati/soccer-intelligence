# SQLite database and SQL practice

Phase 4 stores the verified camera and model observations in an isolated local SQLite file. Use the [schema](../sql/schema.sql) as the source of truth and the [ETL script](../scripts/import_experiment.py) to load completed experiments. Python's standard-library `sqlite3`, `csv` and `json` are sufficient for this stage. No video decoding, inference, tracking or clustering is performed.

## Setup and reproducible imports

From the project root, run the following commands. The match keys are local identifiers for these two source clips. Each match has two anonymous participant slots. The explicit mapping for the newer clip associates the previously visually reviewed dark/navy and red clusters with slots 1 and 2. Team names and actual athlete identities are unknown.

```bash
.venv/bin/python scripts/import_experiment.py \
  --match-key original-sample \
  --phase1-dir outputs/phase1-mps \
  --phase2-dir outputs/phase2-bytetrack

.venv/bin/python scripts/import_experiment.py \
  --match-key match-sample \
  --phase1-dir outputs/phase1-match \
  --phase2-dir outputs/phase2-match \
  --phase3a-dir outputs/phase3a-match \
  --phase3b-dir outputs/phase3b-match \
  --calibration configs/match_sample_calibration.json \
  --team-1-slot 1 --team-2-slot 2
```

The default database is `outputs/phase4/soccer.sqlite`. Use `--database outputs/phase4/another.sqlite` for a separate file. Phase 1 is required; subsequent stages are optional in order. A later import may add downstream stages or separate runs for the same source. Supply the same stable match key for additional clips belonging to that match, a new key for another match, and optional explicit cluster-to-team slots only when reviewed. Unmapped cluster labels are retained independently. Once a run has a stored mapping, conflicting mapping options fail validation.

New databases use schema version 2 with foreign keys. Existing v1 databases stay unchanged and accept legacy imports. Use a fresh v2 database for [automatic pilot imports](PITCH_PILOT.md#optional-sqlite-import-after-review). Replay tracking windows retain absolute sample indices. Automatic references, propagated estimates and unavailable calibrations retain ordinal confidence and rejection reason per frame. The accepted column describes the optical-flow step. Calibration status and homography presence determine mapping validity.

The importer enables foreign keys. It hashes the original CSV, JSON and configuration files, verifies the recorded parent hashes, and derives stage-specific run IDs from artifact hashes plus their parent ID. Two identical bundles have the same IDs even when imported from another directory. A changed, valid experiment receives a new run ID. Source/checkpoint hashes are checked against the original files when present locally; offline imports rely on the recorded source hashes and verified cache linkage. A unique source hash prevents accidental reassignment of the same clip to another match. The importer checks sampling metadata, frame/source indices, timestamps, labels, matched detector boxes, track summaries, team/role states, projection matrices, pixel conversion and quality flags. Original stage metrics remain as JSON with the artifact hashes for provenance.

Each import runs inside a single immediate transaction. Every imported row is read back and compared to expected transformed values. Duplicate runs verify stored values instead of inserting new rows. A failed import rolls back the full transaction. The ETL uses in-memory CSV lists for these short clips; full-match memory behavior and incremental append/chunking are deferred. The current schema is versioned, with future migrations to be added when needed. Do not modify the derived database directly if reproducibility is required.

## Schema and grain

```mermaid
erDiagram
    matches ||--o{ teams : participants
    matches ||--o{ clips : contains
    clips ||--o{ detection_runs : processed
    detection_runs ||--o{ frames : samples
    detection_runs ||--o{ detection_classes : predicts
    frames ||--o{ detections : contains
    detection_classes ||--o{ detections : classifies
    detection_runs ||--o{ tracking_runs : input
    tracking_runs ||--o{ tracks : emits
    tracks ||--o{ track_observations : observations
    detections ||--o{ track_observations : associated
    tracking_runs ||--o{ classification_runs : input
    classification_runs ||--o{ team_clusters : fits
    teams o|--o{ team_clusters : optional_mapping
    classification_runs ||--o{ team_observations : produces
    track_observations ||--o{ team_observations : input
    classification_runs ||--o{ mapping_runs : input
    mapping_runs ||--o{ calibration_frames : calibrates
    calibration_frames ||--o{ positions : transforms
    team_observations ||--o{ positions : input
```

| Table | Grain and primary key |
|---|---|
| `matches` | One match, `match_id` |
| `teams` | One anonymous match participant, `team_id`; unique `match_id, slot` |
| `clips` | One source asset, `clip_id`; unique source SHA-256 |
| `detection_runs`, `tracking_runs`, `classification_runs`, `mapping_runs` | One immutable stage experiment, `run_id`; each downstream run references its parent |
| `frames` | One sampled video frame, `detection_run_id, frame_index` |
| `detection_classes` | One model class per detection run, `detection_run_id, class_id` |
| `detections` | One predicted bounding box, `detection_run_id, detection_row` (1-based CSV data row) |
| `tracks` | One anonymous local ID, `tracking_run_id, track_id` |
| `track_observations` | One matched detection in a track at a sampled frame, `tracking_run_id, track_id, frame_index` |
| `team_clusters` | One fitted jersey label per classification run, `classification_run_id, cluster_label`; optional match team association |
| `team_observations` | One classified observation, `classification_run_id, track_id, frame_index` |
| `calibration_frames` | One frame transform and diagnostics, `mapping_run_id, frame_index` |
| `positions` | One mapped observation with refined role/team and quality, `mapping_run_id, track_id, frame_index` |

A track ID is never a roster or athlete identifier. The tracking run references a detector run and its source clip/match, so identical integer IDs across matches or runs have independent meaning. There is currently no athlete mapping or identity verification. A track can contain several detector classes; role is recorded at observation level. The owner's visual observations of temporary referee/player switches and fragmented IDs illustrate why the distinction matters.

Repeated class names, frame timestamps, measured detector boxes and original role/confidence are stored once and joined through keys. The estimated tracker boxes have their own columns. A track's temporal filter flag is constant across its observations and is stored once; the summary CSV's counts, durations, gaps, confidence and geometry statistics are checked against the linked track data. The stage run stores its complete metrics JSON and artifact hashes for reproducibility. SQL constraints include primary/foreign keys, composite run/observation relationships, unique associations, confidence ranges, boolean domains, ordered boxes, role/team exclusions, position null consistency and same-match team mappings. Indexes cover run parents, frame/time lookups, class and position-quality filtering.

## Data conventions

- `frame_index` is zero-based for the sampled frame. `source_frame` is zero-based for the original clip. `timestamp_ms` is clip-relative, calculated from reported source FPS and source frame index, using the exact stored CSV value when a detection is present. It is synthesized to the same precision for empty frames. Exact variable-frame-rate timing is unresolved.
- `detections.x1/y1/x2/y2` and `track_observations.x1/y1/x2/y2` are pixels in the resized detection image. `detection_details` derives the source-image box by scaling each axis. `positions` stores both bottom-center pixel coordinate systems exactly as exported, and pitch coordinates in meters. Coordinate convention and assumed dimensions are stored per mapping run.
- Unknown team labels and empty optional CSV fields become SQL `NULL`. True/false become 1/0. Use `IS NULL` for unknowns and `COUNT(column)` to count only non-null values. Known goalkeeper/referee roles, role candidates and uncertain roles remain distinct. Phase 3A raw, cumulative and aggregate team labels/votes are separate from Phase 3B refined labels/votes.
- All mapped observations remain in `positions`, including outside-pitch, clipped, extrapolated or unreliable estimates. Respect the quality flags and assumed field geometry. Missing coordinate pairs remain null.
- `processing_runs` lists all four run types through a union view. `detection_details` joins classes, frames, match and source box conversions. `tracking_details` joins a track's measured detection, tracked box, time and filter flag. These views are convenient for learning; underlying tables expose the relationships.

## SQL learning exercises

Run all eight documented examples (read-only) using the local SQLite CLI:

```bash
sqlite3 -readonly -header -column outputs/phase4/soccer.sqlite < sql/examples.sql
```

Or start an interactive session:

```bash
sqlite3 -readonly outputs/phase4/soccer.sqlite
.headers on
.mode column
.tables
.schema tracks
```

Copy an individual query from [sql/examples.sql](../sql/examples.sql) into the interactive prompt, ending the statement with a semicolon. Return to the shell with `.quit`. The examples filter or summarize observations for data review, with tactical metric development deferred.

| Example | Concept and purpose |
|---|---|
| 1 | `SELECT/WHERE`: pick high-confidence keeper boxes and find the playback times. |
| 2 | `GROUP BY/COUNT/AVG/MIN/MAX`: summarize detector activity and confidence by match, run and predicted class. |
| 3 | `INNER JOIN`: retrieve a track's measured box, tracked box and timestamp from two tables. |
| 4 | `LEFT JOIN`: keep all detector boxes and determine which are associated. Count nullable track IDs rather than all rows to identify matches. |
| 5 | Correlated subquery: select player boxes below their own run's average confidence for review. |
| 6 | CTEs: build per-quality counts and per-run denominators, then join them for position coverage. |
| 7 | Window function `LAG`: compare adjacent observations for the same run-local track to flag missed samples or detector role changes for review. |
| 8 | Multiple joins and grouping: compare baseline/refined team labels and preserved roles, including unknown values and anonymous match team slots. |

Independent practice: before executing each query, predict its row grain and explain why its join keys include run identifiers. Then change the keeper confidence threshold, rewrite Example 4 to inspect an individual match, and adapt Example 7 to count tracks with at least one gap. Compare the resulting count to the Phase 2 tracker report. Explain why a role change or a gap does not establish a verified identity switch. Independent proficiency remains unassessed.

All eight queries were executed on the populated database. Detailed measured counts and timings are in the [progress tracker](PROGRESS_TRACKER.md).
