# Person and team reference review

The 10-frame starter package samples 15, 45, 75, 105, 125, 140, 175, 215, 255 and 300 seconds of `data/match_extended.mov` at the existing 11.16 FPS sampling instants. Images are 1920 × 1074, aligned with the cached boxes. The package contains 190 human suggestions. Team predictions are available at 125 and 140 seconds only. Team 1 wears light blue and Team 2 wears red. Goalkeeper team labels require human judgment. `predictions.json` is the separate, immutable evaluation input. Frame assets, backups and scores belong under ignored `outputs/`.

```bash
open outputs/person-annotation-10/annotation.html
```

Use the built-in guide to review all people and search the entire frame for misses. Press **B** to inspect the unmarked image, **D** to draw, **V** to edit, **H** or hold **Space** to pan, and **1–7** to assign categories. Complete each frame explicitly. Export a JSON backup into `outputs/person-annotation-10/`. Safari file launch was exercised successfully. For a stable localhost origin, the following alternative opens the same app from a normal Terminal. Use the same browser and origin when relying on autosave. Import a JSON backup when switching origins.

```bash
.venv/bin/python scripts/person_annotations.py serve --package outputs/person-annotation-10
```

The sandbox cannot bind a TCP socket. The local-file Safari smoke test verified image rendering, drawing, undo, redo, box visibility and a successful autosave write. The UI handler fixture exercises an export/import round trip, expansion, malformed references, navigation, zoom, pan, edits and reload recovery.

**Bulk editing.** Shift-click toggles a box in the selection. Shift-drag adds every box fully enclosed by the rectangle. Press **1–7** to label the selection, **Delete** to remove it, and **Esc** to clear it. Undo reverses an entire bulk edit. Reload the original page in the same browser and origin to resume autosave after an interface update.

## Completed reference

All 10 frames are complete. The local backup is `outputs/person-annotation-10/reference.json`. The [progress tracker](PROGRESS_TRACKER.md#ground-truth-evaluation) summarizes the saved JSON report at `outputs/person-evaluation-10` (no extension). Preserve both files. This set is sufficient for preliminary development. Defer expansion until a specific analytic validation question requires more labels.

## Optional future expansion or rescoring

Generate a larger package with the same pilot frames and additional temporally spaced frames. Import the old backup into the new package to restore matching frames. The generator verifies the cached detection and team inputs and decodes only the selected image assets. Neural inference is unnecessary.

```bash
.venv/bin/python scripts/person_annotations.py prepare --count 50 --output-dir outputs/person-annotation-50
open outputs/person-annotation-50/annotation.html
```

For a future verification, score the completed backup into a fresh file. The evaluator checks original prediction and reference provenance, then finds maximum-cardinality one-to-one human matches at IoU ≥ 0.50 and maximizes total IoU among those matches. The report includes detection precision/recall, role accuracy and role confusion, and separate raw and cumulative team accuracy, coverage and confusion.

```bash
.venv/bin/python scripts/evaluate_person_annotations.py \
  --package outputs/person-annotation-10 \
  --reference outputs/person-annotation-10/reference.json \
  --output outputs/person-annotation-10/evaluation.json
```

Unknown reference people count toward detection and are excluded from team/role denominators. Ignore regions can suppress an unmatched prediction when at least half of its own area falls inside the region. An otherwise valid person match takes precedence. Classification numbers are conditional on matched known reference labels. The report separates unavailable team predictions from available abstentions and gives both accuracy among assigned predictions and the correct fraction including abstentions.
