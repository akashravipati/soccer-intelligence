# Learning tracker

Owner: Purdue Data Science and Applied Statistics undergraduate. Prior experience informs tactical judgment; technical proficiency will be assessed through independent work.

Status key: Planned = no exercise verified; Practicing = attempted with guidance; Independent = owner demonstrates and explains a task without solution supplied. No proficiency is inferred from assistant-generated work.

| Concept | Owner exercise and evidence | Status |
|---|---|---|
| Git/GitHub | Initialize locally, inspect diff/status and make a meaningful commit; explain local vs remote | Practicing |
| Python environments | Explain isolation, inspect interpreter and dependency versions, reproduce setup | Practicing |
| CV detection | Explain boxes, classes, confidence, input resolution and errors; manually annotate sample frames | Practicing |
| Tracking/evaluation | Explain association and anonymous IDs; count switches and calculate precision/recall | Planned |
| Database design | Define table grain, key relationships and useful indexes | Planned |
| ETL and caching | Load a clip or sample, validate row counts/nulls, rerun to show idempotence | Planned |
| SQL joins and CTEs | Join positions, teams and intervals; build a width calculation in stages | Planned |
| SQL subqueries and window functions | Compare each episode to the match/context median or rank example intervals; use partitions and order correctly | Planned |
| Feature engineering | Define eligible intervals, coverage filters, spatial feature and missing-data policy | Planned |
| Applied statistics | Summarize distribution, distinguish small-sample estimates and selection bias; compare manual calculation | Planned |
| Applied ML | Evaluate team clustering with labeled crops and explain domain shift | Planned |
| Visualization | Create and critique a tactical pitch plot and evidence-linked chart | Planned |

## Learning log

2026-12-23 — Phase 0 introduced the planned CV pipeline, timestamp and coordinate contracts, model evaluation, SQL schema design and data licensing. No owner exercise or assessment verified. Next independent task: initialize local Git, then inspect status and explain the working tree before the first commit.

2026-12-23 — Phase 1: owner reported initializing the repository and pushing the first commit; local Git confirms commit and upstream tracking. Independent proficiency awaits the owner's explanation of the working tree and remote. The assistant created an isolated native ARM64 environment. The owner subsequently installed the dependencies and downloaded the model and video. The sandbox initially aborted during PyTorch import, requiring the owner to run the experiment in their normal Terminal.

### Detection concepts for owner review

- **Model:** the published Roboflow Sports YOLOv8 soccer player checkpoint is the first candidate because it was designed for soccer footage and includes player, goalkeeper, referee and ball classes. Static checkpoint inspection confirmed YOLOv8x training base and all four classes; the owner subsequently confirmed successful runtime loading in normal Terminal.
- **Input:** one decoded BGR video frame, resized by the model to its configured inference dimensions while maintaining aspect ratio. It operates independently on sampled frames.
- **Output:** a set of rectangular pixel boxes, class IDs and confidence scores for each frame. A rectangle is a model estimate; the same athlete may produce a separate detection in every frame.
- **Confidence:** a model score for a retained class prediction, from 0 to 1. Raising the threshold filters more predictions, often trading recall for precision; non-maximum suppression removes overlapping candidate boxes. Confidence is not an empirically calibrated correctness probability.
- **Acceleration:** PyTorch MPS uses the Apple GPU. Verify with an actual device tensor calculation and confirm model parameters reside on MPS during prediction. A matched CPU benchmark remains pending; MPS inference has succeeded.
- **Evaluation:** compare predictions to labeled boxes using intersection over union (IoU) and class; count false positives and misses. Small distant players, overlapping boxes, camera viewpoint and motion blur are likely challenges. The smoke run revealed grass/goal false positives, sparse ball predictions, and some apparent missed players. Formal accuracy requires labels.

2026-12-23 — Owner confirmed a real MPS tensor calculation and detector checkpoint load outside the sandbox. The original checkpoint and the predictor's inference model are separate objects in installed Ultralytics 8.4.254. Device verification must inspect the active model and its input-processing device. The owner subsequently executed the corrected run successfully, inspected the annotated video and identified grass false positives.

2026-12-23 — Phase 1 complete. Owner installed dependencies in the isolated environment, acquired inputs, ran the corrected detector on MPS and reviewed playback. Metrics and CSV independently verified: 100 frames, 1,324 boxes, 6.32 prediction FPS and 5.72 processing FPS. The player median confidence is 0.712; a grass false positive scored 0.814. A score is not a measured correctness probability. Ball outputs on 12/100 frames and zero goalkeeper predictions describe observed outputs, not accuracy. No independent proficiency designation assigned without the owner's explanation/assessment.

After explicit Phase 2 approval, the next suggested independent exercise is to select ten representative frames, label person boxes, and compare precision/recall at two confidence thresholds using IoU >= 0.5. Explain how false positives, misses, and repeated observations affect the evaluation. No tracking or labeling exercise was started in Phase 1.
