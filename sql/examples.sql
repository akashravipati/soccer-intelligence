-- Run from the project root:
-- sqlite3 -readonly -header -column outputs/phase4/soccer.sqlite < sql/examples.sql
-- These are descriptive data-review exercises. Counts are model observations.
-- All per-run aggregates include a run identifier to avoid mixing reruns.

-- 1. SELECT and WHERE: find high-confidence goalkeeper predictions in the
-- newer clip for review. Timestamp is in clip-relative milliseconds.
SELECT substr(detection_run_id, 1, 12) AS run,
       frame_index, ROUND(timestamp_ms / 1000.0, 3) AS clip_seconds,
       class_name, ROUND(confidence, 3) AS confidence
FROM detection_details
WHERE match_id = 'match-sample'
  AND class_name = 'goalkeeper'
  AND confidence >= 0.70
ORDER BY detection_run_id, frame_index, detection_row;

-- 2. GROUP BY and aggregates: count predicted boxes by class and run,
-- including all detections independent of whether ByteTrack matched them.
SELECT match_id, substr(detection_run_id, 1, 12) AS run, class_name,
       COUNT(*) AS box_count,
       ROUND(AVG(confidence), 3) AS mean_confidence,
       ROUND(MIN(confidence), 3) AS min_confidence,
       ROUND(MAX(confidence), 3) AS max_confidence
FROM detection_details
GROUP BY match_id, detection_run_id, class_name
ORDER BY match_id, detection_run_id, class_name;

-- 3. INNER JOIN: join track observations to their measured detection and
-- timestamp using keys. The two boxes can differ because of tracking.
SELECT substr(o.tracking_run_id, 1, 12) AS run, o.track_id, o.frame_index,
       ROUND(d.timestamp_ms / 1000.0, 3) AS clip_seconds,
       d.class_name, ROUND(d.confidence, 3) AS confidence,
       ROUND(d.x1, 1) AS detected_left_px, ROUND(o.x1, 1) AS tracked_left_px
FROM track_observations o
INNER JOIN detection_details d
  ON d.detection_run_id = o.detection_run_id
 AND d.detection_row = o.detection_row
 AND d.frame_index = o.frame_index
WHERE d.match_id = 'match-sample'
ORDER BY o.tracking_run_id, o.frame_index, o.track_id
LIMIT 12;

-- 4. LEFT JOIN: retain all detector observations for each tracking run,
-- even unmatched ones. Ball detections are outside the human-role tracker.
SELECT d.match_id, substr(r.run_id, 1, 12) AS tracking_run, d.class_name,
       COUNT(*) AS detected_boxes, COUNT(o.track_id) AS matched_boxes,
       COUNT(*) - COUNT(o.track_id) AS unmatched_boxes
FROM tracking_runs r
INNER JOIN detection_details d ON d.detection_run_id = r.detection_run_id
LEFT JOIN track_observations o
  ON o.tracking_run_id = r.run_id AND o.detection_row = d.detection_row
 AND o.frame_index = d.frame_index
GROUP BY d.match_id, r.run_id, d.class_name
ORDER BY d.match_id, r.run_id, d.class_name;

-- 5. Correlated subquery: find lower-confidence player detections relative
-- to their own run's mean player confidence. Select review candidates.
SELECT match_id, substr(detection_run_id, 1, 12) AS run,
       frame_index, detection_row, ROUND(confidence, 3) AS confidence
FROM detection_details d
WHERE class_name = 'player'
  AND confidence < (
      SELECT AVG(other.confidence)
      FROM detection_details other
      WHERE other.detection_run_id = d.detection_run_id
        AND other.class_name = d.class_name
  )
ORDER BY confidence, detection_run_id, detection_row
LIMIT 12;

-- 6. CTE: count pitch positions by quality per run, then express each
-- count as a share of all positions. Preserve unreliable observations.
WITH quality_counts AS (
    SELECT mapping_run_id, position_reliability, COUNT(*) AS n
    FROM positions
    GROUP BY mapping_run_id, position_reliability
), run_totals AS (
    SELECT mapping_run_id, SUM(n) AS total
    FROM quality_counts
    GROUP BY mapping_run_id
)
SELECT substr(q.mapping_run_id, 1, 12) AS run, q.position_reliability,
       q.n AS observations, t.total,
       ROUND(100.0 * q.n / t.total, 1) AS percentage
FROM quality_counts q
INNER JOIN run_totals t USING (mapping_run_id)
ORDER BY q.mapping_run_id, q.position_reliability;

-- 7. Window functions: LAG compares successive observations inside each
-- tracking run and local ID. Flag gaps or a predicted role change for review.
WITH sequence AS (
    SELECT match_id, tracking_run_id, track_id, frame_index,
           timestamp_ms, class_name,
           LAG(frame_index) OVER track_window AS previous_frame,
           LAG(class_name) OVER track_window AS previous_class
    FROM tracking_details
    WINDOW track_window AS (
        PARTITION BY tracking_run_id, track_id ORDER BY frame_index
    )
)
SELECT match_id, substr(tracking_run_id, 1, 12) AS run, track_id,
       previous_frame, frame_index, ROUND(timestamp_ms / 1000.0, 3) AS clip_seconds,
       frame_index - previous_frame - 1 AS missing_samples,
       previous_class, class_name AS current_class
FROM sequence
WHERE frame_index - previous_frame > 1 OR class_name <> previous_class
ORDER BY match_id, tracking_run_id, track_id, frame_index
LIMIT 20;

-- 8. Optional practice: compare baseline and refined team assignments.
-- A NULL label represents an abstention. LEFT JOIN preserves unknown
-- assignments, and the mapped slot is distinct from the run-local label.
SELECT substr(p.mapping_run_id, 1, 12) AS run, p.refined_role,
       COALESCE(b.aggregated_team, 'unknown') AS baseline_team,
       COALESCE(p.refined_team, 'unknown') AS refined_team, t.slot AS match_team_slot,
       COUNT(*) AS observations
FROM positions p
JOIN team_observations b
  ON b.classification_run_id = p.classification_run_id
 AND b.track_id = p.track_id AND b.frame_index = p.frame_index
LEFT JOIN team_clusters c
  ON c.classification_run_id = p.classification_run_id AND c.cluster_label = p.refined_team
LEFT JOIN teams t ON t.team_id = c.team_id
GROUP BY p.mapping_run_id, p.refined_role, b.aggregated_team, p.refined_team, t.slot
ORDER BY p.mapping_run_id, p.refined_role, baseline_team, refined_team;
