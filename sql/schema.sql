-- Schema v2. All timestamps are clip-relative milliseconds. Pixel boxes are
-- resized detection-image coordinates; source dimensions permit conversion.
-- Execute with PRAGMA foreign_keys = ON.
CREATE TABLE matches (
    match_id TEXT PRIMARY KEY,
    label TEXT NOT NULL
) STRICT;
CREATE TABLE teams (
    team_id INTEGER PRIMARY KEY,
    match_id TEXT NOT NULL REFERENCES matches(match_id),
    slot INTEGER NOT NULL CHECK (slot IN (1, 2)),
    name TEXT,
    UNIQUE (match_id, slot)
) STRICT;
CREATE TABLE clips (
    clip_id INTEGER PRIMARY KEY,
    match_id TEXT NOT NULL REFERENCES matches(match_id),
    source_sha256 TEXT NOT NULL UNIQUE CHECK (length(source_sha256) = 64),
    source_path TEXT NOT NULL,
    source_fps REAL NOT NULL CHECK (source_fps > 0),
    source_width INTEGER NOT NULL CHECK (source_width > 0),
    source_height INTEGER NOT NULL CHECK (source_height > 0)
) STRICT;
CREATE TABLE detection_runs (
    run_id TEXT PRIMARY KEY,
    clip_id INTEGER NOT NULL REFERENCES clips(clip_id),
    artifact_hashes TEXT NOT NULL CHECK (json_valid(artifact_hashes)),
    metrics_json TEXT NOT NULL CHECK (json_valid(metrics_json)),
    output_width INTEGER NOT NULL CHECK (output_width > 0),
    output_height INTEGER NOT NULL CHECK (output_height > 0),
    sample_stride INTEGER NOT NULL CHECK (sample_stride > 0),
    sampled_fps REAL NOT NULL CHECK (sampled_fps > 0),
    frame_count INTEGER NOT NULL CHECK (frame_count > 0),
    decoded_seconds REAL NOT NULL CHECK (decoded_seconds > 0),
    model_sha256 TEXT NOT NULL CHECK (length(model_sha256) = 64),
    device TEXT NOT NULL CHECK (device IN ('cpu', 'mps'))
) STRICT;
CREATE TABLE frames (
    detection_run_id TEXT NOT NULL REFERENCES detection_runs(run_id),
    frame_index INTEGER NOT NULL CHECK (frame_index >= 0),
    source_frame INTEGER NOT NULL CHECK (source_frame >= 0),
    timestamp_ms REAL NOT NULL CHECK (timestamp_ms >= 0),
    PRIMARY KEY (detection_run_id, frame_index),
    UNIQUE (detection_run_id, source_frame)
) STRICT;
CREATE TABLE detection_classes (
    detection_run_id TEXT NOT NULL REFERENCES detection_runs(run_id),
    class_id INTEGER NOT NULL CHECK (class_id >= 0),
    class_name TEXT NOT NULL,
    PRIMARY KEY (detection_run_id, class_id),
    UNIQUE (detection_run_id, class_name)
) STRICT;
CREATE TABLE detections (
    detection_run_id TEXT NOT NULL,
    detection_row INTEGER NOT NULL CHECK (detection_row > 0),
    frame_index INTEGER NOT NULL,
    class_id INTEGER NOT NULL,
    confidence REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    x1 REAL NOT NULL CHECK (x1 >= 0),
    y1 REAL NOT NULL CHECK (y1 >= 0),
    x2 REAL NOT NULL CHECK (x2 > x1),
    y2 REAL NOT NULL CHECK (y2 > y1),
    PRIMARY KEY (detection_run_id, detection_row),
    UNIQUE (detection_run_id, detection_row, frame_index),
    FOREIGN KEY (detection_run_id, frame_index) REFERENCES frames(detection_run_id, frame_index),
    FOREIGN KEY (detection_run_id, class_id) REFERENCES detection_classes(detection_run_id, class_id)
) STRICT;
CREATE TABLE tracking_runs (
    run_id TEXT PRIMARY KEY,
    detection_run_id TEXT NOT NULL REFERENCES detection_runs(run_id),
    artifact_hashes TEXT NOT NULL CHECK (json_valid(artifact_hashes)),
    metrics_json TEXT NOT NULL CHECK (json_valid(metrics_json)),
    UNIQUE (run_id, detection_run_id)
) STRICT;
CREATE TABLE tracks (
    tracking_run_id TEXT NOT NULL REFERENCES tracking_runs(run_id),
    track_id INTEGER NOT NULL CHECK (track_id > 0),
    retained_by_temporal_filter INTEGER NOT NULL CHECK (retained_by_temporal_filter IN (0, 1)),
    PRIMARY KEY (tracking_run_id, track_id)
) STRICT;
CREATE TABLE track_observations (
    tracking_run_id TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    frame_index INTEGER NOT NULL,
    detection_run_id TEXT NOT NULL,
    detection_row INTEGER NOT NULL,
    x1 REAL NOT NULL,
    y1 REAL NOT NULL,
    x2 REAL NOT NULL CHECK (x2 > x1),
    y2 REAL NOT NULL CHECK (y2 > y1),
    PRIMARY KEY (tracking_run_id, track_id, frame_index),
    UNIQUE (tracking_run_id, detection_row),
    FOREIGN KEY (tracking_run_id, track_id) REFERENCES tracks(tracking_run_id, track_id),
    FOREIGN KEY (tracking_run_id, detection_run_id) REFERENCES tracking_runs(run_id, detection_run_id),
    FOREIGN KEY (detection_run_id, detection_row, frame_index)
        REFERENCES detections(detection_run_id, detection_row, frame_index)
) STRICT;
CREATE TABLE classification_runs (
    run_id TEXT PRIMARY KEY,
    tracking_run_id TEXT NOT NULL REFERENCES tracking_runs(run_id),
    artifact_hashes TEXT NOT NULL CHECK (json_valid(artifact_hashes)),
    metrics_json TEXT NOT NULL CHECK (json_valid(metrics_json)),
    UNIQUE (run_id, tracking_run_id)
) STRICT;
-- A cluster is local to its classification run. An explicitly supplied
-- mapping may associate it with an anonymous match team slot.
CREATE TABLE team_clusters (
    classification_run_id TEXT NOT NULL REFERENCES classification_runs(run_id),
    cluster_label TEXT NOT NULL CHECK (cluster_label IN ('team_1', 'team_2')),
    team_id INTEGER REFERENCES teams(team_id),
    lab_l REAL NOT NULL,
    lab_a REAL NOT NULL,
    lab_b REAL NOT NULL,
    PRIMARY KEY (classification_run_id, cluster_label),
    UNIQUE (classification_run_id, team_id)
) STRICT;
CREATE TRIGGER team_cluster_match_insert BEFORE INSERT ON team_clusters
WHEN NEW.team_id IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM classification_runs c
    JOIN tracking_runs t ON t.run_id = c.tracking_run_id
    JOIN detection_runs d ON d.run_id = t.detection_run_id
    JOIN clips cl ON cl.clip_id = d.clip_id
    JOIN teams tm ON tm.match_id = cl.match_id AND tm.team_id = NEW.team_id
    WHERE c.run_id = NEW.classification_run_id
)
BEGIN SELECT RAISE(ABORT, 'Team cluster must map to a team of its match'); END;
CREATE TRIGGER team_cluster_match_update BEFORE UPDATE OF team_id, classification_run_id ON team_clusters
WHEN NEW.team_id IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM classification_runs c
    JOIN tracking_runs t ON t.run_id = c.tracking_run_id
    JOIN detection_runs d ON d.run_id = t.detection_run_id
    JOIN clips cl ON cl.clip_id = d.clip_id
    JOIN teams tm ON tm.match_id = cl.match_id AND tm.team_id = NEW.team_id
    WHERE c.run_id = NEW.classification_run_id
)
BEGIN SELECT RAISE(ABORT, 'Team cluster must map to a team of its match'); END;
CREATE TABLE team_observations (
    classification_run_id TEXT NOT NULL,
    tracking_run_id TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    frame_index INTEGER NOT NULL,
    crop_status TEXT NOT NULL,
    coverage REAL CHECK (coverage BETWEEN 0 AND 1),
    overlap_fraction REAL CHECK (overlap_fraction BETWEEN 0 AND 1),
    role_overlap INTEGER NOT NULL CHECK (role_overlap IN (0, 1)),
    edge_box INTEGER NOT NULL CHECK (edge_box IN (0, 1)),
    fit_sample INTEGER NOT NULL CHECK (fit_sample IN (0, 1)),
    lab_l REAL, lab_a REAL, lab_b REAL,
    nearest_team TEXT,
    nearest_distance REAL CHECK (nearest_distance >= 0),
    distance_margin REAL CHECK (distance_margin BETWEEN 0 AND 1),
    raw_team TEXT,
    raw_status TEXT NOT NULL,
    possible_role TEXT CHECK (possible_role IN ('goalkeeper', 'referee')),
    votes_team_1 INTEGER NOT NULL CHECK (votes_team_1 >= 0),
    votes_team_2 INTEGER NOT NULL CHECK (votes_team_2 >= 0),
    cumulative_majority TEXT,
    majority_fraction REAL CHECK (majority_fraction BETWEEN 0 AND 1),
    aggregated_team TEXT,
    aggregate_status TEXT NOT NULL,
    prior_majority_conflict INTEGER NOT NULL CHECK (prior_majority_conflict IN (0, 1)),
    mixed_team_votes INTEGER NOT NULL CHECK (mixed_team_votes IN (0, 1)),
    uncertain INTEGER NOT NULL CHECK (uncertain IN (0, 1)),
    PRIMARY KEY (classification_run_id, track_id, frame_index),
    FOREIGN KEY (classification_run_id, tracking_run_id) REFERENCES classification_runs(run_id, tracking_run_id),
    FOREIGN KEY (tracking_run_id, track_id, frame_index) REFERENCES track_observations(tracking_run_id, track_id, frame_index),
    FOREIGN KEY (classification_run_id, nearest_team) REFERENCES team_clusters(classification_run_id, cluster_label),
    FOREIGN KEY (classification_run_id, raw_team) REFERENCES team_clusters(classification_run_id, cluster_label),
    FOREIGN KEY (classification_run_id, cumulative_majority) REFERENCES team_clusters(classification_run_id, cluster_label),
    FOREIGN KEY (classification_run_id, aggregated_team) REFERENCES team_clusters(classification_run_id, cluster_label)
) STRICT;
CREATE TABLE mapping_runs (
    run_id TEXT PRIMARY KEY,
    classification_run_id TEXT NOT NULL REFERENCES classification_runs(run_id),
    artifact_hashes TEXT NOT NULL CHECK (json_valid(artifact_hashes)),
    metrics_json TEXT NOT NULL CHECK (json_valid(metrics_json)),
    calibration_config_json TEXT NOT NULL CHECK (json_valid(calibration_config_json)),
    pitch_length_m REAL NOT NULL CHECK (pitch_length_m > 0),
    pitch_width_m REAL NOT NULL CHECK (pitch_width_m > 0),
    dimensions_verified INTEGER NOT NULL CHECK (dimensions_verified IN (0, 1)),
    coordinate_convention TEXT NOT NULL,
    UNIQUE (run_id, classification_run_id)
) STRICT;
CREATE TABLE calibration_frames (
    mapping_run_id TEXT NOT NULL REFERENCES mapping_runs(run_id),
    frame_index INTEGER NOT NULL CHECK (frame_index >= 0),
    status TEXT NOT NULL CHECK (status IN ('manual_reference','automatic_reference','propagated_estimate','unavailable_calibration','unavailable_motion','failed_nearby_field_check')),
    confidence_band TEXT CHECK (confidence_band IN ('moderate','low','unavailable')),
    rejection_reason TEXT,
    anchor_distance_frames INTEGER NOT NULL CHECK (anchor_distance_frames >= 0),
    nearest_check_frame INTEGER,
    center_x_px REAL, center_y_px REAL,
    matches INTEGER CHECK (matches >= 0),
    inliers INTEGER CHECK (inliers BETWEEN 0 AND matches),
    inlier_ratio REAL CHECK (inlier_ratio BETWEEN 0 AND 1),
    median_residual_px REAL CHECK (median_residual_px >= 0),
    median_motion_px REAL CHECK (median_motion_px >= 0),
    local_scale REAL CHECK (local_scale > 0),
    accepted INTEGER CHECK (accepted IN (0, 1)),
    homography_json TEXT CHECK (json_valid(homography_json)),
    PRIMARY KEY (mapping_run_id, frame_index),
    CHECK ((status IN ('unavailable_motion','unavailable_calibration')) = (homography_json IS NULL))
) STRICT;
CREATE TABLE positions (
    mapping_run_id TEXT NOT NULL,
    classification_run_id TEXT NOT NULL,
    track_id INTEGER NOT NULL,
    frame_index INTEGER NOT NULL,
    refined_role TEXT NOT NULL CHECK (refined_role IN ('player','goalkeeper','goalkeeper_candidate','referee','referee_candidate','uncertain_role')),
    role_reason TEXT NOT NULL,
    role_uncertain INTEGER NOT NULL CHECK (role_uncertain IN (0, 1)),
    refined_raw_team TEXT,
    refined_team TEXT,
    refined_votes_team_1 INTEGER NOT NULL CHECK (refined_votes_team_1 >= 0),
    refined_votes_team_2 INTEGER NOT NULL CHECK (refined_votes_team_2 >= 0),
    team_uncertain INTEGER NOT NULL CHECK (team_uncertain IN (0, 1)),
    pixel_x REAL NOT NULL, pixel_y REAL NOT NULL,
    source_pixel_x REAL NOT NULL, source_pixel_y REAL NOT NULL,
    pitch_x_m REAL, pitch_y_m REAL,
    out_of_bounds INTEGER CHECK (out_of_bounds IN (0, 1)),
    extrapolated_beyond_2x_circle INTEGER CHECK (extrapolated_beyond_2x_circle IN (0, 1)),
    clipped_foot_or_side INTEGER NOT NULL CHECK (clipped_foot_or_side IN (0, 1)),
    position_reliability TEXT NOT NULL CHECK (position_reliability IN ('local_estimate','extrapolated_estimate','clipped_bbox','outside_assumed_pitch','unavailable','unreliable_calibration')),
    PRIMARY KEY (mapping_run_id, track_id, frame_index),
    FOREIGN KEY (mapping_run_id, classification_run_id) REFERENCES mapping_runs(run_id, classification_run_id),
    FOREIGN KEY (classification_run_id, track_id, frame_index) REFERENCES team_observations(classification_run_id, track_id, frame_index),
    FOREIGN KEY (mapping_run_id, frame_index) REFERENCES calibration_frames(mapping_run_id, frame_index),
    FOREIGN KEY (classification_run_id, refined_raw_team) REFERENCES team_clusters(classification_run_id, cluster_label),
    FOREIGN KEY (classification_run_id, refined_team) REFERENCES team_clusters(classification_run_id, cluster_label),
    CHECK ((pitch_x_m IS NULL) = (pitch_y_m IS NULL)),
    CHECK ((pitch_x_m IS NULL) = (out_of_bounds IS NULL)),
    CHECK ((pitch_x_m IS NULL) = (extrapolated_beyond_2x_circle IS NULL)),
    CHECK (refined_role = 'player' OR (refined_team IS NULL AND refined_raw_team IS NULL))
) STRICT;
CREATE INDEX clips_match_idx ON clips(match_id);
CREATE INDEX detection_runs_clip_idx ON detection_runs(clip_id);
CREATE INDEX frames_time_idx ON frames(detection_run_id, timestamp_ms);
CREATE INDEX detections_frame_idx ON detections(detection_run_id, frame_index);
CREATE INDEX detections_class_idx ON detections(detection_run_id, class_id);
CREATE INDEX tracking_runs_parent_idx ON tracking_runs(detection_run_id);
CREATE INDEX track_observations_frame_idx ON track_observations(tracking_run_id, frame_index);
CREATE INDEX classification_runs_parent_idx ON classification_runs(tracking_run_id);
CREATE INDEX team_observations_frame_idx ON team_observations(classification_run_id, frame_index);
CREATE INDEX mapping_runs_parent_idx ON mapping_runs(classification_run_id);
CREATE INDEX positions_frame_idx ON positions(mapping_run_id, frame_index);
CREATE INDEX positions_quality_idx ON positions(mapping_run_id, position_reliability);

CREATE VIEW processing_runs AS
SELECT run_id, 'detection' AS stage, NULL AS parent_run_id, artifact_hashes, metrics_json FROM detection_runs
UNION ALL SELECT run_id, 'tracking', detection_run_id, artifact_hashes, metrics_json FROM tracking_runs
UNION ALL SELECT run_id, 'classification', tracking_run_id, artifact_hashes, metrics_json FROM classification_runs
UNION ALL SELECT run_id, 'mapping', classification_run_id, artifact_hashes, metrics_json FROM mapping_runs;

CREATE VIEW detection_details AS
SELECT cl.match_id, d.*, f.source_frame, f.timestamp_ms, dc.class_name,
       d.x1 * cl.source_width / dr.output_width AS source_x1,
       d.y1 * cl.source_height / dr.output_height AS source_y1,
       d.x2 * cl.source_width / dr.output_width AS source_x2,
       d.y2 * cl.source_height / dr.output_height AS source_y2
FROM detections d
JOIN frames f USING (detection_run_id, frame_index)
JOIN detection_classes dc USING (detection_run_id, class_id)
JOIN detection_runs dr ON dr.run_id = d.detection_run_id
JOIN clips cl ON cl.clip_id = dr.clip_id;

CREATE VIEW tracking_details AS
SELECT d.match_id, o.tracking_run_id, o.track_id, o.frame_index,
       d.source_frame, d.timestamp_ms, o.detection_run_id, o.detection_row,
       d.class_id, d.class_name, d.confidence,
       o.x1, o.y1, o.x2, o.y2,
       d.x1 AS det_x1, d.y1 AS det_y1, d.x2 AS det_x2, d.y2 AS det_y2,
       t.retained_by_temporal_filter
FROM track_observations o
JOIN tracks t USING (tracking_run_id, track_id)
JOIN detection_details d USING (detection_run_id, detection_row, frame_index);
PRAGMA user_version = 2;
