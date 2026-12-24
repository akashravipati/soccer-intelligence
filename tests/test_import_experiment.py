"""Small synthetic SQLite import and integrity tests, with no local media required."""

import csv
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest

from import_experiment import connect, counts, import_experiment


class DatabaseImportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.cache = root / "detection"
        self.cache.mkdir()
        self.db = connect(root / "test.sqlite")
        self.addCleanup(self.db.close)
        self.args = SimpleNamespace(match_key="test-match", phase1_dir=self.cache, phase2_dir=None,
                                    phase3a_dir=None, phase3b_dir=None, calibration=None, team_slots={})
        self.metrics = {
            "source": str(root / "not-local.mp4"), "source_sha256": "a" * 64,
            "model": str(root / "not-local.pt"), "model_sha256": "b" * 64,
            "source_size": [200, 100], "output_size": [100, 50],
            "processed_frames": 2, "verified_output_frames": 2, "sample_stride": 3,
            "imgsz": 1280, "source_fps": 30., "output_fps": 10.,
            "source_seconds_decoded": .2, "output_seconds": .2,
            "prediction_seconds_including_first_frame": .1, "processing_seconds": .3,
            "confidence_threshold": .25, "nms_iou_threshold": .7,
            "timestamp_method": "source frame index divided by reported FPS",
            "device_actual": "mps", "device_requested": "mps",
            "classes": {"2": "player"},
            "detections_per_class": {"player": {"count": 1}},
        }
        self.write_metrics()
        with (self.cache / "detections.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["output_frame", "source_frame", "timestamp_ms", "class_id", "class",
                             "confidence", "x1", "y1", "x2", "y2"])
            writer.writerow([0, 0, 0., 2, "player", .8, 10, 12, 20, 30])

    def write_metrics(self):
        (self.cache / "metrics.json").write_text(json.dumps(self.metrics))

    def test_repeat_and_new_run_share_clip(self):
        first = import_experiment(self.db, self.args)
        self.assertEqual(first["inserted"]["detections"], 1)
        self.assertEqual(first["inserted"]["frames"], 2)
        repeat = import_experiment(self.db, self.args)
        self.assertEqual(first["run_ids"], repeat["run_ids"])
        self.assertTrue(all(n == 0 for n in repeat["inserted"].values()))
        self.metrics["processing_seconds"] = .4
        self.write_metrics()
        later = import_experiment(self.db, self.args)
        self.assertNotEqual(first["run_ids"], later["run_ids"])
        self.assertEqual(later["row_counts"]["clips"], 1)
        self.assertEqual(later["row_counts"]["detection_runs"], 2)
        self.assertEqual(later["row_counts"]["detections"], 2)

    def test_invalid_import_rolls_back_every_stage(self):
        import_experiment(self.db, self.args)
        before = counts(self.db)
        self.metrics["source_sha256"] = "c" * 64
        self.metrics["detections_per_class"]["player"]["count"] = 2
        self.args.match_key = "other-match"
        self.write_metrics()
        with self.assertRaisesRegex(ValueError, "class counts"):
            import_experiment(self.db, self.args)
        self.assertEqual(before, counts(self.db))
        self.assertFalse(self.db.in_transaction)

    def test_track_scope_and_cross_run_constraints(self):
        first = import_experiment(self.db, self.args)["run_ids"]["detection"]
        self.metrics["processing_seconds"] = .4
        self.write_metrics()
        second = import_experiment(self.db, self.args)["run_ids"]["detection"]
        for i, detection in enumerate((first, second)):
            run = f"tracker-{i}"
            self.db.execute("INSERT INTO tracking_runs VALUES (?, ?, '{}', '{}')", (run, detection))
            self.db.execute("INSERT INTO tracks VALUES (?, 1, 0)", (run,))
        self.assertEqual(self.db.execute("SELECT COUNT(*) FROM tracks WHERE track_id=1").fetchone()[0], 2)
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("INSERT INTO tracks VALUES ('tracker-0', 1, 0)")
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("INSERT INTO track_observations VALUES ('tracker-0',1,0,?,1,10,12,20,30)", (second,))
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("UPDATE detections SET confidence=1.1")
        with self.assertRaises(sqlite3.IntegrityError):
            self.db.execute("INSERT INTO tracks VALUES ('nonexistent', 1, 0)")
        self.db.rollback()

    def test_source_cannot_silently_change_match(self):
        import_experiment(self.db, self.args)
        self.args.match_key = "wrong-match"
        with self.assertRaisesRegex(ValueError, "different match"):
            import_experiment(self.db, self.args)
        self.assertEqual(counts(self.db)["matches"], 1)
