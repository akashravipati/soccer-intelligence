"""Regression tests for the detection cache contract, without PyTorch or footage."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from detect_clip import sha256
from track_clip import load_phase1


class DetectionCacheTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.run = Path(self.temporary.name)
        # The loader checks the hashes; video decoding is tested separately.
        source = self.run / "source.mp4"
        model = self.run / "model.pt"
        source.write_bytes(b"source fixture")
        model.write_bytes(b"model fixture")
        self.metrics = {
            "source": str(source),
            "model": str(model),
            "source_sha256": sha256(source),
            "model_sha256": sha256(model),
            "device_requested": "cpu",
            "device_actual": "cpu",
            "mps_tensor_test_passed": None,
            "precision": "fp32",
            "imgsz": 640,
            "confidence_threshold": 0.4,
            "nms_iou_threshold": 0.6,
            "source_size": [1280, 720],
            "output_size": [1280, 720],
            "source_fps": 25,
            "sample_stride": 2,
            "source_seconds_decoded": 5 / 25,
            "output_fps": 12.5,
            "processed_frames": 3,
            "verified_output_frames": 3,
            "output_seconds": 3 / 12.5,
            "timestamp_method": "source frame index divided by reported FPS",
            "prediction_seconds_including_first_frame": 0.2,
            "processing_seconds": 0.3,
            "classes": {"0": "ball", "2": "player"},
            "detections_per_class": {"ball": {"count": 1}, "player": {"count": 1}},
        }
        self.fields = ("output_frame", "source_frame", "timestamp_ms", "class_id",
                       "class", "confidence", "x1", "y1", "x2", "y2")
        self.rows = [
            [0, 0, 0, 2, "player", 0.8, 10, 20, 40, 70],
            [2, 4, 160, 0, "ball", 0.5, 100, 100, 108, 108],
        ]

    def write_cache(self):
        (self.run / "metrics.json").write_text(json.dumps(self.metrics))
        with (self.run / "detections.csv").open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(self.fields)
            writer.writerows(self.rows)

    def test_different_clip_settings_and_empty_sampled_frames(self):
        self.write_cache()
        metrics, by_frame, counts = load_phase1(self.run)
        self.assertEqual(metrics["processed_frames"], 3)
        self.assertEqual([len(frame) for frame in by_frame], [1, 0, 0])
        self.assertEqual(counts, {"player": 1, "ball": 1})

    def test_valid_empty_detection_cache(self):
        self.rows = []
        self.metrics["detections_per_class"] = {"player": {"count": 0}, "ball": {"count": 0}}
        self.write_cache()
        _, by_frame, counts = load_phase1(self.run)
        self.assertEqual(by_frame, [[], [], []])
        self.assertFalse(counts)

    def test_inconsistent_metadata_rejected(self):
        invalid = {
            "verified_output_frames": 2,
            "sample_stride": 3,
            "source_seconds_decoded": 0.4,
            "output_fps": 10,
            "output_seconds": 0.2,
            "source_size": [0, 720],
            "source_sha256": "wrong hash",
            "model_sha256": "wrong hash",
        }
        original = self.metrics.copy()
        for key, value in invalid.items():
            with self.subTest(key=key):
                self.metrics = dict(original, **{key: value})
                self.write_cache()
                with self.assertRaises(ValueError):
                    load_phase1(self.run)

    def test_invalid_detection_rows_rejected(self):
        original = self.rows[0].copy()
        for column, value in ((0, 3), (1, 1), (2, 1), (3, 99),
                              (5, 0.1), (8, 1300)):
            with self.subTest(column=column):
                self.rows[0] = original.copy()
                self.rows[0][column] = value
                self.write_cache()
                with self.assertRaises(ValueError):
                    load_phase1(self.run)

    def test_inconsistent_class_counts_rejected(self):
        self.metrics["detections_per_class"]["player"]["count"] = 2
        self.write_cache()
        with self.assertRaisesRegex(ValueError, "class counts"):
            load_phase1(self.run)


if __name__ == "__main__":
    unittest.main()
