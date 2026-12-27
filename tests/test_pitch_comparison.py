"""CPU-only checks for Roboflow geometry, measurement and frozen pilot comparison."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from compare_pitch import process, render_input, validate_baseline
from map_pitch import project
from pitch_checks import check_markings, comparison, distances, load, read
from pitch_pilot import FRAMES, SIZE, START, flow_cache, inputs
from rf_pitch_geometry import VERTICES, estimate, fit, select_points
from rf_pitch_model import SIDE, decode, inspect_archive, validate_architecture


PLANE = np.array([[16., 1., 960.], [0., 10., 537.], [0., -.001, 1.]])


def raw(plane=PLANE):
    points = project(VERTICES, plane)
    square = np.column_stack((points*SIDE/SIZE, np.full(32, .95)))
    return dict(poses=decode([.8], square[None]), prediction_s=0., forward_s=0.,
                mps_driver_bytes=0, architecture={"type": "mock"})


class ComparisonTests(unittest.TestCase):
    def test_vertices(self):
        self.assertEqual(VERTICES.shape, (32, 2))
        np.testing.assert_allclose(VERTICES[[0, 9, 14, 15, 20, 29, 30, 31]],
                                   [[-52.5,-34], [-36,-20.16], [0,-9.15], [0,9.15],
                                    [36,20.16], [52.5,34], [-9.15,0], [9.15,0]])
        np.testing.assert_allclose(VERTICES[:13], -VERTICES[29:16:-1])

    def test_scores_and_scaling(self):
        poses = np.zeros((2, 32, 3))
        poses[0, 3] = [500, 240, .4]
        poses[1, 0] = [160, 320, .8]
        poses[1, 1] = [0, 100, .9]
        poses[1, 2] = [50, 80, .5]
        result = decode([.6, .9], poses)
        self.assertEqual(result[1]["points"]["4"]["p"], .4)
        selected = select_points({"poses": result})
        self.assertEqual(selected, {"1": {"x": 480., "y": 537., "p": .8}})
        self.assertEqual(len(result[0]["points"]), 32)
        self.assertEqual(decode([], np.empty((0, 32, 3))), [])
        data = raw()
        p = render_input(data)["points"]["1"]
        np.testing.assert_allclose([p["x"]*2, p["y"]*1074/540], project([VERTICES[0]], PLANE)[0])

    def test_invalid_architecture_and_archive(self):
        model = SimpleNamespace(task="detect", model=SimpleNamespace(model=[object()]))
        with self.assertRaisesRegex(ValueError, "YOLOv8"):
            validate_architecture(model)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"file.pt"
            with ZipFile(path, "w") as z:
                z.writestr("a/data.pkl", pickle.dumps(["DetectionModel", "kpt_shape"]))
                z.writestr("a/data/1", b"weights")
            with self.assertRaisesRegex(ValueError, "pose metadata"):
                inspect_archive(path)
            with ZipFile(path, "w") as z:
                z.writestr("a/data.pkl", pickle.dumps(["PoseModel", "kpt_shape"]))
                z.writestr("a/data/1", b"weights")
            self.assertEqual(len(inspect_archive(path)["sha256"]), 64)

    def test_invalid_output(self):
        with self.assertRaises(ValueError):
            decode([.7], np.zeros((1, 31, 3)))
        with self.assertRaises(ValueError):
            decode([.7], np.full((1, 32, 3), np.nan))
        self.assertEqual(estimate({"poses": []}, None)["stats"]["reason"], "no_pitch")

    def test_robust_direction_and_outlier(self):
        pts = select_points(raw())
        pts["7"]["x"] += 430
        h, stats = fit(pts)
        self.assertEqual(stats["inlier_points"], 31)
        xy = np.array([[200, 260], [1000, 530], [1440, 875]])
        np.testing.assert_allclose(project(project(xy, h), PLANE), xy, atol=1e-3)

    def test_weak_or_reflected_geometry(self):
        pts = select_points(raw())
        for ids in ([15,16,31,32], [1,2,3,4,5], [1,2,3,4,15]):
            self.assertIsNone(fit({str(i): pts[str(i)] for i in ids})[0])
        self.assertIsNone(fit(select_points(raw(PLANE @ np.diag([-1., 1., 1.]))))[0])
        for p in pts.values():
            p["x"] = 200
        self.assertIsNone(fit(pts)[0])

    def test_named_markings(self):
        np.testing.assert_allclose(distances(np.array([[2., 1.], [7., 4.]]),
                                             np.array([[0., 0.], [4., 0.]])), [1, 5])
        labels = {"halfway": [[480, 110]], "near_cross": [[480, 164.25]]}
        h = np.linalg.inv([[10,0,960], [0,10,537], [0,0,1]])
        measured = check_markings(h, labels)
        self.assertLess(measured["near_cross"]["px"][0], .001)
        self.assertLess(measured["halfway"]["px"][0], .001)

    @unittest.skipUnless(os.getenv("PITCH_LOCAL_TEST") == "1", "requires private pilot artifacts")
    def test_frozen_comparison_roundtrip(self):
        validate_baseline()
        meta, groups, boxes = inputs()
        motion = flow_cache(meta, boxes)
        image = np.zeros((*SIZE[::-1], 3), np.uint8)
        def get(i, frame):
            result = raw()
            if (i-START) % 3 == 0:
                result["poses"] = []
            return result
        with TemporaryDirectory(dir="outputs") as tmp, redirect_stdout(io.StringIO()):
            model = SimpleNamespace(base=Path(tmp)/"cache", get=get, manifest={}, versions={})
            def run():
                return process(model, meta, groups, boxes, motion, ((i, image) for i in FRAMES), None)
            with patch("compare_pitch.paint_map", return_value=(image[:, :, 0], image[:, :, 0]+1)):
                report, provenance, _ = run()
            folder = Path(tmp)/"B"
            metrics = report.export(folder, provenance)
            self.assertEqual(metrics["mapped_observations"] + metrics["position_reliability_counts"]["unavailable"], 3829)
            self.assertEqual(metrics["valid_frames"], 186)
            with patch("compare_pitch.paint_map", side_effect=AssertionError("cache miss")):
                replay, _, _ = run()
            self.assertEqual(replay.frames, report.frames)
            self.assertEqual(len(load(folder)), len(FRAMES))
            self.assertEqual(read(folder/"calibration.json")["upstream"], "roboflow/sports/examples/soccer")
            results = comparison(folder)
            self.assertEqual(results["PnLCalib"]["accepted"], 94)
            self.assertGreater(results["Roboflow"]["both_accepted"]["frames"], 0)
