"""No weights or network needed. Local cache round trip is opt-in."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from calibrate_pilot import VIDEO_SIZE, check_video, compare, evaluate
import pnl_model
from import_experiment import connect, import_experiment
from map_pitch import project
from pitch_geometry import (Sparse, alignment, disagreement, homography, paint_map, propagate,
                            reference, valid, visible_lines)
from pitch_pilot import (DETECT, FRAMES, SIZE, START, TEAM, TRACK, cached, check_time, flow_cache,
                         inputs)
from pitch_report import Report, observations, render


def fixture():
    camera = dict(rotation_matrix=np.eye(3).tolist(), position_meters=[0, 0, -50],
                  x_focal_length=1000, y_focal_length=1000, principal_point=[960, 537])
    world = np.array([[-20, -10], [20, -10], [20, 10], [-20, 10], [0, 0]])
    return dict(params=camera, reason="", geometry_s=0., world=world, image=world*20+[960, 537])


def raw():
    return dict(points={"1": dict(x=110, y=120)}, lines={"1": dict(x_1=150, x_2=150, y_1=32, y_2=318)},
                prediction_s=0., forward_s=0., mps_driver_bytes=None)


class PilotTests(unittest.TestCase):
    def setUp(self):
        self.cam = fixture()
        self.h = homography(self.cam["params"])
        self.step = dict(accepted=True, transform=np.eye(3), median_motion_px=0., local_scale=1.)

    def test_projection_and_reprojection(self):
        h, stats = reference(self.cam)
        self.assertLess(stats["reprojection_px"], 1e-6)
        np.testing.assert_allclose(project([[960, 537], [1060, 497]], h), [[0, 0], [5, -2]], atol=1e-8)
        self.cam["image"] += 50
        self.assertEqual(reference(self.cam)[1]["reason"], "reprojection")

    def test_degenerate_and_bad_input(self):
        for h in (np.ones((3, 3)), -self.h, np.eye(3)*np.nan, np.eye(2)):
            self.assertFalse(valid(h))
        self.cam["image"][:, 1] = 537
        self.cam["world"][:, 1] = 0
        self.assertEqual(reference(self.cam)[1]["reason"], "insufficient_spread")
        self.cam["params"]["position_meters"][2] = 2
        self.assertIsNone(reference(self.cam)[0])
        self.assertIsNone(reference(dict(reason="insufficient_points"))[0])

    def test_propagation_direction(self):
        self.step["transform"][0, 2] = 24
        new = propagate(self.h, self.step)
        np.testing.assert_allclose(project([[984, 537]], new), [[0, 0]], atol=1e-7)
        self.assertAlmostEqual(disagreement(new, self.h), 1.2)
        self.assertIsNone(propagate(self.h, dict(self.step, accepted=False)))
        self.assertIsNone(propagate(self.h, dict(self.step, transform=np.zeros((3, 3)))))

    @patch("pitch_geometry.alignment", return_value={})
    def test_sparse_schedule_loss_recovery_and_zoom(self, gate):
        sparse = Sparse()
        def advance(n, step=None, h=self.h):
            return sparse.advance(START+n, step or self.step, None, lambda: (h, {}))
        self.assertEqual(advance(0)[1]["trigger"], "initial")
        for i in range(1, 11):
            self.assertNotIn("trigger", advance(i)[1])
        self.assertEqual(advance(11)[1]["trigger"], "scheduled")
        self.assertIsNone(advance(12, {"accepted": False}, None)[0])
        self.assertIsNone(advance(13)[0])
        self.assertEqual(advance(15)[1]["trigger"], "retry")
        self.assertEqual(advance(16, dict(self.step, local_scale=1.05))[1]["trigger"], "abrupt_motion")
        gate.return_value = {"reason": "paint_disagreement"}
        self.assertEqual(advance(17)[1]["trigger"], "drift_check")

    def test_paint_and_render(self):
        frame = np.full((*SIZE[::-1], 3), (44, 105, 45), np.uint8)
        self.assertIn("reason", alignment(self.h, paint_map(frame, [])))
        for line in visible_lines(self.h):
            cv2.polylines(frame, [line], False, (225, 225, 225), 3)
        h, stats, _ = evaluate(self.cam, paint_map(frame, []))
        self.assertIsNotNone(h)
        self.assertGreater(stats["paint_within_10px"], .95)
        info = dict(timestamp_ms=120000, output_frame=START, status="automatic_reference",
                    reason="", confidence_band="low", anchor_distance_frames=0)
        self.assertEqual(render(frame, "A", [], info, raw(), h).shape, (1074, 2520, 3))

    def test_release_asset_tamper(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/".git").mkdir()
            manifest = {}
            for name in pnl_model.ASSETS:
                (root/name).write_bytes(b"model")
                manifest[name] = dict(size=5, sha256=pnl_model.sha256(root/name))
            pnl_model.save(root/"manifest.json", manifest)
            with patch.object(pnl_model, "ROOT", root), patch.object(pnl_model, "MODELS", root), \
                    patch.object(pnl_model, "command", side_effect=[pnl_model.PIN, ""]*2):
                self.assertEqual(pnl_model.verify(), manifest)
                (root/"SV_lines").write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "Changed asset"):
                    pnl_model.verify()

    def test_cache_and_time(self):
        row = dict(output_frame=START, source_frame=3*START, timestamp_ms=300*START)
        check_time(row, dict(source_fps=10))
        for k in row:
            with self.assertRaises(ValueError):
                check_time({**row, k: row[k]+1}, dict(source_fps=10))
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"item.json"
            cached(path, ["ok"], lambda: [1, 2])
            self.assertEqual(cached(path, ["ok"], self.fail), [1, 2])
            with self.assertRaises(ValueError):
                cached(path, ["changed"], self.fail)
            path.write_text(path.read_text().replace("[1,2]", "[1,3]"))
            with self.assertRaises(ValueError):
                cached(path, ["ok"], self.fail)

    def test_detection_feet_and_missing(self):
        row = dict(output_frame=START, det_x1=930, det_x2=990, det_y2=537, possible_role="",
                   role_overlap="False", aggregate_status="ok", raw_team="team_1", aggregated_team="team_1",
                   uncertain="False", votes_team_1="4", votes_team_2="0", **{"class": "player"})
        def position(h):
            return observations([row], dict(output_size=SIZE, source_size=SIZE), START, h,
                                dict(status="test", confidence_band="low"))[0]
        self.assertAlmostEqual(position(self.h)["pitch_x_m"], 0)
        self.assertIsNone(position(None)["out_of_bounds"])
        self.assertNotIn("pixel_x", row)
        row["det_y2"] = 537
        row["det_x1"] = row["det_x2"] = 2100
        self.assertTrue(position(self.h)["out_of_bounds"])

    @unittest.skipUnless(os.getenv("PITCH_LOCAL_TEST") == "1", "local MP4 codec test")
    def test_video_contract(self):
        with TemporaryDirectory(dir="outputs") as tmp:
            name = Path(tmp)/"codec.mp4"
            fps = 11.158771210496434
            writer = cv2.VideoWriter(str(name), cv2.VideoWriter_fourcc(*"mp4v"), fps, VIDEO_SIZE)
            self.assertTrue(writer.isOpened())
            frame = np.zeros((*VIDEO_SIZE[::-1], 3), np.uint8)
            try:
                for i in FRAMES:
                    cv2.putText(frame, str(i), (30, 55), 0, .8, (250, 240, 245), 1)
                    writer.write(frame)
            finally:
                writer.release()
            check_video(name, fps)

    @unittest.skipUnless(os.getenv("PITCH_LOCAL_TEST") == "1", "requires private pilot caches")
    def test_real_observations_mock_geometry_sqlite(self):
        meta, groups, boxes = inputs()
        motion = flow_cache(meta, boxes)
        reports = {k: Report(k, meta) for k in "AB"}
        mock = SimpleNamespace(get=lambda i, _: (raw(), fixture() if i % 19 else
                               dict(reason="insufficient_points", geometry_s=0.)))
        im = np.zeros((*SIZE[::-1], 3), np.uint8)
        with patch("calibrate_pilot.paint_map", return_value=(im[:, :, 0], im[:, :, 0]+1)), redirect_stdout(io.StringIO()):
            compare(meta, groups, boxes, motion, mock, reports, {}, ((i, im) for i in FRAMES))
        with TemporaryDirectory(dir="outputs") as tmp:
            db = connect(":memory:")
            self.addCleanup(db.close)
            for key, report in reports.items():
                folder = Path(tmp)/key
                result = report.export(folder, {})
                self.assertEqual(result["tracked_observations"], 3829)
                self.assertGreater(result["mapped_observations"], 0)
                self.assertGreater(result["rejected_frames"], 0)
                args = SimpleNamespace(phase1_dir=DETECT, phase2_dir=TRACK, phase3a_dir=TEAM,
                                       phase3b_dir=folder, calibration=folder/"calibration.json",
                                       match_key="extended", team_slots={})
                counts = import_experiment(db, args)
                self.assertEqual(counts["inserted"]["positions"], 3829)
                self.assertEqual(counts["inserted"]["calibration_frames"], 279)
            self.assertFalse(any(import_experiment(db, args)["inserted"].values()))
