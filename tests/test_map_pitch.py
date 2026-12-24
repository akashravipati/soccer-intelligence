"""Regression checks for role abstention and perspective geometry."""
import unittest

import numpy as np

from map_pitch import project, reference_homography, refine_roles


class PitchMappingTests(unittest.TestCase):
    def test_recover_projective_circle_geometry(self):
        radius = 9.15
        world_to_image = np.array([[55., 8., 800.], [2., 14., 650.], [0.001, -0.018, 1.]])
        angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        circle = radius * np.column_stack((np.cos(angles), np.sin(angles)))
        far, center, near = project([[0, -radius], [0, 0], [0, radius]], world_to_image)
        config = {
            "circle_trace_px": project(circle, world_to_image).tolist(),
            "halfway_circle_far_px": far.tolist(),
            "halfway_circle_near_px": near.tolist(),
            "center_mark_px": center.tolist(),
            "center_circle_radius_m": radius,
        }
        recovered, _, _ = reference_homography(config)
        points = np.array([[-15., -10.], [0., 0.], [20., 9.]])
        np.testing.assert_allclose(project(project(points, world_to_image), recovered), points, atol=1e-3)

    def test_keeper_observations_clear_and_block_votes(self):
        metrics = {
            "centroids_lab": {"team_1": [20, 0, 0], "team_2": [25, 30, 30]},
            "role_reference_lab": {"goalkeeper": [43, 53, 21]},
        }

        def observation(frame, role="player", suspect="", lab=(25, 30, 30)):
            return {"output_frame": str(frame), "track_id": "7", "class": role,
                    "possible_role": suspect, "raw_team": "team_2", "role_overlap": "False",
                    "lab_l": str(lab[0]), "lab_a": str(lab[1]), "lab_b": str(lab[2]),
                    "uncertain": "False"}

        rows = [observation(0), observation(1), observation(2, "goalkeeper"),
                observation(3, lab=(43, 53, 21)), observation(4),
                observation(30), observation(31)]
        refine_roles(rows, metrics, 10.)
        self.assertEqual(rows[1]["refined_team"], "team_2")
        self.assertEqual(rows[2]["refined_role"], "goalkeeper")
        self.assertEqual(rows[3]["refined_role"], "goalkeeper_candidate")
        self.assertEqual(rows[4]["refined_role"], "uncertain_role")
        for row in rows[2:5]:
            self.assertEqual(row["refined_team"], "unknown")
            self.assertEqual(row["refined_raw_team"], "unknown")
            self.assertEqual(row["refined_votes_team_2"], 0)
        self.assertEqual(rows[5]["refined_team"], "unknown")
        self.assertEqual(rows[6]["refined_team"], "team_2")
