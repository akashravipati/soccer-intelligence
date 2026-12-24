import unittest

import numpy as np

from stitch_tracklets import (assign_stitches, candidate_evidence, dominant_class, transform_point,
                              unit_mean)


def edge(source, target, cost):
    return {"from_track_id": source, "to_track_id": target, "total_cost": cost,
            "gap_frames": 0,
            "status": "eligible", "decision_reason": "passes_appearance_and_spatial_gates"}


class StitchTrackletsTests(unittest.TestCase):
    def test_transform_applies_gmc_in_frame_order(self):
        warps = {2: np.array([[1., 0., 3.], [0., 1., -2.]]),
                 3: np.array([[1., 0., 4.], [0., 1., 1.]])}
        np.testing.assert_allclose(transform_point([10, 20], 1, 3, warps), [17, 19])

    def test_overlapping_tracklets_are_not_candidates(self):
        a = [{"output_frame": 12, "detection_row": 1, "det_x1": 0, "det_x2": 10,
              "det_y1": 0, "det_y2": 20}]
        b = [{"output_frame": 12, "detection_row": 2, "det_x1": 0, "det_x2": 10,
              "det_y1": 0, "det_y2": 20}]
        result = candidate_evidence(a, b, {1: np.array([1., 0.]), 2: np.array([1., 0.])}, {}, 10, 33)
        self.assertIsNone(result)

    def test_ambiguous_successors_are_rejected(self):
        proposals = [edge(1, 2, .20), edge(1, 3, .23)]
        accepted, mapping, _ = assign_stitches([1, 2, 3], proposals, score_limit=.6, margin_limit=.05)
        self.assertEqual(accepted, [])
        self.assertTrue(all(p["status"] == "rejected_ambiguous" for p in proposals))
        self.assertEqual(mapping, {1: 1, 2: 2, 3: 3})

    def test_chronological_one_to_one_chain_preserves_root(self):
        proposals = [edge(1, 2, .10), edge(2, 3, .10), edge(1, 3, .40)]
        accepted, mapping, lengths = assign_stitches([1, 2, 3], proposals, score_limit=.6, margin_limit=.05)
        self.assertEqual([(p["from_track_id"], p["to_track_id"]) for p in accepted], [(1, 2), (2, 3)])
        self.assertEqual(mapping, {1: 1, 2: 1, 3: 1})
        self.assertEqual(lengths, {1: 3, 2: 3, 3: 3})

    def test_unit_mean_normalizes_appearance_prototype(self):
        value = unit_mean([[2, 0], [1, 1]])
        self.assertAlmostEqual(float(np.linalg.norm(value)), 1.0)

    def test_dominant_role_conflict_is_exposed_for_abstention(self):
        player = [{"class_id": 2}, {"class_id": 2}, {"class_id": 3}]
        referee = [{"class_id": 3}]
        self.assertNotEqual(dominant_class(player), dominant_class(referee))


if __name__ == "__main__":
    unittest.main()
