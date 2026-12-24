"""Regression coverage for cumulative votes using fixed, already-fit centroids."""

import unittest

import numpy as np

from classify_teams import FEATURE_SCALE, predict_and_vote


class TeamVotingTests(unittest.TestCase):
    def row(self, feature, role="player"):
        return {"track_id": "7", "class": role, "feature": np.array(feature, np.float32),
                "crop_status": "ok", "role_overlap": False}

    def test_future_observations_do_not_change_previous_votes(self):
        a, b = [20, 0, 0], [25, 30, 30]
        centers = np.array([a, b], np.float32) * FEATURE_SCALE
        prefix = [self.row(a), self.row(a)]
        all_rows = [self.row(a), self.row(a), self.row(b), self.row(b)]
        predict_and_vote(prefix, centers, [20, 20], {})
        predict_and_vote(all_rows, centers, [20, 20], {})
        for field in ("raw_team", "votes_team_1", "votes_team_2", "aggregated_team", "uncertain"):
            self.assertEqual([r[field] for r in prefix], [r[field] for r in all_rows[:2]])
        self.assertEqual(all_rows[1]["aggregated_team"], "team_1")
        self.assertEqual(all_rows[2]["aggregated_team"], "unknown")
        self.assertTrue(all_rows[2]["prior_majority_conflict"])
        self.assertTrue(all_rows[3]["mixed_team_votes"])

    def test_role_exclusion_and_role_like_outlier(self):
        a, b, special = [20, 0, 0], [25, 30, 30], [43, 53, 21]
        centers = np.array([a, b], np.float32) * FEATURE_SCALE
        rows = [self.row(a), self.row(a), self.row(b, "referee"), self.row(special)]
        refs = {"goalkeeper": np.array(special, np.float32) * FEATURE_SCALE}
        predict_and_vote(rows, centers, [20, 20], refs)
        self.assertEqual(rows[2]["raw_status"], "detector_role_excluded")
        self.assertEqual(rows[3]["raw_status"], "possible_special_role")
        self.assertEqual(rows[3]["votes_team_1"], 2)
        self.assertEqual(rows[3]["votes_team_2"], 0)
        self.assertEqual(rows[3]["aggregated_team"], "unknown")


if __name__ == "__main__":
    unittest.main()
