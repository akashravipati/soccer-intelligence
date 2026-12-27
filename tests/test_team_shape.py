"""Visible outfield counts, missing values and image-plane geometry."""
import unittest

import numpy as np

from team_shape import analyze, image_feet, shape


def player(x=50, y=50, team="team_1", role="player", **fields):
    return {"class": role, "aggregated_team": team, "det_x1": x-5, "det_x2": x+5,
            "det_y1": y-10, "det_y2": y, "uncertain": "False", "possible_role": "",
            "role_overlap": "False", "edge_box": "False", **fields}


class TeamShapeTests(unittest.TestCase):
    def test_keeper_abstains_without_changing_player_rows_or_shape(self):
        outfield = [player(10, 20), player(90, 20), player(10, 80)]
        keeper = player(90, 80, role="goalkeeper", raw_team="team_2",
                        nearest_team="team_2", cumulative_majority="team_1")
        before, shapes, rows = analyze(outfield, (100, 100))
        after, actual, people = analyze(outfield + [keeper], (100, 100))
        self.assertEqual(actual, shapes)
        self.assertEqual(after, dict(before, goalkeepers=1))
        self.assertEqual(people[:-1], rows)
        for field in ("raw_team", "nearest_team", "cumulative_majority", "aggregated_team"):
            self.assertEqual(people[-1][field], "unknown")
        self.assertEqual(people[-1]["shape_exclusion"], "goalkeeper")
        self.assertEqual(keeper["aggregated_team"], "team_1")

    def test_bottom_center_and_invalid_box(self):
        self.assertEqual(image_feet(player(50, 75), (200,100)), (.25, .75))
        with self.assertRaises(ValueError):
            image_feet(player(199), (200,100))

    def test_counts_roles_and_uncertainty(self):
        rows = [player(), player(60, uncertain="True"), player(team="unknown"),
                player(role="referee"), player(role="goalkeeper"),
                player(team="unknown", possible_role="referee"), player(10, team="team_2")]
        frame, teams, people = analyze(rows, (100, 100))
        self.assertEqual(frame["player_rows"], 5)
        self.assertEqual(frame["classification_coverage"], 3/5)
        self.assertEqual(frame["shape_used"], 2)
        self.assertEqual(frame["uncertain_assigned"], 1)
        self.assertEqual(frame["unknown"], 2)
        self.assertEqual(teams["team_1"]["center_x"], .5)
        self.assertEqual(teams["team_2"]["center_x"], .1)
        self.assertIsNone(people[4]["dx_from_team_center"])
        self.assertNotIn("shape_exclusion", rows[0])

    def test_spread_hull_and_relative_coordinates(self):
        frame, teams, rows = analyze([player(10, 20), player(90, 20), player(10, 80),
                                      player(90, 80)], (100, 100))
        t = teams["team_1"]
        np.testing.assert_allclose([t["center_x"], t["center_y"], t["span_x"], t["span_y"],
                                    t["sd_x"], t["sd_y"], t["hull_area"]], [.5,.5,.8,.6,.4,.3,.48])
        np.testing.assert_allclose([rows[0]["dx_from_team_center"], rows[0]["dy_from_team_center"]],
                                   [-.4, -.3])
        self.assertIsNone(teams["team_2"]["center_x"])
        self.assertEqual(frame["shape_coverage"], 1.)

    def test_unavailable_geometry(self):
        self.assertIsNone(analyze([])[0]["classification_coverage"])
        self.assertIsNone(shape([(0, 1)])["sd_x"])
        for pts in ([], [(0, 0)], [(0, 1), (1, 0)], [(1, 0), (2, 0), (3, 0)]):
            self.assertIsNone(shape(pts)["hull"])
            self.assertIsNone(shape(pts)["hull_area"])
