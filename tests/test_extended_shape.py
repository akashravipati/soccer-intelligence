"""Temporal aggregation uses sample times, pooled counts and metric-specific support."""
import unittest

from extended_shape import GLOBAL, SPATIAL, TEAMS, calculate, rolling, summarize


def counts(i, n, assigned, uncertain):
    row = dict.fromkeys(GLOBAL, 0)
    row.update(timestamp_ms=i*500, player_rows=n, assigned=assigned, uncertain_assigned=uncertain)
    return row


def team(n):
    row = dict.fromkeys(SPATIAL)
    row.update(assigned=n, n=n, uncertain_assigned=0, keepers=0, center_x=.25 if n else None)
    return row


class ExtendedShapeTests(unittest.TestCase):
    def test_left_open_window_includes_current_and_excludes_exactly_five_seconds_ago(self):
        frames = [counts(i, 3, 1, 0) for i in range(11)]
        frames[0] = counts(0, 9, 9, 2)
        windows = rolling(frames, {t:[team(1)]*11 for t in TEAMS}, 2)
        self.assertTrue(windows[9]["partial"])
        self.assertFalse(windows[10]["partial"])
        self.assertEqual(windows[10]["first_frame"], 1)
        self.assertEqual(windows[10]["assigned_total"], 10)
        self.assertEqual(windows[9]["assigned_total"], 18)

    def test_rates_pool_observations_and_skip_missing_geometry(self):
        frames = [counts(0,1,1,0), counts(1,9,3,2)]
        w = rolling(frames, {t:[team(0),team(2)] for t in TEAMS}, 11.158771)[-1]
        self.assertEqual(w["classification_coverage"], .4)
        self.assertEqual(w["uncertainty_rate"], .5)
        self.assertEqual(w["team_1_center_x_mean"], .25)
        self.assertEqual(w["team_1_center_x_frames"], 1)
        self.assertEqual(w["team_2_n_mean"], 1)
        self.assertIsNone(w["team_2_hull_area_mean"])

    def test_empty_frames_remain_in_timeline(self):
        meta = dict(sample_stride=3, processed_frames=2, output_fps=11.158771)
        frames, players, teams = calculate(meta, {0:[],1:[]}, [2,0], {})
        self.assertEqual(frames[1]["source_frame"], 3)
        self.assertEqual(len(teams["team_1"]), 2)
        self.assertFalse(players)
        self.assertEqual(frames[0]["tracking_yield"], 0)
        self.assertIsNone(frames[1]["tracking_yield"])
        self.assertIsNone(summarize(frames, True)["uncertainty_rate"])
        self.assertIsNone(summarize(frames, True)["classification_coverage"])
