"""Synthetic keeper checks, with no video, tracker or annotation files."""
import unittest

import numpy as np

from evaluate_keepers import metrics
from keeper_context import assign, conflicting_role, infer_ends
from team_shape import analyze


def person(i, track="a", x=100, team="team_2", cue="goalkeeper", role="player"):
    return {"frame": i, "track_id": track, "detection_row": f"{track}-{i}", "class": role,
            "xy": np.array([x, 200]), "color_role": cue, "role_lab_l_scaled": "20",
            "role_lab_a": "-18", "role_lab_b": "18", "confidence": ".9",
            "det_y1": 340, "det_y2": 400, "det_x1": 2*x-10, "det_x2": 2*x+10,
            "baseline_raw_team": team, "baseline_aggregated_team": team,
            "aggregated_team": team, "raw_team": team, "uncertain": "False",
            "possible_role": "", "edge_box": "False", "role_overlap": "False"}


LEFT = dict(side="left", x=100, y=200, width=60)
PERIOD = dict(start=0, end_exclusive=60, mapping={"left": "team_1", "right": "team_2"})


def seed(frames, goals, start=0, track="a"):
    for i in range(start, start+10):
        frames.setdefault(i, []).append(person(i, track, role="goalkeeper" if i == start else "player"))
        goals[i] = LEFT


class KeeperTests(unittest.TestCase):
    def test_defending_consensus_requires_both_ends_and_no_sustained_reversal(self):
        frames = {i: [person(i, str(x), x, "team_1" if x < 500 else "team_2", "")
                      for x in (100, 200, 300, 600, 700, 800)] for i in range(120)}
        goals = {i: LEFT if i % 2 else dict(LEFT, side="right", x=850) for i in frames}
        self.assertEqual(infer_ends(frames, goals, 0, 120, 1)["mapping"], PERIOD["mapping"])
        self.assertEqual(infer_ends(frames, {i: LEFT for i in frames}, 0, 120, 1)
                         ["mapping"]["left"], "unknown")
        for i in range(90, 120):
            for p in frames[i]:
                p["xy"][0] = 900 - p["xy"][0]
        ends = infer_ends(frames, goals, 0, 120, 1)
        self.assertTrue(ends["reversal"])
        self.assertEqual(ends["mapping"]["right"], "unknown")

    def test_role_survives_unknown_team_and_masks_outfield_votes(self):
        frames, goals = {}, {}
        seed(frames, goals)
        decisions, _ = assign(frames, goals, dict(PERIOD, mapping={"left": "unknown"}), 10)
        counts, teams, people = analyze(frames[4], decisions=decisions)
        self.assertEqual((counts["goalkeepers"], counts["player_rows"], counts["keeper_unknown"]), (1,0,1))
        self.assertEqual(people[0]["final_role"], "goalkeeper")
        self.assertEqual(people[0]["aggregated_team"], "unknown")
        self.assertEqual(people[0]["baseline_aggregated_team"], "team_2")
        self.assertEqual(teams["team_2"]["n"], 0)

    def test_repeated_kit_requires_depth_and_two_seed_tracks(self):
        frames, goals = {}, {}
        seed(frames, goals)
        for i in range(40, 60):
            frames[i] = [person(i, "c")] + [person(i, str(x), x, cue="") for x in (200,300,500,700)]
        self.assertNotIn("c-45", assign(frames, goals, PERIOD, 10)[0])
        seed(frames, goals, 20, "b")
        decision = assign(frames, goals, PERIOD, 10)[0]["c-45"]
        self.assertEqual((decision["team"], decision["confidence"]), ("team_1", "low"))
        for i in range(40, 60):
            frames[i][0]["xy"][0] = 400
        self.assertNotIn("c-45", assign(frames, goals, PERIOD, 10)[0])

    def test_competing_candidates_cannot_claim_same_end(self):
        frames, goals = {}, {}
        seed(frames, goals)
        seed(frames, goals, track="b")
        decisions, _ = assign(frames, goals, PERIOD, 10)
        self.assertEqual({d["team"] for d in decisions.values()}, {"unknown"})
        self.assertNotIn("a-1", decisions)

    def test_short_glimpse_needs_close_support_and_does_not_chain(self):
        frames, goals = {}, {}
        seed(frames, goals)
        for i, x in [(11, 115), (13, 125), (12, 400)]:
            frames[i] = [person(i, str(i), x)]
        decisions, _ = assign(frames, goals, PERIOD, 10)
        self.assertEqual(decisions["11-11"]["team"], "team_1")
        self.assertNotIn("13-13", decisions)
        self.assertNotIn("12-12", decisions)

    def test_detector_conflict_requires_consistent_history(self):
        g = [person(i, cue="", role="goalkeeper" if i == 0 else "player") for i in range(10)]
        d = conflicting_role(g[0], g, 10)
        self.assertEqual(d["role"], "player")
        counts, _, people = analyze(g[:1], decisions={"a-0": d})
        self.assertEqual((counts["goalkeepers"], counts["assigned"], counts["shape_used"]), (0,1,0))
        self.assertEqual(people[0]["class"], "goalkeeper")
        g[1]["color_role"] = "goalkeeper"
        self.assertIsNone(conflicting_role(g[0], g, 10))
        for p in g[1:]:
            p.update(color_role="referee", **{"class": "referee"})
        self.assertEqual(conflicting_role(g[0], g, 10)["role"], "referee")

    def test_joint_score_excludes_unknown_and_counts_wrong_roles(self):
        report = dict(role={}, team={"aggregated_team": {}}, matches=[
            dict(reference_category=t, predicted_role=r, aggregated_team="team_1") for t, r in
            [("team_1_goalkeeper","player"), ("unknown","goalkeeper"), ("team_2_player","goalkeeper")]])
        result = metrics(report)["keepers"]
        self.assertEqual((result["team_correct"], result["role_and_team_correct"]), (1,0))
        self.assertEqual((result["fp"], result["fn"]), (1,1))
