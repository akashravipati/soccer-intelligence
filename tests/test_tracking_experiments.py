"""Regression checks for controlled replays, appearance cache and reference scoring."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from cache_appearance import load_embedding_weights, normalized_features
from detect_clip import sha256
from tracking_annotations import SCOPE, metric_inputs, reference_rows
from tracking_experiments import (config_for, describe, load_embeddings, motion_diagnostic,
                                  point_residual, suppress_duplicates, tracker_rows)


class ReliabilityTests(unittest.TestCase):
    def test_osnet_classifier_excluded_but_embedding_weights_loaded_strictly(self):
        backbone = Mock(spec=("feature_dim", "state_dict", "load_state_dict"))
        backbone.feature_dim = 512
        required = {"conv1.conv.weight": np.zeros((2, 3, 7, 7)),
                    "fc.0.weight": np.zeros((512, 512)),
                    "fc.1.running_mean": np.zeros(512)}
        backbone.state_dict.return_value = required
        state = {**required, "classifier.weight": np.zeros((3, 512)),
                 "classifier.bias": np.zeros(3)}

        def strict_loader(received, *, strict):
            self.assertTrue(strict)
            if set(received) != set(required) or any(received[k].shape != required[k].shape for k in required):
                raise RuntimeError("Missing, unexpected or incompatible embedding parameter")

        backbone.load_state_dict.side_effect = strict_loader
        self.assertEqual(load_embedding_weights(backbone, state), ["classifier.weight", "classifier.bias"])
        backbone.load_state_dict.assert_called_once_with(required, strict=True)
        self.assertIn("classifier.weight", state)
        self.assertIn("classifier.bias", state)

        invalid_states = (
            {k: v for k, v in state.items() if k != "fc.0.weight"},
            {**state, "classifier.extra": np.zeros(1)},
            {**state, "fc.0.weight": np.zeros((256, 512))},
        )
        for invalid in invalid_states:
            with self.subTest(keys=list(invalid)):
                with self.assertRaisesRegex(RuntimeError, "embedding parameter"):
                    load_embedding_weights(backbone, invalid)

        self.assertEqual(load_embedding_weights(backbone, required), [])

    def test_cross_role_suppression_is_direct_and_preserves_original(self):
        rows = [(1, 2, .9, [0, 0, 30, 80]),
                (2, 3, .8, [0, 0, 30, 80]),
                (3, 2, .7, [0, 0, 30, 80]),
                (4, 1, .6, [20, 0, 50, 80])]
        kept, removed = suppress_duplicates(rows, 7)
        self.assertEqual([r[0] for r in kept], [1, 3, 4])
        self.assertEqual(removed[0]["removed_row"], 2)
        self.assertEqual(removed[0]["kept_row"], 1)
        self.assertEqual(removed[0]["output_frame"], 7)
        self.assertEqual(len(rows), 4)
        same, decisions = suppress_duplicates(rows, 7, None)
        self.assertEqual(same, rows)
        self.assertEqual(decisions, [])

    def test_tied_scores_have_stable_winner(self):
        rows = [(10, 3, .8, [0, 0, 20, 60]), (2, 2, .8, [0, 0, 20, 60])]
        kept, losers = suppress_duplicates(rows, 0)
        self.assertEqual(kept[0][0], 2)
        self.assertEqual(losers[0]["removed_row"], 10)

    def test_configs_keep_same_tracking_parameters_for_c_and_d(self):
        args = SimpleNamespace(retention_seconds=3, high_threshold=.5, match_threshold=.85,
                               gmc_method="sparseOptFlow", proximity_threshold=.2, appearance_threshold=.9)
        base = config_for("A", 11.1588, args)
        self.assertEqual(base["track_buffer"], 10)
        self.assertEqual(config_for("B2", 11.1588, args)["track_buffer"], 22)
        b, c, d = (config_for(k, 11.1588, args) for k in ("B", "C", "D"))
        self.assertEqual(b["track_buffer"], 33)
        self.assertEqual({k:c[k] for k in b}, b)
        self.assertEqual({k:d[k] for k in c if k!="with_reid"}, {k:c[k] for k in c if k!="with_reid"})
        self.assertFalse(c["with_reid"])
        self.assertTrue(d["with_reid"])

    def test_detection_index_and_coverage_are_original(self):
        met = {"sample_stride":3,"source_fps":30.,"classes":{"2":"player","3":"referee"}}
        original = [[(1,2,.9,[10,20,20,60]), (2,3,.8,[10,20,20,60])]]
        kept = [[original[0][0]]]
        rows = tracker_rows(np.array([[10,20,20,60,4,.9,2,0]], np.float32), kept[0], 0, met)
        self.assertEqual(rows[0]["detection_row"], 1)
        report, _ = describe(rows, original, kept, 0, 1, 10)
        self.assertEqual(report["association_yield_original"], .5)
        self.assertEqual(report["association_yield_supplied"], 1)
        with self.assertRaises(ValueError):
            tracker_rows([[10,20,20,60,4,.8,3,0]], kept[0], 0, met)

    def test_motion_fit_matches_known_translation(self):
        rng = np.random.default_rng(123)
        im = cv2.cvtColor(cv2.GaussianBlur(rng.integers(0,256,(360,640),dtype=np.uint8),(5,5),0), cv2.COLOR_GRAY2BGR)
        expected = np.float32([[1,0,12],[0,1,-8]])
        shifted = cv2.warpAffine(im, expected, (640,360))
        p, q, fit, ratio = motion_diagnostic(im, shifted, [])
        self.assertGreater(ratio,.9)
        self.assertLess(point_residual(p,p@expected[:,:2].T+expected[:,2],fit), .5)
        self.assertLess(point_residual(p,q,fit),point_residual(p,q,np.eye(2,3)))

    def test_appearance_manifest_and_row_lookup(self):
        facts = {"source_sha256":"test"}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            np.save(path/"detection_rows.npy",np.array([8,3],dtype=np.int64))
            np.save(path/"features.npy",normalized_features([[3.,4.],[0.,2.]],2))
            manifest = {"provenance":facts,"architecture":"osnet_x1_0","checkpoint_kind":"soccernet",
                        "embedding_dimension":2,"files":{k:sha256(path/k) for k in ("features.npy","detection_rows.npy")}}
            (path/"manifest.json").write_text(json.dumps(manifest))
            found,_ = load_embeddings(path,facts,[3,8])
            np.testing.assert_allclose(found[8],[.6,.8])
            with self.assertRaises(ValueError):
                load_embeddings(path,facts,[4])
            with self.assertRaises(ValueError):
                normalized_features([[0.,0.]],1)
            np.save(path/"features.npy",np.array([[1.,0.],[0.,1.]],dtype=np.float32))
            with self.assertRaisesRegex(ValueError,"changed"):
                load_embeddings(path,facts,[3])

    def test_reference_completeness_and_ids(self):
        obs = {"status":"confirmed","reference_id":9,"role":"player","x1":1,"y1":1,"x2":5,"y2":8}
        data = {"schema_version":1,"scope":SCOPE,"start_frame":100,"end_frame_exclusive":102,
                "provenance":{"output_size":[20,20]},"frames":[
                    {"output_frame":100,"reviewed":True,"observations":[obs.copy()]},
                    {"output_frame":101,"reviewed":False,"observations":[obs.copy()]}]}
        with self.assertRaisesRegex(ValueError,"not been fully reviewed"):
            reference_rows(data)
        data["frames"][1]["reviewed"] = True
        ref = reference_rows(data)
        prediction = [[(1000,[1,1,5,8])], [(2000,[1,1,5,8])]]
        inputs = metric_inputs(ref,prediction)
        self.assertEqual(inputs["num_gt_ids"],1)
        self.assertEqual(inputs["num_tracker_ids"],2)
        self.assertEqual(inputs["num_timesteps"],2)
        self.assertEqual(inputs["similarity_scores"][0][0,0],1.)
        data["frames"][1]["observations"].append(obs.copy())
        with self.assertRaisesRegex(ValueError,"duplicate reference"):
            reference_rows(data)
