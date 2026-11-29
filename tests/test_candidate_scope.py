"""Controlled expansion invariants independent of neural inference."""
import unittest

import numpy as np

from scholargraph.common import ROOT, read_json
from scripts.experiment_candidate_scope import ce_rank, nested_order, rrf_order, scope_metrics


class CandidateScopeTests(unittest.TestCase):
    def test_expansion_keeps_the_anchor_and_all_scopes_are_nested(self):
        master = nested_order(["a", "c"], ["b", "c", "a", "d"], ["a", "b", "c", "d"])
        self.assertEqual(master, ["a", "c", "b", "d"])
        self.assertTrue(set(master[:2]) < set(master[:3]) < set(master))
        with self.assertRaises(ValueError):
            nested_order(["a", "a"], [], ["a", "b"])
        with self.assertRaises(ValueError):
            nested_order(["outside"], [], ["a", "b"])

    def test_only_positive_retrieval_scores_contribute_rrf_votes(self):
        ids = ["a", "b", "c", "d"]
        lexical = np.array([2.0, 1.0, 0.0, 0.0])
        dense = np.array([-.1, .2, .5, -.2])
        self.assertEqual(rrf_order(ids, lexical, dense, lane_budget=1), ["a", "c"])
        self.assertEqual(rrf_order(ids, lexical, dense, lane_budget=4), ["b", "a", "c"])
        self.assertEqual(rrf_order(ids, lexical, dense, lane_budget=4, limit=1), ["b"])

    def test_added_candidates_use_fixed_scores_and_may_help_or_hurt_precision(self):
        qrels = {"relevant": 2}
        original = ce_rank(["relevant", "old_negative"], [1.0, -.5], k=1)
        expanded = ce_rank(["relevant", "old_negative", "new_negative"], [1.0, -.5, 2.0], k=1)
        self.assertEqual(original, ["relevant"])
        self.assertEqual(expanded, ["new_negative"])
        self.assertGreater(scope_metrics(["relevant", "old_negative"], original, qrels)["precision10"],
                           scope_metrics(["relevant", "old_negative", "new_negative"], expanded, qrels)["precision10"])

    def test_oracles_separate_candidate_coverage_from_actual_ranking(self):
        qrels = {"a": 2, "b": 2, "c": 2}
        metrics = scope_metrics(["a", "b", "negative"], ["negative", "a"], qrels)
        self.assertAlmostEqual(metrics["candidate_recall"], 2 / 3)
        self.assertAlmostEqual(metrics["oracle_precision10"], .2)
        self.assertAlmostEqual(metrics["precision10"], .1)
        self.assertGreater(metrics["oracle_ndcg10"], metrics["ndcg10"])
        full = scope_metrics(["a", "b", "c", "negative"], ["negative", "a"], qrels)
        self.assertEqual(full["candidate_recall"], 1)
        self.assertEqual(full["oracle_ndcg10"], 1)

    def test_cisi_archived_eighty_candidate_ranking_replays_exactly(self):
        feature = read_json(ROOT / "results/optimization/cisi/features/1.json")["features"]
        expected = read_json(ROOT / "results/optimization/cisi/runs.json")["1"]["cross_encoder"]
        self.assertEqual(ce_rank(feature["ids"], feature["ce"]), expected)
        self.assertEqual(ce_rank(["cisi:2", "cisi:10"], [0.0, 0.0]), ["cisi:10", "cisi:2"])

    def test_invalid_score_maps_fail_instead_of_becoming_rankings(self):
        with self.assertRaises(ValueError):
            ce_rank(["a"], [float("nan")])
        with self.assertRaises(ValueError):
            ce_rank(["a", "a"], [1.0, 2.0])
        with self.assertRaises(ValueError):
            rrf_order(["a"], [1.0, 2.0], [1.0], lane_budget=80)


if __name__ == "__main__":
    unittest.main()
