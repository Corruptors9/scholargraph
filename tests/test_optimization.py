"""Quality-ranking invariants without downloading or loading neural models."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from acemap_kg.graph import TopicGraph
from scholargraph.common import ROOT, read_json, write_json
from scholargraph.optimization import (Prepared, bounded_graph_support, canonical_concepts, facet_coverage,
    nonoverlapping_seeds, prepare, ranked, scores, semantic_query)
from scholargraph.reranking import Reranker, digest
from scholargraph.retrieval import Retriever


class RankingTests(unittest.TestCase):
    def test_near_equivalent_concepts_do_not_become_identity(self):
        graph = TopicGraph({"nodes": [{"id": i, "label": i} for i in ("a", "b", "c")],
            "edges": [{"source": "a", "target": "b", "relation": "preferentialEquivalent"},
                      {"source": "b", "target": "c", "relation": "relatedEquivalent"}]})
        canonical = canonical_concepts(graph)
        self.assertEqual(canonical["a"], canonical["b"])
        self.assertNotEqual(canonical["b"], canonical["c"])

    def test_repeated_synonym_labels_cannot_multiply_a_seed_bonus(self):
        paths = [{"concept_id": node, "seed": "a", "weight": weight} for node, weight in (("a", 1.0), ("b", .88), ("c", .88))]
        links = [{"concept_id": node, "confidence": 1.0} for node in ("a", "b", "c")]
        canonical = {"a": "a", "b": "a", "c": "c"}
        first, _ = bounded_graph_support(links[:1], paths, canonical, {"a"})
        repeated, explanation = bounded_graph_support(links * 3, paths, canonical, {"a"})
        self.assertEqual(first, repeated)
        self.assertEqual(len(explanation), 1)

    def test_overlapping_query_labels_are_one_seed(self):
        paths = [{"concept_id": "a", "seed": "a", "label": "question answering", "seed_alignment": "exact_phrase"},
                 {"concept_id": "b", "seed": "b", "label": "open domain question answering", "seed_alignment": "exact_phrase"}]
        self.assertEqual(nonoverlapping_seeds(paths, "open domain question answering", {"a": "a", "b": "b"}), {"b"})

    def test_missing_query_qualifier_suppresses_graph_bonus(self):
        weight, requested, matched = facet_coverage("query expansion using large language models", "Word embeddings for query expansion")
        self.assertEqual(weight, 0)
        self.assertIn("large_language_model", requested)
        self.assertFalse(matched)

    def test_comparison_may_cover_one_side(self):
        query = "compare large language models and locally trained word embeddings for query expansion"
        document = "Locally trained word embeddings for query expansion"
        self.assertEqual(facet_coverage(query, document)[0], 0)
        self.assertGreater(facet_coverage(query, document, comparison=True)[0], 0)

    def test_new_chinese_terms_translate_for_shared_candidate_retrieval(self):
        self.assertIn("multilingual", semantic_query("多语言抽取式问答评测"))
        self.assertIn("extractive", semantic_query("多语言抽取式问答评测"))

    @staticmethod
    def prepared():
        return Prepared("query", {"sort_by": "relevance"}, ["p1", "p2", "p3"],
            np.array([.016, .014, 0]), np.array([.014, .016, .01]), np.array([9., 8., 0.]),
            np.array([.6, .7, .5]), np.array([.0, .5, .5]), [{}, {}, {}], [], np.array([8., 2., -5.]), 3, 80)

    def test_every_quality_variant_preserves_the_same_candidate_set(self):
        prepared = self.prepared()
        retriever = SimpleNamespace(paper_map={pid: {"paper_id": pid, "key": pid} for pid in prepared.ids})
        for params in ({"lexical_weight": 1.0}, {"lexical_weight": .5, "graph_weight": .2},
                       {"cross_encoder": True}, {"cross_encoder": True, "graph_weight": .1, "prior_weight": .25}):
            result = ranked(retriever, prepared, params)
            self.assertEqual({p["paper_id"] for p in result}, set(prepared.ids))

    def test_bounded_graph_bonus_cannot_rescue_a_strongly_rejected_document(self):
        prepared = self.prepared()
        values = scores(prepared, {"cross_encoder": True, "graph_weight": .1})
        self.assertGreater(values[0], values[2])
        self.assertLess(values[2], .01)

    def test_empty_filtered_pool_does_not_require_reranker(self):
        prepared = self.prepared()
        prepared.ids = []
        prepared.ce = None
        self.assertEqual(scores(prepared, {"cross_encoder": True}).size, 0)

    def test_cross_encoder_input_addressed_cache_and_tampering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_json(root / "optimization_config.json", {"reranker_model": "fake/model", "reranker_revision": "abc",
                "reranker_max_length": 128, "reranker_batch_size": 1})
            reranker = Reranker(root)
            reranker.model = SimpleNamespace(predict=lambda pairs, **kwargs: np.array([3.5]))
            papers = [{"paper_id": "p1", "title": "Title", "abstract": "Original evidence"}]
            self.assertEqual(reranker.score("query", papers).tolist(), [3.5])
            reranker.model = SimpleNamespace(predict=lambda *args, **kwargs: self.fail("Cache should replay without prediction"))
            self.assertEqual(reranker.score("query", papers).tolist(), [3.5])
            path = next((root / "runtime/reranker_scores").glob("*.json"))
            record = read_json(path)
            record["scores"][0] = -99
            write_json(path, record)
            with self.assertRaisesRegex(ValueError, "integrity"):
                reranker.score("query", papers)

    def test_score_identity_changes_with_query_document_and_model(self):
        original = {"query": "q", "document": "d", "revision": "one"}
        for field in original:
            changed = {**original, field: original[field] + "changed"}
            self.assertNotEqual(digest(original), digest(changed))

    def test_new_candidate_preparation_preserves_author_and_year_constraints(self):
        retriever = Retriever(ROOT, backend="lsa")
        prepared = prepare(retriever, "papers on question answering by Danqi Chen since 2020")
        self.assertTrue(prepared.ids)
        for pid in prepared.ids:
            paper = retriever.paper_map[pid]
            self.assertGreaterEqual(paper["year"], 2020)
            self.assertTrue(any("danqi chen" in a["name"].casefold() for a in paper["authors"]))

    def test_empty_year_filter_never_loads_cross_encoder(self):
        retriever = Retriever(ROOT, backend="lsa")
        prepared = prepare(retriever, "question answering since 2099", cross_encoder=True)
        self.assertEqual(prepared.ids, [])
        self.assertFalse(hasattr(retriever, "_reranker"))

    def test_sbert_selected_profile_cannot_be_applied_silently_to_lsa(self):
        retriever = Retriever(ROOT, backend="lsa")
        with self.assertRaisesRegex(ValueError, "MiniLM"):
            retriever.search("query expansion", method="optimized")


if __name__ == "__main__":
    unittest.main()
