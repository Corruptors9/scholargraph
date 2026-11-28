"""Research-pipeline invariants: source spans, graph semantics, citations and fairness."""
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from acemap_kg.graph import TopicGraph
from scholargraph.common import ROOT, config, read_json, write_json
from scholargraph.corpus import windows
from scholargraph.evaluation import import_review, paired_bootstrap, retrieval_metrics, write_csv
from scholargraph.generation import LLMClient, ModelError, validate_answer
from scholargraph.retrieval import BM25, Retriever
from scholargraph.verification import verify
from scholargraph.web import allowed_origin
from scripts.benchmark_cisi import parse_tagged


class EvidenceTests(unittest.TestCase):
    def test_invalid_reranking_weight_fails_before_search(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = read_json(ROOT / "research_config.json")
            cfg["graph_weight"] = 1.5
            write_json(Path(directory) / "research_config.json", cfg)
            with self.assertRaisesRegex(ValueError, "weight"):
                config(Path(directory))
    def test_chunk_spans_cover_document_and_overlap_without_changing_text(self):
        text = "One two three four five six seven eight nine ten eleven"
        spans = list(windows(text, 5, 2))
        self.assertEqual(spans[0][0], 0)
        self.assertEqual(spans[-1][1], len(text))
        for start, end, value in spans:
            self.assertEqual(text[start:end], value)
        for before, after in zip(spans, spans[1:]):
            self.assertEqual(before[2].split()[-2:], after[2].split()[:2])

    def test_invalid_chunk_window_fails_instead_of_looping(self):
        for size, overlap in ((0, 0), (2, 2), (2, -1)):
            with self.assertRaises(ValueError):
                list(windows("one two", size, overlap))

    def test_invented_citations_and_quotes_are_withheld(self):
        sources = [{"citation_id": "S1", "text": "The retriever uses two independently trained encoders."}]
        claims = [
            {"text": "Unsupported reference", "citations": ["S99"], "quotes": [{"source_id": "S99", "quote": "nothing"}]},
            {"text": "Invented quote", "citations": ["S1"], "quotes": [{"source_id": "S1", "quote": "The system achieved perfect accuracy."}]},
            {"text": "Uses two encoders", "citations": ["S1"], "quotes": [{"source_id": "S1", "quote": "two independently trained encoders"}]},
        ]
        checked = validate_answer({"answerable": True, "claims": claims, "limitations": []}, sources)
        self.assertEqual(len(checked["claims"]), 1)
        self.assertEqual(len(checked["validation"]["rejected_claims"]), 2)

    def test_matching_quote_does_not_claim_semantic_verification(self):
        source = [{"citation_id": "S1", "text": "A study compared two retrieval methods."}]
        claim = {"text": "An unsupported interpretation", "citations": ["S1"], "quotes": [{"source_id": "S1", "quote": "compared two retrieval methods"}]}
        result = validate_answer({"answerable": True, "claims": [claim], "limitations": []}, source)
        self.assertIn("not established", result["validation"]["semantic_support"])

    def test_abstention_cannot_display_substantive_claims(self):
        result = validate_answer({"answerable": False, "claims": [], "limitations": ["No private dataset evidence"]}, [])
        self.assertFalse(result["answerable"])
        self.assertEqual(result["claims"], [])


class GraphRetrievalTests(unittest.TestCase):
    def test_bm25_distinguishes_repeated_relevant_terms_from_unrelated_text(self):
        index = BM25(["dense passage retrieval retrieval", "visual question answering", "retrieval"])
        scores = index.score("dense passage retrieval")
        self.assertGreater(scores[0], scores[2])
        self.assertEqual(scores[1], 0)

    def test_graph_paths_never_invent_parents_or_contributes_to(self):
        r = Retriever.__new__(Retriever)
        r.cfg = {"graph_max_hops": 2, "graph_max_concepts": 20, "graph_semantic_gate": .2}
        nodes = [{"id": key, "label": label} for key, label in (("a", "query topic"), ("b", "topic child"), ("c", "topic grandchild"), ("p", "topic parent"), ("x", "contributing topic"))]
        edges = [{"source": "a", "target": "b", "relation": "superTopicOf", "source_row": 1},
                 {"source": "b", "target": "c", "relation": "superTopicOf", "source_row": 2},
                 {"source": "p", "target": "a", "relation": "superTopicOf", "source_row": 3},
                 {"source": "a", "target": "x", "relation": "contributesTo", "source_row": 4}]
        r.graph = TopicGraph({"nodes": nodes, "edges": edges})
        r.concept_ids = [n["id"] for n in nodes]
        r.concept_vectors = np.array([[1., 0.]] * len(nodes))
        paths = r.graph_paths("query topic", np.array([1., 0.]))
        self.assertEqual({p["concept_id"] for p in paths}, {"a", "b", "c"})
        two_hops = next(p for p in paths if p["concept_id"] == "c")
        self.assertEqual([e["source_row"] for e in two_hops["edges"]], [1, 2])
        self.assertLess(two_hops["weight"], next(p for p in paths if p["concept_id"] == "b")["weight"])

    def test_graph_semantic_gate_removes_unrelated_neighbor(self):
        r = Retriever.__new__(Retriever)
        r.cfg = {"graph_max_hops": 1, "graph_max_concepts": 20, "graph_semantic_gate": .2}
        r.graph = TopicGraph({"nodes": [{"id": "a", "label": "query topic"}, {"id": "b", "label": "unrelated child"}],
             "edges": [{"source": "a", "target": "b", "relation": "superTopicOf", "source_row": 1}]})
        r.concept_ids, r.concept_vectors = ["a", "b"], np.array([[1., 0.], [0., 1.]])
        self.assertEqual(len(r.graph_paths("query topic", np.array([1., 0.]), gate=True)), 1)
        self.assertEqual(len(r.graph_paths("query topic", np.array([1., 0.]), gate=False)), 2)


class EvaluationTests(unittest.TestCase):
    def test_review_import_requires_complete_valid_pair_labels(self):
        queries = [{"id": "q1"}]
        records = {"q1": {"hybrid": {"results": [{"paper_id": "p1"}]}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "review.csv"
            write_csv(path, [{"query_id": "q1", "paper_id": "p1", "human_grade": ""}])
            with self.assertRaises(ValueError):
                import_review(path, queries, records, {})
            write_csv(path, [{"query_id": "q1", "paper_id": "p1", "human_grade": "2"}])
            labels = import_review(path, queries, records, {})
            self.assertEqual(labels[0]["relevance"], 2)
            self.assertEqual(labels[0]["label_source"], "user_supplied_review")
    def test_review_csv_does_not_execute_formula_like_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "review.csv"
            write_csv(path, [{"title": "=HYPERLINK(unsafe)", "grade": 2}])
            import csv
            with path.open(encoding="utf-8-sig", newline="") as stream:
                row = next(csv.DictReader(stream))
            self.assertEqual(row["title"], "'=HYPERLINK(unsafe)")
            self.assertEqual(row["grade"], "2")
    def test_benchmark_query_text_does_not_include_reference_field(self):
        record = parse_tagged(".I 1\n.W\nA scientific retrieval question.\n.X\n1 42 1\n")[0]
        self.assertEqual(record["W"], "A scientific retrieval question.")
        self.assertNotIn("42", record["W"])

    def test_metrics_use_graded_relevance_and_explicit_pool(self):
        qrels = {"a": 2, "b": 1, "c": 0, "d": 2}
        perfect = retrieval_metrics(["a", "d", "b", "c"], qrels)
        worse = retrieval_metrics(["c", "b", "a", "d"], qrels)
        self.assertAlmostEqual(perfect["pooled_ndcg10"], 1.)
        self.assertGreater(perfect["pooled_ndcg10"], worse["pooled_ndcg10"])
        self.assertEqual(perfect["precision10_grade2"], .2)
        self.assertEqual(retrieval_metrics(["unknown"], qrels)["unjudged_top10"], 1)

    def test_paired_bootstrap_reports_losses_and_is_reproducible(self):
        a = paired_bootstrap([-.2, 0, .1])
        self.assertEqual(a, paired_bootstrap([-.2, 0, .1]))
        self.assertEqual((a["wins"], a["ties"], a["losses"]), (1, 1, 1))


class ModelAndServerTests(unittest.TestCase):
    def test_unexpected_model_schema_is_explicit_error(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"LLM_API_KEY": "test-only", "LLM_MODEL": "test", "LLM_BASE_URL": "https://example.invalid"}, clear=True):
            client = LLMClient(Path(directory))
            with patch.object(client, "_request", return_value={"error": "unsupported format"}):
                with self.assertRaisesRegex(ModelError, "schema"):
                    client.complete([{"role": "user", "content": "Return JSON"}])
    def test_json_repair_is_bounded_and_replayable(self):
        bad = {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok": tru'}}]}
        good = {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}]}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"LLM_API_KEY": "test-only", "LLM_MODEL": "test", "LLM_BASE_URL": "https://example.invalid"}, clear=True):
            root = Path(directory)
            client = LLMClient(root)
            messages = [{"role": "user", "content": "Return JSON"}]
            with patch.object(client, "_request", side_effect=[bad, good]) as request:
                result, metadata = client.complete(messages)
                self.assertEqual(request.call_count, 2)
            self.assertTrue(result["ok"])
            self.assertTrue(metadata["json_repaired"])
            result, metadata = LLMClient(root, mode="replay").complete(messages)
            self.assertTrue(result["ok"])
            self.assertTrue(metadata["replayed"])
    def test_model_cache_never_serializes_api_key_and_detects_tampering(self):
        secret = "test-key-never-save-this-value"
        payload = {"choices": [{"finish_reason": "stop", "message": {"content": '{"ok": true}'}}], "usage": {"prompt_tokens": 3}}
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"LLM_API_KEY": secret, "LLM_MODEL": "test-model", "LLM_BASE_URL": "https://example.invalid"}, clear=True):
            root = Path(directory)
            client = LLMClient(root)
            with patch.object(client, "_request", return_value=payload):
                result, meta = client.complete([{"role": "user", "content": "Return JSON"}])
            self.assertTrue(result["ok"])
            path = root / "data/research/llm_cache" / (meta["cache_key"] + ".json")
            self.assertNotIn(secret, path.read_text(encoding="utf-8"))
            replayed, metadata = LLMClient(root, mode="replay").complete([{"role": "user", "content": "Return JSON"}])
            self.assertTrue(metadata["replayed"])
            record = read_json(path)
            record["response"]["choices"][0]["message"]["content"] = '{"ok": false}'
            write_json(path, record)
            with self.assertRaisesRegex(ModelError, "checksum"):
                LLMClient(root, mode="replay").complete([{"role": "user", "content": "Return JSON"}])

    def test_api_endpoint_cannot_embed_secrets_or_use_cleartext(self):
        for url in ("http://example.com", "https://user:password@example.com", "https://example.com?key=secret"):
            with patch.dict(os.environ, {"LLM_BASE_URL": url}, clear=True):
                with self.assertRaises(ModelError):
                    LLMClient(Path(tempfile.gettempdir()) / "missing-scholargraph-env")

    def test_cross_origin_and_dns_rebinding_requests_are_rejected(self):
        self.assertTrue(allowed_origin("http://127.0.0.1:8765", "127.0.0.1:8765", 8765))
        self.assertFalse(allowed_origin("https://attacker.invalid", "127.0.0.1:8765", 8765))
        self.assertFalse(allowed_origin(None, "attacker.invalid:8765", 8765))


@unittest.skipUnless((ROOT / "data/research/index_lsa/manifest.json").exists(), "Build the research corpus and LSA index for integration checks")
class FrozenResearchIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever(backend="lsa")

    def test_graph_reranking_ablation_uses_same_candidate_pool(self):
        graph = self.retriever.search("query expansion", method="graph")
        ablated = self.retriever.search("query expansion", method="graph_no_rerank")
        self.assertEqual({p["paper_id"] for p in graph["all_candidates"]}, {p["paper_id"] for p in ablated["all_candidates"]})
        self.assertLessEqual(graph["candidate_count"], graph["candidate_budget"])

    def test_future_year_constraints_are_not_relaxed(self):
        result = self.retriever.search("papers on question answering since 2099")
        self.assertEqual(result["results"], [])
        self.assertEqual(self.retriever.evidence(result), [])

    def test_evidence_budget_and_saved_spans(self):
        result = self.retriever.search("dense passage retrieval")
        sources = self.retriever.evidence(result, max_chunks=3, max_chars=3000)
        self.assertLessEqual(len(sources), 3)
        self.assertLessEqual(sum(len(s["text"]) for s in sources), 3000)
        self.assertEqual([s["citation_id"] for s in sources], ["S" + str(i + 1) for i in range(len(sources))])
        for source in sources:
            self.assertEqual(source["text"], self.retriever.chunk_map[source["chunk_id"]]["text"])

    def test_full_corpus_graph_and_vector_provenance(self):
        result = verify()
        self.assertTrue(result["verified"])
        self.assertEqual(result["chunks"], result["evidence_spans"])


if __name__ == "__main__":
    unittest.main()
