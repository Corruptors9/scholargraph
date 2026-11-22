"""Regression checks for graph direction, provenance, fusion, replay and failures."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from acemap_kg.client import AcemapClient, SearchError, request_key, validate_response
from acemap_kg.graph import TopicGraph, write_json
from acemap_kg.search import paper_key, run_search
from main import load_config


def toy_graph():
    nodes = [{"id": key, "label": label, "depth": 0} for key, label in
             [("a", "search topic"), ("b", "specific search topic"),
              ("c", "search topics"), ("p", "broad parent"), ("x", "contributing method")]]
    edges = [
        {"source": "a", "target": "b", "relation": "superTopicOf", "source_row": 1},
        {"source": "c", "target": "a", "relation": "relatedEquivalent", "source_row": 2},
        {"source": "p", "target": "a", "relation": "superTopicOf", "source_row": 3},
        {"source": "a", "target": "x", "relation": "contributesTo", "source_row": 4},
    ]
    return TopicGraph({"nodes": nodes, "edges": edges})


class StubClient:
    def __init__(self, fail=()):
        self.fail = set(fail)

    def fetch(self, keyword):
        if keyword in self.fail:
            raise SearchError("intentional unavailable source")
        shared = {"id": "shared", "title": "Shared paper", "doi": "10.1/shared", "publication_year": 2024}
        unique = {"id": keyword, "title": "Paper on " + keyword, "publication_year": 2023}
        return {"results": [shared, shared, unique], "meta": {"count": 3}}, keyword


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.graph, self.config = toy_graph(), load_config()

    def test_direction_and_relation_constraints(self):
        plan = self.graph.plan("search topic", self.config)
        self.assertEqual([s["keyword"] for s in plan["searches"]],
                         ["search topic", "search topics", "specific search topic"])
        evidence = plan["searches"][1]["evidence"]
        self.assertEqual((evidence["source"], evidence["target"], evidence["source_row"]), ("c", "a", 2))
        self.assertEqual(evidence["traversal"], "reverse")

    def test_long_query_keeps_extra_intent(self):
        plan = self.graph.plan("evaluate search topic on recent papers", self.config)
        self.assertEqual(plan["match_type"], "contained_phrase")
        self.assertEqual(len(plan["searches"]), 1)
        self.assertEqual(plan["searches"][0]["keyword"], "evaluate search topic on recent papers")

    def test_unmatched_query_preserved(self):
        plan = self.graph.plan("completely unseen keyword", self.config)
        self.assertEqual(plan["match_type"], "unmatched")
        self.assertEqual(len(plan["searches"]), 1)

    def test_empty_query_is_rejected(self):
        for query in ["", "  ", "---"]:
            with self.assertRaises(ValueError):
                self.graph.plan(query, self.config)


class RankingTests(unittest.TestCase):
    def test_doi_normalization(self):
        self.assertEqual(paper_key({"doi": "https://doi.org/10.1000/ABC"}), paper_key({"doi": "doi:10.1000/abc"}))

    def test_duplicates_do_not_multiply_votes(self):
        config = load_config()
        result = run_search("search topic", toy_graph(), StubClient(), config)
        self.assertEqual(result["status"], "ok")
        shared = next(p for p in result["all_candidates"] if p["key"] == "doi:10.1/shared")
        expected = (config["original_weight"] + config["equivalent_weight"] + config["narrower_weight"]) / (config["rrf_k"] + 1)
        self.assertAlmostEqual(shared["score"], expected, places=11)
        self.assertEqual(len(shared["retrieved_via"]), 3)
        self.assertEqual(len(result["baseline"]), 2)
        self.assertEqual(len(result["all_candidates"]), 4)

    def test_partial_failure_is_explicit(self):
        result = run_search("search topic", toy_graph(), StubClient(["search topics"]), load_config())
        self.assertEqual(result["status"], "partial")
        self.assertEqual(len(result["errors"]), 1)
        self.assertEqual(result["metrics"]["successful_searches"], 2)

    def test_all_failures_do_not_generate_papers(self):
        client = StubClient(["search topic", "search topics", "specific search topic"])
        result = run_search("search topic", toy_graph(), client, load_config())
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["enhanced"], [])


class CacheTests(unittest.TestCase):
    def test_replay_integrity_and_missing_request(self):
        config = load_config()
        params = {"keyword": "search topic", "order": "desc", "page": 1, "size": config["page_size"]}
        key = request_key(config["endpoint"], params)
        raw = b'{"results": [], "meta": {"count": 0}}'
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cache = root / "data/acemap_cache"
            cache.mkdir(parents=True)
            (cache / f"{key}.json").write_bytes(raw)
            write_json(cache / "manifest.json", {"requests": {key: {
                "params": params, "endpoint": config["endpoint"],
                "response_sha256": hashlib.sha256(raw).hexdigest(),
            }}})
            client = AcemapClient(root, config, "replay")
            self.assertEqual(client.fetch("search topic")[0]["results"], [])
            self.assertEqual(client.stats["http_attempts"], 0)
            with self.assertRaises(SearchError):
                client.fetch("not collected")
            (cache / f"{key}.json").write_bytes(b'{"results": []}')
            with self.assertRaisesRegex(SearchError, "checksum"):
                AcemapClient(root, config, "replay").fetch("search topic")

    def test_malformed_api_body_is_not_an_empty_result(self):
        with self.assertRaises(SearchError):
            validate_response({"message": "service unavailable"})
        with self.assertRaises(SearchError):
            validate_response({"results": [{"id": "missing_title"}]})


if __name__ == "__main__":
    unittest.main()
