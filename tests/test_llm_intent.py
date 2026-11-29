"""Grounded constraints, deterministic fallback and shared per-request intent."""
import copy
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scholargraph.common import ROOT, read_json
from scholargraph.generation import LLMClient, ModelError, ask
from scholargraph.intent_understanding import UnsupportedIntent, bind_intent, understand, validate_extraction
from scholargraph.retrieval import Retriever
from scholargraph.web import make_handler

QUERY = "麻烦找找 2020 年起 Danqi Chen 参与的问答研究，优先看最新的 5 篇"


def extraction():
    return {"topic": "问答研究", "retrieval_query": "question answering", "task": "search",
            "year_from": 2020, "year_to": None, "document_type": None,
            "sort_by": "publication_date_desc", "authors": ["Danqi Chen"], "institutions": [], "limit": 5,
            "evidence": {"year_from": ["2020 年起"], "sort_by": ["最新"], "limit": ["5 篇"]}, "unsupported": []}


def client(value=None):
    result = Mock()
    result.complete.return_value = (value if value is not None else extraction(),
                                   {"model": "test-model", "replayed": True, "cache_key": "test-only"})
    return result


class LLMIntentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.retriever = Retriever(ROOT, backend="lsa")

    def test_rules_remain_byte_equivalent_and_do_not_create_a_client(self):
        with patch("scholargraph.intent_understanding.LLMClient") as factory:
            self.assertEqual(understand(self.retriever, QUERY), self.retriever.understand(QUERY))
            self.assertIs(bind_intent(self.retriever, QUERY), self.retriever)
            factory.assert_not_called()

    def test_llm_adds_author_missed_by_rules_and_records_quote_provenance(self):
        self.assertEqual(self.retriever.understand(QUERY)["authors"], [])
        api = client()
        result = understand(self.retriever, QUERY, mode="llm", client=api)
        self.assertEqual(result["authors"], ["Danqi Chen"])
        self.assertEqual(result["retrieval_query"], "question answering")
        self.assertEqual(result["limit"], 5)
        self.assertEqual(result["intent_resolution"]["constraint_evidence"]["year_from"], ["2020 年起"])
        api.complete.assert_called_once()

    def test_rule_constraints_cannot_be_removed_by_the_llm(self):
        value = extraction()
        value.update(year_from=None, limit=None, sort_by="relevance")
        result = understand(self.retriever, QUERY, mode="llm", client=client(value))
        self.assertEqual((result["year_from"], result["limit"], result["sort_by"]),
                         (2020, 5, "publication_date_desc"))
        self.assertEqual(set(result["intent_resolution"]["rule_overrides"]), {"year_from", "limit", "sort_by"})

    def test_metadata_names_are_removed_from_the_topic_query(self):
        value = extraction()
        value["retrieval_query"] = "question answering by Danqi Chen"
        result = understand(self.retriever, QUERY, mode="llm", client=client(value))
        self.assertEqual(result["retrieval_query"], "question answering")
        self.assertEqual(result["authors"], ["Danqi Chen"])

    def test_combined_year_conflicts_fall_back_to_the_original_constraints(self):
        value = extraction()
        value.update(year_from=None, year_to=2019)
        value["evidence"]["year_to"] = ["2020 年起"]
        result = understand(self.retriever, QUERY, mode="llm", client=client(value))
        self.assertEqual((result["year_from"], result["year_to"]), (2020, None))
        self.assertTrue(result["intent_resolution"]["fallback"])

    def test_real_api_examples_replay_without_credentials_or_network(self):
        examples = read_json(ROOT / "data/research/llm_intent_examples.json")["examples"]
        for case in examples:
            record = read_json(ROOT / "data/research/llm_cache" / (case["response_cache_key"] + ".json"))
            request = record["request"]
            environment = {"LLM_BASE_URL": request["endpoint"].removesuffix("/chat/completions"),
                           "LLM_MODEL": request["body"]["model"]}
            with self.subTest(case=case["id"]), tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, environment, clear=True):
                api = LLMClient(Path(directory), mode="replay")
                api.cache = ROOT / "data/research/llm_cache"
                with patch.object(api, "_request", side_effect=AssertionError("Replay contacted the API")):
                    result = understand(self.retriever, case["query"], mode="llm", llm_mode="replay", client=api)
                for field, expected in case["expected"].items():
                    self.assertEqual(result[field], expected)
                for term in case["required_retrieval_terms"]:
                    self.assertIn(term.casefold(), result["retrieval_query"].casefold())
                self.assertEqual(result["intent_resolution"]["generation"]["cache_key"], case["response_cache_key"])
                self.assertTrue(result["intent_resolution"]["generation"]["replayed"])

    def test_bad_schema_entities_quotes_and_bounds_are_rejected(self):
        for update in ({"year_from": True}, {"limit": 101}, {"authors": ["Invented Author"]},
                       {"evidence": {"year_from": ["not in the query"]}}, {"evidence": {}},
                       {"document_type": "empirical"}, {"task": "execute"}, {"retrieval_query": ""}):
            with self.subTest(update=update), self.assertRaises(ValueError):
                validate_extraction({**extraction(), **update}, QUERY)

    def test_invalid_model_output_falls_back_explicitly(self):
        value = extraction()
        value["authors"] = ["Invented Author"]
        result = understand(self.retriever, QUERY, mode="llm", client=client(value))
        self.assertEqual(result["authors"], [])
        self.assertTrue(result["intent_resolution"]["fallback"])
        self.assertEqual(result["intent_resolution"]["used"], "rules")

    def test_api_failure_falls_back_but_replay_never_silently_falls_back(self):
        api = client()
        api.complete.side_effect = ModelError("test network failure")
        result = understand(self.retriever, QUERY, mode="llm", client=api)
        self.assertTrue(result["intent_resolution"]["fallback"])
        with self.assertRaises(ModelError):
            understand(self.retriever, QUERY, mode="llm", llm_mode="replay", client=api)

    def test_unexecutable_requirements_and_negation_are_not_dropped(self):
        value = extraction()
        value["unsupported"] = ["Author alternatives require OR matching"]
        with self.assertRaises(UnsupportedIntent):
            understand(self.retriever, QUERY, mode="llm", client=client(value))
        value["document_type"] = "empirical"
        with self.assertRaises(UnsupportedIntent):
            understand(self.retriever, QUERY, mode="llm", client=client(value))
        api = client()
        with self.assertRaises(ValueError):
            understand(self.retriever, "question answering without surveys", mode="llm", client=api)
        api.complete.assert_not_called()

    def test_benchmark_queries_cannot_enable_llm(self):
        baseline = copy.copy(self.retriever)
        baseline.plain_queries = True
        with self.assertRaisesRegex(ValueError, "verbatim"):
            bind_intent(baseline, QUERY, mode="llm", client=client())

    def test_parsed_intent_is_request_local_and_not_mutated_by_a_consumer(self):
        wrapped = bind_intent(self.retriever, QUERY, mode="llm", client=client())
        first = wrapped.understand(QUERY)
        first["authors"].clear()
        self.assertEqual(wrapped.understand(QUERY)["authors"], ["Danqi Chen"])
        with self.assertRaises(ValueError):
            wrapped.understand("different query")
        with self.assertRaises(ValueError):
            wrapped.understand(QUERY, 2025)
        self.assertEqual(self.retriever.understand(QUERY)["authors"], [])

    def test_both_retrieval_paths_apply_the_llm_metadata_constraints(self):
        wrapped = bind_intent(self.retriever, QUERY, mode="llm", client=client())
        for method in ("hybrid", "pool_hybrid"):
            result = wrapped.search(QUERY, method=method)
            self.assertTrue(result["results"])
            self.assertLessEqual(len(result["results"]), 5)
            self.assertEqual(result["intent"]["authors"], ["Danqi Chen"])
            years = [paper["year"] for paper in result["results"]]
            self.assertEqual(years, sorted(years, reverse=True))
            for paper in result["results"]:
                self.assertGreaterEqual(paper["year"], 2020)
                self.assertTrue(any(author["name"] == "Danqi Chen" for author in paper["authors"]))

    def test_reranker_cache_is_shared_with_the_base_retriever(self):
        base = copy.copy(self.retriever)
        wrapped = bind_intent(base, QUERY, mode="llm", client=client())
        marker = object()
        wrapped._reranker = marker
        self.assertIs(base._reranker, marker)

    def test_qa_uses_the_same_parsed_intent_and_skips_generation_without_sources(self):
        query = "question answering by Danqi Chen between 1980 and 1985"
        value = extraction()
        value.update(year_from=1980, year_to=1985, limit=None, sort_by="relevance",
                     evidence={"year_from": ["between 1980 and 1985"], "year_to": ["between 1980 and 1985"]})
        api = client(value)
        wrapped = bind_intent(self.retriever, query, mode="llm", client=api)
        with patch("scholargraph.generation.LLMClient") as generator:
            result = ask(wrapped, query, method="hybrid")
        api.complete.assert_called_once()
        generator.assert_not_called()
        self.assertEqual(result["retrieval"]["intent"]["authors"], ["Danqi Chen"])
        self.assertFalse(result["answer"]["answerable"])


class LLMIntentHTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = Retriever(ROOT, backend="lsa")
        cls.handler_class = make_handler(cls.base, 8765)

    def post(self, path, body):
        raw = json.dumps(body).encode()
        handler = self.handler_class.__new__(self.handler_class)
        handler.path, handler.rfile = path, io.BytesIO(raw)
        handler.headers = {"Host": "127.0.0.1:8765", "Content-Type": "application/json", "Content-Length": str(len(raw))}
        sent = []
        handler.send = lambda response, content_type=None, status=200: sent.append((status, response))
        handler.do_POST()
        status, response = sent[0]
        if status != 200:
            raise ValueError(response["error"])
        return response

    def test_compare_reuses_one_llm_extraction_for_both_rankings(self):
        api = client()
        with patch("scholargraph.intent_understanding.LLMClient", return_value=api):
            result = self.post("/api/search", {"query": QUERY, "method": "hybrid", "intent_mode": "llm", "compare": True})
        api.complete.assert_called_once()
        self.assertEqual(result["intent"], result["comparison"]["intent"])
        self.assertEqual(result["intent"]["authors"], ["Danqi Chen"])

    def test_preview_does_not_run_retrieval_and_invalid_modes_do_not_call_api(self):
        api = client()
        with patch("scholargraph.intent_understanding.LLMClient", return_value=api), patch.object(self.base, "search", side_effect=AssertionError("preview retrieved papers")):
            result = self.post("/api/intent", {"query": QUERY, "intent_mode": "llm"})
        self.assertEqual(result["intent"]["task"], "search")
        with patch("scholargraph.intent_understanding.LLMClient") as factory:
            with self.assertRaises(ValueError):
                self.post("/api/search", {"query": QUERY, "intent_mode": "invalid"})
        factory.assert_not_called()

    def test_saved_qa_cannot_be_presented_as_new_llm_intent(self):
        with patch("scholargraph.intent_understanding.LLMClient") as factory:
            with self.assertRaises(ValueError):
                self.post("/api/ask", {"query": QUERY, "saved": True, "intent_mode": "llm"})
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
