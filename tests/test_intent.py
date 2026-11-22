"""Search intent, constraints, ordering and cache isolation regression checks."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from acemap_kg.client import AcemapClient
from acemap_kg.graph import TopicGraph
from acemap_kg.intent import parse_intent, rejection_reasons, sort_candidates
from acemap_kg.search import run_search
from main import load_config
from test_pipeline import toy_graph


def paper(identity, year, title, date=None, citations=0):
    return {"id": identity, "title": title, "publication_year": year,
            "publication_date": date, "cited_by_count": citations,
            "authorships": [{"author": {"id": "a1", "display_name": "Danqi Chen"},
                            "institutions": [{"id": "i1", "display_name": "Stanford University"}]}]}


class IntentClient:
    def __init__(self):
        self.calls = []

    def fetch(self, keyword, **kwargs):
        self.calls.append((keyword, kwargs))
        if keyword.startswith("find"):
            values = [paper("raw", 2022, "Original raw-query result", "2022-01-01")]
        else:
            values = [paper("old", 2020, "Old survey", "2020-01-01"),
                      paper("new", 2025, "New survey", "2025-01-01", 20),
                      paper("latest", 2026, "Latest overview", "2026-10-01", 5),
                      paper("missing", None, "Survey without publication year")]
        return {"results": values, "meta": {"count": len(values)}}, keyword + str(kwargs.get("size", 10))


class ParsingTests(unittest.TestCase):
    def test_recent_english_and_graph_topic(self):
        for query in ["find recent papers on search topic", "find the most recent papers on search topic",
                      "I want to find papers on search topic published in the last three years"]:
            intent = parse_intent(query, toy_graph(), 2026)
            self.assertEqual((intent["topic"], intent["year_from"], intent["year_to"]), ("search topic", 2024, 2026))
            self.assertEqual(intent["sort_by"], "publication_date_desc")

    def test_chinese_alias_relative_years_and_survey(self):
        intent = parse_intent("帮我找最近三年的查询扩展综述", reference_year=2026)
        self.assertEqual((intent["topic"], intent["document_type"], intent["year_from"], intent["year_to"]),
                         ("query expansion", "survey", 2024, 2026))

    def test_explicit_year_boundaries(self):
        cases = [("papers on retrieval since 2020", 2020, None),
                 ("papers on retrieval after 2020", 2021, None),
                 ("papers on retrieval before 2024", None, 2023),
                 ("papers on retrieval until 2024", None, 2024),
                 ("papers on retrieval from 2020 to 2024", 2020, 2024),
                 ("搜索2020年以来的语义检索论文", 2020, None)]
        for query, start, end in cases:
            with self.subTest(query=query):
                intent = parse_intent(query, reference_year=2026)
                self.assertEqual((intent["year_from"], intent["year_to"]), (start, end))

    def test_reference_year_makes_relative_window_replayable(self):
        self.assertEqual(parse_intent("last 3 years of query expansion", reference_year=2024)["year_from"], 2022)
        for query, year in [("papers on retrieval last year", 2025), ("papers on retrieval this year", 2026)]:
            intent = parse_intent(query, reference_year=2026)
            self.assertEqual((intent["year_from"], intent["year_to"]), (year, year))

    def test_author_and_institution_quotes(self):
        query = 'papers on question answering by "Danqi Chen" from "Stanford University" since 2020'
        intent = parse_intent(query, reference_year=2026)
        self.assertEqual(intent["authors"], ["Danqi Chen"])
        self.assertEqual(intent["institutions"], ["Stanford University"])
        self.assertEqual(intent["topic"], "question answering")

    def test_survey_citations_limit_combination(self):
        intent = parse_intent("top 5 most cited survey papers on recommender systems between 2020 and 2024", reference_year=2026)
        self.assertEqual((intent["topic"], intent["limit"], intent["document_type"], intent["sort_by"]),
                         ("recommender systems", 5, "survey", "cited_by_count_desc"))

    def test_substantive_qualifiers_are_kept(self):
        intent = parse_intent("find papers on document clustering with neural networks", reference_year=2026)
        self.assertEqual(intent["topic"], "document clustering with neural networks")

    def test_method_clauses_are_not_mistaken_for_people_or_affiliations(self):
        for topic in ["retrieval from query logs", "learning by demonstration", "retrieval at scale"]:
            intent = parse_intent("find papers on " + topic, reference_year=2026)
            self.assertEqual(intent["topic"], topic)
            self.assertEqual(intent["authors"], [])
            self.assertEqual(intent["institutions"], [])

    def test_course_example_without_graph_match(self):
        intent = parse_intent("recent research results on plate tectonics", toy_graph(), 2026)
        self.assertEqual(intent["topic"], "plate tectonics")
        self.assertEqual(toy_graph().plan(intent["topic"], load_config())["match_type"], "unmatched")

    def test_keyword_queries_do_not_activate_parser(self):
        root = Path(__file__).resolve().parents[1]
        graph = TopicGraph.load(root / "data/graph.json")
        for item in json.loads((root / "data/queries.json").read_text(encoding="utf-8")):
            self.assertFalse(parse_intent(item["query"], graph, 2026)["active"], item["query"])

    def test_invalid_ambiguous_and_conflicting_requests_fail_before_http(self):
        for query in ["find papers since 2020", "papers on retrieval since 2025 before 2024",
                      "papers on retrieval excluding music", "top 999 papers on retrieval"]:
            with self.subTest(query=query), self.assertRaises(ValueError):
                parse_intent(query, reference_year=2026)


class ConstraintTests(unittest.TestCase):
    def test_missing_year_is_not_assumed_to_satisfy_range(self):
        intent = parse_intent("papers on retrieval since 2024", reference_year=2026)
        self.assertEqual(rejection_reasons({"key": "x", "title": "Retrieval", "year": None}, intent), ["year_missing"])

    def test_year_author_institution_and_type_are_all_required(self):
        intent = parse_intent('survey papers on retrieval by "Danqi Chen" from "Stanford University" since 2024', reference_year=2026)
        p = {"key": "x", "title": "A Survey of Retrieval", "year": 2025,
             "authors": [{"name": "Danqi Chen"}], "institutions": [{"name": "Stanford University"}]}
        self.assertEqual(rejection_reasons(p, intent), [])
        p = {**p, "year": 2020, "authors": [], "institutions": []}
        self.assertEqual(set(rejection_reasons(p, intent)), {"outside_year_range", "author_not_matched", "institution_not_matched"})

    def test_date_order_uses_month_day_and_missing_last(self):
        intent = parse_intent("latest papers on retrieval", reference_year=2026)
        values = [{"key": "a", "year": 2025, "publication_date": "2025-01-01", "score": 0.9},
                  {"key": "b", "year": 2025, "publication_date": "2025-10-01", "score": 0.1},
                  {"key": "c", "year": None, "score": 1.0}]
        self.assertEqual([p["key"] for p in sort_candidates(values, intent)], ["b", "a", "c"])

    def test_citation_order_keeps_unknown_after_known_zero(self):
        intent = parse_intent("most cited papers on retrieval", reference_year=2026)
        values = [{"key": "a", "cited_by_count": None}, {"key": "b", "cited_by_count": 0},
                  {"key": "c", "cited_by_count": 10}]
        self.assertEqual([p["key"] for p in sort_candidates(values, intent)], ["c", "b", "a"])


class IntentIntegrationTests(unittest.TestCase):
    def test_baseline_stays_raw_and_filter_then_sort_then_limit(self):
        client = IntentClient()
        result = run_search("find top 1 recent papers on search topic", toy_graph(), client, load_config(), reference_year=2026)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["baseline"][0]["acemap_id"], "raw")
        self.assertEqual(result["baseline_filtered"], [])
        self.assertEqual(len(result["unfiltered_candidates"]), 4)
        self.assertTrue(all(not p["in_original_top_results"] for p in result["unfiltered_candidates"]))
        self.assertEqual(len(result["all_candidates"]), 2)
        self.assertEqual(len(result["enhanced"]), 1)
        self.assertEqual(result["enhanced"][0]["acemap_id"], "latest")
        self.assertEqual(result["filter_summary"]["rejection_counts"], {"outside_year_range": 1, "year_missing": 1})
        self.assertTrue(any(kwargs.get("size") == 50 for _, kwargs in client.calls))

    def test_empty_filtered_result_does_not_relax_constraints(self):
        result = run_search("find papers on search topic since 2030", toy_graph(), IntentClient(), load_config(), reference_year=2026)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["enhanced"], [])
        self.assertTrue(any("absence" in text for text in result["intent"]["notes"]))

    def test_intent_can_be_disabled(self):
        result = run_search("find papers on search topic since 2030", toy_graph(), IntentClient(), load_config(), use_intent=False)
        self.assertNotIn("intent", result)
        self.assertEqual(len(result["plan"]["searches"]), 1)

    def test_different_candidate_page_sizes_have_distinct_cache_identity(self):
        config = load_config()
        payload = {"results": [], "meta": {"count": 0}}
        raw = json.dumps(payload).encode("utf-8")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            client = AcemapClient(root, config, "live")
            with patch.object(client, "_download", return_value=(raw, payload)):
                _, key10 = client.fetch("query expansion")
                _, key50 = client.fetch("query expansion", size=50)
            self.assertNotEqual(key10, key50)
            replay = AcemapClient(root, config, "replay")
            self.assertEqual(replay.fetch("query expansion", size=50)[1], key50)
            self.assertEqual(replay.stats["http_attempts"], 0)


if __name__ == "__main__":
    unittest.main()
