"""Bounded graph expansion, DOI-first deduplication and weighted rank fusion."""
from __future__ import annotations

import hashlib
import re
from collections import Counter

from .client import SearchError
from .graph import normalize
from .intent import parse_intent, rejection_reasons, sort_candidates


def normalize_doi(value) -> str:
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", str(value or "").strip().lower())


def paper_key(paper: dict) -> str:
    doi = normalize_doi(paper.get("doi"))
    if doi:
        return "doi:" + doi
    if paper.get("id"):
        return "id:" + str(paper["id"])
    identity = normalize(paper.get("title") or paper.get("display_name") or "") + "|" + str(paper.get("publication_year") or "")
    return "title_year:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()


def normalize_paper(paper: dict, *, include_intent_metadata=False) -> dict:
    doi = normalize_doi(paper.get("doi"))
    location = paper.get("primary_location") or {}
    result = {
        "key": paper_key(paper), "acemap_id": paper.get("id"),
        "title": paper.get("title") or paper.get("display_name"),
        "doi": doi or None, "year": paper.get("publication_year"),
        "url": ("https://doi.org/" + doi) if doi else location.get("landing_page_url"),
        "abstract": paper.get("abstract") or "",
        "authors": [{"id": (item.get("author") or {}).get("id"),
                     "name": (item.get("author") or {}).get("display_name")}
                    for item in paper.get("authorships") or []],
        "concepts": [item.get("display_name") for item in paper.get("concepts") or [] if item.get("display_name")],
        "topics": [item.get("display_name") for item in paper.get("topics") or [] if item.get("display_name")],
    }
    if include_intent_metadata:
        institutions = {}
        for authorship in paper.get("authorships") or []:
            for institution in authorship.get("institutions") or []:
                name = institution.get("display_name")
                if name:
                    key = institution.get("id") or normalize(name)
                    institutions[key] = {"id": institution.get("id"), "name": name}
        count = paper.get("cited_by_count")
        result.update({"institutions": list(institutions.values()),
                       "publication_date": paper.get("publication_date"),
                       "cited_by_count": count if isinstance(count, int) and not isinstance(count, bool) and count >= 0 else None})
    return result


def _run_keyword_search(query: str, graph, client, config: dict, *, page_size=None, intent_metadata=False) -> dict:
    plan = graph.plan(query, config)
    candidates, baseline, requests, errors = {}, [], [], []
    baseline_seen = set()
    for search in plan["searches"]:
        try:
            payload, cache_key = (client.fetch(search["keyword"], size=page_size) if page_size is not None
                                  else client.fetch(search["keyword"]))
        except SearchError as exc:
            errors.append({"keyword": search["keyword"], "message": str(exc)})
            requests.append({"keyword": search["keyword"], "status": "error"})
            continue
        requests.append({"keyword": search["keyword"], "status": "ok", "cache_key": cache_key,
                         "returned": len(payload["results"]), "reported_total": (payload.get("meta") or {}).get("count")})
        seen_in_search = set()
        for rank, raw in enumerate(payload["results"], 1):
            paper = normalize_paper(raw, include_intent_metadata=intent_metadata)
            key = paper["key"]
            if key in seen_in_search:
                continue  # repeated server rows must not contribute extra votes
            seen_in_search.add(key)
            if search["kind"] == "original" and key not in baseline_seen:
                baseline.append({**paper, "rank": len(baseline) + 1})
                baseline_seen.add(key)
            if key not in candidates:
                candidates[key] = {**paper, "_score": 0.0, "retrieved_via": []}
            candidate = candidates[key]
            contribution = search["weight"] / (config["rrf_k"] + rank)
            candidate["_score"] += contribution
            candidate["retrieved_via"].append({
                "keyword": search["keyword"], "kind": search["kind"], "api_rank": rank,
                "weight": search["weight"], "cache_key": cache_key,
                "rrf_contribution": round(contribution, 12), "graph_evidence": search["evidence"],
            })
    ordered = sorted(candidates.values(), key=lambda paper: (-paper["_score"], paper["key"]))
    for rank, paper in enumerate(ordered, 1):
        paper["score"] = round(paper.pop("_score"), 12)
        paper["rank"] = rank
        paper["in_original_top_results"] = paper["key"] in baseline_seen
    top = ordered[:config["top_k"]]
    status = "ok" if not errors else ("partial" if candidates else "error")
    return {
        "schema_version": 1, "status": status, "plan": plan, "requests": requests, "errors": errors,
        "ranking": {"method": "weighted reciprocal rank fusion", "formula": "sum(weight / (rrf_k + api_rank))",
                    "rrf_k": config["rrf_k"], "top_k": config["top_k"]},
        "baseline": baseline, "enhanced": top, "all_candidates": ordered,
        "metrics": {"planned_searches": len(plan["searches"]),
                    "successful_searches": sum(item["status"] == "ok" for item in requests),
                    "baseline_count": len(baseline), "unique_candidates": len(ordered),
                    "extra_candidates_vs_original_top_results": len(set(candidates) - baseline_seen),
                    "new_in_enhanced_top_k": sum(paper["key"] not in baseline_seen for paper in top)},
    }


def run_search(query: str, graph, client, config: dict, *, use_intent=True,
               reference_year=None, intent_page_size=50) -> dict:
    """Pure keywords keep the original output. Natural-language intent is explicit."""
    intent = parse_intent(query, graph, reference_year) if use_intent else None
    if intent is None or not intent["active"]:
        return _run_keyword_search(query, graph, client, config)
    if not 1 <= intent_page_size <= 100:
        raise ValueError("intent_page_size must be between 1 and 100")
    original = intent["original_query"].lower()
    baseline, baseline_request, baseline_errors = [], [], []
    try:
        payload, key = client.fetch(original)
        seen = set()
        for raw in payload["results"]:
            paper = normalize_paper(raw, include_intent_metadata=True)
            if paper["key"] not in seen:
                seen.add(paper["key"])
                baseline.append({**paper, "rank": len(baseline) + 1})
        baseline_request = [{"keyword": original, "status": "ok", "role": "raw_query_baseline",
                             "cache_key": key, "returned": len(payload["results"]),
                             "reported_total": (payload.get("meta") or {}).get("count")}]
    except SearchError as exc:
        baseline_errors = [{"keyword": original, "message": str(exc), "role": "raw_query_baseline"}]
        baseline_request = [{"keyword": original, "status": "error", "role": "raw_query_baseline"}]
    result = _run_keyword_search(intent["topic"], graph, client, config,
                                 page_size=intent_page_size, intent_metadata=True)
    topic_baseline = result["baseline"][:config["page_size"]]
    baseline_keys = {paper["key"] for paper in baseline}
    raw_candidates = [{**paper, "in_topic_results": paper["in_original_top_results"],
                       "in_original_top_results": paper["key"] in baseline_keys}
                      for paper in result["all_candidates"]]
    kept, excluded, reasons = [], [], Counter()
    for paper in raw_candidates:
        rejected = rejection_reasons(paper, intent)
        if rejected:
            excluded.append({"key": paper["key"], "reasons": rejected})
            reasons.update(rejected)
        else:
            kept.append({**paper, "fusion_rank": paper["rank"],
                         "in_original_top_results": paper["key"] in baseline_keys})
    kept = sort_candidates(kept, intent)
    for rank, paper in enumerate(kept, 1):
        paper["rank"] = rank
    limit = intent["limit"] or config["top_k"]
    enhanced = kept[:limit]
    baseline_filtered = sort_candidates([paper for paper in baseline if not rejection_reasons(paper, intent)], intent)
    for rank, paper in enumerate(baseline_filtered, 1):
        baseline_filtered[rank - 1] = {**paper, "rank": rank}
    result["plan"]["original_query"] = original
    result["plan"]["intent"] = intent
    result["intent"] = intent
    result["baseline_definition"] = "Raw natural-language user query sent directly to Acemap, first page at config.page_size; not used in enhanced fusion"
    result["baseline"] = baseline
    result["baseline_filtered"] = baseline_filtered
    result["topic_baseline"] = topic_baseline
    result["unfiltered_candidates"] = raw_candidates
    result["all_candidates"] = kept
    result["enhanced"] = enhanced
    result["requests"] = baseline_request + result["requests"]
    result["errors"] = baseline_errors + result["errors"]
    result["status"] = "ok" if not result["errors"] else ("partial" if raw_candidates or baseline else "error")
    result["filter_summary"] = {
        "scope": "Only the returned candidate set, not the whole Acemap database",
        "retrieved_candidates": len(raw_candidates), "retained_candidates": len(kept),
        "excluded_candidates": len(excluded), "rejection_counts": dict(sorted(reasons.items())),
        "excluded": excluded, "candidate_page_size": intent_page_size,
    }
    result["ranking"].update({"top_k": limit, "final_sort": intent["sort_by"],
                               "raw_query_baseline_in_fusion": False})
    result["metrics"] = {
        "planned_searches": len(result["requests"]),
        "successful_searches": sum(request["status"] == "ok" for request in result["requests"]),
        "baseline_count": len(baseline), "baseline_filtered_count": len(baseline_filtered),
        "retrieved_unique_candidates": len(raw_candidates), "unique_candidates": len(kept),
        "extra_candidates_vs_original_top_results": len({paper["key"] for paper in kept} - baseline_keys),
        "new_in_enhanced_top_k": sum(paper["key"] not in baseline_keys for paper in enhanced),
    }
    if not kept:
        intent["notes"].append("No retrieved candidates satisfy all constraints; this does not establish absence of matching papers in Acemap")
    return result
