"""Search-quality ablations on one common pool; legacy methods stay unchanged."""
from __future__ import annotations

import math
import re
import time
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from acemap_kg.graph import normalize
from acemap_kg.intent import rejection_reasons, sort_candidates
from .common import read_json, sha256
from .reranking import Reranker, digest
from .retrieval import normalized, tokens, top_indices

OPT_METHODS = ("pool_hybrid", "weighted", "graph_guarded", "cross_encoder", "graph_cross_encoder", "optimized")

# These are transparent terminology rules, not query IDs or document-title rules.
TRANSLATIONS = {"大语言模型": "large language models", "语言模型": "language models", "查询扩展": "query expansion",
    "局部训练": "locally trained", "词嵌入": "word embeddings", "多语言": "multilingual", "跨语言": "cross lingual",
    "抽取式": "extractive", "生物医学": "biomedical", "数据集": "datasets", "评测": "evaluation", "基准": "benchmark",
    "问答": "question answering", "推理": "reasoning", "伪文档": "pseudo documents", "对话": "conversational"}

FACETS = {
    "large_language_model": ("large language model", "large language models", "llm", "llms", "gpt", "大语言模型"),
    "pseudo_document": ("pseudo document", "pseudo documents", "pseudodocument", "pseudodocuments", "伪文档"),
    "conversation": ("conversational", "conversation", "dialogue", "dialog", "follow up", "对话"),
    "cross_language": ("cross lingual", "cross language", "multilingual", "跨语言", "多语言"),
    "extractive": ("extractive", "extraction", "抽取式"),
    "biomedical": ("biomedical", "medical", "biomedicine", "bioasq", "pubmed", "生物医学"),
    "video": ("video", "videos", "视频"),
    "multi_hop": ("multi hop", "multihop", "supporting facts", "多跳"),
    "local_training": ("locally trained", "locally training", "local training", "local embeddings", "局部训练"),
    "dual_encoder": ("dual encoder", "dual encoders", "bi encoder", "bi encoders", "independently encoding", "双编码器"),
    "bottleneck": ("bottleneck", "compression", "瓶颈"),
}


def contains(text, phrase):
    return " " + normalize(phrase) + " " in " " + normalize(text) + " "


def semantic_query(text):
    for source, target in sorted(TRANSLATIONS.items(), key=lambda pair: -len(pair[0])):
        text = text.replace(source, " " + target + " ")
    return " ".join(text.split())


def facet_coverage(query, document, comparison=False):
    requested = [name for name, aliases in FACETS.items() if any(contains(query, a) for a in aliases)]
    matched = [name for name in requested if any(contains(document, a) for a in FACETS[name])]
    # A comparison may legitimately retrieve a paper about just one side.
    weight = len(matched) / len(requested) if requested else 1.0
    if not comparison and len(matched) != len(requested):
        weight = 0.0
    return weight, requested, matched


def canonical_concepts(graph):
    parent = {node: node for node in graph.nodes}
    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node
    for edge in graph.data["edges"]:
        # relatedEquivalent is deliberately not treated as strict identity.
        if edge["relation"] == "preferentialEquivalent":
            left, right = find(edge["source"]), find(edge["target"])
            parent[max(left, right)] = min(left, right)
    return {node: find(node) for node in parent}


def nonoverlapping_seeds(paths, query, canonical):
    seeds = {p["seed"] for p in paths}
    exact = []
    query = " " + normalize(query) + " "
    for path in paths:
        if path["concept_id"] != path["seed"] or path["seed_alignment"] != "exact_phrase":
            continue
        needle = " " + normalize(path["label"]) + " "
        start = query.find(needle)
        if start >= 0:
            exact.append((-(len(needle)), start, start + len(needle) - 1, path["seed"]))
    if not exact:
        return {canonical[s] for s in seeds}
    selected, occupied = set(), []
    for _, start, end, seed in sorted(exact):
        if any(start < right and left < end for left, right in occupied):
            continue
        selected.add(canonical[seed])
        occupied.append((start, end))
    return selected


def bounded_graph_support(links, paths, canonical, selected_seeds):
    by_concept = {p["concept_id"]: p for p in paths if canonical[p["seed"]] in selected_seeds}
    best = {}
    for link in links:
        path = by_concept.get(link["concept_id"])
        if path is None:
            continue
        seed = canonical[path["seed"]]
        value = min(1.0, path["weight"] * link["confidence"])
        if seed not in best or value > best[seed][0]:
            best[seed] = (value, {**path, "paper_alignment": link, "contribution": value, "canonical_seed": seed})
    support = sum(value for value, _ in best.values()) / max(1, len(selected_seeds))
    return support, [row for _, row in sorted(best.values(), key=lambda pair: -pair[0])]


@dataclass
class Prepared:
    query: str
    intent: dict
    ids: list
    lexical: np.ndarray
    dense: np.ndarray
    bm25: np.ndarray
    dense_cosine: np.ndarray
    graph: np.ndarray
    diagnostics: list
    paths: list
    ce: np.ndarray | None
    eligible: int
    budget: int


def prepare(retriever, query, *, budget=None, cross_encoder=False, record_dir=None, reference_year=None):
    budget = budget or retriever.cfg["candidate_budget"]
    if not 10 <= budget <= 500:
        raise ValueError("candidate budget must be 10..500")
    intent = retriever.understand(query, reference_year)
    text = semantic_query(intent["retrieval_query"])
    intent = {**intent, "retrieval_query": text}
    vector = retriever.query_vector(text)
    bm25, dense = retriever.lexical.score(text), retriever.paper_vectors @ vector
    eligible = np.array([not rejection_reasons(p, intent) for p in retriever.papers])
    lanes = []
    for scores in (bm25, dense):
        lane = np.zeros(len(scores))
        valid = eligible & (scores > 0)
        order = [i for i in top_indices(np.where(valid, scores, -np.inf), len(scores)) if valid[i]][:budget]
        for rank, index in enumerate(order, 1):
            lane[index] = 1 / (retriever.cfg["rrf_k"] + rank)
        lanes.append(lane)
    fusion = lanes[0] + lanes[1]
    indices = [i for i in top_indices(np.where(eligible & (fusion > 0), fusion, -np.inf), len(fusion)) if eligible[i] and fusion[i] > 0][:budget]
    ids = [retriever.papers[i]["paper_id"] for i in indices]
    paths = retriever.graph_paths(text, vector)
    canonical = canonical_concepts(retriever.graph)
    seeds = nonoverlapping_seeds(paths, text, canonical)
    graph, details = [], []
    terms = set(tokens(text))
    idf = {term: math.log(1 + len(retriever.papers) / (1 + len(retriever.lexical.postings.get(term, [])))) for term in terms}
    for index in indices:
        paper = retriever.papers[index]
        document = paper["title"] + " " + paper["abstract"]
        coverage, requested, matched = facet_coverage(query + " " + text, document, intent["task"] == "compare")
        overlap = terms & set(tokens(document))
        lexical_coverage = sum(idf[t] for t in overlap) / max(sum(idf.values()), 1e-12)
        support, evidence = bounded_graph_support(paper["concept_links"], paths, canonical, seeds)
        alignment = max(0.0, min(1.0, (float(dense[index]) - 0.25) / 0.5))
        contribution = support * coverage * alignment * (0.5 + 0.5 * lexical_coverage)
        graph.append(contribution)
        details.append({"graph_paths": evidence[:4], "graph_support": support, "facet_gate": coverage,
                        "requested_facets": requested, "matched_facets": matched, "lexical_coverage": lexical_coverage,
                        "semantic_gate": alignment})
    ce = None
    if cross_encoder and ids:
        if not hasattr(retriever, "_reranker"):
            retriever._reranker = Reranker(retriever.root)
        ce = retriever._reranker.score(query, [retriever.paper_map[pid] for pid in ids], record_dir=record_dir)
    return Prepared(query, intent, ids, lanes[0][indices], lanes[1][indices], bm25[indices], dense[indices],
                    np.asarray(graph), details, paths, ce, int(eligible.sum()), budget)


def scores(prepared, params):
    if not prepared.ids:
        return np.array([], dtype=np.float64)
    weight = params.get("lexical_weight", 0.5)
    prior = normalized(weight * prepared.lexical + (1 - weight) * prepared.dense)
    if params.get("cross_encoder"):
        if prepared.ce is None:
            raise ValueError("Cross-encoder scores are required")
        # A monotone bounded transform, not a calibrated relevance probability.
        semantic = 1 / (1 + np.exp(-np.clip(prepared.ce, -60, 60)))
        beta = params.get("prior_weight", 0.0)
        base = (1 - beta) * semantic + beta * prior
        return base + params.get("graph_weight", 0.0) * prepared.graph * semantic
    return prior + params.get("graph_weight", 0.0) * prepared.graph


def ranked(retriever, prepared, params):
    values = scores(prepared, params)
    candidates = [{**retriever.paper_map[pid], "score": float(values[i]), "_position": i} for i, pid in enumerate(prepared.ids)]
    candidates.sort(key=lambda p: (-p["score"], p["paper_id"]))
    return sort_candidates(candidates, prepared.intent)


def grid(root):
    cfg = read_json(root / "optimization_config.json")
    choices = []
    for lexical in cfg["lexical_weights"]:
        choices.append({"family": "weighted", "lexical_weight": lexical, "graph_weight": 0.0, "cross_encoder": False})
        for graph in cfg["graph_weights"]:
            choices.append({"family": "graph_guarded", "lexical_weight": lexical, "graph_weight": graph, "cross_encoder": False})
        for prior in cfg["cross_encoder_prior_weights"]:
            if not prior and lexical != 0.5:
                continue
            choices.append({"family": "cross_encoder", "lexical_weight": lexical, "graph_weight": 0.0, "cross_encoder": True, "prior_weight": prior})
            for graph in cfg["cross_encoder_graph_weights"]:
                choices.append({"family": "graph_cross_encoder", "lexical_weight": lexical, "graph_weight": graph, "cross_encoder": True, "prior_weight": prior})
    return choices


def profile_inputs(root):
    return {"optimization_config": sha256(root / "optimization_config.json"),
            "research_config": sha256(root / "research_config.json"),
            "corpus": sha256(root / "data/research/corpus_manifest.json"),
            "development_queries": sha256(root / "data/research/retrieval_queries.json")}


def load_profile(root):
    path = root / "search_profile.json"
    if not path.exists():
        raise ValueError("No selected search profile. Run: python scripts/optimize_search.py --stage dev --label")
    profile = read_json(path)
    if profile.get("inputs_sha256") != profile_inputs(root):
        raise ValueError("Search profile is stale; repeat the development selection")
    return profile


def search(retriever, query, method, top_k=10, candidate_budget=None, reference_year=None):
    if not 1 <= top_k <= 100:
        raise ValueError("top_k must be between 1 and 100")
    started = time.perf_counter()
    if retriever.backend != "sbert" and method != "pool_hybrid":
        raise ValueError("Optimized profiles were selected with MiniLM/sbert. For LSA choose --method graph, hybrid, or pool_hybrid.")
    resolved = method
    profile = None
    if method == "pool_hybrid":
        params = {"lexical_weight": 0.5, "graph_weight": 0.0, "cross_encoder": False}
    else:
        profile = load_profile(retriever.root)
        resolved = profile["default_method"] if method == "optimized" else method
        params = profile["methods"][resolved]
    prepared = prepare(retriever, query, budget=candidate_budget, cross_encoder=params.get("cross_encoder"), reference_year=reference_year)
    results = []
    for rank, paper in enumerate(ranked(retriever, prepared, params), 1):
        i = paper.pop("_position")
        details = prepared.diagnostics[i]
        paper.update(rank=rank, graph_paths=details["graph_paths"], scores={
            "bm25": float(prepared.bm25[i]), "dense_cosine": float(prepared.dense_cosine[i]),
            "graph": float(prepared.graph[i]), "cross_encoder_logit": float(prepared.ce[i]) if prepared.ce is not None else None},
            ranking_explanation={k: v for k, v in details.items() if k != "graph_paths"})
        results.append(paper)
    limit = prepared.intent["limit"] or top_k
    return {"query": query, "method": method, "resolved_method": resolved, "encoder": retriever.backend,
            "intent": prepared.intent, "parameters": params, "candidate_budget": prepared.budget,
            "eligible_papers": prepared.eligible, "candidate_count": len(results), "results": results[:limit],
            "all_candidates": results, "concept_paths": prepared.paths, "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "profile_selection": profile["selection"] if profile else None,
            "scope": "Same hybrid candidate pool for all optimization ablations. Graph paths are retrieval clues; cross-encoder scores are not calibrated probabilities."}
