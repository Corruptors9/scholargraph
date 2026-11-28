"""Budgeted hybrid retrieval and relation-aware, gated graph reranking."""
from __future__ import annotations

import math
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from acemap_kg.graph import EQUIVALENT, TopicGraph, normalize
from acemap_kg.intent import TOPIC_ALIASES, parse_intent, rejection_reasons, sort_candidates
from .common import ROOT, config, read_json, read_jsonl, sha256
from .embeddings import Encoder, encoder_spec

ALIASES = {**TOPIC_ALIASES, "稠密检索": "dense retrieval", "密集检索": "dense retrieval", "稀疏检索": "sparse retrieval",
           "开放域问答": "open domain question answering", "伪相关反馈": "pseudo relevance feedback",
           "检索增强生成": "retrieval augmented generation", "重排": "reranking", "知识图谱": "knowledge graph",
           "多跳问答": "multi hop question answering", "双编码器": "dual encoder"}
METHODS = ("bm25", "dense", "hybrid", "expansion", "graph", "graph_no_rerank", "graph_no_gate", "graph_onehop")


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", normalize(text)) if t not in ENGLISH_STOP_WORDS and len(t) > 1]


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        self.docs = [Counter(tokens(text)) for text in texts]
        self.lengths = np.array([sum(d.values()) for d in self.docs], dtype=np.float64)
        self.average = float(self.lengths.mean()) or 1.0
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)
        for index, doc in enumerate(self.docs):
            for term, frequency in doc.items():
                self.postings[term].append((index, frequency))

    def score(self, query):
        scores = np.zeros(len(self.docs), dtype=np.float64)
        for term in set(tokens(query)):
            rows = self.postings.get(term, [])
            idf = math.log(1 + (len(self.docs) - len(rows) + 0.5) / (len(rows) + 0.5))
            for index, tf in rows:
                denominator = tf + self.k1 * (1 - self.b + self.b * self.lengths[index] / self.average)
                scores[index] += idf * tf * (self.k1 + 1) / denominator
        return scores


def top_indices(scores, limit):
    # IDs are stored in sorted order; stable ties preserve reproducibility.
    return np.argsort(-np.asarray(scores), kind="stable")[:limit].tolist()


def normalized(scores):
    values = np.maximum(np.asarray(scores, dtype=np.float64), 0)
    return values / max(float(values.max(initial=0)), 1e-12)


class Retriever:
    def __init__(self, root=ROOT, backend="sbert", *, corpus_dir=None, plain_queries=False):
        self.root, self.backend = Path(root), backend
        self.cfg = config(self.root)
        self.plain_queries = plain_queries
        base = Path(corpus_dir) if corpus_dir else self.root / self.cfg["corpus_dir"]
        self.papers, self.chunks = read_jsonl(base / "papers.jsonl"), read_jsonl(base / "chunks.jsonl")
        self.paper_map = {p["paper_id"]: p for p in self.papers}
        self.chunk_map = {c["chunk_id"]: c for c in self.chunks}
        self.paper_index = {p["paper_id"]: i for i, p in enumerate(self.papers)}
        self.chunks_by_paper = defaultdict(list)
        for i, chunk in enumerate(self.chunks):
            self.chunks_by_paper[chunk["paper_id"]].append(i)
        index = base / ("index" if backend == "sbert" else "index_lsa")
        self.index_manifest = read_json(index / "manifest.json")
        if self.index_manifest.get("encoder_spec") != encoder_spec(self.cfg, backend):
            raise ValueError("Encoder configuration differs from the saved index; rebuild the index")
        if self.index_manifest["corpus_manifest_sha256"] != sha256(base / "corpus_manifest.json"):
            raise ValueError("Index is stale; rebuild it after corpus changes")
        if self.index_manifest["paper_ids"] != [p["paper_id"] for p in self.papers] or self.index_manifest["chunk_ids"] != [c["chunk_id"] for c in self.chunks]:
            raise ValueError("Index IDs do not match corpus rows")
        self.paper_vectors = np.load(index / "papers.npy", allow_pickle=False)
        self.chunk_vectors = np.load(index / "chunks.npy", allow_pickle=False)
        self.concept_vectors = np.load(index / "concepts.npy", allow_pickle=False)
        self.encoder = Encoder(self.root, backend, index_dir=index)
        self.lexical = BM25([((p["title"] + " ") * 3) + p["abstract"] for p in self.papers])
        self.chunk_lexical = BM25([self.paper_map[c["paper_id"]]["title"] + " " + c["text"] for c in self.chunks])
        self.graph = TopicGraph.load(self.root / "data/graph.json")
        self.concept_ids = self.index_manifest["concept_ids"]
        self.concept_df = Counter(link["concept_id"] for p in self.papers for link in p["concept_links"])
        self._query_cache = {}

    def query_vector(self, query):
        if query not in self._query_cache:
            self._query_cache[query] = self.encoder.encode([query])[0]
        return self._query_cache[query]

    def understand(self, query, reference_year=None):
        if self.plain_queries:
            intent = {"original_query": query, "topic": query, "retrieval_query": query, "task": "search", "active": False,
                      "year_from": None, "year_to": None, "document_type": None, "sort_by": "relevance", "authors": [],
                      "institutions": [], "limit": None, "notes": ["Benchmark queries are used verbatim without intent filtering"]}
            return intent
        explicit = re.findall(r"\b(?:since|after|before|until|between)\s+(\d{4})\b", query, re.I)
        if any(not 1900 <= int(year) <= 2099 for year in explicit):
            raise ValueError("Supported explicit year constraints are 1900..2099")
        intent = parse_intent(query, self.graph, reference_year or self.cfg["reference_year"])
        topic = intent["topic"]
        for alias, value in sorted(ALIASES.items(), key=lambda p: -len(p[0])):
            topic = topic.replace(alias, " " + value + " ")
        topic = " ".join(topic.split())
        intent["retrieval_query"] = topic
        intent["task"] = "compare" if re.search(r"\bcompare|\bversus\b|\bvs\b|difference|比较|对比|区别", query, re.I) else ("explain" if re.search(r"\bhow\b|\bwhy\b|\bexplain\b|如何|为什么|解释", query, re.I) else "search")
        intent["notes"] = [note.replace("retrieved candidates, not the complete Acemap database", "this fixed local corpus") for note in intent["notes"]]
        return intent

    def graph_paths(self, query, vector, max_hops=None, gate=True):
        text = " " + normalize(query) + " "
        matches = [node for node in self.graph.data["nodes"] if len(normalize(node["label"]).split()) >= 2 and " " + normalize(node["label"]) + " " in text]
        matches.sort(key=lambda n: (-len(n["label"]), n["id"]))
        seeds = [(n["id"], 1.0, "exact_phrase") for n in matches[:6]]
        cosine = self.concept_vectors @ vector
        if not seeds:
            seeds = [(self.concept_ids[i], float(cosine[i]), "embedding_alignment") for i in top_indices(cosine, 2) if cosine[i] >= 0.45]
        paths = {}
        frontier = [(node, weight, [], node, alignment) for node, weight, alignment in seeds]
        max_hops = self.cfg["graph_max_hops"] if max_hops is None else max_hops
        for depth in range(max_hops + 1):
            following = []
            for node, weight, edges, seed, alignment in frontier:
                current = paths.get(node)
                if current and current["weight"] >= weight:
                    continue
                paths[node] = {"concept_id": node, "label": self.graph.nodes[node]["label"], "seed": seed,
                               "seed_alignment": alignment, "hops": depth, "weight": weight, "edges": edges}
                if depth == max_hops:
                    continue
                for target, edge, direction in self.graph.adjacency[node]:
                    position = self.concept_ids.index(target)
                    if gate and cosine[position] < self.cfg["graph_semantic_gate"]:
                        continue
                    factor = 0.88 if edge["relation"] in EQUIVALENT else 0.58
                    following.append((target, weight * factor, edges + [{**edge, "traversal": direction}], seed, alignment))
            frontier = sorted(following, key=lambda item: (-item[1], item[0]))[:self.cfg["graph_max_concepts"]]
        return sorted(paths.values(), key=lambda p: (-p["weight"], p["concept_id"]))[:self.cfg["graph_max_concepts"]]

    def search(self, query, method="graph", top_k=10, candidate_budget=None, reference_year=None):
        if method not in METHODS:
            from .optimization import OPT_METHODS, search
            if method in OPT_METHODS:
                return search(self, query, method, top_k, candidate_budget, reference_year)
            raise ValueError("Unknown retrieval method")
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")
        started = time.perf_counter()
        intent = self.understand(query, reference_year)
        text = intent["retrieval_query"]
        vector = self.query_vector(text)
        budget = candidate_budget or self.cfg["candidate_budget"]
        if not 10 <= budget <= 500:
            raise ValueError("candidate budget must be 10..500")
        bm25, dense = self.lexical.score(text), self.paper_vectors @ vector
        eligible = np.array([not rejection_reasons(p, intent) for p in self.papers])
        def order(values, count=budget, positive=False):
            mask = eligible & (np.asarray(values) > 0) if positive else eligible
            return [i for i in top_indices(np.where(mask, values, -np.inf), len(values)) if mask[i]][:count]
        rrf = np.zeros(len(self.papers))
        for values in (bm25, dense):
            for rank, index in enumerate(order(values, positive=True), 1):
                rrf[index] += 1 / (self.cfg["rrf_k"] + rank)
        graph_scores = np.zeros(len(self.papers))
        evidence = defaultdict(list)
        paths = []
        if method.startswith("graph"):
            paths = self.graph_paths(text, vector, max_hops=1 if method == "graph_onehop" else None, gate=method != "graph_no_gate")
            lookup = {p["concept_id"]: p for p in paths}
            for index, paper in enumerate(self.papers):
                if method != "graph_no_gate" and dense[index] < self.cfg["graph_semantic_gate"]:
                    continue
                for link in paper["concept_links"]:
                    path = lookup.get(link["concept_id"])
                    if path:
                        idf = math.log(1 + len(self.papers) / (1 + self.concept_df[link["concept_id"]]))
                        value = path["weight"] * link["confidence"] * idf
                        graph_scores[index] += value
                        evidence[index].append({**path, "paper_alignment": link, "contribution": round(value, 6)})
        if method == "bm25":
            final = bm25
        elif method == "dense":
            final = dense
        elif method == "expansion":
            plan = self.graph.plan(text, read_json(self.root / "config.json")) if len(text) <= 300 else {"searches": []}
            final = rrf.copy()
            for expansion in plan["searches"][1:]:
                for rank, index in enumerate(order(self.lexical.score(text + " " + expansion["keyword"]), positive=True), 1):
                    final[index] += expansion["weight"] / (self.cfg["rrf_k"] + rank)
        else:
            final = (1 - self.cfg["graph_weight"]) * normalized(rrf) + self.cfg["graph_weight"] * normalized(graph_scores) if method.startswith("graph") else normalized(rrf)
        candidates = order(final, positive=method == "bm25")
        if method == "graph_no_rerank":
            candidates.sort(key=lambda i: (-rrf[i], self.papers[i]["paper_id"]))
            final = normalized(rrf)
        results = []
        for index in candidates:
            p = self.papers[index]
            results.append({**{k: p[k] for k in ("paper_id", "key", "title", "year", "doi", "url", "abstract", "authors", "institutions", "publication_date", "cited_by_count", "concept_links", "fulltext_pages")},
                            "score": round(float(final[index]), 8), "scores": {"bm25": round(float(bm25[index]), 6), "dense_cosine": round(float(dense[index]), 6), "hybrid_rrf": round(float(rrf[index]), 8), "graph": round(float(graph_scores[index]), 6)},
                            "graph_paths": sorted(evidence[index], key=lambda e: -e["contribution"])[:4]})
        results = sort_candidates(results, intent)
        for rank, paper in enumerate(results, 1):
            paper["rank"] = rank
        limit = intent["limit"] or top_k
        return {"query": query, "method": method, "encoder": self.backend, "intent": intent, "candidate_budget": budget,
                "eligible_papers": int(eligible.sum()), "candidate_count": len(candidates), "results": results[:limit],
                "all_candidates": results, "concept_paths": paths, "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "scope": "Fixed local corpus; graph paths explain retrieval and do not prove factual claims."}

    def evidence(self, search_result, max_chunks=None, max_chars=None):
        max_chunks = max_chunks or self.cfg["evidence_max_chunks"]
        max_chars = max_chars or self.cfg["evidence_max_chars"]
        query = search_result["intent"]["retrieval_query"]
        vector = self.query_vector(query)
        dense, lexical = self.chunk_vectors @ vector, normalized(self.chunk_lexical.score(query))
        chunk_scores = 0.75 * dense + 0.25 * lexical
        available = []
        for paper in search_result["results"]:
            indices = self.chunks_by_paper[paper["paper_id"]]
            ordered = sorted(indices, key=lambda i: (-chunk_scores[i], self.chunks[i]["chunk_id"]))
            # Explanation/comparison needs a paper overview as well as a detail passage.
            if search_result["intent"]["task"] in ("explain", "compare"):
                abstracts = [i for i in ordered if self.chunks[i]["source_type"] == "abstract"]
                if abstracts:
                    overview = abstracts[0]
                    ordered = [overview] + [i for i in ordered if i != overview]
            for index in ordered[:self.cfg["evidence_max_per_paper"]]:
                available.append((index, float(chunk_scores[index]), paper))
        available.sort(key=lambda item: (-item[1], item[2]["rank"], self.chunks[item[0]]["chunk_id"]))
        chosen, length, per_paper, seen_text = [], 0, Counter(), []
        for index, score, paper in available:
            chunk = self.chunks[index]
            wordset = set(tokens(chunk["text"]))
            if any(len(wordset & other) / max(1, len(wordset | other)) > 0.85 for other in seen_text):
                continue
            if length + len(chunk["text"]) > max_chars:
                continue
            if per_paper[paper["paper_id"]] >= self.cfg["evidence_max_per_paper"]:
                continue
            chosen.append({**chunk, "citation_id": "S" + str(len(chosen) + 1), "title": paper["title"], "year": paper["year"],
                           "doi": paper["doi"], "url": paper["url"], "score": round(score, 6)})
            per_paper[paper["paper_id"]] += 1
            length += len(chunk["text"])
            seen_text.append(wordset)
            if len(chosen) >= max_chunks:
                break
        return chosen
