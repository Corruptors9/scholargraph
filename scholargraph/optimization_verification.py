"""Validate frozen selection, shared candidate pools, real score and label records."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from .common import read_json, read_jsonl, sha256
from .generation import normalize_quote
from .optimization import load_profile
from .reranking import digest, settings


def verify_optimization(root):
    base, out = root / "data/research/optimization", root / "results/optimization"
    if not (root / "search_profile.json").exists():
        return {"optimization_profile": False}
    artifact_manifest = out / "artifact_manifest.json"
    if artifact_manifest.exists():
        for name, expected in read_json(artifact_manifest)["files_sha256"].items():
            if sha256(root / name) != expected:
                raise ValueError("Optimization artifact checksum mismatch: " + name)
    profile = load_profile(root)
    protocol = read_json(base / "protocol.json")
    protocol_hash = sha256(base / "protocol.json")
    if profile["protocol_sha256"] != protocol_hash:
        raise ValueError("Selected profile refers to a different frozen protocol")
    for name, expected in protocol["algorithm_sha256"].items():
        if sha256(root / name) != expected:
            raise ValueError("Optimization algorithm differs from the frozen experiment")
    if sha256(base / "confirmation_queries.json") != protocol["confirmation_queries_sha256"]:
        raise ValueError("Confirmation queries were changed after freezing")
    if sha256(root / "data/research/relevance_labels_sbert.jsonl") != protocol["original_labels_sha256"]:
        raise ValueError("Original relevance labels changed")
    dev_ids = {c["id"] for c in read_json(root / "data/research/retrieval_queries.json") if c["split"] == "dev"}
    if set(profile["selection"]["queries"]) != dev_ids or profile["selection"]["test_or_confirmation_tuning"]:
        raise ValueError("Profile was not selected exclusively on the fixed development queries")
    methods = profile["methods"]
    if methods["weighted"]["lexical_weight"] != methods["graph_guarded"]["lexical_weight"] or any(
        methods["cross_encoder"].get(key) != methods["graph_cross_encoder"].get(key) for key in ("lexical_weight", "prior_weight")):
        raise ValueError("Graph ablations do not share baseline fusion parameters")
    manifest = read_json(base / "reranker_manifest.json")
    if manifest["spec"] != settings(root) or "model.safetensors" not in manifest["files"]:
        raise ValueError("Reranker provenance differs from configuration")
    paper_maps = {"local": {p["paper_id"]: p for p in read_jsonl(root / "data/research/papers.jsonl")},
                  "cisi": {p["paper_id"]: p for p in read_jsonl(root / "data/benchmarks/cisi/papers.jsonl")}}
    queries = {c["id"]: c["query"] for c in read_json(root / "data/research/retrieval_queries.json") + read_json(base / "confirmation_queries.json")}
    labels = read_jsonl(base / "relevance_labels.jsonl")
    seen, qrels = set(), {}
    for row in labels:
        key = (row["query_id"], row["paper_id"])
        if key in seen or key[0] not in queries or key[1] not in paper_maps["local"] or type(row["relevance"]) is not int or row["relevance"] not in (0, 1, 2):
            raise ValueError("Invalid/duplicate optimization label")
        seen.add(key)
        paper = paper_maps["local"][key[1]]
        quote = normalize_quote(row["evidence"])
        if row["relevance"] and (len(quote) < 8 or quote not in normalize_quote(paper["title"] + " " + paper["abstract"])):
            raise ValueError("Optimization label has no exact source evidence")
        cache = root / "data/research/llm_cache" / (row["response_cache_key"] + ".json")
        request = read_json(cache)["request"]["body"]["messages"]
        payload = json.loads(request[1]["content"])
        supplied = [d for d in payload["documents"] if d["title"] == paper["title"]]
        if payload["query"] != queries[key[0]] or not supplied:
            raise ValueError("Label response cache does not match query or paper")
        if row["relevance"] and not any(quote in normalize_quote(d["title"] + " " + d["abstract"]) for d in supplied):
            raise ValueError("Label quote was not in the actual model request")
        qrels.setdefault(key[0], {})[key[1]] = row["relevance"]
    development = sorted([r for r in labels if r["query_id"] in dev_ids], key=lambda r: (r["query_id"], r["paper_id"]))
    if digest(development) != profile["development_labels_sha256"]:
        raise ValueError("Development labels changed after selecting the profile")
    score_records = 0
    for path in (base / "cross_encoder_scores").glob("*/*.json"):
        record = read_json(path)
        inputs, values = record["inputs"], np.asarray(record["scores"])
        if path.stem != digest(inputs) or inputs["spec"] != settings(root) or record["scores_sha256"] != digest(record["scores"]):
            raise ValueError("Cross-encoder input or score checksum mismatch")
        if values.shape != (len(inputs["documents"]),) or not np.isfinite(values).all():
            raise ValueError("Invalid cross-encoder score array")
        papers = paper_maps["cisi" if path.parent.name == "cisi" else "local"]
        for doc in inputs["documents"]:
            paper = papers[doc["paper_id"]]
            text = paper["title"] + "\n" + paper["abstract"]
            if hashlib.sha256(text.encode("utf-8")).hexdigest() != doc["text_sha256"]:
                raise ValueError("Cross-encoder input differs from preserved scholarly content")
        score_records += 1
    evaluated = {}
    for path in out.glob("*/summary.json"):
        summary, dataset = read_json(path), path.parent.name
        runs = read_json(path.parent / "runs.json")
        if summary["run_sha256"] != digest(runs) or summary["profile_sha256"] != sha256(root / "search_profile.json") or summary["protocol_sha256"] != protocol_hash:
            raise ValueError("Optimization result/profile/protocol checksum mismatch")
        source = read_json(root / "data/benchmarks/cisi/qrels.json") if dataset == "cisi" else qrels
        used_qrels = {qid: source.get(qid, {}) for qid in runs}
        if summary["qrels_sha256"] != digest(used_qrels):
            raise ValueError("Optimization summary uses different judgments")
        for qid, methods_run in runs.items():
            if qid in summary.get("unsupported_queries", {}):
                if any(methods_run.values()):
                    raise ValueError("Unsupported query was not handled uniformly")
                continue
            record = read_json(path.parent / "features" / (qid + ".json"))
            features = record["features"]
            if record["features_sha256"] != digest(features) or record["context"]["protocol"] != protocol_hash:
                raise ValueError("Optimization features are stale or corrupted")
            pool = set(features["ids"])
            for method in ("pool_hybrid", "weighted", "graph_guarded", "cross_encoder", "graph_cross_encoder", "optimized"):
                ids = methods_run[method]
                if len(set(ids)) != len(ids) or not set(ids) <= pool:
                    raise ValueError("Quality ablation changed the shared candidate pool")
            if dataset != "cisi" and any((qid, pid) not in seen for ids in methods_run.values() for pid in ids):
                raise ValueError("A reported local Top10 result has no judgment")
        evaluated[dataset] = summary["queries"]
    return {"optimization_profile": True, "optimization_labels": len(labels), "checksummed_reranker_score_batches": score_records,
            "optimization_query_sets": evaluated}
