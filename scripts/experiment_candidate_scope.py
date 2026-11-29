"""Controlled CISI candidate expansion: frozen CE scores on nested 80/200/500/all pools."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scholargraph.common import read_json, read_jsonl, sha256, write_json
from scholargraph.evaluation import dcg, paired_bootstrap, retrieval_metrics, write_csv
from scholargraph.reranking import Reranker, digest, settings
from scholargraph.retrieval import BM25, top_indices

CORPUS = ROOT / "data/benchmarks/cisi"
DATA = ROOT / "data/experiments/cisi_candidate_scope"
OUT = ROOT / "results/experiments/cisi_candidate_scope"
SCOPES = (("ce_80", 80), ("ce_200", 200), ("ce_500", 500), ("ce_all", None))


def rrf_order(ids, lexical, dense, *, lane_budget, limit=None):
    """Same positive-vote RRF convention as the frozen retriever; no judgments."""
    lexical, dense = np.asarray(lexical), np.asarray(dense)
    if lexical.shape != (len(ids),) or dense.shape != (len(ids),):
        raise ValueError("Retrieval score arrays do not match corpus IDs")
    if not np.isfinite(lexical).all() or not np.isfinite(dense).all():
        raise ValueError("Nonfinite retrieval scores")
    fusion = np.zeros(len(ids), dtype=np.float64)
    for values in (lexical, dense):
        order = [i for i in top_indices(values, len(ids)) if values[i] > 0][:lane_budget]
        for rank, index in enumerate(order, 1):
            fusion[index] += 1 / (60 + rank)
    indices = [i for i in top_indices(fusion, len(ids)) if fusion[i] > 0]
    return [ids[i] for i in (indices[:limit] if limit is not None else indices)]


def nested_order(anchor, expansion, universe):
    if len(set(universe)) != len(universe) or len(set(anchor)) != len(anchor):
        raise ValueError("Duplicate corpus or anchor IDs")
    allowed = set(universe)
    if not set(anchor) <= allowed or not set(expansion) <= allowed:
        raise ValueError("Candidate IDs are outside the corpus")
    result, seen = [], set()
    for pid in (*anchor, *expansion, *universe):
        if pid not in seen:
            result.append(pid)
            seen.add(pid)
    return result


def ce_rank(ids, values, k=10):
    values = np.asarray(values, dtype=np.float64)
    if values.shape != (len(ids),) or not np.isfinite(values).all() or len(set(ids)) != len(ids):
        raise ValueError("Invalid CE score map")
    # Match the archived pure-CE scoring transform and CISI key tie-break.
    scores = 1 / (1 + np.exp(-np.clip(values, -60, 60)))
    order = sorted(range(len(ids)), key=lambda i: (-float(scores[i]), ids[i]))[:k]
    return [ids[i] for i in order]


def scope_metrics(pool, ranking, qrels):
    result = retrieval_metrics(ranking, qrels)
    relevant = {pid for pid, grade in qrels.items() if grade == 2}
    found = len(set(pool) & relevant)
    ideal = dcg(sorted(qrels.values(), reverse=True)[:10])
    oracle = dcg(sorted([qrels.get(pid, 0) for pid in pool], reverse=True)[:10])
    return {"ndcg10": result["pooled_ndcg10"], "precision10": result["precision10_grade2"],
            "mrr10": result["mrr10_grade2"], "recall10": result["pooled_recall10_grade2"],
            "candidate_count": len(pool), "known_relevant_in_pool": found, "known_relevant_total": len(relevant),
            "candidate_recall": found / len(relevant) if relevant else 0.0,
            "oracle_precision10": min(10, found) / 10,
            "oracle_ndcg10": oracle / ideal if ideal else 0.0}


def score_identity(query, papers):
    return {"spec": settings(ROOT), "query": query, "documents": [
        {"paper_id": p["paper_id"], "text_sha256": hashlib.sha256((p["title"] + "\n" + p["abstract"]).encode("utf-8")).hexdigest()}
        for p in papers]}


def protocol():
    names = ["data/benchmarks/cisi/corpus_manifest.json", "data/benchmarks/cisi/queries.json",
        "data/benchmarks/cisi/qrels.json", "data/benchmarks/cisi/papers.jsonl",
        "data/benchmarks/cisi/index/manifest.json", "data/benchmarks/cisi/index/papers.npy",
        "research_config.json", "optimization_config.json", "search_profile.json",
        "data/research/optimization/reranker_manifest.json", "results/optimization/cisi/runs.json",
        "scholargraph/retrieval.py", "scholargraph/reranking.py"]
    names += [p.relative_to(ROOT).as_posix() for p in sorted((ROOT / "results/optimization/cisi/features").glob("*.json"))]
    value = {"schema_version": 1, "dataset": "CISI", "queries": "All 76 queries with original upstream positive qrels, verbatim W text",
        "scope": "Exploratory diagnosis on an already inspected collection; no parameter tuning or new held-out claim",
        "candidate_policy": "Retain the exact archived 80 candidates, append remaining positive-vote full-corpus equal-RRF candidates, then any remaining corpus IDs. Prefixes of 80/200/500/all are strictly nested.",
        "rrf": {"constant": 60, "positive_only": True, "expansion_lane_budget": 1460},
        "reranker": settings(ROOT), "graph_weight": 0.0, "retrieval_prior_weight": 0.0,
        "score_policy": "Reuse the archived 80 raw CE logits; compute every remaining query/document logit once and share the same score map across all four scopes. Never use qrels to retrieve or rank.",
        "comparisons": [name for name, _ in SCOPES], "selection": "Report all scopes; do not change the application default",
        "inputs_sha256": {name: sha256(ROOT / name) for name in names}}
    path = DATA / "protocol.json"
    if path.exists() and read_json(path) != value:
        raise ValueError("Candidate-scope protocol/input mismatch; use a separate experiment directory")
    write_json(path, value)
    return value


def prepare_inputs(papers, queries, *, mode):
    ids = [p["paper_id"] for p in papers]
    index = read_json(CORPUS / "index/manifest.json")
    if ids != index["paper_ids"]:
        raise ValueError("CISI paper IDs differ from the frozen index")
    vectors = np.load(CORPUS / "index/papers.npy", allow_pickle=False)
    lexical = BM25([((p["title"] + " ") * 3) + p["abstract"] for p in papers])
    encoder, inputs = None, {}
    for case in queries:
        baseline_path = ROOT / "results/optimization/cisi/features" / (case["id"] + ".json")
        baseline = read_json(baseline_path)
        if baseline["features_sha256"] != digest(baseline["features"]):
            raise ValueError("Archived candidate features failed integrity validation")
        feature = baseline["features"]
        if feature["query"] != case["query"] or len(feature["ids"]) != 80:
            raise ValueError("Unexpected archived baseline query or candidate count")
        context = {"query_id": case["id"], "query": case["query"], "protocol_sha256": sha256(DATA / "protocol.json")}
        path = DATA / "inputs" / (case["id"] + ".json")
        if path.exists():
            record = read_json(path)
            if record["context"] != context or record["input_sha256"] != digest(record["input"]):
                raise ValueError("Candidate input record failed integrity validation")
            item = record["input"]
            vector = np.asarray(item["query_vector"], dtype=np.float32)
        else:
            if mode == "replay":
                raise ValueError("No saved candidate input for query " + case["id"])
            if encoder is None:
                from scholargraph.embeddings import Encoder
                encoder = Encoder(ROOT)
            vector = encoder.encode([case["query"]])[0]
            item = None
        if vector.shape != (vectors.shape[1],) or not np.isfinite(vector).all():
            raise ValueError("Invalid saved query vector")
        bm25, dense = lexical.score(case["query"]), vectors @ vector
        anchor = rrf_order(ids, bm25, dense, lane_budget=80, limit=80)
        if anchor != feature["ids"]:
            raise ValueError("Recomputed original 80-candidate pool differs from archive: " + case["id"])
        full = rrf_order(ids, bm25, dense, lane_budget=len(ids))
        master = nested_order(anchor, full, ids)
        expected = {"query_vector": vector.tolist(), "master_order": master,
                    "baseline_feature_sha256": sha256(baseline_path)}
        if item is not None and item != expected:
            raise ValueError("Saved nested pool differs from recomputed retrieval")
        write_json(path, {"context": context, "input": expected, "input_sha256": digest(expected)})
        inputs[case["id"]] = {"master": master, "anchor_logits": feature["ce"], "input_file": path}
    # Avoid keeping the embedding model on GPU during the much larger CE run.
    del encoder
    gc.collect()
    if mode != "replay":
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return inputs


def evaluate_query(case, inputs, papers_by_id, reranker, qrels, archived_runs, *, mode):
    master, original = inputs["master"], inputs["anchor_logits"]
    remaining = [papers_by_id[pid] for pid in master[80:]]
    identity = score_identity(case["query"], remaining)
    score_key = digest(identity)
    cache = DATA / "scores" / (score_key + ".json")
    if mode == "replay" and not cache.exists():
        raise ValueError("No saved additional CE scores for query " + case["id"])
    scores = reranker.score(case["query"], remaining, record_dir=DATA / "scores")
    logits = np.concatenate([np.asarray(original, dtype=np.float64), scores])
    if ce_rank(master[:80], logits[:80]) != archived_runs[case["id"]]["cross_encoder"]:
        raise ValueError("80-candidate baseline failed exact ranking replay: " + case["id"])
    record = {"query_id": case["id"], "query": case["query"], "input_file": inputs["input_file"].relative_to(ROOT).as_posix(),
              "input_sha256": sha256(inputs["input_file"]), "additional_score_cache": cache.relative_to(ROOT).as_posix(),
              "additional_score_sha256": sha256(cache), "scopes": {}}
    for name, budget in SCOPES:
        count = budget or len(master)
        pool = master[:count]
        ranking = ce_rank(pool, logits[:count])
        record["scopes"][name] = {"top10": ranking, "metrics": scope_metrics(pool, ranking, qrels[case["id"]])}
    write_json(OUT / "queries" / (case["id"] + ".json"), record)
    return record


def summarize(records, papers_by_id):
    fields = ("ndcg10", "precision10", "mrr10", "recall10", "candidate_recall", "oracle_precision10", "oracle_ndcg10")
    rows, ranks = [], []
    for record in records:
        for scope, run in record["scopes"].items():
            rows.append({"query_id": record["query_id"], "scope": scope, **run["metrics"]})
            ranks.extend({"query_id": record["query_id"], "scope": scope, "rank": rank, "paper_id": pid}
                         for rank, pid in enumerate(run["top10"], 1))
    aggregates = {scope: {field: float(np.mean([r[field] for r in rows if r["scope"] == scope])) for field in fields}
                  for scope, _ in SCOPES}
    pairs = {}
    for scope, _ in SCOPES[1:]:
        pairs[scope + "_vs_ce_80"] = {field: paired_bootstrap([
            record["scopes"][scope]["metrics"][field] - record["scopes"]["ce_80"]["metrics"][field] for record in records])
            for field in ("ndcg10", "precision10")}
    summary = {"schema_version": 1, "dataset": "CISI", "queries": len(records), "papers": len(papers_by_id),
        "scope": "Already inspected external collection; candidate-scope diagnosis, not independent validation or parameter selection",
        "judgments": "Original upstream positive CISI qrels; unlisted documents score zero under the collection protocol",
        "candidate_policy": read_json(DATA / "protocol.json")["candidate_policy"], "graph_weight": 0.0,
        "reranker": settings(ROOT), "baseline_ranking_exactly_replayed": True,
        "baseline_score_source": "Archived pure-CE 80-candidate logits, shared unchanged across all scopes",
        "new_scored_pairs": len(records) * (len(papers_by_id) - 80), "total_unique_pairs": len(records) * len(papers_by_id),
        "aggregates": aggregates, "paired_vs_80": pairs, "application_default_changed": False,
        "protocol_sha256": sha256(DATA / "protocol.json"), "script_sha256": sha256(Path(__file__)),
        "query_output_sha256": {r["query_id"]: sha256(OUT / "queries" / (r["query_id"] + ".json")) for r in records}}
    write_csv(OUT / "metrics.csv", rows)
    write_csv(OUT / "run.csv", ranks)
    write_json(OUT / "summary.json", summary)
    ordered = sorted(records, key=lambda r: r["scopes"]["ce_all"]["metrics"]["ndcg10"] - r["scopes"]["ce_80"]["metrics"]["ndcg10"])
    cases = []
    for record in [*ordered[:3], *ordered[-3:]]:
        cases.append({"query_id": record["query_id"], "query": record["query"],
            "delta_ndcg10": record["scopes"]["ce_all"]["metrics"]["ndcg10"] - record["scopes"]["ce_80"]["metrics"]["ndcg10"],
            "results": {scope: [{"paper_id": pid, "title": papers_by_id[pid]["title"]} for pid in record["scopes"][scope]["top10"][:5]]
                        for scope in ("ce_80", "ce_all")}})
    write_json(OUT / "case_studies.json", {"policy": "Three worst and three best full-pool changes; not selected for positive-only presentation", "cases": cases})
    print(json.dumps({"aggregates": aggregates, "paired_vs_80": pairs}, indent=2), flush=True)
    return summary


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auto", "replay"), default="auto")
    args = parser.parse_args()
    protocol()
    if args.mode == "auto":
        import torch
        write_json(DATA / "inference_runtime.json", {"python": platform.python_version(),
            "torch": torch.__version__, "transformers": importlib.metadata.version("transformers"),
            "sentence_transformers": importlib.metadata.version("sentence-transformers"),
            "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "dtype": "float16" if torch.cuda.is_available() else "float32", "batch_size": read_json(ROOT / "optimization_config.json")["reranker_batch_size"]})
    papers = read_jsonl(CORPUS / "papers.jsonl")
    qrels = read_json(CORPUS / "qrels.json")
    queries = [q for q in read_json(CORPUS / "queries.json") if qrels.get(q["id"])]
    if len(papers) != 1460 or len(queries) != 76:
        raise ValueError("Unexpected CISI corpus/query counts")
    inputs = prepare_inputs(papers, queries, mode=args.mode)
    papers_by_id = {p["paper_id"]: p for p in papers}
    archived_runs = read_json(ROOT / "results/optimization/cisi/runs.json")
    reranker, records = Reranker(ROOT), []
    for number, case in enumerate(queries, 1):
        record = evaluate_query(case, inputs[case["id"]], papers_by_id, reranker, qrels, archived_runs, mode=args.mode)
        records.append(record)
        scores = {name: round(run["metrics"]["ndcg10"], 4) for name, run in record["scopes"].items()}
        print(f"CISI {number}/76 query {case['id']} completed: {scores}", flush=True)
        write_json(OUT / "progress.json", {"completed": len(records), "queries": 76, "last_query": case["id"]})
    summarize(records, papers_by_id)
    files = list(DATA.rglob("*.json")) + list(OUT.rglob("*.json")) + list(OUT.glob("*.csv")) + [Path(__file__)]
    manifest = OUT / "artifact_manifest.json"
    write_json(manifest, {"files_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(files)) if p != manifest}})


if __name__ == "__main__":
    main()
