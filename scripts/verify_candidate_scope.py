"""Independently check candidate nesting, fixed score provenance, ranks and metrics."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scholargraph.common import read_json, read_jsonl, sha256
from scholargraph.evaluation import paired_bootstrap
from scholargraph.reranking import digest
from scripts.experiment_candidate_scope import CORPUS, DATA, OUT, SCOPES, ce_rank, scope_metrics, score_identity


def verify():
    manifest = read_json(OUT / "artifact_manifest.json")
    for name, expected in manifest["files_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError("Candidate-scope artifact checksum mismatch: " + name)
    protocol = read_json(DATA / "protocol.json")
    for name, expected in protocol["inputs_sha256"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError("Candidate-scope input checksum mismatch: " + name)
    summary = read_json(OUT / "summary.json")
    if summary["protocol_sha256"] != sha256(DATA / "protocol.json") or summary["script_sha256"] != sha256(ROOT / "scripts/experiment_candidate_scope.py"):
        raise ValueError("Candidate-scope protocol/script changed")
    if summary["graph_weight"] != 0 or summary["application_default_changed"]:
        raise ValueError("Controlled experiment changed graph or application settings")
    papers = {p["paper_id"]: p for p in read_jsonl(CORPUS / "papers.jsonl")}
    qrels = read_json(CORPUS / "qrels.json")
    queries = [c for c in read_json(CORPUS / "queries.json") if qrels.get(c["id"])]
    archived = read_json(ROOT / "results/optimization/cisi/runs.json")
    recomputed = {scope: [] for scope, _ in SCOPES}
    displacement = {scope: {"entrants": 0, "entrants_known_relevant": 0, "entrants_unlisted": 0,
                            "displaced_known_relevant": 0} for scope, _ in SCOPES[1:]}
    for case in queries:
        qid = case["id"]
        result = read_json(OUT / "queries" / (qid + ".json"))
        if summary["query_output_sha256"][qid] != sha256(OUT / "queries" / (qid + ".json")):
            raise ValueError("Per-query result hash mismatch")
        input_path = ROOT / result["input_file"]
        record = read_json(input_path)
        if result["input_sha256"] != sha256(input_path) or record["input_sha256"] != digest(record["input"]):
            raise ValueError("Candidate input identity mismatch")
        if record["context"] != {"query_id": qid, "query": case["query"], "protocol_sha256": sha256(DATA / "protocol.json")}:
            raise ValueError("Candidate input refers to a different query/protocol")
        master = record["input"]["master_order"]
        if len(master) != 1460 or len(set(master)) != 1460 or set(master) != set(papers):
            raise ValueError("Full pool is not the exact full corpus")
        old_path = ROOT / "results/optimization/cisi/features" / (qid + ".json")
        old = read_json(old_path)["features"]
        if master[:80] != old["ids"] or record["input"]["baseline_feature_sha256"] != sha256(old_path):
            raise ValueError("Original 80 candidates were changed")
        original_identity = score_identity(case["query"], [papers[pid] for pid in master[:80]])
        original_cache_path = ROOT / "data/research/optimization/cross_encoder_scores/cisi" / (digest(original_identity) + ".json")
        original_cache = read_json(original_cache_path)
        if (original_cache["inputs"] != original_identity or original_cache["scores"] != old["ce"]
                or original_cache["scores_sha256"] != digest(original_cache["scores"])):
            raise ValueError("Original logits differ from the same-model raw score archive")
        cache_path = ROOT / result["additional_score_cache"]
        cache = read_json(cache_path)
        identity = score_identity(case["query"], [papers[pid] for pid in master[80:]])
        if cache["inputs"] != identity or cache_path.stem != digest(identity) or sha256(cache_path) != result["additional_score_sha256"]:
            raise ValueError("CE score inputs do not match the preserved corpus")
        if cache["scores_sha256"] != digest(cache["scores"]):
            raise ValueError("CE scores were altered")
        values = np.asarray(old["ce"] + cache["scores"], dtype=np.float64)
        if values.shape != (1460,) or not np.isfinite(values).all():
            raise ValueError("Invalid fixed score array")
        previous = set()
        for scope, budget in SCOPES:
            pool = master[:budget or len(master)]
            if not previous <= set(pool):
                raise ValueError("Candidate pools are not nested")
            previous = set(pool)
            ranking = ce_rank(pool, values[:len(pool)])
            run = result["scopes"][scope]
            if ranking != run["top10"]:
                raise ValueError("Reported ranking differs from the shared CE scores")
            if scope == "ce_80" and ranking != archived[qid]["cross_encoder"]:
                raise ValueError("Baseline no longer reproduces the archived result")
            metrics = scope_metrics(pool, ranking, qrels[qid])
            for field, value in metrics.items():
                if abs(value - run["metrics"][field]) > 1e-12:
                    raise ValueError("Per-query metric mismatch: " + field)
            recomputed[scope].append(metrics)
            if scope != "ce_80":
                original_top10 = archived[qid]["cross_encoder"]
                entrants = set(ranking) - set(original_top10)
                departures = set(original_top10) - set(ranking)
                if entrants & set(master[:80]):
                    raise ValueError("Adding fixed-score candidates promoted an old non-Top-10 document")
                added = sum(qrels[qid].get(pid, 0) == 2 for pid in entrants)
                lost = sum(qrels[qid].get(pid, 0) == 2 for pid in departures)
                baseline_precision = recomputed["ce_80"][-1]["precision10"]
                if abs(metrics["precision10"] - baseline_precision - (added - lost) / 10) > 1e-12:
                    raise ValueError("Precision change does not match Top-10 displacement")
                displacement[scope]["entrants"] += len(entrants)
                displacement[scope]["entrants_known_relevant"] += added
                displacement[scope]["entrants_unlisted"] += len(entrants) - added
                displacement[scope]["displaced_known_relevant"] += lost
    for scope, measurements in recomputed.items():
        for field, value in summary["aggregates"][scope].items():
            if abs(float(np.mean([m[field] for m in measurements])) - value) > 1e-12:
                raise ValueError("Aggregate metric mismatch")
        if scope != "ce_80":
            for field in ("ndcg10", "precision10"):
                expected = paired_bootstrap([m[field] - b[field] for m, b in zip(measurements, recomputed["ce_80"])])
                if expected != summary["paired_vs_80"][scope + "_vs_ce_80"][field]:
                    raise ValueError("Paired bootstrap mismatch")
    with (OUT / "metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        if len(list(csv.DictReader(stream))) != len(queries) * 4:
            raise ValueError("Incomplete metrics CSV")
    return {"verified": True, "queries": len(queries), "papers": len(papers), "scopes": 4,
            "new_ce_scores": len(queries) * (len(papers) - 80), "baseline_rankings_exactly_replayed": len(queries),
            "original_raw_scores_verified": len(queries) * 80,
            "nested_pool_checks": len(queries) * 4, "metrics_and_paired_intervals_recomputed": True,
            "top10_displacement_vs_80": displacement}


if __name__ == "__main__":
    import json
    print(json.dumps(verify(), indent=2))
