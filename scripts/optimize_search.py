"""Reproducible quality experiments; select on dev, freeze, then evaluate once."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scholargraph.common import read_json, read_jsonl, sha256, write_json, write_jsonl
from scholargraph.evaluation import label_pool, paired_bootstrap, retrieval_metrics, write_csv
from scholargraph.generation import LLMClient
from scholargraph.optimization import Prepared, grid, load_profile, prepare, profile_inputs, ranked
from scholargraph.reranking import digest
from scholargraph.retrieval import Retriever

BASE = ROOT / "data/research/optimization"
OUT = ROOT / "results/optimization"
ORIGINAL = ("bm25", "dense", "hybrid", "graph")
FAMILIES = ("weighted", "graph_guarded", "cross_encoder", "graph_cross_encoder")


def freeze_protocol():
    protocol = {"inputs_sha256": profile_inputs(ROOT),
        "confirmation_queries_sha256": sha256(BASE / "confirmation_queries.json"),
        "original_labels_sha256": sha256(ROOT / "data/research/relevance_labels_sbert.jsonl"),
        "algorithm_sha256": {name: sha256(ROOT / name) for name in ("scholargraph/optimization.py", "scholargraph/reranking.py")},
        "grid": grid(ROOT), "candidate_budget": 80, "new_queries": 20,
        "selection": "Only the original 10 development queries may select ranking parameters or the default method.",
        "regression": "The original 20 test questions and CISI have already been inspected; they are regression checks.",
        "confirmation": "Additional author-designed questions frozen before development results, not independent user samples or human gold.",
        "labels": "Re-use the unchanged original blinded labels; label all missing dev pool documents. Only after freezing selection, extend pools for evaluated methods on regression and confirmation. All local reported Top10 results must be judged.",
        "original_results": "Preserve results/research and results/benchmarks; re-score baselines against the same expanded pool for local comparisons."}
    path = BASE / "protocol.json"
    if path.exists() and read_json(path) != protocol:
        raise ValueError("Frozen optimization protocol differs from inputs/algorithm; do not silently reuse this experiment")
    write_json(path, protocol)
    return protocol


def preparation(retriever, case, dataset):
    context = {"query": case["query"], "corpus": retriever.index_manifest["corpus_manifest_sha256"],
               "protocol": sha256(BASE / "protocol.json")}
    path = OUT / dataset / "features" / (case["id"] + ".json")
    if path.exists():
        record = read_json(path)
        if record["context"] != context or record["features_sha256"] != digest(record["features"]):
            raise ValueError("Saved experiment features are stale or damaged")
        value = record["features"]
        for key in ("lexical", "dense", "bm25", "dense_cosine", "graph", "ce"):
            value[key] = np.asarray(value[key], dtype=np.float64) if value[key] is not None else None
        return Prepared(**value)
    prepared = prepare(retriever, case["query"], budget=80, cross_encoder=True,
                       record_dir=BASE / "cross_encoder_scores" / dataset)
    value = asdict(prepared)
    for key, item in value.items():
        if isinstance(item, np.ndarray):
            value[key] = item.tolist()
    write_json(path, {"context": context, "features": value, "features_sha256": digest(value)})
    print(dataset + " " + case["id"] + " candidate scores completed", flush=True)
    return prepared


def labels_for(retriever, cases, pools, *, label=False, mode="auto"):
    path = BASE / "relevance_labels.jsonl"
    labels = read_jsonl(path) if path.exists() else read_jsonl(ROOT / "data/research/relevance_labels_sbert.jsonl")
    known = {(row["query_id"], row["paper_id"]): row for row in labels}
    jobs, records, mapping = [], {}, {}
    for case in cases:
        missing = sorted(pid for pid in pools[case["id"]] if (case["id"], pid) not in known)
        for offset in range(0, len(missing), 16):
            ids = missing[offset:offset + 16]
            job_id = case["id"] + "_" + digest(ids)[:12]
            jobs.append({"id": job_id, "query": case["query"]})
            records[job_id] = {"blinded_pool": {"results": [{"paper_id": pid} for pid in ids]}}
            mapping[job_id] = case["id"]
    if jobs and not label:
        raise ValueError("Missing local pooled judgments; repeat with --label (or --label --llm-mode replay for saved API responses)")
    if jobs:
        print(str(len(jobs)) + " blinded assessment batches pending", flush=True)
        new = label_pool(retriever, jobs, records, LLMClient(ROOT, mode=mode), OUT / "assessments", assessment_attempts=3,
            repair_hint=" Copy a short contiguous span exactly from the supplied original string. Do not repair garbled characters, hyphens or spelling in evidence. You may choose an uncorrupted 3-8 word substring instead of the whole title. All positive grades still need an exact source quote.")
        for row in new:
            row["query_id"] = mapping[row["query_id"]]
            known[(row["query_id"], row["paper_id"])] = row
        labels = sorted(known.values(), key=lambda r: (r["query_id"], r["paper_id"]))
        write_jsonl(path, labels)
    elif not path.exists():
        write_jsonl(path, labels)
    qrels = {case["id"]: {} for case in cases}
    for row in labels:
        if row["query_id"] in qrels:
            qrels[row["query_id"]][row["paper_id"]] = row["relevance"]
    return labels, qrels


def rank_ids(retriever, prepared, params):
    rows = ranked(retriever, prepared, params)
    return [p["paper_id"] for p in rows[:prepared.intent["limit"] or 10]]


def complexity(params):
    return (int(bool(params.get("cross_encoder"))) + int(bool(params.get("graph_weight"))) + int(bool(params.get("prior_weight"))),
            params.get("graph_weight", 0.0), params.get("prior_weight", 0.0), abs(params.get("lexical_weight", 0.5) - 0.5))


def select_dev(retriever, cases, prepared, qrels, labels):
    measurements = []
    for params in grid(ROOT):
        metrics = [retrieval_metrics(rank_ids(retriever, prepared[c["id"]], params), qrels[c["id"]]) for c in cases]
        measurements.append({"params": params, "mean_ndcg10": float(np.mean([m["pooled_ndcg10"] for m in metrics])),
                             "mean_precision10": float(np.mean([m["precision10_grade2"] for m in metrics]))})
    selected, choices = {}, []
    for family in FAMILIES:
        rows = [m for m in measurements if m["params"]["family"] == family]
        # Isolate the graph contribution: keep the selected baseline's fusion
        # parameters fixed and only vary its graph bonus.
        if family == "graph_guarded":
            rows = [m for m in rows if m["params"]["lexical_weight"] == selected["weighted"]["lexical_weight"]]
        elif family == "graph_cross_encoder":
            rows = [m for m in rows if all(m["params"].get(key) == selected["cross_encoder"].get(key)
                                         for key in ("lexical_weight", "prior_weight"))]
        maximum = max(m["mean_ndcg10"] for m in rows)
        winner = min([m for m in rows if maximum - m["mean_ndcg10"] <= 1e-9], key=lambda m: complexity(m["params"]))
        selected[family] = winner["params"]
        choices.append(winner)
    maximum = max(m["mean_ndcg10"] for m in choices)
    best = min([m for m in choices if maximum - m["mean_ndcg10"] <= 1e-9], key=lambda m: complexity(m["params"]))
    development = sorted([r for r in labels if r["query_id"] in {c["id"] for c in cases}], key=lambda r: (r["query_id"], r["paper_id"]))
    profile = {"schema_version": 1, "default_method": best["params"]["family"], "methods": selected,
               "inputs_sha256": profile_inputs(ROOT), "protocol_sha256": sha256(BASE / "protocol.json"),
               "development_labels_sha256": digest(development),
               "selection": {"queries": [c["id"] for c in cases], "metric": "pooled_ndcg10", "value": best["mean_ndcg10"],
                             "label_source": "blinded LLM-assisted; human review pending", "test_or_confirmation_tuning": False}}
    path = ROOT / "search_profile.json"
    if path.exists() and read_json(path) != profile:
        raise ValueError("A different selected profile is already frozen; investigate input changes")
    write_json(path, profile)
    write_json(OUT / "development_selection.json", {"profile": profile, "grid": measurements})
    write_csv(OUT / "development_grid.csv", [{**m["params"], "mean_ndcg10": m["mean_ndcg10"], "mean_precision10": m["mean_precision10"]} for m in measurements])
    return profile


def fixed_runs(retriever, cases, prepared, profile):
    params = {"pool_hybrid": {"lexical_weight": 0.5, "cross_encoder": False, "graph_weight": 0.0}, **profile["methods"]}
    runs = {}
    for case in cases:
        qid = case["id"]
        if prepared[qid] is None:
            runs[qid] = {method: [] for method in (*params, "optimized", *ORIGINAL)}
            continue
        methods = {name: rank_ids(retriever, prepared[qid], setting) for name, setting in params.items()}
        methods["optimized"] = list(methods[profile["default_method"]])
        for method in ORIGINAL:
            methods[method] = [p["paper_id"] for p in retriever.search(case["query"], method=method)["results"]]
        runs[qid] = methods
    return runs


def summarize(cases, runs, qrels, dataset, profile, *, external=False, errors=None):
    rows, aggregates, pairs = [], {}, {}
    methods = list(next(iter(runs.values())))
    for case in cases:
        for method, ids in runs[case["id"]].items():
            m = retrieval_metrics(ids, qrels[case["id"]])
            if m["unjudged_top10"] and not external:
                raise ValueError("An evaluated local result has no pooled relevance judgment")
            rows.append({"query_id": case["id"], "method": method, **m})
    for method in methods:
        subset = [r for r in rows if r["method"] == method]
        aggregates[method] = {field: float(np.mean([r[field] for r in subset])) for field in
                             ("pooled_ndcg10", "precision10_grade2", "mrr10_grade2", "pooled_recall10_grade2")}
    by_method = {method: {r["query_id"]: r["pooled_ndcg10"] for r in rows if r["method"] == method} for method in methods}
    for left, right in (("optimized", "hybrid"), ("optimized", "graph"), ("optimized", "bm25"),
                        ("weighted", "pool_hybrid"), ("graph_guarded", "weighted"),
                        ("cross_encoder", "pool_hybrid"), ("graph_cross_encoder", "cross_encoder")):
        pairs[left + "_vs_" + right] = paired_bootstrap([by_method[left][c["id"]] - by_method[right][c["id"]] for c in cases])
    summary = {"dataset": dataset, "queries": len(cases), "supported_queries": len(cases) - len(errors or {}),
        "unsupported_queries": errors or {}, "unsupported_policy": "Keep frozen queries; unsupported inputs score zero for every method and are never silently removed or rewritten.", "candidate_budget": 80,
        "selected_default": profile["default_method"], "aggregates": aggregates, "paired": pairs,
        "labels": "Original upstream CISI judgments; unlisted documents treated nonrelevant under standard collection protocol" if external else "Expanded blinded LLM-assisted judgments; human review pending; all reported Top10 results judged",
        "profile_sha256": sha256(ROOT / "search_profile.json"), "protocol_sha256": sha256(BASE / "protocol.json"),
        "scope": "External regression; no tuning" if external else ("Development selection, optimistic in-sample result" if dataset == "dev" else
                 "Previously inspected test set; regression, not a new holdout" if dataset == "regression" else "Frozen additional author-designed confirmation queries; exploratory, not independent user samples"),
        "pool_policy": "All new methods share identical 80-candidate equal-RRF pools; original baselines retain original behavior. Chinese terminology preprocessing is shared by every new method. Expanded local qrels also re-score original baselines, so old absolute published numbers may differ.",
        "query_sha256": digest(cases), "qrels_sha256": digest(qrels),
        "run_sha256": digest(runs)}
    write_json(OUT / dataset / "runs.json", runs)
    write_csv(OUT / dataset / "metrics.csv", rows)
    write_json(OUT / dataset / "summary.json", summary)
    write_csv(OUT / dataset / "human_review_blind.csv", [{"query_id": c["id"], "query": c["query"], "paper_id": pid,
        "title": "", "human_grade": ""} for c in cases for pid in sorted(set(pid for ids in runs[c["id"]].values() for pid in ids))])
    return summary


def run_stage(stage, label=False, llm_mode="auto"):
    freeze_protocol()
    if stage == "cisi":
        base = ROOT / "data/benchmarks/cisi"
        retriever = Retriever(ROOT, corpus_dir=base, plain_queries=True)
        qrels = read_json(base / "qrels.json")
        cases = [c for c in read_json(base / "queries.json") if qrels.get(c["id"])]
    else:
        retriever = Retriever(ROOT)
        original = read_json(ROOT / "data/research/retrieval_queries.json")
        cases = ([c for c in original if c["split"] == "dev"] if stage == "dev" else
                 [c for c in original if c["split"] == "test"] if stage == "regression" else read_json(BASE / "confirmation_queries.json"))
    profile = load_profile(ROOT) if stage != "dev" else None
    prepared, errors = {}, {}
    for case in cases:
        try:
            prepared[case["id"]] = preparation(retriever, case, stage)
        except ValueError as exc:
            if "Negation/exclusion is not supported" not in str(exc):
                raise
            prepared[case["id"]] = None
            errors[case["id"]] = str(exc)
            print(stage + " " + case["id"] + " unsupported by the shared intent parser; retained as zero for all methods", flush=True)
    if stage == "dev":
        labels, qrels = labels_for(retriever, cases, {qid: p.ids for qid, p in prepared.items()}, label=label, mode=llm_mode)
        profile = select_dev(retriever, cases, prepared, qrels, labels)
    runs = fixed_runs(retriever, cases, prepared, profile)
    if stage != "cisi":
        pools = {qid: {pid for ids in methods.values() for pid in ids} for qid, methods in runs.items()}
        _, qrels = labels_for(retriever, cases, pools, label=label, mode=llm_mode)
    summary = summarize(cases, runs, qrels, stage, profile, external=stage == "cisi", errors=errors)
    # Human review includes content but no methods, ranks, scores or suggested grades.
    review = OUT / stage / "human_review_blind.csv"
    write_csv(review, [{"query_id": c["id"], "query": c["query"], "paper_id": pid,
                       "title": retriever.paper_map[pid]["title"], "abstract": retriever.paper_map[pid]["abstract"], "human_grade": ""}
                      for c in cases for pid in sorted(set(pid for ids in runs[c["id"]].values() for pid in ids))])
    print(json.dumps({"stage": stage, "selected_default": summary["selected_default"], "aggregates": summary["aggregates"], "paired": summary["paired"]}, indent=2), flush=True)
    return summary


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("dev", "regression", "confirmation", "cisi", "all"), required=True)
    parser.add_argument("--label", action="store_true")
    parser.add_argument("--llm-mode", choices=("auto", "live", "replay"), default="auto")
    args = parser.parse_args()
    for stage in (("dev", "regression", "confirmation", "cisi") if args.stage == "all" else (args.stage,)):
        run_stage(stage, args.label, args.llm_mode)


if __name__ == "__main__":
    main()
