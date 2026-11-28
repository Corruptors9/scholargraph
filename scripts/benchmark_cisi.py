"""Independent upstream relevance judgments, with no qrels/query-reference leakage."""
from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import sys
import tarfile
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scholargraph.common import read_json, sha256, write_json, write_jsonl
from scholargraph.corpus import align_concepts, windows
from scholargraph.embeddings import build_index
from scholargraph.evaluation import paired_bootstrap, retrieval_metrics, write_csv
from scholargraph.retrieval import METHODS, Retriever

URL = "https://ir.dcs.gla.ac.uk/resources/test_collections/cisi/cisi.tar.gz"
BASE = ROOT / "data/benchmarks/cisi"


def parse_tagged(text):
    records, current, field = [], None, None
    for line in text.splitlines():
        if line.startswith(".I "):
            if current is not None:
                records.append(current)
            current, field = {"id": line[3:].strip()}, None
        elif re.fullmatch(r"\.[A-Z](?:\s.*)?", line):
            field = line[1]
            if current is not None:
                current.setdefault(field, [])
        elif current is not None and field:
            current[field].append(line)
    if current is not None:
        records.append(current)
    return [{k: " ".join(v).strip() if isinstance(v, list) else v for k, v in row.items()} for row in records]


def download():
    path = BASE / "source/cisi.tar.gz"
    if path.exists():
        return
    req = urllib.request.Request(URL, headers={"User-Agent": "ScholarGraph/2.0 (research benchmark)"})
    with urllib.request.urlopen(req, timeout=40) as response:
        raw = response.read(10 * 1024 * 1024 + 1)
    if len(raw) > 10 * 1024 * 1024:
        raise ValueError("Benchmark archive exceeds limit")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    write_json(BASE / "source/manifest.json", {"url": URL, "sha256": sha256(path), "bytes": len(raw),
               "retrieved_at_utc": datetime.now(timezone.utc).isoformat(), "source_page": "https://ir.dcs.gla.ac.uk/resources/test_collections/cisi/",
               "rights": "Public research test collection distributed by University of Glasgow. No additional license is asserted by ScholarGraph."})


def build():
    archive = BASE / "source/cisi.tar.gz"
    manifest = read_json(BASE / "source/manifest.json")
    if sha256(archive) != manifest["sha256"]:
        raise ValueError("CISI source archive checksum mismatch")
    contents = {}
    with tarfile.open(archive) as stream:
        for member in stream.getmembers():
            # Read only named regular files in memory; never extract archive paths.
            name = Path(member.name).name.lower()
            if name == "cisi.qry":
                name = "cisi.que"
            if member.isfile() and name in ("cisi.all", "cisi.que", "cisi.rel") and member.size < 8 * 1024 * 1024:
                contents[name] = stream.extractfile(member).read().decode("latin-1")
    if set(contents) != {"cisi.all", "cisi.que", "cisi.rel"}:
        raise ValueError("Unexpected CISI archive layout")
    graph = read_json(ROOT / "data/graph.json")
    papers, chunks = [], []
    for row in parse_tagged(contents["cisi.all"]):
        pid = "cisi:" + row["id"]
        paper = {"paper_id": pid, "key": pid, "title": row.get("T", ""), "abstract": row.get("W", ""),
                 "year": None, "doi": None, "url": None, "publication_date": None, "cited_by_count": None,
                 "authors": [{"name": row.get("A", ""), "id": None}], "institutions": [], "concepts": [], "topics": [],
                 "aliases": [pid], "fulltext_pages": 0}
        paper["concept_links"] = align_concepts(paper, graph)
        papers.append(paper)
        for i, (start, end, text) in enumerate(windows(paper["abstract"])):
            chunks.append({"chunk_id": pid + ":" + str(i), "paper_id": pid, "text": text,
                           "source_type": "abstract", "page": None, "char_start": start, "char_end": end})
    papers.sort(key=lambda p: p["paper_id"])
    chunks.sort(key=lambda c: c["chunk_id"])
    # .X is explicitly excluded: query/document cross references can leak judgments.
    queries = [{"id": row["id"], "query": row.get("W", "") or row.get("T", "")} for row in parse_tagged(contents["cisi.que"])]
    qrels = {}
    for line in contents["cisi.rel"].splitlines():
        parts = line.split()
        if len(parts) >= 2:
            qrels.setdefault(parts[0], {})["cisi:" + parts[1]] = 2
    query_ids = {q["id"] for q in queries}
    if len(papers) != 1460 or not set(qrels) <= query_ids:
        raise ValueError("Unexpected benchmark sizes or query IDs")
    write_jsonl(BASE / "papers.jsonl", papers)
    write_jsonl(BASE / "chunks.jsonl", chunks)
    write_json(BASE / "queries.json", queries)
    write_json(BASE / "qrels.json", qrels)
    shutil.copyfile(ROOT / "data/research/model_manifest.json", BASE / "model_manifest.json")
    write_json(BASE / "corpus_manifest.json", {"papers": len(papers), "queries": len(queries), "queries_with_qrels": len(qrels),
        "source_sha256": manifest["sha256"], "graph_sha256": sha256(ROOT / "data/graph.json"),
        "paper_fields": ["T", "A", "W"], "query_fields": ["W"], "excluded_fields": ["X", "REL"],
        "alignment_edges": sum(len(p["concept_links"]) for p in papers),
        "outputs_sha256": {name: sha256(BASE / name) for name in ("papers.jsonl", "chunks.jsonl", "queries.json", "qrels.json")}})
    build_index(ROOT, "sbert", corpus_dir=BASE)


def evaluate():
    retriever = Retriever(ROOT, corpus_dir=BASE, plain_queries=True)
    qrels, queries = read_json(BASE / "qrels.json"), read_json(BASE / "queries.json")
    out = ROOT / "results/benchmarks/cisi"
    rows, runs = [], []
    for case in queries:
        if case["id"] not in qrels or not qrels[case["id"]]:
            continue
        # Common embedding preparation is outside the warm ranking timer for every method.
        retriever.query_vector(case["query"])
        for method in METHODS:
            result = retriever.search(case["query"], method=method, top_k=10)
            ids = [p["paper_id"] for p in result["results"]]
            metrics = retrieval_metrics(ids, qrels[case["id"]])
            rows.append({"query_id": case["id"], "method": method, "ndcg10": metrics["pooled_ndcg10"],
                         "precision10": metrics["precision10_grade2"], "mrr10": metrics["mrr10_grade2"],
                         "recall10": metrics["pooled_recall10_grade2"], "warm_ranking_latency_ms": result["latency_ms"]})
            runs.extend({"query_id": case["id"], "method": method, "paper_id": p["paper_id"], "rank": p["rank"], "score": p["score"]} for p in result["results"])
        print("CISI " + case["id"] + " completed", flush=True)
    import numpy as np
    aggregates = {method: {field: float(np.mean([r[field] for r in rows if r["method"] == method]))
                         for field in ("ndcg10", "precision10", "mrr10", "recall10", "warm_ranking_latency_ms")} for method in METHODS}
    by_method = {method: {r["query_id"]: r["ndcg10"] for r in rows if r["method"] == method} for method in METHODS}
    summary = {"dataset": "CISI", "source": "University of Glasgow IR test collections", "papers": len(retriever.papers),
               "evaluated_queries": len(by_method["graph"]), "judgments": "Original upstream CISI relevance assessments; no LLM labels",
               "candidate_budget": retriever.cfg["candidate_budget"], "query_policy": "Verbatim W field; no intent filtering; never use X query-reference field",
               "graph_weight": retriever.cfg["graph_weight"], "aggregates": aggregates,
               "graph_vs_hybrid": paired_bootstrap([by_method["graph"][qid] - by_method["hybrid"][qid] for qid in sorted(by_method["graph"], key=int)]),
               "scope": "Independent external information-science benchmark; historical abstracts and terminology differ from the Acemap corpus. All queries with upstream qrels are evaluated with the same fixed settings. This is not an Acemap relevance gold standard.",
               "inputs_sha256": {"corpus": sha256(BASE / "corpus_manifest.json"), "queries": sha256(BASE / "queries.json"), "qrels": sha256(BASE / "qrels.json"), "config": sha256(ROOT / "research_config.json")}}
    write_csv(out / "metrics.csv", rows)
    write_csv(out / "run.csv", runs)
    write_json(out / "summary.json", summary)
    return summary


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    if args.download:
        download()
    if args.build:
        build()
    print(json.dumps(evaluate(), indent=2))


if __name__ == "__main__":
    main()
