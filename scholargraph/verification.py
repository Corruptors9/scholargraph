"""Verify source hashes, graph endpoints, evidence spans, dense indexes and QA caches."""
from pathlib import Path
import hashlib
import json

import numpy as np

from .common import ROOT, config, read_json, read_jsonl, sha256
from .generation import validate_answer


def verify(root=ROOT):
    root = Path(root)
    base = root / config(root)["corpus_dir"]
    manifest = read_json(base / "corpus_manifest.json")
    for relative, digest in manifest["input_sha256"].items():
        if sha256(root / relative) != digest:
            raise ValueError("Research input checksum mismatch: " + relative)
    for name, digest in manifest["outputs_sha256"].items():
        if sha256(base / name) != digest:
            raise ValueError("Research corpus output checksum mismatch: " + name)
    papers, chunks, pages = read_jsonl(base / "papers.jsonl"), read_jsonl(base / "chunks.jsonl"), read_jsonl(base / "pages.jsonl")
    by_paper = {p["paper_id"]: p for p in papers}
    by_chunk = {c["chunk_id"]: c for c in chunks}
    by_page = {(p["paper_id"], p["page"]): p for p in pages}
    if len(by_paper) != len(papers) or len(by_chunk) != len(chunks):
        raise ValueError("Duplicate paper or chunk IDs")
    for paper in papers:
        source = paper.get("abstract_source", {})
        if source.get("kind") == "fulltext":
            page = by_page[(paper["paper_id"], 1)]["text"]
            start = source["page_char_start"]
            if start < 0 or page[start:start + len(paper["abstract"])] != paper["abstract"]:
                raise ValueError("Enriched abstract is not an exact page-one span")
    for chunk in chunks:
        paper = by_paper[chunk["paper_id"]]
        original = paper["abstract"] if chunk["source_type"] == "abstract" else by_page[(chunk["paper_id"], chunk["page"])]["text"]
        if original[chunk["char_start"]:chunk["char_end"]] != chunk["text"]:
            raise ValueError("Evidence span differs from source: " + chunk["chunk_id"])
        if hashlib.sha256(chunk["text"].encode("utf-8")).hexdigest() != chunk["text_sha256"]:
            raise ValueError("Evidence text hash mismatch")
        if manifest["input_sha256"].get(chunk["source_file"]) != chunk["source_sha256"]:
            raise ValueError("Evidence lacks preserved source hash")
    graph = read_json(base / "knowledge_graph.json")
    nodes = {n["id"] for n in graph["nodes"]}
    if any(e["source"] not in nodes or e["target"] not in nodes for e in graph["edges"]):
        raise ValueError("Graph edge references missing node")
    original_edges = {(e["source"], e["relation"], e["target"], e["source_row"]) for e in read_json(root / "data/graph.json")["edges"]}
    for edge in graph["edges"]:
        if "source_row" in edge and (edge["source"], edge["relation"], edge["target"], edge["source_row"]) not in original_edges:
            raise ValueError("Graph relation lacks original CSO provenance")
    indexes = []
    for directory in (base / "index", base / "index_lsa"):
        if not directory.exists():
            continue
        index = read_json(directory / "manifest.json")
        if index["corpus_manifest_sha256"] != sha256(base / "corpus_manifest.json"):
            raise ValueError("Stale vector index")
        for name, digest in index["files_sha256"].items():
            if sha256(directory / name) != digest:
                raise ValueError("Index checksum mismatch: " + name)
        for name, ids in (("papers", index["paper_ids"]), ("chunks", index["chunk_ids"]), ("concepts", index["concept_ids"])):
            vectors = np.load(directory / (name + ".npy"), allow_pickle=False)
            if vectors.shape != (len(ids), index["dimension"]) or not np.isfinite(vectors).all():
                raise ValueError("Invalid dense vector shape or entries")
        indexes.append(index["backend"])
    cached = 0
    for path in (base / "llm_cache").glob("*.json"):
        record = read_json(path)
        raw = json.dumps(record["response"], ensure_ascii=False, sort_keys=True).encode("utf-8")
        if hashlib.sha256(raw).hexdigest() != record["response_sha256"]:
            raise ValueError("LLM response hash mismatch")
        identity = hashlib.sha256(json.dumps(record["request"], ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
        if path.stem != identity:
            raise ValueError("LLM request identity mismatch")
        if "Authorization" in record["request"] or "api_key" in record["request"]:
            raise ValueError("Unexpected authentication material in saved request")
        cached += 1
    qa_count = 0
    for path in (root / "results/research").glob("*/qa/*.json"):
        result = read_json(path)
        if "answer" not in result:
            continue
        for source in result["sources"]:
            if source["chunk_id"] not in by_chunk or source["text"] != by_chunk[source["chunk_id"]]["text"]:
                raise ValueError("QA source does not match the frozen corpus")
        checked = validate_answer(result["answer"], result["sources"])
        if checked["claims"] != result["answer"]["claims"]:
            raise ValueError("Published QA citations fail revalidation")
        qa_count += 1
    benchmark = root / "data/benchmarks/cisi"
    external_queries = 0
    if (benchmark / "corpus_manifest.json").exists():
        original = read_json(benchmark / "source/manifest.json")
        if sha256(benchmark / "source/cisi.tar.gz") != original["sha256"]:
            raise ValueError("External source archive checksum mismatch")
        external_manifest = read_json(benchmark / "corpus_manifest.json")
        for name, digest in external_manifest["outputs_sha256"].items():
            if sha256(benchmark / name) != digest:
                raise ValueError("External corpus/queries/qrels checksum mismatch")
        index = read_json(benchmark / "index/manifest.json")
        if index["corpus_manifest_sha256"] != sha256(benchmark / "corpus_manifest.json"):
            raise ValueError("External index is stale")
        for name, digest in index["files_sha256"].items():
            if sha256(benchmark / "index" / name) != digest:
                raise ValueError("External index file checksum mismatch")
        external_ids = {p["paper_id"] for p in read_jsonl(benchmark / "papers.jsonl")}
        qrels = read_json(benchmark / "qrels.json")
        if any(pid not in external_ids for grades in qrels.values() for pid in grades):
            raise ValueError("External judgments reference nonexistent papers")
        external_queries = len(qrels)
    from .optimization_verification import verify_optimization
    optimization = verify_optimization(root)
    return {"verified": True, "papers": len(papers), "chunks": len(chunks), "source_inputs": len(manifest["input_sha256"]),
            "evidence_spans": len(chunks), "graph_edges": len(graph["edges"]), "indexes": indexes,
            "checksummed_llm_responses": cached, "validated_qa_answers": qa_count, "external_judged_queries": external_queries, **optimization}
