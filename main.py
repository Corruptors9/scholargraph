"""CLI entry point. All search/reproduction code uses the Python standard library."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from acemap_kg.client import AcemapClient, SearchError
from acemap_kg.graph import TopicGraph, build_graph, write_json
from acemap_kg.intent import parse_intent
from acemap_kg.intent_benchmark import benchmark_intent
from acemap_kg.search import run_search

ROOT = Path(__file__).resolve().parent


def load_config():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    if not 0 <= config["max_expansions"] <= 10 or not 1 <= config["page_size"] <= 100:
        raise ValueError("Invalid expansion or page-size limits")
    if config["rrf_k"] <= 0 or config["top_k"] < 1:
        raise ValueError("Ranking parameters must be positive")
    return config


def benchmark(graph, client, config, out: Path):
    queries = json.loads((ROOT / "data/queries.json").read_text(encoding="utf-8"))
    rows, records = [], []
    for item in queries:
        result = run_search(item["query"], graph, client, config)
        result["benchmark"] = item
        write_json(out / "queries" / (item["id"] + ".json"), result)
        metrics = result["metrics"]
        row = {"id": item["id"], "query": item["query"], "status": result["status"],
               "match_type": result["plan"]["match_type"], **metrics}
        rows.append(row)
        records.append(result)
        print(f"{item['id']} {item['query']}: {result['status']}, {metrics['baseline_count']} original / {metrics['unique_candidates']} candidates", flush=True)
    node_count, edge_count = len(graph.data["nodes"]), len(graph.data["edges"])
    all_papers = {paper["key"] for record in records for paper in record["all_candidates"]}
    graph_hash = hashlib.sha256((ROOT / "data/graph.json").read_bytes()).hexdigest()
    config_hash = hashlib.sha256((ROOT / "config.json").read_bytes()).hexdigest()
    summary = {
        "schema_version": 1, "query_count": len(rows), "all_queries_ok": all(row["status"] == "ok" for row in rows),
        "successful_queries": sum(row["status"] == "ok" for row in rows),
        "matched_queries": sum(row["match_type"] != "unmatched" for row in rows),
        "expanded_queries": sum(row["planned_searches"] > 1 for row in rows),
        "unique_papers_across_queries": len(all_papers), "graph_nodes": node_count, "graph_edges": edge_count,
        "graph_relations": dict(sorted(Counter(edge["relation"] for edge in graph.data["edges"]).items())),
        "sum_baseline_counts": sum(row["baseline_count"] for row in rows),
        "sum_unique_candidates": sum(row["unique_candidates"] for row in rows),
        "sum_extra_candidates": sum(row["extra_candidates_vs_original_top_results"] for row in rows),
        "sum_new_in_top_k": sum(row["new_in_enhanced_top_k"] for row in rows),
        "distinct_request_keys_used": len({request["cache_key"] for record in records for request in record["requests"] if "cache_key" in request}),
        "source_sha256": config["source_sha256"], "graph_sha256": graph_hash, "config_sha256": config_hash,
        "rows": rows,
        "evaluation_scope": "Functional completion and candidate-set expansion only. No relevance labels, precision/recall/nDCG or quality-improvement claims.",
    }
    write_json(out / "summary.json", summary)
    with (out / "evaluation.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "rankings.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["query_id", "query", "method", "rank", "title", "year", "doi", "acemap_id", "score", "via"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item, record in zip(queries, records):
            for method in ["baseline", "enhanced"]:
                for paper in record[method]:
                    writer.writerow({"query_id": item["id"], "query": item["query"], "method": method,
                                     **{key: paper.get(key) for key in ["rank", "title", "year", "doi", "acemap_id", "score"]},
                                     "via": " | ".join(source["keyword"] for source in paper.get("retrieved_via", []))})
    return summary


def main(argv=None):
    # UTF-8 also keeps Chinese intent spans and Unicode paper titles readable
    # when stdout is redirected by Windows terminals or an IDE.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="CSO knowledge-graph enhancement of the real Acemap search API")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Rebuild the domain graph from the included official CSO archive (offline)")
    search = commands.add_parser("search", help="Run original and graph-enhanced search")
    search.add_argument("query")
    search.add_argument("--mode", choices=["replay", "live", "auto"], default="replay")
    search.add_argument("--output", type=Path, default=ROOT / "runtime/search.json")
    search.add_argument("--cache-dir", type=Path, help="Optional response-cache location; live defaults to runtime/live_cache")
    search.add_argument("--no-intent", action="store_true", help="Send the whole input as keywords, disabling intent parsing")
    search.add_argument("--reference-year", type=int, help="Reference year for recent/last N years; defaults to current year")
    search.add_argument("--intent-page-size", type=int, default=50, help="Candidates per topic/expansion request for natural-language queries (1-100)")
    preview = commands.add_parser("intent", help="Preview parsed search intent and CSO plan without any API requests")
    preview.add_argument("query")
    preview.add_argument("--reference-year", type=int)
    preview.add_argument("--output", type=Path)
    bench = commands.add_parser("benchmark", help="Run the fixed 12-query functional benchmark")
    bench.add_argument("--mode", choices=["replay", "live", "auto"], default="replay")
    bench.add_argument("--output-dir", type=Path, help="replay defaults to results; live/auto defaults to runtime/live_results")
    bench.add_argument("--cache-dir", type=Path)
    intent_bench = commands.add_parser("benchmark-intent", help="Run 7 fixed natural-language intent cases")
    intent_bench.add_argument("--mode", choices=["replay", "live", "auto"], default="replay")
    intent_bench.add_argument("--output-dir", type=Path)
    intent_bench.add_argument("--cache-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        config = load_config()
        if args.command == "prepare":
            graph = build_graph(ROOT, config)
            print(f"Built information-retrieval subgraph: {len(graph['nodes'])} nodes, {len(graph['edges'])} edges")
            return 0
        graph = TopicGraph.load(ROOT / "data/graph.json")
        if args.command == "intent":
            intent = parse_intent(args.query, graph, args.reference_year)
            preview = {"intent": intent, "plan": graph.plan(intent["topic"], config)}
            if args.output:
                write_json(args.output, preview)
            print(json.dumps(preview, ensure_ascii=False, indent=2))
            return 0
        is_intent = (args.command == "benchmark-intent" or
                     (args.command == "search" and not args.no_intent
                      and parse_intent(args.query, graph, args.reference_year)["active"]))
        bundled_cache = "data/intent_cache" if is_intent else "data/acemap_cache"
        cache_dir = args.cache_dir or (ROOT / "runtime/live_cache" if args.mode == "live" else ROOT / bundled_cache)
        client = AcemapClient(ROOT, config, args.mode, cache_dir=cache_dir)
        if args.command == "benchmark-intent":
            output_dir = args.output_dir or (ROOT / "results/intent" if args.mode == "replay" else ROOT / "runtime/intent_results")
            summary = benchmark_intent(ROOT, graph, client, config, output_dir)
            print(json.dumps({"all_checks_passed": summary["all_checks_passed"], "transport": client.stats}))
            return 0 if summary["all_checks_passed"] else 1
        if args.command == "benchmark":
            output_dir = args.output_dir or (ROOT / "results" if args.mode == "replay" else ROOT / "runtime/live_results")
            summary = benchmark(graph, client, config, output_dir)
            print(json.dumps({"all_queries_ok": summary["all_queries_ok"], "transport": client.stats}, ensure_ascii=False))
            return 0 if summary["all_queries_ok"] else 1
        result = run_search(args.query, graph, client, config, use_intent=not args.no_intent,
                            reference_year=args.reference_year, intent_page_size=args.intent_page_size)
        write_json(args.output, result)
        print(f"status={result['status']}; {len(result['baseline'])} original / {len(result['enhanced'])} enhanced; saved to {args.output}")
        print("Searches:", ", ".join(item["keyword"] for item in result["plan"]["searches"]))
        if "intent" in result:
            intent = result["intent"]
            print("Intent:", json.dumps({key: intent[key] for key in ["topic", "year_from", "year_to", "document_type", "sort_by", "authors", "institutions", "limit"]}, ensure_ascii=True))
            print("Filtering:", json.dumps(result["filter_summary"]["rejection_counts"]))
            if not result["enhanced"]:
                print("No retrieved candidates satisfy all constraints; this is not an exhaustive search of Acemap. Inspect filter_summary or increase --intent-page-size.")
        for paper in result["enhanced"][:5]:
            print(f"{paper['rank']:2}. {paper['title']} ({paper['year']})")
        if result["errors"]:
            print(json.dumps(result["errors"], ensure_ascii=False), file=sys.stderr)
        return 0 if result["status"] == "ok" else 1
    except (ValueError, OSError, SearchError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
