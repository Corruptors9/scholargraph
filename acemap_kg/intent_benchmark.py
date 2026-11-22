"""Fixed intent smoke cases with real Acemap responses; not a relevance benchmark."""
import csv
import hashlib
import json
from pathlib import Path

from .graph import write_json
from .intent import rejection_reasons, sort_candidates
from .search import run_search


def benchmark_intent(root: Path, graph, client, config: dict, out: Path):
    source = root / "data/intent_queries.json"
    cases = json.loads(source.read_text(encoding="utf-8"))
    rows, records = [], []
    for case in cases:
        result = run_search(case["query"], graph, client, config, reference_year=case["reference_year"])
        result["benchmark"] = case
        write_json(out / "queries" / (case["id"] + ".json"), result)
        intent = result["intent"]
        matches = all(intent.get(key) == value for key, value in case["expected"].items())
        filters_valid = all(not rejection_reasons(paper, intent) for paper in result["all_candidates"])
        sorted_keys = [paper["key"] for paper in sort_candidates(result["all_candidates"], intent)]
        sort_valid = sorted_keys == [paper["key"] for paper in result["all_candidates"]]
        row = {"id": case["id"], "query": case["query"], "status": result["status"],
               "topic": intent["topic"], "intent_matches_expected": matches,
               "filters_valid": filters_valid, "sort_valid": sort_valid,
               "baseline_count": len(result["baseline"]),
               "retrieved_candidates": result["filter_summary"]["retrieved_candidates"],
               "retained_candidates": len(result["all_candidates"]),
               "enhanced_count": len(result["enhanced"])}
        rows.append(row); records.append(result)
        print(f"{case['id']}: {result['status']}; intent={matches}, filters={filters_valid}, sort={sort_valid}; {row['retrieved_candidates']} -> {row['retained_candidates']} eligible candidates", flush=True)
    summary = {
        "schema_version": 1, "case_count": len(cases),
        "all_checks_passed": all(row["status"] == "ok" and row["intent_matches_expected"]
                                  and row["filters_valid"] and row["sort_valid"] for row in rows),
        "nonempty_enhanced_cases": sum(row["enhanced_count"] > 0 for row in rows),
        "distinct_request_keys_used": len({request["cache_key"] for record in records
                                            for request in record["requests"] if "cache_key" in request}),
        "query_set_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "graph_sha256": hashlib.sha256((root / "data/graph.json").read_bytes()).hexdigest(),
        "rows": rows,
        "evaluation_scope": "Curated functional smoke cases only: parsing matches expected fields; retained metadata satisfy parsed constraints. Not relevance quality, general NLU accuracy or global Acemap coverage.",
    }
    write_json(out / "summary.json", summary)
    with (out / "evaluation.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    return summary
