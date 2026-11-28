"""Summarize completed quality experiments and fingerprint their reviewable artifacts."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scholargraph.common import read_json, read_jsonl, sha256, write_json


def analyze():
    out, base = ROOT / "results/optimization", ROOT / "data/research/optimization"
    summaries = {name: read_json(out / name / "summary.json") for name in ("dev", "regression", "confirmation", "cisi")}
    papers = {p["paper_id"]: p for p in read_jsonl(ROOT / "data/research/papers.jsonl")}
    queries = {c["id"]: c["query"] for c in read_json(ROOT / "data/research/retrieval_queries.json")}
    labels = {(r["query_id"], r["paper_id"]): r["relevance"] for r in read_jsonl(base / "relevance_labels.jsonl")}
    with (out / "regression/metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        metrics = list(csv.DictReader(stream))
    by_method = {method: {r["query_id"]: float(r["pooled_ndcg10"]) for r in metrics if r["method"] == method}
                 for method in ("hybrid", "graph", "cross_encoder", "graph_cross_encoder")}
    changes = sorted(by_method["hybrid"], key=lambda qid: by_method["graph_cross_encoder"][qid] - by_method["hybrid"][qid])
    case_ids = list(dict.fromkeys(["r11", "r15", "r20", changes[0], changes[-1]]))
    runs = read_json(out / "regression/runs.json")
    cases = []
    for qid in case_ids:
        feature = read_json(out / "regression/features" / (qid + ".json"))["features"]
        positions = {pid: i for i, pid in enumerate(feature["ids"])}
        ranking = {}
        for method in ("hybrid", "graph", "cross_encoder", "graph_cross_encoder"):
            ranking[method] = []
            for rank, pid in enumerate(runs[qid][method][:5], 1):
                i = positions.get(pid)
                ranking[method].append({"rank": rank, "paper_id": pid, "title": papers[pid]["title"],
                    "suggested_relevance": labels[(qid, pid)], "cross_encoder_logit": feature["ce"][i] if i is not None else None,
                    "guarded_graph_feature": feature["graph"][i] if i is not None else None,
                    "qualifier_checks": feature["diagnostics"][i] if i is not None else None})
        cases.append({"query_id": qid, "query": queries[qid], "ndcg10": {m: by_method[m][qid] for m in by_method}, "top5": ranking})
    write_json(out / "case_studies.json", {"cases": cases, "label_source": "Blinded model suggestions, not human gold", "policy": "Include the worst and best regression changes as well as previously discussed failures"})
    write_json(out / "summary.json", {"sets": summaries, "default_method": read_json(ROOT / "search_profile.json")["default_method"],
        "findings": {"confirmation_graph_extra_gain": summaries["confirmation"]["paired"]["graph_cross_encoder_vs_cross_encoder"],
                     "local_labels": "All reported Top10s are judged; expanded pools change old baseline absolute nDCG values.",
                     "tuning": "Only dev selects parameters; old test/CISI are regression; confirmation queries were frozen before selection and unsupported cases remain scored zero."}})
    candidates = list(base.rglob("*")) + list(out.rglob("*"))
    candidates += [ROOT / name for name in ("optimization_config.json", "search_profile.json", "research_config.json")]
    candidates += list((ROOT / "scholargraph").glob("*.py"))
    candidates += [ROOT / "scripts" / name for name in ("optimize_search.py", "analyze_optimization.py")]
    manifest = out / "artifact_manifest.json"
    files = sorted({p for p in candidates if p.is_file() and p != manifest and p.suffix != ".tmp"})
    write_json(manifest, {"scope": "Frozen search optimization inputs, implementation and derived results; original sources and API responses additionally validated by app.py verify",
                          "files_sha256": {p.relative_to(ROOT).as_posix(): sha256(p) for p in files}})
    for name, summary in summaries.items():
        print(name, {method: round(summary["aggregates"][method]["pooled_ndcg10"], 4) for method in ("hybrid", "graph", "cross_encoder", "graph_cross_encoder")})


if __name__ == "__main__":
    analyze()
