"""Choose post-hoc illustrative wins/losses; never use them to tune the test run."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scholargraph.common import read_json, write_json


def main():
    base = ROOT / "results/research/sbert"
    with (base / "retrieval_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        metrics = list(csv.DictReader(stream))
    details = read_json(base / "retrieval_details.json")
    cases = []
    for query in read_json(ROOT / "data/research/retrieval_queries.json"):
        if query["split"] != "test":
            continue
        qid = query["id"]
        scores = {m["method"]: float(m["pooled_ndcg10"]) for m in metrics if m["query_id"] == qid}
        runs = details[qid]
        previous = {p["paper_id"]: p["rank"] for p in runs["hybrid"]["results"]}
        current = {p["paper_id"]: p["rank"] for p in runs["graph"]["results"]}
        changes = [{"paper_id": p["paper_id"], "title": p["title"], "hybrid_rank": previous.get(p["paper_id"]),
                    "graph_rank": p["rank"], "scores": p["scores"], "graph_paths": p["graph_paths"]}
                   for p in runs["graph"]["results"] if previous.get(p["paper_id"]) != p["rank"]]
        cases.append({**query, "hybrid_ndcg10": scores["hybrid"], "graph_ndcg10": scores["graph"],
                      "delta": scores["graph"] - scores["hybrid"], "changed_papers": changes,
                      "removed_from_top10": [p["title"] for p in runs["hybrid"]["results"] if p["paper_id"] not in current]})
    cases.sort(key=lambda c: (-c["delta"], c["id"]))
    write_json(base / "case_studies.json", {"selection": "Post-hoc illustrations: three largest test-query improvements and three largest declines; not confirmatory evidence", "wins": cases[:3], "losses": list(reversed(cases[-3:]))})
    print("Saved auditable post-hoc win/loss case studies.")


if __name__ == "__main__":
    main()
