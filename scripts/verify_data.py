"""Verify real-source provenance and byte-identical offline reproduction."""
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from acemap_kg.client import request_key, validate_response
from acemap_kg.graph import build_graph, read_cso
from main import load_config


def main():
    config = load_config()
    graph_path = ROOT / "data/graph.json"
    saved = graph_path.read_bytes()
    graph = build_graph(ROOT, config)
    assert graph_path.read_bytes() == saved, "Graph rebuild is not byte-identical"
    edges, _, _ = read_cso(ROOT / "data/source/CSO.3.5.csv.zip")
    by_row = {edge["source_row"]: edge for edge in edges}
    assert all(by_row.get(edge["source_row"]) == edge for edge in graph["edges"]), "A graph edge lacks original-source evidence"
    response_count = 0
    for folder in ["acemap_cache", "intent_cache"]:
        cache_dir = ROOT / "data" / folder
        manifest = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
        response_count += len(manifest["requests"])
        for key, entry in manifest["requests"].items():
            assert key == request_key(entry["endpoint"], entry["params"]), "Cache request key mismatch"
            raw = (cache_dir / (key + ".json")).read_bytes()
            assert hashlib.sha256(raw).hexdigest() == entry["response_sha256"], "Cache checksum mismatch"
            body = validate_response(json.loads(raw))
            assert len(body["results"]) == entry["result_count"], "Cached row count mismatch"
            assert entry["http_status"] == 200 and entry["endpoint"] == config["endpoint"]
    with tempfile.TemporaryDirectory(prefix="scholargraph-replay-") as directory:
        output = Path(directory)
        subprocess.run([sys.executable, str(ROOT / "main.py"), "benchmark", "--mode", "replay", "--output-dir", str(output)], check=True, cwd=ROOT)
        subprocess.run([sys.executable, str(ROOT / "main.py"), "benchmark-intent", "--mode", "replay", "--output-dir", str(output / "intent")], check=True, cwd=ROOT)
        files = sorted(output.rglob("*"))
        count = 0
        for reproduced in files:
            if reproduced.is_file():
                expected = ROOT / "results" / reproduced.relative_to(output)
                assert expected.is_file(), f"Missing reference result {expected}"
                assert reproduced.read_bytes() == expected.read_bytes(), f"Result mismatch: {expected}"
                count += 1
    summary = json.loads((ROOT / "results/summary.json").read_text(encoding="utf-8"))
    assert summary["all_queries_ok"], "A benchmark request failed"
    intent_summary = json.loads((ROOT / "results/intent/summary.json").read_text(encoding="utf-8"))
    assert intent_summary["all_checks_passed"], "An intent smoke case failed"
    print(f"VERIFIED: {len(graph['edges'])} source-backed edges, {response_count} checksummed real responses, {count} byte-identical result files.")


if __name__ == "__main__":
    main()
