"""Fetch a fixed list of ACL-hosted open papers; preserve original PDF bytes."""
import hashlib
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scholargraph.common import read_json, write_json
from scholargraph.corpus import collect_papers

IDS = ["2020.emnlp-main.550", "2021.eacl-main.74", "2021.naacl-main.466", "P19-1612",
       "2021.emnlp-main.224", "2022.acl-long.203", "2023.acl-long.125", "2021.findings-acl.191",
       "D18-1259", "D18-1241", "2021.naacl-main.45", "D19-1259", "2020.acl-main.653",
       "P19-1346", "P16-1035", "2023.emnlp-main.585", "2021.findings-acl.374", "D17-1090",
       "D16-1044", "D18-1167"]


def main():
    papers, _ = collect_papers(ROOT)
    lookup = {alias.lower(): paper for paper in papers for alias in paper["aliases"]}
    out = ROOT / "data/research"
    manifest_path = out / "fulltext_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {"schema_version": 1, "documents": []}
    previous = {item["doi"]: item for item in manifest["documents"]}
    records = []
    for aid in IDS:
        doi = "10.18653/v1/" + aid.lower()
        paper = lookup.get(doi)
        if paper is None:
            raise ValueError("Selected source not present in paper snapshots: " + aid)
        path = out / "fulltext" / (aid + ".pdf")
        old = previous.get(doi)
        if old and old.get("status") == "ok" and path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == old["sha256"]:
            records.append(old)
            continue
        url = "https://aclanthology.org/" + aid + ".pdf"
        record = {"doi": doi, "title": paper["title"], "authors": paper["authors"], "url": url,
                  "file": path.relative_to(ROOT).as_posix(), "license": "CC BY 4.0 (ACL material, 2016 onwards)",
                  "license_source": "https://aclanthology.org/faq/copyright/"}
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "ScholarGraph/2.0 (academic research)"})
            with urllib.request.urlopen(req, timeout=40) as response:
                raw = response.read(25 * 1024 * 1024 + 1)
            if not raw.startswith(b"%PDF-") or len(raw) > 25 * 1024 * 1024:
                raise ValueError("Response is not a bounded PDF")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            record.update(status="ok", sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw), retrieved_at_utc=datetime.now(timezone.utc).isoformat())
        except Exception as exc:
            record.update(status="error", error=type(exc).__name__)
        records.append(record)
        write_json(manifest_path, {**manifest, "documents": records + [old for old in manifest["documents"] if old["doi"] not in {r["doi"] for r in records}]})
        print(aid, record["status"], flush=True)
        time.sleep(0.4)
    manifest["documents"] = records
    write_json(manifest_path, manifest)
    print(json.dumps({"ok": sum(r["status"] == "ok" for r in records), "total": len(records)}))
    return 0 if all(r["status"] == "ok" for r in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
