"""Derive a frozen paper/concept/evidence graph from checksummed public sources."""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path

from acemap_kg.graph import normalize
from acemap_kg.search import normalize_paper
from .common import ROOT, config, read_json, sha256, stable_id, write_json, write_jsonl


def windows(text, size=150, overlap=30):
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < chunk size")
    words = list(re.finditer(r"\S+", text))
    start = 0
    while start < len(words):
        end = min(start + size, len(words))
        a, b = words[start].start(), words[end - 1].end()
        yield a, b, text[a:b]
        if end == len(words):
            break
        start = end - overlap


def clean_page(text):
    text = re.sub(r"(?<=\w)-\s*\n\s*(?=\w)", "", text)
    return re.sub(r"\s+", " ", text).strip()


def extract_abstract(first_page):
    match = re.search(r"(?:^|\n)\s*Abstract\s*\n(.*?)(?=\n\s*(?:1\s+)?Introduction\b|\n\s*1\s*\nIntroduction\b)", first_page, re.S | re.I)
    value = clean_page(match.group(1)) if match else ""
    return value if 35 <= len(value.split()) <= 700 else ""


def bibliographic_only(text):
    return bool(re.search(r"proceedings of the|lecture notes in computer science|annual meeting of the", text, re.I)
                and not re.search(r"\b(?:we|propose|present|introduce|investigate|this paper|this study)\b", text, re.I)
                and len(text) < 1400)


def collect_papers(root=ROOT):
    """Title/year merges repository preprint variants; all identifiers survive."""
    groups, inputs = {}, {}
    for folder in ("acemap_cache", "intent_cache"):
        base = root / "data" / folder
        manifest = read_json(base / "manifest.json")
        inputs[(base / "manifest.json").relative_to(root).as_posix()] = sha256(base / "manifest.json")
        for key, entry in sorted(manifest["requests"].items()):
            path = base / (key + ".json")
            digest = sha256(path)
            if digest != entry["response_sha256"]:
                raise ValueError("Source response checksum mismatch: " + path.name)
            relative = path.relative_to(root).as_posix()
            inputs[relative] = digest
            for row, raw in enumerate(read_json(path)["results"]):
                paper = normalize_paper(raw, include_intent_metadata=True)
                title_year = normalize(paper["title"]) + "|" + str(paper["year"])
                pid = stable_id("p", title_year)
                if pid not in groups:
                    groups[pid] = {**paper, "paper_id": pid, "key": pid, "aliases": [], "sources": [], "oa_urls": []}
                existing = groups[pid]
                if len(paper["abstract"]) > len(existing["abstract"]):
                    existing["abstract"] = paper["abstract"]
                if paper["doi"] and (not existing["doi"] or "10.48550/" in existing["doi"]):
                    existing["doi"], existing["url"] = paper["doi"], paper["url"]
                existing["cited_by_count"] = max(existing.get("cited_by_count") or 0, paper.get("cited_by_count") or 0)
                for field in ("authors", "institutions", "concepts", "topics"):
                    for value in paper[field]:
                        if value not in existing[field]:
                            existing[field].append(value)
                for alias in (paper["doi"], paper["acemap_id"]):
                    if alias and alias not in existing["aliases"]:
                        existing["aliases"].append(alias)
                oa = (raw.get("open_access") or {}).get("oa_url")
                if oa and oa not in existing["oa_urls"]:
                    existing["oa_urls"].append(oa)
                existing["sources"].append({"file": relative, "row": row, "sha256": digest})
    return sorted(groups.values(), key=lambda p: p["paper_id"]), inputs


def align_concepts(paper, graph):
    title, abstract = normalize(paper["title"]), normalize(paper["abstract"])
    metadata = {normalize(label) for label in paper["concepts"] + paper["topics"]}
    links = []
    for node in graph["nodes"]:
        label = normalize(node["label"])
        if label in metadata:
            field, confidence = "metadata_label", 1.0
        elif len(label.split()) >= 2 and " " + label + " " in " " + title + " ":
            field, confidence = "title_exact_phrase", 0.95
        elif len(label.split()) >= 2 and " " + label + " " in " " + abstract + " ":
            field, confidence = "abstract_exact_phrase", 0.85
        else:
            continue
        links.append({"concept_id": node["id"], "label": node["label"], "confidence": confidence,
                      "method": field, "evidence": node["label"]})
    return links


def build_corpus(root=ROOT):
    root = Path(root)
    cfg = config(root)
    out = root / cfg["corpus_dir"]
    papers, inputs = collect_papers(root)
    graph_path = root / "data/graph.json"
    graph = read_json(graph_path)
    inputs["data/graph.json"] = sha256(graph_path)
    registry_path = out / "fulltext_manifest.json"
    registry = read_json(registry_path) if registry_path.exists() else {"documents": []}
    registry_map = {record["doi"].lower(): record for record in registry["documents"] if record.get("status") == "ok"}
    if registry_path.exists():
        inputs[registry_path.relative_to(root).as_posix()] = sha256(registry_path)
    chunks, pages, links = [], [], []
    fulltext_readers = {}
    for paper in papers:
        full = next((registry_map[alias.lower()] for alias in paper["aliases"] if alias.lower() in registry_map), None)
        paper["abstract_source"] = {"kind": "acemap", "page": None}
        if full:
            from pypdf import PdfReader
            path = root / full["file"]
            if sha256(path) != full["sha256"]:
                raise ValueError("Full text checksum mismatch: " + path.name)
            reader = PdfReader(path)
            fulltext_readers[paper["paper_id"]] = reader
            raw_first_page = reader.pages[0].extract_text() or ""
            abstract = extract_abstract(raw_first_page)
            if abstract:
                paper["abstract_raw"] = paper["abstract"]
                paper["abstract"] = abstract
                paper["abstract_source"] = {"kind": "fulltext", "file": full["file"], "sha256": full["sha256"], "page": 1,
                    "page_char_start": clean_page(raw_first_page).find(abstract)}
        if bibliographic_only(paper["abstract"]):
            paper["abstract_raw"] = paper["abstract"]
            paper["abstract"] = ""
            paper["abstract_source"]["quality_flag"] = "bibliographic_metadata_not_abstract"
    for paper in papers:
        pid = paper["paper_id"]
        paper["concept_links"] = align_concepts(paper, graph)
        paper["has_abstract"] = bool(paper["abstract"])
        paper["fulltext_pages"] = 0
        for link in paper["concept_links"]:
            links.append({"source": pid, "target": link["concept_id"], "relation": "mentions_concept", **{k: v for k, v in link.items() if k != "concept_id"}})
        def add_chunk(text, source_type, locator, source_file, source_hash, start, end):
            if len(text.split()) < 15:
                return
            cid = stable_id("c", pid + "|" + source_type + "|" + str(locator) + "|" + str(start) + "|" + text)
            chunks.append({"chunk_id": cid, "paper_id": pid, "text": text,
                           "source_type": source_type, "page": locator, "char_start": start, "char_end": end,
                           "source_file": source_file, "source_sha256": source_hash,
                           "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()})
            links.append({"source": cid, "target": pid, "relation": "belongs_to"})
        if paper["abstract"]:
            provenance = (paper["abstract_source"] if paper["abstract_source"]["kind"] == "fulltext" else
                next((s for s in paper["sources"] if read_json(root / s["file"])["results"][s["row"]].get("abstract") == paper["abstract"]), paper["sources"][0]))
            for start, end, text in windows(paper["abstract"], cfg["chunk_words"], cfg["chunk_overlap_words"]):
                add_chunk(text, "abstract", paper["abstract_source"]["page"], provenance["file"], provenance["sha256"], start, end)
        full = next((registry_map[alias.lower()] for alias in paper["aliases"] if alias.lower() in registry_map), None)
        if full:
            from pypdf import PdfReader
            path = root / full["file"]
            digest = sha256(path)
            if digest != full["sha256"]:
                raise ValueError("Full text checksum mismatch: " + path.name)
            inputs[full["file"]] = digest
            reader = fulltext_readers[pid]
            paper["fulltext_pages"] = len(reader.pages)
            paper["fulltext_url"] = full["url"]
            paper["fulltext_file"] = full["file"]
            for number, page in enumerate(reader.pages, 1):
                raw = page.extract_text() or ""
                # A section heading marks the start of bibliography, not an evidence source.
                bibliography = re.search(r"(?m)^\s*(?:References|Bibliography)\s*$", raw)
                if bibliography:
                    raw = raw[:bibliography.start()]
                text = clean_page(raw)
                pages.append({"paper_id": pid, "page": number, "text": text, "source_file": full["file"], "source_sha256": digest})
                for start, end, value in windows(text, cfg["chunk_words"], cfg["chunk_overlap_words"]):
                    add_chunk(value, "fulltext", number, full["file"], digest, start, end)
                if bibliography:
                    break
    papers.sort(key=lambda p: p["paper_id"])
    chunks.sort(key=lambda c: c["chunk_id"])
    write_jsonl(out / "papers.jsonl", papers)
    write_jsonl(out / "chunks.jsonl", chunks)
    write_jsonl(out / "pages.jsonl", pages)
    nodes = ([{"id": node["id"], "type": "concept", "label": node["label"]} for node in graph["nodes"]]
             + [{"id": p["paper_id"], "type": "paper", "label": p["title"]} for p in papers]
             + [{"id": c["chunk_id"], "type": "chunk", "paper_id": c["paper_id"], "page": c["page"]} for c in chunks])
    write_json(out / "knowledge_graph.json", {"schema_version": 1, "nodes": nodes, "edges": graph["edges"] + links,
               "semantics": "CSO edges retain original semantics. mentions_concept is a heuristic alignment, not a factual claim about method use or experimental performance."})
    summary = {"schema_version": 1, "papers": len(papers), "papers_with_abstract": sum(p["has_abstract"] for p in papers),
               "papers_with_fulltext": sum(p["fulltext_pages"] > 0 for p in papers), "indexed_pages": len(pages),
               "abstracts_enriched_from_pdf": sum(p["abstract_source"]["kind"] == "fulltext" for p in papers),
               "bibliographic_fields_excluded": sum(bool(p["abstract_source"].get("quality_flag")) for p in papers),
               "chunks": len(chunks), "chunk_types": dict(Counter(c["source_type"] for c in chunks)),
               "concepts": len(graph["nodes"]), "concept_edges": len(graph["edges"]), "alignment_edges": sum(len(p["concept_links"]) for p in papers),
               "papers_with_concept_links": sum(bool(p["concept_links"]) for p in papers), "input_sha256": dict(sorted(inputs.items())),
               "outputs_sha256": {name: sha256(out / name) for name in ("papers.jsonl", "chunks.jsonl", "pages.jsonl", "knowledge_graph.json")},
               "deduplication": "normalized title + publication year; preserve DOI/Acemap aliases and all raw-source rows",
               "chunking": {"words": cfg["chunk_words"], "overlap": cfg["chunk_overlap_words"]}}
    write_json(out / "corpus_manifest.json", summary)
    return summary
