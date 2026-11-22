"""Extract a provenance-preserving CSO subgraph and plan one-hop query expansion."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict, deque
from pathlib import Path
from urllib.parse import unquote

TOPIC_PREFIX = "https://cso.kmi.open.ac.uk/topics/"
RELATIONS = {"superTopicOf", "relatedEquivalent", "preferentialEquivalent", "contributesTo"}
EQUIVALENT = {"relatedEquivalent", "preferentialEquivalent"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold().replace("_", " ")
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def uri_label(uri: str) -> str:
    return unquote(uri.rsplit("/", 1)[-1]).replace("_", " ")


def json_bytes(value) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json_bytes(value))


def read_cso(archive: Path):
    """Line numbers refer to CSV records in the unchanged official archive."""
    edges, labels = [], {}
    predicate_counts = Counter()
    with zipfile.ZipFile(archive) as source:
        name = next(n for n in source.namelist() if n.lower().endswith(".csv"))
        with source.open(name) as raw:
            for row_number, row in enumerate(csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig")), 1):
                if len(row) != 3:
                    raise ValueError(f"Malformed CSO record {row_number}")
                subject, predicate, obj = [value.strip().strip("<>") for value in row]
                relation = predicate.rsplit("#", 1)[-1]
                predicate_counts[predicate] += 1
                if not subject.startswith(TOPIC_PREFIX):
                    continue
                if relation == "label":
                    match = re.fullmatch(r'("(?:[^"\\]|\\.)*")@en\s*\.?', obj)
                    if match:
                        labels[subject] = json.loads(match.group(1))
                    elif re.search(r"@en\s*\.?$", obj):
                        # CSO's CSV export removes the RDF literal's quotes.
                        labels[subject] = re.sub(r"@en\s*\.?$", "", obj)
                if relation in RELATIONS and obj.startswith(TOPIC_PREFIX):
                    edges.append({"source": subject, "relation": relation,
                                  "target": obj, "source_row": row_number})
    return edges, labels, dict(sorted(predicate_counts.items()))


def build_graph(root: Path, config: dict) -> dict:
    archive = root / "data/source/CSO.3.5.csv.zip"
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != config["source_sha256"]:
        raise ValueError("CSO archive SHA-256 differs from the pinned source")
    edges, labels, predicate_counts = read_cso(archive)
    adjacency = defaultdict(set)
    for edge in edges:
        s, t, r = edge["source"], edge["target"], edge["relation"]
        if r == "superTopicOf":
            adjacency[s].add(t)  # broader -> narrower, never towards a parent
        elif r in EQUIVALENT:
            adjacency[s].add(t)
            adjacency[t].add(s)
    seeds = config.get("seed_topics", [config["root_topic"]])
    for seed in seeds:
        if seed not in labels:
            raise ValueError(f"CSO seed topic not found: {seed}")
    depths, queue = {seed: 0 for seed in seeds}, deque(seeds)
    while queue:
        current = queue.popleft()
        if depths[current] >= config["scope_depth"]:
            continue
        for target in sorted(adjacency[current]):
            if target not in depths:
                depths[target] = depths[current] + 1
                queue.append(target)
    selected = [edge for edge in edges if edge["source"] in depths and edge["target"] in depths]
    nodes = [{"id": node, "label": labels.get(node, uri_label(node)), "depth": depth}
             for node, depth in sorted(depths.items())]
    graph = {
        "schema_version": 1, "dataset": "CSO", "version": config["cso_version"],
        "root": config["root_topic"], "seeds": seeds,
        "scope_depth": config["scope_depth"], "source_sha256": digest,
        "scope_rule": "BFS: outgoing superTopicOf and bidirectional relatedEquivalent/preferentialEquivalent; each traversal costs one hop",
        "source_predicate_counts": predicate_counts, "nodes": nodes,
        "edges": sorted(selected, key=lambda e: (e["source"], e["relation"], e["target"], e["source_row"])),
    }
    write_json(root / "data/graph.json", graph)
    return graph


class TopicGraph:
    def __init__(self, data: dict):
        self.data = data
        self.nodes = {node["id"]: node for node in data["nodes"]}
        self.index = defaultdict(list)
        self.adjacency = defaultdict(list)
        for node in data["nodes"]:
            self.index[normalize(node["label"])].append(node["id"])
        for edge in data["edges"]:
            s, t, relation = edge["source"], edge["target"], edge["relation"]
            if relation == "superTopicOf" or relation in EQUIVALENT:
                self.adjacency[s].append((t, edge, "forward"))
            if relation in EQUIVALENT:
                self.adjacency[t].append((s, edge, "reverse"))

    @classmethod
    def load(cls, path: Path):
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def match(self, query: str):
        text = normalize(query)
        if text in self.index:
            return sorted(self.index[text])[0], "exact"
        matches = [(label, ids) for label, ids in self.index.items()
                   if len(label.split()) >= 2 and f" {label} " in f" {text} "]
        if not matches:
            return None, "unmatched"
        label, ids = sorted(matches, key=lambda pair: (-len(pair[0].split()), -len(pair[0]), pair[0]))[0]
        return sorted(ids)[0], "contained_phrase"

    def plan(self, query: str, config: dict) -> dict:
        keyword = " ".join(unicodedata.normalize("NFKC", query).split()).lower()
        if not keyword or not normalize(keyword):
            raise ValueError("Query must contain at least one letter or number")
        if len(keyword) > 300:
            raise ValueError("Query exceeds 300 characters")
        seed, match_type = self.match(keyword)
        original = {"keyword": keyword, "weight": config["original_weight"], "kind": "original", "evidence": None}
        plan = {"query": keyword, "match_type": match_type,
                "matched_topic": self.nodes.get(seed), "searches": [original]}
        if seed is None:
            return plan
        # Long queries carry intent beyond the matched topic. Do not issue a broad,
        # context-free neighbor query when that extra intent cannot be preserved.
        if match_type == "contained_phrase":
            plan["expansion_policy"] = "original_only_to_preserve_extra_query_terms"
            return plan
        candidates = {}
        seed_tokens = set(normalize(self.nodes[seed]["label"]).split())
        for target, edge, direction in self.adjacency[seed]:
            label = self.nodes[target]["label"]
            key = normalize(label)
            if key == normalize(keyword):
                continue
            kind = "equivalent" if edge["relation"] in EQUIVALENT else "narrower"
            weight = config["equivalent_weight"] if kind == "equivalent" else config["narrower_weight"]
            tokens = set(key.split())
            overlap = len(seed_tokens & tokens) / max(1, len(seed_tokens | tokens))
            candidate = {
                "keyword": label.lower(), "weight": weight, "kind": kind,
                "evidence": {**edge, "traversal": direction,
                             "from_topic": seed, "to_topic": target,
                             "from_label": self.nodes[seed]["label"], "to_label": label},
            }
            # Prefer near-equivalent labels, then lexical continuity; ties are stable.
            priority = (-weight, -overlap, key, target, edge["source_row"])
            if key not in candidates or priority < candidates[key][0]:
                candidates[key] = priority, candidate
        selected = sorted(candidates.values(), key=lambda item: item[0])[:config["max_expansions"]]
        plan["searches"].extend(candidate for _, candidate in selected)
        return plan
