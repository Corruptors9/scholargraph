from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n")
    temporary.replace(path)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_jsonl(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for value in values:
            stream.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stable_id(prefix, text):
    return prefix + "_" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def config(root=ROOT):
    cfg = read_json(Path(root) / "research_config.json")
    if not 0 <= cfg["chunk_overlap_words"] < cfg["chunk_words"]:
        raise ValueError("Require 0 <= chunk overlap < chunk size")
    if not 0 <= cfg["graph_weight"] <= 1 or not 0 <= cfg["graph_semantic_gate"] <= 1:
        raise ValueError("Graph weight and semantic gate must be between 0 and 1")
    if not 0 <= cfg["graph_max_hops"] <= 3 or not 10 <= cfg["candidate_budget"] <= 500:
        raise ValueError("Graph depth must be 0..3 and candidate budget 10..500")
    if cfg["evidence_max_chunks"] < 1 or cfg["evidence_max_per_paper"] < 1 or cfg["evidence_max_chars"] < 100:
        raise ValueError("Evidence budgets must be positive")
    return cfg


def load_env(path=ROOT / ".env"):
    """A small dotenv reader. Never log values; explicit process settings win."""
    path = Path(path)
    if path.is_file():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            name, value = line.removeprefix("export ").split("=", 1)
            name, value = name.strip(), value.strip()
            if value[:1] in ("'", '"') and value[-1:] == value[:1]:
                value = value[1:-1]
            if name.replace("_", "").isalnum():
                os.environ.setdefault(name, value)
