"""Pinned, offline-capable cross-encoder with input-addressed score records."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .common import ROOT, read_json, sha256, write_json


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def settings(root=ROOT):
    cfg = read_json(Path(root) / "optimization_config.json")
    return {"model": cfg["reranker_model"], "revision": cfg["reranker_revision"],
            "max_length": cfg["reranker_max_length"], "score": "raw_single_logit", "dtype": "float16_on_cuda_float32_on_cpu"}


def download_reranker(root=ROOT):
    from huggingface_hub import snapshot_download
    root = Path(root)
    spec = settings(root)
    snapshot = Path(snapshot_download(spec["model"], revision=spec["revision"],
        cache_dir=str(root / "runtime/reranker_cache"),
        allow_patterns=["config.json", "model.safetensors", "tokenizer*", "sentencepiece*", "special_tokens_map.json", "README.md"]))
    files = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in snapshot.iterdir() if p.is_file()}
    manifest = {"spec": spec, "source": "https://huggingface.co/" + spec["model"], "license": "Apache-2.0", "files": files}
    write_json(root / "data/research/optimization/reranker_manifest.json", manifest)
    return manifest


class Reranker:
    def __init__(self, root=ROOT):
        self.root = Path(root)
        self.spec = settings(root)
        self.model = None

    def load(self):
        if self.model is not None:
            return
        import torch
        from sentence_transformers import CrossEncoder
        snapshot = (self.root / "runtime/reranker_cache" / ("models--" + self.spec["model"].replace("/", "--")) /
                    "snapshots" / self.spec["revision"])
        if not (snapshot / "model.safetensors").is_file():
            raise ValueError("Cross-encoder weights are missing. Run: python app.py download-reranker")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CrossEncoder(str(snapshot), max_length=self.spec["max_length"], device=device,
            activation_fn=torch.nn.Identity(), trust_remote_code=False, local_files_only=True,
            model_kwargs={"torch_dtype": torch.float16 if device == "cuda" else torch.float32})

    def score(self, query, papers, *, record_dir=None):
        documents = [p["title"] + "\n" + p["abstract"] for p in papers]
        inputs = {"spec": self.spec, "query": query,
                  "documents": [{"paper_id": p["paper_id"], "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
                                for p, text in zip(papers, documents)]}
        key = digest(inputs)
        directory = Path(record_dir) if record_dir else self.root / "runtime/reranker_scores"
        path = directory / (key + ".json")
        if path.exists():
            record = read_json(path)
            if record.get("inputs") != inputs or record.get("scores_sha256") != digest(record.get("scores")):
                raise ValueError("Cross-encoder score record failed input/integrity validation")
            values = np.asarray(record["scores"], dtype=np.float64)
        else:
            self.load()
            cfg = read_json(self.root / "optimization_config.json")
            values = np.asarray(self.model.predict(list(zip([query] * len(documents), documents)),
                batch_size=cfg["reranker_batch_size"], show_progress_bar=False, convert_to_numpy=True), dtype=np.float64).reshape(-1)
            write_json(path, {"inputs": inputs, "scores": values.tolist(), "scores_sha256": digest(values.tolist())})
        if values.shape != (len(papers),) or not np.isfinite(values).all():
            raise ValueError("Cross-encoder returned invalid scores")
        return values
