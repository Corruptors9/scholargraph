"""Dense multilingual embeddings, with an explicit, reproducible LSA alternative."""
from __future__ import annotations

import importlib.metadata
from pathlib import Path

import numpy as np

from .common import ROOT, config, read_json, read_jsonl, sha256, write_json


def unit(values):
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=-1, keepdims=True), 1e-12)


def encoder_spec(cfg, backend):
    return ({"backend": "sbert", "model": cfg["embedding_model"], "revision": cfg["embedding_revision"], "max_tokens": cfg["embedding_max_tokens"]}
            if backend == "sbert" else {"backend": "lsa", "algorithm": "tfidf-bigram-svd-v1"})


class Encoder:
    def __init__(self, root=ROOT, backend="sbert", *, allow_download=False, index_dir=None):
        self.root, self.backend = Path(root), backend
        self.cfg = config(self.root)
        if backend == "sbert":
            from sentence_transformers import SentenceTransformer
            manifest = self.root / self.cfg["corpus_dir"] / "model_manifest.json"
            revision = read_json(manifest)["revision"] if manifest.exists() else self.cfg["embedding_revision"]
            reference = self.cfg["embedding_model"]
            if not allow_download:
                snapshot = self.root / "runtime/model_cache" / ("models--" + reference.replace("/", "--")) / "snapshots" / revision
                if not (snapshot / "modules.json").exists():
                    raise ValueError("Embedding model is not cached; run app.py download-model first")
                reference = str(snapshot)
            self.model = SentenceTransformer(reference, revision=revision,
                cache_folder=str(self.root / "runtime/model_cache"), local_files_only=not allow_download, trust_remote_code=False)
            self.model.max_seq_length = self.cfg["embedding_max_tokens"]
        elif backend == "lsa":
            data = Path(index_dir) if index_dir else self.root / self.cfg["corpus_dir"] / "index_lsa"
            from sklearn.feature_extraction.text import TfidfVectorizer
            meta = read_json(data / "lsa_vocabulary.json")
            arrays = np.load(data / "lsa_projection.npz", allow_pickle=False)
            self.vectorizer = TfidfVectorizer(vocabulary=meta, lowercase=False, stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
            self.vectorizer.fit(["initialization"])
            self.vectorizer.idf_ = arrays["idf"]
            self.components = arrays["components"]
        else:
            raise ValueError("Encoder must be sbert or lsa; no silent model fallback")

    def encode(self, texts):
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if self.backend == "sbert":
            return self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=len(texts) > 100).astype(np.float32)
        return unit(self.vectorizer.transform([text.lower() for text in texts]) @ self.components.T)


def download_model(root=ROOT):
    from huggingface_hub import HfApi
    root = Path(root)
    cfg = config(root)
    revision = HfApi().model_info(cfg["embedding_model"], revision=cfg["embedding_revision"]).sha
    write_json(root / cfg["corpus_dir"] / "model_manifest.json", {"model": cfg["embedding_model"], "revision": revision,
               "source": "https://huggingface.co/" + cfg["embedding_model"], "license": "Apache-2.0", "dimension": 384,
               "max_tokens": cfg["embedding_max_tokens"], "sentence_transformers": importlib.metadata.version("sentence-transformers"),
               "transformers": importlib.metadata.version("transformers")})
    Encoder(root, "sbert", allow_download=True)
    return {"model": cfg["embedding_model"], "revision": revision, "ready": True}


def build_index(root=ROOT, backend="sbert", corpus_dir=None):
    root = Path(root)
    cfg = config(root)
    base = Path(corpus_dir) if corpus_dir else root / cfg["corpus_dir"]
    papers, chunks = read_jsonl(base / "papers.jsonl"), read_jsonl(base / "chunks.jsonl")
    concepts = read_json(root / "data/graph.json")["nodes"]
    by_id = {p["paper_id"]: p for p in papers}
    paper_text = [p["title"] + ". " + p["abstract"] for p in papers]
    chunk_text = [by_id[c["paper_id"]]["title"] + ". " + c["text"] for c in chunks]
    concept_text = [c["label"] for c in concepts]
    texts = paper_text + chunk_text + concept_text
    out = base / ("index" if backend == "sbert" else "index_lsa")
    out.mkdir(parents=True, exist_ok=True)
    if backend == "lsa":
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True, max_features=24000)
        matrix = vectorizer.fit_transform(texts)
        svd = TruncatedSVD(n_components=min(192, min(matrix.shape) - 1), random_state=42)
        embeddings = unit(svd.fit_transform(matrix))
        write_json(out / "lsa_vocabulary.json", {word: int(index) for word, index in vectorizer.vocabulary_.items()})
        np.savez_compressed(out / "lsa_projection.npz", idf=vectorizer.idf_.astype(np.float32), components=svd.components_.astype(np.float32))
    else:
        embeddings = Encoder(root, backend).encode(texts)
    a, b = len(papers), len(papers) + len(chunks)
    for name, array in (("papers", embeddings[:a]), ("chunks", embeddings[a:b]), ("concepts", embeddings[b:])):
        np.save(out / (name + ".npy"), array.astype(np.float32), allow_pickle=False)
    manifest = {"backend": backend, "dimension": embeddings.shape[1], "paper_ids": [p["paper_id"] for p in papers],
                "encoder_spec": encoder_spec(cfg, backend),
                "chunk_ids": [c["chunk_id"] for c in chunks], "concept_ids": [c["id"] for c in concepts],
                "corpus_manifest_sha256": sha256(base / "corpus_manifest.json"),
                "model_manifest_sha256": sha256(base / "model_manifest.json") if backend == "sbert" else None,
                "files_sha256": {p.name: sha256(p) for p in sorted(out.iterdir()) if p.is_file() and p.name != "manifest.json"}}
    write_json(out / "manifest.json", manifest)
    return {"backend": backend, "papers": len(papers), "chunks": len(chunks), "dimension": embeddings.shape[1]}
