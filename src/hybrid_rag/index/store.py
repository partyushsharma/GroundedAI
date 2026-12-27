"""Immutable local snapshots. Publish only after all files have been written."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

import sys

if sys.platform == 'darwin':
    import torch  # Load the PyTorch OpenMP runtime before FAISS.

import faiss
import numpy as np

from hybrid_rag.ingest.corpus import digest, load_corpus

MODELS = {"bge": "BAAI/bge-base-en-v1.5", "e5": "intfloat/e5-large-v2",
          "nomic": "nomic-ai/nomic-embed-text-v1.5"}


class Encoder:
    def __init__(self, name, dim=None):
        from sentence_transformers import SentenceTransformer
        if dim is not None and (name != "nomic" or dim not in (128, 256, 768)):
            raise ValueError("Truncation requires Nomic with 128, 256 or 768 dimensions")
        options = {}
        if name == "nomic":
            options = dict(trust_remote_code=True, revision="e9b6763023c676ca8431644204f50c2b100d9aab",
                           model_kwargs={"code_revision": "7710840340a098cfb869c4f65e87cf2b1b70caca"})
        self.model = SentenceTransformer(MODELS[name], **options,
                                         device=os.getenv("RAG_DEVICE", "cpu"))
        self.name, self.dim = name, dim

    def encode(self, texts, query=False):
        prefix = {"bge": "", "e5": "query: " if query else "passage: ",
                  "nomic": "search_query: " if query else "search_document: "}[self.name]
        vectors = self.model.encode([prefix + t for t in texts], batch_size=16,
                                    show_progress_bar=len(texts) > 100).astype("float32")
        if self.name == "nomic":
            vectors -= vectors.mean(axis=1, keepdims=True)
            vectors = vectors[:, :self.dim].copy()
        faiss.normalize_L2(vectors)
        return vectors


def make_index(vectors, kind):
    n, width = vectors.shape
    if kind == "flat":
        index = faiss.IndexFlatIP(width)
    elif kind == "hnsw":
        index = faiss.IndexHNSWFlat(width, 32, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efSearch = 64
    elif kind == "ivf":
        lists = max(1, min(int(n ** .5), n // 40))
        index = faiss.IndexIVFFlat(faiss.IndexFlatIP(width), width, lists, faiss.METRIC_INNER_PRODUCT)
        index.train(vectors)
        index.nprobe = min(8, lists)
    else:
        raise ValueError(kind)
    index.add(vectors)
    return index


def build(data, root, model="bge", kind="flat", dim=None, contextual=False):
    rows, sources = load_corpus(data)
    if contextual:
        for row in rows:
            meta = row["meta"]
            context = " | ".join(str(meta[k]) for k in (
                "circular_number", "version_date", "section_header") if meta.get(k))
            row["search_text"] = (context or meta["pdf_name"]) + "\n\n" + row["text"]
    vectors = Encoder(model, dim).encode([x.get("search_text", x["text"]) for x in rows])
    return publish(root, model, dim, contextual, kind, rows, sources, vectors)


def checksums(folder):
    return {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
            for name in ("search.faiss", "vectors.npy", "rows.json")}


def publish(root, model, dim, contextual, kind, rows, sources, vectors):
    index = make_index(vectors, kind)
    root.mkdir(exist_ok=True, parents=True)
    folder = Path(tempfile.mkdtemp(dir=root, prefix="snapshot-"))
    faiss.write_index(index, str(folder / "search.faiss"))
    np.save(folder / "vectors.npy", vectors)
    (folder / "rows.json").write_text(json.dumps(rows))
    manifest = dict(model=model, kind=kind, dim=dim, contextual=contextual, sources=sources,
                    checksums=checksums(folder), corpus=digest(rows), count=len(rows), snapshot=folder.name)
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2))
    pointer = root / (folder.name + ".tmp")
    pointer.write_text(folder.name)
    pointer.replace(root / "CURRENT")
    return manifest


def open_snapshot(root):
    folder = root / (root / "CURRENT").read_text().strip()
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest.get("checksums") != checksums(folder) or manifest["snapshot"] != folder.name:
        raise ValueError("Damaged or outdated index. Run hybrid-rag build.")
    rows = json.loads((folder / "rows.json").read_text())
    vectors = np.load(folder / "vectors.npy", allow_pickle=False)
    index = faiss.read_index(str(folder / "search.faiss"))
    if manifest["count"] != len(rows) or digest(rows) != manifest["corpus"] or vectors.shape != (len(rows), index.d) or index.ntotal != len(rows):
        raise ValueError("Mismatched snapshot")
    return manifest, rows, vectors, index
