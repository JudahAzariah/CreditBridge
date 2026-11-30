"""ChromaDB vector store: one collection per (school, embedder)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from . import catalog_ingest, config
from .embeddings import get_embedder
from .schemas import CatalogCourse


@lru_cache(maxsize=1)
def _client():
    import chromadb

    return chromadb.PersistentClient(path=str(config.INDEX_DIR))


def _collection_name(school: str, embedder_name: str) -> str:
    return f"{catalog_ingest.slug(school)}__{embedder_name.replace('.', '_')}"[:63]


@lru_cache(maxsize=4)
def _embedder(kind: str):
    return get_embedder(kind)


def build(school: str, embedder_kind: str | None = None) -> int:
    """(Re)build the vector index for one school's catalog. Returns the course count."""
    courses = catalog_ingest.load(school)
    if not courses:
        raise ValueError(f"No catalog saved for {school}. Ingest it first.")
    kind = embedder_kind or config.EMBEDDER
    emb = _embedder(kind)
    texts = [c.embed_text() for c in courses]
    emb.fit(texts)
    vectors = emb.embed_documents(texts)

    client = _client()
    name = _collection_name(school, emb.name)
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(name, embedding_function=None, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c.doc_id for c in courses],
        embeddings=vectors.tolist(),
        documents=texts,
        metadatas=[{"code": c.code} for c in courses],
    )
    emb.save(config.INDEX_DIR / f"{name}.vec")
    return len(courses)


def is_built(school: str, embedder_kind: str | None = None) -> bool:
    kind = embedder_kind or config.EMBEDDER
    name = _collection_name(school, "tfidf" if kind == "tfidf" else "bge-small-en-v1.5")
    return name in {c.name for c in _client().list_collections()}


def search(school: str, query: str, k: int = config.TOP_K,
           embedder_kind: str | None = None) -> list[tuple[CatalogCourse, float]]:
    """Return the k most similar courses at `school` with cosine similarity in [0, 1]."""
    kind = embedder_kind or config.EMBEDDER
    emb = _embedder(kind)
    name = _collection_name(school, emb.name)
    vec_path = config.INDEX_DIR / f"{name}.vec"
    if vec_path.exists():
        emb.load(vec_path)
    q = emb.embed_query(query)
    if not np.any(q):                      # TF-IDF: no shared words at all
        return []
    col = _client().get_collection(name, embedding_function=None)
    res = col.query(query_embeddings=[q.tolist()], n_results=k)
    by_id = {c.doc_id: c for c in catalog_ingest.load(school)}
    out = []
    for doc_id, dist in zip(res["ids"][0], res["distances"][0]):
        if doc_id in by_id:
            out.append((by_id[doc_id], round(max(0.0, 1.0 - float(dist)), 4)))
    return out
