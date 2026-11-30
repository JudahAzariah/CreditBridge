"""Text -> vectors. Default: BAAI/bge-small-en-v1.5 (free, runs locally via fastembed).

TF-IDF is a fallback for machines that cannot download the model; it is also a useful
second baseline (pure word overlap) to compare against.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from . import config

BGE_MODEL = "BAAI/bge-small-en-v1.5"
# bge models retrieve better when queries carry this instruction prefix.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BgeEmbedder:
    name = "bge-small-en-v1.5"

    def __init__(self):
        from fastembed import TextEmbedding

        self._model = TextEmbedding(BGE_MODEL)

    def fit(self, texts: list[str]) -> None:  # pretrained: nothing to fit
        pass

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self._model.embed(texts)), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return np.array(list(self._model.embed([BGE_QUERY_PREFIX + text]))[0], dtype=np.float32)

    def save(self, path: Path) -> None:
        pass

    def load(self, path: Path) -> None:
        pass


class TfidfEmbedder:
    name = "tfidf"

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)

    def fit(self, texts: list[str]) -> None:
        self._vec.fit(texts)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._vec.transform(texts).toarray().astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._vec.transform([text]).toarray()[0].astype(np.float32)

    def save(self, path: Path) -> None:
        path.write_bytes(pickle.dumps(self._vec))

    def load(self, path: Path) -> None:
        self._vec = pickle.loads(path.read_bytes())


def get_embedder(kind: str | None = None):
    kind = kind or config.EMBEDDER
    return TfidfEmbedder() if kind == "tfidf" else BgeEmbedder()
