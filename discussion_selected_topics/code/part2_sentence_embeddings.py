from __future__ import annotations

import math
import os
from collections import Counter

import numpy as np

from ..nn.tokenizer import BPETokenizer


class SubwordTfidfEmbedder:
    name = "BPE sub-word TF-IDF (offline)"

    def __init__(self, tokenizer: BPETokenizer, corpus: list[str]):
        self.tok = tokenizer
        docs = [self._grams(t) for t in corpus]
        df = Counter(g for d in docs for g in set(d))
        self.index = {g: i for i, g in enumerate(sorted(df))}
        n = len(docs)
        self.idf = np.array([math.log((1 + n) / (1 + df[g])) + 1 for g in sorted(df)], dtype=np.float32)

    def _grams(self, text: str) -> list[str]:
        toks = [t for t in self.tok.tokenize(text) if any(ch.isalnum() for ch in t)]
        return toks + [a + "|" + b for a, b in zip(toks, toks[1:])]

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), len(self.index)), dtype=np.float32)
        for row, text in enumerate(texts):
            for g, c in Counter(self._grams(text)).items():
                j = self.index.get(g)
                if j is not None:
                    out[row, j] = (1 + math.log(c)) * self.idf[j]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.clip(norms, 1e-8, None)

    def similarity(self, a: str, b: str) -> float:
        e = self.embed([a, b])
        return float(e[0] @ e[1])

    lo, hi = 0.03, 0.45


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.name = f"Sentence-Transformer ({model_name})"

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))

    def similarity(self, a: str, b: str) -> float:
        e = self.embed([a, b])
        return float(e[0] @ e[1])

    lo, hi = 0.15, 0.75


def build_embedder(tokenizer: BPETokenizer, corpus: list[str]):
    choice = os.getenv("MASAAR_EMBEDDINGS", "auto").lower()
    if choice != "local":
        try:
            return SentenceTransformerEmbedder(os.getenv("MASAAR_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
        except Exception:
            pass
    return SubwordTfidfEmbedder(tokenizer, corpus)


def calibrate(embedder, cosine: float) -> float:
    return float(min(1.0, max(0.0, (cosine - embedder.lo) / (embedder.hi - embedder.lo))))
