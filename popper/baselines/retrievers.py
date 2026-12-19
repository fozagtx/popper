"""Retrieval arms B and C over the packed corpus: real SQLite FTS5 and a vector retriever.

The vector retriever uses an Embedder interface. The default is a lightweight hashed TF-IDF embedder
(numpy, no model download). sentence-transformers/FAISS are impractical offline here; if
`sentence_transformers` is installed `SentenceTransformerEmbedder` can be used instead. Disclosed in the README.
"""
from __future__ import annotations

import hashlib
import math
import re
import sqlite3
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..corpus.model import Corpus
from ..corpus.packer import render_block


@dataclass
class Chunk:
    chunk_id: int
    paper_id: str
    anchors: list[str]
    text: str


def blocks_text(corpus: Corpus):
    for pid, d in corpus.docs.items():
        for b in d.blocks:
            if b.kind == "bib":
                continue
            yield pid, b.anchor, render_block(b)


def make_chunks(corpus: Corpus, size: int, overlap: int = 0) -> list[Chunk]:
    """Chunks never cross papers; each carries the anchors it contains. Overlap in characters."""
    chunks: list[Chunk] = []
    for pid, d in corpus.docs.items():
        buf, anchors = "", []
        for b in d.blocks:
            if b.kind == "bib":
                continue
            seg = render_block(b) + "\n"
            for i in range(0, len(seg), size):  # split oversize blocks
                part = seg[i:i + size]
                if len(buf) + len(part) > size and buf:
                    chunks.append(Chunk(len(chunks), pid, anchors, buf))
                    tail = buf[-overlap:] if overlap else ""
                    buf, anchors = tail, anchors[-1:] if overlap else []
                buf += part
                if b.anchor not in anchors:
                    anchors.append(b.anchor)
        if buf.strip():
            chunks.append(Chunk(len(chunks), pid, anchors, buf))
    return chunks


class Fts5Retriever:
    """Condition B: 4,096-character chunks in SQLite FTS5, BM25 top-k."""

    def __init__(self, corpus: Corpus, size: int = 4096):
        self.chunks = make_chunks(corpus, size)
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE VIRTUAL TABLE c USING fts5(text, chunk_id UNINDEXED)")
        self.db.executemany("INSERT INTO c(text, chunk_id) VALUES (?, ?)", [(c.text, c.chunk_id) for c in self.chunks])

    def search(self, query: str, k: int = 8, exclude_paper: str | None = None) -> list[Chunk]:
        terms = [t for t in re.findall(r"[A-Za-z0-9]{3,}", query)][:40]
        if not terms:
            return []
        q = " OR ".join(f'"{t}"' for t in terms)
        rows = self.db.execute("SELECT chunk_id FROM c WHERE c MATCH ? ORDER BY bm25(c) LIMIT ?", (q, k * 3)).fetchall()
        out = [self.chunks[r[0]] for r in rows if not (exclude_paper and self.chunks[r[0]].paper_id == exclude_paper)]
        return out[:k]


class Embedder(Protocol):
    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...


class HashedTfidfEmbedder:
    def __init__(self, dim: int = 1 << 15):
        self.dim, self.idf = dim, None

    def _tok(self, t: str):
        return re.findall(r"[a-z0-9]{2,}", t.lower())

    def _h(self, w: str) -> int:
        return int.from_bytes(hashlib.blake2b(w.encode(), digest_size=4).digest(), "little") % self.dim

    def fit(self, texts):
        df = np.zeros(self.dim)
        for t in texts:
            for h in {self._h(w) for w in self._tok(t)}:
                df[h] += 1
        self.idf = np.log((1 + len(texts)) / (1 + df)) + 1

    def embed(self, texts):
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in self._tok(t):
                m[i, self._h(w)] += 1
            m[i] = np.log1p(m[i]) * (self.idf if self.idf is not None else 1)
        n = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(n == 0, 1, n)


class SentenceTransformerEmbedder:  # optional heavy path
    def __init__(self, name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(name)

    def fit(self, texts):
        pass

    def embed(self, texts):
        return np.asarray(self.m.encode(texts, normalize_embeddings=True), dtype=np.float32)


class VectorRetriever:
    """Condition C: ~1,000-token (~3,500-char) overlapping chunks, embeddings, cosine top-k."""

    def __init__(self, corpus: Corpus, embedder: Embedder | None = None, size: int = 3500, overlap: int = 700):
        self.chunks = make_chunks(corpus, size, overlap)
        self.emb = embedder or HashedTfidfEmbedder()
        self.emb.fit([c.text for c in self.chunks])
        self.mat = self.emb.embed([c.text for c in self.chunks])

    def search(self, query: str, k: int = 8, exclude_paper: str | None = None) -> list[Chunk]:
        v = self.emb.embed([query])[0]
        sims = self.mat @ v
        order = np.argsort(-sims)
        out = [self.chunks[i] for i in order if not (exclude_paper and self.chunks[i].paper_id == exclude_paper)]
        return out[:k]
