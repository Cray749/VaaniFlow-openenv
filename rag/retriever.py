"""
Cosine Similarity Retriever.
sim(A, B) = A·B  (since embeddings are L2-normalised)
Falls back to keyword matching if sentence-transformers unavailable.
"""

import os
from typing import Dict, List, Optional

import numpy as np

_KB: Dict = {}


def _load():
    global _KB
    if _KB:
        return
    base = os.path.join(os.path.dirname(__file__), "knowledge_base")
    for domain in ("billing", "auth", "fraud"):
        path = os.path.join(base, f"{domain}_policy.txt")
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        sentences = [s.strip() for s in text.replace("\n", " ").split(". ") if len(s.strip()) > 20]
        chunks = []
        for i in range(0, len(sentences), 3):
            chunks.append(". ".join(sentences[i : i + 3]) + ".")
        try:
            from rag.embeddings import embed
            vecs = embed(chunks)
            _KB[domain] = {"chunks": chunks, "vecs": vecs, "mode": "embed"}
        except Exception:
            _KB[domain] = {"chunks": chunks, "vecs": None, "mode": "keyword"}


def _keyword_match(keywords: List[str], chunks: List[str]) -> Optional[str]:
    best_score, best_chunk = -1, None
    for chunk in chunks:
        score = sum(1 for kw in keywords if kw.lower() in chunk.lower())
        if score > best_score:
            best_score, best_chunk = score, chunk
    return best_chunk if best_score > 0 else None


def retrieve(keywords: List[str], domain: str = "billing", top_k: int = 1) -> Optional[str]:
    """Return most relevant policy chunk, or None if nothing relevant."""
    _load()
    domains = [domain] if domain in _KB else list(_KB.keys())
    query   = " ".join(keywords)
    if not query.strip():
        return None

    best_score, best_chunk = -1.0, None

    for d in domains:
        kb = _KB.get(d, {})
        chunks = kb.get("chunks", [])
        if not chunks:
            continue

        if kb.get("mode") == "embed" and kb.get("vecs") is not None:
            try:
                from rag.embeddings import embed
                qvec   = embed([query])[0]
                scores = np.dot(kb["vecs"], qvec)
                idx    = int(np.argmax(scores))
                if float(scores[idx]) > best_score:
                    best_score = float(scores[idx])
                    best_chunk = chunks[idx]
            except Exception:
                chunk = _keyword_match(keywords, chunks)
                if chunk:
                    best_chunk = chunk
                    best_score = 0.5
        else:
            chunk = _keyword_match(keywords, chunks)
            if chunk:
                best_chunk = chunk
                best_score = 0.5

    # Threshold: only return if minimally relevant
    if best_score > 0.15 and best_chunk:
        return best_chunk
    return None
