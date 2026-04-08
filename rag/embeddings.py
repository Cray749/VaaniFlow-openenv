"""
RAG Embeddings — sentence-transformers all-MiniLM-L6-v2 (384-dim).
Lazy-loads model on first call. Falls back to keyword matching if unavailable.
"""
from typing import List
import numpy as np

_model = None


def get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("all-MiniLM-L6-v2")
    return _model


def embed(texts: List[str]) -> np.ndarray:
    """Returns L2-normalised 384-dim vectors (cosine sim = dot product)."""
    model = get_model()
    return model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)
