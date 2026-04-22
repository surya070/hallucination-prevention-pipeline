"""
repair/context_retriever.py

FAISS-backed semantic search over past prompts.

Index type  : IndexFlatIP  (inner-product ≡ cosine similarity on L2-normalised vectors)
Embedding   : 384-dim all-MiniLM-L6-v2  (same embedder used by predictor.py)
Persistence : binary FAISS index file  +  JSON metadata sidecar
"""

import json
import os

import faiss
import numpy as np

import config


# ── Internal helpers ──────────────────────────────────────────────────────────

def _normalise(vec: np.ndarray) -> np.ndarray:
    """L2-normalise a 1-D or 2-D float32 array (in-place safe copy)."""
    vec = vec.astype(np.float32)
    norms = np.linalg.norm(vec, axis=-1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)   # avoid divide-by-zero
    return vec / norms


def _save_meta(meta_list: list[dict], meta_path: str) -> None:
    os.makedirs(os.path.dirname(meta_path), exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta_list, f, ensure_ascii=False, indent=2)


# ── Public API ────────────────────────────────────────────────────────────────

def load_or_create_index(
    index_path: str, meta_path: str
) -> tuple:
    """Load an existing FAISS index + metadata or create fresh empty ones.

    Returns
    -------
    (index: faiss.IndexFlatIP, meta_list: list[dict])
    """
    os.makedirs(os.path.dirname(index_path), exist_ok=True)

    if os.path.exists(index_path) and os.path.exists(meta_path):
        try:
            index = faiss.read_index(index_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                meta_list = json.load(f)
            return index, meta_list
        except Exception as e:
            print(f"[context_retriever] Failed to load FAISS index ({e}). "
                  "Creating a fresh one.")

    index     = faiss.IndexFlatIP(384)
    meta_list: list[dict] = []
    return index, meta_list


def add_prompt_to_index(
    index,
    meta_list: list[dict],
    embedding: np.ndarray,
    user_id: str,
    prompt_text: str,
    context: dict,
    index_path: str,
    meta_path: str,
) -> None:
    """Add one prompt embedding + metadata to the FAISS index and persist both files."""
    vec = _normalise(embedding.reshape(1, -1))   # shape (1, 384)
    index.add(vec)

    meta_list.append({
        "user_id":     user_id,
        "prompt_text": prompt_text,
        "context":     context,
    })

    # Persist
    faiss.write_index(index, index_path)
    _save_meta(meta_list, meta_path)


def retrieve_similar_prompts(
    index,
    meta_list: list[dict],
    query_embedding: np.ndarray,
    user_id: str,
    top_k: int = config.FAISS_TOP_K,
) -> list[dict]:
    """Return up to *top_k* past prompts from this user that are most similar
    to *query_embedding*.

    Over-fetches by 3× to allow filtering by user_id client-side.

    Each result dict: {"prompt_text": str, "context": dict, "similarity_score": float}
    """
    if index.ntotal == 0:
        return []

    query_vec   = _normalise(query_embedding.reshape(1, -1))
    fetch_k     = min(top_k * 3, index.ntotal)
    scores, ids = index.search(query_vec, fetch_k)

    results = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0 or idx >= len(meta_list):
            continue
        entry = meta_list[idx]
        if entry["user_id"] != user_id:
            continue
        results.append({
            "prompt_text":      entry["prompt_text"],
            "context":          entry["context"],
            "similarity_score": float(score),
        })
        if len(results) >= top_k:
            break

    return results
