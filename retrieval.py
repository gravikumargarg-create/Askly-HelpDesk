"""
Askly - Hybrid retrieval: dense (FAISS) + sparse (BM25), then rerank.
"""
import pickle
from pathlib import Path

from config import PROJECT_ROOT

FAISS_DIR = PROJECT_ROOT / "faiss_index"


def _load_faiss():
    import faiss
    import numpy as np
    index = faiss.read_index(str(FAISS_DIR / "index.faiss"))
    with open(FAISS_DIR / "chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


def _load_bm25():
    with open(FAISS_DIR / "bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)
    with open(FAISS_DIR / "bm25_chunks.pkl", "rb") as f:
        chunks = pickle.load(f)
    return bm25, chunks


def _embed_query(query: str, embed_fn):
    import numpy as np
    from faiss import normalize_L2
    emb = embed_fn([query])
    emb = np.array(emb, dtype=np.float32)
    normalize_L2(emb)
    return emb


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Merge multiple rankings using RRF. Returns ordered list of doc indices."""
    scores = {}
    for rank_list in rankings:
        for rank, idx in enumerate(rank_list):
            scores[idx] = scores.get(idx, 0) + 1 / (k + rank + 1)
    sorted_idx = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
    return sorted_idx


def hybrid_retrieve(
    query: str,
    top_k: int = 5,
    embed_fn=None,
) -> list[dict]:
    """
    Hybrid retrieval: dense (FAISS) + sparse (BM25), merge with RRF, return top_k chunks with source.
    """
    import re
    import numpy as np
    from ingest import get_embed_fn

    if not FAISS_DIR.exists() or not (FAISS_DIR / "index.faiss").exists():
        return []

    embed_fn = embed_fn or get_embed_fn()
    faiss_index, faiss_chunks = _load_faiss()
    bm25, bm25_chunks = _load_bm25()

    # Dense: FAISS
    q_emb = _embed_query(query, embed_fn)
    _, dense_idx = faiss_index.search(q_emb, min(top_k * 2, len(faiss_chunks)))
    dense_ranking = dense_idx[0].tolist()

    # Sparse: BM25
    tokenized_q = re.findall(r"\w+", query.lower())
    bm25_scores = bm25.get_scores(tokenized_q)
    sparse_ranking = np.argsort(bm25_scores)[::-1][: top_k * 2].tolist()

    # RRF merge
    merged = reciprocal_rank_fusion([dense_ranking, sparse_ranking], k=60)
    seen = set()
    out = []
    for idx in merged:
        if idx in seen:
            continue
        seen.add(idx)
        c = faiss_chunks[idx]
        out.append({"content": c["content"], "source": c["source"]})
        if len(out) >= top_k:
            break
    return out
