"""
Askly - Load knowledge base, chunk, build FAISS (dense) and BM25 (sparse) indexes.
"""
import pickle
from pathlib import Path

from config import KNOWLEDGE_DIR, PROJECT_ROOT

# Lazy imports for heavy libs
def _load_docs():
    """Load all .md files from knowledge_base."""
    docs = []
    if not KNOWLEDGE_DIR.exists():
        return docs
    for path in KNOWLEDGE_DIR.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        docs.append({"path": str(path.name), "content": text})
    return docs


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start = end - overlap
    return chunks


def get_chunks_with_metadata():
    """Load docs, chunk, return list of (chunk_text, source)."""
    docs = _load_docs()
    all_chunks = []
    for doc in docs:
        path = doc["path"]
        for chunk in chunk_text(doc["content"]):
            all_chunks.append({"content": chunk, "source": path})
    return all_chunks


def build_faiss_index(chunks: list[dict], embed_fn):
    """Build FAISS index from chunk embeddings. Returns (faiss_index, chunk_list)."""
    import faiss
    import numpy as np
    texts = [c["content"] for c in chunks]
    embs = embed_fn(texts)
    d = embs.shape[1]
    index = faiss.IndexFlatIP(d)  # inner product for normalized vectors
    faiss.normalize_L2(embs)
    index.add(embs.astype(np.float32))
    return index, chunks


def build_bm25_index(chunks: list[dict]):
    """Build BM25 index. Returns (bm25, chunk_list)."""
    from rank_bm25 import BM25Okapi
    import re
    texts = [c["content"] for c in chunks]
    tokenized = [re.findall(r"\w+", t.lower()) for t in texts]
    bm25 = BM25Okapi(tokenized)
    return bm25, chunks


def get_embed_fn():
    """Return embedding function using sentence-transformers."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    def embed(texts):
        import numpy as np
        if isinstance(texts, str):
            texts = [texts]
        return np.array(model.encode(texts))
    return embed


def build_and_save_indexes():
    """Build FAISS + BM25 indexes and save to disk."""
    chunks = get_chunks_with_metadata()
    if not chunks:
        raise FileNotFoundError(f"No documents in {KNOWLEDGE_DIR}. Add .md files.")
    embed_fn = get_embed_fn()
    faiss_index, faiss_chunks = build_faiss_index(chunks, embed_fn)
    bm25, bm25_chunks = build_bm25_index(chunks)
    out_dir = PROJECT_ROOT / "faiss_index"
    out_dir.mkdir(exist_ok=True)
    import faiss
    faiss.write_index(faiss_index, str(out_dir / "index.faiss"))
    with open(out_dir / "chunks.pkl", "wb") as f:
        pickle.dump(faiss_chunks, f)
    with open(out_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    with open(out_dir / "bm25_chunks.pkl", "wb") as f:
        pickle.dump(bm25_chunks, f)
    return len(chunks)
