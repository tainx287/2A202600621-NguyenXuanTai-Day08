"""
Task 5 — Semantic Search Module.

Viết module tìm kiếm ngữ nghĩa (dense retrieval) trên vector store.
"""

import pickle
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

VECTORSTORE_PATH = Path(__file__).parent.parent / "data" / "vectorstore.pkl"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_model = None
_chunks = None


def get_model_and_chunks():
    """Tải và lưu trữ cache cho model và vector store."""
    global _model, _chunks
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    if _chunks is None:
        if not VECTORSTORE_PATH.exists():
            print("[WARN] Vector store chua ton tai. Dang chay indexing pipeline...")
            from src.task4_chunking_indexing import run_pipeline
            run_pipeline()
        with open(VECTORSTORE_PATH, "rb") as f:
            _chunks = pickle.load(f)
    return _model, _chunks


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm ngữ nghĩa sử dụng vector similarity (cosine similarity).

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,
            'metadata': dict
        }
    """
    model, chunks = get_model_and_chunks()
    if not chunks:
        return []

    # Bước 1: Embed query bằng cùng model ở Task 4
    query_vector = model.encode(query, convert_to_numpy=True)

    # Bước 2: Lấy tất cả embeddings từ vector store
    chunk_vectors = np.array([c["embedding"] for c in chunks])

    # Tính cosine similarity: dot(A, B) / (norm(A) * norm(B))
    dot_products = np.dot(chunk_vectors, query_vector)
    query_norm = np.linalg.norm(query_vector)
    chunk_norms = np.linalg.norm(chunk_vectors, axis=1)
    
    # Tránh chia cho 0
    chunk_norms[chunk_norms == 0] = 1e-9
    scores = dot_products / (query_norm * chunk_norms)

    # Ghép score vào từng chunk
    results = []
    for chunk, score in zip(chunks, scores):
        results.append({
            "content": chunk["content"],
            "score": float(score),
            "metadata": chunk["metadata"]
        })

    # Sắp xếp giảm dần theo score
    results.sort(key=lambda x: x["score"], reverse=True)

    # Trả về top_k kết quả
    return results[:top_k]


if __name__ == "__main__":
    results = semantic_search("hình phạt cho tội tàng trữ ma tuý", top_k=5)
    for r in results:
        # Encode và decode an toàn với console Windows
        safe_content = r['content'][:100].encode('ascii', errors='replace').decode('ascii')
        print(f"[{r['score']:.3f}] {safe_content}...")
