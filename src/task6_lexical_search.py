"""
Task 6 — Lexical Search Module (BM25).

Mặc định sử dụng BM25.
"""

import pickle
from pathlib import Path
import numpy as np
from rank_bm25 import BM25Okapi

VECTORSTORE_PATH = Path(__file__).parent.parent / "data" / "vectorstore.pkl"

_bm25 = None
_corpus = None


def get_bm25_and_corpus():
    """Tải và khởi tạo cache cho BM25 index và corpus."""
    global _bm25, _corpus
    if _corpus is None:
        if not VECTORSTORE_PATH.exists():
            print("[WARN] Vector store chưa tồn tại. Đang chạy indexing pipeline...")
            from src.task4_chunking_indexing import run_pipeline
            run_pipeline()
        with open(VECTORSTORE_PATH, "rb") as f:
            _corpus = pickle.load(f)
    if _bm25 is None:
        # Tokenize cơ bản cho tiếng Việt bằng cách split() khoảng trắng sau khi hạ tông
        tokenized_corpus = [doc["content"].lower().split() for doc in _corpus]
        _bm25 = BM25Okapi(tokenized_corpus)
    return _bm25, _corpus


def build_bm25_index(corpus: list[dict]):
    """
    Xây dựng BM25 index từ corpus.
    """
    tokenized_corpus = [doc["content"].lower().split() for doc in corpus]
    return BM25Okapi(tokenized_corpus)


def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Tìm kiếm từ khóa sử dụng BM25.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,      # BM25 score
            'metadata': dict
        }
    """
    bm25, corpus = get_bm25_and_corpus()
    if not corpus:
        return []

    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    # Lấy top_k kết quả có điểm số cao nhất
    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        results.append({
            "content": corpus[idx]["content"],
            "score": float(scores[idx]),
            "metadata": corpus[idx]["metadata"]
        })

    # Đảm bảo sắp xếp giảm dần theo điểm số
    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


if __name__ == "__main__":
    results = lexical_search("Điều 248 tàng trữ trái phép chất ma tuý", top_k=5)
    for r in results:
        safe_content = r['content'][:100].encode('ascii', errors='replace').decode('ascii')
        print(f"[{r['score']:.3f}] {safe_content}...")
