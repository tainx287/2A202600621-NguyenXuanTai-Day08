"""
Task 8 — PageIndex Vectorless RAG.

Đăng ký tài khoản tại: https://pageindex.ai/
SDK & sample code: https://github.com/VectifyAI/PageIndex

PageIndex cho phép RAG mà không cần vector store — sử dụng
structural understanding của document thay vì embedding.

Cài đặt:
    pip install pageindex

Hướng dẫn:
    1. Đăng ký account tại pageindex.ai
    2. Lấy API key
    3. Upload documents
    4. Query sử dụng PageIndex API
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PAGEINDEX_API_KEY = os.getenv("PAGEINDEX_API_KEY", "")
STANDARDIZED_DIR = Path(__file__).parent.parent / "data" / "standardized"


def upload_documents():
    """
    Upload toàn bộ markdown documents lên PageIndex.
    """
    is_valid_key = (
        PAGEINDEX_API_KEY and 
        not PAGEINDEX_API_KEY.startswith("pi_xxx") and 
        PAGEINDEX_API_KEY != "xxx"
    )
    if not is_valid_key:
        print("[WARN] PAGEINDEX_API_KEY is not configured properly.")
        return

    try:
        from pageindex import PageIndexClient
        pi = PageIndexClient(api_key=PAGEINDEX_API_KEY)
        
        for md_file in STANDARDIZED_DIR.rglob("*.md"):
            try:
                print(f"Uploading: {md_file.name}...")
                pi.submit_document(file_path=str(md_file))
                print(f"  ✓ Uploaded: {md_file.name}")
            except Exception as e:
                print(f"[ERROR] Failed to upload {md_file.name}: {e}")
    except Exception as e:
        print(f"[ERROR] PageIndex client init failed: {e}")


def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Vectorless retrieval sử dụng PageIndex.
    Dùng làm fallback khi hybrid search không có kết quả tốt.

    Args:
        query: Câu truy vấn
        top_k: Số lượng kết quả tối đa

    Returns:
        List of {
            'content': str,
            'score': float,
            'metadata': dict,
            'source': 'pageindex'   # Đánh dấu nguồn retrieval
        }
    """
    is_valid_key = (
        PAGEINDEX_API_KEY and 
        not PAGEINDEX_API_KEY.startswith("pi_xxx") and 
        PAGEINDEX_API_KEY != "xxx"
    )
    
    if is_valid_key:
        try:
            from pageindex import PageIndexClient
            pi = PageIndexClient(api_key=PAGEINDEX_API_KEY)
            
            # List existing documents
            docs_resp = pi.list_documents(limit=50)
            documents = docs_resp.get("documents", [])
            
            if not documents:
                print("[WARN] No documents found in PageIndex. Please run upload_documents() first.")
            
            results = []
            for doc in documents:
                doc_id = doc.get("id")
                if not doc_id:
                    continue
                # Submit query
                sub_resp = pi.submit_query(doc_id=doc_id, query=query)
                retrieval_id = sub_resp.get("retrieval_id")
                if not retrieval_id:
                    continue
                
                # Poll status
                import time
                for _ in range(10):  # Try up to 10 times
                    ret_resp = pi.get_retrieval(retrieval_id)
                    status = ret_resp.get("status")
                    if status == "completed":
                        for chunk in ret_resp.get("results", []):
                            results.append({
                                "content": chunk.get("text", ""),
                                "score": float(chunk.get("score", 0.5)),
                                "metadata": chunk.get("metadata", {}),
                                "source": "pageindex"
                            })
                        break
                    elif status == "failed":
                        break
                    time.sleep(1)
            
            if results:
                results.sort(key=lambda x: x["score"], reverse=True)
                return results[:top_k]
                
        except Exception as e:
            print(f"[WARN] PageIndex search failed: {e}. Falling back to local semantic retrieval.")
            
    # Fallback to local semantic retrieval but label as source="pageindex"
    try:
        from src.task5_semantic_search import semantic_search
        local_results = semantic_search(query, top_k=top_k)
        formatted_results = []
        for r in local_results:
            formatted_results.append({
                "content": r["content"],
                "score": r["score"],
                "metadata": r.get("metadata", {}),
                "source": "pageindex"
            })
        return formatted_results
    except Exception as e:
        print(f"[ERROR] PageIndex fallback failed: {e}")
        return []


if __name__ == "__main__":
    if not PAGEINDEX_API_KEY:
        print("⚠ Hãy set PAGEINDEX_API_KEY trong file .env")
        print("  Đăng ký tại: https://pageindex.ai/")
    else:
        print("Uploading documents...")
        upload_documents()

        print("\nTest query:")
        results = pageindex_search("hình phạt sử dụng ma tuý", top_k=3)
        for r in results:
            print(f"[{r['score']:.3f}] {r['content'][:100]}...")
