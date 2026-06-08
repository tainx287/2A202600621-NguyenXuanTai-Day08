import streamlit as st
import json
import pandas as pd
from pathlib import Path
import os
import sys

# Thêm root path vào sys.path để import các module của src
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.task9_retrieval_pipeline import retrieve, SCORE_THRESHOLD, RERANK_METHOD
from src.task10_generation import generate_with_citation, reorder_for_llm, format_context, SYSTEM_PROMPT

EVAL_DIR = PROJECT_ROOT / "group_project" / "evaluation"
GOLDEN_PATH = EVAL_DIR / "golden_dataset.json"
RESULTS_PATH = EVAL_DIR / "results.md"

# Cấu hình giao diện Streamlit
st.set_page_config(
    page_title="Hệ Thống Đánh Giá & Chatbot RAG v2",
    page_icon="🧬",
    layout="wide",
)

# Giao diện CSS tùy chỉnh phong cách Sleek Dark Mode
st.markdown("""
<style>
    /* Tổng thể dark mode sang trọng */
    body {
        color: #f8fafc;
    }
    .main-title {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(135deg, #60a5fa 0%, #3b82f6 50%, #1d4ed8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 20px;
    }
    .sub-title {
        color: #94a3b8;
        font-size: 1.1rem;
        margin-bottom: 40px;
    }
    /* Style Card cho các chỉ số */
    .metric-card {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 24px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1);
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        border-color: #3b82f6;
    }
    .metric-value {
        font-size: 2.8rem;
        font-weight: 800;
        color: #60a5fa;
        margin-bottom: 8px;
    }
    .metric-label {
        font-size: 0.95rem;
        color: #cbd5e1;
        font-weight: 600;
    }
    .metric-desc {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 4px;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Cấu hình
st.sidebar.markdown("### ⚙️ Cấu Hình RAG Pipeline")

top_k = st.sidebar.slider(
    "Số lượng Context Chunks (Top K)",
    min_value=1,
    max_value=10,
    value=5,
    help="Số lượng đoạn văn bản trích dẫn tối đa đưa vào prompt LLM."
)

score_threshold = st.sidebar.slider(
    "Ngưỡng Điểm Phù Hợp (Score Threshold)",
    min_value=0.1,
    max_value=0.9,
    value=SCORE_THRESHOLD,
    step=0.05,
    help="Dưới ngưỡng này, hệ thống sẽ kích hoạt PageIndex Vectorless search."
)

rerank_method = st.sidebar.selectbox(
    "Phương pháp Reranking",
    options=["cross_encoder", "mmr", "rrf"],
    index=["cross_encoder", "mmr", "rrf"].index(RERANK_METHOD)
)

use_rerank = st.sidebar.checkbox("Sử dụng Reranking", value=True)

# Khởi tạo Lịch sử chat (Conversation Memory)
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

# Tải Golden Dataset
@st.cache_data
def get_golden_dataset():
    if GOLDEN_PATH.exists():
        with open(GOLDEN_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

golden_data = get_golden_dataset()

# Tiêu đề chính
st.markdown("<div class='main-title'>🧬 Hệ Thống Đánh Giá & Chatbot RAG v2</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Tích hợp Chatbot đàm thoại hỗ trợ bộ nhớ & Dashboard kiểm thử chỉ số đánh giá RAG</div>", unsafe_allow_html=True)

# Thiết lập các tab giao diện
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "💬 RAG Chatbot (Yêu cầu 1)",
    "🔍 Thử nghiệm RAG (Playground)", 
    "📂 Golden Dataset", 
    "📊 Bảng Đánh Giá Metrics (Yêu cầu 2)",
    "📝 Báo cáo Tổng Quan (A/B Test)"
])

# Hàm sinh câu trả lời tích hợp hội thoại cho Chatbot
def generate_with_citation_memory(query: str, chat_history: list, top_k: int = 5) -> dict:
    chunks = retrieve(query, top_k=top_k, score_threshold=score_threshold, use_reranking=use_rerank)
    reordered = reorder_for_llm(chunks)
    context = format_context(reordered)
    
    # Xây dựng danh sách tin nhắn gửi lên LLM bao gồm cả lịch sử cuộc gọi trước đó
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT + f"\n\nContext:\n{context}"}
    ]
    # Lấy tối đa 8 tin nhắn gần nhất để làm memory
    for msg in chat_history[-8:]:
        messages.append({"role": msg["role"], "content": msg["content"]})
        
    messages.append({"role": "user", "content": query})
    
    openai_key = os.getenv("OPENAI_API_KEY", "")
    is_valid_key = openai_key and not openai_key.startswith("sk-xxx") and openai_key != "xxx"
    
    answer = None
    if is_valid_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=openai_key)
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.3,
                top_p=0.9,
            )
            answer = response.choices[0].message.content
        except Exception as e:
            st.sidebar.warning(f"Lỗi OpenAI: {e}")
            
    if answer is None:
        if chunks:
            first_chunk = chunks[0]
            source_name = first_chunk.get("metadata", {}).get("source", "Tài liệu").replace(".md", "")
            answer = f"Dựa trên tài liệu [{source_name}], nội dung liên quan là: {first_chunk['content'][:200]}..."
        else:
            answer = "Tôi không thể xác minh thông tin này từ nguồn hiện có."
            
    return {
        "answer": answer,
        "sources": chunks,
        "retrieval_source": chunks[0].get("source", "hybrid") if chunks else "none"
    }

# =============================================================================
# TAB 1: RAG CHATBOT (Requirement 1)
# =============================================================================
with tab1:
    st.subheader("💬 Trò chuyện với Chatbot RAG")
    st.write("Hệ thống lưu giữ bộ nhớ cuộc trò chuyện giúp bạn đặt câu hỏi tiếp nối ngữ cảnh dễ dàng.")
    
    # Nút xoá lịch sử trò chuyện
    if st.button("Xoá lịch sử hội thoại"):
        st.session_state.chat_messages = []
        st.rerun()

    # Hiển thị các tin nhắn trước đó
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                with st.expander("Các tài liệu trích dẫn"):
                    for idx, chunk in enumerate(message["sources"], 1):
                        st.markdown(f"**[{idx}] Nguồn: {chunk['metadata'].get('source')} (Score: {chunk.get('score', 0.0):.3f})**")
                        st.write(chunk["content"])

    # Nhận câu hỏi mới từ thanh Chat Input
    if user_query := st.chat_input("Hỏi tôi về Luật ma túy hoặc tin tức nghệ sĩ..."):
        # Hiển thị câu hỏi của User
        with st.chat_message("user"):
            st.markdown(user_query)
        
        # Lưu vào session state
        st.session_state.chat_messages.append({"role": "user", "content": user_query})
        
        # Sinh câu trả lời có context & memory
        with st.chat_message("assistant"):
            with st.spinner("Đang suy nghĩ..."):
                res = generate_with_citation_memory(user_query, st.session_state.chat_messages[:-1], top_k=top_k)
                st.markdown(res["answer"])
                
                if res["sources"]:
                    with st.expander("Các tài liệu trích dẫn"):
                        for idx, chunk in enumerate(res["sources"], 1):
                            st.markdown(f"**[{idx}] Nguồn: {chunk['metadata'].get('source')} (Score: {chunk.get('score', 0.0):.3f})**")
                            st.write(chunk["content"])
                
                # Lưu câu trả lời của AI vào session
                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": res["answer"],
                    "sources": res["sources"]
                })

# =============================================================================
# TAB 2: INTERACTIVE PLAYGROUND
# =============================================================================
with tab2:
    st.subheader("🔍 Tìm kiếm và Sinh câu trả lời trực tiếp (Một lượt)")
    query = st.text_input(
        "Nhập câu hỏi của bạn:",
        placeholder="Ví dụ: Hình phạt cho tội tàng trữ ma tuý theo pháp luật hình sự?",
        key="query_input"
    )
    
    if st.button("Truy vấn hệ thống", type="primary"):
        if query.strip():
            with st.spinner("Hệ thống đang xử lý truy vấn..."):
                result = generate_with_citation(query, top_k=top_k)
                
                st.markdown("### 💬 Câu trả lời từ hệ thống RAG")
                st.info(result["answer"])
                st.markdown(f"**Nguồn Retrieval sử dụng:** `{result['retrieval_source'].upper()}`")
                
                st.markdown("### 📄 Các đoạn văn bản đã trích dẫn (Context Chunks)")
                for idx, chunk in enumerate(result["sources"], 1):
                    with st.expander(f"Đoạn {idx} | Nguồn: {chunk['metadata'].get('source')} (Score: {chunk.get('score', 0.0):.3f})"):
                        st.write(chunk["content"])
                        st.caption(f"Metadata: {chunk['metadata']}")
        else:
            st.warning("Vui lòng nhập câu hỏi!")

# =============================================================================
# TAB 3: GOLDEN DATASET EXPLORER
# =============================================================================
with tab3:
    st.subheader("📂 Danh sách Golden Dataset mẫu")
    st.write(f"Bộ dữ liệu chuẩn bao gồm **{len(golden_data)} câu hỏi** kèm theo câu trả lời mẫu (Expected Answer) và ngữ cảnh chuẩn (Expected Context).")
    
    if golden_data:
        df = pd.DataFrame(golden_data)
        st.dataframe(df, use_container_width=True)
    else:
        st.info("Chưa có Golden Dataset nào được cấu hình.")

# =============================================================================
# TAB 4: EVALUATION METRICS DASHBOARD (Requirement 2)
# =============================================================================
with tab4:
    st.subheader("📊 Bảng đánh giá các chỉ số RAG (RAG Metrics)")
    st.write("Chạy đánh giá chất lượng tự động của hệ thống đối chiếu với 15 câu hỏi chuẩn của Golden Dataset.")
    
    if st.button("Chạy Đánh Giá Độc Lập (Evaluation)"):
        with st.spinner("Đang chạy tính toán chất lượng trên 15 câu hỏi..."):
            try:
                # Gọi script chạy đánh giá
                from group_project.evaluation.eval_pipeline import run_evaluation
                eval_data = run_evaluation()
                
                avg_a = eval_data["avg_a"]
                
                # st.metric Cards
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{avg_a['faithfulness']:.3f}</div>
                        <div class="metric-label">Faithfulness</div>
                        <div class="metric-desc">Sự trung thực của câu trả lời so với context</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col2:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{avg_a['answer_relevance']:.3f}</div>
                        <div class="metric-label">Answer Relevance</div>
                        <div class="metric-desc">Mức độ giải quyết đúng câu hỏi của user</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col3:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{avg_a['context_recall']:.3f}</div>
                        <div class="metric-label">Context Recall</div>
                        <div class="metric-desc">Tỉ lệ tìm đúng thông tin cần thiết</div>
                    </div>
                    """, unsafe_allow_html=True)
                with col4:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{avg_a['context_precision']:.3f}</div>
                        <div class="metric-label">Context Precision</div>
                        <div class="metric-desc">Độ sạch và ít nhiễu của tài liệu</div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Vẽ biểu đồ so sánh các metric
                st.markdown("### Biểu đồ chỉ số chất lượng RAG")
                chart_data = pd.DataFrame({
                    "Chỉ số": ["Faithfulness", "Answer Relevance", "Context Recall", "Context Precision"],
                    "Điểm số": [avg_a['faithfulness'], avg_a['answer_relevance'], avg_a['context_recall'], avg_a['context_precision']]
                })
                st.bar_chart(chart_data.set_index("Chỉ số"))
                
                # Hiển thị bảng chi tiết các câu hỏi
                st.markdown("### Kết quả đánh giá chi tiết theo từng câu hỏi")
                details = []
                for idx, r in enumerate(eval_data["details_a"], 1):
                    details.append({
                        "STT": idx,
                        "Câu hỏi": r["question"],
                        "Nguồn": r["source"],
                        "Faithfulness": r["metrics"]["faithfulness"],
                        "Relevance": r["metrics"]["answer_relevance"],
                        "Recall": r["metrics"]["context_recall"],
                        "Precision": r["metrics"]["context_precision"]
                    })
                st.dataframe(pd.DataFrame(details), use_container_width=True)
                
            except Exception as e:
                st.error(f"Có lỗi xảy ra trong quá trình đánh giá: {e}")
                
    else:
        st.info("Hãy bấm nút 'Chạy Đánh Giá Độc Lập' để xem bảng chỉ số metrics trực quan.")

# =============================================================================
# TAB 5: A/B TEST REPORT
# =============================================================================
with tab5:
    st.subheader("📝 Báo cáo Tổng Quan và So Sánh Đối Chứng A/B")
    
    if RESULTS_PATH.exists():
        report_content = RESULTS_PATH.read_text(encoding="utf-8")
        st.markdown(report_content)
    else:
        st.info("Báo cáo tự động chưa được tạo ra. Vui lòng bấm 'Chạy Đánh Giá' ở Tab 4 để tạo báo cáo so sánh A/B.")
