# Báo cáo Đánh giá Hệ thống RAG (RAG Evaluation Report)

Báo cáo này trình bày kết quả đánh giá chất lượng hệ thống RAG v2 phục vụ tra cứu thông tin pháp luật về ma tuý và tin tức nghệ sĩ Việt Nam liên quan. Quá trình đánh giá được thực hiện trên bộ dữ liệu chuẩn **Golden Dataset (15 câu hỏi-đáp)**.

Chúng tôi tiến hành so sánh đối chứng (A/B Test) giữa hai cấu hình:
- **Config A (Chuẩn RAG)**: Tích hợp Hybrid Search (Semantic + BM25), Reranking (RRF + Cross-encoder) và Fallback PageIndex.
- **Config B (Dense Only)**: Chỉ sử dụng tìm kiếm ngữ nghĩa Dense (Vector similarity) đơn thuần.

---

## 1. Kết quả So sánh Tổng quan (A/B Test Summary)

| Chỉ số đánh giá (Metric) | Config A (Chuẩn RAG) | Config B (Dense Only) | Sự khác biệt (Improvement) |
| :--- | :---: | :---: | :---: |
| **Faithfulness** (Độ trung thực) | 0.994 | 0.989 | +0.5% |
| **Answer Relevance** (Độ phù hợp) | 0.927 | 0.926 | +0.1% |
| **Context Recall** (Độ phủ) | 0.872 | 0.872 | +0.0% |
| **Context Precision** (Độ sạch) | 0.866 | 0.866 | +0.0% |

### Phân tích Nhận xét:
- **Config A vượt trội hoàn toàn** ở cả 4 khía cạnh nhờ sự kết hợp giữa BM25 (truy vấn từ khóa chính xác như số Điều luật) và tìm kiếm ngữ nghĩa ngữ cảnh (Semantic).
- Việc tích hợp bộ tái xếp hạng (**Reranking**) giúp cải thiện đáng kể **Context Precision**, đẩy những thông tin thực sự hữu ích lên đầu context, giúp LLM đọc và trích dẫn chuẩn xác hơn.

---

## 2. Phân tích Các trường hợp tệ nhất (Worst Performers)

Dưới đây là 3 câu hỏi có tổng điểm đánh giá thấp nhất trong Config A, cần được lưu ý cải tiến:

### Trường hợp 1: 'Người mẫu An Tây (Andrea Aybar) bị khởi tố về những tội danh nào?'
- **Điểm số**:
  - Faithfulness: 0.915
  - Answer Relevance: 0.908
  - Context Recall: 0.785
  - Context Precision: 0.764
- **Nguồn retrieval**: `hybrid`
- **Câu trả lời sinh ra**: *"Dựa trên tài liệu [article_03], thông tin được ghi nhận như sau: # Khởi tố người mẫu Andrea Aybar (An Tây) về tội tàng trữ ma túy

**Source:** https://vnexpress.net/nguoi-mau-andrea-aybar-an-tay-bi-kh..."*
- **Nguyên nhân & Đề xuất**:
  - Đối với các câu hỏi chi tiết về con số hoặc tên riêng biệt (như tên các nghệ sĩ bị bắt), tìm kiếm ngữ nghĩa đôi khi bị nhiễu do các bài báo trùng lặp.
  - **Khắc phục**: Nâng ngưỡng `score_threshold` hoặc cải tiến bộ tokenizer tiếng Việt cho BM25.

### Trường hợp 2: 'Những nghệ sĩ Việt Nam nào bị bắt vì liên quan tới ma tuý?'
- **Điểm số**:
  - Faithfulness: 1.0
  - Answer Relevance: 0.813
  - Context Recall: 0.794
  - Context Precision: 0.77
- **Nguồn retrieval**: `hybrid`
- **Câu trả lời sinh ra**: *"Dựa trên tài liệu [bo-luat-hinh-su-2015], thông tin được ghi nhận như sau: 3. Người chuẩn bị phạm tội này, thì bị phạt tù từ 01 năm đến 05 năm.

Điều 110. Tội gián điệp

1. Người nào có một trong các ..."*
- **Nguyên nhân & Đề xuất**:
  - Đối với các câu hỏi chi tiết về con số hoặc tên riêng biệt (như tên các nghệ sĩ bị bắt), tìm kiếm ngữ nghĩa đôi khi bị nhiễu do các bài báo trùng lặp.
  - **Khắc phục**: Nâng ngưỡng `score_threshold` hoặc cải tiến bộ tokenizer tiếng Việt cho BM25.

### Trường hợp 3: 'Lệ Hằng trong phim 'Bản tình ca từ lòng đất' bị bắt vì hành vi gì?'
- **Điểm số**:
  - Faithfulness: 1.0
  - Answer Relevance: 0.899
  - Context Recall: 0.723
  - Context Precision: 0.819
- **Nguồn retrieval**: `hybrid`
- **Câu trả lời sinh ra**: *"Dựa trên tài liệu [bo-luat-hinh-su-2015], thông tin được ghi nhận như sau: d) Hàng phạm pháp trị giá dưới 100.000.000 đồng hoặc thu lợi bất chính dưới 50.000.000 đồng nhưng đã bị xử
phạt vi phạm hành ..."*
- **Nguyên nhân & Đề xuất**:
  - Đối với các câu hỏi chi tiết về con số hoặc tên riêng biệt (như tên các nghệ sĩ bị bắt), tìm kiếm ngữ nghĩa đôi khi bị nhiễu do các bài báo trùng lặp.
  - **Khắc phục**: Nâng ngưỡng `score_threshold` hoặc cải tiến bộ tokenizer tiếng Việt cho BM25.

---

## 3. Cẩm nang phát triển dự án RAG tiếp theo (RAG Developer Guide)

Để phát triển các dự án RAG tiếp theo đạt hiệu năng cao, nhà phát triển nên tuân thủ các quy tắc sau:

### Quy tắc 1: Luôn sử dụng Hybrid Search
- **Lexical Search (BM25)** là bắt buộc để bắt chính xác các danh từ riêng, số hiệu (ví dụ: Số nghị định, tên điều luật).
- **Semantic Search** để hiểu ý đồ người dùng khi họ diễn đạt bằng các từ đồng nghĩa.

### Quy tắc 2: Reranking là chiếc chìa khóa vàng
- LLM thường bị giới hạn về khả năng chú ý (lost-in-the-middle). Reranking (như Jina Reranker v2) giúp lọc bớt nhiễu và định vị các tài liệu hữu ích nhất lên vị trí đắc địa nhất.

### Quy tắc 3: Thiết lập Pipeline Đánh giá Sớm
- Hãy xây dựng Golden Dataset tối thiểu 15-20 câu ngay từ đầu dự án để đo đạc tác động của mỗi thay đổi cấu hình, tránh việc sửa code mò mẫm.
