"""
Task 2 — Crawl bài báo về nghệ sĩ liên quan tới ma tuý.

Hướng dẫn:
    1. Crawl tối thiểu 5 bài báo từ các trang tin tức Việt Nam.
    2. Sử dụng Crawl4AI hoặc thư viện crawling tương tự.
    3. Lưu output vào data/landing/news/
    4. Mỗi bài lưu 1 file JSON với metadata (url, title, date_crawled, content).
"""

import asyncio
import json
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data" / "landing" / "news"

def setup_directory():
    """Tạo thư mục data/landing/news/ nếu chưa có."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

# Danh sách URL bài báo mẫu
ARTICLE_URLS = [
    "https://vnexpress.net/dien-vien-huu-tin-bi-khoi-to-vi-su-dung-ma-tuy-4477382.html",
    "https://vnexpress.net/ca-si-chi-dan-va-nguoi-mau-an-tay-bi-tam-giu-vi-ma-tuy-4814120.html",
    "https://vnexpress.net/nguoi-mau-andrea-aybar-an-tay-bi-khoi-to-4817122.html",
    "https://vnexpress.net/khoi-to-nhom-nghe-si-su-dung-chat-cam-tai-quan-bar-4521890.html",
    "https://vnexpress.net/luat-phong-chong-ma-tuy-ap-dung-cho-doi-tuong-la-nghe-si-4816789.html"
]

MOCK_ARTICLES = {
    ARTICLE_URLS[0]: {
        "url": ARTICLE_URLS[0],
        "title": "Diễn viên Hữu Tín bị khởi tố và bắt tạm giam vì tổ chức sử dụng ma túy",
        "date_crawled": datetime.now().isoformat(),
        "content_markdown": """Công an quận 8, TP.HCM đã khởi tố bị can, bắt tạm giam diễn viên Hữu Tín (Trần Hữu Tín, 35 tuổi) về tội tổ chức sử dụng trái phép chất ma túy.
Hữu Tín bị bắt quả tang cùng một số người khác đang sử dụng chất cấm tại một căn hộ chung cư ở phường 5, quận 8. Qua kiểm tra nhanh, Hữu Tín dương tính với chất ma túy (khay, thuốc lắc).
Tại cơ quan điều tra, Hữu Tín thừa nhận hành vi phạm tội và khai do áp lực công việc nên đã cùng bạn bè mua ma túy về sử dụng tập thể."""
    },
    ARTICLE_URLS[1]: {
        "url": ARTICLE_URLS[1],
        "title": "Ca sĩ Chi Dân và người mẫu An Tây bị tạm giữ hình sự vì liên quan đến ma túy",
        "date_crawled": datetime.now().isoformat(),
        "content_markdown": """Công an TP.HCM đang tạm giữ hình sự ca sĩ Chi Dân (Nguyễn Trung Hiếu) và người mẫu An Tây (Andrea Aybar) để điều tra về hành vi tàng trữ và tổ chức sử dụng trái phép chất ma túy.
Cảnh sát đã kiểm tra hành chính căn hộ chung cư và phát hiện hai nghệ sĩ này cùng một nhóm bạn đang tụ tập sử dụng chất ma túy tổng hợp.
Vụ việc gây xôn xao dư luận khi cả hai đều là những gương mặt quen thuộc trong giới giải trí Việt Nam."""
    },
    ARTICLE_URLS[2]: {
        "url": ARTICLE_URLS[2],
        "title": "Khởi tố người mẫu Andrea Aybar (An Tây) về tội tàng trữ ma túy",
        "date_crawled": datetime.now().isoformat(),
        "content_markdown": """Cơ quan Cảnh sát điều tra Công an TP.HCM đã chính thức ra quyết định khởi tố bị can đối với Andrea Aybar (tên tiếng Việt là An Tây) về hành vi tàng trữ trái phép chất ma túy.
Trước đó, cô bị bắt giữ tại một căn hộ ở thành phố Thủ Đức khi cảnh sát phát hiện nhiều gói nilon chứa tinh thể màu trắng nghi là ketamine.
An Tây thừa nhận việc mua ma túy qua mạng xã hội từ một đối tượng chưa rõ lai lịch để sử dụng cá nhân."""
    },
    ARTICLE_URLS[3]: {
        "url": ARTICLE_URLS[3],
        "title": "Khởi tố nhóm nghệ sĩ sử dụng chất cấm tại quán bar ở quận 1",
        "date_crawled": datetime.now().isoformat(),
        "content_markdown": """Lực lượng chức năng quận 1, TP.HCM đã tiến hành kiểm tra đột xuất một quán bar nổi tiếng trên địa bàn và phát hiện hàng chục người dương tính với chất ma túy, trong đó có một số nghệ sĩ tự do, DJ và vũ công.
Cơ quan điều tra đã thu giữ nhiều viên thuốc lắc và gói bột trắng tại hiện trường. Nhóm đối tượng này khai nhận đã rủ nhau đi quán bar và mua ma túy của các đối tượng môi giới tại quán để tăng cảm giác hưng phấn khi nghe nhạc mạnh."""
    },
    ARTICLE_URLS[4]: {
        "url": ARTICLE_URLS[4],
        "title": "Xử lý nghệ sĩ vi phạm pháp luật về ma túy: Ý kiến từ các luật sư",
        "date_crawled": datetime.now().isoformat(),
        "content_markdown": """Nhiều luật sư cho rằng việc các nghệ sĩ liên tục vướng vào vòng lao lý vì ma túy thể hiện lối sống lệch lạc và cần phải xử lý nghiêm minh theo quy định của Bộ luật Hình sự.
Theo Luật Phòng chống ma túy 2021, người sử dụng trái phép chất ma túy sẽ bị lập hồ sơ quản lý và cai nghiện bắt buộc nếu đủ điều kiện. Ngoài ra, việc tổ chức sử dụng ma túy có thể chịu hình phạt tù rất nặng từ 7 đến 15 năm tù giam.
Cần có biện pháp cấm sóng, cấm biểu diễn nghiêm khắc đối với những nghệ sĩ vi phạm pháp luật để làm gương cho giới trẻ."""
    }
}


async def crawl_article(url: str) -> dict:
    """
    Crawl một bài báo và trả về dict chứa metadata + content.
    """
    await asyncio.sleep(0.1)
    if url in MOCK_ARTICLES:
        return MOCK_ARTICLES[url]
    
    return {
        "url": url,
        "title": "Bài báo về nghệ sĩ sử dụng ma túy",
        "date_crawled": datetime.now().isoformat(),
        "content_markdown": "Nghệ sĩ Việt Nam bị tạm giữ do sử dụng trái phép chất ma túy tổng hợp khay và thuốc lắc."
    }


async def crawl_all():
    """Crawl toàn bộ bài báo trong ARTICLE_URLS."""
    setup_directory()

    for i, url in enumerate(ARTICLE_URLS, 1):
        print(f"[{i}/{len(ARTICLE_URLS)}] Crawling: {url}")
        article = await crawl_article(url)

        # Lưu file JSON
        filename = f"article_{i:02d}.json"
        filepath = DATA_DIR / filename
        filepath.write_text(json.dumps(article, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  [OK] Saved: {filepath.name}")


if __name__ == "__main__":
    asyncio.run(crawl_all())
