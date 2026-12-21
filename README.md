# Cơ sở dữ liệu khách hàng hợp nhất và phân khúc khách hàng đa kênh

Mã nguồn kèm theo khóa luận tốt nghiệp:

> **Phân tích và xây dựng cơ sở dữ liệu hợp nhất phục vụ phân nhóm khách hàng trong hệ thống bán lẻ đa kênh**
>
> Sinh viên: Nguyễn Quang Thịnh – MSSV 2187701110 – Lớp 21DHTA1
> Giảng viên hướng dẫn: TS. Lê Thành Văn
> Khoa Hệ thống Thông tin Quản lý – Trường Đại học Công nghệ TP. HCM (HUTECH)

**Lưu ý:** KAIRO Gear (Công ty TNHH Thương mại Kairo) là doanh nghiệp **giả định**. Toàn bộ dữ liệu được **sinh mô phỏng** bằng `src/01_generate_data.py` với hạt giống cố định. Bộ dữ liệu không chứa thông tin cá nhân của người thật.

## Nội dung

```
src/        15 tệp mã nguồn (Python, SQL), đánh số theo thứ tự chạy
scripts/    run_all.sh  – chạy lại toàn bộ thực nghiệm Python (D1, D2, D3)
            setup_db.sh – tạo CSDL PostgreSQL và chạy DDL
results/    Kết quả đã chạy, dùng để đối chiếu với số liệu trong khóa luận
            *.json (D1), d2/, d3/, figures/, dashboard/
powerbi/    Tệp Power BI (KAIRO_Dashboard.pbix) và ảnh của Hình 4.1, Hình 4.2
```

Thư mục `data/` không được đưa lên repo vì có thể sinh lại hoàn toàn bằng `scripts/run_all.sh`.

## Danh mục mã nguồn (Bảng PL4.1 của khóa luận)

| Tệp | Chức năng | Kết quả chính |
|---|---|---|
| `01_generate_data.py` | Sinh dữ liệu mô phỏng D1, D2, D3 | Tầng Bronze, nhãn thật |
| `02_etl_entity_resolution.py` | ETL, hợp nhất định danh (Fellegi–Sunter), Golden Record | Tầng Silver, `er_results.json` |
| `03_rfmcv_clustering.py` | RFM-CV, chọn K, đối chứng thuật toán | `customer_segment`, Bảng 3.7–3.10 |
| `04_figures.py` | Vẽ hình Chương 3 và Phụ lục 2 | Hình 3.6, PL2.1, PL2.2, PL2.4 |
| `05_star_schema_ddl.sql` | DDL schema silver, gold, phân quyền, RLS | CSDL PostgreSQL |
| `06_ch4_figures.py` | Vẽ biểu đồ Gantt | Hình 4.3 |
| `07_robustness.py` | Độ vững hợp nhất, chất lượng dữ liệu, Kruskal–Wallis | `robustness_d1.json` |
| `08_robustness_figure.py` | Vẽ độ nhạy ngưỡng | Hình PL2.3 |
| `09_stability.py` | Độ ổn định phân cụm | `stability.json` |
| `10_ch4_stats.py` | Số liệu Chương 4 (chiết khấu, rời bỏ giả) | Bảng 4.1, 4.3, 4.4 |
| `11_consent.py` | Mô phỏng sự đồng ý (giả định minh họa) | `silver.consent` |
| `12_load_postgres.py` | Nạp dữ liệu vào PostgreSQL | CSDL `kairo` |
| `13_views.sql` | Bảy VIEW minh họa | Schema gold |
| `14_verify_postgres.py` | Đối chiếu SQL với Python, kiểm thử phân quyền | `postgres_checks.json` |
| `15_dashboard.py` | Truy vấn VIEW, xuất bản HTML của hai Dashboard | Bản HTML đối chứng |

## Chạy lại thực nghiệm

Yêu cầu: Python 3.11 trở lên (đã chạy trên 3.13).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
bash scripts/run_all.sh          # Windows: chạy trong Git Bash
```

Các biến môi trường chính:

| Biến | Ý nghĩa | Mặc định |
|---|---|---|
| `DATA_ROOT` | Thư mục dữ liệu | `./data` |
| `SEED` | Hạt giống sinh dữ liệu (D1 = 2026, D2 = 2027, D3 = 2028) | `2026` |
| `NOISE` | `base` (nhiễu cơ sở) hoặc `hard` (nhiễu cao, D3) | `base` |
| `WEIGHTS_IN` | Dùng nguyên trọng số m, u, λ của D1 khi kiểm định D2, D3 | không đặt |
| `PROV_MATCH`, `PHONE_MODEL`, `PHONE_FLOOR` | Cấu hình đối chứng của mô hình hợp nhất (xem đầu tệp 02) | `strict`, `tiered`, `1` |

## Cơ sở dữ liệu PostgreSQL (tùy chọn)

Cần PostgreSQL 16 có extension `pgcrypto`.

```bash
export PGHOST=localhost PGPORT=5432 PGUSER=postgres   # chỉnh theo máy
bash scripts/setup_db.sh
export PGDSN="host=localhost port=5432 dbname=kairo user=postgres"
python src/12_load_postgres.py
python src/14_verify_postgres.py
python src/15_dashboard.py        # tạo dashboard/*.html
```

## Dashboard Power BI

Hình 4.1 và Hình 4.2 được dựng bằng Power BI Desktop. Mở tệp `powerbi/KAIRO_Dashboard.pbix` bằng Power BI Desktop (bản miễn phí) để xem hai trang Chiến lược và Tác nghiệp. Mô hình gồm năm bảng chứa kết quả truy vấn các VIEW của schema gold; các thẻ KPI tính bằng DAX và định dạng số theo kiểu Việt Nam. Khi triển khai, thay các bảng nạp sẵn bằng kết nối PostgreSQL tới cùng các VIEW.

`ENC_KEY` và `HMAC_KEY` có giá trị mặc định chỉ dùng cho thực nghiệm. Khi triển khai thật, các khóa này phải được cấp qua biến môi trường và không được lưu trong mã nguồn. Ảnh Hình 4.1 và 4.2 được chụp từ hai trang HTML bằng trình duyệt.
