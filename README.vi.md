# Tối ưu Điều chuyển Tồn kho Đa cửa hàng bằng Thuật toán lai KLA–LS

[English](README.md) | **Tiếng Việt**

Hệ thống tối ưu hóa metaheuristic lai giữa **Kirchhoff's Law Algorithm (KLA)** và **Tìm kiếm cục bộ (`KLA–LS`)** cho bài toán **điều chuyển tồn kho ngang giữa nhiều cửa hàng dưới nhu cầu bất định**. Dự án sử dụng dữ liệu doanh số bán lẻ thực tế từ **Kaggle M5 Forecasting – Accuracy** (*10 cửa hàng thuộc 3 bang × 6 SKU × 49 ngày*), đối chứng với `No Transfer`, `Greedy`, `KLA` thuần và bộ giải tối ưu chính xác **MILP** (`scipy.optimize.milp` / HiGHS), đồng thời tích hợp giao diện demo tương tác bằng **Streamlit**.

---

## Phát biểu bài toán & Phạm vi

- **Mạng lưới & Dữ liệu doanh số thật:** `10` cửa hàng thuộc `3` bang (`CA_1..CA_4`, `TX_1..TX_3`, `WI_1..WI_3`) × `6` SKU bán chạy nhất × `49` ngày cuối (`d_1865..d_1913`) = **`2,940` quan sát sạch** (`0` giá trị thiếu, `0` giá trị âm, giữ nguyên `117` ngày doanh số bằng `0`).
- **Tách dữ liệu chống rò rỉ (*Leakage-Free*):** `42` ngày đầu (`d_1865..d_1906`) dùng cho EDA và dự báo 7 ngày (trung bình 7 ngày lịch sử cuối, `MAE = 25.98` so với baseline `lag 2w` `MAE = 33.20`); `7` ngày cuối (`d_1907..d_1913`) giữ riêng hoàn toàn để kiểm thử ngoài mẫu.
- **Không gian quyết định (NP-hard liên kết đa SKU):** `540` biến nguyên lượng điều chuyển `x_ijk` (`10 × 9 × 6`) + `90` biến nhị phân mở chuyến `y_ij` với ràng buộc liên kết Big-M.
- **Hàm mục tiêu:** Tối thiểu hóa tổng chi phí kỳ 7 ngày:
  $$F(X) = C_{\text{var}}(X) + \sum_{i \neq j} F_{ij}\, y_{ij} + p \cdot \text{Shortage} + h \cdot \text{Leftover}$$
- **Giả định vận hành mô phỏng** *(do M5 chỉ ghi nhận doanh số bán ra, không có tồn kho thực)*:
  - Tồn kho đầu kỳ: `CA_1/WI_1 = 50%`, `TX_1 = 55%`, `CA_4 = 80%`, `TX_3 = 115%`, `CA_2/WI_2 = 155%`, `CA_3/TX_2/WI_3 = 160%` so với dự báo 7 ngày.
  - Ngưỡng an toàn: `100%` | Sức chứa: `>= 200%` | Độ trễ vận chuyển: `lead time = 0`.
  - Chi phí biến đổi: `1.0–2.5 USD/đv` (nội bang), `3.6–5.55 USD/đv` (liên bang).
  - Phí mở chuyến xe cố định `F_ij`: **`180 USD`** (nội bang), **`400 USD`** (liên bang).
  - Phạt thiếu hàng: `p = 10 USD/đv` | Chi phí tồn dư: `h = 0.5 USD/đv`.
  - Kịch bản nhu cầu: `NORMAL` (`1.0x`), `FLASH_SALE` (`+30%`), `SURGE` (`+50%`).

---

## Kết quả thực nghiệm (`run_10`, 5 Seeds: `42–46`)

Đánh giá công bằng trên tập kiểm tra 7 ngày giữ riêng (`pop_size = 15`, `max_iter = 35`, `ls_every = 10`):

| Kịch bản | Phương pháp | Chi phí TB (USD) | Std (USD) | Số tuyến TB | Thiếu hàng TB | Fill Rate (%) | Thời gian TB (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NORMAL** | No Transfer | 22,016.50 | — | 0.0 | 1,924.0 | 86.05% | 0.0000 |
| **NORMAL** | Greedy | 11,703.30 | — | 7.0 | 577.0 | 95.82% | 0.0002 |
| **NORMAL** | KLA | 11,950.67 | 1,294.88 | 6.6 | 451.6 | 96.73% | 0.2124 |
| **NORMAL** | **KLA–LS** | **11,129.70** | **0.00** | **5.0** | 557.0 | 95.96% | 0.2910 |
| **FLASH_SALE (+30%)** | No Transfer | 26,936.50 | — | 0.0 | 2,416.0 | 83.09% | 0.0000 |
| **FLASH_SALE (+30%)** | Greedy | 12,564.40 | — | 7.0 | 606.0 | 95.76% | 0.0002 |
| **FLASH_SALE (+30%)** | KLA | 12,422.67 | 602.09 | 6.6 | 466.5 | 96.73% | 0.2100 |
| **FLASH_SALE (+30%)** | **KLA–LS** | **12,302.00** | **0.00** | **6.0** | 598.0 | 95.81% | 0.3135 |
| **SURGE (+50%)** | No Transfer | 30,216.50 | — | 0.0 | 2,744.0 | 81.22% | 0.0000 |
| **SURGE (+50%)** | Greedy | 13,448.60 | — | 8.0 | 632.0 | 95.67% | 0.0003 |
| **SURGE (+50%)** | KLA | 13,302.90 | 1,076.67 | 7.4 | 449.4 | 96.92% | 0.2493 |
| **SURGE (+50%)** | **KLA–LS** | **13,186.20** | **0.00** | **7.0** | 624.0 | 95.73% | 0.4010 |

- **`KLA–LS`** giảm **49.4%–56.4%** tổng chi phí so với `No Transfer`, vượt `Greedy` trên cả 3 kịch bản với **ít hơn 1–2 tuyến mở**, và triệt tiêu hoàn toàn phương sai qua `5/5` seeds (`Std = 0.00 USD`).
- Đi kèm công cụ kiểm chứng tối ưu chính xác **MILP** (`src/verify_optimality_milp.py`) và phân tích độ nhạy tham số (`src/sensitivity_analysis.py`).

---

## Cấu trúc thư mục

```text
.
├── app/
│   └── app.py                          # Ứng dụng demo Streamlit tương tác
├── data/
│   ├── raw/                            # Đặt sales_train_validation.csv gốc từ Kaggle (gitignored)
│   ├── m5_selected.csv                 # Dữ liệu doanh số M5 đã lọc (10 × 6 × 49)
│   ├── demand_forecast.csv             # Dự báo nhu cầu 7 ngày không rò rỉ dữ liệu
│   ├── demand_actual_test.csv          # Doanh số thực 7 ngày kiểm thử
│   ├── inventory_scenario.csv          # Tồn đầu kỳ, ngưỡng an toàn & sức chứa mô phỏng
│   ├── transfer_cost.csv               # Ma trận chi phí điều chuyển 10 × 10 mô phỏng
│   ├── scenarios.csv                   # Định nghĩa 3 kịch bản (NORMAL, FLASH_SALE, SURGE)
│   └── data_dictionary.md
├── results/
│   ├── summary.csv                     # Bảng tổng hợp đầy đủ các kịch bản, phương pháp & seeds
│   ├── baseline_summary.csv            # Kết quả đối chứng No Transfer & Greedy
│   ├── kla_summary.csv / kla_ls_summary.csv
│   ├── kla_convergence.csv
│   ├── sensitivity_*.csv / *.png       # Kết quả phân tích độ nhạy tham số & siêu tham số
│   ├── eda_report.md / experiment_log.md
│   ├── logs/run_01.md .. run_10.md     # Lưu trữ nhật ký từng lần chạy
│   ├── SummaryForDemo/                 # Dữ liệu đồng bộ phục vụ ứng dụng Streamlit
│   └── *.png                           # Biểu đồ EDA, chi phí, Fill Rate & hội tụ
├── src/
│   ├── prepare_data.py                 # Lọc M5, EDA, dự báo & sinh kịch bản
│   ├── simulator.py                    # Mô phỏng 7 ngày, kiểm tra ràng buộc & hàm F(X)
│   ├── greedy.py                       # Thuật toán tham lam đối chứng (Greedy)
│   ├── kla.py                          # Lõi KLA liên tục, mã hóa/sửa nghiệm & KLA thuần
│   ├── local_search.py                 # Tìm kiếm cục bộ 3 lân cận & thuật toán lai KLA–LS
│   ├── run_experiments.py              # Chạy thực nghiệm tổng hợp & xuất biểu đồ
│   ├── verify_pipeline.py              # Kiểm thử tự động (case biên, Fill Rate, Sphere 5D)
│   ├── verify_optimality_milp.py       # Kiểm chứng nghiệm tối ưu chính xác bằng MILP (HiGHS)
│   └── sensitivity_analysis.py         # Phân tích độ nhạy hàm mục tiêu & siêu tham số
├── 0_menu_chay_du_an.bat .. 5_mo_app_streamlit.bat  # Script chạy nhanh trên Windows
├── requirements.txt
├── README.md                           # Tài liệu tiếng Anh
└── README.vi.md                        # Tài liệu tiếng Việt
```

---

## Cài đặt & Khởi chạy

Yêu cầu Python >= 3.10.

### 1. Cài đặt thư viện
```powershell
python -m pip install -r requirements.txt
```

### 2. Tải dữ liệu M5 gốc (chỉ cần nếu muốn tạo lại `data/*.csv`)
1. Truy cập https://www.kaggle.com/competitions/m5-forecasting-accuracy/data và chấp nhận điều khoản.
2. Tải `sales_train_validation.csv` và đặt tại `data/raw/sales_train_validation.csv`.

*(Các tệp dữ liệu đã xử lý đã có sẵn trong `data/`, nên có thể chạy ngay bước 3–6 mà không cần tải lại.)*

### 3. Chạy kiểm thử tự động
```powershell
python src/verify_pipeline.py
```

### 4. (Tùy chọn) Xử lý lại dữ liệu, EDA & sinh kịch bản
```powershell
python src/prepare_data.py
```

### 5. Chạy thực nghiệm, kiểm chứng MILP & phân tích độ nhạy
```powershell
python src/run_experiments.py
python src/verify_optimality_milp.py
python src/sensitivity_analysis.py
```

### 6. Khởi chạy ứng dụng demo Streamlit
```powershell
python -m streamlit run app/app.py
```

Trên Windows, bạn có thể nhấp đúp `0_menu_chay_du_an.bat` để mở menu điều khiển nhanh.

---

## Tài liệu tham khảo

1. Kaggle, *M5 Forecasting – Accuracy*, https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
2. Ghasemi, M., Khodadadi, N., Trojovský, P., Li, L., Mansor, Z., Abualigah, L., Alharbi, A. H., & El-Kenawy, E.-S. M. (2025). *Kirchhoff’s law algorithm (KLA): a novel physics-inspired non-parametric metaheuristic algorithm for optimization problems*. Artificial Intelligence Review, 58, 325. https://doi.org/10.1007/s10462-025-11289-5
3. Mã tham khảo KLA trên MathWorks File Exchange: https://www.mathworks.com/matlabcentral/fileexchange/181589-kirchhoff-s-law-algorithm-kla
