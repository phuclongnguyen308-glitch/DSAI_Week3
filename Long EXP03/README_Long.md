# Handover Phú cho Long: EXP03

## 1. Trong gói này có gì
| Thư mục / file | Dùng để làm gì |
|---|---|
| `EXP03_Starter.ipynb` | Notebook mẫu đã chạy: nạp mô hình, kiểm tra tái lập, 4 kịch bản, khung Permutation Importance |
| `code/exp03_helpers.py` | Hàm nạp dữ liệu/split, huấn luyện lại đúng mô hình theo seed, `get_scenarios()` (Original, A, B1, B2) |
| `Model_Selection_Record.md` | Mô hình chính = DT và lý do chọn (đã khóa theo Protocol v1) |
| `models/` | Mô hình đã huấn luyện, seed 42: DT và RF cho Original (FS2), A (FS2_A), B2 (FS2, train ID≥3136); thêm LR FS2 |
| `splits/` | Danh sách ID Train/Test của 5 seed (42, 123, 2024, 2025, 2026) |
| `data/Train.csv` | Dữ liệu gốc (không sửa) |
| `reference/` | Protocol khóa + mã băm, `best_params_all_configs.csv` (hyperparameter từng cấu hình/seed), `all_metrics_long.csv`, dự đoán Test và OOF để đối chiếu |

Chạy thử: `pip install scikit-learn pandas joblib shap`, mở `EXP03_Starter.ipynb` ở thư mục gốc của gói. Mô hình seed khác 42 tự huấn luyện lại bằng hyperparameter đã chọn từ CV (không search lại); đã kiểm tra khớp xác suất dự đoán đã khóa (sai khác < 1e-15) ở cả 5 seed cho DT và 3 seed cho RF.

## 2. Bốn cấu hình cần giải thích (theo Thầy)
| Cấu hình | Mô hình | Đặc trưng | Train | Đánh giá trên |
|---|---|---|---|---|
| Original | DT (chính), RF (bổ sung) | FS2 (8) | toàn bộ Train | Test đầy đủ và Test ID≥3136 |
| A | như trên | FS2 bỏ `Discount_offered`, `Weight_in_gms` (6) | toàn bộ Train | Test đầy đủ và Test ID≥3136 |
| B1 | mô hình Original | FS2 | toàn bộ Train | Test ID≥3136 |
| B2 | mô hình riêng | FS2 | chỉ Train ID≥3136 | Test ID≥3136 |
B1 và B2 so sánh trên **cùng** Test ID≥3136. `ID` chỉ để lọc dòng, không bao giờ là đặc trưng. Kích thước Test ID≥3136 thay đổi theo seed (seed 42: 1.589; tỷ lệ trễ 44,18%).

## 3. EXP03 cần làm (Thầy yêu cầu)
- Global Permutation Importance, SHAP Global, SHAP Beeswarm, SHAP Dependence Plot (`Discount_offered`, `Weight_in_gms`), Local SHAP.
- So sánh importance: (a) Full Test vs Test ID≥3136 của cùng mô hình; (b) mô hình B2; (c) trước/sau khi bỏ Discount + Weight.
- SHAP: dữ liệu nền lấy từ **Train**, cùng một cách giải thích cho mọi kịch bản.
- Importance ổn định qua 5 seed: báo mean ± std, không chọn seed đẹp.

## 4. Năm câu Thầy muốn trả lời
1. Đặc trưng nào đóng góp nhiều nhất vào dự đoán?
2. `Discount_offered` và `Weight_in_gms` có nổi bật không?
3. Importance có đổi khi đánh giá ngoài khối bất thường (ID≥3136)?
4. Các đặc trưng quan trọng có ổn định qua seed?
5. Chúng phản ánh quan hệ nghiệp vụ có ý nghĩa hay chỉ là cấu trúc dữ liệu?

## 5. Quy tắc bắt buộc
- Không dùng Test để chọn mô hình, hyperparameter hay ngưỡng. Không đổi Protocol vì kết quả không đẹp.
- Ngoài khối bất thường AUC ≈ 0,5 (B1/B2): SHAP chỉ cho biết mô hình dùng gì, **không** khẳng định đã tìm ra yếu tố rủi ro đáng tin cậy.
- Không diễn giải nhân quả. Không dùng "confirmed data leakage", "fraudulent dataset", "proven shortcut learning". Dùng "potential", "structural artifact", "hypothesis".
- Phân tích thêm sau khi đã thấy kết quả Test → ghi là **Post-hoc Exploratory Analysis**.
- Cutoff ID 3.135 phát hiện trên toàn bộ dữ liệu (ghi vào Limitations). Chưa được nói ID phản ánh thứ tự thời gian.
- Khi xong: gửi lại t notebook + bảng + hình để Technical QA (hạn 13/12 18:00).
