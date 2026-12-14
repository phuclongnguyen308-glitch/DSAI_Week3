# Model Selection Record – Protocol v1

Quy tắc đã khóa trước khi chạy Test (2026-12-08, sha256 trong `reference/protocol_locked.sha256`):
mô hình chỉ đủ điều kiện nếu CV-AP và CV-ROC-AUC (trung bình 5 seed) cao hơn Dummy; trong nhóm đủ điều kiện chọn CV-F1 cao nhất. Không dùng Test.

## CV trên Train, FS2, huấn luyện toàn bộ Train (mean ± std qua 5 seed)
| Model | CV F1 (lớp trễ) | CV AP | CV ROC-AUC | Đủ điều kiện (AP & AUC > Dummy)? |
|---|---|---|---|---|
| Dummy | 0,7474 | 0,5967 | 0,5000 | – (mốc so sánh) |
| LR | 0,7004 ± 0,0012 | 0,8392 ± 0,0018 | 0,7234 ± 0,0029 | Có |
| **DT** | **0,7025 ± 0,0038** | 0,7142 ± 0,0601 | 0,6607 ± 0,0420 | Có |
| RF | 0,6931 ± 0,0037 | 0,8500 ± 0,0026 | 0,7360 ± 0,0043 | Có |

**Kết quả: DT được chọn là mô hình chính** (CV F1 cao nhất trong nhóm đủ điều kiện). Dummy có F1 cao nhất nhưng không đủ điều kiện vì AP/AUC không hơn chính nó.

## Lưu ý khi báo cáo (trung thực)
- Chênh lệch CV-F1 giữa DT (0,7025), LR (0,7004) và RF (0,6931) rất nhỏ, nằm trong mức nhiễu; DT cũng kém ổn định giữa các seed (std AUC 0,042, AP 0,060).
- Theo CV-AP và CV-AUC, RF và LR tốt hơn DT rõ rệt. Tiêu chí F1 theo Protocol vẫn chọn DT. **Không đổi tiêu chí sau khi thấy kết quả** (yêu cầu của Thầy 11/12). Có thể ghi nhận RF/LR là phân tích bổ sung, đánh dấu rõ.
- Mọi phân tích bổ sung phát sinh sau khi đã xem kết quả Test phải gọi là Post-hoc Exploratory Analysis.
