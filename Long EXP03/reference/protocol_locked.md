# Protocol v1 — khóa trước khi chạy EXP01–02 (2026-12-08)
Chốt bởi Phú (đồng ý đề xuất 5 điểm Tuần 1). Không thay đổi sau khi thấy kết quả Test.

1. Feature sets: FS1 (10), FS2 (8, cấu hình chính), FS3 (6) đúng định nghĩa của Thầy. Positive class = Late_Delivery = 1.
2. Sensitivity (đã khai báo trước):
   (A) FS2_A = FS2 bỏ Discount_offered và Weight_in_gms (6 biến), huấn luyện/đánh giá trên toàn bộ dữ liệu.
   (B) FS2 (8 biến), chỉ huấn luyện trên Train có ID>=3136 và đánh giá trên Test có ID>=3136.
   Mọi mô hình huấn luyện trên toàn bộ Train đều được báo cáo thêm trên Test ID>=3136. ID không bao giờ là đặc trưng.
3. Chọn hyperparameter: 5-fold StratifiedKFold(shuffle, random_state=seed) trên Train, refit theo F1 lớp trễ; ghi thêm CV AP và ROC-AUC.
   Grid theo đề xuất của Thầy. LR, DT: GridSearchCV đầy đủ. RF: RandomizedSearchCV n_iter=20 trên đúng không gian grid của Thầy (random_state=seed) do giới hạn tính toán.
   Chọn mô hình: chỉ đủ điều kiện nếu CV AP và CV ROC-AUC (trung bình 5 seed) cao hơn Dummy; trong nhóm đủ điều kiện chọn CV F1 cao nhất. Không dùng Test.
   Ngưỡng 0.5 cho EXP01–02 (phân tích ngưỡng thuộc EXP04, chọn trên OOF của Train).
4. Seeds: 42, 123, 2024, 2025, 2026 (42 là seed chính). Báo cáo mean ± std cả 5 seed, không chọn seed đẹp.
5. Test chỉ dùng để đánh giá cuối từng cấu hình đã chọn trên CV. Không quay lại chỉnh phương pháp sau khi xem Test.
Split dùng chung: splits/split_seed_<seed>.csv (8.799 train / 2.200 test).
