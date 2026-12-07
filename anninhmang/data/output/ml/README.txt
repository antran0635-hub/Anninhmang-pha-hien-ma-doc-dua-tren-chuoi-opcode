ML BASELINE - SYNTHETIC DEMO ONLY

Nguồn: anninhmang/data/output/dl, commit 92a88b52d2ad5b22ad6bf6caed5d9b764ed6cc92.
Sáu file NPY nguồn được đối chiếu Git blob SHA-1 chính xác.
Train 80 (40/40), validation 20 (10/10), test 20 (10/10).
Giải mã vocabulary, bỏ PAD, bigram không vượt ranh giới method, TF-IDF và Chi-square fit trên train.
Có 895 đặc trưng; k=min(1000,895)=895 nên không giảm chiều.
Chọn LR theo F1/recall/precision validation, hòa thì theo thứ tự mô hình gốc. Fit lại classifier trên train+validation, giữ nguyên biến đổi; test cuối cùng.
Dữ liệu giả lập, KHÔNG phải kết quả thực nghiệm APK thật. baseline_test.json có is_experiment_result=false và is_demo_result=true.
Bộ gitnhom.rar trước đó chỉ có 1 benign APK, validation/test rỗng, không trộn vào demo. Xem real_data_audit.json (báo cáo kiểm tra trước).
Khuyến nghị upload vào anninhmang/data/output/ml/synthetic_demo/ để không ghi đè dữ liệu thật hoặc bộ kiểm tra cũ. Chỉ thay thế ở ml/ nếu trưởng nhóm đồng ý; phải giữ ghi chú synthetic.
Chạy lại bằng Python: python run_ml_demo.py --input-dir <thu_muc_dl> --output-dir <thu_muc_moi>
Thư viện: numpy, scipy, pandas, scikit-learn. Thời gian chạy phụ thuộc máy.
