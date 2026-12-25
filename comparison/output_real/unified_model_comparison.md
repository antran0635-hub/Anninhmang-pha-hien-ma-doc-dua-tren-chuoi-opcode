# Bảng tổng hợp so sánh ML Baseline và Deep Learning

> **Phạm vi dữ liệu:** LR, BiLSTM và Transformer được đánh giá trên cùng bộ dữ liệu giả lập gồm 80 mẫu train, 20 mẫu validation và 20 mẫu test. Đây không phải kết quả đánh giá trên APK thực tế.

> **Lưu ý:** N/A nghĩa là nguồn kết quả không cung cấp chỉ số đó, không có nghĩa là giá trị bằng 0.

| model       | group         |   accuracy |   precision |   recall |   f1_score |   roc_auc |   fpr |   fp |   fn |   inference_time_sec |
|:------------|:--------------|-----------:|------------:|---------:|-----------:|----------:|------:|-----:|-----:|---------------------:|
| LR          | ML Baseline   |       0.95 |    0.909091 |      1   |   0.952381 |         1 |   0.1 |    1 |    0 |           N/A        |
| BiLSTM      | Deep Learning |       0.6  |    0.583333 |      0.7 |   0.636364 |       N/A | N/A   |  N/A |  N/A |             0.046063 |
| Transformer | Deep Learning |       1    |    1        |      1   |   1        |       N/A | N/A   |    0 |    0 |             0.017076 |
