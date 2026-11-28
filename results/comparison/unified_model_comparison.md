# Bảng tổng hợp so sánh ML Baseline và Deep Learning

> *Lưu ý: Đây là số liệu giả lập kiểm thử khung, không dùng cho báo cáo chính thức.*

| model               | group         |   accuracy |   precision |   recall |   f1_score |   roc_auc |   fpr |   fp |   fn |   inference_time_sec |
|:--------------------|:--------------|-----------:|------------:|---------:|-----------:|----------:|------:|-----:|-----:|---------------------:|
| Naive Bayes         | ML Baseline   |       0.84 |        0.85 |     0.82 |      0.835 |      0.89 |  0.14 |   21 |   27 |                 0.12 |
| Logistic Regression | ML Baseline   |       0.88 |        0.89 |     0.87 |      0.88  |      0.93 |  0.1  |   15 |   19 |                 0.15 |
| Linear SVM          | ML Baseline   |       0.9  |        0.91 |     0.89 |      0.9   |      0.94 |  0.08 |   12 |   16 |                 0.18 |
| Random Forest       | ML Baseline   |       0.91 |        0.92 |     0.9  |      0.91  |      0.96 |  0.07 |   11 |   15 |                 0.45 |
| BiLSTM              | Deep Learning |       0.93 |        0.93 |     0.94 |      0.935 |      0.97 |  0.06 |    9 |    9 |                 1.85 |
| Transformer         | Deep Learning |       0.94 |        0.94 |     0.95 |      0.945 |      0.98 |  0.05 |    8 |    7 |                 2.4  |
