# Bảng tổng hợp so sánh ML Baseline và Deep Learning

| model       | group         |   accuracy |   precision |   recall |   f1_score |   roc_auc |   fpr |   fp |   fn |   inference_time_sec |
|:------------|:--------------|-----------:|------------:|---------:|-----------:|----------:|------:|-----:|-----:|---------------------:|
| LR          | ML Baseline   |       0.95 |    0.909091 |      1   |   0.952381 |         1 |   0.1 |    1 |    0 |           nan        |
| BiLSTM      | Deep Learning |       0.6  |    0.583333 |      0.7 |   0.636364 |       nan | nan   |  nan |  nan |             0.046063 |
| Transformer | Deep Learning |       1    |    1        |      1   |   1        |       nan | nan   |    0 |    0 |             0.017076 |
