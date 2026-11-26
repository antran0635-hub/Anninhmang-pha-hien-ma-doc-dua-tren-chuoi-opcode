"""Huấn luyện các mô hình ML từ dữ liệu đã trích xuất đặc trưng."""
import json
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz, vstack
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)


def load_split(folder, split):
    X = load_npz(folder / f'X_{split}_ml.npz').tocsr()
    y = np.load(folder / f'y_{split}_ml.npy', allow_pickle=False)
    # Kiểm tra số lượng mẫu và nhãn của từng tập
    if y.ndim != 1 or X.shape[0] != len(y):
        raise ValueError(f'{split}: số hàng dữ liệu không khớp số nhãn')
    if set(y) != {0, 1}:
        raise ValueError(f'{split}: cần có đủ hai lớp benign và malware')
    if X.shape[1] == 0 or not np.isfinite(X.data).all() or (X.data < 0).any():
        raise ValueError(f'{split}: ma trận TF-IDF không hợp lệ')
    return X, y.astype(int)


def build_models():
    return {
        'MNB': MultinomialNB(alpha=1.0),
        'LR': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'LinearSVM': LinearSVC(C=1.0, class_weight='balanced', random_state=42),
        'RF': RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                   class_weight='balanced_subsample', random_state=42, n_jobs=-1),
    }


def evaluate(model, X, y):
    start = perf_counter()
    pred = model.predict(X)
    seconds = perf_counter() - start
    # SVM dùng decision_function, các mô hình còn lại dùng xác suất
    if hasattr(model, 'decision_function'):
        score = model.decision_function(X)
    else:
        score = model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'accuracy': accuracy_score(y, pred),
        'precision': precision_score(y, pred, zero_division=0),
        'recall': recall_score(y, pred, zero_division=0),
        'f1': f1_score(y, pred, zero_division=0),
        'roc_auc': roc_auc_score(y, score),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn),
        'tp': int(tp),
        'fpr': float(fp / (fp + tn)),
        'predict_seconds': seconds,
        'seconds_per_apk': seconds / len(y)
    }


def run(input_dir, output_dir):
    folder = Path(input_dir)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError('Chọn thư mục kết quả mới để không ghi đè lần chạy cũ')
    # Bước 1: Đọc dữ liệu train và validation
    X_train, y_train = load_split(folder, 'train')
    X_val, y_val = load_split(folder, 'validation')
    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError('Số đặc trưng train/validation không khớp')
    # Bước 2: Huấn luyện lần lượt bốn mô hình
    models = build_models()
    rows = []
    for name, model in models.items():
        start = perf_counter()
        model.fit(X_train, y_train)
        elapsed = perf_counter() - start
        result = evaluate(model, X_val, y_val)
        result['model'] = name
        result['train_seconds'] = elapsed
        rows.append(result)
    # Bước 3: Chọn mô hình theo F1, Recall và Precision trên validation
    table = pd.DataFrame(rows)
    table = table.sort_values(['f1', 'recall', 'precision'], ascending=False)
    best_name = table.iloc[0]['model']
    best = models[best_name]
    # Huấn luyện lại classifier, giữ nguyên bộ đặc trưng đã fit trên train
    start = perf_counter()
    X_full = vstack([X_train, X_val]).tocsr()
    y_full = np.concatenate([y_train, y_val])
    best.fit(X_full, y_full)
    elapsed = perf_counter() - start
    # Bước 4: Đánh giá mô hình đã chọn trên tập test
    X_test, y_test = load_split(folder, 'test')
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError('Số đặc trưng train/test không khớp')
    metrics = evaluate(best, X_test, y_test)
    metrics['model'] = best_name
    metrics['train_seconds'] = elapsed
    # Bước 5: Lưu kết quả
    output.mkdir(parents=True)
    table.to_csv(output / 'baseline_validation.csv', index=False)
    (output / 'baseline_test.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    y_pred = best.predict(X_test)
    report = classification_report(y_test, y_pred, labels=[0, 1],
                                   target_names=['benign', 'malware'], zero_division=0)
    (output / 'classification_report.txt').write_text(report, encoding='utf-8')
    joblib.dump(best, output / 'baseline_opcode_model.joblib')
    print(table.to_string(index=False))
    print(json.dumps(metrics, indent=2))
    return metrics
