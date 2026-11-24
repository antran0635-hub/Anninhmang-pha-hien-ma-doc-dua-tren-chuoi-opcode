"""Baseline on the existing APK-level train/validation/test split."""
import json
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)
from scipy.sparse import vstack


def load_split(folder, split):
    X = load_npz(folder / f'X_{split}_ml.npz').tocsr()
    y = np.load(folder / f'y_{split}_ml.npy', allow_pickle=False)
    if y.ndim != 1 or X.shape[0] != len(y) or set(y) != {0, 1}:
        raise ValueError(f'{split}: cần đủ hai lớp 0/1 và số hàng khớp nhãn')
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
    score = model.decision_function(X) if hasattr(model, 'decision_function') else model.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(accuracy=accuracy_score(y, pred), precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                roc_auc=roc_auc_score(y, score), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                fpr=float(fp/(fp+tn)), predict_seconds=seconds,
                seconds_per_apk=seconds/len(y))


def run(input_dir, output_dir):
    folder, output = Path(input_dir), Path(output_dir)
    if output.exists():
        raise FileExistsError('Chọn thư mục kết quả mới để không ghi đè lần chạy cũ')
    X, y = load_split(folder, 'train')
    V, vy = load_split(folder, 'validation')
    if X.shape[1] != V.shape[1]:
        raise ValueError('Số đặc trưng train/validation không khớp')
    models = build_models()
    rows = []
    for name, model in models.items():
        start = perf_counter()
        model.fit(X, y)
        elapsed = perf_counter() - start
        rows.append(dict(model=name, train_seconds=elapsed, **evaluate(model, V, vy)))
    table = pd.DataFrame(rows).sort_values(['f1', 'recall', 'precision'], ascending=False, kind='stable')
    best_name = table.iloc[0]['model']
    best = models[best_name]
    # Keep the existing train-fitted feature transform frozen.
    start = perf_counter()
    best.fit(vstack([X, V]).tocsr(), np.concatenate([y, vy]))
    elapsed = perf_counter() - start
    T, ty = load_split(folder, 'test')
    if X.shape[1] != T.shape[1]:
        raise ValueError('Số đặc trưng train/test không khớp')
    metrics = dict(model=best_name, train_seconds=elapsed, **evaluate(best, T, ty))
    output.mkdir(parents=True)
    table.to_csv(output / 'baseline_validation.csv', index=False)
    (output / 'baseline_test.json').write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    (output / 'classification_report.txt').write_text(classification_report(ty, best.predict(T), labels=[0,1], target_names=['benign','malware'], zero_division=0), encoding='utf-8')
    joblib.dump(best, output / 'baseline_opcode_model.joblib')
    print(table.to_string(index=False))
    print(json.dumps(metrics, indent=2))
    return metrics
