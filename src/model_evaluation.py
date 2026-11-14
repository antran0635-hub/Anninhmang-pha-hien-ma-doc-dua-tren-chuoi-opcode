from __future__ import annotations

import importlib
import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer

from config import OUTPUT_DATA_DIR
from src.feature_selector import fit_chi2_selector
from src.ml_feature_pipeline import (
    _load_and_validate_splits,
    _load_method_sequences,
)
from src.ngram_extractor import encode_apk_methods
from src.tfidf_processor import create_tfidf_vectorizer

DEFAULT_MODELS = ("random_forest", "svm")
LABEL_MAPPING = {"benign": 0, "malware": 1}


def _read_ml_artifacts(
    ml_dir: Path,
) -> tuple[dict[str, Any], TfidfVectorizer, SelectKBest]:
    config_path = ml_dir / "feature_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Không tìm thấy cấu hình đặc trưng: {config_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    with (ml_dir / "tfidf_vectorizer.pkl").open("rb") as file:
        vectorizer = pickle.load(file)
    with (ml_dir / "selected_features.pkl").open("rb") as file:
        selection_data = pickle.load(file)
    selector = selection_data.get("selector")
    if selector is None:
        raise ValueError("selected_features.pkl không chứa Chi-square selector")
    return config, vectorizer, selector


def _load_split_matrix(ml_dir: Path, split_name: str) -> tuple[sparse.csr_matrix, np.ndarray]:
    matrix_path = ml_dir / f"X_{split_name}_ml.npz"
    labels_path = ml_dir / f"y_{split_name}_ml.npy"
    matrix = sparse.load_npz(matrix_path).tocsr()
    labels = np.load(labels_path, allow_pickle=False)
    if matrix.shape[0] != labels.shape[0]:
        raise ValueError(f"Số mẫu và nhãn không khớp ở tập {split_name}")
    if matrix.shape[0] == 0:
        raise ValueError(f"Tập {split_name} rỗng; không thể đánh giá mô hình")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Nhãn của tập {split_name} phải là số nguyên")
    if set(np.unique(labels).tolist()) - set(LABEL_MAPPING.values()):
        raise ValueError(f"Tập {split_name} chứa nhãn không hợp lệ")
    return matrix, labels


def _create_classifier(name: str, seed: int, labels: np.ndarray) -> Any:
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    if name == "svm":
        return SVC(kernel="linear", class_weight="balanced")
    if name == "xgboost":
        try:
            xgboost = importlib.import_module("xgboost")
        except ImportError as error:
            raise RuntimeError(
                "XGBoost chưa được cài đặt. Cài gói xgboost hoặc bỏ xgboost khỏi --models."
            ) from error
        xgb_classifier = getattr(xgboost, "XGBClassifier")
        positive_count = int(np.count_nonzero(labels == LABEL_MAPPING["malware"]))
        negative_count = int(np.count_nonzero(labels == LABEL_MAPPING["benign"]))
        return xgb_classifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=negative_count / max(positive_count, 1),
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=seed,
        )
    raise ValueError(f"Mô hình không được hỗ trợ: {name}")


def _positive_scores(model: Any, matrix: sparse.spmatrix) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(matrix)[:, 1], dtype=np.float64)
    return np.asarray(model.decision_function(matrix), dtype=np.float64).reshape(-1)


def _default_score_threshold(model: Any) -> float:
    return 0.5 if hasattr(model, "predict_proba") else 0.0


def _classification_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    predictions = (scores >= threshold).astype(np.int8)
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()
    has_both_classes = len(np.unique(labels)) == 2
    return {
        "samples": int(labels.shape[0]),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, scores)) if has_both_classes else None,
        "pr_auc": float(average_precision_score(labels, scores))
        if has_both_classes
        else None,
        "false_positive_rate": float(false_positive / max(true_negative + false_positive, 1)),
        "true_negative": int(true_negative),
        "false_positive": int(false_positive),
        "false_negative": int(false_negative),
        "true_positive": int(true_positive),
    }


def _choose_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict[str, Any]]:
    """Chọn ngưỡng F1 chỉ bằng Validation; khi hòa ưu tiên precision cao hơn."""
    precisions, recalls, thresholds = precision_recall_curve(labels, scores)
    thresholds = np.append(thresholds, np.nextafter(np.max(scores), np.inf))
    precisions = np.append(precisions[:-1], 0.0)
    recalls = np.append(recalls[:-1], 0.0)
    f1_scores = np.divide(
        2 * precisions * recalls,
        precisions + recalls,
        out=np.zeros_like(precisions),
        where=(precisions + recalls) != 0,
    )
    best_index = max(
        range(len(thresholds)),
        key=lambda index: (
            float(f1_scores[index]),
            float(precisions[index]),
            float(thresholds[index]),
        ),
    )
    threshold = float(thresholds[best_index])
    return threshold, _classification_metrics(labels, scores, threshold)


def _cross_validate_model(
    model_name: str,
    documents: list[str],
    labels: np.ndarray,
    ngram_config: dict[str, Any],
    n_splits: int,
    n_repeats: int,
    random_state: int,
) -> list[dict[str, Any]]:
    """Fit TF-IDF, Chi-square và classifier riêng bên trong từng training fold."""
    class_counts = np.bincount(labels, minlength=2)
    if int(class_counts.min()) < n_splits:
        raise ValueError(
            f"{model_name}: mỗi lớp cần ít nhất {n_splits} APK trong Training "
            "để chạy Stratified CV."
        )

    cross_validator = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=random_state,
    )
    results: list[dict[str, Any]] = []
    for fold_number, (train_indices, validation_indices) in enumerate(
        cross_validator.split(np.zeros(labels.shape[0]), labels)
    ):
        fold_train_docs = [documents[index] for index in train_indices]
        fold_validation_docs = [documents[index] for index in validation_indices]
        fold_train_labels = labels[train_indices]
        vectorizer = create_tfidf_vectorizer(
            n=int(ngram_config["ngram_n"]),
            min_df=ngram_config["min_df"],
            max_df=ngram_config["max_df"],
            max_features=ngram_config["max_features"],
        )
        training_matrix = vectorizer.fit_transform(fold_train_docs)
        selector = fit_chi2_selector(
            training_matrix,
            fold_train_labels,
            int(ngram_config["chi2_k_requested"]),
        )
        validation_matrix = selector.transform(
            vectorizer.transform(fold_validation_docs)
        )
        classifier = _create_classifier(
            model_name, random_state + fold_number, fold_train_labels
        )
        classifier.fit(selector.transform(training_matrix), fold_train_labels)
        scores = _positive_scores(classifier, validation_matrix)
        metrics = _classification_metrics(
            labels[validation_indices],
            scores,
            threshold=_default_score_threshold(classifier),
        )
        metrics.update(
            {
                "model": model_name,
                "fold": fold_number + 1,
                "train_samples": int(len(train_indices)),
                "validation_samples": int(len(validation_indices)),
                "fold_vocabulary_size": len(vectorizer.vocabulary_),
                "fold_selected_feature_count": int(selector.get_support().sum()),
            }
        )
        results.append(metrics)
    return results


def run_model_stability_evaluation(
    output_dir: Path = OUTPUT_DATA_DIR,
    evaluation_dir: Path = OUTPUT_DATA_DIR / "evaluation",
    models: tuple[str, ...] = DEFAULT_MODELS,
    cv_splits: int = 5,
    cv_repeats: int = 3,
    random_state: int = 42,
) -> dict[str, Any]:
    """So sánh mô hình bằng CV không rò rỉ, Validation và một lần đánh giá Testing."""
    if not models:
        raise ValueError("Cần chọn ít nhất một mô hình")
    if cv_splits < 2 or cv_repeats < 1:
        raise ValueError("cv_splits phải >= 2 và cv_repeats phải >= 1")
    allowed_models = {"random_forest", "svm", "xgboost"}
    if len(set(models)) != len(models) or set(models) - allowed_models:
        raise ValueError(f"Danh sách mô hình không hợp lệ; chọn từ {sorted(allowed_models)}")

    ml_dir = output_dir / "ml"
    ml_config, vectorizer, selector = _read_ml_artifacts(ml_dir)
    training_matrix, training_labels = _load_split_matrix(ml_dir, "train")
    validation_matrix, validation_labels = _load_split_matrix(ml_dir, "validation")
    if len(np.unique(training_labels)) != 2:
        raise ValueError("Training cần có cả nhãn benign và malware")
    if len(np.unique(validation_labels)) != 2:
        raise ValueError("Validation cần có cả nhãn benign và malware để chọn ngưỡng")

    sequences_path = output_dir / "opcode_sequences.jsonl"
    apk_records = _load_method_sequences(sequences_path)
    splits = _load_and_validate_splits(output_dir, apk_records)
    training_documents = [
        encode_apk_methods(apk_records[row["apk_sha256"]]["methods"])
        for row in splits["train"]
    ]
    manifest_labels = np.asarray(
        [LABEL_MAPPING[row["label"]] for row in splits["train"]],
        dtype=np.int8,
    )
    if not np.array_equal(manifest_labels, training_labels):
        raise ValueError("Nhãn Training trong manifest không khớp ma trận ML")
    if len(training_documents) != training_matrix.shape[0]:
        raise ValueError("Số APK trong manifest không khớp số hàng ma trận ML")
    validation_manifest_labels = np.asarray(
        [LABEL_MAPPING[row["label"]] for row in splits["validation"]],
        dtype=np.int8,
    )
    if not np.array_equal(validation_manifest_labels, validation_labels):
        raise ValueError("Nhãn Validation trong manifest không khớp ma trận ML")
    if len(splits["validation"]) != validation_matrix.shape[0]:
        raise ValueError("Số APK Validation trong manifest không khớp ma trận ML")
    selected_feature_count = int(selector.get_support().sum())
    if training_matrix.shape[1] != selected_feature_count:
        raise ValueError("Số đặc trưng Training không khớp Chi-square selector")
    if validation_matrix.shape[1] != selected_feature_count:
        raise ValueError("Số đặc trưng Validation không khớp Chi-square selector")

    cv_rows: list[dict[str, Any]] = []
    comparison_rows: list[dict[str, Any]] = []
    final_models: dict[str, dict[str, Any]] = {}
    for model_name in models:
        folds = _cross_validate_model(
            model_name,
            training_documents,
            training_labels,
            ml_config,
            n_splits=cv_splits,
            n_repeats=cv_repeats,
            random_state=random_state,
        )
        cv_rows.extend(folds)

        classifier = _create_classifier(model_name, random_state, training_labels)
        classifier.fit(training_matrix, training_labels)
        validation_scores = _positive_scores(classifier, validation_matrix)
        threshold, validation_metrics = _choose_threshold(
            validation_labels, validation_scores
        )
        fold_f1 = np.asarray([row["f1"] for row in folds], dtype=np.float64)
        fold_roc_auc = np.asarray(
            [row["roc_auc"] for row in folds if row["roc_auc"] is not None],
            dtype=np.float64,
        )
        comparison_rows.append(
            {
                "model": model_name,
                "cv_f1_mean": float(fold_f1.mean()),
                "cv_f1_std": float(fold_f1.std(ddof=1)),
                "cv_roc_auc_mean": float(fold_roc_auc.mean()) if fold_roc_auc.size else None,
                "cv_roc_auc_std": float(fold_roc_auc.std(ddof=1))
                if fold_roc_auc.size > 1
                else 0.0
                if fold_roc_auc.size == 1
                else None,
                "validation_f1": validation_metrics["f1"],
                "validation_precision": validation_metrics["precision"],
                "validation_recall": validation_metrics["recall"],
                "validation_threshold": threshold,
                "cv_fold_count": len(folds),
            }
        )
        final_models[model_name] = {
            "classifier": classifier,
            "threshold": threshold,
            "validation_metrics": validation_metrics,
        }

    best_model_row = max(
        comparison_rows,
        key=lambda row: (
            row["validation_f1"],
            row["cv_f1_mean"],
            row["model"],
        ),
    )
    best_model_name = best_model_row["model"]

    # Testing chỉ được nạp sau khi đã chọn mô hình và ngưỡng bằng Validation.
    test_matrix, test_labels = _load_split_matrix(ml_dir, "test")
    test_manifest_labels = np.asarray(
        [LABEL_MAPPING[row["label"]] for row in splits["test"]],
        dtype=np.int8,
    )
    if not np.array_equal(test_manifest_labels, test_labels):
        raise ValueError("Nhãn Testing trong manifest không khớp ma trận ML")
    if len(test_labels) != test_matrix.shape[0]:
        raise ValueError("Số APK Testing không khớp ma trận ML")
    if len(np.unique(test_labels)) != 2:
        raise ValueError("Testing cần có cả nhãn benign và malware để báo cáo ROC-AUC/PR-AUC")
    if test_matrix.shape[1] != selected_feature_count:
        raise ValueError("Số đặc trưng Testing không khớp Chi-square selector")
    winning_model = final_models[best_model_name]
    test_scores = _positive_scores(winning_model["classifier"], test_matrix)
    test_metrics = _classification_metrics(
        test_labels,
        test_scores,
        threshold=winning_model["threshold"],
    )

    evaluation_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(cv_rows).to_csv(evaluation_dir / "cv_fold_metrics.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(
        evaluation_dir / "model_comparison.csv", index=False
    )
    report = {
        "selected_model": best_model_name,
        "selected_by": "validation_f1_then_cv_f1",
        "threshold_selected_on": "validation",
        "test_evaluated_once": True,
        "test_metrics": test_metrics,
        "cv_splits": cv_splits,
        "cv_repeats": cv_repeats,
        "random_state": random_state,
        "label_mapping": LABEL_MAPPING,
    }
    with (evaluation_dir / "final_test_metrics.json").open(
        "w", encoding="utf-8"
    ) as json_file:
        json.dump(report, json_file, ensure_ascii=False, indent=2)
    with (evaluation_dir / "best_model.pkl").open("wb") as pickle_file:
        pickle.dump(
            {
                **winning_model,
                "vectorizer": vectorizer,
                "feature_selector": selector,
                "label_mapping": LABEL_MAPPING,
                "ml_feature_config": ml_config,
            },
            pickle_file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )
    with (evaluation_dir / "evaluation_protocol.json").open(
        "w", encoding="utf-8"
    ) as json_file:
        json.dump(
            {
                "cross_validation_preprocessing_fit": "training fold only",
                "final_preprocessing_fit": "full training split only",
                "model_selection": "validation F1, then mean CV F1",
                "threshold_selection": "validation F1",
                "test_policy": "evaluate selected model once after all selection",
                "models_compared": list(models),
            },
            json_file,
            ensure_ascii=False,
            indent=2,
        )
    return {
        "evaluation_dir": evaluation_dir,
        "selected_model": best_model_name,
        "test_metrics": test_metrics,
        "cross_validation_runs": len(cv_rows),
    }
