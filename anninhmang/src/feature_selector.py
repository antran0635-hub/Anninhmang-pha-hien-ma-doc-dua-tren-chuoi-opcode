from __future__ import annotations

from typing import Any

from scipy import sparse
from sklearn.feature_selection import SelectKBest, chi2


def fit_chi2_selector(
    training_matrix: sparse.spmatrix,
    training_labels: Any,
    k: int,
) -> SelectKBest:
    """Fit Chi-square duy nhất trên ma trận và nhãn Training."""
    if training_matrix.shape[0] != len(training_labels):
        raise ValueError("Số mẫu Training trong ma trận và nhãn không khớp")
    if training_matrix.shape[1] == 0:
        raise ValueError("Không có đặc trưng để lựa chọn")
    if k < 1:
        raise ValueError("k phải lớn hơn 0")
    if len(set(training_labels)) < 2:
        raise ValueError("Chi-square yêu cầu Training có ít nhất hai nhãn")
    selector = SelectKBest(score_func=chi2, k=min(k, training_matrix.shape[1]))
    selector.fit(training_matrix, training_labels)
    return selector
