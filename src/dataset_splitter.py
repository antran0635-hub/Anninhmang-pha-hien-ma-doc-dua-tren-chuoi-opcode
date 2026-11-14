from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np


# Phân bổ phần dư theo phần thập phân lớn nhất để tổng kích thước luôn chính xác.
def _allocate_class_counts(count: int, ratios: tuple[float, float, float]) -> list[int]:
    exact = [count * ratio for ratio in ratios]
    allocated = [int(value) for value in exact]
    remaining = count - sum(allocated)
    order = sorted(range(3), key=lambda index: (exact[index] - allocated[index], -index), reverse=True)
    for index in order[:remaining]:
        allocated[index] += 1
    return allocated


def split_apks(
    apk_records: list[dict[str, Any]],
    random_state: int = 42,
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> dict[str, list[dict[str, Any]]]:
    """Split unique APKs by label so all methods from an APK remain in one set."""
    # Gộp bản sao ở cấp APK và từ chối hash có nhãn mâu thuẫn trước khi chia tập.
    if any(ratio < 0 for ratio in ratios) or not np.isclose(sum(ratios), 1.0):
        raise ValueError("Split ratios must be non-negative and sum to 1.0")
    unique_by_sha: dict[str, dict[str, Any]] = {}
    for record in apk_records:
        sha256 = str(record.get("apk_sha256", ""))
        if sha256 in unique_by_sha:
            if unique_by_sha[sha256].get("label") != record.get("label"):
                raise ValueError(f"Inconsistent labels for APK SHA-256 {sha256}")
            continue
        unique_by_sha[sha256] = dict(record)

    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in unique_by_sha.values():
        by_label[str(record["label"])].append(record)

    # Xáo trộn riêng theo từng nhãn để duy trì phân tầng và tái lập kết quả.
    rng = np.random.RandomState(random_state)
    split_names = ("train", "validation", "test")
    result = {name: [] for name in split_names}
    for label in sorted(by_label):
        records = sorted(by_label[label], key=lambda item: str(item.get("apk_sha256", "")))
        order = rng.permutation(len(records))
        shuffled = [records[index] for index in order]
        counts = _allocate_class_counts(len(shuffled), ratios)
        start = 0
        for name, count in zip(split_names, counts):
            result[name].extend(shuffled[start : start + count])
            start += count
    return result
