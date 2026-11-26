from __future__ import annotations

from collections import Counter, defaultdict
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
    """Keep a package (including mixed labels) in one split; approximate class ratios."""
    # Gộp bản sao ở cấp APK và từ chối hash có nhãn mâu thuẫn trước khi chia tập.
    if len(ratios) != 3 or any(not np.isfinite(ratio) or ratio < 0 for ratio in ratios) or not np.isclose(sum(ratios), 1.0):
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

    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for sha256, record in sorted(unique_by_sha.items()):
        package = str(record.get("package_name") or "").strip()
        groups[("package", package) if package else ("sha256", sha256)].append(record)
    if any(len(group) > 1 for group in groups.values()):
        rng = np.random.RandomState(random_state)
        shuffled_groups = list(groups.values())
        rng.shuffle(shuffled_groups)
        shuffled_groups.sort(key=len, reverse=True)
        labels = sorted(by_label)
        targets = {label: _allocate_class_counts(len(by_label[label]), ratios) for label in labels}
        assigned = {label: [0, 0, 0] for label in labels}
        result: dict[str, list[dict[str, Any]]] = {name: [] for name in ("train", "validation", "test")}
        for group in shuffled_groups:
            counts = Counter(str(row["label"]) for row in group)
            # Minimize the increase in squared class-count error; zero-ratio sets stay empty.
            def cost(index: int) -> float:
                return sum(
                    ((assigned[label][index] + counts[label] - targets[label][index]) ** 2
                     - (assigned[label][index] - targets[label][index]) ** 2)
                    / max(1, len(by_label[label]))
                    for label in labels
                )

            chosen = min((i for i in range(3) if ratios[i] > 0), key=cost)
            result[("train", "validation", "test")[chosen]].extend(group)
            for label, count in counts.items():
                assigned[label][chosen] += count
        return result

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
