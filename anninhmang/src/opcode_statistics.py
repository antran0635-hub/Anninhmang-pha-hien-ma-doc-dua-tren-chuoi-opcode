from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def write_opcode_statistics(
    records: list[dict[str, Any]],
    csv_path: Path,
    figures_dir: Path,
) -> None:
    # Đếm tần suất toàn bộ và theo method/APK; đồng thời đo độ dài từng method.
    frequencies: Counter[str] = Counter()
    method_counts: Counter[str] = Counter()
    apk_counts: dict[str, set[str]] = defaultdict(set)
    lengths: list[int] = []
    for record in records:
        opcodes = record["opcodes"]
        lengths.append(len(opcodes))
        frequencies.update(opcodes)
        method_counts.update(set(opcodes))
        for opcode in set(opcodes):
            apk_counts[opcode].add(record["apk_sha256"])

    # Mỗi dòng opcode là một mnemonic; dòng summary chứa số liệu toàn bộ dữ liệu.
    rows = [
        {
            "metric": "opcode",
            "opcode": opcode,
            "frequency": frequency,
            "method_count": method_counts[opcode],
            "apk_count": len(apk_counts[opcode]),
            "method_length_min": "",
            "method_length_mean": "",
            "method_length_max": "",
            "unique_opcode_count": "",
        }
        for opcode, frequency in sorted(frequencies.items())
    ]
    rows.append(
        {
            "metric": "summary",
            "opcode": "",
            "frequency": sum(frequencies.values()),
            "method_count": len(records),
            "apk_count": len({record["apk_sha256"] for record in records}),
            "method_length_min": min(lengths) if lengths else 0,
            "method_length_mean": (sum(lengths) / len(lengths)) if lengths else 0,
            "method_length_max": max(lengths) if lengths else 0,
            "unique_opcode_count": len(frequencies),
        }
    )
    columns = [
        "metric",
        "opcode",
        "frequency",
        "method_count",
        "apk_count",
        "method_length_min",
        "method_length_mean",
        "method_length_max",
        "unique_opcode_count",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(csv_path, index=False)

    # Tạo biểu đồ tần suất các mnemonic phổ biến nhất để kiểm tra phân bố nhanh.
    figures_dir.mkdir(parents=True, exist_ok=True)
    top_opcodes = frequencies.most_common(20)
    figure, axis = plt.subplots(figsize=(12, 6))
    if top_opcodes:
        labels, values = zip(*top_opcodes)
        axis.bar(labels, values)
        axis.tick_params(axis="x", labelrotation=60)
    else:
        axis.text(0.5, 0.5, "No opcode sequences", ha="center", va="center")
        axis.set_axis_off()
    axis.set_title("20 Opcode có tần suất cao nhất")
    axis.set_ylabel("Số lần xuất hiện")
    figure.tight_layout()
    figure.savefig(figures_dir / "opcode_frequency.png")
    plt.close(figure)

    # Biểu đồ thứ hai mô tả độ dài chuỗi Opcode của từng method.
    figure, axis = plt.subplots(figsize=(10, 6))
    if lengths:
        axis.hist(lengths, bins=min(30, max(1, len(set(lengths)))))
    else:
        axis.text(0.5, 0.5, "No opcode sequences", ha="center", va="center")
        axis.set_axis_off()
    axis.set_title("Phân bố độ dài chuỗi Opcode theo method")
    axis.set_xlabel("Số lượng Opcode")
    axis.set_ylabel("Số method")
    figure.tight_layout()
    figure.savefig(figures_dir / "method_length_distribution.png")
    plt.close(figure)
