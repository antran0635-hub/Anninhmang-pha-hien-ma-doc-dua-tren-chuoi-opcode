from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUT_DATA_DIR, REPORTS_DIR
from src.ml_feature_pipeline import (
    SPLIT_FILENAMES,
    _load_and_validate_splits,
    _load_method_sequences,
)
from src.sequence_encoder import encode_methods, flatten_method_ids
from src.vocabulary_builder import build_vocabulary, validate_vocabulary

SPLIT_NAMES = tuple(SPLIT_FILENAMES)


def _save_vocabulary(path: Path, vocabulary: dict[str, Any]) -> None:
    with path.open("w", encoding="utf-8") as json_file:
        json.dump(vocabulary, json_file, ensure_ascii=False, indent=2)


def run_dl_feature_pipeline(
    input_dir: Path = OUTPUT_DATA_DIR,
    output_dir: Path = OUTPUT_DATA_DIR / "dl",
    figures_dir: Path = REPORTS_DIR / "figures",
    max_length: int | None = None,
    length_percentile: float = 95.0,
    windowing: bool = False,
    truncation: str = "head",
) -> dict[str, Any]:
    """Fit Vocabulary trên Training rồi mã hóa ba tập thành mảng NumPy."""
    if not 0 < length_percentile <= 100:
        raise ValueError("length_percentile phải thuộc khoảng (0, 100]")
    if max_length is not None and max_length < 1:
        raise ValueError("max_length phải lớn hơn 0")
    if truncation not in {"head", "tail"}:
        raise ValueError("truncation phải là 'head' hoặc 'tail'")

    apk_records = _load_method_sequences(input_dir / "opcode_sequences.jsonl")
    splits = _load_and_validate_splits(input_dir, apk_records)
    if not splits["train"]:
        raise ValueError("Tập Training không có APK để xây dựng Vocabulary")

    # Vocabulary chỉ nhận các method trong tập Training, không quan sát Validation/Testing.
    training_methods = [
        method
        for row in splits["train"]
        for method in apk_records[row["apk_sha256"]]["methods"]
    ]
    vocabulary = build_vocabulary(training_methods)
    validate_vocabulary(vocabulary)

    # Chọn chiều dài tự động từ phân vị Training; có thể truyền max_length để cố định.
    training_lengths = [
        len(flatten_method_ids(apk_records[row["apk_sha256"]]["methods"], vocabulary))
        for row in splits["train"]
    ]
    effective_max_length = (
        max_length
        if max_length is not None
        else max(1, int(np.percentile(training_lengths, length_percentile, method="higher")))
    )

    all_matrices: dict[str, np.ndarray] = {}
    all_labels: dict[str, np.ndarray] = {}
    metadata_rows: list[dict[str, Any]] = []
    statistics_rows: list[dict[str, Any]] = []
    all_lengths: dict[str, list[int]] = {}
    for split_name in SPLIT_NAMES:
        split_records = splits[split_name]
        encoded_windows: list[np.ndarray] = []
        encoded_labels: list[int] = []
        effective_lengths: list[int] = []
        original_lengths: list[int] = []
        truncated_apks = 0
        for row in split_records:
            apk = apk_records[row["apk_sha256"]]
            method_ids = flatten_method_ids(apk["methods"], vocabulary)
            windows, window_lengths, _, was_truncated = encode_methods(
                apk["methods"],
                vocabulary,
                max_length=effective_max_length,
                windowing=windowing,
                truncation=truncation,
            )
            window_count = len(windows)
            truncated_apks += int(was_truncated)
            original_lengths.append(len(method_ids))
            for window_index, (window, valid_length) in enumerate(zip(windows, window_lengths)):
                encoded_windows.append(window)
                encoded_labels.append(0 if row["label"] == "benign" else 1)
                effective_lengths.append(valid_length)
                metadata_rows.append(
                    {
                        "split": split_name,
                        "apk_sha256": row["apk_sha256"],
                        "apk_name": apk["apk_name"],
                        "label": row["label"],
                        "window_index": window_index,
                        "window_count": window_count,
                        "sequence_length_before": len(method_ids),
                        "sequence_length_after": valid_length,
                        "was_truncated": was_truncated,
                    }
                )

        matrix = (
            np.stack(encoded_windows).astype(np.int32, copy=False)
            if encoded_windows
            else np.empty((0, effective_max_length), dtype=np.int32)
        )
        labels = np.asarray(encoded_labels, dtype=np.int8)
        all_matrices[split_name] = matrix
        all_labels[split_name] = labels
        all_lengths[split_name] = original_lengths
        if matrix.shape[0] != labels.shape[0]:
            raise RuntimeError(f"Số chuỗi và nhãn không khớp ở tập {split_name}")
        if matrix.shape[1] != effective_max_length:
            raise RuntimeError(f"Độ dài chuỗi không đồng nhất ở tập {split_name}")

        pad_id = vocabulary["special_tokens"]["PAD"]["id"]
        unk_id = vocabulary["special_tokens"]["UNK"]["id"]
        pad_count = int(np.count_nonzero(matrix == pad_id))
        unk_count = int(np.count_nonzero(matrix == unk_id))
        non_pad_count = matrix.size - pad_count
        statistics_rows.append(
            {
                "split": split_name,
                "apk_count": len(split_records),
                "sample_count": matrix.shape[0],
                "windowing_enabled": windowing,
                "window_count": matrix.shape[0],
                "sequence_length_limit": effective_max_length,
                "mean_length_before": float(np.mean(original_lengths)) if original_lengths else 0.0,
                "median_length_before": float(np.median(original_lengths)) if original_lengths else 0.0,
                "p95_length_before": (
                    float(np.percentile(original_lengths, 95, method="higher"))
                    if original_lengths
                    else 0.0
                ),
                "max_length_before": max(original_lengths, default=0),
                "mean_length_after": float(np.mean(effective_lengths)) if effective_lengths else 0.0,
                "truncated_apk_count": truncated_apks,
                "truncated_apk_ratio": truncated_apks / len(split_records) if split_records else 0.0,
                "pad_token_count": pad_count,
                "pad_ratio": pad_count / matrix.size if matrix.size else 0.0,
                "unk_token_count": unk_count,
                "unk_ratio_non_pad": unk_count / non_pad_count if non_pad_count else 0.0,
                "vocabulary_size": vocabulary["vocabulary_size"],
                "unique_unknown_opcode_count": "",
            }
        )

    # Đếm Opcode Validation/Testing không nằm trong Vocabulary để thể hiện mức độ UNK.
    for split_name in ("validation", "test"):
        observed_tokens = {
            opcode
            for row in splits[split_name]
            for method in apk_records[row["apk_sha256"]]["methods"]
            for opcode in method
        }
        unseen_count = sum(
            opcode not in vocabulary["token_to_id"] for opcode in observed_tokens
        )
        statistics_rows[SPLIT_NAMES.index(split_name)]["unique_unknown_opcode_count"] = unseen_count
    statistics_rows[SPLIT_NAMES.index("train")]["unique_unknown_opcode_count"] = 0

    output_dir.mkdir(parents=True, exist_ok=True)
    _save_vocabulary(output_dir / "vocabulary.json", vocabulary)
    for split_name in SPLIT_NAMES:
        np.save(output_dir / f"X_{split_name}_dl.npy", all_matrices[split_name], allow_pickle=False)
        np.save(output_dir / f"y_{split_name}_dl.npy", all_labels[split_name], allow_pickle=False)
    pd.DataFrame(metadata_rows).to_csv(output_dir / "window_metadata.csv", index=False)
    pd.DataFrame(statistics_rows).to_csv(
        output_dir / "sequence_statistics.csv", index=False
    )

    sequence_config = {
        "max_length": effective_max_length,
        "max_length_source": "user_config" if max_length is not None else "training_percentile",
        "length_percentile": length_percentile if max_length is None else None,
        "padding": "post",
        "truncation": truncation,
        "windowing": windowing,
        "window_overlap": 0,
        "window_sample_unit": "APK window; split assigned before windowing",
        "method_boundary_token": "<METHOD_SEP>",
        "label_mapping": {"benign": 0, "malware": 1},
        "vocabulary_fit_on": ["train"],
        "vocabulary_size": vocabulary["vocabulary_size"],
    }
    with (output_dir / "sequence_config.json").open("w", encoding="utf-8") as config_file:
        json.dump(sequence_config, config_file, ensure_ascii=False, indent=2)

    figures_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    for split_name in SPLIT_NAMES:
        if all_lengths[split_name]:
            axis.hist(
                all_lengths[split_name],
                bins=min(30, max(1, len(set(all_lengths[split_name])))),
                alpha=0.5,
                label=split_name,
            )
    axis.set_title("Phân bố độ dài chuỗi Opcode theo APK")
    axis.set_xlabel("Số token gồm Opcode và dấu phân cách method")
    axis.set_ylabel("Số mẫu/cửa sổ")
    if any(all_lengths.values()):
        axis.legend()
    figure.tight_layout()
    figure.savefig(figures_dir / "dl_sequence_length_distribution.png")
    plt.close(figure)

    return {
        "output_dir": output_dir,
        "vocabulary_size": vocabulary["vocabulary_size"],
        "max_length": effective_max_length,
        "split_shapes": {name: matrix.shape for name, matrix in all_matrices.items()},
    }
