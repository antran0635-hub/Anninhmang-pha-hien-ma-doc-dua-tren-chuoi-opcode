from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_selection import SelectKBest

from config import OUTPUT_DATA_DIR
from src.artifact_provenance import MANIFEST, complete_artifacts, input_fingerprints
from src.feature_selector import fit_chi2_selector
from src.ngram_extractor import encode_apk_methods, extract_apk_ngrams
from src.tfidf_processor import (
    create_tfidf_vectorizer,
    get_feature_names,
    parse_document_frequency,
)

LABEL_TO_ID = {"benign": 0, "malware": 1}
SPLIT_FILENAMES = {
    "train": "train.csv",
    "validation": "validation.csv",
    "test": "test.csv",
}


def _read_split_file(path: Path) -> list[dict[str, str]]:
    """Đọc manifest của Prompt 1 mà không chuyển đổi hash SHA-256."""
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required = {"apk_sha256", "label"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"{path} phải có các cột: {', '.join(sorted(required))}")
        return [
            {
                "apk_sha256": (row.get("apk_sha256") or "").strip().lower(),
                "label": (row.get("label") or "").strip().lower(),
                "package_name": (row.get("package_name") or "").strip(),
            }
            for row in reader
        ]


def _iter_method_records(path: Path) -> Iterator[dict[str, Any]]:
    """Validate JSONL one method at a time, shared by ML and disk-backed DL."""
    from src.data_cleaner import SHA256_PATTERN

    found = False
    with path.open("r", encoding="utf-8") as jsonl_file:
        for line_number, line in enumerate(jsonl_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSONL at line {line_number}: {error}") from error
            if not isinstance(record, dict):
                raise ValueError(f"Line {line_number} must be a JSON object")
            sha256 = str(record.get("apk_sha256", "")).strip().lower()
            label = str(record.get("label", "")).strip().lower()
            opcodes = record.get("opcodes")
            if not SHA256_PATTERN.fullmatch(sha256) or label not in LABEL_TO_ID:
                raise ValueError(f"Invalid SHA-256 or label at line {line_number}")
            if not isinstance(opcodes, list) or not opcodes:
                raise ValueError(f"Empty or invalid opcode list at line {line_number}")
            if any(not isinstance(opcode, str) or not opcode for opcode in opcodes):
                raise ValueError(f"Invalid mnemonic at line {line_number}")
            record.update(apk_sha256=sha256, label=label)
            found = True
            yield record
    if not found:
        raise ValueError(f"No method sequences found in {path}")


def _load_method_sequences(path: Path) -> dict[str, dict[str, Any]]:
    """Load methods by APK for the ML document analyzer."""
    apk_records: dict[str, dict[str, Any]] = {}
    for record in _iter_method_records(path):
        sha256, label = record["apk_sha256"], record["label"]
        apk = apk_records.setdefault(sha256, {
            "label": label, "methods": [], "apk_name": str(record.get("apk_name", "")),
        })
        if apk["label"] != label:
            raise ValueError(f"Conflicting labels for SHA-256 {sha256}")
        apk["methods"].append(record["opcodes"])
    return apk_records


def _load_and_validate_splits(
    input_dir: Path,
    apk_records: dict[str, dict[str, Any]],
) -> dict[str, list[dict[str, str]]]:
    """Kiểm tra chồng lặp, nhãn và tính đầy đủ của các APK trong ba tập."""
    splits = {
        split_name: _read_split_file(input_dir / filename)
        for split_name, filename in SPLIT_FILENAMES.items()
    }
    owner_by_sha: dict[str, str] = {}
    owner_by_package: dict[str, str] = {}
    for split_name, split_records in splits.items():
        seen_in_split: set[str] = set()
        for record in split_records:
            sha256 = record["apk_sha256"]
            label = record["label"]
            package = record["package_name"]
            if package:
                if package in owner_by_package and owner_by_package[package] != split_name:
                    raise ValueError(f"Package {package} appears in multiple splits")
                owner_by_package[package] = split_name
            if not sha256 or label not in LABEL_TO_ID:
                raise ValueError(f"{SPLIT_FILENAMES[split_name]} chứa hash hoặc nhãn không hợp lệ")
            if sha256 in seen_in_split:
                raise ValueError(f"APK {sha256} bị lặp trong {split_name}")
            seen_in_split.add(sha256)
            if sha256 in owner_by_sha:
                raise ValueError(
                    f"APK {sha256} xuất hiện ở cả {owner_by_sha[sha256]} và {split_name}"
                )
            owner_by_sha[sha256] = split_name
            if sha256 not in apk_records:
                raise ValueError(f"APK {sha256} trong {split_name} không có method trong JSONL")
            if apk_records[sha256]["label"] != label:
                raise ValueError(f"Nhãn của APK {sha256} không khớp giữa JSONL và {split_name}")

    sequence_hashes = set(apk_records)
    split_hashes = set(owner_by_sha)
    if sequence_hashes != split_hashes:
        missing = sorted(sequence_hashes - split_hashes)
        extra = sorted(split_hashes - sequence_hashes)
        raise ValueError(
            "Manifest và JSONL không chứa cùng tập APK "
            f"(chưa chia tập: {missing[:3]}, không có chuỗi: {extra[:3]})"
        )
    return splits


def _encode_split(
    split_records: list[dict[str, str]],
    apk_records: dict[str, dict[str, Any]],
) -> tuple[list[str], np.ndarray]:
    """Tạo một tài liệu theo APK bằng JSON method-list và mảng nhãn tương ứng."""
    documents = [
        encode_apk_methods(apk_records[record["apk_sha256"]]["methods"])
        for record in split_records
    ]
    labels = np.asarray([LABEL_TO_ID[record["label"]] for record in split_records], dtype=np.int8)
    return documents, labels


def _write_pickle(path: Path, value: Any) -> None:
    with path.open("wb") as pickle_file:
        pickle.dump(value, pickle_file, protocol=pickle.HIGHEST_PROTOCOL)


def run_feature_pipeline(
    input_dir: Path = OUTPUT_DATA_DIR,
    output_dir: Path = OUTPUT_DATA_DIR / "ml",
    n: int = 2,
    min_df: int | float = 1,
    max_df: int | float = 1.0,
    max_features: int | None = None,
    k: int = 1000,
) -> dict[str, Any]:
    """Tạo TF-IDF và Chi-square; chỉ fit các bước học từ vựng trên Training."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / MANIFEST).unlink(missing_ok=True)
    inputs = input_fingerprints(input_dir)
    jsonl_path = input_dir / "opcode_sequences.jsonl"
    apk_records = _load_method_sequences(jsonl_path)
    splits = _load_and_validate_splits(input_dir, apk_records)
    if not splits["train"]:
        raise ValueError("Tập Training không có APK để fit TF-IDF")
    documents: dict[str, list[str]] = {}
    labels: dict[str, np.ndarray] = {}
    for split_name, split_records in splits.items():
        documents[split_name], labels[split_name] = _encode_split(split_records, apk_records)
    if len(set(labels["train"].tolist())) < 2:
        raise ValueError("Tập Training phải có cả hai nhãn để thực hiện Chi-square")

    vectorizer: TfidfVectorizer = create_tfidf_vectorizer(
        n=n,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
    )
    # Chỉ fit vocabulary và IDF bằng Training; các tập còn lại chỉ transform.
    training_matrix = vectorizer.fit_transform(documents["train"])
    transformed = {"train": training_matrix}
    for split_name in ("validation", "test"):
        if documents[split_name]:
            transformed[split_name] = vectorizer.transform(documents[split_name])
        else:
            transformed[split_name] = sparse.csr_matrix(
                (0, training_matrix.shape[1]), dtype=training_matrix.dtype
            )

    selector: SelectKBest = fit_chi2_selector(training_matrix, labels["train"], k)
    selected = {
        split_name: (
            selector.transform(matrix).tocsr()
            if matrix.shape[0]
            else sparse.csr_matrix(
                (0, int(selector.get_support().sum())), dtype=training_matrix.dtype
            )
        )
        for split_name, matrix in transformed.items()
    }
    feature_names = get_feature_names(vectorizer)
    selected_names = [feature_names[index] for index in selector.get_support(indices=True)]
    chi2_scores = selector.scores_
    selector_scores = [
        float(chi2_scores[index]) if np.isfinite(chi2_scores[index]) else 0.0
        for index in selector.get_support(indices=True)
    ]
    ngram_counts = {
        split_name: sum(
            len(extract_apk_ngrams(apk_records[record["apk_sha256"]]["methods"], n))
            for record in split_records
        )
        for split_name, split_records in splits.items()
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_pickle(output_dir / "tfidf_vectorizer.pkl", vectorizer)
    _write_pickle(
        output_dir / "selected_features.pkl",
        {
            "selector": selector,
            "feature_names": selected_names,
            "chi2_scores": selector_scores,
        },
    )
    for split_name, matrix in selected.items():
        sparse.save_npz(output_dir / f"X_{split_name}_ml.npz", matrix)
        np.save(output_dir / f"y_{split_name}_ml.npy", labels[split_name], allow_pickle=False)

    config = {
        "ngram_n": n,
        "min_df": min_df,
        "max_df": max_df,
        "max_features": max_features,
        "chi2_k_requested": k,
        "chi2_k_effective": len(selected_names),
        "label_mapping": LABEL_TO_ID,
        "fit_on": ["train"],
        "transform_only": ["validation", "test"],
        "vocabulary_feature_count": len(feature_names),
    }
    with (output_dir / "feature_config.json").open("w", encoding="utf-8") as config_file:
        json.dump(config, config_file, ensure_ascii=False, indent=2)

    statistics: list[dict[str, Any]] = []
    for split_name, matrix in selected.items():
        statistics.append(
            {
                "record_type": "split_summary",
                "split": split_name,
                "samples": matrix.shape[0],
                "ngram_occurrences": ngram_counts[split_name],
                "features_before_selection": len(feature_names),
                "features_after_selection": matrix.shape[1],
                "nonzero_values": matrix.nnz,
                "matrix_density": matrix.nnz / (matrix.shape[0] * matrix.shape[1])
                if matrix.shape[0] * matrix.shape[1]
                else 0.0,
                "feature_index": "",
                "feature_name": "",
                "chi2_score": "",
            }
        )
    statistics.extend(
        {
            "record_type": "selected_feature",
            "split": "",
            "samples": "",
            "ngram_occurrences": "",
            "features_before_selection": len(feature_names),
            "features_after_selection": len(selected_names),
            "nonzero_values": "",
            "matrix_density": "",
            "feature_index": index,
            "feature_name": feature_name,
            "chi2_score": selector_scores[index],
        }
        for index, feature_name in enumerate(selected_names)
    )
    pd.DataFrame(statistics).to_csv(output_dir / "feature_statistics.csv", index=False)
    complete_artifacts(input_dir, output_dir, "ml", inputs)
    return {
        "output_dir": output_dir,
        "vocabulary_feature_count": len(feature_names),
        "selected_feature_count": len(selected_names),
        "split_shapes": {name: matrix.shape for name, matrix in selected.items()},
    }


def _parse_args() -> argparse.Namespace:
    """Đọc tham số để chạy từng cấu hình N-gram vào thư mục đầu ra riêng."""
    parser = argparse.ArgumentParser(description="Create Opcode N-gram TF-IDF features")
    parser.add_argument("--input-dir", type=Path, default=OUTPUT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DATA_DIR / "ml")
    parser.add_argument("--n", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--min-df", type=parse_document_frequency, default=1)
    parser.add_argument("--max-df", type=parse_document_frequency, default=1.0)
    parser.add_argument("--max-features", type=int, default=None)
    parser.add_argument("--k", type=int, default=1000)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_args()
    result = run_feature_pipeline(
        input_dir=arguments.input_dir,
        output_dir=arguments.output_dir,
        n=arguments.n,
        min_df=arguments.min_df,
        max_df=arguments.max_df,
        max_features=arguments.max_features,
        k=arguments.k,
    )
    print(json.dumps({key: str(value) for key, value in result.items()}, indent=2))
