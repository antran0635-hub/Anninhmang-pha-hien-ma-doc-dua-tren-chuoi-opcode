from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from config import (
    OUTPUT_DATA_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    REPORTS_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)
from src.apk_manager import ApkRecord, discover_apks
from src.data_cleaner import clean_sequences
from src.dataset_splitter import split_apks
from src.opcode_extractor import ExtractionResult, MethodSequence, extract_apk
from src.opcode_statistics import write_opcode_statistics


def _record_to_method_row(
    apk: ApkRecord,
    method: MethodSequence,
) -> dict[str, Any]:
    return {
        "apk_name": apk.name,
        "apk_path": str(apk.path),
        "apk_sha256": apk.sha256,
        "label": apk.label,
        "source": apk.source,
        "class_name": method.class_name,
        "method_name": method.method_name,
        "method_descriptor": method.method_descriptor,
        "method_id": method.method_id,
        "opcodes": method.opcodes,
        "opcode_count": len(method.opcodes),
        "extraction_status": method.extraction_status,
        "method_error": method.error,
    }


def _report_row(apk: ApkRecord, status: str, error: str = "", **counts: int) -> dict[str, Any]:
    return {
        "apk_name": apk.name,
        "apk_path": str(apk.path),
        "apk_sha256": apk.sha256,
        "label": apk.label,
        "source": apk.source,
        "status": status,
        "class_count": counts.get("class_count", 0),
        "method_count": counts.get("method_count", 0),
        "opcode_count": counts.get("opcode_count", 0),
        "error": error,
    }


def run_pipeline(
    raw_data_dir: Path = RAW_DATA_DIR,
    output_dir: Path = OUTPUT_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
    metadata_csv: Path | None = None,
    parser: Callable[[Path], Any] | None = None,
) -> dict[str, Any]:
    # Khởi tạo thư mục và quét APK theo nhãn; các APK trùng hoặc xung đột được báo cáo.
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    records = discover_apks(raw_data_dir, metadata_csv)
    by_hash: dict[str, list[ApkRecord]] = defaultdict(list)
    for apk in records:
        if apk.sha256:
            by_hash[apk.sha256].append(apk)

    conflicted_hashes = {
        sha256
        for sha256, group in by_hash.items()
        if len({apk.label for apk in group}) > 1
    }
    duplicate_paths: set[Path] = set()
    for sha256, group in by_hash.items():
        if sha256 in conflicted_hashes:
            continue
        for duplicate in group[1:]:
            duplicate_paths.add(duplicate.path)

    # Trích xuất từng APK độc lập để lỗi một mẫu không dừng toàn bộ quy trình.
    report_rows: list[dict[str, Any]] = []
    method_rows: list[dict[str, Any]] = []
    for apk in records:
        if apk.sha256 in conflicted_hashes:
            report_rows.append(_report_row(apk, "label_conflict", "Same SHA-256 has multiple labels"))
            continue
        if apk.path in duplicate_paths:
            report_rows.append(_report_row(apk, "duplicate_sha256", "Duplicate of an earlier APK"))
            continue
        if apk.validation_status != "valid":
            report_rows.append(_report_row(apk, apk.validation_status, apk.validation_error))
            continue
        result: ExtractionResult = extract_apk(apk, parser=parser)
        report_rows.append(
            _report_row(
                apk,
                result.status,
                result.error,
                class_count=result.class_count,
                method_count=result.method_count,
                opcode_count=result.opcode_count,
            )
        )
        method_rows.extend(_record_to_method_row(apk, method) for method in result.sequences)

    # Làm sạch rồi ghi một dòng JSONL cho mỗi method, không ghép method trong APK.
    cleaned_rows, removed_rows = clean_sequences(method_rows)
    jsonl_path = output_dir / "opcode_sequences.jsonl"
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as jsonl_file:
        for row in cleaned_rows:
            jsonl_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    pd.DataFrame(
        report_rows,
        columns=[
            "apk_name",
            "apk_path",
            "apk_sha256",
            "label",
            "source",
            "status",
            "class_count",
            "method_count",
            "opcode_count",
            "error",
        ],
    ).to_csv(output_dir / "extraction_report.csv", index=False)
    pd.DataFrame(
        removed_rows,
        columns=["apk_name", "apk_sha256", "method_id", "reason", "detail"],
    ).to_csv(processed_dir / "cleaning_report.csv", index=False)

    # Tổng hợp số liệu method lên cấp APK trước khi chia train/validation/test.
    apk_metadata: dict[str, dict[str, Any]] = {}
    for row in cleaned_rows:
        apk_metadata.setdefault(
            row["apk_sha256"],
            {
                "apk_name": row["apk_name"],
                "apk_path": row["apk_path"],
                "apk_sha256": row["apk_sha256"],
                "label": row["label"],
                "source": row["source"],
                "method_count": 0,
                "opcode_count": 0,
            },
        )
        apk_metadata[row["apk_sha256"]]["method_count"] += 1
        apk_metadata[row["apk_sha256"]]["opcode_count"] += row["opcode_count"]

    splits = split_apks(
        list(apk_metadata.values()),
        random_state=RANDOM_STATE,
        ratios=(TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO),
    )
    for split_name, split_records in splits.items():
        pd.DataFrame(
            split_records,
            columns=[
                "apk_name",
                "apk_path",
                "apk_sha256",
                "label",
                "source",
                "method_count",
                "opcode_count",
            ],
        ).to_csv(output_dir / f"{split_name}.csv", index=False)

    # Sinh thống kê CSV và biểu đồ trên các chuỗi method hợp lệ.
    write_opcode_statistics(
        cleaned_rows, output_dir / "opcode_statistics.csv", figures_dir
    )
    return {
        "discovered_apks": len(records),
        "clean_method_sequences": len(cleaned_rows),
        "removed_method_sequences": len(removed_rows),
        "split_apk_counts": {name: len(items) for name, items in splits.items()},
        "report_path": output_dir / "extraction_report.csv",
    }


if __name__ == "__main__":
    from pipeline import main as run_project

    run_project()
