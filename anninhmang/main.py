from __future__ import annotations

import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import pandas as pd

from config import (
    FILTER_SHORT_METHODS,
    MIN_OPCODE_LENGTH,
    OUTPUT_DATA_DIR,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    RAW_DATA_DIR,
    REPORTS_DIR,
    TEST_RATIO,
    TRAIN_RATIO,
    VALIDATION_RATIO,
)
from src.apk_manager import ApkRecord, compute_sha256, discover_apks
from src.artifact_provenance import INPUT_FILES
from src.data_cleaner import clean_sequences
from src.dataset_splitter import split_apks
from src.opcode_extractor import ExtractionResult, MethodSequence, extract_apk
from src.opcode_statistics import write_opcode_statistics

LOGGER = logging.getLogger(__name__)


def _record_to_method_row(
    apk: ApkRecord,
    method: MethodSequence,
) -> dict[str, Any]:
    return {
        "apk_id": apk.sha256,
        "apk_name": apk.name,
        "apk_path": str(apk.path),
        "apk_sha256": apk.sha256,
        "label": apk.label,
        "source": apk.source,
        "package_name": "",
        "dex_name": method.dex_name,
        "dex_index": method.dex_index,
        "class_name": method.class_name,
        "method_name": method.method_name,
        "method_descriptor": method.method_descriptor,
        "method_id": method.method_id,
        "opcodes": method.opcodes,
        "opcode_count": len(method.opcodes),
        "extraction_status": method.extraction_status,
        "method_error": method.error,
        "error": method.error,
    }


def _report_row(
    apk: ApkRecord,
    status: str,
    error: str = "",
    package_name: str = "",
    **counts: int,
) -> dict[str, Any]:
    return {
        "apk_id": apk.sha256,
        "apk_name": apk.name,
        "apk_path": str(apk.path),
        "apk_sha256": apk.sha256,
        "label": apk.label,
        "source": apk.source,
        "package_name": package_name,
        "dex_count": len(apk.dex_names),
        "dex_names": json.dumps(list(apk.dex_names), ensure_ascii=False),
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
    filter_short_methods: bool = FILTER_SHORT_METHODS,
    min_opcode_length: int = MIN_OPCODE_LENGTH,
) -> dict[str, Any]:
    """Extract APK methods and write raw, unfiltered, and configured datasets."""
    if min_opcode_length < 1:
        raise ValueError("min_opcode_length must be at least 1")
    # Khởi tạo thư mục và quét APK theo nhãn; các APK trùng hoặc xung đột được báo cáo.
    output_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = reports_dir / "figures"
    # A failed extraction must not leave a previous completion marker valid.
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps({"run_id": uuid4().hex, "status": "in_progress"}), encoding="utf-8"
    )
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
            LOGGER.warning("Skipping APK with conflicting labels: %s", apk.path)
            report_rows.append(_report_row(apk, "label_conflict", "Same SHA-256 has multiple labels"))
            continue
        if apk.path in duplicate_paths:
            LOGGER.warning("Skipping duplicate APK SHA-256: %s", apk.path)
            report_rows.append(_report_row(apk, "duplicate_sha256", "Duplicate of an earlier APK"))
            continue
        if apk.validation_status != "valid":
            LOGGER.warning("Skipping invalid APK %s: %s", apk.path, apk.validation_error)
            report_rows.append(_report_row(apk, apk.validation_status, apk.validation_error))
            continue
        result: ExtractionResult = extract_apk(apk, parser=parser)
        report_rows.append(
            _report_row(
                apk,
                result.status,
                result.error,
                package_name=result.package_name,
                class_count=result.class_count,
                method_count=result.method_count,
                opcode_count=result.opcode_count,
            )
        )
        if result.status not in {"success", "partial"}:
            LOGGER.warning(
                "APK extraction failed for %s: %s",
                apk.path,
                result.error or result.status,
            )
        elif result.error:
            LOGGER.warning(
                "APK extraction was partial for %s: %s", apk.path, result.error
            )
        apk_method_rows = [
            _record_to_method_row(apk, method) for method in result.sequences
        ]
        for row in apk_method_rows:
            row["package_name"] = result.package_name
        method_rows.extend(apk_method_rows)

    def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as jsonl_file:
            for row in rows:
                jsonl_file.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Keep every extraction result, including empty and failed methods, for audit.
    raw_path = output_dir / "opcode_sequences_raw.jsonl"
    write_jsonl(raw_path, method_rows)
    all_method_rows, all_removed_rows = clean_sequences(method_rows)
    filtered_rows, filtered_removed_rows = clean_sequences(
        method_rows, min_opcode_length=min_opcode_length
    )
    configured_rows = filtered_rows if filter_short_methods else all_method_rows
    write_jsonl(output_dir / "opcode_sequences_all.jsonl", all_method_rows)
    write_jsonl(output_dir / "opcode_sequences_filtered.jsonl", filtered_rows)
    write_jsonl(output_dir / "opcode_sequences.jsonl", configured_rows)

    for row in method_rows:
        if row["extraction_status"] == "method_error":
            continue
        row["method_error"] = row.get("method_error") or row.get("error", "")

    def opcode_total(rows: list[dict[str, Any]]) -> int:
        return sum(len(row["opcodes"]) for row in rows)

    def write_removed_report(path: Path, rows: list[dict[str, str]]) -> None:
        pd.DataFrame(
            rows,
            columns=["apk_name", "apk_sha256", "method_id", "reason", "detail"],
        ).to_csv(path, index=False)

    write_removed_report(processed_dir / "cleaning_report.csv", all_removed_rows)
    write_removed_report(processed_dir / "short_method_report.csv", [
        row for row in filtered_removed_rows if row["reason"] == "short_opcode_sequence"
    ])
    pd.DataFrame(
        [
            {
                "mode": "keep_all_nonempty",
                "min_opcode_length": 1,
                "method_count": len(all_method_rows),
                "removed_method_count": len(all_removed_rows),
                "opcode_count_before_filter": opcode_total(all_method_rows),
                "opcode_count_after_filter": opcode_total(all_method_rows),
            },
            {
                "mode": "minimum_length",
                "min_opcode_length": min_opcode_length,
                "method_count": len(filtered_rows),
                "removed_method_count": len(filtered_removed_rows),
                "opcode_count_before_filter": opcode_total(all_method_rows),
                "opcode_count_after_filter": opcode_total(filtered_rows),
            },
        ]
    ).to_csv(output_dir / "filter_comparison.csv", index=False)

    # The per-method raw file retains method errors; the APK report captures APK outcomes.
    pd.DataFrame(
        report_rows,
        columns=[
            "apk_id",
            "apk_name",
            "apk_path",
            "apk_sha256",
            "label",
            "source",
            "package_name",
            "dex_count",
            "dex_names",
            "status",
            "class_count",
            "method_count",
            "opcode_count",
            "error",
        ],
    ).to_csv(output_dir / "extraction_report.csv", index=False)

    # Build APK-level split manifests from the selected method-filtering mode.
    apk_metadata: dict[str, dict[str, Any]] = {}
    for row in configured_rows:
        apk_metadata.setdefault(
            row["apk_sha256"],
            {
                "apk_id": row["apk_id"],
                "apk_name": row["apk_name"],
                "apk_path": row["apk_path"],
                "apk_sha256": row["apk_sha256"],
                "label": row["label"],
                "source": row["source"],
                "package_name": row["package_name"],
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
                "apk_id",
                "apk_name",
                "apk_path",
                "apk_sha256",
                "label",
                "source",
                "package_name",
                "method_count",
                "opcode_count",
            ],
        ).to_csv(output_dir / f"{split_name}.csv", index=False)

    # Record possible package-level overlap for researchers to review.
    package_splits: dict[str, set[str]] = defaultdict(set)
    for split_name, split_records in splits.items():
        for row in split_records:
            package_name = str(row.get("package_name", "")).strip()
            if package_name:
                package_splits[package_name].add(split_name)
    package_overlaps = [
        {"package_name": package_name, "splits": ",".join(sorted(names))}
        for package_name, names in sorted(package_splits.items())
        if len(names) > 1
    ]
    pd.DataFrame(
        package_overlaps, columns=["package_name", "splits"]
    ).to_csv(output_dir / "package_split_warnings.csv", index=False)

    # Generate statistics for both modes and the active feature-engineering input.
    write_opcode_statistics(
        all_method_rows,
        output_dir / "opcode_statistics_all.csv",
        figures_dir / "all",
    )
    write_opcode_statistics(
        filtered_rows,
        output_dir / "opcode_statistics_filtered.csv",
        figures_dir / "filtered",
    )
    write_opcode_statistics(
        configured_rows,
        output_dir / "opcode_statistics.csv",
        figures_dir,
    )
    inputs = {name: compute_sha256(output_dir / name) for name in INPUT_FILES}
    (output_dir / "dataset_manifest.json").write_text(
        json.dumps({"run_id": uuid4().hex, "status": "complete", "inputs": inputs,
                    "split_strategy": "package_grouped_stratified_greedy", "random_state": RANDOM_STATE}, indent=2),
        encoding="utf-8",
    )
    return {
        "discovered_apks": len(records),
        "raw_method_records": len(method_rows),
        "clean_method_sequences": len(configured_rows),
        "removed_method_sequences": len(
            filtered_removed_rows if filter_short_methods else all_removed_rows
        ),
        "filter_short_methods": filter_short_methods,
        "min_opcode_length": min_opcode_length,
        "split_apk_counts": {name: len(items) for name, items in splits.items()},
        "report_path": output_dir / "extraction_report.csv",
        "raw_sequences_path": raw_path,
    }


if __name__ == "__main__":
    from pipeline import main as run_project

    run_project()
