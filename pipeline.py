from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable

from config import (
    FILTER_SHORT_METHODS,
    MIN_OPCODE_LENGTH,
    OUTPUT_DATA_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
)
from main import run_pipeline as run_extraction_pipeline
from src.artifact_provenance import input_fingerprints, validate_artifacts
from src.dl_feature_pipeline import run_dl_feature_pipeline
from src.ml_feature_pipeline import (
    _iter_method_records,
    _load_and_validate_splits,
    run_feature_pipeline,
)
from src.tfidf_processor import parse_document_frequency


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def _write_data_quality_report(output_dir: Path, processed_dir: Path) -> dict[str, Any]:
    split_hashes: dict[str, set[str]] = {}
    split_label_counts: dict[str, dict[str, int]] = {}
    package_locations: dict[str, set[str]] = {}
    for split_name in ("train", "validation", "test"):
        rows = _read_csv(output_dir / f"{split_name}.csv")
        split_hashes[split_name] = {
            row.get("apk_sha256", "").strip().lower()
            for row in rows
            if row.get("apk_sha256", "").strip()
        }
        counts = {
            label: sum(row.get("label", "").lower() == label for row in rows)
            for label in ("benign", "malware")
        }
        split_label_counts[split_name] = {
            **counts,
            "total": len(rows),
            "malware_to_benign_ratio": (
                counts["malware"] / counts["benign"] if counts["benign"] else None
            ),
        }
        for row in rows:
            package_name = row.get("package_name", "").strip()
            if package_name:
                package_locations.setdefault(package_name, set()).add(split_name)

    overlaps = {
        f"{left}:{right}": sorted(split_hashes[left] & split_hashes[right])
        for index, left in enumerate(("train", "validation", "test"))
        for right in ("train", "validation", "test")[index + 1 :]
    }
    extraction_rows = _read_csv(output_dir / "extraction_report.csv")
    labels_by_hash: dict[str, set[str]] = {}
    for row in extraction_rows:
        sha256 = row.get("apk_sha256", "").strip().lower()
        label = row.get("label", "").strip().lower()
        if sha256 and label:
            labels_by_hash.setdefault(sha256, set()).add(label)
    conflicting_label_hashes = sorted(
        sha256 for sha256, labels in labels_by_hash.items() if len(labels) > 1
    )
    raw_method_rows = 0
    method_errors = 0
    raw_path = output_dir / "opcode_sequences_raw.jsonl"
    if raw_path.exists():
        with raw_path.open("r", encoding="utf-8") as jsonl_file:
            for line in jsonl_file:
                if line.strip():
                    raw_method_rows += 1
                    method_errors += int(
                        json.loads(line).get("extraction_status") == "method_error"
                    )

    artifact_checks = {branch: validate_artifacts(output_dir, branch) for branch in ("ml", "dl")}
    input_issues = []
    try:
        input_fingerprints(output_dir)
        apk_metadata: dict[str, dict[str, Any]] = {}
        for row in _iter_method_records(output_dir / "opcode_sequences.jsonl"):
            sha, label = row["apk_sha256"], row["label"]
            if sha in apk_metadata and apk_metadata[sha]["label"] != label:
                raise ValueError(f"Conflicting JSONL labels for {sha}")
            apk_metadata[sha] = {"label": label}
        _load_and_validate_splits(output_dir, apk_metadata)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        input_issues.append(f"Invalid or incomplete dataset: {error}")

    def read_config(branch: str, filename: str) -> dict[str, Any]:
        path = output_dir / branch / filename
        if not path.exists():
            return {}
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise ValueError("Config must be a JSON object")
            return config
        except (OSError, ValueError) as error:
            input_issues.append(f"Invalid {branch} config: {error}")
            return {}

    ml_config = read_config("ml", "feature_config.json")
    dl_config = read_config("dl", "sequence_config.json")
    ml_fit_splits = ml_config.get("fit_on", [])
    ml_transform_only_splits = ml_config.get("transform_only", [])
    dl_fit_splits = dl_config.get("vocabulary_fit_on", [])
    package_overlap_rows = [
        {"package_name": package, "splits": sorted(splits)}
        for package, splits in sorted(package_locations.items())
        if len(splits) > 1
    ]
    leakage_issues = [*input_issues, *(issue for check in artifact_checks.values() for issue in check["issues"])]
    if any(overlaps.values()):
        leakage_issues.append("SHA-256 appears in multiple data splits")
    if conflicting_label_hashes:
        leakage_issues.append("Conflicting labels exist for a shared SHA-256")
    if package_overlap_rows:
        leakage_issues.append("Package name appears in multiple data splits")
    if ml_config and ml_fit_splits != ["train"]:
        leakage_issues.append("ML feature fitting is not declared Training-only")
    if ml_config and ml_transform_only_splits != ["validation", "test"]:
        leakage_issues.append("ML Validation/Testing transforms are not declared")
    if dl_config and dl_fit_splits != ["train"]:
        leakage_issues.append("DL vocabulary is not declared Training-only")
    any_features = any(check["status"] != "not_run" for check in artifact_checks.values())
    check_status = "failed" if leakage_issues else "passed" if any_features else "not_run_no_feature_outputs"
    report = {
        "apk_count": len(extraction_rows),
        "apk_status_counts": {
            status: sum(row.get("status") == status for row in extraction_rows)
            for status in sorted({row.get("status", "") for row in extraction_rows})
        },
        "duplicate_apk_count": sum(
            row.get("status") == "duplicate_sha256" for row in extraction_rows
        ),
        "missing_dex_apk_count": sum(
            row.get("status") == "no_dex" for row in extraction_rows
        ),
        "failed_apk_count": sum(
            row.get("status")
            not in {"success", "partial", "duplicate_sha256", "label_conflict"}
            for row in extraction_rows
        ),
        "raw_method_record_count": raw_method_rows,
        "method_error_count": method_errors,
        "split_label_counts": split_label_counts,
        "sha256_overlap_by_split_pair": overlaps,
        "sha256_overlap_free": not any(overlaps.values()),
        "conflicting_label_hash_count": len(conflicting_label_hashes),
        "conflicting_label_hashes": conflicting_label_hashes,
        "package_names_in_multiple_splits": package_overlap_rows,
        "ml_fit_splits": ml_fit_splits,
        "ml_transform_only_splits": ml_transform_only_splits,
        "dl_vocabulary_fit_splits": dl_fit_splits,
        "leakage_issues": leakage_issues,
        "artifact_checks": artifact_checks,
        "leakage_check_passed": None if check_status == "not_run_no_feature_outputs" else check_status == "passed",
        "leakage_check_status": check_status,
        "discovered_apk_file_count": len(extraction_rows),
        "note": (
            "Fixtures used by unit tests are temporary and are not project experiment data."
        ),
    }
    processed_dir.mkdir(parents=True, exist_ok=True)
    with (processed_dir / "data_quality_report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
    return report


def write_project_summary(
    output_dir: Path,
    processed_dir: Path | None = None,
    include_ml: bool = True,
    include_dl: bool = True,
) -> Path:
    """Gộp các số liệu đã có thành báo cáo; không tự sinh kết quả khi thiếu dữ liệu."""
    quality = _write_data_quality_report(
        output_dir, processed_dir or output_dir.parent / "processed"
    )
    summary: dict[str, Any] = {}
    extraction_rows = _read_csv(output_dir / "extraction_report.csv")
    if (output_dir / "extraction_report.csv").exists():
        statuses = [row.get("status", "") for row in extraction_rows]
        summary["extraction"] = {
            "apk_count": len(extraction_rows),
            "success_or_partial_count": sum(status in {"success", "partial"} for status in statuses),
            "failed_count": sum(
                status not in {"success", "partial", "duplicate_sha256", "label_conflict"}
                for status in statuses
            ),
            "duplicate_count": statuses.count("duplicate_sha256"),
            "label_conflict_count": statuses.count("label_conflict"),
        }
    cleaning_path = (processed_dir or output_dir.parent / "processed") / "cleaning_report.csv"
    cleaning_rows = _read_csv(cleaning_path)
    if cleaning_path.exists():
        summary["removed_method_record_count"] = len(cleaning_rows)

    label_counts = {"malware": 0, "benign": 0}
    for split_name in ("train", "validation", "test"):
        for row in _read_csv(output_dir / f"{split_name}.csv"):
            label = row.get("label", "").lower()
            if label in label_counts:
                label_counts[label] += 1
    if sum(label_counts.values()):
        summary["split_apk_label_counts"] = label_counts

    opcode_rows = _read_csv(output_dir / "opcode_statistics.csv")
    if opcode_rows:
        summary["top_opcodes"] = [
            {"opcode": row["opcode"], "frequency": int(row["frequency"])}
            for row in sorted(
                (row for row in opcode_rows if row.get("metric") == "opcode"),
                key=lambda row: int(row.get("frequency", 0)),
                reverse=True,
            )[:10]
        ]
        summary_row = next(
            (row for row in opcode_rows if row.get("metric") == "summary"), None
        )
        if summary_row:
            summary["opcode_sequence_lengths"] = {
                "minimum": int(float(summary_row.get("method_length_min") or 0)),
                "mean": float(summary_row.get("method_length_mean") or 0),
                "maximum": int(float(summary_row.get("method_length_max") or 0)),
            }

    ml_rows = _read_csv(output_dir / "ml" / "feature_statistics.csv")
    if include_ml and ml_rows and quality["artifact_checks"]["ml"]["status"] == "passed":
        summary["machine_learning_features"] = [
            {
                "split": row["split"],
                "ngram_occurrences": int(float(row.get("ngram_occurrences") or 0)),
                "features_before_selection": int(float(row.get("features_before_selection") or 0)),
                "features_after_selection": int(float(row.get("features_after_selection") or 0)),
            }
            for row in ml_rows
            if row.get("record_type") == "split_summary"
        ]

    dl_rows = _read_csv(output_dir / "dl" / "sequence_statistics.csv")
    vocab_path = output_dir / "dl" / "vocabulary.json"
    if include_dl and dl_rows and vocab_path.exists() and quality["artifact_checks"]["dl"]["status"] == "passed":
        vocabulary = json.loads(vocab_path.read_text(encoding="utf-8"))
        summary["deep_learning_sequences"] = {
            "vocabulary_size": vocabulary["vocabulary_size"],
            "by_split": [
                {
                    "split": row["split"],
                    "apk_count": int(float(row.get("apk_count") or 0)),
                    "sample_count": int(float(row.get("sample_count") or 0)),
                    "pad_ratio": float(row.get("pad_ratio") or 0),
                    "unk_ratio_non_pad": float(row.get("unk_ratio_non_pad") or 0),
                    "truncated_apk_ratio": float(row.get("truncated_apk_ratio") or 0),
                }
                for row in dl_rows
            ],
        }

    summary["data_quality"] = quality
    summary_path = output_dir / "project_summary.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as json_file:
        json.dump(summary, json_file, ensure_ascii=False, indent=2)
    return summary_path


def run_project_pipeline(
    stage: str = "all",
    raw_data_dir: Path = RAW_DATA_DIR,
    output_dir: Path = OUTPUT_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    reports_dir: Path = REPORTS_DIR,
    metadata_csv: Path | None = None,
    parser: Callable[[Path], Any] | None = None,
    n: int = 2,
    min_df: int | float = 1,
    max_df: int | float = 1.0,
    max_features: int | None = None,
    k: int = 1000,
    max_sequence_length: int | None = None,
    length_percentile: float = 95.0,
    windowing: bool = False,
    truncation: str = "head",
    filter_short_methods: bool | None = None,
    min_opcode_length: int | None = None,
) -> dict[str, Any]:
    """Run extraction and ML/DL feature engineering; no classifier training."""
    if stage not in {"extract", "ml", "dl", "all"}:
        raise ValueError("stage phải là extract, ml, dl hoặc all")

    result: dict[str, Any] = {}
    stages = ("extract", "ml", "dl") if stage == "all" else (stage,)
    for current_stage in stages:
        if current_stage == "extract":
            result[current_stage] = run_extraction_pipeline(
                raw_data_dir=raw_data_dir,
                output_dir=output_dir,
                processed_dir=processed_dir,
                reports_dir=reports_dir,
                metadata_csv=metadata_csv,
                parser=parser,
                filter_short_methods=(
                    FILTER_SHORT_METHODS
                    if filter_short_methods is None
                    else filter_short_methods
                ),
                min_opcode_length=(
                    MIN_OPCODE_LENGTH
                    if min_opcode_length is None
                    else min_opcode_length
                ),
            )
        elif current_stage == "ml":
            result[current_stage] = run_feature_pipeline(
                input_dir=output_dir,
                output_dir=output_dir / "ml",
                n=n,
                min_df=min_df,
                max_df=max_df,
                max_features=max_features,
                k=k,
            )
        elif current_stage == "dl":
            result[current_stage] = run_dl_feature_pipeline(
                input_dir=output_dir,
                output_dir=output_dir / "dl",
                figures_dir=reports_dir / "figures",
                max_length=max_sequence_length,
                length_percentile=length_percentile,
                windowing=windowing,
                truncation=truncation,
            )
    result["summary_path"] = write_project_summary(
        output_dir,
        processed_dir,
        include_ml=stage in {"ml", "all"},
        include_dl=stage in {"dl", "all"},
    )
    return result


def _parse_args() -> argparse.Namespace:
    """Tham số CLI dùng chung cho chạy riêng hoặc chạy toàn bộ pipeline."""
    parser = argparse.ArgumentParser(description="Opcode malware data preparation pipeline")
    parser.add_argument(
        "--stage",
        choices=("extract", "ml", "dl", "all"),
        default="extract",
    )
    parser.add_argument("--raw-data-dir", type=Path, default=RAW_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DATA_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DATA_DIR)
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR)
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--n", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--min-df", type=parse_document_frequency, default=1)
    parser.add_argument("--max-df", type=parse_document_frequency, default=1.0)
    parser.add_argument("--max-features", type=int, default=None)
    parser.add_argument("--k", type=int, default=1000)
    parser.add_argument("--max-sequence-length", type=int, default=None)
    parser.add_argument("--length-percentile", type=float, default=95.0)
    parser.add_argument("--windowing", action="store_true")
    parser.add_argument("--truncation", choices=("head", "tail"), default="head")
    parser.add_argument(
        "--filter-short-methods",
        action="store_true",
        default=None,
        help="Chỉ giữ method có ít nhất min-opcode-length Opcode",
    )
    parser.add_argument(
        "--keep-all-methods",
        action="store_false",
        dest="filter_short_methods",
        help="Giữ mọi method không rỗng (ghi đè cấu hình)",
    )
    parser.set_defaults(filter_short_methods=None)
    parser.add_argument("--min-opcode-length", type=int, default=MIN_OPCODE_LENGTH)
    return parser.parse_args()


def main() -> None:
    arguments = _parse_args()
    result = run_project_pipeline(
        stage=arguments.stage,
        raw_data_dir=arguments.raw_data_dir,
        output_dir=arguments.output_dir,
        processed_dir=arguments.processed_dir,
        reports_dir=arguments.reports_dir,
        metadata_csv=arguments.metadata_csv,
        n=arguments.n,
        min_df=arguments.min_df,
        max_df=arguments.max_df,
        max_features=arguments.max_features,
        k=arguments.k,
        max_sequence_length=arguments.max_sequence_length,
        length_percentile=arguments.length_percentile,
        windowing=arguments.windowing,
        truncation=arguments.truncation,
        filter_short_methods=arguments.filter_short_methods,
        min_opcode_length=arguments.min_opcode_length,
    )
    print(json.dumps({key: str(value) for key, value in result.items()}, indent=2))


if __name__ == "__main__":
    main()
