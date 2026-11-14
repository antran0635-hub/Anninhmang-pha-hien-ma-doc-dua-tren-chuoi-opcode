from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable

from config import OUTPUT_DATA_DIR, PROCESSED_DATA_DIR, RAW_DATA_DIR, REPORTS_DIR
from main import run_pipeline as run_extraction_pipeline
from src.dl_feature_pipeline import run_dl_feature_pipeline
from src.ml_feature_pipeline import run_feature_pipeline
from src.model_evaluation import DEFAULT_MODELS, run_model_stability_evaluation
from src.tfidf_processor import parse_document_frequency


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def write_project_summary(
    output_dir: Path,
    processed_dir: Path | None = None,
    include_ml: bool = True,
    include_dl: bool = True,
    include_evaluation: bool = True,
) -> Path:
    """Gộp các số liệu đã có thành báo cáo; không tự sinh kết quả khi thiếu dữ liệu."""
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
    if include_ml and ml_rows:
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
    if include_dl and dl_rows and vocab_path.exists():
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

    evaluation_path = output_dir / "evaluation" / "final_test_metrics.json"
    if include_evaluation and evaluation_path.exists():
        summary["model_evaluation"] = json.loads(
            evaluation_path.read_text(encoding="utf-8")
        )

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
    models: tuple[str, ...] = DEFAULT_MODELS,
    cv_splits: int = 5,
    cv_repeats: int = 3,
) -> dict[str, Any]:
    """Chạy riêng từng giai đoạn hoặc lần lượt trích xuất, ML và DL."""
    if stage not in {"extract", "ml", "dl", "evaluate", "all"}:
        raise ValueError("stage phải là extract, ml, dl, evaluate hoặc all")

    result: dict[str, Any] = {}
    stages = ("extract", "ml", "dl", "evaluate") if stage == "all" else (stage,)
    for current_stage in stages:
        if current_stage == "extract":
            result[current_stage] = run_extraction_pipeline(
                raw_data_dir=raw_data_dir,
                output_dir=output_dir,
                processed_dir=processed_dir,
                reports_dir=reports_dir,
                metadata_csv=metadata_csv,
                parser=parser,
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
        else:
            result[current_stage] = run_model_stability_evaluation(
                output_dir=output_dir,
                evaluation_dir=output_dir / "evaluation",
                models=models,
                cv_splits=cv_splits,
                cv_repeats=cv_repeats,
            )
    result["summary_path"] = write_project_summary(
        output_dir,
        processed_dir,
        include_ml=stage in {"ml", "all"},
        include_dl=stage in {"dl", "all"},
        include_evaluation=stage in {"evaluate", "all"},
    )
    return result


def _parse_args() -> argparse.Namespace:
    """Tham số CLI dùng chung cho chạy riêng hoặc chạy toàn bộ pipeline."""
    parser = argparse.ArgumentParser(description="Opcode malware data preparation pipeline")
    parser.add_argument(
        "--stage",
        choices=("extract", "ml", "dl", "evaluate", "all"),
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
        "--models",
        nargs="+",
        choices=("random_forest", "svm", "xgboost"),
        default=list(DEFAULT_MODELS),
    )
    parser.add_argument("--cv-splits", type=int, default=5)
    parser.add_argument("--cv-repeats", type=int, default=3)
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
        models=tuple(arguments.models),
        cv_splits=arguments.cv_splits,
        cv_repeats=arguments.cv_repeats,
    )
    print(json.dumps({key: str(value) for key, value in result.items()}, indent=2))


if __name__ == "__main__":
    main()
