from __future__ import annotations

import csv
import json
import sqlite3
import tempfile
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Any, Iterator

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import OUTPUT_DATA_DIR, REPORTS_DIR
from src.artifact_provenance import MANIFEST, complete_artifacts, input_fingerprints
from src.ml_feature_pipeline import SPLIT_FILENAMES, _iter_method_records, _load_and_validate_splits
from src.vocabulary_builder import build_vocabulary, validate_vocabulary

SPLIT_NAMES = tuple(SPLIT_FILENAMES)
METADATA_COLUMNS = (
    "split", "apk_sha256", "apk_name", "label", "window_index", "window_count",
    "sequence_length_before", "sequence_length_after", "was_truncated",
)


def _index_methods(connection: sqlite3.Connection, path: Path) -> dict[str, dict[str, Any]]:
    """Spool method payloads to disk; keep only APK metadata and lengths in RAM."""
    connection.execute("CREATE TABLE methods (sha TEXT, ordinal INTEGER PRIMARY KEY, opcodes TEXT)")
    records: dict[str, dict[str, Any]] = {}
    for ordinal, record in enumerate(_iter_method_records(path)):
        sha, label = record["apk_sha256"], record["label"]
        apk = records.setdefault(sha, {
            "label": label, "apk_name": str(record.get("apk_name", "")),
            "length": 0, "method_count": 0,
        })
        if apk["label"] != label:
            raise ValueError(f"Conflicting labels for SHA-256 {sha}")
        apk["length"] += len(record["opcodes"]) + int(apk["method_count"] > 0)
        apk["method_count"] += 1
        connection.execute("INSERT INTO methods VALUES (?, ?, ?)",
                           (sha, ordinal, json.dumps(record["opcodes"])))
    connection.execute("CREATE INDEX method_apk ON methods (sha, ordinal)")
    connection.commit()
    return records


def _methods(connection: sqlite3.Connection, sha: str) -> Iterator[list[str]]:
    with closing(connection.execute("SELECT opcodes FROM methods WHERE sha=? ORDER BY ordinal", (sha,))) as cursor:
        for (payload,) in cursor:
            yield json.loads(payload)


def _token_ids(connection: sqlite3.Connection, sha: str, vocabulary: dict[str, Any]) -> Iterator[int]:
    token_to_id = vocabulary["token_to_id"]
    with closing(_methods(connection, sha)) as methods:
        for index, method in enumerate(methods):
            if index:
                yield token_to_id["<METHOD_SEP>"]
            for opcode in method:
                if opcode in {"<PAD>", "<UNK>", "<METHOD_SEP>"}:
                    raise ValueError("Opcode collides with a reserved token")
                yield token_to_id.get(opcode, token_to_id["<UNK>"])


def run_dl_feature_pipeline(
    input_dir: Path = OUTPUT_DATA_DIR,
    output_dir: Path = OUTPUT_DATA_DIR / "dl",
    figures_dir: Path = REPORTS_DIR / "figures",
    max_length: int | None = None,
    length_percentile: float = 95.0,
    windowing: bool = False,
    truncation: str = "head",
) -> dict[str, Any]:
    """Fit on Training, then write one window at a time to disk-backed NumPy arrays."""
    if not 0 < length_percentile <= 100:
        raise ValueError("length_percentile must be in (0, 100]")
    if max_length is not None and (not isinstance(max_length, int) or max_length < 1):
        raise ValueError("max_length must be a positive integer")
    if truncation not in {"head", "tail"}:
        raise ValueError("truncation must be 'head' or 'tail'")

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / MANIFEST).unlink(missing_ok=True)
    inputs = input_fingerprints(input_dir)
    with tempfile.TemporaryDirectory(prefix="opcode-dl-") as temporary:
        with closing(sqlite3.connect(str(Path(temporary) / "methods.sqlite"))) as connection:
            apk_records = _index_methods(connection, input_dir / "opcode_sequences.jsonl")
            splits = _load_and_validate_splits(input_dir, apk_records)
            if not splits["train"]:
                raise ValueError("Training contains no APKs")
            vocabulary = build_vocabulary(
                method for row in splits["train"] for method in _methods(connection, row["apk_sha256"])
            )
            validate_vocabulary(vocabulary)
            all_lengths = {
                name: [apk_records[row["apk_sha256"]]["length"] for row in rows]
                for name, rows in splits.items()
            }
            limit = max_length if max_length is not None else max(
                1, int(np.percentile(all_lengths["train"], length_percentile, method="higher"))
            )
            shapes: dict[str, tuple[int, int]] = {}
            statistics: list[dict[str, Any]] = []
            with (output_dir / "window_metadata.csv").open("w", encoding="utf-8", newline="") as metadata_file:
                writer = csv.DictWriter(metadata_file, fieldnames=METADATA_COLUMNS)
                writer.writeheader()
                for name, rows in splits.items():
                    lengths = all_lengths[name]
                    samples = sum((length + limit - 1) // limit if windowing else 1 for length in lengths)
                    shapes[name] = (samples, limit)
                    x_path, y_path = output_dir / f"X_{name}_dl.npy", output_dir / f"y_{name}_dl.npy"
                    if not samples:
                        # Empty arrays cannot be memory mapped on all platforms.
                        np.save(x_path, np.empty((0, limit), dtype=np.int32), allow_pickle=False)
                        np.save(y_path, np.empty(0, dtype=np.int8), allow_pickle=False)
                        matrix = labels = None
                    else:
                        matrix = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.int32, shape=(samples, limit))
                        labels = np.lib.format.open_memmap(y_path, mode="w+", dtype=np.int8, shape=(samples,))
                    sample_index = pad_count = unk_count = valid_total = truncated_apks = 0
                    unknown_opcodes: set[str] = set()
                    try:
                        for row in rows:
                            sha = row["apk_sha256"]
                            apk = apk_records[sha]
                            length = apk["length"]
                            count = (length + limit - 1) // limit if windowing else 1
                            truncated = not windowing and length > limit
                            truncated_apks += int(truncated)
                            if name != "train":
                                for method in _methods(connection, sha):
                                    unknown_opcodes.update(token for token in method if token not in vocabulary["token_to_id"])
                            with closing(_token_ids(connection, sha, vocabulary)) as token_stream:
                                ids = token_stream
                                if truncated and truncation == "tail":
                                    ids = islice(ids, length - limit, None)
                                for window_index in range(count):
                                    window = np.fromiter(islice(ids, limit), dtype=np.int32)
                                    valid = len(window)
                                    matrix[sample_index] = 0
                                    matrix[sample_index, :valid] = window
                                    labels[sample_index] = 0 if row["label"] == "benign" else 1
                                    pad_count += limit - valid
                                    unk_count += int(np.count_nonzero(window == 1))
                                    valid_total += valid
                                    writer.writerow(dict(zip(METADATA_COLUMNS, (
                                        name, sha, apk["apk_name"], row["label"], window_index, count,
                                        length, valid, truncated,
                                    ))))
                                    sample_index += 1
                        if sample_index != samples:
                            raise RuntimeError("Encoded sample count does not match allocated rows")
                    finally:
                        if matrix is not None:
                            matrix.flush()
                            labels.flush()
                            # Release file handles before hashing/reading outputs on Windows.
                            del matrix, labels
                    size = samples * limit
                    statistics.append({
                        "split": name, "apk_count": len(rows), "sample_count": samples,
                        "windowing_enabled": windowing, "window_count": samples,
                        "sequence_length_limit": limit,
                        "mean_length_before": float(np.mean(lengths)) if lengths else 0.0,
                        "median_length_before": float(np.median(lengths)) if lengths else 0.0,
                        "p95_length_before": float(np.percentile(lengths, 95, method="higher")) if lengths else 0.0,
                        "max_length_before": max(lengths, default=0),
                        "mean_length_after": valid_total / samples if samples else 0.0,
                        "truncated_apk_count": truncated_apks,
                        "truncated_apk_ratio": truncated_apks / len(rows) if rows else 0.0,
                        "pad_token_count": pad_count, "pad_ratio": pad_count / size if size else 0.0,
                        "unk_token_count": unk_count, "unk_ratio_non_pad": unk_count / valid_total if valid_total else 0.0,
                        "vocabulary_size": vocabulary["vocabulary_size"],
                        "unique_unknown_opcode_count": len(unknown_opcodes),
                    })

    (output_dir / "vocabulary.json").write_text(json.dumps(vocabulary, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(statistics).to_csv(output_dir / "sequence_statistics.csv", index=False)
    config = {
        "max_length": limit, "max_length_source": "user_config" if max_length is not None else "training_percentile",
        "length_percentile": length_percentile if max_length is None else None,
        "padding": "post", "truncation": truncation, "windowing": windowing, "window_overlap": 0,
        "window_sample_unit": "APK window; split assigned before windowing",
        "method_boundary_token": "<METHOD_SEP>", "label_mapping": {"benign": 0, "malware": 1},
        "vocabulary_fit_on": ["train"], "vocabulary_size": vocabulary["vocabulary_size"],
        "storage": "disk_index_and_numpy_memmap",
    }
    (output_dir / "sequence_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(10, 6))
    for name, lengths in all_lengths.items():
        if lengths:
            axis.hist(lengths, bins=min(30, max(1, len(set(lengths)))), alpha=0.5, label=name)
    axis.set_title("Opcode sequence length by APK")
    axis.set_xlabel("Tokens including method separators")
    axis.set_ylabel("APKs")
    axis.legend()
    figure.tight_layout()
    figure.savefig(figures_dir / "dl_sequence_length_distribution.png")
    plt.close(figure)
    complete_artifacts(input_dir, output_dir, "dl", inputs)
    return {"output_dir": output_dir, "vocabulary_size": vocabulary["vocabulary_size"], "max_length": limit, "split_shapes": shapes}
