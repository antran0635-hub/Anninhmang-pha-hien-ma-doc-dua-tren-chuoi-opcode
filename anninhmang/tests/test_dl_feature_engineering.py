from __future__ import annotations

import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from pipeline import run_project_pipeline
from src.dl_feature_pipeline import run_dl_feature_pipeline
from src.sequence_encoder import encode_methods, flatten_method_ids
from src.vocabulary_builder import (
    METHOD_SEPARATOR_TOKEN,
    PAD_TOKEN,
    UNK_TOKEN,
    build_vocabulary,
    validate_vocabulary,
)


def _write_input_data(
    input_dir: Path,
    examples_by_split: dict[str, list[tuple[str, list[list[str]]]]],
) -> None:
    input_dir.mkdir(parents=True, exist_ok=True)
    all_records: list[dict[str, str | list[str] | list[list[str]]]] = []
    split_rows: dict[str, list[dict[str, str]]] = {}
    sample_index = 0
    for split_name, examples in examples_by_split.items():
        split_rows[split_name] = []
        for label, methods in examples:
            sha256 = f"{sample_index:064x}"
            sample_index += 1
            all_records.append(
                {
                    "apk_name": f"{split_name}-{sample_index}.apk",
                    "apk_sha256": sha256,
                    "label": label,
                    "method_id": "Lfixture;->method()V",
                    "opcodes": methods[0],
                }
            )
            for method in methods[1:]:
                all_records.append(
                    {
                        "apk_name": f"{split_name}-{sample_index}.apk",
                        "apk_sha256": sha256,
                        "label": label,
                        "method_id": f"Lfixture;->method{len(split_rows[split_name])}()V",
                        "opcodes": method,
                    }
                )
            split_rows[split_name].append({"apk_sha256": sha256, "label": label})

    with (input_dir / "opcode_sequences.jsonl").open("w", encoding="utf-8") as jsonl_file:
        for record in all_records:
            jsonl_file.write(json.dumps(record) + "\n")
    for split_name, rows in split_rows.items():
        with (input_dir / f"{split_name}.csv").open(
            "w", encoding="utf-8", newline=""
        ) as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=["apk_sha256", "label"])
            writer.writeheader()
            writer.writerows(rows)


class _Instruction:
    def __init__(self, name: str) -> None:
        self.name = name

    def get_name(self) -> str:
        return self.name


class _Bytecode:
    def get_instructions(self) -> list[_Instruction]:
        return [
            _Instruction("const/4"),
            _Instruction("invoke-virtual"),
            _Instruction("return-void"),
        ]


class _Code:
    def get_bc(self) -> _Bytecode:
        return _Bytecode()


class _Method:
    def __init__(self, name: str) -> None:
        self.name = name

    def get_name(self) -> str:
        return self.name

    def get_descriptor(self) -> str:
        return "()V"

    def get_code(self) -> _Code:
        return _Code()


class _Class:
    def get_name(self) -> str:
        return "Lfixture;"

    def get_methods(self) -> list[_Method]:
        return [_Method("first"), _Method("second")]


class _Dex:
    def get_classes(self) -> list[_Class]:
        return [_Class()]


class DeepLearningFeatureTests(unittest.TestCase):
    def test_vocabulary_ids_are_unique_and_method_boundaries_are_explicit(self) -> None:
        vocabulary = build_vocabulary(
            [["const/4", "invoke-virtual"], ["return-void"]]
        )
        validate_vocabulary(vocabulary)
        token_to_id = vocabulary["token_to_id"]
        sequence = flatten_method_ids(
            [["const/4", "opcode-not-seen"], ["return-void"]],
            vocabulary,
        )
        self.assertEqual(sequence[2], token_to_id[METHOD_SEPARATOR_TOKEN])
        self.assertEqual(sequence[1], token_to_id[UNK_TOKEN])
        self.assertNotIn(token_to_id[PAD_TOKEN], sequence)
        self.assertEqual(len(set(token_to_id.values())), len(token_to_id))
        self.assertEqual(vocabulary["id_to_token"][sequence[0]], "const/4")

    def test_encoding_supports_padding_truncation_and_non_overlapping_windows(self) -> None:
        vocabulary = build_vocabulary([["a", "b", "c", "d", "e"]])
        padded, lengths, unknowns, was_truncated = encode_methods(
            [["a", "b"]], vocabulary, max_length=4
        )
        self.assertEqual(padded.shape, (1, 4))
        self.assertEqual(lengths, [2])
        self.assertEqual(unknowns, 0)
        self.assertFalse(was_truncated)
        self.assertEqual(int(padded[0, -1]), vocabulary["special_tokens"]["PAD"]["id"])

        sequence = [vocabulary["token_to_id"][token] for token in ["a", "b", "c", "d", "e"]]
        windows, window_lengths, _, truncated = encode_methods(
            [["a", "b", "c", "d", "e"]],
            vocabulary,
            max_length=2,
            windowing=True,
        )
        self.assertEqual(windows.shape, (3, 2))
        self.assertEqual(window_lengths, [2, 2, 1])
        self.assertFalse(truncated)
        self.assertEqual(windows.tolist(), [sequence[:2], sequence[2:4], sequence[4:] + [0]])

        head, _, _, head_truncated = encode_methods(
            [["a", "b", "c", "d"]], vocabulary, max_length=2, truncation="head"
        )
        tail, _, _, tail_truncated = encode_methods(
            [["a", "b", "c", "d"]], vocabulary, max_length=2, truncation="tail"
        )
        self.assertTrue(head_truncated)
        self.assertTrue(tail_truncated)
        self.assertEqual(head.tolist(), [sequence[:2]])
        self.assertEqual(
            tail.tolist(),
            [[vocabulary["token_to_id"]["c"], vocabulary["token_to_id"]["d"]]],
        )

    def test_dl_pipeline_builds_training_vocabulary_and_tracks_windows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "input"
            output_dir = root / "dl"
            _write_input_data(
                input_dir,
                {
                    "train": [
                        ("malware", [["train-malware", "const/4"], ["invoke-virtual"]]),
                        ("benign", [["train-benign", "return-void"], ["move-result-object"]]),
                    ],
                    "validation": [("malware", [["validation-only", "const/4"]])],
                    "test": [("benign", [["test-only", "return-void"]])],
                },
            )
            result = run_dl_feature_pipeline(
                input_dir=input_dir,
                output_dir=output_dir,
                figures_dir=root / "figures",
                max_length=2,
                windowing=True,
            )

            vocabulary = json.loads(
                (output_dir / "vocabulary.json").read_text(encoding="utf-8")
            )
            test_matrix = np.load(output_dir / "X_test_dl.npy", allow_pickle=False)
            test_labels = np.load(output_dir / "y_test_dl.npy", allow_pickle=False)
            self.assertNotIn("validation-only", vocabulary["token_to_id"])
            self.assertNotIn("test-only", vocabulary["token_to_id"])
            self.assertEqual(test_matrix.shape[0], len(test_labels))
            self.assertTrue(np.any(test_matrix == vocabulary["special_tokens"]["UNK"]["id"]))
            self.assertEqual(result["max_length"], 2)

            with (output_dir / "window_metadata.csv").open(
                "r", encoding="utf-8", newline=""
            ) as csv_file:
                metadata = list(csv.DictReader(csv_file))
            split_by_hash: dict[str, set[str]] = {}
            for row in metadata:
                split_by_hash.setdefault(row["apk_sha256"], set()).add(row["split"])
            self.assertTrue(all(len(splits) == 1 for splits in split_by_hash.values()))
            self.assertGreater(
                sum(int(row["window_count"]) for row in metadata if row["split"] == "train"),
                2,
            )
            self.assertTrue((root / "figures" / "dl_sequence_length_distribution.png").is_file())

    def test_integrated_pipeline_runs_extraction_ml_and_dl_without_real_apks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_dir = root / "raw"
            for label in ("malware", "benign"):
                label_dir = raw_dir / label
                label_dir.mkdir(parents=True)
                for sample_index in range(6):
                    with zipfile.ZipFile(
                        label_dir / f"{label}-{sample_index}.apk", "w"
                    ) as archive:
                        archive.writestr("classes.dex", b"fixture")
                        archive.writestr("label.txt", f"{label}-{sample_index}".encode("ascii"))

            result = run_project_pipeline(
                stage="all",
                raw_data_dir=raw_dir,
                output_dir=root / "output",
                processed_dir=root / "processed",
                reports_dir=root / "reports",
                parser=lambda _: (None, [_Dex()], None),
                n=1,
                k=2,
                max_sequence_length=3,
                windowing=True,
            )
            output_dir = root / "output"
            self.assertEqual(result["extract"]["discovered_apks"], 12)
            for path in (
                output_dir / "ml" / "X_train_ml.npz",
                output_dir / "dl" / "X_train_dl.npy",
                output_dir / "project_summary.json",
            ):
                self.assertTrue(path.is_file())
            summary = json.loads((output_dir / "project_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["split_apk_label_counts"], {"malware": 6, "benign": 6})
            self.assertEqual(summary["deep_learning_sequences"]["vocabulary_size"], 6)
            self.assertFalse((output_dir / "evaluation").exists())
            quality = json.loads(
                (root / "processed" / "data_quality_report.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertTrue(quality["sha256_overlap_free"])
            self.assertEqual(quality["ml_fit_splits"], ["train"])
            self.assertEqual(quality["dl_vocabulary_fit_splits"], ["train"])


if __name__ == "__main__":
    unittest.main()
