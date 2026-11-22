from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from main import run_pipeline
from pipeline import _write_data_quality_report, write_project_summary
from src.artifact_provenance import validate_artifacts
from src.dataset_splitter import split_apks
from src.dl_feature_pipeline import run_dl_feature_pipeline
from src.ml_feature_pipeline import run_feature_pipeline
from src.sequence_encoder import encode_methods
from test_dl_feature_engineering import _write_input_data


class RegressionTests(unittest.TestCase):
    def test_dl_auto_length_uses_training_and_rejects_invalid_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_input_data(root, {
                "train": [("benign", [["move"]]), ("malware", [["invoke-static", "return-void"]])],
                "validation": [("malware", [["unseen"] * 100])], "test": [],
            })
            result = run_dl_feature_pipeline(root, root / "dl", root / "figures")
            self.assertEqual(result["max_length"], 2)
            np.testing.assert_array_equal(np.load(root / "dl" / "X_validation_dl.npy"), [[1, 1]])
            for invalid in ('[]\n', '{broken}\n', '{"apk_sha256":"bad","label":"benign","opcodes":["move"]}\n'):
                with self.subTest(invalid=invalid):
                    (root / "opcode_sequences.jsonl").write_text(invalid, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        run_dl_feature_pipeline(root, root / "dl", root / "figures")
                    self.assertFalse((root / "dl" / "artifact_manifest.json").exists())

    def test_config_alone_cannot_pass_quality_checks(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "ml").mkdir()
            (root / "ml" / "feature_config.json").write_text(json.dumps({
                "fit_on": ["train"], "transform_only": ["validation", "test"],
            }), encoding="utf-8")
            report = _write_data_quality_report(root, root / "processed")
            self.assertFalse(report["leakage_check_passed"])
            self.assertEqual(report["artifact_checks"]["ml"]["status"], "failed")

    def test_artifacts_detect_modified_missing_and_stale_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_input_data(root, {
                "train": [("benign", [["move", "return-void"]]), ("malware", [["invoke-static"]])],
                "validation": [], "test": [],
            })
            run_feature_pipeline(root, root / "ml", n=1, k=2)
            run_dl_feature_pipeline(root, root / "dl", root / "figures", max_length=3)
            report = _write_data_quality_report(root, root / "processed")
            self.assertTrue(report["leakage_check_passed"])

            labels_path = root / "ml" / "y_train_ml.npy"
            original = labels_path.read_bytes()
            np.save(labels_path, np.array([1, 1], dtype=np.int8))
            self.assertEqual(validate_artifacts(root, "ml")["status"], "failed")
            labels_path.write_bytes(original)
            self.assertEqual(validate_artifacts(root, "ml")["status"], "passed")
            labels_path.unlink()
            self.assertEqual(validate_artifacts(root, "ml")["status"], "failed")
            labels_path.write_bytes(original)

            # Even a change preserving the parsed records invalidates their exact provenance.
            with (root / "opcode_sequences.jsonl").open("a", encoding="utf-8") as file:
                file.write("\n")
            report = _write_data_quality_report(root, root / "processed")
            self.assertFalse(report["leakage_check_passed"])
            self.assertEqual(report["artifact_checks"]["dl"]["status"], "failed")
            summary = json.loads(write_project_summary(root, root / "processed").read_text(encoding="utf-8"))
            self.assertNotIn("machine_learning_features", summary)
            self.assertNotIn("deep_learning_sequences", summary)

    def test_reextraction_invalidates_previous_features(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_input_data(root, {
                "train": [("benign", [["move"]]), ("malware", [["invoke-static"]])],
                "validation": [], "test": [],
            })
            run_feature_pipeline(root, root / "ml", n=1, k=2)
            run_pipeline(root / "raw", root, root / "processed", root / "reports")
            report = _write_data_quality_report(root, root / "processed")
            self.assertFalse(report["leakage_check_passed"])
            self.assertEqual(report["artifact_checks"]["ml"]["status"], "failed")

    def test_package_groups_are_atomic_with_mixed_labels_and_zero_ratio(self) -> None:
        rows = [
            {"apk_sha256": f"{index:064x}", "label": "benign" if index % 2 else "malware",
             "package_name": f"com.example.app{index // 3}" if index < 24 else ""}
            for index in range(30)
        ]
        first = split_apks(rows, random_state=17, ratios=(0.8, 0.2, 0.0))
        self.assertEqual(first, split_apks(list(reversed(rows)), random_state=17, ratios=(0.8, 0.2, 0.0)))
        self.assertEqual(first["test"], [])
        locations: dict[str, set[str]] = {}
        for name, records in first.items():
            for row in records:
                if row["package_name"]:
                    locations.setdefault(row["package_name"], set()).add(name)
        self.assertTrue(all(len(names) == 1 for names in locations.values()))
        hashes = [row["apk_sha256"] for records in first.values() for row in records]
        self.assertEqual(len(hashes), len(set(hashes)))
        self.assertEqual(len(hashes), len(rows))
        self.assertTrue(first["train"] and first["validation"])

    def test_external_manifests_with_package_overlap_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_input_data(root, {
                "train": [("benign", [["move"]]), ("malware", [["invoke-static"]])],
                "validation": [("benign", [["move"]])], "test": [],
            })
            for split in ("train", "validation"):
                path = root / f"{split}.csv"
                with path.open(encoding="utf-8", newline="") as file:
                    rows = list(csv.DictReader(file))
                with path.open("w", encoding="utf-8", newline="") as file:
                    writer = csv.DictWriter(file, fieldnames=["apk_sha256", "label", "package_name"])
                    writer.writeheader()
                    writer.writerows({**row, "package_name": "com.shared"} for row in rows)
            with self.assertRaisesRegex(ValueError, "Package"):
                run_feature_pipeline(root, root / "ml", n=1)
            with self.assertRaisesRegex(ValueError, "Package"):
                run_dl_feature_pipeline(root, root / "dl", root / "figures")

    def test_disk_dl_matches_encoder_for_interleaved_apks_and_empty_split(self) -> None:
        examples = {
            "train": [("benign", [["move", "return-void"], ["move"]]),
                      ("malware", [["invoke-static"] * 7, ["return-void"]])],
            "validation": [("malware", [["unseen"] * 5, ["move"]])], "test": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _write_input_data(root, examples)
            path = root / "opcode_sequences.jsonl"
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            # Interleave APKs while preserving method order inside each APK.
            records = records[::2] + records[1::2]
            path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
            for windowing, truncation in ((False, "head"), (False, "tail"), (True, "head")):
                with self.subTest(windowing=windowing, truncation=truncation):
                    output = root / "dl"
                    run_dl_feature_pipeline(root, output, root / "figures", max_length=3,
                                            windowing=windowing, truncation=truncation)
                    vocab = json.loads((output / "vocabulary.json").read_text(encoding="utf-8"))
                    for name in examples:
                        with (root / f"{name}.csv").open(encoding="utf-8", newline="") as file:
                            manifest = list(csv.DictReader(file))
                        expected, expected_labels = [], []
                        for apk in manifest:
                            methods = [row["opcodes"] for row in records if row["apk_sha256"] == apk["apk_sha256"]]
                            windows, _, _, _ = encode_methods(methods, vocab, 3, windowing, truncation)
                            expected.extend(windows)
                            expected_labels.extend([0 if apk["label"] == "benign" else 1] * len(windows))
                        expected_matrix = np.asarray(expected, dtype=np.int32).reshape(-1, 3)
                        np.testing.assert_array_equal(np.load(output / f"X_{name}_dl.npy"), expected_matrix)
                        np.testing.assert_array_equal(np.load(output / f"y_{name}_dl.npy"), expected_labels)
                    self.assertEqual(validate_artifacts(root, "dl")["status"], "passed")

    def test_filter_figures_are_preserved_separately(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_pipeline(root / "raw", root / "output", root / "processed", root / "reports")
            for mode in ("", "all", "filtered"):
                for filename in ("opcode_frequency.png", "method_length_distribution.png"):
                    self.assertTrue((root / "reports" / "figures" / mode / filename).is_file())


if __name__ == "__main__":
    unittest.main()
