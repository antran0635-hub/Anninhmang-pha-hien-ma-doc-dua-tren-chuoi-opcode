from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.ml_feature_pipeline import run_feature_pipeline
from src.model_evaluation import _choose_threshold, run_model_stability_evaluation


class ModelStabilityTests(unittest.TestCase):
    def test_validation_threshold_maximizes_f1(self) -> None:
        threshold, metrics = _choose_threshold(
            np.asarray([0, 0, 1, 1]),
            np.asarray([0.1, 0.4, 0.35, 0.8]),
        )

        self.assertAlmostEqual(threshold, 0.35)
        self.assertAlmostEqual(metrics["f1"], 0.8)

    def test_cv_refits_features_and_test_report_uses_validation_selected_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output_dir = root / "data"
            output_dir.mkdir()
            split_records: dict[str, list[dict[str, str]]] = {
                "train": [],
                "validation": [],
                "test": [],
            }
            records: list[dict[str, object]] = []
            sample_index = 0
            for label in ("malware", "benign"):
                label_token = "invoke-virtual" if label == "malware" else "const/4"
                for index in range(10):
                    split_name = "train" if index < 6 else "validation" if index < 8 else "test"
                    sha256 = f"{sample_index:064x}"
                    sample_index += 1
                    records.append(
                        {
                            "apk_name": f"{label}-{index}.apk",
                            "apk_sha256": sha256,
                            "label": label,
                            "method_id": "Lfixture;->method()V",
                            "opcodes": [label_token, f"{label}-opcode", "return-void"],
                        }
                    )
                    split_records[split_name].append(
                        {"apk_sha256": sha256, "label": label}
                    )
            with (output_dir / "opcode_sequences.jsonl").open(
                "w", encoding="utf-8"
            ) as jsonl_file:
                for record in records:
                    jsonl_file.write(json.dumps(record) + "\n")
            for split_name, rows in split_records.items():
                with (output_dir / f"{split_name}.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as csv_file:
                    writer = csv.DictWriter(csv_file, fieldnames=["apk_sha256", "label"])
                    writer.writeheader()
                    writer.writerows(rows)

            run_feature_pipeline(
                input_dir=output_dir,
                output_dir=output_dir / "ml",
                n=1,
                min_df=1,
                max_df=1.0,
                k=3,
            )
            result = run_model_stability_evaluation(
                output_dir=output_dir,
                evaluation_dir=output_dir / "evaluation",
                models=("svm",),
                cv_splits=3,
                cv_repeats=2,
                random_state=11,
            )

            report = json.loads(
                (output_dir / "evaluation" / "final_test_metrics.json").read_text(
                    encoding="utf-8"
                )
            )
            protocol = json.loads(
                (output_dir / "evaluation" / "evaluation_protocol.json").read_text(
                    encoding="utf-8"
                )
            )
            with (output_dir / "evaluation" / "cv_fold_metrics.csv").open(
                "r", encoding="utf-8", newline=""
            ) as csv_file:
                folds = list(csv.DictReader(csv_file))
            with (output_dir / "evaluation" / "model_comparison.csv").open(
                "r", encoding="utf-8", newline=""
            ) as csv_file:
                comparison = list(csv.DictReader(csv_file))
            self.assertEqual(result["cross_validation_runs"], 6)
            self.assertEqual(len(folds), 6)
            self.assertEqual(result["selected_model"], "svm")
            self.assertTrue(report["test_evaluated_once"])
            self.assertEqual(report["threshold_selected_on"], "validation")
            self.assertEqual(protocol["cross_validation_preprocessing_fit"], "training fold only")
            self.assertTrue((output_dir / "evaluation" / "best_model.pkl").is_file())
            self.assertIn("cv_f1_std", comparison[0])

            validation_labels_path = output_dir / "ml" / "y_validation_ml.npy"
            validation_labels = np.load(validation_labels_path, allow_pickle=False)
            validation_labels[0] = 1 - validation_labels[0]
            np.save(validation_labels_path, validation_labels, allow_pickle=False)
            with self.assertRaisesRegex(ValueError, "Validation.*manifest"):
                run_model_stability_evaluation(
                    output_dir=output_dir,
                    evaluation_dir=output_dir / "evaluation",
                    models=("svm",),
                    cv_splits=3,
                    cv_repeats=1,
                    random_state=11,
                )


if __name__ == "__main__":
    unittest.main()
