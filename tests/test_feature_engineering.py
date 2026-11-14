from __future__ import annotations

import csv
import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy import sparse

from src.ml_feature_pipeline import run_feature_pipeline
from src.ngram_extractor import MethodNgramAnalyzer, extract_apk_ngrams, extract_method_ngrams


class FeatureEngineeringTests(unittest.TestCase):
    def test_analyzer_preserves_opcode_tokens_and_method_boundaries(self) -> None:
        methods = [
            ["const/4", "invoke-virtual"],
            ["move-result-object", "if-eqz"],
        ]
        analyzer = MethodNgramAnalyzer(n=2)
        tokens = list(analyzer(json.dumps(methods)))

        self.assertEqual(
            tokens,
            ["const/4 invoke-virtual", "move-result-object if-eqz"],
        )
        self.assertNotIn("invoke-virtual move-result-object", tokens)
        self.assertEqual(
            extract_method_ngrams(
                ["const/4", "invoke-virtual", "move-result-object", "return-void"], 3
            ),
            ["const/4 invoke-virtual move-result-object",
             "invoke-virtual move-result-object return-void"],
        )

    def test_feature_pipeline_fits_only_training_and_writes_aligned_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = root / "input"
            output_dir = root / "ml"
            input_dir.mkdir()
            split_records = {
                "train": [
                    ("malware", ["invoke-virtual", "invoke-static", "shared-op"]),
                    ("malware", ["invoke-virtual", "invoke-direct", "shared-op"]),
                    ("benign", ["const/4", "move", "shared-op"]),
                    ("benign", ["const/4", "return-void", "shared-op"]),
                ],
                "validation": [
                    ("malware", ["validation-only", "invoke-virtual"]),
                    ("benign", ["validation-only", "const/4"]),
                ],
                "test": [
                    ("malware", ["test-only", "invoke-virtual"]),
                    ("benign", ["test-only", "const/4"]),
                ],
            }
            methods_path = input_dir / "opcode_sequences.jsonl"
            manifests: dict[str, list[dict[str, str]]] = {}
            sample_index = 0
            with methods_path.open("w", encoding="utf-8") as jsonl_file:
                for split_name, examples in split_records.items():
                    manifests[split_name] = []
                    for index, (label, opcodes) in enumerate(examples):
                        sha256 = f"{sample_index:064x}"
                        sample_index += 1
                        # Cùng một hash liên kết bản ghi JSONL với manifest cấp APK.
                        jsonl_file.write(
                            json.dumps(
                                {
                                    "apk_name": f"{split_name}-{index}.apk",
                                    "apk_sha256": sha256,
                                    "label": label,
                                    "method_id": "Lfixture;->method()V",
                                    "opcodes": opcodes,
                                }
                            )
                            + "\n"
                        )
                        manifests[split_name].append({"apk_sha256": sha256, "label": label})
            for split_name, rows in manifests.items():
                with (input_dir / f"{split_name}.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as csv_file:
                    writer = csv.DictWriter(csv_file, fieldnames=["apk_sha256", "label"])
                    writer.writeheader()
                    writer.writerows(rows)

            result = run_feature_pipeline(
                input_dir=input_dir,
                output_dir=output_dir,
                n=1,
                min_df=1,
                max_df=1.0,
                k=3,
            )

            with (output_dir / "tfidf_vectorizer.pkl").open("rb") as file:
                vectorizer = pickle.load(file)
            with (output_dir / "selected_features.pkl").open("rb") as file:
                selection = pickle.load(file)
            matrices = {
                name: sparse.load_npz(output_dir / f"X_{name}_ml.npz")
                for name in ("train", "validation", "test")
            }
            labels = {
                name: np.load(output_dir / f"y_{name}_ml.npy", allow_pickle=False)
                for name in ("train", "validation", "test")
            }
            vocabulary = set(vectorizer.get_feature_names_out())
            self.assertNotIn("validation-only", vocabulary)
            self.assertNotIn("test-only", vocabulary)
            self.assertEqual(result["vocabulary_feature_count"], len(vocabulary))
            self.assertEqual(len(selection["feature_names"]), 3)
            for split_name, matrix in matrices.items():
                self.assertEqual(matrix.shape[0], len(labels[split_name]))
                self.assertEqual(matrix.shape[1], 3)
            self.assertEqual(matrices["train"].shape[0], 4)
            self.assertEqual(matrices["validation"].shape[0], 2)
            self.assertEqual(matrices["test"].shape[0], 2)
            self.assertEqual(len(selection["chi2_scores"]), 3)
            self.assertTrue((output_dir / "feature_statistics.csv").is_file())
            self.assertTrue((output_dir / "feature_config.json").is_file())

    def test_apk_ngram_count_never_joins_adjacent_methods(self) -> None:
        ngrams = extract_apk_ngrams([["const/4"], ["return-void"]], n=2)
        self.assertEqual(ngrams, [])


if __name__ == "__main__":
    unittest.main()
