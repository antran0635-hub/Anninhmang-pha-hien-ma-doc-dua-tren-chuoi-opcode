from __future__ import annotations

import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.apk_manager import ApkRecord, discover_apks
from src.data_cleaner import clean_sequences
from src.dataset_splitter import split_apks
from src.opcode_extractor import extract_apk
from main import run_pipeline
from pipeline import _write_data_quality_report


def _record(path: Path, label: str = "malware", sha256: str = "a" * 64) -> ApkRecord:
    return ApkRecord(path, path.name, sha256, label, "test-fixture", "valid")


class _Instruction:
    def __init__(self, name: str) -> None:
        self.name = name

    def get_name(self) -> str:
        return self.name


class _Bytecode:
    def __init__(self, names: list[str]) -> None:
        self.names = names

    def get_instructions(self) -> list[_Instruction]:
        return [_Instruction(name) for name in self.names]


class _Code:
    def __init__(self, names: list[str]) -> None:
        self.names = names

    def get_bc(self) -> _Bytecode:
        return _Bytecode(self.names)


class _Method:
    def __init__(self, name: str, opcodes: list[str] | None) -> None:
        self.name = name
        self.opcodes = opcodes

    def get_name(self) -> str:
        return self.name

    def get_descriptor(self) -> str:
        return "()V"

    def get_code(self) -> _Code | None:
        return _Code(self.opcodes) if self.opcodes is not None else None


class _BrokenMethod(_Method):
    def get_code(self) -> _Code:
        raise ValueError("fixture method error")


class _Class:
    def __init__(self, name: str, methods: list[_Method]) -> None:
        self.name = name
        self.methods = methods

    def get_name(self) -> str:
        return self.name

    def get_methods(self) -> list[_Method]:
        return self.methods


class _Dex:
    def __init__(self, classes: list[_Class]) -> None:
        self.classes = classes

    def get_classes(self) -> list[_Class]:
        return self.classes


class OpcodePipelineTests(unittest.TestCase):
    def test_quality_report_flags_hash_and_package_split_overlap(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output = root / "output"
            processed = root / "processed"
            output.mkdir()
            for split_name in ("train", "validation", "test"):
                with (output / f"{split_name}.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as csv_file:
                    writer = csv.DictWriter(
                        csv_file,
                        fieldnames=["apk_sha256", "label", "package_name"],
                    )
                    writer.writeheader()
                    if split_name in {"train", "validation"}:
                        writer.writerow(
                            {
                                "apk_sha256": "f" * 64,
                                "label": "malware",
                                "package_name": "com.example.shared",
                            }
                        )
            (output / "extraction_report.csv").write_text(
                "apk_sha256,label,status\n", encoding="utf-8"
            )

            report = _write_data_quality_report(output, processed)

            self.assertFalse(report["sha256_overlap_free"])
            self.assertEqual(len(report["package_names_in_multiple_splits"]), 1)
            self.assertFalse(report["leakage_check_passed"])
            self.assertEqual(report["leakage_check_status"], "failed")

    def test_extracts_order_and_keeps_methods_and_multidex_separate(self) -> None:
        dex_one = _Dex([_Class("Lfirst;", [_Method("one", ["const/4", "return-void"])])])
        dex_two = _Dex([_Class("Lsecond;", [_Method("two", ["invoke-virtual", "return-void"])])])
        result = extract_apk(_record(Path("sample.apk")), parser=lambda _: (None, [dex_one, dex_two], None))

        self.assertEqual(result.status, "success")
        self.assertEqual(result.class_count, 2)
        self.assertEqual(result.method_count, 2)
        self.assertEqual(result.sequences[0].opcodes, ["const/4", "return-void"])
        self.assertNotEqual(result.sequences[0].method_id, result.sequences[1].method_id)

    def test_parser_error_is_captured_per_apk(self) -> None:
        result = extract_apk(_record(Path("bad.apk")), parser=lambda _: (_ for _ in ()).throw(ValueError("bad APK")))
        self.assertEqual(result.status, "parse_error")
        self.assertIn("bad APK", result.error)


    def test_extract_stops_at_max_methods(self) -> None:
        dex = _Dex(
            [
                _Class(
                    "Lfixture;",
                    [
                        _Method("first", ["const/4", "return-void"]),
                        _Method("second", ["invoke-virtual", "return-void"]),
                    ],
                )
            ]
        )

        result = extract_apk(
            _record(Path("sample.apk")),
            parser=lambda _: (None, [dex], None),
            max_methods=1,
        )

        self.assertEqual(result.status, "success")
        self.assertEqual(result.method_count, 1)
        self.assertEqual(result.opcode_count, 2)
        self.assertEqual(len(result.sequences), 1)
        self.assertEqual(result.sequences[0].method_name, "first")
        self.assertTrue(result.truncated)

    def test_extract_stops_before_exceeding_max_opcodes(self) -> None:
        dex = _Dex(
            [
                _Class(
                    "Lfixture;",
                    [
                        _Method("first", ["const/4", "return-void"]),
                        _Method("second", ["invoke-virtual", "return-void"]),
                    ],
                )
            ]
        )

        result = extract_apk(
            _record(Path("sample.apk")),
            parser=lambda _: (None, [dex], None),
            max_opcodes=3,
        )

        self.assertEqual(result.status, "success")
        self.assertEqual(result.method_count, 2)
        self.assertEqual(result.opcode_count, 2)
        self.assertEqual(len(result.sequences), 1)
        self.assertEqual(result.sequences[0].method_name, "first")
        self.assertTrue(result.truncated)

    def test_methods_without_bytecode_are_reported_as_empty(self) -> None:
        dex = _Dex([_Class("Lempty;", [_Method("abstractMethod", None)])])
        result = extract_apk(_record(Path("empty.apk")), parser=lambda _: (None, dex, None))
        self.assertEqual(result.status, "empty_sequences")
        self.assertEqual(result.sequences[0].extraction_status, "no_code")

    def test_extract_keeps_dex_identity_and_method_error(self) -> None:
        dex_one = _Dex(
            [
                _Class(
                    "Lfixture;",
                    [
                        _BrokenMethod("broken", []),
                        _Method("short", ["const/4"]),
                    ],
                )
            ]
        )
        dex_two = _Dex(
            [_Class("Lfixture;", [_Method("long", ["return-void"] * 15)])]
        )
        result = extract_apk(
            _record(Path("sample.apk")),
            parser=lambda _: (None, [dex_one, dex_two], None),
        )

        self.assertEqual(result.status, "partial")
        self.assertEqual(result.sequences[0].error, "ValueError: fixture method error")
        self.assertEqual(result.sequences[0].dex_name, "classes.dex")
        self.assertEqual(result.sequences[2].dex_name, "classes2.dex")
        self.assertEqual(result.sequences[2].dex_index, 2)

    def test_manager_reports_invalid_archive_and_hashes_duplicate_files(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            malware = root / "malware"
            benign = root / "benign"
            malware.mkdir()
            benign.mkdir()
            (malware / "broken.apk").write_bytes(b"not a zip")
            for location in (malware / "one.apk", benign / "copy.apk"):
                with zipfile.ZipFile(location, "w") as archive:
                    archive.writestr("classes.dex", b"dex")
            with zipfile.ZipFile(benign / "without-dex.apk", "w") as archive:
                archive.writestr("AndroidManifest.xml", b"manifest")
            with zipfile.ZipFile(malware / "multidex.apk", "w") as archive:
                archive.writestr("classes10.dex", b"dex")

            records = discover_apks(root)
            by_name = {record.name: record for record in records}
            self.assertEqual(by_name["broken.apk"].validation_status, "invalid_archive")
            self.assertEqual(by_name["one.apk"].sha256, by_name["copy.apk"].sha256)
            self.assertEqual(by_name["without-dex.apk"].validation_status, "no_dex")
            self.assertEqual(by_name["multidex.apk"].validation_status, "valid")

    def test_cleaner_rejects_empty_sequences_and_inconsistent_labels(self) -> None:
        base = {
            "apk_name": "sample.apk",
            "apk_sha256": "b" * 64,
            "method_id": "Lsample;->run()V",
            "opcodes": ["  INVOKE-VIRTUAL register ", "RETURN-VOID"],
        }
        good = dict(base, label="malware")
        conflicting = dict(base, label="benign", method_id="Lsample;->other()V")
        empty = dict(base, apk_sha256="c" * 64, opcodes=[], label="benign")
        invalid_label = dict(base, apk_sha256="d" * 64, label="unknown")

        cleaned, removed = clean_sequences([good, conflicting, empty, invalid_label])
        self.assertEqual(cleaned, [])
        self.assertEqual(
            {row["reason"] for row in removed},
            {
                "inconsistent_labels_for_sha256",
                "empty_opcode_sequence",
                "invalid_label",
            },
        )

    def test_cleaner_filters_short_methods_and_preserves_method_error_details(self) -> None:
        base = {
            "apk_name": "sample.apk",
            "apk_sha256": "e" * 64,
            "label": "malware",
            "method_id": "Lsample;->run()V",
            "dex_name": "classes.dex",
        }
        short = dict(base, opcodes=["const/4"] * 14, extraction_status="extracted")
        long = dict(
            base,
            method_id="Lsample;->long()V",
            opcodes=["return-void"] * 15,
            extraction_status="extracted",
        )
        broken = dict(
            base,
            method_id="Lsample;->broken()V",
            opcodes=[],
            extraction_status="method_error",
            method_error="ValueError: broken",
        )

        kept, removed = clean_sequences([short, long, broken], min_opcode_length=15)

        self.assertEqual([row["method_id"] for row in kept], ["Lsample;->long()V"])
        removed_by_reason = {row["reason"]: row for row in removed}
        self.assertEqual(removed_by_reason["short_opcode_sequence"]["apk_name"], "sample.apk")
        self.assertEqual(removed_by_reason["method_error"]["detail"], "ValueError: broken")

    def test_split_is_deterministic_unique_and_keeps_apk_rows_atomic(self) -> None:
        records = [
            {"apk_sha256": f"{index:064x}", "label": "malware"}
            for index in range(20)
        ] + [
            {"apk_sha256": f"{index + 100:064x}", "label": "benign"}
            for index in range(20)
        ]
        first = split_apks(records, random_state=7)
        second = split_apks(records, random_state=7)
        self.assertEqual(first, second)
        hashes = [{row["apk_sha256"] for row in first[name]} for name in first]
        self.assertFalse(hashes[0] & hashes[1] or hashes[0] & hashes[2] or hashes[1] & hashes[2])
        self.assertEqual(sum(map(len, first.values())), len(records))

    def test_pipeline_writes_method_jsonl_reports_splits_and_figures(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw = root / "data" / "raw"
            for label in ("malware", "benign"):
                label_dir = raw / label
                label_dir.mkdir(parents=True)
                with zipfile.ZipFile(label_dir / f"{label}.apk", "w") as archive:
                    archive.writestr("classes.dex", b"test fixture, not a real DEX")
                    archive.writestr("fixture.txt", label.encode("ascii"))

            dex = _Dex(
                [_Class("Lfixture;", [_Method("first", ["const/4", "return-void"]),
                                     _Method("second", ["invoke-virtual", "return-void"])])]
            )
            result = run_pipeline(
                raw_data_dir=raw,
                output_dir=root / "data" / "output",
                processed_dir=root / "data" / "processed",
                reports_dir=root / "reports",
                parser=lambda _: (None, [dex], None),
            )
            output = root / "data" / "output"
            lines = (output / "opcode_sequences.jsonl").read_text(encoding="utf-8").splitlines()
            rows = [json.loads(line) for line in lines]
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["opcodes"], ["const/4", "return-void"])
            self.assertEqual(len({row["method_id"] for row in rows}), 2)
            self.assertEqual(result["discovered_apks"], 2)
            for filename in ("extraction_report.csv", "opcode_statistics.csv", "train.csv",
                             "validation.csv", "test.csv"):
                self.assertTrue((output / filename).is_file())
            self.assertTrue((root / "reports" / "figures" / "opcode_frequency.png").is_file())
            self.assertTrue((output / "opcode_sequences_raw.jsonl").is_file())
            self.assertTrue((output / "opcode_sequences_all.jsonl").is_file())
            self.assertTrue((output / "opcode_sequences_filtered.jsonl").is_file())
            self.assertTrue((output / "filter_comparison.csv").is_file())
            self.assertTrue((output / "package_split_warnings.csv").is_file())

            filtered_result = run_pipeline(
                raw_data_dir=raw,
                output_dir=output,
                processed_dir=root / "data" / "processed",
                reports_dir=root / "reports",
                parser=lambda _: (None, [dex], None),
                filter_short_methods=True,
                min_opcode_length=3,
            )
            raw_rows = (output / "opcode_sequences_raw.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            active_rows = (output / "opcode_sequences.jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
            self.assertEqual(len(raw_rows), 4)
            self.assertEqual(active_rows, [])
            self.assertEqual(filtered_result["clean_method_sequences"], 0)


if __name__ == "__main__":
    unittest.main()
