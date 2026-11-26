"""Bind completed feature artifacts to the exact input files that produced them."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.apk_manager import compute_sha256

INPUT_FILES = ("opcode_sequences.jsonl", "train.csv", "validation.csv", "test.csv")
MANIFEST = "artifact_manifest.json"


def input_fingerprints(input_dir: Path) -> dict[str, str]:
    fingerprints = {name: compute_sha256(input_dir / name) for name in INPUT_FILES}
    dataset_path = input_dir / "dataset_manifest.json"
    if dataset_path.exists():
        dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
        if not isinstance(dataset, dict) or dataset.get("status") != "complete":
            raise ValueError("Extraction is incomplete; rerun extraction")
        if dataset.get("inputs") != fingerprints:
            raise ValueError("Extraction inputs have changed since dataset completion")
        fingerprints["dataset_manifest.json"] = compute_sha256(dataset_path)
    return fingerprints


def required_outputs(branch: str) -> tuple[str, ...]:
    arrays = tuple(
        name
        for split in ("train", "validation", "test")
        for name in (f"X_{split}_{branch}.{'npz' if branch == 'ml' else 'npy'}", f"y_{split}_{branch}.npy")
    )
    extra = (
        ("feature_config.json", "feature_statistics.csv", "tfidf_vectorizer.pkl", "selected_features.pkl")
        if branch == "ml"
        else ("sequence_config.json", "sequence_statistics.csv", "vocabulary.json", "window_metadata.csv")
    )
    return arrays + extra


def complete_artifacts(
    input_dir: Path, output_dir: Path, branch: str, inputs: dict[str, str]
) -> None:
    if input_fingerprints(input_dir) != inputs:
        raise ValueError("Input dataset changed during feature generation; rerun the stage")
    manifest = {
        "format_version": 1,
        "run_id": uuid4().hex,
        "branch": branch,
        "inputs": inputs,
        "outputs": {name: compute_sha256(output_dir / name) for name in required_outputs(branch)},
    }
    # This completion marker is written last; interrupted runs must not validate.
    temporary = output_dir / (MANIFEST + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(output_dir / MANIFEST)


def validate_artifacts(input_dir: Path, branch: str) -> dict[str, Any]:
    output_dir = input_dir / branch
    present = output_dir.exists() and any(path.is_file() and path.name != ".gitkeep" for path in output_dir.iterdir())
    if not present:
        return {"status": "not_run", "issues": []}
    try:
        manifest = json.loads((output_dir / MANIFEST).read_text(encoding="utf-8"))
        if manifest.get("format_version") != 1 or manifest.get("branch") != branch:
            raise ValueError("Unsupported artifact manifest")
        if manifest.get("inputs") != input_fingerprints(input_dir):
            raise ValueError("Feature artifacts belong to a different dataset/extraction run")
        outputs = manifest.get("outputs", {})
        for name in required_outputs(branch):
            if outputs.get(name) != compute_sha256(output_dir / name):
                raise ValueError(f"Missing or modified artifact: {name}")
        return {"status": "passed", "run_id": manifest["run_id"], "issues": []}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return {"status": "failed", "issues": [f"{branch}: {error}"]}
