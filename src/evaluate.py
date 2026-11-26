
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


def evaluate_model(model, data_loader, device):
    """Evaluate a trained model on a dataset."""

    model.eval()
    y_true = []
    y_pred = []
    inference_time = 0.0

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            start = time.perf_counter()
            outputs = model(inputs)
            inference_time += time.perf_counter() - start

            predictions = (torch.sigmoid(outputs) >= 0.5).long()

            y_true.extend(labels.cpu().numpy().reshape(-1))
            y_pred.extend(predictions.cpu().numpy().reshape(-1))

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_true, y_pred, zero_division=0
        ),
        "inference_time_seconds": inference_time,
    }

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Benign", "Malware"],
        zero_division=0,
        output_dict=True,
    )

    return metrics, cm, report


def save_evaluation_results(
    model_name, metrics, cm, report, output_dir
):
    """Save evaluation metrics and reports."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / f"{model_name}_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    pd.DataFrame(
        cm,
        index=["Actual Benign", "Actual Malware"],
        columns=["Predicted Benign", "Predicted Malware"],
    ).to_csv(output_dir / f"{model_name}_confusion_matrix.csv")

    pd.DataFrame(report).transpose().to_csv(
        output_dir / f"{model_name}_classification_report.csv"
    )

    print(f"\nEvaluation results: {model_name}")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(cm)
