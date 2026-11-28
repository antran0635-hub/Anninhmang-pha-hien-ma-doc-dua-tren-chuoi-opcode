import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


STANDARD_METRICS = [
    "model",
    "group",
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc",
    "fpr",
    "fp",
    "fn",
    "inference_time_sec",
]


def _normalize_key(key: str) -> str:
    return key.strip().lower().replace("-", "_").replace(" ", "_")


def _flatten_metrics_dict(data: dict) -> dict:
    """Chuẩn hóa key trong file JSON (hỗ trợ cả dict lồng nhau như {'test': {...}})."""
    merged = {}
    if isinstance(data.get("test"), dict):
        merged.update(data["test"])
    if isinstance(data.get("metrics"), dict):
        merged.update(data["metrics"])
    merged.update({k: v for k, v in data.items() if not isinstance(v, (dict, list))})

    norm = {_normalize_key(k): v for k, v in merged.items()}

    # Ánh xạ các tên khóa phổ biến về tên chuẩn
    alias_map = {
        "model_name": "model",
        "selected_model": "model",
        "f1": "f1_score",
        "f1_macro": "f1_score",
        "rocauc": "roc_auc",
        "auc": "roc_auc",
        "false_positive_rate": "fpr",
        "false_positives": "fp",
        "false_negatives": "fn",
        "inference_time": "inference_time_sec",
        "eval_time_sec": "inference_time_sec",
    }
    for src_k, dst_k in alias_map.items():
        if src_k in norm and dst_k not in norm:
            norm[dst_k] = norm[src_k]
    return norm


def load_ml_results(ml_dir: Path) -> list[dict]:
    """Đọc kết quả của nhánh ML cổ điển (nếu có)."""
    rows = []
    val_csv = ml_dir / "baseline_validation.csv"
    test_json = ml_dir / "baseline_test.json"

    val_map = {}
    if val_csv.exists():
        df_val = pd.read_csv(val_csv)
        df_val.columns = [_normalize_key(c) for c in df_val.columns]
        for _, r in df_val.iterrows():
            m_name = str(r.get("model", r.get("classifier", "Unknown ML")))
            val_map[_normalize_key(m_name)] = r.to_dict()

    if test_json.exists():
        with open(test_json, encoding="utf-8") as f:
            raw = json.load(f)
        # Hỗ trợ 2 dạng: dict cho 1 mô hình thắng cuộc hoặc list/dict nhiều mô hình
        items = raw if isinstance(raw, list) else (raw.get("models") if isinstance(raw.get("models"), list) else [raw])
        for item in items:
            norm = _flatten_metrics_dict(item)
            m_name = str(norm.get("model", "Selected ML Baseline"))
            v_info = val_map.get(_normalize_key(m_name), {})
            rows.append({
                "model": m_name,
                "group": "ML Baseline",
                "accuracy": norm.get("accuracy"),
                "precision": norm.get("precision"),
                "recall": norm.get("recall"),
                "f1_score": norm.get("f1_score", v_info.get("f1_validation")),
                "roc_auc": norm.get("roc_auc"),
                "fpr": norm.get("fpr"),
                "fp": norm.get("fp"),
                "fn": norm.get("fn"),
                "inference_time_sec": norm.get("inference_time_sec"),
            })
    return rows


def load_dl_results(dl_results_dir: Path) -> list[dict]:
    """Đọc kết quả của nhánh Deep Learning từ results/."""
    rows = []
    comp_csv = dl_results_dir / "model_comparison.csv"
    test_json = dl_results_dir / "test_metrics.json"

    csv_map = {}
    if comp_csv.exists():
        df_comp = pd.read_csv(comp_csv)
        df_comp.columns = [_normalize_key(c) for c in df_comp.columns]
        for _, r in df_comp.iterrows():
            m_name = str(r.get("model", r.get("architecture", "Unknown DL")))
            csv_map[_normalize_key(m_name)] = r.to_dict()

    if test_json.exists():
        with open(test_json, encoding="utf-8") as f:
            raw = json.load(f)

        if isinstance(raw, dict) and any(isinstance(v, dict) for v in raw.values()):
            # Dạng {"BiLSTM": {...}, "Transformer": {...}}
            for m_name, m_dict in raw.items():
                norm = _flatten_metrics_dict(m_dict)
                c_info = csv_map.get(_normalize_key(m_name), {})
                rows.append({
                    "model": m_name,
                    "group": "Deep Learning",
                    "accuracy": norm.get("accuracy", c_info.get("accuracy")),
                    "precision": norm.get("precision", c_info.get("precision")),
                    "recall": norm.get("recall", c_info.get("recall")),
                    "f1_score": norm.get("f1_score", c_info.get("f1_score", c_info.get("f1"))),
                    "roc_auc": norm.get("roc_auc"),
                    "fpr": norm.get("fpr"),
                    "fp": norm.get("fp"),
                    "fn": norm.get("fn"),
                    "inference_time_sec": norm.get("inference_time_sec", c_info.get("inference_time")),
                })
        elif isinstance(raw, list):
            for item in raw:
                norm = _flatten_metrics_dict(item)
                m_name = str(norm.get("model", "DL Model"))
                rows.append({
                    "model": m_name,
                    "group": "Deep Learning",
                    "accuracy": norm.get("accuracy"),
                    "precision": norm.get("precision"),
                    "recall": norm.get("recall"),
                    "f1_score": norm.get("f1_score"),
                    "roc_auc": norm.get("roc_auc"),
                    "fpr": norm.get("fpr"),
                    "fp": norm.get("fp"),
                    "fn": norm.get("fn"),
                    "inference_time_sec": norm.get("inference_time_sec"),
                })
    return rows


def get_mock_results() -> list[dict]:
    """Dữ liệu giả lập để kiểm thử khung bảng và biểu đồ khi chưa có kết quả thật."""
    return [
        {"model": "Naive Bayes", "group": "ML Baseline", "accuracy": 0.84, "precision": 0.85, "recall": 0.82, "f1_score": 0.835, "roc_auc": 0.89, "fpr": 0.14, "fp": 21, "fn": 27, "inference_time_sec": 0.12},
        {"model": "Logistic Regression", "group": "ML Baseline", "accuracy": 0.88, "precision": 0.89, "recall": 0.87, "f1_score": 0.880, "roc_auc": 0.93, "fpr": 0.10, "fp": 15, "fn": 19, "inference_time_sec": 0.15},
        {"model": "Linear SVM", "group": "ML Baseline", "accuracy": 0.90, "precision": 0.91, "recall": 0.89, "f1_score": 0.900, "roc_auc": 0.94, "fpr": 0.08, "fp": 12, "fn": 16, "inference_time_sec": 0.18},
        {"model": "Random Forest", "group": "ML Baseline", "accuracy": 0.91, "precision": 0.92, "recall": 0.90, "f1_score": 0.910, "roc_auc": 0.96, "fpr": 0.07, "fp": 11, "fn": 15, "inference_time_sec": 0.45},
        {"model": "BiLSTM", "group": "Deep Learning", "accuracy": 0.93, "precision": 0.93, "recall": 0.94, "f1_score": 0.935, "roc_auc": 0.97, "fpr": 0.06, "fp": 9, "fn": 9, "inference_time_sec": 1.85},
        {"model": "Transformer", "group": "Deep Learning", "accuracy": 0.94, "precision": 0.94, "recall": 0.95, "f1_score": 0.945, "roc_auc": 0.98, "fpr": 0.05, "fp": 8, "fn": 7, "inference_time_sec": 2.40},
    ]


def plot_comparison(df: pd.DataFrame, out_dir: Path) -> None:
    """Vẽ biểu đồ so sánh các chỉ số chính giữa ML và DL."""
    metrics_to_plot = ["accuracy", "precision", "recall", "f1_score"]
    plot_df = df.dropna(subset=["f1_score"]).copy()
    if plot_df.empty:
        return

    values = plot_df[metrics_to_plot].apply(pd.to_numeric, errors="coerce")
    # Thu hẹp trục Y quanh vùng dữ liệu (làm tròn xuống bội số của 0.05)
    y_min = max(0.0, np.floor((values.min().min() - 0.05) * 20) / 20)

    x = np.arange(len(plot_df))
    width = 0.18

    fig, ax = plt.subplots(figsize=(11, 5.5))
    for idx, metric in enumerate(metrics_to_plot):
        vals = values[metric].fillna(0).values
        bars = ax.bar(x + (idx - 1.5) * width, vals, width, label=metric.upper())
        for bar in bars:
            h = bar.get_height()
            if h > 0:
                ax.annotate(f"{h:.2f}", xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["model"], rotation=20, ha="right")
    ax.set_ylim(y_min, 1.05)
    ax.set_ylabel(f"Score (trục Y bắt đầu từ {y_min:.2f})")
    ax.set_title("So sánh hiệu năng mô hình ML và Deep Learning trên tập Test")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_dir / "comparison_metrics.png", dpi=200, bbox_inches="tight")
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Tổng hợp so sánh kết quả ML và Deep Learning")
    parser.add_argument("--ml-dir", type=Path, default=Path("data/output/baseline"))
    parser.add_argument("--dl-results-dir", type=Path, default=Path("results"))
    parser.add_argument("--out-dir", type=Path, default=Path("results/comparison"))
    parser.add_argument("--mock", action="store_true", help="Dùng số liệu giả lập để kiểm thử khung báo cáo")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mock:
        rows = get_mock_results()
    else:
        rows = load_ml_results(args.ml_dir) + load_dl_results(args.dl_results_dir)

    if not rows:
        print("Chưa tìm thấy tệp kết quả thật nào. Hãy chạy với --mock để kiểm thử khung hoặc cung cấp đúng đường dẫn --ml-dir và --dl-results-dir.")
        return

    df = pd.DataFrame(rows)
    for col in STANDARD_METRICS:
        if col not in df.columns:
            df[col] = np.nan
    df = df[STANDARD_METRICS]

    csv_path = args.out_dir / "unified_model_comparison.csv"
    md_path = args.out_dir / "unified_model_comparison.md"
    df.to_csv(csv_path, index=False)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Bảng tổng hợp so sánh ML Baseline và Deep Learning\n\n")
        if args.mock:
            f.write("> *Lưu ý: Đây là số liệu giả lập kiểm thử khung, không dùng cho báo cáo chính thức.*\n\n")
        f.write(df.to_markdown(index=False))
        f.write("\n")

    plot_comparison(df, args.out_dir)
    print(f"Đã xuất bảng CSV: {csv_path}")
    print(f"Đã xuất bảng Markdown: {md_path}")
    print(f"Đã xuất biểu đồ: {args.out_dir / 'comparison_metrics.png'}")


if __name__ == "__main__":
    main()