"""Điểm chạy chính cho baseline từ đặc trưng đã chuẩn bị."""
import argparse
from src.ml_baseline import run

def main():
    parser = argparse.ArgumentParser(description="Android malware ML baseline")
    parser.add_argument("--input-dir", default="data/output/ml")
    parser.add_argument("--output-dir", default="data/output/baseline")
    args = parser.parse_args()
    run(args.input_dir, args.output_dir)

if __name__ == "__main__":
    main()
