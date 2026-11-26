import argparse
from src.ml_baseline import run

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Huấn luyện baseline từ ma trận ML của nhóm')
    parser.add_argument('--input-dir', default='data/output/ml')
    parser.add_argument('--output-dir', default='data/output/baseline')
    args = parser.parse_args()
    run(args.input_dir, args.output_dir)
