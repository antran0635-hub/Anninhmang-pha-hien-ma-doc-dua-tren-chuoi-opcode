"""Điểm chạy CLI cho quy trình Feature Engineering."""

from src.ml_feature_pipeline import _parse_args, run_feature_pipeline


if __name__ == "__main__":
    arguments = _parse_args()
    result = run_feature_pipeline(
        input_dir=arguments.input_dir,
        output_dir=arguments.output_dir,
        n=arguments.n,
        min_df=arguments.min_df,
        max_df=arguments.max_df,
        max_features=arguments.max_features,
        k=arguments.k,
    )
    print({key: str(value) for key, value in result.items()})
