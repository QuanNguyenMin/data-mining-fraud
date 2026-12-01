"""Fit and save the preprocessing state used by the fraud model.

Run from the repository root with:

    python -m src.save_preprocessing_artifact

The artifact is fitted on the time-based train split and then reused for
validation, test, and future inference data.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import joblib
import pandas as pd

from .load_data import load_data, time_based_split
from .preprocessing import (
    apply_missing_rule,
    compute_signal_table,
    encode_apply,
    encode_fit,
    feature_engineering_apply,
    feature_engineering_fit,
    impute_apply,
    impute_fit,
    missing_group_split,
)


def fit_and_save(raw_dir: str | Path, output_path: str | Path) -> Path:
    """Fit the complete preprocessing state and serialize it."""
    raw_dir = Path(raw_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_data(str(raw_dir) + os.sep, nrows=None)
    raw_columns = df.columns.tolist()

    # Phải giữ đúng ngưỡng của notebook 02. Model hiện tại được train sau khi
    # lọc cột với safe_threshold=25 và drop_threshold=75.
    safe_cols, suspect_cols, drop_candidate_cols = missing_group_split(
        df,
        safe_threshold=25,
        drop_threshold=75,
    )
    signal_df = compute_signal_table(
        df,
        suspect_cols + drop_candidate_cols,
    )
    df_clean, meaningful_cols, noise_cols = apply_missing_rule(
        df,
        signal_df,
        safe_cols,
    )

    train_df, val_df, test_df = time_based_split(df_clean)

    numeric_cols = train_df.select_dtypes(
        include=["float64", "float32", "int64", "int32"]
    ).columns.tolist()
    numeric_cols = [
        column for column in numeric_cols
        if column not in ["isFraud"]
    ]
    categorical_cols = [
        column for column in train_df.columns
        if not pd.api.types.is_numeric_dtype(train_df[column])
        and column not in ["isFraud", "TransactionID", "TransactionDT"]
    ]

    impute_values = impute_fit(train_df, numeric_cols, categorical_cols)
    for split_df in [train_df, val_df, test_df]:
        impute_apply(split_df, impute_values, numeric_cols, categorical_cols)

    encoders = encode_fit(train_df, categorical_cols)
    for split_df in [train_df, val_df, test_df]:
        encode_apply(split_df, encoders, categorical_cols)

    card_freq = feature_engineering_fit(train_df)
    for split_df in [train_df, val_df, test_df]:
        feature_engineering_apply(split_df, card_freq)

    feature_names = [
        column for column in train_df.columns
        if column not in ["TransactionID", "TransactionDT", "isFraud"]
    ]

    artifact = {
        "version": "1.0",
        "raw_columns": raw_columns,
        "safe_cols": safe_cols,
        "meaningful_cols": meaningful_cols,
        "noise_cols": noise_cols,
        "signal_table": signal_df,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "impute_values": impute_values,
        "encoders": encoders,
        "card_freq": card_freq,
        "feature_names": feature_names,
        "missing_rule": {
            "safe_threshold_percent": 25,
            "drop_threshold_percent": 75,
            "effect_threshold": 0.10,
        },
    }
    joblib.dump(artifact, output_path)
    print(f"[preprocessing] saved artifact: {output_path}")
    print(f"[preprocessing] features: {len(feature_names)}")
    print(f"[preprocessing] train/val/test: {len(train_df)}/{len(val_df)}/{len(test_df)}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--output", default="reports/preprocessing.joblib")
    args = parser.parse_args()
    fit_and_save(args.raw_dir, args.output)


if __name__ == "__main__":
    main()
