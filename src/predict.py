"""Run fraud predictions with the saved model and preprocessing artifacts.

Examples from the repository root:

    python -m src.predict --input data/processed/test_clean.csv --limit 1
    python -m src.predict --input transactions.csv --output reports/predictions.csv

The first command is useful for a quick smoke test. A raw transaction CSV is
also supported; missing raw columns are filled and transformed using the
preprocessing state learned from the training data.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from .preprocessing import encode_apply, feature_engineering_apply, impute_apply


def load_artifacts(
    model_path: str | Path = "reports/fraud_model.joblib",
    preprocessing_path: str | Path = "reports/preprocessing.joblib",
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load and validate the model/preprocessing artifact pair."""
    model_artifact = joblib.load(model_path)
    preprocessing_artifact = joblib.load(preprocessing_path)

    model_features = list(model_artifact["feature_names"])
    preprocessing_features = list(preprocessing_artifact["feature_names"])
    if model_features != preprocessing_features:
        raise ValueError(
            "Model and preprocessing feature schemas do not match: "
            f"model={len(model_features)}, preprocessing={len(preprocessing_features)}"
        )
    return model_artifact, preprocessing_artifact


def _ensure_raw_columns(
    data: pd.DataFrame,
    preprocessing_artifact: Dict[str, Any],
) -> pd.DataFrame:
    """Add absent raw columns so a partial input can be processed safely."""
    result = data.copy()
    for column in preprocessing_artifact["raw_columns"]:
        if column not in result.columns:
            result[column] = np.nan
    return result


def preprocess_raw(
    data: pd.DataFrame,
    preprocessing_artifact: Dict[str, Any],
) -> pd.DataFrame:
    """Apply the same transformations used during model training."""
    result = _ensure_raw_columns(data, preprocessing_artifact)

    # Preserve missingness signals before imputation. Build them in one frame
    # to avoid pandas fragmentation when there are many signal columns.
    missing_flags = pd.DataFrame(
        {
            f"{column}_is_missing": result[column].isna().astype(int)
            for column in preprocessing_artifact["meaningful_cols"]
        },
        index=result.index,
    )
    result = pd.concat([result, missing_flags], axis=1)

    result = result.drop(
        columns=preprocessing_artifact["noise_cols"],
        errors="ignore",
    )

    numeric_cols = preprocessing_artifact["numeric_cols"]
    categorical_cols = preprocessing_artifact["categorical_cols"]

    # CSV input may infer a missing numeric column as object. Coerce it before
    # applying the numeric medians saved during training.
    for column in numeric_cols:
        if column in result.columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")

    impute_apply(result, preprocessing_artifact["impute_values"], numeric_cols, categorical_cols)
    encode_apply(result, preprocessing_artifact["encoders"], categorical_cols)
    # Defragment before feature engineering, which adds three derived columns.
    result = result.copy()
    feature_engineering_apply(result, preprocessing_artifact["card_freq"])

    feature_names = preprocessing_artifact["feature_names"]
    missing_features = [column for column in feature_names if column not in result.columns]
    if missing_features:
        raise ValueError(f"Could not construct features: {missing_features[:10]}")
    return result.loc[:, feature_names]


def prepare_features(
    data: pd.DataFrame,
    preprocessing_artifact: Dict[str, Any],
) -> pd.DataFrame:
    """Use already-processed data when its exact feature schema is present."""
    feature_names = preprocessing_artifact["feature_names"]
    if all(column in data.columns for column in feature_names):
        return data.loc[:, feature_names].copy()
    return preprocess_raw(data, preprocessing_artifact)


def predict_dataframe(
    data: pd.DataFrame,
    model_artifact: Dict[str, Any],
    preprocessing_artifact: Dict[str, Any],
) -> pd.DataFrame:
    """Predict every row and return the input identifiers plus risk fields."""
    features = prepare_features(data, preprocessing_artifact)
    model = model_artifact["model"]
    probability = model.predict_proba(features)[:, 1]
    threshold = float(model_artifact["threshold"])

    result = pd.DataFrame(index=data.index)
    for column in ["TransactionID"]:
        if column in data.columns:
            result[column] = data[column].values
    result["fraud_probability"] = probability
    result["threshold"] = threshold
    result["prediction"] = np.where(probability >= threshold, "Fraud", "Normal")
    result["model"] = model_artifact.get("model_name", "unknown")
    return result.reset_index(drop=True)


def predict_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Load a CSV, predict it, and optionally save the result."""
    model_artifact, preprocessing_artifact = load_artifacts()
    data = pd.read_csv(input_path, nrows=limit)
    predictions = predict_dataframe(data, model_artifact, preprocessing_artifact)
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(output_path, index=False)
        print(f"[predict] saved: {output_path}")
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict fraud risk from a CSV")
    parser.add_argument("--input", required=True, help="Input raw or processed CSV")
    parser.add_argument("--output", help="Optional output CSV")
    parser.add_argument("--limit", type=int, help="Read only the first N rows")
    args = parser.parse_args()

    predictions = predict_file(args.input, args.output, args.limit)
    print(predictions.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
