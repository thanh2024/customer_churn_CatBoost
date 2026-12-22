"""Prepare the feature matrix and stratified holdout for Telco CatBoost V1."""

import math

import pandas as pd


def prepare_features(frame: pd.DataFrame, features: dict[str, str]) -> pd.DataFrame:
    """Project model features in schema order and apply deterministic conversions."""
    data = frame.loc[:, list(features)].copy()
    zero_tenure = data["tenure"].eq(0)
    data.loc[zero_tenure & data["TotalCharges"].isna(), "TotalCharges"] = 0
    if data.isna().any().any():
        raise ValueError("Missing feature values after V1 preprocessing")
    dtype = {"integer": "int64", "number": "float64", "categorical": str}
    return data.astype({name: dtype[kind] for name, kind in features.items()})


def prepare_training(payload: bytes, schema: dict) -> tuple[pd.DataFrame, pd.Series]:
    from churn_mlops.data.validation import validate_csv

    raw = validate_csv(payload, "training")
    cohort = schema["cohort"]
    eligible = raw.loc[raw[cohort["column"]].isin(cohort["allowed"])]
    target = schema["target"]
    labels = eligible[target["column"]].map(target["mapping"])
    if labels.isna().any() or set(labels.unique()) != {0, 1}:
        raise ValueError("Expected both mapped binary churn labels in the training cohort")
    return prepare_features(eligible, schema["features"]), labels.astype("int64")


def stratified_partitions(
    labels: pd.Series, seed: int, validation_fraction: float, test_fraction: float,
) -> dict:
    """Use source row indices so splits can be recreated without storing customer IDs."""
    from sklearn.model_selection import train_test_split

    validation_count = math.ceil(len(labels) * validation_fraction)
    test_count = math.ceil(len(labels) * test_fraction)
    training, holdout = train_test_split(
        labels.index.to_numpy(), test_size=validation_count + test_count,
        stratify=labels, random_state=seed,
    )
    validation, test = train_test_split(
        holdout, test_size=test_count, stratify=labels.loc[holdout], random_state=seed,
    )
    return {"train": training, "validation": validation, "test": test}
