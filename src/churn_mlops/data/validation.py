"""Pandera contracts for the original Telco dataset and monthly batches."""

import csv
from datetime import date
from io import StringIO
import json
from pathlib import Path

import pandas as pd
import pandera.pandas as pa
from pandera.errors import SchemaErrors

YES_NO = ("No", "Yes")
INTERNET_ADD_ON = ("No", "Yes", "No internet service")
V1_SCHEMA = Path("configs/schema_v1.json")
MONTHLY_CHURN = {"No": 0, "Yes": 1, "0": 0, "1": 1}


class DataQualityError(ValueError):
    def __init__(self, issues: list[dict], row_count: int | None = None):
        super().__init__("CSV failed data quality checks")
        self.issues = issues
        self.row_count = row_count


def _categories(*values: str) -> pa.Column:
    return pa.Column(str, pa.Check.isin(values))


def _nonempty() -> pa.Column:
    return pa.Column(str, pa.Check.str_matches(r"^\S(?:.*\S)?$"))


def _nonnegative(dtype: type, nullable: bool = False) -> pa.Column:
    checks = [pa.Check.ge(0)]
    if dtype is float:
        checks.append(pa.Check.le(float("1.7976931348623157e308")))
    return pa.Column(dtype, checks, coerce=True, nullable=nullable)


def _training_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "customerID": _nonempty(),
            "gender": _categories("Female", "Male"),
            "SeniorCitizen": pa.Column(int, pa.Check.isin([0, 1]), coerce=True),
            "Partner": _categories(*YES_NO),
            "Dependents": _categories(*YES_NO),
            "tenure": _nonnegative(int),
            "PhoneService": _categories(*YES_NO),
            "MultipleLines": _categories(*YES_NO, "No phone service"),
            "InternetService": _categories("DSL", "Fiber optic", "No"),
            **{name: _categories(*INTERNET_ADD_ON) for name in (
                "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies",
            )},
            "Contract": _categories("Month-to-month", "One year", "Two year"),
            "PaperlessBilling": _categories(*YES_NO),
            "PaymentMethod": _categories(
                "Electronic check", "Mailed check", "Bank transfer (automatic)",
                "Credit card (automatic)",
            ),
            "MonthlyCharges": _nonnegative(float),
            "TotalCharges": _nonnegative(float, nullable=True),
            "Churn": _categories(*YES_NO),
        },
        checks=pa.Check(
            lambda frame: frame["TotalCharges"].notna() | frame["tenure"].eq(0),
            name="missing_total_charges_only_at_zero_tenure",
            ignore_na=False,
        ),
        strict=True,
        unique=["customerID"],
    )


def feature_definition(path: Path) -> dict[str, str]:
    definition = json.loads(path.read_text(encoding="utf-8"))
    columns = definition.get("features") if isinstance(definition, dict) else None
    if (
        not isinstance(columns, dict) or len(columns) != 11
        or set(columns) & {"customer_id", "snapshot_date", "Churn", "label_source"}
        or any(not name.strip() or kind not in ("categorical", "integer", "number")
               for name, kind in columns.items())
    ):
        raise ValueError("schema_v1.json must define exactly 11 feature names and types")
    return columns


def _labels_schema(period: date) -> pa.DataFrameSchema:
    columns = {
        "customer_id": _nonempty(),
        "snapshot_date": pa.Column(str, checks=[
            pa.Check.str_matches(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"),
            pa.Check(
                lambda series: pd.to_datetime(series, format="%Y-%m-%d", errors="coerce")
                .dt.strftime("%Y-%m").eq(period.isoformat()[:7]),
                name="valid_date_in_batch_month",
            ),
        ]),
        "Churn": pa.Column(int, pa.Check.isin([0, 1]), coerce=True),
        "label_source": pa.Column(str, pa.Check.isin(["actual", "synthetic"]), required=False),
    }
    return pa.DataFrameSchema(columns, strict=True, unique=["customer_id", "snapshot_date"])


def _features_schema(features: dict[str, str]) -> pa.DataFrameSchema:
    columns = {}
    charge_rule = "TotalCharges" in features and "tenure" in features
    for name, dtype in features.items():
        if dtype == "categorical":
            columns[name] = _nonempty()
        else:
            numerical_type = int if dtype == "integer" else float
            columns[name] = pa.Column(
                numerical_type,
                coerce=True,
                nullable=charge_rule and name == "TotalCharges",
                checks=pa.Check(
                    lambda series: series.abs().le(float("1.7976931348623157e308")),
                    name="finite_number",
                ),
            )
    columns["Churn"] = pa.Column(str, pa.Check.isin(list(MONTHLY_CHURN)), required=False)
    checks = None
    if charge_rule:
        checks = pa.Check(
            lambda frame: frame["TotalCharges"].notna() | frame["tenure"].eq(0),
            name="missing_total_charges_only_at_zero_tenure",
            ignore_na=False,
        )
    return pa.DataFrameSchema(columns, checks=checks, strict="filter")


def _read_csv(payload: bytes) -> pd.DataFrame:
    try:
        source = StringIO(payload.decode("utf-8-sig"), newline="")
        reader = csv.reader(source, strict=True)
        header = next(reader, [])
        if not header or len(set(header)) != len(header) or any(not field.strip() for field in header):
            raise DataQualityError([{"check": "missing_or_duplicate_header"}])
        rows = []
        for row in reader:
            if not row:
                continue
            if len(row) != len(header):
                raise DataQualityError([{"check": "field_count_mismatch"}])
            rows.append(row)
    except (UnicodeDecodeError, csv.Error) as error:
        raise DataQualityError([{"check": "invalid_utf8_or_csv"}]) from error
    if not rows:
        raise DataQualityError([{"check": "nonempty_data"}], 0)
    return pd.DataFrame(rows, columns=header)


def validate_csv(
    payload: bytes, kind: str, period: date | None = None, features: dict[str, str] | None = None,
) -> pd.DataFrame:
    frame = _read_csv(payload)
    if kind == "training":
        schema = _training_schema()
    else:
        if period is None or (kind == "features" and features is None):
            raise ValueError("monthly validation requires the batch month and feature schema")
        schema = _labels_schema(period) if kind == "labels" else _features_schema(features)
    if kind in ("training", "features") and "TotalCharges" in frame:
        charges = frame["TotalCharges"]
        frame["TotalCharges"] = charges.mask(charges.str.strip().eq(""))
    try:
        validated = schema.validate(frame, lazy=True)
    except SchemaErrors as error:
        counts = error.failure_cases["check"].value_counts(dropna=False)
        issues = [{"check": str(check), "count": int(count)} for check, count in counts.items()]
        raise DataQualityError(issues, len(frame)) from error
    if kind == "features" and "Churn" in validated:
        validated["Churn"] = validated["Churn"].map(MONTHLY_CHURN).astype("int64")
    return validated
