"""HTTP contracts for CatBoost V1 predictions."""

from datetime import date, datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

NonEmptyText = Annotated[
    str, StringConstraints(strict=True, min_length=1, max_length=128, pattern=r"^\S(?:.*\S)?$")
]
NonNegativeCharge = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]
Tenure = Annotated[int, Field(strict=True, ge=0, le=2**63 - 1)]
BinaryInteger = Annotated[int, Field(strict=True, ge=0, le=1)]

LOG_FIELDS = {"customer_id", "snapshot_date"}


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenure: Tenure
    MonthlyCharges: NonNegativeCharge
    TotalCharges: NonNegativeCharge | None
    Contract: NonEmptyText
    InternetService: Literal["DSL", "Fiber optic"]
    PaymentMethod: NonEmptyText
    PaperlessBilling: NonEmptyText
    OnlineSecurity: NonEmptyText
    TechSupport: NonEmptyText
    SeniorCitizen: BinaryInteger
    Dependents: NonEmptyText
    customer_id: NonEmptyText | None = None
    snapshot_date: date | None = None

    @model_validator(mode="after")
    def check_total_charges(self):
        if self.TotalCharges is None and self.tenure != 0:
            raise ValueError("TotalCharges can be null only when tenure is zero")
        return self


class ModelVersion(BaseModel):
    model_name: str
    model_version: str


class ModelInfo(ModelVersion):
    model_uri: str
    run_id: str
    schema_version: str
    threshold: float
    features: list[str]


class PredictionResponse(ModelVersion):
    prediction_id: UUID
    predicted_at: datetime
    probability: float
    prediction: Literal[0, 1]
