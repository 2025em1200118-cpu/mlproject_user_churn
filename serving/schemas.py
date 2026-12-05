"""Pydantic request / response schemas for the churn API.

Validation philosophy
---------------------
* HARD reject (HTTP 422) anything that is structurally wrong or physically
  impossible: wrong types, unknown fields, negative tenure/charges, absurd
  magnitudes, empty strings, empty batches.
* SOFT accept things the model can handle safely, and report them back in
  ``warnings``: missing optional values (imputed by the train-fitted imputer),
  categories never seen in training (encoded as all-zeros by the one-hot
  encoder), and values outside the training range (clipped).
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Category = Field(default=None, min_length=1, max_length=64)


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(
        extra="forbid",  # unknown keys -> 422 (catches typos such as "tenur")
        str_strip_whitespace=True,
        json_schema_extra={
            "example": {
                "customerID": "7590-VHVEG",
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 1,
                "PhoneService": "No",
                "MultipleLines": "No phone service",
                "InternetService": "DSL",
                "OnlineSecurity": "No",
                "OnlineBackup": "Yes",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "No",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 29.85,
                "TotalCharges": 29.85,
            }
        },
    )

    customerID: str = Field(..., min_length=1, max_length=64)

    # Numerics: hard physical bounds; soft outliers are clipped by the pipeline
    tenure: float | None = Field(default=None, ge=0, le=1200, description="Months as customer")
    MonthlyCharges: float | None = Field(default=None, ge=0, le=100_000)
    TotalCharges: float | None = Field(default=None, ge=0, le=10_000_000)
    SeniorCitizen: Literal[0, 1] | None = None

    # Categoricals: free strings so unseen values degrade gracefully
    gender: str | None = Category
    Partner: str | None = Category
    Dependents: str | None = Category
    PhoneService: str | None = Category
    MultipleLines: str | None = Category
    InternetService: str | None = Category
    OnlineSecurity: str | None = Category
    OnlineBackup: str | None = Category
    DeviceProtection: str | None = Category
    TechSupport: str | None = Category
    StreamingTV: str | None = Category
    StreamingMovies: str | None = Category
    Contract: str | None = Category
    PaperlessBilling: str | None = Category
    PaymentMethod: str | None = Category

    @field_validator("tenure", "MonthlyCharges", "TotalCharges", mode="before")
    @classmethod
    def reject_bool_and_nan(cls, v):
        # bool is a subclass of int in Python - don't silently accept true/false
        if isinstance(v, bool):
            raise ValueError("boolean is not a valid number")
        if isinstance(v, float) and v != v:  # NaN
            return None
        return v


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: list[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class PredictionResponse(BaseModel):
    customerID: str
    churn_probability: float = Field(..., ge=0, le=1)
    churn_prediction: int = Field(..., description="1 = likely to churn")
    threshold: float
    risk_band: Literal["low", "medium", "high"]
    model_version: str
    source: Literal["model", "fallback"]
    warnings: list[str] = []


class BatchResponse(BaseModel):
    predictions: list[PredictionResponse]
    n_records: int
    latency_ms: float


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None
    model_version: str | None
    fallback_available: bool
    uptime_seconds: float
