"""Внешний контракт сервиса. Валидация выполняется до инференса."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

EXAMPLE = {
    "tenure_months": 3,
    "monthly_charges": 89.4,
    "total_charges": 268.2,
    "contract_type": "month-to-month",
    "internet_service": "fiber",
    "payment_method": "electronic_check",
    "num_support_calls": 4,
    "has_tech_support": 0,
    "is_senior": 0,
    "avg_monthly_gb": 61.3,
}


class Customer(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, json_schema_extra={"examples": [EXAMPLE]}
    )
    customer_id: str | None = Field(
        default=None, min_length=1, max_length=128, description="Ключ маршрутизации"
    )
    tenure_months: int = Field(ge=0, le=200, description="Стаж клиента в месяцах")
    monthly_charges: float = Field(ge=0, le=1000)
    total_charges: float | None = Field(default=None, ge=0)
    contract_type: Literal["month-to-month", "one_year", "two_year"]
    internet_service: Literal["fiber", "dsl", "none"]
    payment_method: Literal["electronic_check", "mailed_check", "bank_transfer", "credit_card"]
    num_support_calls: int = Field(ge=0, le=100)
    has_tech_support: int = Field(ge=0, le=1)
    is_senior: int = Field(ge=0, le=1)
    avg_monthly_gb: float = Field(ge=0, le=5000)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [{"items": [EXAMPLE]}]})
    items: list[Customer] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    churn_probability: float = Field(ge=0, le=1)
    churn: Literal[0, 1]
    threshold: float
    model_version: str
    model_variant: Literal["champion", "challenger"]


class BatchPrediction(BaseModel):
    count: int
    predictions: list[Prediction]


class Contribution(BaseModel):
    feature: str
    contribution: float


class Explanation(Prediction):
    method: Literal["linear_contribution", "global_importance"]
    top_features: list[Contribution]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_version: str | None = None
    canary_share: float = 0.0
    challenger_version: str | None = None
