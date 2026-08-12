"""Pydantic schemas for churn prediction API."""
from pydantic import BaseModel, Field
from typing import Literal


class CustomerInput(BaseModel):
    gender: Literal["Male", "Female"] = Field(..., json_schema_extra={"example": "Female"})
    SeniorCitizen: int = Field(..., ge=0, le=1, json_schema_extra={"example": 0})
    Partner: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "No"})
    Dependents: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "No"})
    tenure: int = Field(..., ge=0, le=100, json_schema_extra={"example": 2})
    PhoneService: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "Yes"})
    MultipleLines: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "No"})
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(..., json_schema_extra={"example": "DSL"})
    OnlineSecurity: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "No"})
    OnlineBackup: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "Yes"})
    DeviceProtection: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "No"})
    TechSupport: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "No"})
    StreamingTV: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "No"})
    StreamingMovies: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "No"})
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(..., json_schema_extra={"example": "Month-to-month"})
    PaperlessBilling: Literal["Yes", "No"] = Field(..., json_schema_extra={"example": "Yes"})
    PaymentMethod: Literal["Electronic check", "Mailed check", "Bank transfer", "Credit card"] = Field(..., json_schema_extra={"example": "Electronic check"})
    MonthlyCharges: float = Field(..., ge=0, le=200, json_schema_extra={"example": 70.0})


class PredictionOutput(BaseModel):
    churn_prediction: bool
    churn_probability: float
    risk_level: str


class HealthCheck(BaseModel):
    status: str
    model_loaded: bool
