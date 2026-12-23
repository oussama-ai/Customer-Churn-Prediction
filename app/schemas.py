from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

YesNo = Literal["Yes", "No"]


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    gender: Literal["Female", "Male"]
    senior_citizen: YesNo
    partner: YesNo
    dependents: YesNo
    tenure_months: int = Field(ge=0, le=72)
    phone_service: YesNo
    multiple_lines: Literal["Yes", "No", "No phone service"]
    internet_service: Literal["DSL", "Fiber optic", "No"]
    online_security: Literal["Yes", "No", "No internet service"]
    online_backup: Literal["Yes", "No", "No internet service"]
    device_protection: Literal["Yes", "No", "No internet service"]
    tech_support: Literal["Yes", "No", "No internet service"]
    streaming_tv: Literal["Yes", "No", "No internet service"]
    streaming_movies: Literal["Yes", "No", "No internet service"]
    contract: Literal["Month-to-month", "One year", "Two year"]
    paperless_billing: YesNo
    payment_method: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]
    monthly_charges: float = Field(ge=0, le=1000)
    total_charges: float = Field(ge=0, le=100000)

    @model_validator(mode="after")
    def validate_service_options(self) -> CustomerFeatures:
        if self.phone_service == "No" and self.multiple_lines != "No phone service":
            raise ValueError("multiple_lines must be 'No phone service' when phone_service is 'No'")
        if self.phone_service == "Yes" and self.multiple_lines == "No phone service":
            raise ValueError("multiple_lines cannot be 'No phone service' when phone_service is 'Yes'")

        internet_options = (
            self.online_security,
            self.online_backup,
            self.device_protection,
            self.tech_support,
            self.streaming_tv,
            self.streaming_movies,
        )
        if self.internet_service == "No" and any(
            option != "No internet service" for option in internet_options
        ):
            raise ValueError(
                "Internet-dependent services must be 'No internet service' when internet_service is 'No'"
            )
        if self.internet_service != "No" and any(
            option == "No internet service" for option in internet_options
        ):
            raise ValueError(
                "Internet-dependent services cannot be 'No internet service' when internet is provided"
            )
        return self

    def to_model_features(self) -> dict[str, str | int | float]:
        return {
            "Gender": self.gender,
            "Senior Citizen": self.senior_citizen,
            "Partner": self.partner,
            "Dependents": self.dependents,
            "Tenure Months": self.tenure_months,
            "Phone Service": self.phone_service,
            "Multiple Lines": self.multiple_lines,
            "Internet Service": self.internet_service,
            "Online Security": self.online_security,
            "Online Backup": self.online_backup,
            "Device Protection": self.device_protection,
            "Tech Support": self.tech_support,
            "Streaming TV": self.streaming_tv,
            "Streaming Movies": self.streaming_movies,
            "Contract": self.contract,
            "Paperless Billing": self.paperless_billing,
            "Payment Method": self.payment_method,
            "Monthly Charges": self.monthly_charges,
            "Total Charges": self.total_charges,
        }


class PredictionResponse(BaseModel):
    prediction: YesNo
    probability: float = Field(ge=0, le=1)
    model_version: str
