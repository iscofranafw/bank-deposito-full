"""Skema request dan response API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    customer_id: str | None = Field(default=None, max_length=128)
    age: int = Field(ge=10, le=120)
    job: str
    marital: str
    education: str
    default: str
    housing: str
    loan: str
    contact: str
    month: str
    day_of_week: str
    campaign: int = Field(ge=1, le=100)
    pdays: int = Field(ge=0, le=999)
    previous: int = Field(ge=0, le=100)
    poutcome: str
    emp_var_rate: float = Field(alias="emp.var.rate", ge=-10, le=10)
    cons_price_idx: float = Field(alias="cons.price.idx", ge=80, le=110)
    cons_conf_idx: float = Field(alias="cons.conf.idx", ge=-80, le=20)
    euribor3m: float = Field(ge=0, le=10)
    nr_employed: float = Field(alias="nr.employed", ge=4000, le=6000)

    model_config = {
        "populate_by_name": True,
        "json_schema_extra": {
            "examples": [
                {
                    "customer_id": "contoh-001",
                    "age": 42,
                    "job": "admin.",
                    "marital": "married",
                    "education": "university.degree",
                    "default": "no",
                    "housing": "yes",
                    "loan": "no",
                    "contact": "cellular",
                    "month": "may",
                    "day_of_week": "mon",
                    "campaign": 1,
                    "pdays": 999,
                    "previous": 0,
                    "poutcome": "nonexistent",
                    "emp.var.rate": 1.1,
                    "cons.price.idx": 93.994,
                    "cons.conf.idx": -36.4,
                    "euribor3m": 4.857,
                    "nr.employed": 5191,
                }
            ]
        },
    }

    def to_payload(self) -> dict[str, Any]:
        return self.model_dump(by_alias=True)


class PredictResponse(BaseModel):
    customer_id: str | None = None
    probability: float
    label: Literal["berpeluang_ambil_deposito", "peluang_rendah"]
    threshold: float
    model_name: str
    model_version: str


class AgentRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    customer: PredictRequest | None = None


class SourceCitation(BaseModel):
    publisher: str
    title: str
    url: str
    chunk_id: str
    page: int | None = None
    score: float
    excerpt: str


class AgentResponse(BaseModel):
    status: str
    route: Literal["help", "prediction", "retrieval", "prediction_and_retrieval", "unknown", "refused"]
    answer: str
    prediction: PredictResponse | None = None
    sources: list[SourceCitation] = []
    tools_used: list[str] = []
    llm_provider: str = "none"
    llm_model: str | None = None
    llm_used: bool = False
    gemini_used: bool = False
    confidence_level: float | None = Field(default=None, ge=0, le=1)
    confidence_label: Literal["Rendah", "Sedang", "Tinggi"] | None = None
    confidence_threshold: float = Field(default=0.55, ge=0, le=1)
    chat_log_id: str | None = None
