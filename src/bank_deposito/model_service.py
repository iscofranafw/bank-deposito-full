"""Layanan prediksi dari artifact champion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from .cleaning import clean_prediction_payload
from .schema import FEATURE_COLUMNS


class ModelService:
    def __init__(self, model_path: str | Path):
        self.model_path = Path(model_path)
        self.bundle: dict[str, Any] | None = None
        if self.model_path.exists():
            self.bundle = joblib.load(self.model_path)

    @property
    def loaded(self) -> bool:
        return self.bundle is not None

    @property
    def model_name(self) -> str | None:
        return str(self.bundle["model_name"]) if self.bundle else None

    @property
    def model_version(self) -> str | None:
        return str(self.bundle["model_version"]) if self.bundle else None

    @property
    def threshold(self) -> float | None:
        return float(self.bundle["threshold"]) if self.bundle else None

    @property
    def metadata(self) -> dict[str, Any]:
        return dict(self.bundle.get("metadata", {})) if self.bundle else {}

    def predict_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self.bundle:
            raise RuntimeError("Layanan pemeriksaan nasabah sedang belum siap. Coba lagi nanti.")
        cleaned = clean_prediction_payload(payload)
        return self.predict_cleaned(cleaned, customer_id=payload.get("customer_id"))

    def predict_cleaned(
        self, cleaned: dict[str, Any], *, customer_id: str | None = None
    ) -> dict[str, Any]:
        if not self.bundle:
            raise RuntimeError("Layanan pemeriksaan nasabah sedang belum siap. Coba lagi nanti.")
        frame = pd.DataFrame([{column: cleaned[column] for column in FEATURE_COLUMNS}])
        probability = float(self.bundle["pipeline"].predict_proba(frame)[0, 1])
        threshold = float(self.bundle["threshold"])
        label = "berpeluang_ambil_deposito" if probability >= threshold else "peluang_rendah"
        return {
            "customer_id": customer_id or cleaned.get("customer_id"),
            "probability": probability,
            "label": label,
            "threshold": threshold,
            "model_name": self.bundle["model_name"],
            "model_version": self.bundle["model_version"],
        }

    def predict_frame(self, frame: pd.DataFrame) -> list[dict[str, Any]]:
        if not self.bundle:
            raise RuntimeError("Layanan pemeriksaan nasabah sedang belum siap. Coba lagi nanti.")
        if frame.empty:
            return []
        probabilities = self.bundle["pipeline"].predict_proba(
            frame[FEATURE_COLUMNS]
        )[:, 1]
        threshold = float(self.bundle["threshold"])
        results: list[dict[str, Any]] = []
        for (_, row), probability_value in zip(frame.iterrows(), probabilities):
            probability = float(probability_value)
            results.append(
                {
                    "customer_id": row.get("customer_id"),
                    "row_number": int(row.get("_row_number", 0)) or None,
                    "probability": probability,
                    "label": (
                        "berpeluang_ambil_deposito"
                        if probability >= threshold
                        else "peluang_rendah"
                    ),
                    "threshold": threshold,
                    "model_name": self.bundle["model_name"],
                    "model_version": self.bundle["model_version"],
                }
            )
        return results
