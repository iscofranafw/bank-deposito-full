import numpy as np
import pandas as pd

from bank_deposito.cleaning import BankDepositCleaner


def base_row(**overrides):
    row = {
        "age": "42",
        "job": "admin.",
        "marital": "married",
        "education": "university.degree",
        "default": "no",
        "housing": "yes",
        "loan": "no",
        "contact": "cellular",
        "month": "may",
        "day_of_week": "mon",
        "duration": "261",
        "campaign": "1",
        "pdays": "999",
        "previous": "0",
        "poutcome": "nonexistent",
        "emp.var.rate": "1.1",
        "cons.price.idx": "93.994",
        "cons.conf.idx": "-36.4",
        "euribor3m": "4.857",
        "nr.employed": "5191",
        "y": "no",
    }
    row.update(overrides)
    return row


def synthetic_frame(rows=900):
    rng = np.random.default_rng(42)
    age = rng.integers(18, 80, rows)
    previous = rng.integers(0, 5, rows)
    poutcome = rng.choice(["nonexistent", "failure", "success"], rows, p=[0.7, 0.2, 0.1])
    euribor = rng.normal(3, 1.5, rows).clip(0.5, 5)
    score = (poutcome == "success") * 1.8 + previous * 0.25 - euribor * 0.35 + rng.normal(0, 0.8, rows)
    label = (score > 0.2).astype(int)
    return pd.DataFrame(
        {
            "age": age,
            "job": rng.choice(["admin.", "blue-collar", "technician", "retired", "student"], rows),
            "marital": rng.choice(["married", "single", "divorced"], rows),
            "education": rng.choice(["university.degree", "high.school", "basic.9y", "unknown"], rows),
            "default": rng.choice(["no", "unknown"], rows, p=[0.9, 0.1]),
            "housing": rng.choice(["yes", "no", "unknown"], rows),
            "loan": rng.choice(["no", "yes", "unknown"], rows),
            "contact": rng.choice(["cellular", "telephone"], rows),
            "month": rng.choice(["may", "jun", "jul", "aug", "oct"], rows),
            "day_of_week": rng.choice(["mon", "tue", "wed", "thu", "fri"], rows),
            "campaign": rng.integers(1, 6, rows),
            "pdays": np.where(previous == 0, 999, rng.integers(1, 30, rows)),
            "previous": previous,
            "poutcome": poutcome,
            "emp.var.rate": rng.normal(0, 1.5, rows).clip(-3, 2),
            "cons.price.idx": rng.normal(93.5, 0.8, rows).clip(92, 95),
            "cons.conf.idx": rng.normal(-40, 5, rows).clip(-50, -25),
            "euribor3m": euribor,
            "nr.employed": rng.normal(5150, 80, rows).clip(4950, 5250),
            "y": np.where(label == 1, "yes", "no"),
            "label": label,
        }
    )


def test_cleaning_drops_duration_dedupes_and_rejects_bad_rows():
    frame = pd.DataFrame(
        [
            base_row(),
            base_row(),
            base_row(age="bukan angka"),
            base_row(job="pekerjaan ajaib"),
            base_row(age="43", **{"emp.var.rate": "1,1"}),
        ]
    )
    result = BankDepositCleaner(frame).clean()
    assert result.report["rows_in"] == 5
    assert result.report["rows_clean"] == 2
    assert result.report["rows_rejected"] == 3
    assert result.report["duplicates_removed"] == 1
    assert result.report["dropped_leakage_columns"] == ["duration"]
    assert "duration" not in result.clean.columns
    assert any("lama telepon tidak digunakan" in warning for warning in result.report["warnings"])
    reasons = " ".join(result.rejected["rejection_reason"])
    assert "Data sama persis" in reasons
    assert "pilihan yang tidak dikenali" in reasons
