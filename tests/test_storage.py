import pandas as pd
from sqlalchemy import func, select

from bank_deposito.storage import (
    clean_customers,
    ingest_csv,
    load_clean_customers,
    make_engine,
    pipeline_runs,
    raw_customers,
    rejected_rows,
)
from test_cleaning import base_row


def test_storage_ingest_is_idempotent(tmp_path):
    csv_path = tmp_path / "bank.csv"
    pd.DataFrame([base_row(), base_row(), base_row(age="50", y="yes")]).to_csv(
        csv_path, index=False, sep=";"
    )
    database_url = f"sqlite:///{tmp_path / 'bank.db'}"
    first = ingest_csv(csv_path, database_url)
    second = ingest_csv(csv_path, database_url)
    engine = make_engine(database_url)
    with engine.connect() as connection:
        counts = {
            "raw": connection.scalar(select(func.count()).select_from(raw_customers)),
            "clean": connection.scalar(select(func.count()).select_from(clean_customers)),
            "rejected": connection.scalar(select(func.count()).select_from(rejected_rows)),
            "runs": connection.scalar(select(func.count()).select_from(pipeline_runs)),
        }
    assert first["status"] == "completed"
    assert second["status"] == "skipped_existing"
    assert counts == {"raw": 3, "clean": 2, "rejected": 1, "runs": 2}
    assert len(load_clean_customers(database_url)) == 2
