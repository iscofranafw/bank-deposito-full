"""CLI pipeline ingestion Bank Deposito."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .storage import ingest_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest dan bersihkan dataset Bank Deposito")
    parser.add_argument("--input", required=True, help="Path CSV mentah")
    parser.add_argument(
        "--database-url",
        default=os.getenv("DATABASE_URL", "sqlite:///data/bank_deposito.db"),
    )
    parser.add_argument("--report", default="data/processed/pipeline_report.json")
    args = parser.parse_args()

    report = ingest_csv(args.input, args.database_url)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
