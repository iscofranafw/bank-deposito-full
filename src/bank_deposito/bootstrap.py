"""Bootstrap otomatis agar clean clone siap hanya dengan Docker Compose.

Bootstrap menyiapkan dataset resmi UCI, pipeline PostgreSQL, training dan
registry MLflow, serta index RAG. Setiap tahap memeriksa hasil yang sudah ada
lebih dulu. Deployment lama yang sudah lengkap karena itu dilewati tanpa
training ulang dan tanpa versi registry baru.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import func, inspect, select

from .rag import ingest_sources, load_retriever
from .storage import (
    clean_customers,
    file_sha256,
    ingest_csv,
    load_clean_customers,
    make_engine,
    pipeline_runs,
    raw_customers,
    rejected_rows,
)
from .training import train_models

DATASET_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
DATASET_PAGE = "https://archive.ics.uci.edu/dataset/222/bank+marketing"
DATASET_DOI = "10.24432/C5K306"
DATASET_CSV_SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"
EXPECTED_COLUMNS = [
    "age",
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "day_of_week",
    "duration",
    "campaign",
    "pdays",
    "previous",
    "poutcome",
    "emp.var.rate",
    "cons.price.idx",
    "cons.conf.idx",
    "euribor3m",
    "nr.employed",
    "y",
]
EXPECTED_ROWS = 41188


def extract_dataset_csv(archive_bytes: bytes) -> bytes:
    """Ambil bank-additional-full.csv dari zip UCI yang bersarang."""
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as outer:
        names = outer.namelist()
        if "bank-additional/bank-additional-full.csv" in names:
            return outer.read("bank-additional/bank-additional-full.csv")
        if "bank-additional.zip" not in names:
            raise ValueError("bank-additional.zip tidak ditemukan di arsip UCI")
        inner_bytes = outer.read("bank-additional.zip")
    with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner:
        return inner.read("bank-additional/bank-additional-full.csv")


def validate_dataset_bytes(content: bytes) -> dict[str, Any]:
    digest = hashlib.sha256(content).hexdigest()
    if digest != DATASET_CSV_SHA256:
        raise ValueError(f"Checksum dataset tidak cocok: {digest}")
    text = content.decode("utf-8-sig")
    reader = csv.reader(io.StringIO(text), delimiter=";")
    header = [column.strip().strip('"') for column in next(reader)]
    rows = sum(1 for row in reader if row)
    if header != EXPECTED_COLUMNS:
        raise ValueError(f"Skema dataset tidak cocok: {header}")
    if rows != EXPECTED_ROWS:
        raise ValueError(f"Jumlah baris dataset tidak cocok: {rows}")
    return {"sha256": digest, "rows": rows, "columns": header}


def ensure_dataset(path: str | Path, url: str = DATASET_URL) -> dict[str, Any]:
    path = Path(path)
    if path.exists():
        validation = validate_dataset_bytes(path.read_bytes())
        return {"status": "skipped_existing", "path": str(path), **validation}

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "BankDepositoFinalProject/1.0"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        archive_bytes = response.read()
    content = extract_dataset_csv(archive_bytes)
    validation = validate_dataset_bytes(content)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(content)
    temporary.replace(path)
    return {
        "status": "downloaded",
        "path": str(path),
        "source_url": url,
        "source_page": DATASET_PAGE,
        "doi": DATASET_DOI,
        **validation,
    }


def _table_count(connection: Any, table: Any, source_sha256: str) -> int:
    return int(
        connection.scalar(
            select(func.count())
            .select_from(table)
            .where(table.c.source_sha256 == source_sha256)
        )
        or 0
    )


def pipeline_status(database_url: str, source_sha256: str) -> dict[str, Any]:
    engine = make_engine(database_url)
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    required = {"raw_customers", "clean_customers", "rejected_rows", "pipeline_runs"}
    if not required.issubset(tables):
        return {"ready": False, "reason": "tabel pipeline belum lengkap"}
    with engine.connect() as connection:
        counts = {
            "raw": _table_count(connection, raw_customers, source_sha256),
            "clean": _table_count(connection, clean_customers, source_sha256),
            "rejected": _table_count(connection, rejected_rows, source_sha256),
            "runs": _table_count(connection, pipeline_runs, source_sha256),
        }
    ready = counts["raw"] == EXPECTED_ROWS and counts["clean"] > 0 and counts["runs"] > 0
    return {"ready": ready, "counts": counts}


def ensure_pipeline(
    dataset_path: str | Path,
    database_url: str,
    report_path: str | Path,
) -> dict[str, Any]:
    source_sha256 = file_sha256(dataset_path)
    before = pipeline_status(database_url, source_sha256)
    if before["ready"]:
        return {"status": "skipped_existing", "source_sha256": source_sha256, **before}
    report = ingest_csv(dataset_path, database_url)
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    after = pipeline_status(database_url, source_sha256)
    if not after["ready"]:
        raise RuntimeError(f"Pipeline selesai tetapi storage belum siap: {after}")
    return {"status": "completed", "report": report, **after}


def wait_for_mlflow(tracking_uri: str, timeout_seconds: int = 180) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            request = urllib.request.Request(
                tracking_uri.rstrip("/") + "/health",
                headers={"User-Agent": "BankDepositoBootstrap/1.0"},
            )
            with urllib.request.urlopen(request, timeout=10) as response:
                if response.status == 200:
                    return
        except Exception as exc:  # MLflow masih start atau migrasi database.
            last_error = exc
        time.sleep(3)
    raise RuntimeError(f"MLflow belum siap dalam {timeout_seconds} detik: {last_error}")


def mlflow_registry_status(
    tracking_uri: str,
    registered_model_name: str = "bank-deposito-champion",
) -> dict[str, Any]:
    try:
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri)
        version = client.get_model_version_by_alias(registered_model_name, "champion")
        experiment = client.get_experiment_by_name("bank-deposito-final-project")
        runs = []
        if experiment is not None:
            runs = client.search_runs(
                [experiment.experiment_id],
                max_results=100,
            )
        return {
            "ready": bool(version and len(runs) >= 4),
            "registered_model": registered_model_name,
            "champion_version": str(version.version) if version else None,
            "alias": "champion",
            "experiment_runs": len(runs),
        }
    except Exception as exc:
        return {"ready": False, "reason": f"{type(exc).__name__}: {exc}"}


def ensure_training(
    database_url: str,
    artifact_dir: str | Path,
    tracking_uri: str,
) -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    artifact_path = artifact_dir / "champion.joblib"
    metadata_path = artifact_dir / "champion_metadata.json"
    wait_for_mlflow(tracking_uri)
    registry = mlflow_registry_status(tracking_uri)
    if artifact_path.exists() and metadata_path.exists() and registry["ready"]:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        return {
            "status": "skipped_existing",
            "artifact_path": str(artifact_path),
            "model_name": metadata.get("model_name"),
            "model_version": metadata.get("model_version"),
            "threshold": metadata.get("threshold"),
            "champion_test": metadata.get("champion_test"),
            "mlflow": registry,
        }

    frame = load_clean_customers(database_url)
    metadata = train_models(
        frame,
        artifact_dir,
        mlflow_tracking_uri=tracking_uri,
    )
    registry_after = mlflow_registry_status(tracking_uri)
    if not registry_after["ready"]:
        raise RuntimeError(f"Training selesai tetapi registry belum siap: {registry_after}")
    return {
        "status": "completed",
        "artifact_path": str(artifact_path),
        "model_name": metadata.get("model_name"),
        "model_version": metadata.get("model_version"),
        "threshold": metadata.get("threshold"),
        "champion_test": metadata.get("champion_test"),
        "mlflow": registry_after,
    }


def ensure_rag(
    manifest_path: str | Path,
    index_path: str | Path,
    report_path: str | Path,
) -> dict[str, Any]:
    index_path = Path(index_path)
    if index_path.exists():
        try:
            retriever = load_retriever(index_path)
            # Index lama yang hanya berisi TF-IDF dibangun ulang satu kali
            # agar deployment lama ikut naik ke hybrid search. Index hybrid
            # yang sudah siap tetap dilewati pada restart berikutnya.
            if retriever.documents and retriever.hybrid_ready:
                return {
                    "status": "skipped_existing",
                    "index_path": str(index_path),
                    "chunks": len(retriever.documents),
                    "retrieval_mode": retriever.retrieval_mode,
                    "hybrid_ready": True,
                    "embedding_model": retriever.embedding_model,
                    "embedding_dim": retriever.embedding_dim,
                }
        except Exception:
            pass
    report = ingest_sources(manifest_path, index_path, report_path)
    return {"status": "completed", "report": report, "chunks": report["chunks"]}


def bootstrap(
    *,
    dataset_path: str | Path,
    database_url: str,
    artifact_dir: str | Path,
    tracking_uri: str,
    manifest_path: str | Path,
    rag_index_path: str | Path,
    data_dir: str | Path,
    dataset_url: str = DATASET_URL,
) -> dict[str, Any]:
    data_dir = Path(data_dir)
    result: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "dataset": ensure_dataset(dataset_path, dataset_url),
    }
    result["pipeline"] = ensure_pipeline(
        dataset_path,
        database_url,
        data_dir / "processed" / "pipeline_report.json",
    )
    result["training"] = ensure_training(database_url, artifact_dir, tracking_uri)
    result["rag"] = ensure_rag(
        manifest_path,
        rag_index_path,
        data_dir / "rag" / "ingest_report.json",
    )
    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    result["status"] = "ready"
    report_path = data_dir / "processed" / "bootstrap_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, default=str) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap Bank Deposito Final Project")
    parser.add_argument(
        "--dataset",
        default=os.getenv("DATASET_PATH", "/app/data/raw/bank-additional-full.csv"),
    )
    parser.add_argument("--dataset-url", default=os.getenv("DATASET_URL", DATASET_URL))
    parser.add_argument("--database-url", default=os.environ["DATABASE_URL"])
    parser.add_argument("--artifact-dir", default=os.getenv("ARTIFACT_DIR", "/app/artifacts"))
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
    )
    parser.add_argument("--manifest", default=os.getenv("RAG_MANIFEST", "/app/docs/sources.json"))
    parser.add_argument(
        "--rag-index",
        default=os.getenv("RAG_INDEX_PATH", "/app/data/rag/index.joblib"),
    )
    parser.add_argument("--data-dir", default=os.getenv("DATA_DIR", "/app/data"))
    args = parser.parse_args()
    result = bootstrap(
        dataset_path=args.dataset,
        database_url=args.database_url,
        artifact_dir=args.artifact_dir,
        tracking_uri=args.mlflow_tracking_uri,
        manifest_path=args.manifest,
        rag_index_path=args.rag_index,
        data_dir=args.data_dir,
        dataset_url=args.dataset_url,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
