"""Storage pipeline untuk SQLite lokal dan PostgreSQL Docker."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.engine import Engine

from .cleaning import BankDepositCleaner

metadata = MetaData()

raw_customers = Table(
    "raw_customers",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("source_sha256", String(64), index=True, nullable=False),
    Column("row_number", Integer, nullable=False),
    Column("payload_json", JSON, nullable=False),
)

clean_customers = Table(
    "clean_customers",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("source_sha256", String(64), index=True, nullable=False),
    Column("row_number", Integer, nullable=False),
    Column("label", Integer, nullable=False),
    Column("payload_json", JSON, nullable=False),
)

rejected_rows = Table(
    "rejected_rows",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("source_sha256", String(64), index=True, nullable=False),
    Column("row_number", Integer, nullable=False),
    Column("rejection_reason", String(2000), nullable=False),
    Column("payload_json", JSON, nullable=False),
)

pipeline_runs = Table(
    "pipeline_runs",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("source_name", String(512), nullable=False),
    Column("source_sha256", String(64), index=True, nullable=False),
    Column("status", String(64), nullable=False),
    Column("cleaning_version", String(128), nullable=False),
    Column("rows_in", Integer, nullable=False),
    Column("rows_clean", Integer, nullable=False),
    Column("rows_rejected", Integer, nullable=False),
    Column("report_json", JSON, nullable=False),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("finished_at", DateTime(timezone=True), nullable=False),
)

predictions = Table(
    "predictions",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("source", String(32), nullable=True, index=True),
    Column("batch_id", String(36), nullable=True, index=True),
    Column("customer_id", String(128), nullable=True),
    Column("model_name", String(128), nullable=False),
    Column("model_version", String(128), nullable=False),
    Column("probability", Float, nullable=False),
    Column("label", String(64), nullable=False),
    Column("priority_status", String(64), nullable=True),
    Column("threshold", Float, nullable=False),
    Column("payload_hash", String(64), nullable=True, index=True),
    Column("payload_json", JSON, nullable=False),
    Index("ix_predictions_created_at_id", "created_at", "id"),
)

chat_logs = Table(
    "chat_logs",
    metadata,
    Column("id", String(36), primary_key=True),
    Column("created_at", DateTime(timezone=True), nullable=False, index=True),
    Column("question", Text, nullable=False),
    Column("answer", Text, nullable=False),
    Column("route", String(64), nullable=False, index=True),
    Column("status", String(64), nullable=False, index=True),
    Column("confidence_level", Float, nullable=True),
    Column("confidence_label", String(32), nullable=True),
    Column("confidence_threshold", Float, nullable=False),
    Column("sources_json", JSON, nullable=False),
    Column("tools_used_json", JSON, nullable=False),
    Column("gemini_used", Boolean, nullable=False, default=False),
    Column("prediction_id", String(36), nullable=True, index=True),
    Column("prediction_probability", Float, nullable=True),
    Column("prediction_priority_status", String(64), nullable=True),
    Column("latency_ms", Integer, nullable=True),
    Index("ix_chat_logs_created_at_id", "created_at", "id"),
)


def make_engine(database_url: str) -> Engine:
    connect_args = {"check_same_thread": False} if database_url.startswith("sqlite") else {}
    return create_engine(database_url, future=True, connect_args=connect_args, pool_pre_ping=True)


def init_storage(engine: Engine) -> None:
    metadata.create_all(engine)
    # Migrasi idempoten untuk tabel predictions lama. create_all tidak
    # menambah kolom pada tabel yang sudah ada di PostgreSQL live.
    inspector = inspect(engine)
    if "predictions" not in inspector.get_table_names():
        return
    existing_columns = {
        column["name"] for column in inspector.get_columns("predictions")
    }
    column_types = {
        "source": "VARCHAR(32)",
        "batch_id": "VARCHAR(36)",
        "priority_status": "VARCHAR(64)",
        "payload_hash": "VARCHAR(64)",
    }
    with engine.begin() as connection:
        for column_name, column_type in column_types.items():
            if column_name not in existing_columns:
                connection.execute(
                    text(
                        f"ALTER TABLE predictions ADD COLUMN {column_name} {column_type}"
                    )
                )
        for index_name, columns in {
            "ix_predictions_created_at": "created_at",
            "ix_predictions_source": "source",
            "ix_predictions_batch_id": "batch_id",
            "ix_predictions_payload_hash": "payload_hash",
            "ix_predictions_created_at_id": "created_at, id",
        }.items():
            connection.execute(
                text(
                    f"CREATE INDEX IF NOT EXISTS {index_name} "
                    f"ON predictions ({columns})"
                )
            )


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _payload(row: pd.Series) -> dict[str, Any]:
    return {str(key): _jsonable(value) for key, value in row.to_dict().items()}


def ingest_csv(input_path: str | Path, database_url: str) -> dict[str, Any]:
    """Ingest CSV secara idempoten berdasarkan SHA-256 file."""
    input_path = Path(input_path)
    source_sha256 = file_sha256(input_path)
    result = BankDepositCleaner.from_csv(input_path, require_target=True).clean()
    engine = make_engine(database_url)
    init_storage(engine)
    started_at = datetime.now(timezone.utc)

    with engine.begin() as connection:
        existing = connection.scalar(
            select(func.count())
            .select_from(raw_customers)
            .where(raw_customers.c.source_sha256 == source_sha256)
        )
        already_ingested = bool(existing)
        status = "skipped_existing" if already_ingested else "completed"

        if not already_ingested:
            connection.execute(
                raw_customers.insert(),
                [
                    {
                        "source_sha256": source_sha256,
                        "row_number": int(row["_row_number"]),
                        "payload_json": _payload(row),
                    }
                    for _, row in result.raw.iterrows()
                ],
            )
            if not result.clean.empty:
                connection.execute(
                    clean_customers.insert(),
                    [
                        {
                            "source_sha256": source_sha256,
                            "row_number": int(row["_row_number"]),
                            "label": int(row["label"]),
                            "payload_json": _payload(row),
                        }
                        for _, row in result.clean.iterrows()
                    ],
                )
            if not result.rejected.empty:
                connection.execute(
                    rejected_rows.insert(),
                    [
                        {
                            "source_sha256": source_sha256,
                            "row_number": int(row["_row_number"]),
                            "rejection_reason": str(row["rejection_reason"])[:2000],
                            "payload_json": _payload(row),
                        }
                        for _, row in result.rejected.iterrows()
                    ],
                )

        run_id = str(uuid.uuid4())
        finished_at = datetime.now(timezone.utc)
        report = {
            **result.report,
            "run_id": run_id,
            "source_name": input_path.name,
            "source_sha256": source_sha256,
            "status": status,
            "already_ingested": already_ingested,
        }
        connection.execute(
            pipeline_runs.insert().values(
                id=run_id,
                source_name=input_path.name,
                source_sha256=source_sha256,
                status=status,
                cleaning_version=result.report["cleaning_version"],
                rows_in=result.report["rows_in"],
                rows_clean=result.report["rows_clean"],
                rows_rejected=result.report["rows_rejected"],
                report_json=json.loads(json.dumps(report, default=str)),
                started_at=started_at,
                finished_at=finished_at,
            )
        )
    return report


def load_clean_customers(database_url: str) -> pd.DataFrame:
    engine = make_engine(database_url)
    init_storage(engine)
    with engine.connect() as connection:
        source_sha256 = connection.scalar(
            select(pipeline_runs.c.source_sha256)
            .where(pipeline_runs.c.status.in_(["completed", "skipped_existing"]))
            .order_by(pipeline_runs.c.finished_at.desc())
            .limit(1)
        )
        if not source_sha256:
            raise RuntimeError("Data belum tersedia bersih di storage. Jalankan pipeline dulu.")
        rows = connection.execute(
            select(clean_customers.c.payload_json)
            .where(clean_customers.c.source_sha256 == source_sha256)
            .order_by(clean_customers.c.row_number)
        ).scalars().all()
    return pd.DataFrame(rows)


def _payload_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def record_prediction(
    database_url: str,
    *,
    customer_id: str | None,
    model_name: str,
    model_version: str,
    probability: float,
    label: str,
    threshold: float,
    payload: dict[str, Any],
    source: str = "form",
    batch_id: str | None = None,
) -> str:
    engine = make_engine(database_url)
    init_storage(engine)
    # Payload profil tidak disimpan lagi untuk log operasional. Hash dipakai
    # untuk pelacakan data yang sama, sedangkan payload_json hanya metadata
    # minimal yang aman untuk sumber, batch, file, dan nomor baris.
    minimal_payload: dict[str, Any] = {"_source": source}
    if batch_id:
        minimal_payload["batch_id"] = batch_id
    for key in ("filename", "row_number"):
        if key in payload:
            minimal_payload[key] = payload[key]
    prediction_id = str(uuid.uuid4())
    priority_status = (
        "Prioritas untuk dihubungi"
        if label == "berpeluang_ambil_deposito"
        else "Belum menjadi prioritas"
    )
    with engine.begin() as connection:
        connection.execute(
            predictions.insert().values(
                id=prediction_id,
                created_at=datetime.now(timezone.utc),
                source=source,
                batch_id=batch_id,
                customer_id=customer_id,
                model_name=model_name,
                model_version=model_version,
                probability=probability,
                label=label,
                priority_status=priority_status,
                threshold=threshold,
                payload_hash=_payload_hash(payload),
                payload_json=minimal_payload,
            )
        )
    return prediction_id


SOURCE_LABELS = {
    "form": "Formulir nasabah",
    "assistant": "Asisten Deposito",
    "file_csv": "Berkas CSV",
}


def mask_customer_id(customer_id: str | None) -> str:
    if not customer_id:
        return "Tanpa kode"
    text = str(customer_id)
    if len(text) <= 3:
        return "***" + text
    return "***" + text[-3:]


def load_prediction_history(
    database_url: str,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Ambil log prediksi terbaru tanpa mengekspos payload profil nasabah."""
    bounded_limit = max(1, min(int(limit), 50))
    engine = make_engine(database_url)
    init_storage(engine)
    with engine.connect() as connection:
        rows = connection.execute(
            select(
                predictions.c.id,
                predictions.c.created_at,
                predictions.c.source,
                predictions.c.batch_id,
                predictions.c.customer_id,
                predictions.c.probability,
                predictions.c.label,
                predictions.c.priority_status,
                predictions.c.payload_json,
            )
            .order_by(predictions.c.created_at.desc(), predictions.c.id.desc())
            .limit(bounded_limit)
        ).mappings().all()
    history: list[dict[str, Any]] = []
    for row in rows:
        payload = row["payload_json"] if isinstance(row["payload_json"], dict) else {}
        source = str(row["source"] or payload.get("_source") or "form")
        batch_id = row["batch_id"] or payload.get("batch_id")
        created_at = row["created_at"]
        history.append(
            {
                "id": row["id"],
                "created_at": (
                    created_at.isoformat()
                    if hasattr(created_at, "isoformat")
                    else str(created_at)
                ),
                "source": source,
                "source_label": SOURCE_LABELS.get(source, "Formulir nasabah"),
                "batch_id": batch_id,
                "customer_id_masked": mask_customer_id(row["customer_id"]),
                "probability": float(row["probability"]),
                "priority_status": row["priority_status"]
                or (
                    "Prioritas untuk dihubungi"
                    if row["label"] == "berpeluang_ambil_deposito"
                    else "Belum menjadi prioritas"
                ),
            }
        )
    return history


CHAT_ROUTE_LABELS = {
    "help": "Bantuan pemakaian",
    "prediction": "Prediksi nasabah",
    "retrieval": "Keterangan deposito",
    "prediction_and_retrieval": "Prediksi dan keterangan deposito",
    "unknown": "Di luar cakupan",
    "refused": "Permintaan ditolak",
}

CHAT_STATUS_LABELS = {
    "ok": "Dijawab",
    "abstained_low_confidence": "Ditahan karena bukti belum cukup",
    "partial_low_confidence": "Prediksi diberikan, keterangan ditahan",
    "needs_customer_data": "Membutuhkan data nasabah",
    "refused": "Permintaan ditolak",
    "unknown": "Belum dapat dijawab",
}


def _redact_chat_text(value: str) -> str:
    """Samarkan rahasia dan nomor identitas sebelum teks chat disimpan."""
    text = str(value or "")
    text = re.sub(
        r"(?i)\b(api[_ -]?key|access[_ -]?token|refresh[_ -]?token|password|secret)\b\s*[:=]\s*\S+",
        r"\1=[disamarkan]",
        text,
    )
    text = re.sub(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]+", "Bearer [disamarkan]", text)
    text = re.sub(r"\bAIza[0-9A-Za-z_-]{20,}\b", "[disamarkan]", text)
    text = re.sub(r"\bsk-[0-9A-Za-z_-]{16,}\b", "[disamarkan]", text)
    text = re.sub(
        r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "[email disamarkan]",
        text,
    )
    text = re.sub(
        r"(?<!\d)(?:\+62|62|0)8(?:[\s.-]?\d){7,12}(?!\d)",
        "[nomor telepon disamarkan]",
        text,
    )
    text = re.sub(r"(?<!\d)\d{8,}(?!\d)", "[nomor disamarkan]", text)
    return text[:10000]


def _safe_chat_sources(sources: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    safe_sources: list[dict[str, Any]] = []
    for source in sources or []:
        if not isinstance(source, dict):
            continue
        safe_sources.append(
            {
                "publisher": str(source.get("publisher") or "Sumber resmi")[:255],
                "title": str(source.get("title") or "Dokumen deposito")[:512],
                "url": str(source.get("url") or "")[:2048],
                "chunk_id": str(source.get("chunk_id") or "")[:255],
                "page": source.get("page"),
                "score": float(source.get("score") or 0.0),
            }
        )
    return safe_sources


def record_chat_log(
    database_url: str,
    *,
    question: str,
    answer: str,
    route: str,
    status: str,
    confidence_level: float | None,
    confidence_label: str | None,
    confidence_threshold: float,
    sources: list[dict[str, Any]] | None,
    tools_used: list[str] | None,
    gemini_used: bool,
    prediction_id: str | None = None,
    prediction_probability: float | None = None,
    prediction_priority_status: str | None = None,
    latency_ms: int | None = None,
) -> str:
    """Simpan keputusan chatbot setelah confidence dan jawaban final ditentukan."""
    engine = make_engine(database_url)
    init_storage(engine)
    chat_log_id = str(uuid.uuid4())
    with engine.begin() as connection:
        connection.execute(
            chat_logs.insert().values(
                id=chat_log_id,
                created_at=datetime.now(timezone.utc),
                question=_redact_chat_text(question),
                answer=_redact_chat_text(answer),
                route=str(route)[:64],
                status=str(status)[:64],
                confidence_level=confidence_level,
                confidence_label=confidence_label,
                confidence_threshold=float(confidence_threshold),
                sources_json=_safe_chat_sources(sources),
                tools_used_json=[str(tool)[:128] for tool in (tools_used or [])],
                gemini_used=bool(gemini_used),
                prediction_id=prediction_id,
                prediction_probability=prediction_probability,
                prediction_priority_status=prediction_priority_status,
                latency_ms=latency_ms,
            )
        )
    return chat_log_id


def load_chat_history(
    database_url: str,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Ambil log percakapan terbaru beserta keputusan confidence-nya."""
    bounded_limit = max(1, min(int(limit), 50))
    engine = make_engine(database_url)
    init_storage(engine)
    with engine.connect() as connection:
        rows = connection.execute(
            select(chat_logs)
            .order_by(chat_logs.c.created_at.desc(), chat_logs.c.id.desc())
            .limit(bounded_limit)
        ).mappings().all()

    history: list[dict[str, Any]] = []
    for row in rows:
        confidence = row["confidence_level"]
        threshold = float(row["confidence_threshold"])
        status = str(row["status"])
        if status == "abstained_low_confidence":
            decision = "Jawaban dokumen ditahan"
        elif status == "partial_low_confidence":
            decision = "Prediksi diberikan, jawaban dokumen ditahan"
        elif confidence is not None and confidence >= threshold:
            decision = "Dijawab dari keterangan resmi"
        elif confidence is not None:
            decision = "Jawaban dokumen ditahan"
        elif status == "refused":
            decision = "Permintaan ditolak"
        else:
            decision = "Tidak memakai keterangan resmi"

        created_at = row["created_at"]
        history.append(
            {
                "id": row["id"],
                "created_at": (
                    created_at.isoformat()
                    if hasattr(created_at, "isoformat")
                    else str(created_at)
                ),
                "question": row["question"],
                "answer": row["answer"],
                "route": row["route"],
                "route_label": CHAT_ROUTE_LABELS.get(row["route"], row["route"]),
                "status": status,
                "status_label": CHAT_STATUS_LABELS.get(status, status),
                "decision": decision,
                "confidence_level": (
                    float(confidence) if confidence is not None else None
                ),
                "confidence_label": row["confidence_label"],
                "confidence_applicable": confidence is not None,
                "confidence_status": (
                    row["confidence_label"]
                    if confidence is not None
                    else "Tidak berlaku"
                ),
                "confidence_reason": (
                    "Keyakinan dihitung berdasarkan kekuatan bukti keterangan resmi."
                    if confidence is not None
                    else "Pertanyaan ini tidak mencari keterangan resmi sehingga keyakinan dokumen tidak diterapkan."
                ),
                "confidence_threshold": threshold,
                "sources": row["sources_json"] if isinstance(row["sources_json"], list) else [],
                "tools_used": (
                    row["tools_used_json"]
                    if isinstance(row["tools_used_json"], list)
                    else []
                ),
                "gemini_used": bool(row["gemini_used"]),
                "prediction_id": row["prediction_id"],
                "prediction_probability": (
                    float(row["prediction_probability"])
                    if row["prediction_probability"] is not None
                    else None
                ),
                "prediction_priority_status": row["prediction_priority_status"],
                "latency_ms": row["latency_ms"],
            }
        )
    return history
