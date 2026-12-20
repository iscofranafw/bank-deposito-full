"""Pembersihan data Bank Deposito.

Pembersih terstruktur ini menerapkan aturan domain khusus Bank Marketing.
Kolom duration selalu dibuang karena baru diketahui setelah telepon selesai
sehingga bocor ke target.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .schema import (
    CATEGORIES,
    CATEGORICAL_COLUMNS,
    COLUMN_ALIASES,
    FEATURE_COLUMNS,
    LEAKAGE_COLUMNS,
    NUMERIC_COLUMNS,
    NUMERIC_RANGES,
    TARGET_COLUMN,
    VALUE_ALIASES,
)

CLEANING_VERSION = "bank-deposito-cleaning-v1"

COLUMN_LABELS = {
    "age": "usia (age)",
    "job": "pekerjaan (job)",
    "marital": "status nikah (marital)",
    "education": "pendidikan (education)",
    "default": "riwayat gagal bayar (default)",
    "housing": "kredit rumah (housing)",
    "loan": "pinjaman lain (loan)",
    "contact": "jenis kontak (contact)",
    "month": "bulan kontak (month)",
    "day_of_week": "hari kontak (day_of_week)",
    "campaign": "jumlah kontak pada penawaran ini (campaign)",
    "pdays": "hari sejak kontak sebelumnya (pdays)",
    "previous": "jumlah kontak sebelumnya (previous)",
    "poutcome": "hasil penawaran sebelumnya (poutcome)",
    "emp.var.rate": "perubahan tingkat pekerjaan (emp.var.rate)",
    "cons.price.idx": "indeks harga konsumen (cons.price.idx)",
    "cons.conf.idx": "indeks kepercayaan konsumen (cons.conf.idx)",
    "euribor3m": "suku bunga antarbank Eropa (euribor3m)",
    "nr.employed": "jumlah orang bekerja (nr.employed)",
}


@dataclass
class CleaningResult:
    raw: pd.DataFrame
    clean: pd.DataFrame
    rejected: pd.DataFrame
    report: dict[str, Any]


def _normalize_column(name: Any) -> str:
    text = str(name).strip().strip('"').strip("'").casefold()
    text = re.sub(r"[\s\-]+", "_", text)
    return COLUMN_ALIASES.get(text, text)


def _clean_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return str(value).strip().strip('"').strip("'").strip()


def _parse_number(value: Any) -> float | None:
    text = _clean_text(value).replace(" ", "")
    if not text:
        return None
    # Format Indonesia memakai koma desimal. Titik ribuan hanya dibuang
    # bila pola angkanya jelas memakai koma sebagai desimal.
    if "," in text and "." in text:
        text = text.replace(".", "").replace(",", ".")
    elif "," in text:
        text = text.replace(",", ".")
    try:
        return float(text)
    except ValueError:
        return None


def read_csv_bytes(content: bytes) -> pd.DataFrame:
    """Baca CSV koma atau titik koma tanpa mengandalkan tebakan pandas saja."""
    text = content.decode("utf-8-sig", errors="replace")
    sample = text[:8192]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=";,\t")
        separator = dialect.delimiter
    except csv.Error:
        separator = ";" if sample.count(";") >= sample.count(",") else ","
    return pd.read_csv(
        io.StringIO(text),
        sep=separator,
        dtype=str,
        keep_default_na=False,
        engine="python",
    )


class BankDepositCleaner:
    """Bersihkan frame mentah dan pisahkan baris yang ditolak."""

    def __init__(self, frame: pd.DataFrame, *, require_target: bool = True):
        self.original = frame.copy()
        self.require_target = require_target

    @classmethod
    def from_csv(cls, path: str | Path, *, require_target: bool = True) -> "BankDepositCleaner":
        return cls(read_csv_bytes(Path(path).read_bytes()), require_target=require_target)

    @classmethod
    def from_bytes(cls, content: bytes, *, require_target: bool = False) -> "BankDepositCleaner":
        return cls(read_csv_bytes(content), require_target=require_target)

    def clean(self) -> CleaningResult:
        frame = self.original.copy()
        frame.columns = [_normalize_column(column) for column in frame.columns]
        # Jika alias menghasilkan kolom ganda, ambil kemunculan pertama.
        frame = frame.loc[:, ~pd.Index(frame.columns).duplicated()]
        frame.insert(0, "_row_number", range(2, len(frame) + 2))

        warnings: list[str] = []
        dropped_leakage = [column for column in frame.columns if column in LEAKAGE_COLUMNS]
        if dropped_leakage:
            warnings.append(
                "Kolom lama telepon tidak digunakan untuk menentukan prioritas nasabah."
            )
            frame = frame.drop(columns=dropped_leakage)

        required = list(FEATURE_COLUMNS)
        if self.require_target:
            required.append(TARGET_COLUMN)
        missing_columns = [column for column in required if column not in frame.columns]
        if missing_columns:
            raise ValueError(
                "Data wajib belum lengkap. Periksa kolom berikut dalam berkas: "
                + ", ".join(missing_columns)
            )

        ignored_columns = [
            column
            for column in frame.columns
            if column not in {*FEATURE_COLUMNS, TARGET_COLUMN, "customer_id", "_row_number"}
        ]

        clean_rows: list[dict[str, Any]] = []
        rejected_rows: list[dict[str, Any]] = []
        seen: set[tuple[Any, ...]] = set()
        duplicate_count = 0

        for _, row in frame.iterrows():
            reasons: list[str] = []
            cleaned: dict[str, Any] = {"_row_number": int(row["_row_number"])}
            if "customer_id" in frame.columns:
                customer_id = _clean_text(row.get("customer_id"))
                cleaned["customer_id"] = customer_id or None

            for column in NUMERIC_COLUMNS:
                number = _parse_number(row.get(column))
                if number is None:
                    reasons.append(f"{COLUMN_LABELS[column]} kosong atau tidak berupa angka")
                    continue
                low, high = NUMERIC_RANGES[column]
                if not low <= number <= high:
                    reasons.append(f"{COLUMN_LABELS[column]} berada di luar rentang pemeriksaan ({low} sampai {high})")
                    continue
                if column in {"age", "campaign", "pdays", "previous"}:
                    if not float(number).is_integer():
                        reasons.append(f"{COLUMN_LABELS[column]} harus berupa bilangan bulat")
                        continue
                    cleaned[column] = int(number)
                else:
                    cleaned[column] = float(number)

            for column in CATEGORICAL_COLUMNS:
                value = _clean_text(row.get(column)).casefold().replace(" ", "_")
                value = VALUE_ALIASES.get(column, {}).get(value, value)
                # Nilai asli memakai titik dan tanda hubung pada beberapa kategori.
                value = value.replace("admin_", "admin.").replace("blue_collar", "blue-collar")
                value = value.replace("self_employed", "self-employed")
                value = value.replace("basic_4y", "basic.4y").replace("basic_6y", "basic.6y")
                value = value.replace("basic_9y", "basic.9y")
                value = value.replace("high_school", "high.school")
                value = value.replace("professional_course", "professional.course")
                value = value.replace("university_degree", "university.degree")
                if not value:
                    reasons.append(f"{COLUMN_LABELS[column]} kosong")
                elif value not in CATEGORIES[column]:
                    reasons.append(f"{COLUMN_LABELS[column]} memuat pilihan yang tidak dikenali: {value}")
                else:
                    cleaned[column] = value

            if TARGET_COLUMN in frame.columns:
                target = _clean_text(row.get(TARGET_COLUMN)).casefold()
                target = VALUE_ALIASES["y"].get(target, target)
                if target in {"yes", "no"}:
                    cleaned[TARGET_COLUMN] = target
                    cleaned["label"] = int(target == "yes")
                elif self.require_target:
                    reasons.append("Hasil akhir nasabah harus berupa ya atau tidak")
            elif self.require_target:
                reasons.append("Hasil akhir nasabah belum tersedia")

            if reasons:
                rejected = {column: _clean_text(row.get(column)) for column in frame.columns}
                rejected["rejection_reason"] = " | ".join(reasons)
                rejected_rows.append(rejected)
                continue

            dedupe_columns = [*FEATURE_COLUMNS]
            if TARGET_COLUMN in cleaned:
                dedupe_columns.append(TARGET_COLUMN)
            key = tuple(cleaned[column] for column in dedupe_columns)
            if key in seen:
                duplicate_count += 1
                rejected = {column: _clean_text(row.get(column)) for column in frame.columns}
                rejected["rejection_reason"] = "Data sama persis dengan baris lain"
                rejected_rows.append(rejected)
                continue
            seen.add(key)
            clean_rows.append(cleaned)

        clean = pd.DataFrame(clean_rows)
        rejected = pd.DataFrame(rejected_rows)
        if rejected.empty:
            rejected = pd.DataFrame(columns=[*frame.columns, "rejection_reason"])

        reason_counts: dict[str, int] = {}
        for reason_text in rejected.get("rejection_reason", []):
            for reason in str(reason_text).split(" | "):
                key = re.sub(r": .*$", "", reason)
                reason_counts[key] = reason_counts.get(key, 0) + 1

        report = {
            "cleaning_version": CLEANING_VERSION,
            "rows_in": int(len(frame)),
            "rows_clean": int(len(clean)),
            "rows_rejected": int(len(rejected)),
            "duplicates_removed": int(duplicate_count),
            "rejection_reasons": reason_counts,
            "warnings": warnings,
            "dropped_leakage_columns": dropped_leakage,
            "ignored_columns": ignored_columns,
            "feature_columns": FEATURE_COLUMNS,
            "target_positive_rate": (
                float(clean["label"].mean()) if not clean.empty and "label" in clean else None
            ),
        }
        raw = frame.copy()
        return CleaningResult(raw=raw, clean=clean, rejected=rejected, report=report)


def clean_prediction_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Validasi satu payload API dengan aturan yang sama seperti pipeline."""
    frame = pd.DataFrame([payload])
    result = BankDepositCleaner(frame, require_target=False).clean()
    if result.clean.empty:
        reason = "Data nasabah belum dapat diperiksa. Periksa kembali isian formulir."
        if not result.rejected.empty:
            reason = str(result.rejected.iloc[0]["rejection_reason"])
        raise ValueError(reason)
    return result.clean.iloc[0].to_dict()
