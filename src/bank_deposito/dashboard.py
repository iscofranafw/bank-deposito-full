"""Agregat dashboard nasabah dari data test atau upload CSV.

Dashboard awal memakai split test yang sama dengan evaluasi model. Setelah
admin mengunggah CSV, agregat yang sama dihitung dari baris bersih upload.
Modul ini hanya mengembalikan ringkasan dan tidak menyimpan baris nasabah.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split

JOB_LABELS = {
    "admin.": "Staf administrasi",
    "blue-collar": "Pekerja lapangan",
    "entrepreneur": "Wiraswasta",
    "housemaid": "Asisten rumah tangga",
    "management": "Manajer",
    "retired": "Pensiunan",
    "self-employed": "Pekerja mandiri",
    "services": "Bidang jasa",
    "student": "Pelajar atau mahasiswa",
    "technician": "Teknisi",
    "unemployed": "Belum bekerja",
    "unknown": "Data belum tersedia",
}

POUTCOME_LABELS = {
    "nonexistent": "Belum pernah ditawari",
    "failure": "Penawaran sebelumnya belum berhasil",
    "success": "Penawaran sebelumnya berhasil",
}

MARITAL_LABELS = {
    "married": "Menikah",
    "single": "Lajang",
    "divorced": "Bercerai",
    "unknown": "Data belum tersedia",
}

EDUCATION_LABELS = {
    "basic.4y": "Pendidikan dasar 4 tahun",
    "basic.6y": "Pendidikan dasar 6 tahun",
    "basic.9y": "Pendidikan dasar 9 tahun",
    "high.school": "Sekolah menengah",
    "illiterate": "Tidak bersekolah",
    "professional.course": "Kursus kejuruan",
    "university.degree": "Perguruan tinggi",
    "unknown": "Data belum tersedia",
}

CONTACT_LABELS = {
    "cellular": "Telepon seluler",
    "telephone": "Telepon rumah atau kantor",
}

MONTH_LABELS = {
    "mar": "Maret",
    "apr": "April",
    "may": "Mei",
    "jun": "Juni",
    "jul": "Juli",
    "aug": "Agustus",
    "sep": "September",
    "oct": "Oktober",
    "nov": "November",
    "dec": "Desember",
}

DAY_LABELS = {
    "mon": "Senin",
    "tue": "Selasa",
    "wed": "Rabu",
    "thu": "Kamis",
    "fri": "Jumat",
}

YES_NO_LABELS = {
    "yes": "Ya",
    "no": "Tidak",
    "unknown": "Data belum tersedia",
}

DISTRIBUTION_BINS = [
    ("Di bawah 5%", 0.0, 0.05),
    ("5% sampai di bawah 10%", 0.05, 0.10),
    ("10% sampai di bawah 20%", 0.10, 0.20),
    ("20% sampai di bawah 40%", 0.20, 0.40),
    ("40% ke atas", 0.40, 1.000001),
]


def split_test_frame(frame: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    """Ambil split test persis seperti training 60/20/20."""
    prepared = frame.copy()
    if "label" not in prepared.columns:
        prepared["label"] = (prepared["y"] == "yes").astype(int)
    _, holdout = train_test_split(
        prepared,
        test_size=0.4,
        random_state=random_state,
        stratify=prepared["label"],
    )
    _, test = train_test_split(
        holdout,
        test_size=0.5,
        random_state=random_state,
        stratify=holdout["label"],
    )
    return test.reset_index(drop=True)


def _dimension_summary(
    frame: pd.DataFrame,
    probabilities: pd.Series,
    priority_mask: pd.Series,
    column: str,
    labels: dict[str, str],
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if column not in frame.columns or frame.empty:
        return []
    working = pd.DataFrame(
        {
            "group": frame[column].astype(str),
            "probability": probabilities.to_numpy(),
            "priority": priority_mask.to_numpy(),
        }
    )
    grouped = (
        working.groupby("group", dropna=False)
        .agg(
            customers=("probability", "size"),
            priority_customers=("priority", "sum"),
            average_probability=("probability", "mean"),
        )
        .reset_index()
        .sort_values(
            ["average_probability", "customers"],
            ascending=[False, False],
        )
    )
    if limit is not None:
        grouped = grouped.head(limit)
    total = len(frame)
    return [
        {
            "label": labels.get(str(row.group), str(row.group)),
            "customers": int(row.customers),
            "customer_percent": float(row.customers / total) if total else 0.0,
            "priority_customers": int(row.priority_customers),
            "priority_percent": (
                float(row.priority_customers / row.customers)
                if row.customers
                else 0.0
            ),
            "average_probability": float(row.average_probability),
        }
        for row in grouped.itertuples(index=False)
    ]


def _detail_value(row: dict[str, Any], column: str) -> Any:
    value = row.get(column)
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _detail_label(
    row: dict[str, Any], column: str, labels: dict[str, str]
) -> str:
    value = _detail_value(row, column)
    if value is None or str(value).strip() == "":
        return "Data belum tersedia"
    return labels.get(str(value), str(value))


def _detail_number(row: dict[str, Any], column: str, suffix: str = "") -> str:
    value = _detail_value(row, column)
    if value is None:
        return "Data belum tersedia"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        text = f"{int(number):,}".replace(",", ".")
    else:
        text = f"{number:.3f}".rstrip("0").rstrip(".").replace(".", ",")
    return f"{text}{suffix}"


def build_customer_detail(
    row: dict[str, Any],
    result: dict[str, Any],
    *,
    rank: int,
    fallback_index: int = 0,
    example_id: bool = False,
) -> dict[str, Any]:
    """Bentuk detail nasabah berbahasa admin tanpa istilah teknis."""
    probability = float(result["probability"])
    is_priority = result.get("label") == "berpeluang_ambil_deposito"
    customer_id = result.get("customer_id") or _detail_value(row, "customer_id")
    row_number = result.get("row_number") or _detail_value(row, "_row_number")
    if customer_id:
        display_id = str(customer_id)
    elif example_id:
        display_id = f"Contoh-{fallback_index + 1:03d}"
    elif row_number:
        display_id = f"Baris {int(row_number)}"
    else:
        display_id = f"Contoh-{fallback_index + 1:03d}"

    pdays = _detail_value(row, "pdays")
    try:
        pdays_number = int(float(pdays)) if pdays is not None else None
    except (TypeError, ValueError):
        pdays_number = None
    last_contact = (
        "Belum pernah dihubungi sebelumnya"
        if pdays_number == 999
        else _detail_number(row, "pdays", " hari lalu")
    )

    previous_offer = _detail_label(row, "poutcome", POUTCOME_LABELS)
    campaign = _detail_number(row, "campaign", " kali")
    follow_up_notes = []
    if previous_offer == "Penawaran sebelumnya berhasil":
        follow_up_notes.append("Penawaran sebelumnya pernah berhasil")
    elif previous_offer == "Belum pernah ditawari":
        follow_up_notes.append("Belum pernah menerima penawaran sebelumnya")
    elif previous_offer == "Penawaran sebelumnya belum berhasil":
        follow_up_notes.append("Penawaran sebelumnya belum berhasil")
    if campaign != "Data belum tersedia":
        follow_up_notes.append(f"Sudah dihubungi {campaign} pada penawaran ini")

    return {
        "rank": int(rank),
        "customer_id": display_id,
        "row_number": int(row_number) if row_number else None,
        "probability": probability,
        "priority_status": "Prioritas untuk dihubungi" if is_priority else "Belum menjadi prioritas",
        "is_priority": bool(is_priority),
        "recommendation": (
            "Hubungi nasabah ini terlebih dahulu dan sesuaikan penawaran dengan kebutuhan nasabah serta kebijakan bank."
            if is_priority
            else "Tunda tindak lanjut nasabah ini dan dahulukan nasabah dengan peluang lebih tinggi."
        ),
        "follow_up_notes": follow_up_notes,
        "profile": [
            {"label": "Usia", "value": _detail_number(row, "age", " tahun")},
            {"label": "Pekerjaan", "value": _detail_label(row, "job", JOB_LABELS)},
            {
                "label": "Status perkawinan",
                "value": _detail_label(row, "marital", MARITAL_LABELS),
            },
            {
                "label": "Pendidikan",
                "value": _detail_label(row, "education", EDUCATION_LABELS),
            },
            {
                "label": "Riwayat gagal bayar",
                "value": _detail_label(row, "default", YES_NO_LABELS),
            },
            {
                "label": "Memiliki kredit rumah",
                "value": _detail_label(row, "housing", YES_NO_LABELS),
            },
            {
                "label": "Memiliki pinjaman lain",
                "value": _detail_label(row, "loan", YES_NO_LABELS),
            },
            {
                "label": "Cara menghubungi",
                "value": _detail_label(row, "contact", CONTACT_LABELS),
            },
            {
                "label": "Bulan terakhir dihubungi",
                "value": _detail_label(row, "month", MONTH_LABELS),
            },
            {
                "label": "Hari terakhir dihubungi",
                "value": _detail_label(row, "day_of_week", DAY_LABELS),
            },
            {"label": "Kontak pada penawaran ini", "value": campaign},
            {"label": "Hubungan terakhir pada penawaran sebelumnya", "value": last_contact},
            {
                "label": "Jumlah hubungan sebelumnya",
                "value": _detail_number(row, "previous", " kali"),
            },
            {"label": "Hasil penawaran sebelumnya", "value": previous_offer},
        ],
        "economic_context": [
            {
                "label": "Perubahan tingkat pekerjaan",
                "value": _detail_number(row, "emp.var.rate"),
            },
            {
                "label": "Indeks harga konsumen",
                "value": _detail_number(row, "cons.price.idx"),
            },
            {
                "label": "Indeks kepercayaan konsumen",
                "value": _detail_number(row, "cons.conf.idx"),
            },
            {
                "label": "Suku bunga acuan harian",
                "value": _detail_number(row, "euribor3m"),
            },
            {
                "label": "Jumlah pekerja tercatat",
                "value": _detail_number(row, "nr.employed"),
            },
        ],
    }


def customer_detail_groups(
    frame: pd.DataFrame,
    results: list[dict[str, Any]],
    *,
    limit_per_group: int = 100,
    example_ids: bool = False,
) -> dict[str, Any]:
    """Kelompokkan detail nasabah prioritas dan belum prioritas."""
    paired = list(enumerate(zip(frame.to_dict(orient="records"), results)))
    paired.sort(key=lambda item: float(item[1][1]["probability"]), reverse=True)
    priority: list[dict[str, Any]] = []
    not_priority: list[dict[str, Any]] = []
    priority_rank = 0
    not_priority_rank = 0
    for rank, (fallback_index, (row, result)) in enumerate(paired, start=1):
        detail = build_customer_detail(
            row,
            result,
            rank=rank,
            fallback_index=fallback_index,
            example_id=example_ids,
        )
        if detail["is_priority"]:
            priority_rank += 1
            detail["group_rank"] = priority_rank
            target = priority
        else:
            not_priority_rank += 1
            detail["group_rank"] = not_priority_rank
            target = not_priority
        if len(target) < limit_per_group:
            target.append(detail)
    return {
        "priority": priority,
        "not_priority": not_priority,
        "priority_total": sum(
            result.get("label") == "berpeluang_ambil_deposito" for result in results
        ),
        "not_priority_total": sum(
            result.get("label") != "berpeluang_ambil_deposito" for result in results
        ),
        "shown_per_group": int(limit_per_group),
    }


def aggregate_dashboard(
    frame: pd.DataFrame,
    results: list[dict[str, Any]],
    *,
    example_ids: bool = False,
) -> dict[str, Any]:
    """Hitung agregat dashboard dari baris bersih dan hasil prediksinya."""
    if len(frame) != len(results):
        raise ValueError("Jumlah baris dashboard dan hasil pemeriksaan tidak sama")
    total = len(results)
    probabilities = pd.Series(
        [float(result["probability"]) for result in results], dtype=float
    )
    priority_mask = pd.Series(
        [result.get("label") == "berpeluang_ambil_deposito" for result in results],
        dtype=bool,
    )
    priority_customers = int(priority_mask.sum()) if total else 0
    distribution = []
    for label, lower, upper in DISTRIBUTION_BINS:
        count = int(((probabilities >= lower) & (probabilities < upper)).sum())
        distribution.append(
            {
                "label": label,
                "customers": count,
                "percent": float(count / total) if total else 0.0,
            }
        )
    paired = list(enumerate(zip(frame.to_dict(orient="records"), results)))
    paired.sort(key=lambda item: float(item[1][1]["probability"]), reverse=True)
    records = []
    for rank, (fallback_index, (row, result)) in enumerate(paired, start=1):
        customer_id = result.get("customer_id") or _detail_value(row, "customer_id")
        row_number = result.get("row_number") or _detail_value(row, "_row_number")
        if customer_id:
            display_id = str(customer_id)
        elif example_ids:
            display_id = f"Contoh-{fallback_index + 1:03d}"
        elif row_number:
            display_id = f"Baris {int(row_number)}"
        else:
            display_id = f"Contoh-{fallback_index + 1:03d}"
        records.append(
            {
                "rank": int(rank),
                "customer_id": display_id,
                "probability": float(result["probability"]),
                "is_priority": result.get("label") == "berpeluang_ambil_deposito",
                "job": _detail_label(row, "job", JOB_LABELS),
                "marital": _detail_label(row, "marital", MARITAL_LABELS),
                "previous_offer": _detail_label(row, "poutcome", POUTCOME_LABELS),
            }
        )
    return {
        "total_customers": int(total),
        "priority_customers": priority_customers,
        "not_priority_customers": int(total - priority_customers),
        "priority_percent": float(priority_customers / total) if total else 0.0,
        "average_probability": float(probabilities.mean()) if total else 0.0,
        "median_probability": float(probabilities.median()) if total else 0.0,
        "expected_customers": float(probabilities.sum()) if total else 0.0,
        "highest_probability": float(probabilities.max()) if total else 0.0,
        "records": records,
        "distribution": distribution,
        "by_job": _dimension_summary(
            frame, probabilities, priority_mask, "job", JOB_LABELS, limit=8
        ),
        "by_previous_offer": _dimension_summary(
            frame, probabilities, priority_mask, "poutcome", POUTCOME_LABELS
        ),
        "by_marital": _dimension_summary(
            frame, probabilities, priority_mask, "marital", MARITAL_LABELS
        ),
        "customers": customer_detail_groups(
            frame, results, example_ids=example_ids
        ),
    }
