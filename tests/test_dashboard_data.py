import pandas as pd
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from bank_deposito.dashboard import aggregate_dashboard, split_test_frame
from bank_deposito.main import create_app
from bank_deposito.storage import ingest_csv, load_clean_customers, make_engine, predictions
from bank_deposito.training import train_models
from test_cleaning import synthetic_frame


def test_dashboard_aggregate_and_test_split_are_calculated_from_data():
    frame = synthetic_frame(500)
    test = split_test_frame(frame, random_state=42)
    assert len(test) == 100

    small = pd.DataFrame(
        {
            "job": ["admin.", "student", "student"],
            "marital": ["married", "single", "single"],
            "poutcome": ["nonexistent", "success", "failure"],
        }
    )
    results = [
        {"probability": 0.03, "label": "peluang_rendah"},
        {"probability": 0.50, "label": "berpeluang_ambil_deposito"},
        {"probability": 0.25, "label": "berpeluang_ambil_deposito"},
    ]
    dashboard = aggregate_dashboard(small, results)
    assert dashboard["total_customers"] == 3
    assert dashboard["priority_customers"] == 2
    assert dashboard["priority_percent"] == 2 / 3
    assert dashboard["average_probability"] == (0.03 + 0.25 + 0.50) / 3
    assert sum(item["customers"] for item in dashboard["distribution"]) == 3
    assert dashboard["by_job"][0]["label"] == "Pelajar atau mahasiswa"
    assert dashboard["by_previous_offer"][0]["label"] == (
        "Penawaran sebelumnya berhasil"
    )
    assert dashboard["customers"]["priority_total"] == 2
    assert dashboard["customers"]["not_priority_total"] == 1
    assert [item["rank"] for item in dashboard["customers"]["priority"]] == [1, 2]
    assert [item["group_rank"] for item in dashboard["customers"]["priority"]] == [1, 2]
    assert dashboard["customers"]["not_priority"][0]["rank"] == 3
    assert dashboard["customers"]["not_priority"][0]["group_rank"] == 1
    assert dashboard["customers"]["priority"][0]["priority_status"] == (
        "Prioritas untuk dihubungi"
    )
    assert dashboard["customers"]["not_priority"][0]["priority_status"] == (
        "Belum menjadi prioritas"
    )
    assert dashboard["customers"]["priority"][0]["profile"]
    assert dashboard["not_priority_customers"] == 1
    assert dashboard["expected_customers"] == 0.78
    assert dashboard["highest_probability"] == 0.50
    assert len(dashboard["records"]) == 3
    assert dashboard["records"][0]["job"] == "Pelajar atau mahasiswa"


def test_dashboard_endpoint_uses_test_split_and_upload_aggregate(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    frame = synthetic_frame(900)
    train_models(frame, tmp_path)
    database_url = f"sqlite:///{tmp_path / 'dashboard.db'}"
    csv_path = tmp_path / "synthetic.csv"
    upload_frame = frame.copy()
    upload_frame["duration"] = 120
    upload_frame.to_csv(csv_path, sep=";", index=False)
    ingest_csv(csv_path, database_url)

    app = create_app(
        model_path=tmp_path / "champion.joblib",
        database_url=database_url,
        rag_index_path=tmp_path / "missing-rag.joblib",
    )
    client = TestClient(app)

    response = client.get("/dashboard-data")
    assert response.status_code == 200
    body = response.json()
    expected_test = split_test_frame(load_clean_customers(database_url))
    assert body["source"]["label"] == "Sumber data: data contoh"
    assert body["dashboard"]["total_customers"] == len(expected_test)
    assert sum(
        item["customers"] for item in body["dashboard"]["distribution"]
    ) == len(expected_test)
    assert body["dashboard"]["by_job"]
    assert body["dashboard"]["by_previous_offer"]
    assert body["dashboard"]["customers"]["priority"]
    assert body["dashboard"]["customers"]["not_priority"]
    assert body["dashboard"]["customers"]["priority"][0]["customer_id"].startswith(
        "Contoh-"
    )

    csv_text = (
        "customer_id;age;job;marital;education;default;housing;loan;contact;month;"
        "day_of_week;campaign;pdays;previous;poutcome;emp.var.rate;cons.price.idx;"
        "cons.conf.idx;euribor3m;nr.employed\n"
        "satu;42;admin.;married;university.degree;no;yes;no;cellular;may;mon;1;999;0;nonexistent;1.1;93.994;-36.4;4.857;5191\n"
        "dua;30;student;single;university.degree;no;no;no;cellular;mar;thu;1;6;1;success;-1.8;93.2;-42;1.2;5099\n"
        "rusak;bukan-angka;admin.;married;university.degree;no;yes;no;cellular;may;mon;1;999;0;nonexistent;1.1;93.994;-36.4;4.857;5191\n"
    )
    upload = client.post(
        "/upload-csv",
        files={"file": ("daftar-admin.csv", csv_text.encode(), "text/csv")},
    )
    assert upload.status_code == 200
    upload_body = upload.json()
    assert upload_body["dashboard"]["total_customers"] == 2
    assert upload_body["summary"]["rows_need_fix"] == 1
    assert upload_body["dashboard_source"]["filename"] == "daftar-admin.csv"
    assert upload_body["dashboard_source"]["label"] == (
        "Sumber data: berkas CSV terakhir"
    )
    assert {item["customer_id"] for item in upload_body["results"]} == {"satu", "dua"}
    assert all(item["detail"]["profile"] for item in upload_body["results"])
    assert all(item["detail"]["recommendation"] for item in upload_body["results"])
    assert upload_body["dashboard"]["customers"]["priority_total"] + upload_body[
        "dashboard"
    ]["customers"]["not_priority_total"] == 2

    active = client.get("/dashboard-data")
    assert active.status_code == 200
    active_body = active.json()
    assert active_body["source"]["type"] == "upload"
    assert active_body["source"]["filename"] == "daftar-admin.csv"
    assert active_body["dashboard"]["total_customers"] == 2
    assert active_body["upload"]["summary"]["rows_checked"] == 2
    assert len(active_body["upload"]["download_rows"]) == 2

    changed_csv = (
        "customer_id;age;job;marital;education;default;housing;loan;contact;month;"
        "day_of_week;campaign;pdays;previous;poutcome;emp.var.rate;cons.price.idx;"
        "cons.conf.idx;euribor3m;nr.employed\n"
        "tiga;35;technician;married;university.degree;no;yes;no;cellular;jun;fri;1;999;0;nonexistent;1.1;93.994;-36.4;4.857;5191\n"
    )
    changed = client.post(
        "/upload-csv",
        files={"file": ("daftar-baru.csv", changed_csv.encode(), "text/csv")},
    )
    assert changed.status_code == 200
    changed_active = client.get("/dashboard-data").json()
    assert changed_active["source"]["filename"] == "daftar-baru.csv"
    assert changed_active["dashboard"]["total_customers"] == 1
    assert changed_active["dashboard"]["records"][0]["customer_id"] == "tiga"

    for route in [
        "/",
        "/nasabah",
        "/nasabah?status=prioritas",
        "/nasabah?status=belum-prioritas",
        "/riwayat-pemeriksaan",
        "/riwayat-percakapan",
    ]:
        page = client.get(route)
        assert page.status_code == 200, route
        assert "Dasbor indikator kinerja" in page.text
    assert client.get("/saring-csv").status_code == 404
    assert client.get("/asisten").status_code == 404

    reset = client.post("/dashboard-data/reset")
    assert reset.status_code == 200
    restored = client.get("/dashboard-data").json()
    assert restored["source"]["type"] == "example"
    assert restored["dashboard"]["total_customers"] == len(expected_test)

    engine = make_engine(database_url)
    with engine.connect() as connection:
        stored = connection.execute(
            select(predictions.c.customer_id, predictions.c.payload_json)
        ).mappings().all()
    assert len(stored) == 3
    assert {row["customer_id"] for row in stored} == {"satu", "dua", "tiga"}
    for row in stored:
        assert set(row["payload_json"]) == {
            "_source",
            "batch_id",
            "filename",
            "row_number",
        }
        assert row["payload_json"]["_source"] == "file_csv"
        assert row["payload_json"]["filename"] in {"daftar-admin.csv", "daftar-baru.csv"}
        assert "age" not in row["payload_json"]
        assert "job" not in row["payload_json"]
