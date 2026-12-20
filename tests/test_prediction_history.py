from fastapi.testclient import TestClient
from sqlalchemy import inspect, text

from bank_deposito.main import DASHBOARD, create_app
from bank_deposito.storage import init_storage, make_engine, mask_customer_id
from bank_deposito.training import train_models
from test_api_agent import PAYLOAD
from test_cleaning import synthetic_frame


def test_mask_customer_id():
    assert mask_customer_id(None) == "Tanpa kode"
    assert mask_customer_id("") == "Tanpa kode"
    assert mask_customer_id("nasabah-123456") == "***456"
    assert mask_customer_id("12") == "***12"


def test_prediction_history_sources_masking_payload_and_limit(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    train_models(synthetic_frame(), tmp_path)
    database_url = f"sqlite:///{tmp_path / 'history.db'}"
    app = create_app(
        model_path=tmp_path / "champion.joblib",
        database_url=database_url,
        rag_index_path=tmp_path / "missing-rag.joblib",
    )
    client = TestClient(app)

    form_payload = {**PAYLOAD, "customer_id": "form-987654"}
    assert client.post("/predict", json=form_payload).status_code == 200

    chat_payload = {**PAYLOAD, "customer_id": "chat-876543"}
    chat = client.post(
        "/agent/ask",
        json={
            "question": "Berapa peluang nasabah ini mengambil deposito?",
            "customer": chat_payload,
        },
    )
    assert chat.status_code == 200
    assert chat.json()["prediction"] is not None

    csv_text = (
        "customer_id;age;job;marital;education;default;housing;loan;contact;month;"
        "day_of_week;campaign;pdays;previous;poutcome;emp.var.rate;cons.price.idx;"
        "cons.conf.idx;euribor3m;nr.employed\n"
        "csv-765432;42;admin.;married;university.degree;no;yes;no;cellular;may;mon;1;999;0;nonexistent;1.1;93.994;-36.4;4.857;5191\n"
        ";30;student;single;university.degree;no;no;no;cellular;mar;thu;1;6;1;success;-1.8;93.2;-42;1.2;5099\n"
    )
    upload = client.post(
        "/upload-csv",
        files={"file": ("riwayat.csv", csv_text.encode(), "text/csv")},
    )
    assert upload.status_code == 200
    assert len(upload.json()["results"]) == 2

    history = client.get("/prediction-history", params={"limit": 100})
    assert history.status_code == 200
    body = history.json()
    assert body["limit"] == 50
    assert len(body["items"]) == 4
    assert body["items"][0]["batch_id"]
    assert body["items"][0]["batch_id"] == body["items"][1]["batch_id"]
    assert body["items"][2]["batch_id"] is None
    assert body["items"][3]["batch_id"] is None
    assert all(
        not any(key.startswith("confidence") for key in item)
        for item in body["items"]
    )
    assert [item["source_label"] for item in body["items"]] == [
        "Berkas CSV",
        "Berkas CSV",
        "Asisten Deposito",
        "Formulir nasabah",
    ]
    assert {item["customer_id_masked"] for item in body["items"]} == {
        "***654",
        "***543",
        "***432",
        "Tanpa kode",
    }
    for item in body["items"]:
        assert set(item) == {
            "id",
            "created_at",
            "source",
            "source_label",
            "batch_id",
            "customer_id_masked",
            "probability",
            "priority_status",
        }
        assert "payload" not in item
        assert "payload_json" not in item
        assert "model_name" not in item
        assert "model_version" not in item
        assert "threshold" not in item

    limited = client.get("/prediction-history", params={"limit": 2})
    assert limited.json()["limit"] == 2
    assert len(limited.json()["items"]) == 2


def test_prediction_history_migration_is_idempotent(tmp_path):
    database_url = f"sqlite:///{tmp_path / 'old-history.db'}"
    engine = make_engine(database_url)
    with engine.begin() as connection:
        connection.execute(
            text(
                """
                CREATE TABLE predictions (
                    id VARCHAR(36) PRIMARY KEY,
                    created_at DATETIME NOT NULL,
                    customer_id VARCHAR(128),
                    model_name VARCHAR(128) NOT NULL,
                    model_version VARCHAR(128) NOT NULL,
                    probability FLOAT NOT NULL,
                    label VARCHAR(64) NOT NULL,
                    threshold FLOAT NOT NULL,
                    payload_json JSON NOT NULL
                )
                """
            )
        )
    init_storage(engine)
    init_storage(engine)
    inspector = inspect(engine)
    columns = {column["name"] for column in inspector.get_columns("predictions")}
    assert {
        "source",
        "batch_id",
        "priority_status",
        "payload_hash",
    }.issubset(columns)
    indexes = {index["name"] for index in inspector.get_indexes("predictions")}
    assert "ix_predictions_created_at" in indexes
    assert "ix_predictions_batch_id" in indexes


def test_history_has_own_route_in_dashboard():
    html = DASHBOARD
    assert "Riwayat pemeriksaan" in html
    assert 'href="riwayat-pemeriksaan"' in html
    assert 'data-page="riwayat-pemeriksaan"' in html
    assert 'id="historyContent" class="history-content"' in html
    assert "fetch(apiUrl('prediction-history?limit=20'))" in html
    assert "refreshPredictionHistory" in html
    assert "Sumber pemeriksaan" in html
    assert "Kode nasabah" in html
