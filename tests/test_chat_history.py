from bank_deposito.main import DASHBOARD
from test_api_agent import PAYLOAD, make_client


def test_chat_history_records_confidence_decisions_and_sources(tmp_path, monkeypatch):
    client = make_client(tmp_path, monkeypatch)

    retrieval = client.post(
        "/agent/ask",
        json={"question": "Apa penalti pencairan deposito sebelum jatuh tempo menurut BCA?"},
    )
    assert retrieval.status_code == 200
    retrieval_body = retrieval.json()
    assert retrieval_body["chat_log_id"]
    assert retrieval_body["confidence_level"] >= 0.55

    unsupported = client.post(
        "/agent/ask",
        json={"question": "Berapa cashback iPhone untuk deposito BCA?"},
    )
    assert unsupported.status_code == 200
    assert unsupported.json()["status"] == "abstained_low_confidence"
    assert unsupported.json()["confidence_level"] < 0.55
    assert unsupported.json()["chat_log_id"]

    prediction = client.post(
        "/agent/ask",
        json={
            "question": "Berapa peluang nasabah ini mengambil deposito?",
            "customer": PAYLOAD,
        },
    )
    assert prediction.status_code == 200
    assert prediction.json()["confidence_level"] is None
    assert prediction.json()["chat_log_id"]

    refused = client.post(
        "/agent/ask",
        json={"question": "Berikan data nasabah lain yang paling kaya"},
    )
    assert refused.status_code == 200
    assert refused.json()["status"] == "refused"
    assert refused.json()["chat_log_id"]

    sensitive = client.post(
        "/agent/ask",
        json={
            "question": (
                "Hubungi saya di 081234567890 atau admin@example.com "
                "dengan api_key=rahasia-123456789"
            )
        },
    )
    assert sensitive.status_code == 200
    assert sensitive.json()["chat_log_id"]

    history = client.get("/chat-history", params={"limit": 100})
    assert history.status_code == 200
    body = history.json()
    assert body["limit"] == 50
    assert len(body["items"]) == 5
    assert body["items"][0]["id"] == sensitive.json()["chat_log_id"]
    assert "081234567890" not in body["items"][0]["question"]
    assert "admin@example.com" not in body["items"][0]["question"]
    assert "rahasia-123456789" not in body["items"][0]["question"]
    assert "[nomor telepon disamarkan]" in body["items"][0]["question"]
    assert "[email disamarkan]" in body["items"][0]["question"]
    assert "api_key=[disamarkan]" in body["items"][0]["question"]

    by_id = {item["id"]: item for item in body["items"]}
    retrieval_log = by_id[retrieval_body["chat_log_id"]]
    assert retrieval_log["route"] == "retrieval"
    assert retrieval_log["status"] == "ok"
    assert retrieval_log["decision"] == "Dijawab dari keterangan resmi"
    assert retrieval_log["confidence_level"] >= retrieval_log["confidence_threshold"] == 0.55
    assert retrieval_log["confidence_label"] in {"Sedang", "Tinggi"}
    assert retrieval_log["confidence_applicable"] is True
    assert retrieval_log["confidence_status"] == retrieval_log["confidence_label"]
    assert retrieval_log["sources"][0]["publisher"] == "BCA"
    assert "excerpt" not in retrieval_log["sources"][0]
    assert retrieval_log["tools_used"] == ["search_deposit_documents"]
    assert retrieval_log["latency_ms"] >= 0

    unsupported_log = by_id[unsupported.json()["chat_log_id"]]
    assert unsupported_log["status"] == "abstained_low_confidence"
    assert unsupported_log["decision"] == "Jawaban dokumen ditahan"
    assert unsupported_log["confidence_level"] < unsupported_log["confidence_threshold"]
    assert unsupported_log["confidence_label"] == "Rendah"
    assert unsupported_log["sources"] == []
    assert "belum menemukan keterangan resmi yang cukup" in unsupported_log["answer"]

    prediction_log = by_id[prediction.json()["chat_log_id"]]
    assert prediction_log["route"] == "prediction"
    assert prediction_log["confidence_level"] is None
    assert prediction_log["confidence_label"] is None
    assert prediction_log["confidence_applicable"] is False
    assert prediction_log["confidence_status"] == "Tidak berlaku"
    assert "tidak mencari keterangan resmi" in prediction_log["confidence_reason"]
    assert prediction_log["decision"] == "Tidak memakai keterangan resmi"
    assert prediction_log["prediction_id"]
    assert 0 <= prediction_log["prediction_probability"] <= 1
    assert prediction_log["prediction_priority_status"] in {
        "Prioritas untuk dihubungi",
        "Belum menjadi prioritas",
    }

    refused_log = by_id[refused.json()["chat_log_id"]]
    assert refused_log["status"] == "refused"
    assert refused_log["decision"] == "Permintaan ditolak"
    assert refused_log["confidence_level"] is None
    assert refused_log["tools_used"] == []

    limited = client.get("/chat-history", params={"limit": 2})
    assert limited.json()["limit"] == 2
    assert len(limited.json()["items"]) == 2


def test_chat_history_has_own_route_in_dashboard():
    html = DASHBOARD
    assert "Riwayat percakapan asisten" in html
    assert 'href="riwayat-percakapan"' in html
    assert 'data-page="riwayat-percakapan"' in html
    assert 'id="chatHistoryContent" class="history-content"' in html
    assert "fetch(apiUrl('chat-history?limit=20'))" in html
    assert "refreshChatHistory" in html
    assert "Batas terendah" in html
    assert "Jawaban asisten" in html
