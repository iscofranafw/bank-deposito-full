import joblib
import numpy as np
from langchain_core.documents import Document

from bank_deposito import bootstrap
from bank_deposito.rag import build_retriever, load_retriever, save_index


class FakeEmbedder:
    """Embedder deterministik kecil agar tes tidak mengunduh model asli."""

    def embed(self, texts, batch_size=16):
        vectors = []
        for text in texts:
            lowered = text.casefold()
            vectors.append(
                [
                    1.0 if any(word in lowered for word in ["penalti", "potongan", "cair"]) else 0.0,
                    1.0 if any(word in lowered for word in ["lps", "jamin", "miliar"]) else 0.0,
                    1.0 if any(word in lowered for word in ["tenor"]) else 0.0,
                ]
            )
        return vectors


class BrokenEmbedder:
    def embed(self, texts, batch_size=16):
        raise RuntimeError("model embedding tidak tersedia")


def sample_documents():
    return [
        Document(
            page_content="Penalti pencairan deposito sebelum jatuh tempo adalah bunga berjalan tidak dibayarkan.",
            metadata={"publisher": "BCA", "title": "RIPLAY", "url": "https://example.test/bca", "chunk_id": "bca-0"},
        ),
        Document(
            page_content="LPS menjamin simpanan deposito maksimal Rp2 miliar per nasabah per bank.",
            metadata={"publisher": "LPS", "title": "FAQ", "url": "https://example.test/lps", "chunk_id": "lps-0"},
        ),
        Document(
            page_content="Suku bunga deposito ditentukan berdasarkan tenor penempatan dana.",
            metadata={"publisher": "CIMB Niaga", "title": "Deposito", "url": "https://example.test/cimb", "chunk_id": "cimb-0"},
        ),
    ]


def test_hybrid_search_combines_lexical_and_semantic_rankings():
    retriever = build_retriever(
        sample_documents(),
        embedding_enabled=True,
        embedding_model="fake-e5",
        embedder=FakeEmbedder(),
    )

    assert retriever.hybrid_ready is True
    assert retriever.retrieval_mode == "hybrid_tfidf_embedding"
    assert retriever.embedding_dim == 3

    results, confidence = retriever.search_with_confidence(
        "Kalau deposito saya dicairkan sebelum waktunya, kena potongan apa?"
    )
    assert results[0][0].metadata["publisher"] == "BCA"
    assert results[0][0].metadata["lexical_rank"] == 1
    assert results[0][0].metadata["semantic_rank"] == 1
    assert results[0][0].metadata["semantic_score"] > 0.9
    assert confidence["retrieval_mode"] == "hybrid_tfidf_embedding"
    assert confidence["confidence_level"] >= confidence["confidence_threshold"]


def test_embedding_failure_falls_back_to_tfidf():
    retriever = build_retriever(
        sample_documents(),
        embedding_enabled=True,
        embedding_model="fake-e5",
        embedder=BrokenEmbedder(),
    )

    assert retriever.hybrid_ready is False
    assert retriever.retrieval_mode == "tfidf_fallback"
    assert "model embedding tidak tersedia" in retriever.embedding_error
    results = retriever.search_with_scores("Apa penalti pencairan deposito BCA?")
    assert results[0][0].metadata["publisher"] == "BCA"
    assert results[0][0].metadata["retrieval_mode"] == "tfidf_fallback"


def test_hybrid_index_round_trip_and_old_index_compatibility(tmp_path):
    retriever = build_retriever(
        sample_documents(),
        embedding_enabled=True,
        embedding_model="fake-e5",
        embedder=FakeEmbedder(),
    )
    index_path = tmp_path / "index.joblib"
    save_index(retriever, index_path)

    loaded = load_retriever(index_path)
    assert loaded.hybrid_ready is True
    assert loaded.embedding_model == "fake-e5"
    assert np.asarray(loaded.embedding_matrix).shape == (3, 3)

    old_path = tmp_path / "old-index.joblib"
    joblib.dump(
        {
            "documents": retriever.documents,
            "vectorizer": retriever.vectorizer,
            "matrix": retriever.matrix,
            "k": 4,
        },
        old_path,
    )
    old_loaded = load_retriever(old_path)
    assert old_loaded.hybrid_ready is False
    assert old_loaded.retrieval_mode == "tfidf_fallback"


def test_bootstrap_rebuilds_old_tfidf_index_once(tmp_path, monkeypatch):
    documents = sample_documents()
    old_retriever = build_retriever(documents)
    index_path = tmp_path / "index.joblib"
    save_index(old_retriever, index_path)
    calls = []

    def fake_ingest(manifest_path, target_index_path, report_path):
        calls.append((manifest_path, target_index_path, report_path))
        hybrid = build_retriever(
            documents,
            embedding_enabled=True,
            embedding_model="fake-e5",
            embedder=FakeEmbedder(),
        )
        save_index(hybrid, target_index_path)
        return {"chunks": len(documents), "retrieval_mode": hybrid.retrieval_mode}

    monkeypatch.setattr(bootstrap, "ingest_sources", fake_ingest)
    first = bootstrap.ensure_rag("manifest.json", index_path, tmp_path / "report.json")
    second = bootstrap.ensure_rag("manifest.json", index_path, tmp_path / "report.json")

    assert first["status"] == "completed"
    assert second["status"] == "skipped_existing"
    assert second["hybrid_ready"] is True
    assert len(calls) == 1
