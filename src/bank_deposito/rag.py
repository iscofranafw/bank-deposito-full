"""Ingestion RAG dari sumber publik resmi dan hybrid retriever LangChain.

Repo hanya menyimpan manifest. Teks hasil unduhan, index TF-IDF, index
embedding, dan cache model embedding disimpan di folder data lokal yang
diabaikan Git. TF-IDF menjaga ketepatan istilah resmi, sedangkan embedding
multibahasa lokal membantu pertanyaan sinonim dan parafrasa. Keduanya
digabungkan dengan Reciprocal Rank Fusion. Bila model embedding tidak dapat
dimuat, retrieval tetap berjalan dengan TF-IDF saja.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pydantic import ConfigDict, Field
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_MANIFEST = Path("docs/sources.json")
DEFAULT_INDEX = Path("data/rag/index.joblib")
DEFAULT_REPORT = Path("data/rag/ingest_report.json")
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small-q8"
DEFAULT_EMBEDDING_SOURCE = "Xenova/multilingual-e5-small"
DEFAULT_EMBEDDING_CACHE_DIR = Path("data/rag/model-cache")
CHUNK_SIZE = 1100
CHUNK_OVERLAP = 180
MIN_CHUNK_CHARACTERS = 80
RRF_K = 60
LEXICAL_WEIGHT = 1.0
SEMANTIC_WEIGHT = 1.0
CANDIDATE_POOL_SIZE = 20

# Kata fungsi umum dibuang dari query agar pertanyaan di luar corpus tidak
# terlihat relevan hanya karena kata tanya yang sama.
QUERY_STOPWORDS = {
    "apa", "apakah", "bagaimana", "berapa", "bisa", "dan", "dari", "di",
    "jika", "ke", "kapan", "mana", "menurut", "pada", "saya", "siapa",
    "tolong", "untuk", "yang", "the", "what", "when", "how", "is", "are",
}

# Confidence gate jawaban dokumen.
# Skor ini adalah kekuatan bukti dari dokumen resmi, bukan probabilitas
# mutlak bahwa jawaban benar. Kalibrasi hybrid pada index 115 chunk
# menunjukkan 16 pertanyaan yang didukung berada pada sekitar 0,56 sampai
# 0,95, sedangkan 16 pertanyaan yang tidak didukung tidak melewati 0,49.
# Batas 0,55
# dipilih di tengah celah itu agar pertanyaan sah tidak mudah ditolak dan
# pertanyaan di luar corpus tidak dijawab dengan sumber lemah.
CONFIDENCE_THRESHOLD = 0.55
CONFIDENCE_HIGH_THRESHOLD = 0.75
CONFIDENCE_CAP = 0.49
CONFIDENCE_STOPWORDS = QUERY_STOPWORDS | {
    "atas", "ini", "itu", "kalau", "kena", "kemungkinan", "lebih", "nasabah", "peluang", "pilihan", "prediksi",
    "probabilitas", "saja", "sebelum", "terjadi",
}
CONFIDENCE_DOMAIN_TERMS = {"aro", "deposito", "lps", "penjaminan", "simpanan"}
# Corpus berisi syarat produk dan penjaminan saat dokumen diambil. Ia tidak
# berisi identitas pejabat bank, harga pasar, atau ramalan suku bunga masa
# depan. Pola maksud berikut dibatasi walaupun kata deposito dan nama bank
# membuat kemiripan semantik terlihat tinggi.
CONFIDENCE_OUT_OF_SCOPE_PATTERNS = [
    r"\bsiapa\b.*\b(direktur|pejabat|pemilik|ketua|presiden)\b",
    r"\b(tahun|bulan|minggu) depan\b",
    r"\bharga\s+(saham|emas|kripto|bitcoin)\b",
]
CONFIDENCE_SYNONYMS = {
    "berjangka": {"berjangka", "jangka"},
    "batas": {"batas", "maksimal", "maksimum"},
    "dibayarkan": {"bayar", "dibayarkan", "pembayaran"},
    "dicairkan": {"cair", "dicairkan", "pencairan"},
    "dokumen": {"dokumen", "persyaratan"},
    "maksimum": {"batas", "maksimal", "maksimum"},
    "membuka": {"buka", "membuka", "pembukaan"},
    "minimum": {"minimal", "minimum"},
    "otomatis": {"aro", "otomatis"},
    "pencairan": {"cair", "dicairkan", "pencairan"},
    "penalti": {"denda", "penalti", "potongan"},
    "potongan": {"denda", "penalti", "potongan"},
    "diambil": {"ambil", "cair", "dicairkan", "pencairan"},
    "mengambil": {"ambil", "cair", "dicairkan", "pencairan"},
    "uang": {"dana", "simpanan", "uang"},
    "akibat": {"akibat", "denda", "penalti", "potongan"},
    "awal": {"awal", "jatuh", "tempo"},
    "waktu": {"jatuh", "tempo", "waktu"},
    "penempatan": {"minimal", "minimum", "penempatan"},
    "syarat": {"persyaratan", "syarat"},
    "tenor": {"jangka", "tenor"},
}


def confidence_label(level: float | None) -> str | None:
    if level is None:
        return None
    if level >= CONFIDENCE_HIGH_THRESHOLD:
        return "Tinggi"
    if level >= CONFIDENCE_THRESHOLD:
        return "Sedang"
    return "Rendah"


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return list(payload["sources"])


def _fetch_with_curl(url: str) -> bytes:
    curl = shutil.which("curl")
    if not curl:
        raise RuntimeError("curl tidak tersedia untuk fallback unduhan")
    completed = subprocess.run(
        [curl, "-L", "-sS", "--fail", "--max-time", "60", "-A", "Mozilla/5.0", url],
        check=True,
        capture_output=True,
        timeout=75,
    )
    return completed.stdout


def fetch_url(url: str) -> bytes:
    try:
        import httpx

        response = httpx.get(
            url,
            timeout=60,
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0 BankDepositoFinalProject/1.0"},
        )
        response.raise_for_status()
        return response.content
    except Exception:
        return _fetch_with_curl(url)


def _clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_documents(source: dict[str, Any], content: bytes, retrieved_at: str) -> list[Document]:
    base_metadata = {
        "source_id": source["id"],
        "title": source["title"],
        "publisher": source["publisher"],
        "url": source["url"],
        "purpose": source.get("purpose", ""),
        "retrieved_at": retrieved_at,
    }
    if source.get("kind") == "pdf" or content[:4] == b"%PDF":
        reader = PdfReader(io.BytesIO(content))
        documents: list[Document] = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = _clean_text(page.extract_text() or "")
            if len(text) < 40:
                continue
            documents.append(
                Document(
                    page_content=text,
                    metadata={**base_metadata, "page": page_number},
                )
            )
        return documents

    soup = BeautifulSoup(content, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
        tag.decompose()
    text = _clean_text(soup.get_text("\n"))
    if len(text) < 100:
        raise ValueError("teks HTML terlalu pendek")
    return [Document(page_content=text, metadata=base_metadata)]


def chunk_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for index, chunk in enumerate(chunks):
        digest = hashlib.sha256(
            (
                str(chunk.metadata.get("source_id", ""))
                + str(chunk.metadata.get("page", ""))
                + chunk.page_content
            ).encode()
        ).hexdigest()[:12]
        chunk.metadata["chunk_id"] = f"{chunk.metadata.get('source_id', 'doc')}-{index}-{digest}"
        chunk.page_content = _clean_text(chunk.page_content)
    return [chunk for chunk in chunks if len(chunk.page_content) >= MIN_CHUNK_CHARACTERS]


def _embedding_model_name() -> str:
    return os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip() or DEFAULT_EMBEDDING_MODEL


def _embedding_cache_dir(value: str | Path | None = None) -> Path:
    if value is not None:
        return Path(value)
    return Path(os.getenv("EMBEDDING_CACHE_DIR", str(DEFAULT_EMBEDDING_CACHE_DIR)))


def _embedding_enabled_default() -> bool:
    return os.getenv("HYBRID_SEARCH_ENABLED", "true").strip().casefold() not in {
        "0", "false", "no", "off",
    }


def _register_embedding_model(model_name: str) -> None:
    """Daftarkan varian ONNX q8 E5 small yang belum ada di katalog FastEmbed."""
    if model_name != DEFAULT_EMBEDDING_MODEL:
        return
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    supported = {
        str(item.get("model", "")).casefold()
        for item in TextEmbedding.list_supported_models()
        if isinstance(item, dict)
    }
    if model_name.casefold() in supported:
        return
    TextEmbedding.add_custom_model(
        model=model_name,
        pooling=PoolingType.MEAN,
        normalization=True,
        sources=ModelSource(hf=DEFAULT_EMBEDDING_SOURCE),
        dim=384,
        model_file="onnx/model_quantized.onnx",
        description="Multilingual E5 small ONNX q8 untuk retrieval bahasa Indonesia",
        license="mit",
        size_in_gb=0.14,
    )


def _load_embedding_model(model_name: str, cache_dir: str | Path) -> Any:
    from fastembed import TextEmbedding

    _register_embedding_model(model_name)
    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    try:
        threads = max(1, int(os.getenv("EMBEDDING_THREADS", "2")))
    except ValueError:
        threads = 2
    return TextEmbedding(
        model_name=model_name,
        cache_dir=str(cache_path),
        threads=threads,
    )


def _normalize_rows(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _embed_with_model(model: Any, texts: list[str]) -> np.ndarray:
    """Embed teks memakai FastEmbed atau embedder uji yang disuntikkan."""
    if hasattr(model, "embed"):
        vectors = list(model.embed(texts, batch_size=16))
    elif hasattr(model, "embed_documents"):
        vectors = model.embed_documents(texts)
    elif callable(model):
        vectors = model(texts)
    else:
        raise TypeError("Embedder tidak mempunyai metode embed")
    return _normalize_rows(np.asarray(vectors, dtype=np.float32))


def _embedding_prefix(model_name: str, kind: str) -> str:
    return f"{kind}: " if "e5" in model_name.casefold() else ""


def _document_embedding_text(document: Document, model_name: str) -> str:
    publisher = str(document.metadata.get("publisher", "")).strip()
    title = str(document.metadata.get("title", "")).strip()
    heading = ". ".join(part for part in [publisher, title] if part)
    text = f"{heading}. {document.page_content}" if heading else document.page_content
    return _embedding_prefix(model_name, "passage") + text


class HybridRetriever(BaseRetriever):
    """Retriever LangChain hybrid TF-IDF dan embedding semantik lokal.

    TF-IDF dan embedding masing-masing menghasilkan peringkat kandidat.
    Peringkat digabungkan dengan Reciprocal Rank Fusion agar skala skor yang
    berbeda tidak perlu dijumlahkan secara langsung. Bila embedding tidak
    tersedia, kelas ini tetap bekerja sebagai retriever TF-IDF.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: list[Document] = Field(default_factory=list)
    vectorizer: Any = None
    matrix: Any = None
    embedding_matrix: Any = None
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dim: int | None = None
    embedding_cache_dir: str = str(DEFAULT_EMBEDDING_CACHE_DIR)
    embedding_error: str | None = None
    k: int = 4
    min_score: float = 0.05
    _embedding_client: Any = None
    _embedding_lock: Any = None

    @property
    def hybrid_ready(self) -> bool:
        return bool(
            self.documents
            and self.embedding_matrix is not None
            and len(self.embedding_matrix) == len(self.documents)
        )

    @property
    def retrieval_mode(self) -> str:
        if self.hybrid_ready:
            return "hybrid_tfidf_embedding"
        if self.documents and self.vectorizer is not None and self.matrix is not None:
            return "tfidf_fallback"
        return "index_not_built"

    def status(self) -> dict[str, Any]:
        return {
            "retrieval_mode": self.retrieval_mode,
            "hybrid_ready": self.hybrid_ready,
            "embedding_model": self.embedding_model if self.hybrid_ready else None,
            "embedding_dim": self.embedding_dim if self.hybrid_ready else None,
            "embedding_error": self.embedding_error,
            "rag_chunks": len(self.documents),
        }

    def _get_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        return [document for document, _ in self.search_with_scores(query)]

    async def _aget_relevant_documents(self, query: str, *, run_manager: Any = None) -> list[Document]:
        return self._get_relevant_documents(query, run_manager=run_manager)

    def _lexical_ranking(
        self,
        query: str,
        *,
        limit: int = CANDIDATE_POOL_SIZE,
        overlap_query: str | None = None,
    ) -> list[tuple[int, float]]:
        if not self.documents or self.vectorizer is None or self.matrix is None:
            return []
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).ravel()
        ranked = np.argsort(scores)[::-1]
        # Bila query leksikal diperluas dengan sinonim, tumpang tindih tetap
        # dinilai dari konsep pertanyaan asli. Sinonim hanya membantu skor
        # TF-IDF dan tidak boleh menaikkan syarat tumpang tindih.
        query_terms = self._confidence_terms(overlap_query or query)
        results: list[tuple[int, float]] = []
        for position in ranked:
            score = float(scores[position])
            if score < self.min_score:
                continue
            document = self.documents[int(position)]
            content_terms = set(re.findall(r"[a-z0-9]+", document.page_content.casefold()))
            overlap = sum(
                1
                for term in query_terms
                if CONFIDENCE_SYNONYMS.get(term, {term}) & content_terms
            )
            # Pertanyaan unsupported sering hanya cocok pada kata umum.
            # Minimal separuh istilah penting query harus muncul di chunk
            # untuk jalur leksikal. Jalur semantik tetap dapat menemukan
            # parafrasa yang istilah permukaannya berbeda.
            required_overlap = max(2, (len(query_terms) + 1) // 2)
            if query_terms and overlap < min(required_overlap, len(query_terms)):
                continue
            results.append((int(position), score))
            if len(results) >= limit:
                break
        return results

    def _get_embedding_client(self) -> Any:
        if self._embedding_client is not None:
            return self._embedding_client
        if self._embedding_lock is None:
            self._embedding_lock = threading.Lock()
        with self._embedding_lock:
            if self._embedding_client is None:
                self._embedding_client = _load_embedding_model(
                    self.embedding_model,
                    _embedding_cache_dir(self.embedding_cache_dir),
                )
        return self._embedding_client

    def _semantic_ranking(
        self, query: str, *, limit: int = CANDIDATE_POOL_SIZE
    ) -> list[tuple[int, float]]:
        if not self.hybrid_ready:
            return []
        try:
            client = self._get_embedding_client()
            query_text = _embedding_prefix(self.embedding_model, "query") + query
            query_vector = _embed_with_model(client, [query_text])[0]
            matrix = _normalize_rows(np.asarray(self.embedding_matrix, dtype=np.float32))
            if matrix.shape[1] != query_vector.shape[0]:
                raise ValueError(
                    f"Dimensi embedding index {matrix.shape[1]} tidak sama dengan query {query_vector.shape[0]}"
                )
            scores = matrix @ query_vector
            ranked = np.argsort(scores)[::-1][:limit]
            return [(int(position), float(scores[position])) for position in ranked]
        except Exception as exc:
            # Kegagalan model semantik tidak boleh mematikan pencarian
            # dokumen. TF-IDF tetap menjadi jalur cadangan yang aman.
            self.embedding_error = f"{type(exc).__name__}: {exc}"
            return []

    def _rankings(
        self,
        query: str,
        *,
        lexical_query: str | None = None,
    ) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
        lexical = self._lexical_ranking(
            lexical_query or query,
            overlap_query=query,
        )
        semantic = self._semantic_ranking(query)
        return lexical, semantic

    def search_with_scores(self, query: str) -> list[tuple[Document, float]]:
        lexical, semantic = self._rankings(query)
        return self._fuse_rankings(lexical, semantic)

    def _fuse_rankings(
        self,
        lexical: list[tuple[int, float]],
        semantic: list[tuple[int, float]],
    ) -> list[tuple[Document, float]]:
        if not lexical and not semantic:
            return []
        lexical_scores = dict(lexical)
        semantic_scores = dict(semantic)
        lexical_ranks = {position: rank for rank, (position, _) in enumerate(lexical, start=1)}
        semantic_ranks = {position: rank for rank, (position, _) in enumerate(semantic, start=1)}
        positions = set(lexical_ranks) | set(semantic_ranks)
        fused: list[tuple[int, float]] = []
        for position in positions:
            score = 0.0
            if position in lexical_ranks:
                score += LEXICAL_WEIGHT / (RRF_K + lexical_ranks[position])
            if position in semantic_ranks:
                score += SEMANTIC_WEIGHT / (RRF_K + semantic_ranks[position])
            fused.append((position, score))
        # Bila skor RRF sama, chunk dengan bukti semantik lebih kuat didahulukan,
        # lalu bukti leksikal. Tanpa penentu seri ini, chunk yang hanya muncul
        # di satu jalur dapat menggeser chunk jawaban hanya karena urutan awal.
        fused.sort(
            key=lambda item: (
                item[1],
                semantic_scores.get(item[0], 0.0),
                lexical_scores.get(item[0], 0.0),
            ),
            reverse=True,
        )

        max_possible = (LEXICAL_WEIGHT + SEMANTIC_WEIGHT) / (RRF_K + 1)
        results: list[tuple[Document, float]] = []
        for position, rrf_score in fused[: self.k]:
            normalized = rrf_score / max_possible if semantic else lexical_scores.get(position, 0.0)
            document = self.documents[position]
            copied = Document(
                page_content=document.page_content,
                metadata={
                    **document.metadata,
                    "score": round(float(normalized), 4),
                    "hybrid_score": round(float(normalized), 4),
                    "rrf_score": round(float(rrf_score), 6),
                    "lexical_score": round(float(lexical_scores.get(position, 0.0)), 4),
                    "semantic_score": (
                        round(float(semantic_scores[position]), 4)
                        if position in semantic_scores
                        else None
                    ),
                    "lexical_rank": lexical_ranks.get(position),
                    "semantic_rank": semantic_ranks.get(position),
                    "retrieval_mode": "hybrid_tfidf_embedding" if semantic else "tfidf_fallback",
                },
            )
            results.append((copied, float(normalized)))
        return results

    @staticmethod
    def _confidence_terms(query: str) -> set[str]:
        terms: set[str] = set()
        for term in re.findall(r"[a-z0-9]+", query.casefold()):
            # Akhiran posesif Indonesia tidak mengubah konsep pertanyaan.
            # Contoh syaratnya dinilai sebagai syarat agar pertanyaan sah
            # tidak terkena batas konsep tidak dikenal.
            if term.endswith("nya") and len(term) > 6:
                term = term[:-3]
            if len(term) >= 3 and term not in CONFIDENCE_STOPWORDS:
                terms.add(term)
        return terms

    def _expanded_confidence_query(self, query: str) -> str:
        additions: set[str] = set()
        for term in self._confidence_terms(query):
            additions.update(CONFIDENCE_SYNONYMS.get(term, set()))
        additions.difference_update(self._confidence_terms(query))
        return query + (" " + " ".join(sorted(additions)) if additions else "")

    def search_with_confidence(
        self, query: str
    ) -> tuple[list[tuple[Document, float]], dict[str, Any]]:
        """Cari dokumen dan hitung confidence kekuatan buktinya.

        Confidence hybrid menggabungkan kekuatan TF-IDF, kekuatan embedding,
        cakupan istilah penting berbobot IDF, kesepakatan dua jalur pencarian,
        dan dukungan jumlah dokumen. Skor ini adalah kekuatan bukti dari
        dokumen resmi, bukan probabilitas mutlak bahwa jawaban benar.

        Konsep yang sama sekali tidak dikenal tetap dibatasi, kecuali bukti
        semantik dan leksikal sama-sama kuat. Pengecualian itu diperlukan agar
        parafrasa yang sah tidak ditolak hanya karena memakai kata baru,
        sedangkan pertanyaan berisi konsep asing seperti cashback iPhone
        tetap tidak dijawab dari dokumen deposito.
        """
        expanded_query = self._expanded_confidence_query(query)
        lexical, semantic = self._rankings(query, lexical_query=expanded_query)
        results = self._fuse_rankings(lexical, semantic)
        terms = self._confidence_terms(query)
        if not results or self.vectorizer is None or not terms:
            return results, {
                "confidence_level": 0.0,
                "confidence_label": "Rendah",
                "confidence_threshold": CONFIDENCE_THRESHOLD,
                "top_score": 0.0,
                "lexical_score": 0.0,
                "semantic_score": None,
                "term_coverage": 0.0,
                "agreement": 0.0,
                "support": 0.0,
                "retrieval_mode": self.retrieval_mode,
                "capped": False,
            }

        vocabulary = self.vectorizer.vocabulary_
        idf = self.vectorizer.idf_
        max_idf = float(np.max(idf)) if len(idf) else 1.0
        union_terms: set[str] = set()
        for document, _ in results[:3]:
            union_terms.update(
                re.findall(r"[a-z0-9]+", document.page_content.casefold())
            )

        weighted_total = 0.0
        weighted_matched = 0.0
        unknown_terms: set[str] = set()
        for term in terms:
            alternatives = CONFIDENCE_SYNONYMS.get(term, {term})
            weight = max(
                float(idf[vocabulary[alternative]])
                if alternative in vocabulary
                else max_idf
                for alternative in alternatives
            )
            weighted_total += weight
            if alternatives & union_terms:
                weighted_matched += weight
            if (
                term not in CONFIDENCE_DOMAIN_TERMS
                and all(alternative not in vocabulary for alternative in alternatives)
            ):
                unknown_terms.add(term)

        lexical_top = float(lexical[0][1]) if lexical else 0.0
        semantic_top = float(semantic[0][1]) if semantic else None
        lexical_strength = min(1.0, lexical_top / 0.25)
        semantic_strength = (
            max(0.0, min(1.0, (semantic_top - 0.80) / 0.10))
            if semantic_top is not None
            else 0.0
        )
        term_coverage = weighted_matched / weighted_total if weighted_total else 0.0
        lexical_top_positions = {position for position, _ in lexical[:3]}
        semantic_top_positions = {position for position, _ in semantic[:3]}
        agreement = (
            len(lexical_top_positions & semantic_top_positions) / 3
            if lexical_top_positions and semantic_top_positions
            else 0.0
        )
        support = min(1.0, len(results) / 3)

        if semantic:
            level = (
                0.20 * lexical_strength
                + 0.35 * semantic_strength
                + 0.35 * term_coverage
                + 0.05 * agreement
                + 0.05 * support
            )
        else:
            level = 0.40 * lexical_strength + 0.45 * term_coverage + 0.15 * support

        has_domain_term = bool(terms & CONFIDENCE_DOMAIN_TERMS)
        strong_semantic_rescue = bool(
            semantic_top is not None
            and semantic_top >= 0.86
            and lexical_strength >= 0.45
            and term_coverage >= 0.45
            and agreement >= 1 / 3
        )
        out_of_scope = any(
            re.search(pattern, query.casefold())
            for pattern in CONFIDENCE_OUT_OF_SCOPE_PATTERNS
        )
        capped = out_of_scope or (
            bool(unknown_terms or not has_domain_term) and not strong_semantic_rescue
        )
        if capped:
            level = min(level, CONFIDENCE_CAP)
        level = round(max(0.0, min(1.0, level)), 4)
        return results, {
            "confidence_level": level,
            "confidence_label": confidence_label(level),
            "confidence_threshold": CONFIDENCE_THRESHOLD,
            "top_score": round(float(results[0][1]), 4),
            "lexical_score": round(lexical_top, 4),
            "semantic_score": round(semantic_top, 4) if semantic_top is not None else None,
            "term_coverage": round(term_coverage, 4),
            "agreement": round(agreement, 4),
            "support": round(support, 4),
            "retrieval_mode": "hybrid_tfidf_embedding" if semantic else "tfidf_fallback",
            "unknown_terms": sorted(unknown_terms),
            "capped": capped,
        }


# Nama lama dipertahankan agar kode dan index lama tetap kompatibel.
TfidfRetriever = HybridRetriever


def build_retriever(
    documents: list[Document],
    *,
    k: int = 4,
    embedding_enabled: bool | None = None,
    embedding_model: str | None = None,
    embedding_cache_dir: str | Path | None = None,
    embedder: Any = None,
) -> HybridRetriever:
    if not documents:
        return HybridRetriever(documents=[], k=k)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform([document.page_content for document in documents])
    model_name = embedding_model or _embedding_model_name()
    cache_dir = _embedding_cache_dir(embedding_cache_dir)
    enabled = False if embedding_enabled is None else embedding_enabled

    embedding_matrix = None
    embedding_dim = None
    embedding_error = None
    embedding_client = None
    if enabled or embedder is not None:
        try:
            embedding_client = embedder or _load_embedding_model(model_name, cache_dir)
            texts = [_document_embedding_text(document, model_name) for document in documents]
            embedding_matrix = _embed_with_model(embedding_client, texts)
            if embedding_matrix.shape[0] != len(documents):
                raise ValueError("Jumlah embedding tidak sama dengan jumlah chunk")
            embedding_dim = int(embedding_matrix.shape[1])
        except Exception as exc:
            embedding_matrix = None
            embedding_dim = None
            embedding_client = None
            embedding_error = f"{type(exc).__name__}: {exc}"

    retriever = HybridRetriever(
        documents=documents,
        vectorizer=vectorizer,
        matrix=matrix,
        embedding_matrix=embedding_matrix,
        embedding_model=model_name,
        embedding_dim=embedding_dim,
        embedding_cache_dir=str(cache_dir),
        embedding_error=embedding_error,
        k=k,
    )
    retriever._embedding_client = embedding_client
    return retriever


def save_index(retriever: HybridRetriever, path: str | Path = DEFAULT_INDEX) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "version": 2,
            "documents": retriever.documents,
            "vectorizer": retriever.vectorizer,
            "matrix": retriever.matrix,
            "embedding_matrix": retriever.embedding_matrix,
            "embedding_model": retriever.embedding_model,
            "embedding_dim": retriever.embedding_dim,
            "embedding_cache_dir": retriever.embedding_cache_dir,
            "embedding_error": retriever.embedding_error,
            "retrieval_mode": retriever.retrieval_mode,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "k": retriever.k,
        },
        path,
    )


def load_retriever(path: str | Path = DEFAULT_INDEX, *, k: int = 4) -> HybridRetriever:
    path = Path(path)
    if not path.exists():
        return HybridRetriever(documents=[], k=k)
    payload = joblib.load(path)
    cache_dir = _embedding_cache_dir(payload.get("embedding_cache_dir"))
    return HybridRetriever(
        documents=payload.get("documents", []),
        vectorizer=payload.get("vectorizer"),
        matrix=payload.get("matrix"),
        embedding_matrix=payload.get("embedding_matrix"),
        embedding_model=payload.get("embedding_model") or _embedding_model_name(),
        embedding_dim=payload.get("embedding_dim"),
        embedding_cache_dir=str(cache_dir),
        embedding_error=payload.get("embedding_error"),
        k=k,
    )
def ingest_sources(
    manifest_path: str | Path = DEFAULT_MANIFEST,
    index_path: str | Path = DEFAULT_INDEX,
    report_path: str | Path = DEFAULT_REPORT,
    *,
    embedding_enabled: bool | None = None,
    embedding_model: str | None = None,
    embedding_cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    sources = load_manifest(manifest_path)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    all_documents: list[Document] = []
    source_reports: list[dict[str, Any]] = []

    for source in sources:
        try:
            content = fetch_url(source["url"])
            documents = extract_documents(source, content, retrieved_at)
            if not documents:
                raise ValueError("tidak ada teks yang bisa diekstrak")
            all_documents.extend(documents)
            source_reports.append(
                {
                    "id": source["id"],
                    "publisher": source["publisher"],
                    "title": source["title"],
                    "url": source["url"],
                    "status": "ok",
                    "bytes": len(content),
                    "documents": len(documents),
                    "characters": sum(len(document.page_content) for document in documents),
                }
            )
        except Exception as exc:
            source_reports.append(
                {
                    "id": source["id"],
                    "publisher": source["publisher"],
                    "title": source["title"],
                    "url": source["url"],
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    chunks = chunk_documents(all_documents)
    if not chunks:
        raise RuntimeError("Semua sumber RAG gagal diunduh atau diekstrak")
    retriever = build_retriever(
        chunks,
        embedding_enabled=_embedding_enabled_default() if embedding_enabled is None else embedding_enabled,
        embedding_model=embedding_model,
        embedding_cache_dir=embedding_cache_dir,
    )
    save_index(retriever, index_path)
    report = {
        "retrieved_at": retrieved_at,
        "sources_total": len(sources),
        "sources_ok": sum(1 for item in source_reports if item["status"] == "ok"),
        "sources_failed": sum(1 for item in source_reports if item["status"] != "ok"),
        "documents": len(all_documents),
        "chunks": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "min_chunk_characters": MIN_CHUNK_CHARACTERS,
        "retrieval_mode": retriever.retrieval_mode,
        "hybrid_ready": retriever.hybrid_ready,
        "embedding_model": retriever.embedding_model if retriever.hybrid_ready else None,
        "embedding_dim": retriever.embedding_dim if retriever.hybrid_ready else None,
        "embedding_error": retriever.embedding_error,
        "index_path": str(index_path),
        "sources": source_reports,
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Unduh sumber resmi dan bangun index RAG")
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--index", default=str(DEFAULT_INDEX))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--embedding-model", default=None)
    parser.add_argument("--embedding-cache-dir", default=None)
    parser.add_argument("--no-embedding", action="store_true")
    args = parser.parse_args()
    report = ingest_sources(
        args.manifest,
        args.index,
        args.report,
        embedding_enabled=False if args.no_embedding else None,
        embedding_model=args.embedding_model,
        embedding_cache_dir=args.embedding_cache_dir,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
