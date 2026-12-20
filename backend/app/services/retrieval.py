"""Hybrid Search Engine: Sparse BM25 + Dense Semantic Embeddings + Reciprocal Rank Fusion (RRF).

Supports bilingual Indonesian & English banking/fintech query expansion, pluggable
embedding providers (local dense SVD+subword, Gemini text-embedding-004, OpenAI
text-embedding-3-small), and calibrated confidence scoring for anti-hallucination abstention.
"""

from dataclasses import dataclass
import math
import re
from typing import Optional

import httpx
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from app.core.config import settings
from app.models.schemas import DocumentChunk, RetrievalMethod


STOPWORDS = {
    # English
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into",
    "is", "it", "its", "may", "must", "of", "on", "or", "our", "per", "should", "that",
    "the", "their", "them", "there", "these", "they", "this", "to", "was", "we", "were",
    "what", "when", "where", "which", "who", "why", "will", "with", "would", "you", "your",
    # Indonesian
    "apa", "apakah", "atau", "bagaimana", "bagi", "berapa", "bisa", "dalam", "dan", "dari",
    "dengan", "di", "itu", "jika", "kami", "karena", "ke", "kita", "lebih", "maka", "mana",
    "mengapa", "menurut", "oleh", "pada", "para", "saat", "saja", "saya", "sebagai",
    "sebuah", "secara", "sedang", "sehingga", "selama", "semua", "serta", "siapa", "sudah",
    "telah", "tentang", "terhadap", "tersebut", "tidak", "untuk", "yang",
}

# Bilingual Indonesian <-> English banking/fintech synonym map for robust cross-lingual retrieval
DOMAIN_SYNONYMS: dict[str, list[str]] = {
    "laba": ["profit", "earnings", "net"],
    "keuntungan": ["profit", "earnings"],
    "bersih": ["net"],
    "pendapatan": ["income", "revenue"],
    "bunga": ["interest", "nim"],
    "kredit": ["credit", "loan", "loans"],
    "pinjaman": ["loan", "loans", "facility"],
    "macet": ["npl", "non-performing", "default"],
    "modal": ["capital", "car", "kpmm", "cet1"],
    "aset": ["assets"],
    "dana": ["funds", "dpk", "deposit", "casa"],
    "nasabah": ["customer", "borrower", "applicant", "client"],
    "penghasilan": ["income", "salary"],
    "gaji": ["income", "payroll"],
    "agunan": ["collateral", "appraisal", "kjpp"],
    "jaminan": ["collateral", "ltv"],
    "kpr": ["mortgage", "residential", "ltv"],
    "kta": ["personal", "unsecured"],
    "persetujuan": ["approval", "authority", "doa"],
    "batas": ["limit", "maximum", "threshold", "cap"],
    "maksimal": ["maximum", "max", "cap"],
    "minimal": ["minimum", "min"],
    "pencucian": ["aml", "money", "laundering"],
    "mencurigakan": ["suspicious", "str", "ltkm"],
    "tunai": ["cash", "ctr", "ltkt"],
    "pelaporan": ["reporting", "ppatk", "report"],
    "laporan": ["report", "reporting", "annual"],
    "penyimpanan": ["retention", "archive", "record"],
    "retensi": ["retention", "years"],
    "sanksi": ["sanctions", "ofac", "dttot"],
    "peringatan": ["warning", "ews"],
    "restrukturisasi": ["restructuring", "distressed"],
    "pengecualian": ["exception", "exceptions"],
    "biometrik": ["biometric", "liveness", "dukcapil", "kyc"],
    "pejabat": ["pep", "politically", "exposed"],
    "digital": ["nusapay", "mobile", "digital"],
    "target": ["guidance", "target", "fy2026"],
    "investasi": ["capex", "investment", "ai"],
    "hijau": ["green", "esg", "sustainable"],
}


def tokenize(text: str, remove_stopwords: bool = True, expand_synonyms: bool = False) -> list[str]:
    """Financial-aware tokenizer preserving numbers, decimals, percentages, and acronyms."""
    normalized = text.lower()
    # Keep decimals like 18.42, 5.42%, 98.5%, and alphanumeric acronyms like fy2025, pojk, kol1
    raw_tokens = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*%?", normalized)
    tokens: list[str] = []
    for tok in raw_tokens:
        clean = tok.strip(".-")
        if not clean:
            continue
        if remove_stopwords and clean in STOPWORDS:
            continue
        tokens.append(clean)
        if expand_synonyms and clean in DOMAIN_SYNONYMS:
            tokens.extend(DOMAIN_SYNONYMS[clean])
    return tokens


@dataclass
class RetrievedChunk:
    chunk: DocumentChunk
    combined_score: float
    bm25_score: float
    vector_score: float
    rrf_score: float
    lexical_coverage: float


class HybridRetriever:
    """In-memory Hybrid Search index combining BM25Okapi + Dense Vector Similarity + RRF."""

    RRF_K = 60

    def __init__(self) -> None:
        self.chunks: list[DocumentChunk] = []
        self._bm25: Optional[BM25Okapi] = None
        self._chunk_token_sets: list[set[str]] = []

        # Local semantic vectorizers (word + char_wb subword + optional LSA dense projection)
        self._word_vectorizer: Optional[TfidfVectorizer] = None
        self._char_vectorizer: Optional[TfidfVectorizer] = None
        self._svd: Optional[TruncatedSVD] = None
        self._word_matrix = None
        self._char_matrix = None
        self._lsa_matrix: Optional[np.ndarray] = None

        # Cloud dense embedding matrix (used when Gemini/OpenAI embeddings are active)
        self._cloud_embeddings: Optional[np.ndarray] = None
        self._embedding_mode: str = "local"

    def build_index(self, chunks: list[DocumentChunk]) -> None:
        """Rebuild sparse BM25 and dense semantic vector indexes for all chunks."""
        self.chunks = list(chunks)
        self._cloud_embeddings = None
        self._embedding_mode = "local"

        if not self.chunks:
            self._bm25 = None
            self._chunk_token_sets = []
            self._word_vectorizer = None
            self._char_vectorizer = None
            self._svd = None
            self._word_matrix = None
            self._char_matrix = None
            self._lsa_matrix = None
            return

        corpus_texts = [f"{c.section_title} {c.filename.replace('_', ' ')} {c.text}" for c in self.chunks]
        tokenized_corpus = [tokenize(t, remove_stopwords=True, expand_synonyms=False) for t in corpus_texts]
        self._chunk_token_sets = [set(toks) for toks in tokenized_corpus]
        self._bm25 = BM25Okapi(tokenized_corpus)

        # Build word-level TF-IDF (unigrams + bigrams)
        self._word_vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9.\-%]*\b",
        )
        self._word_matrix = self._word_vectorizer.fit_transform(corpus_texts)

        # Build subword character n-gram TF-IDF (captures morphological & cross-term similarity)
        self._char_vectorizer = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=1,
            max_features=12000,
        )
        self._char_matrix = self._char_vectorizer.fit_transform(corpus_texts)

        # Build Dense LSA semantic vectors via TruncatedSVD when corpus has enough chunks
        n_docs, n_feats = self._word_matrix.shape
        if n_docs >= 4 and n_feats >= 4:
            n_components = min(48, n_docs - 1, n_feats - 1)
            self._svd = TruncatedSVD(n_components=n_components, random_state=42)
            raw_lsa = self._svd.fit_transform(self._word_matrix)
            self._lsa_matrix = normalize(raw_lsa, norm="l2")
        else:
            self._svd = None
            self._lsa_matrix = None

    async def maybe_build_cloud_embeddings(self) -> None:
        """Optionally compute Gemini/OpenAI dense embeddings when cloud provider is configured."""
        mode = settings.active_embedding_provider
        if mode == "local" or not self.chunks:
            self._embedding_mode = "local"
            return

        texts = [f"{c.section_title}: {c.text}" for c in self.chunks]
        try:
            vectors = await self._embed_texts_cloud(texts, mode)
            if vectors is not None and len(vectors) == len(self.chunks):
                self._cloud_embeddings = normalize(np.asarray(vectors, dtype=np.float32), norm="l2")
                self._embedding_mode = mode
        except Exception:
            # Graceful fallback to local dense semantic index if cloud API fails
            self._cloud_embeddings = None
            self._embedding_mode = "local"

    async def _embed_texts_cloud(self, texts: list[str], provider: str) -> Optional[list[list[float]]]:
        async with httpx.AsyncClient(timeout=20.0) as client:
            if provider == "gemini" and settings.gemini_api_key:
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{settings.gemini_embedding_model}:batchEmbedContents?key={settings.gemini_api_key}"
                )
                payload = {
                    "requests": [
                        {
                            "model": f"models/{settings.gemini_embedding_model}",
                            "content": {"parts": [{"text": t[:2000]}]},
                        }
                        for t in texts
                    ]
                }
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
                data = resp.json()
                return [item["values"] for item in data.get("embeddings", [])]

            if provider == "openai" and settings.openai_api_key:
                resp = await client.post(
                    "https://api.openai.com/v1/embeddings",
                    headers={"Authorization": f"Bearer {settings.openai_api_key}"},
                    json={"model": settings.openai_embedding_model, "input": [t[:2000] for t in texts]},
                )
                resp.raise_for_status()
                data = resp.json()
                ordered = sorted(data["data"], key=lambda item: item["index"])
                return [item["embedding"] for item in ordered]
        return None

    async def _compute_vector_scores(self, expanded_query: str) -> np.ndarray:
        n = len(self.chunks)
        if n == 0:
            return np.zeros(0, dtype=np.float32)

        # Use cloud dense embeddings if available
        if self._cloud_embeddings is not None and self._embedding_mode in {"gemini", "openai"}:
            try:
                q_vecs = await self._embed_texts_cloud([expanded_query], self._embedding_mode)
                if q_vecs:
                    q_vec = normalize(np.asarray(q_vecs[0], dtype=np.float32).reshape(1, -1), norm="l2")[0]
                    sims = np.clip(self._cloud_embeddings @ q_vec, 0.0, 1.0)
                    return sims
            except Exception:
                pass

        # Local dense semantic + subword similarity
        q_word = self._word_vectorizer.transform([expanded_query])
        word_sim = (self._word_matrix @ q_word.T).toarray().ravel()

        q_char = self._char_vectorizer.transform([expanded_query])
        char_sim = (self._char_matrix @ q_char.T).toarray().ravel()

        if self._svd is not None and self._lsa_matrix is not None:
            q_lsa = self._svd.transform(q_word)
            norm_val = np.linalg.norm(q_lsa)
            if norm_val > 1e-8:
                q_lsa = q_lsa / norm_val
                lsa_sim = np.clip((self._lsa_matrix @ q_lsa.T).ravel(), 0.0, 1.0)
            else:
                lsa_sim = np.zeros(n, dtype=np.float32)
            # Blend word TF-IDF cosine, dense LSA semantic cosine, and char subword cosine
            return np.clip(0.45 * word_sim + 0.30 * lsa_sim + 0.25 * char_sim, 0.0, 1.0)

        return np.clip(0.65 * word_sim + 0.35 * char_sim, 0.0, 1.0)

    async def search(
        self,
        query: str,
        top_k: int = 5,
        method: RetrievalMethod = RetrievalMethod.HYBRID_RRF,
        hybrid_alpha: float = 0.55,
        doc_ids: Optional[list[str]] = None,
    ) -> list[RetrievedChunk]:
        """Execute sparse BM25, dense vector, or Hybrid RRF search with calibrated confidence."""
        if not self.chunks or self._bm25 is None:
            return []

        raw_query_tokens = tokenize(query, remove_stopwords=True, expand_synonyms=False)
        expanded_tokens = tokenize(query, remove_stopwords=True, expand_synonyms=True)
        expanded_query = " ".join(expanded_tokens) if expanded_tokens else query

        # 1. Sparse BM25 scores
        bm25_raw = np.asarray(self._bm25.get_scores(expanded_tokens), dtype=np.float64)
        # Smooth saturation so strong exact matches approach 1.0 while irrelevant chunks stay near 0.0
        bm25_norm = np.array([1.0 - math.exp(-max(0.0, s) / 4.2) for s in bm25_raw], dtype=np.float64)

        # 2. Dense Vector similarity scores
        vec_scores = await self._compute_vector_scores(expanded_query)

        # Optional document filter mask
        allowed_doc_set = set(doc_ids) if doc_ids else None
        candidate_indices = [
            i for i, chunk in enumerate(self.chunks)
            if allowed_doc_set is None or chunk.doc_id in allowed_doc_set
        ]
        if not candidate_indices:
            return []

        # 3. Compute ranks for Reciprocal Rank Fusion
        bm25_order = sorted(candidate_indices, key=lambda idx: bm25_raw[idx], reverse=True)
        vec_order = sorted(candidate_indices, key=lambda idx: vec_scores[idx], reverse=True)

        bm25_ranks = {idx: rank for rank, idx in enumerate(bm25_order, start=1)}
        vec_ranks = {idx: rank for rank, idx in enumerate(vec_order, start=1)}

        max_possible_rrf = 1.0 / (self.RRF_K + 1)

        # Informative query tokens (deduplicated) for lexical grounding coverage
        informative_tokens = list(dict.fromkeys(expanded_tokens or raw_query_tokens))
        base_token_count = max(1, len(set(raw_query_tokens)))

        results: list[RetrievedChunk] = []
        for idx in candidate_indices:
            b_raw = float(bm25_raw[idx])
            b_norm = float(bm25_norm[idx])
            v_score = float(vec_scores[idx])

            rrf_raw = (
                hybrid_alpha / (self.RRF_K + vec_ranks[idx])
                + (1.0 - hybrid_alpha) / (self.RRF_K + bm25_ranks[idx])
            )
            rrf_norm = min(1.0, rrf_raw / max_possible_rrf)

            # Lexical overlap coverage against chunk tokens
            chunk_toks = self._chunk_token_sets[idx]
            matched_base = sum(1 for t in set(raw_query_tokens) if t in chunk_toks)
            matched_expanded = sum(1 for t in set(informative_tokens) if t in chunk_toks)
            lexical_cov = min(1.0, max(matched_base, min(matched_expanded, base_token_count)) / base_token_count)

            # Calibrated confidence score per retrieval mode
            if method == RetrievalMethod.BM25:
                # Primarily driven by BM25 strength + exact coverage
                calibrated = 0.68 * b_norm + 0.32 * lexical_cov
                if lexical_cov < 0.28 and b_raw < 3.5:
                    calibrated *= 0.45
                rank_key = b_raw + 0.001 * lexical_cov
            elif method == RetrievalMethod.VECTOR:
                # Primarily driven by dense cosine similarity + light grounding floor
                calibrated = 0.72 * min(1.0, v_score * 1.45) + 0.28 * lexical_cov
                if lexical_cov < 0.28 and v_score < 0.24:
                    calibrated *= 0.45
                rank_key = v_score
            else:
                # Hybrid RRF: combine dense & sparse ranks with calibrated evidence strength
                evidence = 0.42 * min(1.0, v_score * 1.35) + 0.34 * b_norm + 0.24 * lexical_cov
                # Dampen incidental single-word matches (e.g. "2026" or "score") for strict anti-hallucination
                if (lexical_cov < 0.28 and v_score < 0.24) or (b_raw < 1.2 and v_score < 0.16):
                    evidence *= 0.42
                calibrated = evidence
                # Rank primarily by RRF fusion modulated by actual evidence strength
                rank_key = 0.65 * rrf_norm + 0.35 * evidence

            results.append(
                RetrievedChunk(
                    chunk=self.chunks[idx],
                    combined_score=round(float(np.clip(calibrated, 0.0, 0.99)), 4),
                    bm25_score=round(b_norm, 4),
                    vector_score=round(v_score, 4),
                    rrf_score=round(rrf_norm, 4),
                    lexical_coverage=round(lexical_cov, 4),
                )
            )
            # Attach temporary sort key on object
            results[-1]._sort_key = rank_key  # type: ignore[attr-defined]

        results.sort(key=lambda r: getattr(r, "_sort_key", r.combined_score), reverse=True)
        return results[:top_k]
