"""Pydantic v2 request and response schemas for FinSight RAG."""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class RetrievalMethod(str, Enum):
    HYBRID_RRF = "hybrid_rrf"
    VECTOR = "vector"
    BM25 = "bm25"


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    section_title: str
    text: str
    token_count: int
    char_start: int = 0
    char_end: int = 0


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    file_type: str
    page_count: int
    chunk_count: int
    total_tokens: int
    uploaded_at: str
    is_sample: bool = False


class IngestResponse(BaseModel):
    document: DocumentInfo
    message: str


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=1500)
    top_k: int = Field(default=5, ge=1, le=12)
    retrieval_method: RetrievalMethod = RetrievalMethod.HYBRID_RRF
    hybrid_alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    abstention_threshold: float = Field(default=0.35, ge=0.0, le=0.95)
    doc_ids: Optional[list[str]] = None
    provider_override: Optional[str] = Field(default=None, pattern="^(auto|local|gemini|openai)$")


class Citation(BaseModel):
    index: int
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    section_title: str
    snippet: str
    full_text: str
    combined_score: float
    bm25_score: float
    vector_score: float
    rrf_score: float


class QueryMetrics(BaseModel):
    faithfulness: float
    answer_relevance: float
    citation_coverage: float
    top_confidence: float
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float


class QueryResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    abstention_reason: Optional[str] = None
    retrieval_method: RetrievalMethod
    provider_used: str
    model_used: str
    citations: list[Citation]
    metrics: QueryMetrics


class EvalTestCase(BaseModel):
    id: str
    category: str
    question: str
    expected_answer: str
    expected_doc: Optional[str] = None
    expected_page: Optional[int] = None
    required_keywords: list[str] = Field(default_factory=list)
    should_abstain: bool = False


class EvalCaseResult(BaseModel):
    id: str
    category: str
    question: str
    expected_answer: str
    generated_answer: str
    should_abstain: bool
    abstained: bool
    passed: bool
    recall_at_k: float
    mrr: float
    faithfulness: float
    answer_relevance: float
    fact_match_score: float
    citation_coverage: float
    top_confidence: float
    latency_ms: float
    estimated_cost_usd: float
    top_source: Optional[str] = None


class EvalSummary(BaseModel):
    retrieval_method: RetrievalMethod
    provider_used: str
    total_cases: int
    answerable_cases: int
    unanswerable_cases: int
    pass_rate: float
    avg_recall_at_k: float
    avg_mrr: float
    avg_faithfulness: float
    avg_answer_relevance: float
    avg_fact_match: float
    avg_citation_coverage: float
    abstention_accuracy: float
    avg_latency_ms: float
    p95_latency_ms: float
    avg_tokens_per_query: float
    estimated_cost_per_1k_queries_usd: float


class EvalRunRequest(BaseModel):
    retrieval_method: RetrievalMethod = RetrievalMethod.HYBRID_RRF
    top_k: int = Field(default=5, ge=1, le=10)
    hybrid_alpha: float = Field(default=0.55, ge=0.0, le=1.0)
    abstention_threshold: float = Field(default=0.35, ge=0.0, le=0.95)
    provider_override: Optional[str] = Field(default="local", pattern="^(auto|local|gemini|openai)$")


class EvalRunResponse(BaseModel):
    summary: EvalSummary
    results: list[EvalCaseResult]


class StrategyComparisonResponse(BaseModel):
    top_k: int
    hybrid_alpha: float
    abstention_threshold: float
    strategies: list[EvalSummary]
    winner: str
    insight: str


class TelemetryPoint(BaseModel):
    timestamp: str
    question: str
    retrieval_method: str
    provider_used: str
    abstained: bool
    faithfulness: float
    answer_relevance: float
    top_confidence: float
    total_latency_ms: float
    total_tokens: int
    estimated_cost_usd: float


class SystemStatusResponse(BaseModel):
    app_name: str
    version: str
    active_llm_provider: str
    active_embedding_provider: str
    llm_model: str
    has_gemini_key: bool
    has_openai_key: bool
    total_documents: int
    total_chunks: int
    total_indexed_tokens: int
    default_top_k: int
    hybrid_alpha: float
    abstention_threshold: float
    queries_served: int
