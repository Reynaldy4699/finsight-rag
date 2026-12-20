"""Central RAG Pipeline Orchestrator: indexing, persistence, querying, telemetry, and benchmarking."""

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Optional

from app.core.config import settings
from app.models.schemas import (
    Citation,
    DocumentChunk,
    DocumentInfo,
    EvalCaseResult,
    EvalRunRequest,
    EvalRunResponse,
    EvalTestCase,
    QueryMetrics,
    QueryRequest,
    QueryResponse,
    RetrievalMethod,
    StrategyComparisonResponse,
    SystemStatusResponse,
    TelemetryPoint,
)
from app.services.evaluator import (
    aggregate_eval_summary,
    compute_answer_relevance,
    compute_citation_coverage,
    compute_faithfulness,
    evaluate_case,
)
from app.services.ingestion import ingest_document_bytes
from app.services.llm import generate_grounded_answer
from app.services.retrieval import HybridRetriever


class RAGPipeline:
    """Manages document corpus, hybrid search index, grounded generation, and evaluation runs."""

    def __init__(self) -> None:
        self.documents: dict[str, DocumentInfo] = {}
        self.chunks_by_doc: dict[str, list[DocumentChunk]] = {}
        self.retriever = HybridRetriever()
        self.telemetry: deque[TelemetryPoint] = deque(maxlen=100)
        self.queries_served: int = 0
        self._store_path: Path = settings.storage_dir / "index_store.json"

    async def initialize(self) -> None:
        """Load persisted index or bootstrap from sample Banking & Fintech PDFs."""
        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        if self._store_path.exists():
            try:
                self._load_store()
                if self.documents:
                    self._rebuild_index()
                    await self.retriever.maybe_build_cloud_embeddings()
                    return
            except Exception:
                pass

        await self.load_sample_documents(clear_existing=True)

    async def load_sample_documents(self, clear_existing: bool = True) -> list[DocumentInfo]:
        """Ingest all sample PDF/TXT/MD files from sample_docs/."""
        if clear_existing:
            self.documents.clear()
            self.chunks_by_doc.clear()

        loaded: list[DocumentInfo] = []
        sample_dir = settings.sample_docs_dir
        if sample_dir.exists():
            for path in sorted(sample_dir.iterdir()):
                if path.suffix.lower() in {".pdf", ".txt", ".md"} and path.is_file():
                    doc_info, chunks = ingest_document_bytes(
                        filename=path.name,
                        content=path.read_bytes(),
                        is_sample=True,
                    )
                    self.documents[doc_info.doc_id] = doc_info
                    self.chunks_by_doc[doc_info.doc_id] = chunks
                    loaded.append(doc_info)

        self._rebuild_index()
        await self.retriever.maybe_build_cloud_embeddings()
        self._save_store()
        return loaded

    async def ingest_upload(self, filename: str, content: bytes) -> DocumentInfo:
        """Ingest a user-uploaded document, update the hybrid index, and persist."""
        doc_info, chunks = ingest_document_bytes(filename=filename, content=content, is_sample=False)
        self.documents[doc_info.doc_id] = doc_info
        self.chunks_by_doc[doc_info.doc_id] = chunks
        self._rebuild_index()
        await self.retriever.maybe_build_cloud_embeddings()
        self._save_store()
        return doc_info

    async def delete_document(self, doc_id: str) -> bool:
        """Delete a document and rebuild the hybrid search index."""
        if doc_id not in self.documents:
            return False
        del self.documents[doc_id]
        self.chunks_by_doc.pop(doc_id, None)
        self._rebuild_index()
        await self.retriever.maybe_build_cloud_embeddings()
        self._save_store()
        return True

    def list_documents(self) -> list[DocumentInfo]:
        return list(self.documents.values())

    def get_document_chunks(self, doc_id: str) -> list[DocumentChunk]:
        return self.chunks_by_doc.get(doc_id, [])

    def _all_chunks(self) -> list[DocumentChunk]:
        out: list[DocumentChunk] = []
        for doc_id in self.documents:
            out.extend(self.chunks_by_doc.get(doc_id, []))
        return out

    def _rebuild_index(self) -> None:
        self.retriever.build_index(self._all_chunks())

    def _save_store(self) -> None:
        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "documents": [d.model_dump() for d in self.documents.values()],
            "chunks": [c.model_dump() for c in self._all_chunks()],
        }
        self._store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def _load_store(self) -> None:
        raw = json.loads(self._store_path.read_text(encoding="utf-8"))
        self.documents = {d["doc_id"]: DocumentInfo(**d) for d in raw.get("documents", [])}
        self.chunks_by_doc = {doc_id: [] for doc_id in self.documents}
        for c in raw.get("chunks", []):
            chunk = DocumentChunk(**c)
            if chunk.doc_id in self.chunks_by_doc:
                self.chunks_by_doc[chunk.doc_id].append(chunk)

    def get_status(self) -> SystemStatusResponse:
        active_llm = settings.active_llm_provider
        model_name = (
            settings.gemini_model
            if active_llm == "gemini"
            else settings.openai_model
            if active_llm == "openai"
            else "local-extractive-synthesizer-v1"
        )
        all_chunks = self._all_chunks()
        return SystemStatusResponse(
            app_name=settings.app_name,
            version=settings.app_version,
            active_llm_provider=active_llm,
            active_embedding_provider=self.retriever._embedding_mode,
            llm_model=model_name,
            has_gemini_key=bool(settings.gemini_api_key),
            has_openai_key=bool(settings.openai_api_key),
            total_documents=len(self.documents),
            total_chunks=len(all_chunks),
            total_indexed_tokens=sum(c.token_count for c in all_chunks),
            default_top_k=settings.default_top_k,
            hybrid_alpha=settings.hybrid_alpha,
            abstention_threshold=settings.abstention_threshold,
            queries_served=self.queries_served,
        )

    async def query(self, req: QueryRequest, record_telemetry: bool = True) -> QueryResponse:
        """Run full RAG pipeline: Hybrid Search -> Guardrail -> Grounded Generation -> Live Metrics."""
        t0 = time.perf_counter()
        retrieved = await self.retriever.search(
            query=req.question,
            top_k=req.top_k,
            method=req.retrieval_method,
            hybrid_alpha=req.hybrid_alpha,
            doc_ids=req.doc_ids,
        )
        t_ret = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        gen = await generate_grounded_answer(
            question=req.question,
            retrieved=retrieved,
            abstention_threshold=req.abstention_threshold,
            indexed_doc_names=[d.filename for d in self.documents.values()],
            provider_override=req.provider_override,
        )
        t_gen = (time.perf_counter() - t1) * 1000.0
        total_ms = round(t_ret + t_gen, 2)

        citations: list[Citation] = []
        for idx, item in enumerate(retrieved, start=1):
            c = item.chunk
            snippet = c.text[:280].strip() + ("..." if len(c.text) > 280 else "")
            citations.append(
                Citation(
                    index=idx,
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    filename=c.filename,
                    page_number=c.page_number,
                    section_title=c.section_title,
                    snippet=snippet,
                    full_text=c.text,
                    combined_score=item.combined_score,
                    bm25_score=item.bm25_score,
                    vector_score=item.vector_score,
                    rrf_score=item.rrf_score,
                )
            )

        top_conf = retrieved[0].combined_score if retrieved else 0.0
        faithfulness = compute_faithfulness(gen.answer, citations, gen.abstained)
        relevance = compute_answer_relevance(req.question, gen.answer, top_conf, gen.abstained)
        cite_cov = compute_citation_coverage(gen.answer, len(citations), gen.abstained)

        metrics = QueryMetrics(
            faithfulness=faithfulness,
            answer_relevance=relevance,
            citation_coverage=cite_cov,
            top_confidence=round(top_conf, 4),
            retrieval_latency_ms=round(t_ret, 2),
            generation_latency_ms=round(t_gen, 2),
            total_latency_ms=total_ms,
            prompt_tokens=gen.prompt_tokens,
            completion_tokens=gen.completion_tokens,
            total_tokens=gen.prompt_tokens + gen.completion_tokens,
            estimated_cost_usd=gen.estimated_cost_usd,
        )

        if record_telemetry:
            self.queries_served += 1
            self.telemetry.append(
                TelemetryPoint(
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    question=req.question[:120],
                    retrieval_method=req.retrieval_method.value,
                    provider_used=gen.provider_used,
                    abstained=gen.abstained,
                    faithfulness=faithfulness,
                    answer_relevance=relevance,
                    top_confidence=round(top_conf, 4),
                    total_latency_ms=total_ms,
                    total_tokens=metrics.total_tokens,
                    estimated_cost_usd=gen.estimated_cost_usd,
                )
            )

        return QueryResponse(
            question=req.question,
            answer=gen.answer,
            abstained=gen.abstained,
            abstention_reason=gen.abstention_reason,
            retrieval_method=req.retrieval_method,
            provider_used=gen.provider_used,
            model_used=gen.model_used,
            citations=citations,
            metrics=metrics,
        )

    def load_eval_dataset(self) -> list[EvalTestCase]:
        raw = json.loads(settings.eval_dataset_path.read_text(encoding="utf-8"))
        return [EvalTestCase(**item) for item in raw]

    async def run_evaluation(self, req: EvalRunRequest) -> EvalRunResponse:
        dataset = self.load_eval_dataset()
        results: list[EvalCaseResult] = []
        token_counts: list[int] = []
        provider_used = "local"

        for case in dataset:
            q_resp = await self.query(
                QueryRequest(
                    question=case.question,
                    top_k=req.top_k,
                    retrieval_method=req.retrieval_method,
                    hybrid_alpha=req.hybrid_alpha,
                    abstention_threshold=req.abstention_threshold,
                    provider_override=req.provider_override,
                ),
                record_telemetry=False,
            )
            provider_used = q_resp.provider_used
            token_counts.append(q_resp.metrics.total_tokens)
            results.append(evaluate_case(case, q_resp))

        summary = aggregate_eval_summary(
            retrieval_method=req.retrieval_method,
            provider_used=provider_used,
            case_results=results,
            token_counts=token_counts,
        )
        return EvalRunResponse(summary=summary, results=results)

    async def compare_strategies(
        self,
        top_k: int = 5,
        hybrid_alpha: float = 0.55,
        abstention_threshold: float = 0.35,
        provider_override: Optional[str] = "local",
    ) -> StrategyComparisonResponse:
        summaries = []
        for method in [RetrievalMethod.BM25, RetrievalMethod.VECTOR, RetrievalMethod.HYBRID_RRF]:
            res = await self.run_evaluation(
                EvalRunRequest(
                    retrieval_method=method,
                    top_k=top_k,
                    hybrid_alpha=hybrid_alpha,
                    abstention_threshold=abstention_threshold,
                    provider_override=provider_override,
                )
            )
            summaries.append(res.summary)

        # Pick winner by composite quality score across retrieval, grounding, fact match, and guardrails
        def _composite(s) -> tuple[float, int]:
            score = (
                0.25 * s.pass_rate
                + 0.15 * s.avg_recall_at_k
                + 0.15 * s.avg_mrr
                + 0.15 * s.avg_faithfulness
                + 0.12 * s.avg_fact_match
                + 0.08 * s.avg_answer_relevance
                + 0.10 * s.abstention_accuracy
            )
            tie_break = 1 if s.retrieval_method == RetrievalMethod.HYBRID_RRF else 0
            return (round(score, 4), tie_break)

        best = max(summaries, key=_composite)
        by_method = {s.retrieval_method: s for s in summaries}
        hybrid_s = by_method[RetrievalMethod.HYBRID_RRF]
        bm25_s = by_method[RetrievalMethod.BM25]
        vec_s = by_method[RetrievalMethod.VECTOR]

        insight = (
            f"{best.retrieval_method.value} achieved the strongest composite quality "
            f"(Pass Rate {best.pass_rate * 100:.1f}%, Recall@{top_k} {best.avg_recall_at_k * 100:.1f}%, "
            f"MRR {best.avg_mrr:.3f}, Abstention Accuracy {best.abstention_accuracy * 100:.1f}%). "
            f"Hybrid RRF fuses BM25 exact financial acronym/number precision (MRR {bm25_s.avg_mrr:.3f}) "
            f"with Dense Vector semantic matching (MRR {vec_s.avg_mrr:.3f}) -> Hybrid MRR {hybrid_s.avg_mrr:.3f}."
        )

        return StrategyComparisonResponse(
            top_k=top_k,
            hybrid_alpha=hybrid_alpha,
            abstention_threshold=abstention_threshold,
            strategies=summaries,
            winner=best.retrieval_method.value,
            insight=insight,
        )


pipeline = RAGPipeline()
