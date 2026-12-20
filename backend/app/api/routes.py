"""FastAPI REST endpoints for FinSight RAG."""

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.schemas import (
    DocumentChunk,
    DocumentInfo,
    EvalRunRequest,
    EvalRunResponse,
    EvalTestCase,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    StrategyComparisonResponse,
    SystemStatusResponse,
    TelemetryPoint,
)
from app.services.rag_pipeline import pipeline


router = APIRouter(prefix="/api", tags=["FinSight RAG"])


@router.get("/health")
async def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "FinSight RAG"}


@router.get("/status", response_model=SystemStatusResponse)
async def system_status() -> SystemStatusResponse:
    return pipeline.get_status()


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents() -> list[DocumentInfo]:
    return pipeline.list_documents()


@router.get("/documents/{doc_id}/chunks", response_model=list[DocumentChunk])
async def get_document_chunks(doc_id: str) -> list[DocumentChunk]:
    if doc_id not in pipeline.documents:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return pipeline.get_document_chunks(doc_id)


@router.post("/documents/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)) -> IngestResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="File exceeds 15 MB limit.")

    try:
        doc_info = await pipeline.ingest_upload(file.filename, content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(
        document=doc_info,
        message=f"Indexed '{doc_info.filename}' ({doc_info.page_count} pages, {doc_info.chunk_count} chunks).",
    )


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str) -> dict[str, str]:
    deleted = await pipeline.delete_document(doc_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    return {"status": "deleted", "doc_id": doc_id}


@router.post("/documents/reset-samples", response_model=list[DocumentInfo])
async def reset_sample_documents() -> list[DocumentInfo]:
    return await pipeline.load_sample_documents(clear_existing=True)


@router.post("/query", response_model=QueryResponse)
async def query_documents(req: QueryRequest) -> QueryResponse:
    if not pipeline.documents:
        raise HTTPException(
            status_code=400,
            detail="Knowledge base is empty. Upload a PDF/TXT/MD document or reset sample documents.",
        )
    return await pipeline.query(req, record_telemetry=True)


@router.get("/eval/dataset", response_model=list[EvalTestCase])
async def get_eval_dataset() -> list[EvalTestCase]:
    return pipeline.load_eval_dataset()


@router.post("/eval/run", response_model=EvalRunResponse)
async def run_evaluation(req: EvalRunRequest) -> EvalRunResponse:
    return await pipeline.run_evaluation(req)


@router.post("/eval/compare", response_model=StrategyComparisonResponse)
async def compare_retrieval_strategies(req: EvalRunRequest) -> StrategyComparisonResponse:
    return await pipeline.compare_strategies(
        top_k=req.top_k,
        hybrid_alpha=req.hybrid_alpha,
        abstention_threshold=req.abstention_threshold,
        provider_override=req.provider_override,
    )


@router.get("/telemetry", response_model=list[TelemetryPoint])
async def get_telemetry() -> list[TelemetryPoint]:
    return list(pipeline.telemetry)
