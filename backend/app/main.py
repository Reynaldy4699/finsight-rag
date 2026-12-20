"""FastAPI application entrypoint for FinSight RAG."""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings
from app.services.rag_pipeline import pipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    await pipeline.initialize()
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Enterprise Banking & Fintech RAG Document Assistant with Hybrid Search "
        "(BM25 + Dense Vector + RRF), Strict Grounded Citations, Anti-Hallucination Guardrails, "
        "and Quantitative RAG Evaluation Suite."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
