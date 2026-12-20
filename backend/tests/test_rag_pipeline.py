"""Automated unit and integration tests for FinSight RAG backend."""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.schemas import RetrievalMethod


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        # Ensure clean sample corpus is loaded
        resp = test_client.post("/api/documents/reset-samples")
        assert resp.status_code == 200
        yield test_client


def test_health_and_status(client: TestClient):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    status = client.get("/api/status")
    assert status.status_code == 200
    data = status.json()
    assert data["total_documents"] == 3
    assert data["total_chunks"] >= 12
    assert data["active_llm_provider"] in {"local", "gemini", "openai"}


def test_list_documents_and_inspect_chunks(client: TestClient):
    docs_resp = client.get("/api/documents")
    assert docs_resp.status_code == 200
    docs = docs_resp.json()
    filenames = {d["filename"] for d in docs}
    assert "Bank_Nusantara_Annual_Report_2025.pdf" in filenames
    assert "Credit_Risk_Underwriting_SOP_v3.2.pdf" in filenames
    assert "AML_KYC_Compliance_Policy_2025.pdf" in filenames

    first_doc_id = docs[0]["doc_id"]
    chunks_resp = client.get(f"/api/documents/{first_doc_id}/chunks")
    assert chunks_resp.status_code == 200
    chunks = chunks_resp.json()
    assert len(chunks) > 0
    assert all(c["page_number"] >= 1 for c in chunks)


def test_hybrid_query_returns_grounded_citations(client: TestClient):
    resp = client.post(
        "/api/query",
        json={
            "question": "What was Bank Nusantara's Net Profit and NPL Gross ratio in FY2025?",
            "top_k": 5,
            "retrieval_method": RetrievalMethod.HYBRID_RRF.value,
            "provider_override": "local",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is False
    assert "18.42" in data["answer"] or "2.15%" in data["answer"]
    assert "[1]" in data["answer"]
    assert len(data["citations"]) >= 1
    assert data["metrics"]["faithfulness"] >= 0.75
    assert data["metrics"]["citation_coverage"] >= 0.8


def test_bilingual_indonesian_query_grounded(client: TestClient):
    resp = client.post(
        "/api/query",
        json={
            "question": "Berapa batas maksimal DSR untuk nasabah retail standar dan Priority Banking?",
            "top_k": 5,
            "retrieval_method": RetrievalMethod.HYBRID_RRF.value,
            "provider_override": "local",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is False
    assert "40.0%" in data["answer"] or "40%" in data["answer"]
    assert "Credit_Risk_Underwriting_SOP_v3.2.pdf" in data["citations"][0]["filename"]


def test_anti_hallucination_abstention_on_out_of_scope_query(client: TestClient):
    resp = client.post(
        "/api/query",
        json={
            "question": "Who won the 2026 FIFA World Cup final and what was the score?",
            "top_k": 5,
            "retrieval_method": RetrievalMethod.HYBRID_RRF.value,
            "abstention_threshold": 0.35,
            "provider_override": "local",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["abstained"] is True
    assert data["abstention_reason"] is not None
    assert data["metrics"]["faithfulness"] == 1.0


def test_upload_query_and_delete_custom_document(client: TestClient):
    custom_md = (
        b"# Treasury Liquidity Policy 2026\n\n"
        b"The minimum Liquidity Coverage Ratio (LCR) maintained by Treasury Operations is 135.5%, "
        b"and intraday emergency liquidity buffers must never drop below Rp 12.75 trillion.\n"
    )
    upload_resp = client.post(
        "/api/documents/upload",
        files={"file": ("Treasury_Liquidity_Policy_2026.md", custom_md, "text/markdown")},
    )
    assert upload_resp.status_code == 200
    doc_id = upload_resp.json()["document"]["doc_id"]

    query_resp = client.post(
        "/api/query",
        json={
            "question": "What is the minimum Liquidity Coverage Ratio (LCR) in Treasury Operations?",
            "top_k": 3,
            "retrieval_method": "hybrid_rrf",
            "provider_override": "local",
        },
    )
    assert query_resp.status_code == 200
    q_data = query_resp.json()
    assert q_data["abstained"] is False
    assert "135.5%" in q_data["answer"]

    del_resp = client.delete(f"/api/documents/{doc_id}")
    assert del_resp.status_code == 200


def test_golden_evaluation_and_strategy_comparison(client: TestClient):
    eval_resp = client.post(
        "/api/eval/run",
        json={
            "retrieval_method": "hybrid_rrf",
            "top_k": 5,
            "hybrid_alpha": 0.55,
            "abstention_threshold": 0.35,
            "provider_override": "local",
        },
    )
    assert eval_resp.status_code == 200
    summary = eval_resp.json()["summary"]
    assert summary["total_cases"] == 15
    assert summary["abstention_accuracy"] == 1.0
    assert summary["avg_recall_at_k"] >= 0.85
    assert summary["avg_faithfulness"] >= 0.85
    assert summary["pass_rate"] >= 0.85

    cmp_resp = client.post(
        "/api/eval/compare",
        json={
            "top_k": 5,
            "hybrid_alpha": 0.55,
            "abstention_threshold": 0.35,
            "provider_override": "local",
        },
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.json()
    assert len(cmp_data["strategies"]) == 3
    assert cmp_data["winner"] in {"hybrid_rrf", "bm25", "vector"}
