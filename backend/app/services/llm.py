"""Pluggable Grounded LLM Answer Generator (Local Extractive Synthesizer, Gemini, OpenAI).

Enforces strict inline source citations ([1], [2]) and explicit anti-hallucination
abstention whenever retrieved document evidence falls below the confidence threshold.
"""

from dataclasses import dataclass
import re
from typing import Optional

import httpx

from app.core.config import estimate_cost_usd, settings
from app.services.ingestion import estimate_tokens
from app.services.retrieval import RetrievedChunk, tokenize


SYSTEM_PROMPT = """You are FinSight RAG, an enterprise Banking & Fintech Document Intelligence Assistant.
Strict Guardrails:
1. Answer ONLY using facts explicitly stated in the provided Context Chunks.
2. Attach inline citations like [1] or [2] immediately after every factual claim, figure, or policy rule.
3. NEVER invent numbers, percentages, policies, or dates not found in the context.
4. If the provided context does not contain sufficient evidence to answer the question, respond clearly that the information is not found in the indexed documents.
5. Keep answers concise, executive-ready, and respond in the same language as the user's question (English or Indonesian)."""


@dataclass
class GenerationResult:
    answer: str
    abstained: bool
    abstention_reason: Optional[str]
    provider_used: str
    model_used: str
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float


def _is_indonesian_query(question: str) -> bool:
    id_markers = {
        "apa", "apakah", "berapa", "bagaimana", "siapa", "kapan", "dimana", "mengapa",
        "batas", "maksimal", "minimal", "syarat", "aturan", "kebijakan", "nasabah",
        "kredit", "laba", "laporan", "pelaporan", "berapa", "untuk", "yang", "pada",
    }
    words = set(re.findall(r"[a-z]+", question.lower()))
    return len(words & id_markers) >= 2


def _build_abstention_answer(question: str, top_confidence: float, threshold: float, doc_names: list[str]) -> str:
    docs_preview = ", ".join(doc_names[:4]) if doc_names else "no indexed documents"
    if _is_indonesian_query(question):
        return (
            f"Informasi tersebut tidak ditemukan di dalam dokumen yang terindeks "
            f"(skor kepercayaan retrieval {top_confidence:.2f} di bawah ambang anti-halusinasi {threshold:.2f}). "
            f"Sistem menolak menebak di luar sumber resmi. Dokumen yang tersedia saat ini: {docs_preview}."
        )
    return (
        f"This information was not found in the indexed banking and compliance documents "
        f"(top retrieval confidence {top_confidence:.2f} is below the anti-hallucination threshold of {threshold:.2f}). "
        f"To prevent hallucination, FinSight RAG abstained from answering outside verified sources. "
        f"Currently indexed documents: {docs_preview}."
    )


def _split_chunk_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])", text.strip())
    cleaned = [p.strip() for p in parts if len(p.strip()) >= 20]
    return cleaned if cleaned else [text.strip()]


def _synthesize_local_answer(question: str, retrieved: list[RetrievedChunk]) -> str:
    """Zero-API-Key query-focused extractive synthesizer with aspect-coverage selection and inline [n] citations."""
    q_tokens = set(tokenize(question, remove_stopwords=True, expand_synonyms=True))
    q_raw = set(tokenize(question, remove_stopwords=True, expand_synonyms=False))
    wants_numbers = bool(
        re.search(r"\b(how much|how many|what is|berapa|ratio|rate|limit|maximum|minimum|threshold|target|deadline|days|years|score|ltv|dsr|npl|car|nim|casa|profit|capex|sla|trigger)\b", question.lower())
    )

    candidates: list[tuple[float, int, str, set[str]]] = []
    seen_fingerprints: set[str] = set()

    for cite_idx, item in enumerate(retrieved[:4], start=1):
        # Skip low-relevance trailing chunks relative to the best hit
        if cite_idx > 1 and item.combined_score < retrieved[0].combined_score * 0.55:
            continue

        sentences = _split_chunk_sentences(item.chunk.text)
        for s_idx, sent in enumerate(sentences):
            fp = re.sub(r"\W+", "", sent.lower())[:65]
            if fp in seen_fingerprints or len(sent) < 22:
                continue
            seen_fingerprints.add(fp)

            s_tokens = set(tokenize(sent, remove_stopwords=True, expand_synonyms=False))
            if not s_tokens:
                continue

            overlap_exp = len(q_tokens & s_tokens) / max(1, len(q_raw))
            overlap_raw = len(q_raw & s_tokens) / max(1, len(q_raw))
            has_num = 1.0 if re.search(r"\d+(?:[.,]\d+)?%?", sent) else 0.0
            rank_prior = 1.0 / (1.0 + 0.30 * (cite_idx - 1))
            pos_bonus = 0.03 if s_idx == 0 else 0.0

            base_score = (
                0.45 * min(1.5, overlap_exp)
                + 0.30 * min(1.5, overlap_raw)
                + 0.18 * item.combined_score * rank_prior
                + (0.14 * has_num if wants_numbers else 0.04 * has_num)
                + pos_bonus
            )
            candidates.append((base_score, cite_idx, sent, s_tokens))

    # Greedy submodular aspect-coverage selection (covers compound multi-part questions)
    selected: list[tuple[int, str]] = []
    used_word_sets: list[set[str]] = []
    covered_q_tokens: set[str] = set()
    remaining = list(candidates)

    while remaining and len(selected) < 3:
        best_idx = -1
        best_gain = -1.0
        for i, (base_score, cite_idx, sent, s_tokens) in enumerate(remaining):
            if any(len(s_tokens & prev) / max(1, len(s_tokens | prev)) > 0.65 for prev in used_word_sets):
                continue
            uncovered_hits = len((q_tokens - covered_q_tokens) & s_tokens)
            novelty_bonus = 0.35 * (uncovered_hits / max(1, len(q_raw)))
            gain = base_score + novelty_bonus
            if gain > best_gain:
                best_gain = gain
                best_idx = i

        if best_idx < 0:
            break
        base_score, cite_idx, sent, s_tokens = remaining.pop(best_idx)
        if selected and best_gain < 0.25:
            break
        selected.append((cite_idx, sent))
        used_word_sets.append(s_tokens)
        covered_q_tokens |= (q_tokens & s_tokens)

    if not selected and retrieved:
        top_sent = _split_chunk_sentences(retrieved[0].chunk.text)[0]
        selected = [(1, top_sent)]

    # Format cleanly with inline citation tags
    formatted_parts: list[str] = []
    for cite_idx, sent in selected:
        clean_sent = sent.rstrip()
        if clean_sent.endswith((".", "!", "?")):
            formatted_parts.append(f"{clean_sent[:-1]} [{cite_idx}]{clean_sent[-1]}")
        else:
            formatted_parts.append(f"{clean_sent} [{cite_idx}].")

    return " ".join(formatted_parts)


def _format_context_for_llm(retrieved: list[RetrievedChunk]) -> str:
    blocks = []
    for idx, item in enumerate(retrieved, start=1):
        c = item.chunk
        blocks.append(
            f"[{idx}] Document: {c.filename} | Page {c.page_number} | Section: {c.section_title}\n"
            f"{c.text}"
        )
    return "\n\n".join(blocks)


async def _call_gemini(question: str, context_block: str) -> tuple[str, int, int]:
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent?key={settings.gemini_api_key}"
    )
    user_prompt = f"Context Chunks:\n{context_block}\n\nQuestion: {question}\n\nGrounded Answer with citations:"
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 512},
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
    usage = data.get("usageMetadata", {})
    p_toks = int(usage.get("promptTokenCount") or estimate_tokens(SYSTEM_PROMPT + user_prompt))
    c_toks = int(usage.get("candidatesTokenCount") or estimate_tokens(text))
    return text, p_toks, c_toks


async def _call_openai(question: str, context_block: str) -> tuple[str, int, int]:
    user_prompt = f"Context Chunks:\n{context_block}\n\nQuestion: {question}\n\nGrounded Answer with citations:"
    payload = {
        "model": settings.openai_model,
        "temperature": 0.1,
        "max_tokens": 512,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    }
    async with httpx.AsyncClient(timeout=30.0) as client:
        resp = await client.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {settings.openai_api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()

    text = data["choices"][0]["message"]["content"].strip()
    usage = data.get("usage", {})
    p_toks = int(usage.get("prompt_tokens") or estimate_tokens(SYSTEM_PROMPT + user_prompt))
    c_toks = int(usage.get("completion_tokens") or estimate_tokens(text))
    return text, p_toks, c_toks


def _resolve_provider(provider_override: Optional[str]) -> str:
    if provider_override and provider_override != "auto":
        if provider_override == "gemini" and settings.gemini_api_key:
            return "gemini"
        if provider_override == "openai" and settings.openai_api_key:
            return "openai"
        return "local"
    return settings.active_llm_provider


async def generate_grounded_answer(
    question: str,
    retrieved: list[RetrievedChunk],
    abstention_threshold: float,
    indexed_doc_names: list[str],
    provider_override: Optional[str] = None,
) -> GenerationResult:
    """Generate a citation-backed answer or abstain when grounding confidence is insufficient."""
    provider = _resolve_provider(provider_override)
    top_confidence = retrieved[0].combined_score if retrieved else 0.0

    # Strict Anti-Hallucination Gate
    if not retrieved or top_confidence < abstention_threshold:
        reason = (
            f"Top retrieval confidence ({top_confidence:.2f}) fell below guardrail threshold ({abstention_threshold:.2f})."
        )
        answer = _build_abstention_answer(question, top_confidence, abstention_threshold, indexed_doc_names)
        p_toks = estimate_tokens(question)
        c_toks = estimate_tokens(answer)
        return GenerationResult(
            answer=answer,
            abstained=True,
            abstention_reason=reason,
            provider_used=provider,
            model_used="guardrail-abstention",
            prompt_tokens=p_toks,
            completion_tokens=c_toks,
            estimated_cost_usd=0.0,
        )

    context_block = _format_context_for_llm(retrieved)

    if provider == "gemini":
        try:
            answer, p_toks, c_toks = await _call_gemini(question, context_block)
            abstained = bool(re.search(r"(not found in|tidak ditemukan di|insufficient evidence)", answer.lower()))
            return GenerationResult(
                answer=answer,
                abstained=abstained,
                abstention_reason="LLM determined context lacks evidence." if abstained else None,
                provider_used="gemini",
                model_used=settings.gemini_model,
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
                estimated_cost_usd=estimate_cost_usd("gemini", p_toks, c_toks),
            )
        except Exception:
            provider = "local"

    if provider == "openai":
        try:
            answer, p_toks, c_toks = await _call_openai(question, context_block)
            abstained = bool(re.search(r"(not found in|tidak ditemukan di|insufficient evidence)", answer.lower()))
            return GenerationResult(
                answer=answer,
                abstained=abstained,
                abstention_reason="LLM determined context lacks evidence." if abstained else None,
                provider_used="openai",
                model_used=settings.openai_model,
                prompt_tokens=p_toks,
                completion_tokens=c_toks,
                estimated_cost_usd=estimate_cost_usd("openai", p_toks, c_toks),
            )
        except Exception:
            provider = "local"

    # Default / fallback: deterministic local grounded extractive synthesizer
    answer = _synthesize_local_answer(question, retrieved)
    p_toks = estimate_tokens(context_block + question)
    c_toks = estimate_tokens(answer)
    return GenerationResult(
        answer=answer,
        abstained=False,
        abstention_reason=None,
        provider_used="local",
        model_used="local-extractive-synthesizer-v1",
        prompt_tokens=p_toks,
        completion_tokens=c_toks,
        estimated_cost_usd=0.0,
    )
