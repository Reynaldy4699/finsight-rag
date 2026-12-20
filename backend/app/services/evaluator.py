"""Quantitative RAG Evaluation Engine: Faithfulness, Answer Relevance, Recall@K, MRR, and Abstention Accuracy."""

import re
import numpy as np

from app.models.schemas import Citation, EvalCaseResult, EvalSummary, EvalTestCase, QueryResponse, RetrievalMethod
from app.services.retrieval import tokenize


NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?%?\b")
CITATION_TAG_RE = re.compile(r"\[(\d+)\]")


def _extract_numbers(text: str) -> set[str]:
    nums = set()
    for match in NUMBER_RE.findall(text):
        cleaned = match.rstrip(".")
        nums.add(cleaned)
        # Also normalize trailing .0 (e.g., 40.0% -> 40%)
        if cleaned.endswith(".0%"):
            nums.add(cleaned[:-3] + "%")
        elif cleaned.endswith(".0"):
            nums.add(cleaned[:-2])
    return nums


def compute_faithfulness(answer: str, citations: list[Citation], abstained: bool) -> float:
    """Measure claim & numeric grounding of the generated answer against retrieved context chunks."""
    if abstained:
        return 1.0
    if not answer.strip() or not citations:
        return 0.0

    # Strip inline citation markers like [1] before checking content grounding
    clean_answer = CITATION_TAG_RE.sub("", answer)
    context_text = " ".join(c.full_text for c in citations)

    ans_tokens = tokenize(clean_answer, remove_stopwords=True, expand_synonyms=False)
    ctx_tokens = set(tokenize(context_text, remove_stopwords=True, expand_synonyms=False))

    if not ans_tokens:
        return 0.0

    supported_tokens = sum(1 for t in ans_tokens if t in ctx_tokens)
    token_support = supported_tokens / len(ans_tokens)

    ans_nums = _extract_numbers(clean_answer)
    ctx_nums = _extract_numbers(context_text)
    if ans_nums:
        num_support = sum(1 for n in ans_nums if n in ctx_nums) / len(ans_nums)
        score = 0.65 * token_support + 0.35 * num_support
    else:
        score = token_support

    return round(float(np.clip(score, 0.0, 1.0)), 4)


def compute_answer_relevance(question: str, answer: str, top_confidence: float, abstained: bool) -> float:
    """Measure semantic & intent alignment between the user's question and generated answer."""
    if abstained:
        return 0.0
    if not answer.strip():
        return 0.0

    q_raw = set(tokenize(question, remove_stopwords=True, expand_synonyms=False))
    q_exp = set(tokenize(question, remove_stopwords=True, expand_synonyms=True))
    a_tokens = set(tokenize(CITATION_TAG_RE.sub("", answer), remove_stopwords=True, expand_synonyms=False))

    if not q_raw or not a_tokens:
        return 0.0

    raw_overlap = len(q_raw & a_tokens) / len(q_raw)
    exp_overlap = min(1.0, len(q_exp & a_tokens) / max(1, len(q_raw)))

    # Combine direct/bilingual query-answer term alignment with retrieval confidence
    relevance = 0.45 * exp_overlap + 0.25 * raw_overlap + 0.30 * min(1.0, top_confidence * 1.25)
    return round(float(np.clip(relevance, 0.0, 1.0)), 4)


def compute_citation_coverage(answer: str, num_citations: int, abstained: bool) -> float:
    """Fraction of factual sentences backed by at least one valid in-range [n] citation."""
    if abstained:
        return 1.0
    if not answer.strip() or num_citations == 0:
        return 0.0

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if len(s.strip()) >= 12]
    if not sentences:
        sentences = [answer.strip()]

    cited = 0
    for sent in sentences:
        tags = [int(m) for m in CITATION_TAG_RE.findall(sent)]
        if any(1 <= t <= num_citations for t in tags):
            cited += 1

    return round(cited / len(sentences), 4)


def compute_fact_match(answer: str, required_keywords: list[str]) -> float:
    """Check how many ground-truth factual keywords/figures appear in the generated answer."""
    if not required_keywords:
        return 1.0
    ans_lower = answer.lower().replace(",", "")
    matched = 0
    for kw in required_keywords:
        target = kw.lower().replace(",", "")
        if target in ans_lower:
            matched += 1
        else:
            # Handle 40% vs 40.0% equivalence
            alt = re.sub(r"(\d+)\.0(%?)", r"\1\2", target)
            alt2 = re.sub(r"\b(\d+)(%?)\b", r"\1.0\2", target)
            if alt in ans_lower or alt2 in ans_lower:
                matched += 1
    return round(matched / len(required_keywords), 4)


def evaluate_case(test_case: EvalTestCase, response: QueryResponse) -> EvalCaseResult:
    """Score a single Golden Dataset test case against its QueryResponse."""
    top_source = (
        f"{response.citations[0].filename} (p.{response.citations[0].page_number})"
        if response.citations
        else None
    )

    if test_case.should_abstain:
        passed = response.abstained
        return EvalCaseResult(
            id=test_case.id,
            category=test_case.category,
            question=test_case.question,
            expected_answer=test_case.expected_answer,
            generated_answer=response.answer,
            should_abstain=True,
            abstained=response.abstained,
            passed=passed,
            recall_at_k=1.0 if passed else 0.0,
            mrr=1.0 if passed else 0.0,
            faithfulness=1.0 if passed else response.metrics.faithfulness,
            answer_relevance=1.0 if passed else 0.0,
            fact_match_score=1.0 if passed else 0.0,
            citation_coverage=1.0 if passed else response.metrics.citation_coverage,
            top_confidence=response.metrics.top_confidence,
            latency_ms=response.metrics.total_latency_ms,
            estimated_cost_usd=response.metrics.estimated_cost_usd,
            top_source=top_source,
        )

    # Answerable case: compute Recall@K & MRR on expected document + page
    first_hit_rank = None
    for rank, cit in enumerate(response.citations, start=1):
        doc_match = (not test_case.expected_doc) or (test_case.expected_doc.lower() in cit.filename.lower())
        page_match = (test_case.expected_page is None) or (cit.page_number == test_case.expected_page)
        if doc_match and page_match:
            first_hit_rank = rank
            break

    recall_at_k = 1.0 if first_hit_rank is not None else 0.0
    mrr = round(1.0 / first_hit_rank, 4) if first_hit_rank is not None else 0.0
    fact_match = compute_fact_match(response.answer, test_case.required_keywords)

    passed = (not response.abstained) and (recall_at_k >= 1.0) and (fact_match >= 0.5) and (response.metrics.faithfulness >= 0.70)

    return EvalCaseResult(
        id=test_case.id,
        category=test_case.category,
        question=test_case.question,
        expected_answer=test_case.expected_answer,
        generated_answer=response.answer,
        should_abstain=False,
        abstained=response.abstained,
        passed=passed,
        recall_at_k=recall_at_k,
        mrr=mrr,
        faithfulness=response.metrics.faithfulness,
        answer_relevance=response.metrics.answer_relevance,
        fact_match_score=fact_match,
        citation_coverage=response.metrics.citation_coverage,
        top_confidence=response.metrics.top_confidence,
        latency_ms=response.metrics.total_latency_ms,
        estimated_cost_usd=response.metrics.estimated_cost_usd,
        top_source=top_source,
    )


def aggregate_eval_summary(
    retrieval_method: RetrievalMethod,
    provider_used: str,
    case_results: list[EvalCaseResult],
    token_counts: list[int],
) -> EvalSummary:
    """Aggregate case-level scores into an executive EvalSummary."""
    total = len(case_results)
    answerable = [r for r in case_results if not r.should_abstain]
    unanswerable = [r for r in case_results if r.should_abstain]

    def _avg(vals: list[float]) -> float:
        return round(float(np.mean(vals)), 4) if vals else 0.0

    latencies = [r.latency_ms for r in case_results]
    p95_lat = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0
    avg_lat = round(float(np.mean(latencies)), 2) if latencies else 0.0
    avg_cost = float(np.mean([r.estimated_cost_usd for r in case_results])) if case_results else 0.0

    abstention_acc = (
        round(sum(1 for r in unanswerable if r.abstained) / len(unanswerable), 4)
        if unanswerable
        else 1.0
    )

    return EvalSummary(
        retrieval_method=retrieval_method,
        provider_used=provider_used,
        total_cases=total,
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        pass_rate=round(sum(1 for r in case_results if r.passed) / max(1, total), 4),
        avg_recall_at_k=_avg([r.recall_at_k for r in answerable]),
        avg_mrr=_avg([r.mrr for r in answerable]),
        avg_faithfulness=_avg([r.faithfulness for r in answerable]),
        avg_answer_relevance=_avg([r.answer_relevance for r in answerable]),
        avg_fact_match=_avg([r.fact_match_score for r in answerable]),
        avg_citation_coverage=_avg([r.citation_coverage for r in answerable]),
        abstention_accuracy=abstention_acc,
        avg_latency_ms=avg_lat,
        p95_latency_ms=p95_lat,
        avg_tokens_per_query=round(float(np.mean(token_counts)), 1) if token_counts else 0.0,
        estimated_cost_per_1k_queries_usd=round(avg_cost * 1000.0, 4),
    )
