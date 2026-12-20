export type RetrievalMethod = 'hybrid_rrf' | 'vector' | 'bm25'

export interface DocumentInfo {
  doc_id: string
  filename: string
  file_type: string
  page_count: number
  chunk_count: number
  total_tokens: number
  uploaded_at: string
  is_sample: boolean
}

export interface DocumentChunk {
  chunk_id: string
  doc_id: string
  filename: string
  page_number: number
  section_title: string
  text: string
  token_count: number
  char_start: number
  char_end: number
}

export interface Citation {
  index: number
  chunk_id: string
  doc_id: string
  filename: string
  page_number: number
  section_title: string
  snippet: string
  full_text: string
  combined_score: number
  bm25_score: number
  vector_score: number
  rrf_score: number
}

export interface QueryMetrics {
  faithfulness: number
  answer_relevance: number
  citation_coverage: number
  top_confidence: number
  retrieval_latency_ms: number
  generation_latency_ms: number
  total_latency_ms: number
  prompt_tokens: number
  completion_tokens: number
  total_tokens: number
  estimated_cost_usd: number
}

export interface QueryResponse {
  question: string
  answer: string
  abstained: boolean
  abstention_reason: string | null
  retrieval_method: RetrievalMethod
  provider_used: string
  model_used: string
  citations: Citation[]
  metrics: QueryMetrics
}

export interface EvalCaseResult {
  id: string
  category: string
  question: string
  expected_answer: string
  generated_answer: string
  should_abstain: boolean
  abstained: boolean
  passed: boolean
  recall_at_k: number
  mrr: number
  faithfulness: number
  answer_relevance: number
  fact_match_score: number
  citation_coverage: number
  top_confidence: number
  latency_ms: number
  estimated_cost_usd: number
  top_source: string | null
}

export interface EvalSummary {
  retrieval_method: RetrievalMethod
  provider_used: string
  total_cases: number
  answerable_cases: number
  unanswerable_cases: number
  pass_rate: number
  avg_recall_at_k: number
  avg_mrr: number
  avg_faithfulness: number
  avg_answer_relevance: number
  avg_fact_match: number
  avg_citation_coverage: number
  abstention_accuracy: number
  avg_latency_ms: number
  p95_latency_ms: number
  avg_tokens_per_query: number
  estimated_cost_per_1k_queries_usd: number
}

export interface EvalRunResponse {
  summary: EvalSummary
  results: EvalCaseResult[]
}

export interface StrategyComparisonResponse {
  top_k: number
  hybrid_alpha: number
  abstention_threshold: number
  strategies: EvalSummary[]
  winner: string
  insight: string
}

export interface TelemetryPoint {
  timestamp: string
  question: string
  retrieval_method: string
  provider_used: string
  abstained: boolean
  faithfulness: number
  answer_relevance: number
  top_confidence: number
  total_latency_ms: number
  total_tokens: int_or_number
  estimated_cost_usd: number
}

type int_or_number = number

export interface SystemStatusResponse {
  app_name: string
  version: string
  active_llm_provider: string
  active_embedding_provider: string
  llm_model: string
  has_gemini_key: boolean
  has_openai_key: boolean
  total_documents: number
  total_chunks: number
  total_indexed_tokens: number
  default_top_k: number
  hybrid_alpha: number
  abstention_threshold: number
  queries_served: number
}
