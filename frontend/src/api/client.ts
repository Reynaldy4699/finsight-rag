import { browserEngine } from './browserEngine'
import type {
  DocumentChunk,
  DocumentInfo,
  EvalRunResponse,
  QueryResponse,
  RetrievalMethod,
  StrategyComparisonResponse,
  SystemStatusResponse,
  TelemetryPoint,
} from '../types/rag'

const BASE_URL = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '')
export const IS_STATIC_DEMO = import.meta.env.VITE_DEMO_MODE === 'true'

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE_URL}${path}`, init)
  if (!res.ok) {
    let detail = `Request failed (${res.status})`
    try {
      const err = await res.json()
      if (err?.detail) detail = String(err.detail)
    } catch {
      // keep fallback detail
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  getStatus: async (): Promise<SystemStatusResponse> =>
    IS_STATIC_DEMO ? browserEngine.getStatus() : request<SystemStatusResponse>('/api/status'),

  listDocuments: async (): Promise<DocumentInfo[]> =>
    IS_STATIC_DEMO ? browserEngine.listDocuments() : request<DocumentInfo[]>('/api/documents'),

  getDocumentChunks: async (docId: string): Promise<DocumentChunk[]> =>
    IS_STATIC_DEMO
      ? browserEngine.getDocumentChunks(docId)
      : request<DocumentChunk[]>(`/api/documents/${encodeURIComponent(docId)}/chunks`),

  uploadDocument: async (file: File) => {
    if (IS_STATIC_DEMO) return browserEngine.uploadDocument(file)
    const form = new FormData()
    form.append('file', file)
    return request<{ document: DocumentInfo; message: string }>('/api/documents/upload', {
      method: 'POST',
      body: form,
    })
  },

  deleteDocument: async (docId: string) =>
    IS_STATIC_DEMO
      ? browserEngine.deleteDocument(docId)
      : request<{ status: string; doc_id: string }>(`/api/documents/${encodeURIComponent(docId)}`, {
          method: 'DELETE',
        }),

  resetSamples: async () =>
    IS_STATIC_DEMO
      ? browserEngine.resetSamples()
      : request<DocumentInfo[]>('/api/documents/reset-samples', { method: 'POST' }),

  query: async (payload: {
    question: string
    top_k: number
    retrieval_method: RetrievalMethod
    hybrid_alpha: number
    abstention_threshold: number
    doc_ids?: string[]
  }): Promise<QueryResponse> =>
    IS_STATIC_DEMO
      ? browserEngine.query(payload, true)
      : request<QueryResponse>('/api/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        }),

  runEvaluation: async (payload: {
    retrieval_method: RetrievalMethod
    top_k: number
    hybrid_alpha: number
    abstention_threshold: number
  }): Promise<EvalRunResponse> =>
    IS_STATIC_DEMO
      ? browserEngine.runEvaluation(payload)
      : request<EvalRunResponse>('/api/eval/run', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...payload, provider_override: 'local' }),
        }),

  compareStrategies: async (payload: {
    top_k: number
    hybrid_alpha: number
    abstention_threshold: number
  }): Promise<StrategyComparisonResponse> =>
    IS_STATIC_DEMO
      ? browserEngine.compareStrategies(payload)
      : request<StrategyComparisonResponse>('/api/eval/compare', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ ...payload, provider_override: 'local' }),
        }),

  getTelemetry: async (): Promise<TelemetryPoint[]> =>
    IS_STATIC_DEMO ? browserEngine.getTelemetry() : request<TelemetryPoint[]>('/api/telemetry'),
}
