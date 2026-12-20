import React, { useMemo, useRef, useState } from 'react'
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  Clock,
  Coins,
  FileText,
  Filter,
  Search,
  Send,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Sparkles,
} from 'lucide-react'
import { api } from '../api/client'
import type { Citation, DocumentInfo, QueryResponse, RetrievalMethod } from '../types/rag'

interface ChatWorkspaceProps {
  documents: DocumentInfo[]
  onQueryComplete: () => void
}

const STARTER_PROMPTS = [
  {
    label: 'FY2025 Profitability & NPL',
    tag: 'Annual Report',
    question:
      "What were PT Bank Nusantara Digital Tbk's Net Profit, NIM, NPL Gross, and CAR in FY2025?",
  },
  {
    label: 'Batas DSR Retail vs Priority (ID)',
    tag: 'Credit Risk SOP',
    question:
      'Berapa batas maksimal DSR untuk nasabah retail standar dibanding Priority Banking, dan kapan penilaian KJPP wajib?',
  },
  {
    label: 'PPATK STR & CTR Deadlines',
    tag: 'AML / KYC Policy',
    question:
      'What are the reporting thresholds and PPATK deadlines for Cash Transaction Reports (LTKT) and Suspicious Transaction Reports (LTKM/STR)?',
  },
  {
    label: 'Anti-Hallucination Test',
    tag: 'Guardrail Check',
    question: 'Who won the 2026 FIFA World Cup final and what was the match score?',
    isAdversarial: true,
  },
]

function renderCitedText(
  text: string,
  citations: Citation[],
  onSelectCitation: (cit: Citation) => void
) {
  const parts = text.split(/(\[\d+\])/g)
  return parts.map((part, idx) => {
    const match = part.match(/^\[(\d+)\]$/)
    if (!match) {
      return <React.Fragment key={idx}>{part}</React.Fragment>
    }
    const citeNum = Number(match[1])
    const found = citations.find((c) => c.index === citeNum)
    if (!found) {
      return <span key={idx}>{part}</span>
    }
    return (
      <button
        key={idx}
        type="button"
        onClick={() => onSelectCitation(found)}
        title={`${found.filename} — Page ${found.page_number}`}
        className="mx-0.5 inline-flex items-center rounded bg-teal-50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-teal-700 ring-1 ring-teal-200 transition hover:bg-teal-600 hover:text-white cursor-pointer"
      >
        [{citeNum}]
      </button>
    )
  })
}

export function ChatWorkspace({ documents, onQueryComplete }: ChatWorkspaceProps) {
  const [history, setHistory] = useState<QueryResponse[]>([])
  const [input, setInput] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)

  // Retrieval Controls
  const [retrievalMethod, setRetrievalMethod] = useState<RetrievalMethod>('hybrid_rrf')
  const [topK, setTopK] = useState(5)
  const [hybridAlpha, setHybridAlpha] = useState(0.55)
  const [abstentionThreshold, setAbstentionThreshold] = useState(0.35)
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([])
  const [showAdvanced, setShowAdvanced] = useState(false)

  // Selected Citation for Right Inspector
  const [activeResponseIdx, setActiveResponseIdx] = useState<number | null>(null)
  const [selectedCitation, setSelectedCitation] = useState<Citation | null>(null)

  const bottomRef = useRef<HTMLDivElement | null>(null)

  const activeCitations = useMemo(() => {
    if (activeResponseIdx === null || !history[activeResponseIdx]) return []
    return history[activeResponseIdx].citations
  }, [activeResponseIdx, history])

  const submitQuery = async (questionText: string) => {
    const trimmed = questionText.trim()
    if (!trimmed || loading) return

    setLoading(true)
    setError(null)
    try {
      const resp = await api.query({
        question: trimmed,
        top_k: topK,
        retrieval_method: retrievalMethod,
        hybrid_alpha: hybridAlpha,
        abstention_threshold: abstentionThreshold,
        doc_ids: selectedDocIds.length > 0 ? selectedDocIds : undefined,
      })
      setHistory((prev) => {
        const next = [...prev, resp]
        setActiveResponseIdx(next.length - 1)
        setSelectedCitation(resp.citations[0] ?? null)
        return next
      })
      setInput('')
      onQueryComplete()
      setTimeout(() => bottomRef.current?.scrollIntoView({ behavior: 'smooth' }), 80)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Query execution failed')
    } finally {
      setLoading(false)
    }
  }

  const toggleDocFilter = (docId: string) => {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    )
  }

  return (
    <div className="grid h-full grid-cols-1 gap-5 lg:grid-cols-12">
      {/* Left / Center Q&A Column */}
      <div className="flex flex-col rounded-xl border border-slate-200 bg-white shadow-xs lg:col-span-8">
        {/* Top Controls Strip */}
        <div className="border-b border-slate-200 px-5 py-3.5">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                Retrieval Mode
              </span>
              <div className="inline-flex rounded-lg bg-slate-100 p-0.5">
                {(
                  [
                    { id: 'hybrid_rrf', label: 'Hybrid RRF' },
                    { id: 'vector', label: 'Dense Vector' },
                    { id: 'bm25', label: 'BM25 Sparse' },
                  ] as const
                ).map((mode) => (
                  <button
                    key={mode.id}
                    type="button"
                    onClick={() => setRetrievalMethod(mode.id)}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium transition cursor-pointer ${
                      retrievalMethod === mode.id
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    {mode.label}
                  </button>
                ))}
              </div>
            </div>

            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 px-2.5 py-1 text-xs font-medium text-slate-600 transition hover:bg-slate-50 hover:text-slate-900 cursor-pointer"
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Parameters (K={topK}, Gate={abstentionThreshold.toFixed(2)})
            </button>
          </div>

          {showAdvanced && (
            <div className="mt-3 grid grid-cols-1 gap-3 rounded-lg border border-slate-200 bg-slate-50 p-3 sm:grid-cols-3">
              <div>
                <div className="flex justify-between text-xs text-slate-600">
                  <span>Top-K Chunks</span>
                  <span className="font-mono font-semibold text-slate-900">{topK}</span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={8}
                  value={topK}
                  onChange={(e) => setTopK(Number(e.target.value))}
                  className="mt-1.5 w-full accent-teal-600"
                />
              </div>
              <div>
                <div className="flex justify-between text-xs text-slate-600">
                  <span>Hybrid Alpha (Vector Weight)</span>
                  <span className="font-mono font-semibold text-slate-900">
                    {hybridAlpha.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={hybridAlpha}
                  onChange={(e) => setHybridAlpha(Number(e.target.value))}
                  className="mt-1.5 w-full accent-teal-600"
                />
              </div>
              <div>
                <div className="flex justify-between text-xs text-slate-600">
                  <span>Anti-Hallucination Gate</span>
                  <span className="font-mono font-semibold text-slate-900">
                    {abstentionThreshold.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.1}
                  max={0.7}
                  step={0.05}
                  value={abstentionThreshold}
                  onChange={(e) => setAbstentionThreshold(Number(e.target.value))}
                  className="mt-1.5 w-full accent-teal-600"
                />
              </div>

              {documents.length > 0 && (
                <div className="sm:col-span-3 border-t border-slate-200 pt-2.5">
                  <div className="mb-1.5 flex items-center gap-1.5 text-[11px] font-medium text-slate-500">
                    <Filter className="h-3 w-3" />
                    Scope filter (leave unselected to query all {documents.length} documents):
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {documents.map((doc) => {
                      const active = selectedDocIds.includes(doc.doc_id)
                      return (
                        <button
                          key={doc.doc_id}
                          type="button"
                          onClick={() => toggleDocFilter(doc.doc_id)}
                          className={`rounded-full px-2.5 py-0.5 text-[11px] font-medium transition cursor-pointer ${
                            active
                              ? 'bg-teal-600 text-white'
                              : 'bg-white text-slate-600 ring-1 ring-slate-200 hover:bg-slate-100'
                          }`}
                        >
                          {doc.filename}
                        </button>
                      )
                    })}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>

        {/* Conversation Feed */}
        <div className="flex-1 space-y-5 overflow-y-auto p-5" style={{ minHeight: '440px', maxHeight: '62vh' }}>
          {history.length === 0 ? (
            <div className="flex h-full flex-col items-center justify-center py-6 text-center">
              <div className="mb-3 flex h-12 w-12 items-center justify-center rounded-xl bg-teal-50 text-teal-700 ring-1 ring-teal-100">
                <Sparkles className="h-6 w-6" />
              </div>
              <h2 className="text-lg font-semibold text-slate-900">
                Grounded Banking &amp; Compliance Intelligence
              </h2>
              <p className="mt-1 max-w-lg text-sm text-slate-500">
                Ask questions in <span className="font-medium text-slate-700">English</span> or{' '}
                <span className="font-medium text-slate-700">Bahasa Indonesia</span> across financial
                reports, credit underwriting SOPs, and AML/KYC policies. Every claim is verified
                with page-level citations and anti-hallucination guardrails.
              </p>

              <div className="mt-6 grid w-full max-w-2xl grid-cols-1 gap-2.5 text-left sm:grid-cols-2">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    key={item.label}
                    type="button"
                    onClick={() => submitQuery(item.question)}
                    className={`group rounded-xl border p-3.5 transition hover:shadow-xs cursor-pointer ${
                      item.isAdversarial
                        ? 'border-amber-200 bg-amber-50/50 hover:border-amber-300'
                        : 'border-slate-200 bg-slate-50/60 hover:border-teal-300 hover:bg-white'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide ${
                          item.isAdversarial
                            ? 'bg-amber-100 text-amber-800'
                            : 'bg-teal-50 text-teal-700'
                        }`}
                      >
                        {item.tag}
                      </span>
                      <Search className="h-3.5 w-3.5 text-slate-400 transition group-hover:text-teal-600" />
                    </div>
                    <div className="mt-1.5 text-xs font-semibold text-slate-900">{item.label}</div>
                    <p className="mt-1 line-clamp-2 text-xs text-slate-500">{item.question}</p>
                  </button>
                ))}
              </div>
            </div>
          ) : (
            history.map((item, rIdx) => {
              const isSelectedTurn = activeResponseIdx === rIdx
              return (
                <div key={rIdx} className="space-y-3">
                  {/* User Bubble */}
                  <div className="flex justify-end">
                    <div className="max-w-[85%] rounded-2xl rounded-tr-sm bg-slate-900 px-4 py-2.5 text-sm text-white shadow-xs">
                      {item.question}
                    </div>
                  </div>

                  {/* Assistant Grounded Card */}
                  <div
                    onClick={() => {
                      setActiveResponseIdx(rIdx)
                      if (item.citations[0]) setSelectedCitation(item.citations[0])
                    }}
                    className={`rounded-2xl border p-4 transition cursor-pointer ${
                      item.abstained
                        ? 'border-amber-200 bg-amber-50/60'
                        : isSelectedTurn
                        ? 'border-teal-300 bg-white ring-2 ring-teal-500/15'
                        : 'border-slate-200 bg-slate-50/40 hover:border-slate-300'
                    }`}
                  >
                    <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        {item.abstained ? (
                          <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-2.5 py-0.5 text-xs font-semibold text-amber-800">
                            <ShieldAlert className="h-3.5 w-3.5" />
                            Guardrail Abstained (Anti-Hallucination)
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-xs font-semibold text-emerald-700 ring-1 ring-emerald-200">
                            <ShieldCheck className="h-3.5 w-3.5" />
                            Grounded Answer
                          </span>
                        )}
                        <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-600">
                          {item.retrieval_method}
                        </span>
                        <span className="rounded bg-slate-100 px-2 py-0.5 font-mono text-[11px] text-slate-600">
                          {item.provider_used}
                        </span>
                      </div>

                      <span className="font-mono text-[11px] text-slate-500">
                        Conf: {(item.metrics.top_confidence * 100).toFixed(1)}%
                      </span>
                    </div>

                    {/* Answer prose with clickable [n] citations */}
                    <p className="text-sm leading-relaxed text-slate-800">
                      {renderCitedText(item.answer, item.citations, (cit) => {
                        setActiveResponseIdx(rIdx)
                        setSelectedCitation(cit)
                      })}
                    </p>

                    {item.abstention_reason && (
                      <div className="mt-2.5 flex items-start gap-2 rounded-lg bg-amber-100/70 px-3 py-2 text-xs text-amber-900">
                        <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0" />
                        <span>{item.abstention_reason}</span>
                      </div>
                    )}

                    {/* Inline Quick Source Pills */}
                    {!item.abstained && item.citations.length > 0 && (
                      <div className="mt-3 flex flex-wrap gap-1.5">
                        {item.citations.slice(0, 3).map((cit) => (
                          <button
                            key={cit.chunk_id}
                            type="button"
                            onClick={(e) => {
                              e.stopPropagation()
                              setActiveResponseIdx(rIdx)
                              setSelectedCitation(cit)
                            }}
                            className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs transition cursor-pointer ${
                              selectedCitation?.chunk_id === cit.chunk_id && isSelectedTurn
                                ? 'border-teal-500 bg-teal-50 text-teal-800'
                                : 'border-slate-200 bg-white text-slate-600 hover:border-teal-300'
                            }`}
                          >
                            <FileText className="h-3 w-3 text-teal-600" />
                            <span className="font-mono font-semibold text-teal-700">
                              [{cit.index}]
                            </span>
                            <span className="max-w-[180px] truncate">{cit.filename}</span>
                            <span className="font-mono text-[10px] text-slate-400">
                              p.{cit.page_number}
                            </span>
                          </button>
                        ))}
                      </div>
                    )}

                    {/* Per-Query Telemetry Strip */}
                    <div className="mt-3 flex flex-wrap items-center gap-x-4 gap-y-1 border-t border-slate-200/80 pt-2.5 font-mono text-[11px] text-slate-500">
                      <span className="inline-flex items-center gap-1">
                        <CheckCircle2 className="h-3 w-3 text-emerald-600" />
                        Faithfulness: {(item.metrics.faithfulness * 100).toFixed(0)}%
                      </span>
                      <span>
                        Relevance: {(item.metrics.answer_relevance * 100).toFixed(0)}%
                      </span>
                      <span className="inline-flex items-center gap-1">
                        <Clock className="h-3 w-3 text-slate-400" />
                        {item.metrics.total_latency_ms.toFixed(1)} ms
                      </span>
                      <span>{item.metrics.total_tokens} tok</span>
                      <span className="inline-flex items-center gap-1">
                        <Coins className="h-3 w-3 text-slate-400" />
                        ${item.metrics.estimated_cost_usd.toFixed(5)}
                      </span>
                    </div>
                  </div>
                </div>
              )
            })
          )}
          <div ref={bottomRef} />
        </div>

        {/* Query Input Bar */}
        <div className="border-t border-slate-200 p-4">
          {error && (
            <div className="mb-2.5 rounded-lg border border-red-200 bg-red-50 px-3 py-2 text-xs text-red-700">
              {error}
            </div>
          )}
          <form
            onSubmit={(e) => {
              e.preventDefault()
              submitQuery(input)
            }}
            className="flex items-center gap-2"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask about financial metrics, underwriting limits, AML/KYC rules, or test out-of-scope guardrails..."
              disabled={loading}
              className="flex-1 rounded-xl border border-slate-300 bg-white px-4 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-teal-500 focus:outline-none focus:ring-2 focus:ring-teal-500/20 disabled:opacity-60"
            />
            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-teal-600 px-4 py-2.5 text-sm font-semibold text-white shadow-xs transition hover:bg-teal-700 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
            >
              <Send className="h-4 w-4" />
              {loading ? 'Searching...' : 'Ask'}
            </button>
          </form>
        </div>
      </div>

      {/* Right Column: Source Citation & Retrieval Score Inspector */}
      <div className="flex flex-col rounded-xl border border-slate-200 bg-white shadow-xs lg:col-span-4">
        <div className="flex items-center justify-between border-b border-slate-200 px-4 py-3.5">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-teal-600" />
            <h3 className="text-sm font-semibold text-slate-900">Source Citation Inspector</h3>
          </div>
          {activeCitations.length > 0 && (
            <span className="rounded-full bg-slate-100 px-2 py-0.5 font-mono text-[11px] font-medium text-slate-600">
              Top {activeCitations.length} chunks
            </span>
          )}
        </div>

        <div className="flex-1 overflow-y-auto p-4" style={{ maxHeight: '72vh' }}>
          {!selectedCitation ? (
            <div className="flex h-64 flex-col items-center justify-center text-center text-slate-400">
              <FileText className="mb-2 h-8 w-8 text-slate-300" />
              <p className="text-xs font-medium text-slate-500">No citation selected yet</p>
              <p className="mt-1 max-w-[220px] text-xs text-slate-400">
                Run a query and click any inline [1] badge to inspect the verbatim source passage and
                hybrid retrieval scores.
              </p>
            </div>
          ) : (
            <div className="space-y-4">
              {/* Highlighted Selected Citation Card */}
              <div className="rounded-xl border border-teal-200 bg-teal-50/40 p-3.5">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-1.5">
                      <span className="rounded bg-teal-600 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-white">
                        [{selectedCitation.index}]
                      </span>
                      <span className="text-xs font-semibold text-slate-900">
                        {selectedCitation.filename}
                      </span>
                    </div>
                    <p className="mt-1 text-[11px] text-slate-600">
                      Page <span className="font-mono font-semibold">{selectedCitation.page_number}</span>{' '}
                      &bull; {selectedCitation.section_title}
                    </p>
                  </div>
                  <span className="rounded-lg bg-white px-2 py-1 font-mono text-xs font-bold text-teal-700 ring-1 ring-teal-200">
                    {(selectedCitation.combined_score * 100).toFixed(1)}%
                  </span>
                </div>

                {/* Retrieval Signal Breakdown Bars */}
                <div className="mt-3 space-y-2 rounded-lg bg-white p-2.5 ring-1 ring-slate-200/80">
                  {[
                    { label: 'Hybrid RRF Rank', val: selectedCitation.rrf_score, color: 'bg-teal-600' },
                    { label: 'BM25 Lexical', val: selectedCitation.bm25_score, color: 'bg-blue-600' },
                    { label: 'Dense Vector', val: selectedCitation.vector_score, color: 'bg-indigo-600' },
                  ].map((bar) => (
                    <div key={bar.label}>
                      <div className="flex justify-between text-[11px]">
                        <span className="text-slate-600">{bar.label}</span>
                        <span className="font-mono font-semibold text-slate-800">
                          {(bar.val * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
                        <div
                          className={`h-full rounded-full ${bar.color}`}
                          style={{ width: `${Math.min(100, Math.round(bar.val * 100))}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>

                {/* Full Verbatim Source Text */}
                <div className="mt-3">
                  <div className="mb-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                    Verbatim Source Passage
                  </div>
                  <div className="max-h-56 overflow-y-auto rounded-lg bg-white p-3 text-xs leading-relaxed text-slate-700 ring-1 ring-slate-200/80">
                    {selectedCitation.full_text}
                  </div>
                  <div className="mt-1.5 font-mono text-[10px] text-slate-400">
                    Chunk ID: {selectedCitation.chunk_id}
                  </div>
                </div>
              </div>

              {/* All Retrieved Candidates List */}
              {activeCitations.length > 1 && (
                <div>
                  <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                    All Retrieved Chunks
                  </div>
                  <div className="space-y-1.5">
                    {activeCitations.map((cit) => (
                      <button
                        key={cit.chunk_id}
                        type="button"
                        onClick={() => setSelectedCitation(cit)}
                        className={`w-full rounded-lg border p-2.5 text-left transition cursor-pointer ${
                          selectedCitation.chunk_id === cit.chunk_id
                            ? 'border-teal-400 bg-teal-50/50'
                            : 'border-slate-200 bg-white hover:bg-slate-50'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="truncate text-xs font-medium text-slate-800">
                            <span className="mr-1 font-mono font-semibold text-teal-700">
                              [{cit.index}]
                            </span>
                            {cit.filename} (p.{cit.page_number})
                          </span>
                          <span className="font-mono text-[11px] font-semibold text-slate-600">
                            {(cit.combined_score * 100).toFixed(0)}%
                          </span>
                        </div>
                        <p className="mt-1 line-clamp-2 text-[11px] text-slate-500">
                          {cit.snippet}
                        </p>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
