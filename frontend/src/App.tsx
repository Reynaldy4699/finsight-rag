import React, { useCallback, useEffect, useState } from 'react'
import {
  BarChart3,
  Cpu,
  FileStack,
  Landmark,
  MessageSquareText,
  ShieldCheck,
} from 'lucide-react'
import { api, IS_STATIC_DEMO } from './api/client'
import { ArchitectureView } from './components/ArchitectureView'
import { ChatWorkspace } from './components/ChatWorkspace'
import { EvaluationDashboard } from './components/EvaluationDashboard'
import { KnowledgeBase } from './components/KnowledgeBase'
import type { DocumentInfo, SystemStatusResponse, TelemetryPoint } from './types/rag'

type ActiveTab = 'chat' | 'documents' | 'evaluation' | 'architecture'

const NAV_ITEMS: { id: ActiveTab; label: string; desc: string; icon: React.ComponentType<{ className?: string }> }[] = [
  { id: 'chat', label: 'Document Q&A', desc: 'Cited hybrid search', icon: MessageSquareText },
  { id: 'documents', label: 'Knowledge Base', desc: 'PDF ingest & chunks', icon: FileStack },
  { id: 'evaluation', label: 'Evaluation Studio', desc: 'Benchmarks & A/B', icon: BarChart3 },
  { id: 'architecture', label: 'Architecture & Ops', desc: 'Pipeline & telemetry', icon: Cpu },
]

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('chat')
  const [status, setStatus] = useState<SystemStatusResponse | null>(null)
  const [documents, setDocuments] = useState<DocumentInfo[]>([])
  const [telemetry, setTelemetry] = useState<TelemetryPoint[]>([])
  const [apiError, setApiError] = useState<string | null>(null)

  const refreshState = useCallback(async () => {
    try {
      const [statusData, docsData, telemetryData] = await Promise.all([
        api.getStatus(),
        api.listDocuments(),
        api.getTelemetry(),
      ])
      setStatus(statusData)
      setDocuments(docsData)
      setTelemetry(telemetryData)
      setApiError(null)
    } catch (err) {
      setApiError(
        err instanceof Error
          ? err.message
          : 'Unable to reach FinSight RAG API at http://localhost:8000'
      )
    }
  }, [])

  useEffect(() => {
    refreshState()
  }, [refreshState])

  return (
    <div className="flex min-h-screen flex-col bg-slate-50 lg:flex-row">
      {/* Institutional Left Sidebar */}
      <aside className="flex w-full shrink-0 flex-col justify-between border-b border-slate-200 bg-slate-900 text-slate-100 lg:w-64 lg:border-r lg:border-b-0">
        <div>
          {/* Brand Header */}
          <div className="flex items-center gap-3 border-b border-slate-800 px-5 py-5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-teal-500 text-slate-950 shadow-sm">
              <Landmark className="h-5 w-5" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-tight text-white">FinSight RAG</div>
              <div className="text-[11px] text-slate-400">Banking Document AI</div>
            </div>
          </div>

          {/* Navigation */}
          <nav className="grid grid-cols-2 gap-1 p-3 sm:grid-cols-4 lg:grid-cols-1">
            {NAV_ITEMS.map((item) => {
              const active = activeTab === item.id
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  className={`flex items-center gap-3 rounded-lg px-3 py-2.5 text-left transition cursor-pointer ${
                    active
                      ? 'bg-teal-600/20 text-white ring-1 ring-teal-500/40'
                      : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-100'
                  }`}
                >
                  <item.icon
                    className={`h-4 w-4 shrink-0 ${active ? 'text-teal-400' : 'text-slate-400'}`}
                  />
                  <div className="min-w-0">
                    <div className="truncate text-xs font-semibold">{item.label}</div>
                    <div className="hidden truncate text-[10px] text-slate-400 lg:block">
                      {item.desc}
                    </div>
                  </div>
                </button>
              )
            })}
          </nav>
        </div>

        {/* Live Engine Status Footer */}
        <div className="hidden border-t border-slate-800 p-4 lg:block">
          <div className="rounded-lg bg-slate-800/70 p-3">
            <div className="flex items-center justify-between">
              <span className="inline-flex items-center gap-1.5 text-[11px] font-medium text-slate-300">
                <span
                  className={`h-2 w-2 rounded-full ${
                    apiError ? 'bg-red-500' : 'bg-emerald-400'
                  }`}
                />
                {apiError ? 'API Disconnected' : 'Engine Online'}
              </span>
              <span className="rounded bg-slate-700 px-1.5 py-0.5 font-mono text-[10px] uppercase text-teal-300">
                {status?.active_llm_provider ?? 'local'}
              </span>
            </div>
            {status && (
              <div className="mt-2.5 grid grid-cols-2 gap-2 border-t border-slate-700/80 pt-2 font-mono text-[10px] text-slate-400">
                <div>
                  <div className="text-slate-500">DOCS</div>
                  <div className="text-xs font-semibold text-white">{status.total_documents}</div>
                </div>
                <div>
                  <div className="text-slate-500">CHUNKS</div>
                  <div className="text-xs font-semibold text-white">{status.total_chunks}</div>
                </div>
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Main Content Area */}
      <div className="flex flex-1 flex-col">
        {/* Top Bar */}
        <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 bg-white px-6 py-3.5">
          <div>
            <h1 className="text-base font-semibold text-slate-900">
              {NAV_ITEMS.find((i) => i.id === activeTab)?.label}
            </h1>
            <p className="text-xs text-slate-500">
              Hybrid Retrieval (BM25 + Dense Vector + RRF) &bull; Page-Level Citations &bull;
              Quantitative LLM Ops
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {IS_STATIC_DEMO && (
              <span className="inline-flex items-center gap-1.5 rounded-full bg-blue-50 px-3 py-1 text-xs font-medium text-blue-700 ring-1 ring-blue-200">
                Interactive Browser Demo
              </span>
            )}
            <span className="inline-flex items-center gap-1.5 rounded-full bg-emerald-50 px-3 py-1 text-xs font-medium text-emerald-700 ring-1 ring-emerald-200">
              <ShieldCheck className="h-3.5 w-3.5" />
              Anti-Hallucination Guardrail Active
            </span>
          </div>
        </header>

        {/* Main Workspace */}
        <main className="flex-1 p-5 lg:p-6">
          {apiError && (
            <div className="mb-4 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-700">
              <strong>Backend connection warning:</strong> {apiError}. Start the FastAPI server with{' '}
              <code className="rounded bg-red-100 px-1.5 py-0.5 font-mono">
                uvicorn app.main:app --reload
              </code>
              .
            </div>
          )}

          {activeTab === 'chat' && (
            <ChatWorkspace documents={documents} onQueryComplete={refreshState} />
          )}
          {activeTab === 'documents' && (
            <KnowledgeBase documents={documents} onCorpusChanged={refreshState} />
          )}
          {activeTab === 'evaluation' && <EvaluationDashboard />}
          {activeTab === 'architecture' && (
            <ArchitectureView status={status} telemetry={telemetry} />
          )}
        </main>
      </div>
    </div>
  )
}
