import React from 'react'
import {
  Activity,
  ArrowRight,
  Cpu,
  Database,
  FileSearch,
  GitMerge,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import type { SystemStatusResponse, TelemetryPoint } from '../types/rag'

interface ArchitectureViewProps {
  status: SystemStatusResponse | null
  telemetry: TelemetryPoint[]
}

const PIPELINE_STAGES = [
  {
    step: '01',
    title: 'Structure-Aware Ingestion',
    detail: 'PDF/TXT/MD page extraction, line re-joining, heading detection & overlapping chunks.',
    icon: Database,
  },
  {
    step: '02',
    title: 'Hybrid Dual Index',
    detail: 'BM25Okapi sparse index + Dense Semantic Embeddings with bilingual ID/EN banking synonyms.',
    icon: FileSearch,
  },
  {
    step: '03',
    title: 'Reciprocal Rank Fusion',
    detail: 'RRF combines dense semantic rank & lexical BM25 rank with calibrated confidence scoring.',
    icon: GitMerge,
  },
  {
    step: '04',
    title: 'Anti-Hallucination Gate',
    detail: 'Abstains cleanly when top grounding confidence falls below threshold — zero fabrication.',
    icon: ShieldCheck,
  },
  {
    step: '05',
    title: 'Grounded Synthesizer / LLM',
    detail: 'Pluggable Gemini, OpenAI, or Local Extractive engine with mandatory inline [1] citations.',
    icon: Sparkles,
  },
  {
    step: '06',
    title: 'Live Evaluator & FinOps',
    detail: 'Computes real-time Faithfulness, Answer Relevance, Citation Coverage, Latency & USD cost.',
    icon: Activity,
  },
]

export function ArchitectureView({ status, telemetry }: ArchitectureViewProps) {
  return (
    <div className="space-y-5">
      {/* Architecture Flow */}
      <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              FinSight RAG System Architecture &amp; Guardrail Pipeline
            </h2>
            <p className="mt-0.5 text-xs text-slate-500">
              End-to-end production pattern designed for regulated Banking &amp; Fintech document
              intelligence.
            </p>
          </div>
          <span className="rounded-full bg-slate-100 px-3 py-1 font-mono text-[11px] font-medium text-slate-700">
            FastAPI + React TS + Hybrid RRF
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
          {PIPELINE_STAGES.map((stage, idx) => (
            <div
              key={stage.step}
              className="relative rounded-xl border border-slate-200 bg-slate-50/50 p-4"
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <span className="rounded-md bg-teal-600 px-2 py-0.5 font-mono text-[11px] font-bold text-white">
                    {stage.step}
                  </span>
                  <stage.icon className="h-4 w-4 text-teal-700" />
                </div>
                {idx < PIPELINE_STAGES.length - 1 && (
                  <ArrowRight className="hidden h-3.5 w-3.5 text-slate-300 lg:block" />
                )}
              </div>
              <h3 className="mt-2.5 text-sm font-semibold text-slate-900">{stage.title}</h3>
              <p className="mt-1 text-xs leading-relaxed text-slate-600">{stage.detail}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Live Runtime Configuration */}
      {status && (
        <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs">
          <div className="mb-3 flex items-center gap-2">
            <Cpu className="h-4 w-4 text-teal-600" />
            <h3 className="text-sm font-semibold text-slate-900">Active Runtime Configuration</h3>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[
              { label: 'LLM Provider', value: status.active_llm_provider.toUpperCase() },
              { label: 'Active Model', value: status.llm_model },
              { label: 'Embedding Engine', value: status.active_embedding_provider.toUpperCase() },
              { label: 'Default Hybrid Alpha', value: status.hybrid_alpha.toFixed(2) },
              { label: 'Abstention Threshold', value: status.abstention_threshold.toFixed(2) },
              { label: 'Indexed Documents', value: String(status.total_documents) },
              { label: 'Indexed Chunks', value: String(status.total_chunks) },
              { label: 'Session Queries Served', value: String(status.queries_served) },
            ].map((item) => (
              <div
                key={item.label}
                className="rounded-lg border border-slate-200 bg-slate-50/70 px-3.5 py-2.5"
              >
                <div className="text-[11px] text-slate-500">{item.label}</div>
                <div className="mt-0.5 truncate font-mono text-xs font-semibold text-slate-900">
                  {item.value}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Live Query Telemetry Table */}
      <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
        <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
          <div>
            <h3 className="text-sm font-semibold text-slate-900">Live Query Telemetry Log</h3>
            <p className="text-xs text-slate-500">
              Real-time observability of queries served from the Document Q&amp;A workspace.
            </p>
          </div>
          <span className="font-mono text-xs text-slate-500">{telemetry.length} logged</span>
        </div>

        {telemetry.length === 0 ? (
          <div className="px-5 py-10 text-center text-xs text-slate-500">
            No live queries recorded yet. Ask a question in the Document Q&amp;A tab to see live
            faithfulness, latency, and token telemetry here.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-4 py-2.5">Question</th>
                  <th className="px-4 py-2.5">Mode</th>
                  <th className="px-4 py-2.5">Guardrail</th>
                  <th className="px-4 py-2.5 text-right">Faithfulness</th>
                  <th className="px-4 py-2.5 text-right">Confidence</th>
                  <th className="px-4 py-2.5 text-right">Latency</th>
                  <th className="px-4 py-2.5 text-right">Tokens</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {[...telemetry].reverse().map((row, idx) => (
                  <tr key={idx} className="hover:bg-slate-50/70">
                    <td className="max-w-sm truncate px-4 py-2.5 font-medium text-slate-800">
                      {row.question}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-slate-600">{row.retrieval_method}</td>
                    <td className="px-4 py-2.5">
                      {row.abstained ? (
                        <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                          Abstained
                        </span>
                      ) : (
                        <span className="rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold text-emerald-700">
                          Grounded
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-700">
                      {(row.faithfulness * 100).toFixed(0)}%
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-600">
                      {(row.top_confidence * 100).toFixed(0)}%
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-600">
                      {row.total_latency_ms.toFixed(1)} ms
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-500">
                      {row.total_tokens}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
