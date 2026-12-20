import React, { useEffect, useState } from 'react'
import {
  Award,
  BarChart3,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Coins,
  Play,
  ShieldCheck,
  Sparkles,
  XCircle,
} from 'lucide-react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { api } from '../api/client'
import type {
  EvalRunResponse,
  RetrievalMethod,
  StrategyComparisonResponse,
} from '../types/rag'

export function EvaluationDashboard() {
  const [evalMethod, setEvalMethod] = useState<RetrievalMethod>('hybrid_rrf')
  const [topK, setTopK] = useState(5)
  const [threshold, setThreshold] = useState(0.35)

  const [evalResult, setEvalResult] = useState<EvalRunResponse | null>(null)
  const [comparison, setComparison] = useState<StrategyComparisonResponse | null>(null)
  const [runningEval, setRunningEval] = useState(false)
  const [runningCompare, setRunningCompare] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const [filterMode, setFilterMode] = useState<'all' | 'passed' | 'failed' | 'adversarial'>('all')
  const [expandedId, setExpandedId] = useState<string | null>(null)

  const runBenchmark = async (methodOverride?: RetrievalMethod) => {
    const activeMethod = methodOverride ?? evalMethod
    setRunningEval(true)
    setError(null)
    try {
      const data = await api.runEvaluation({
        retrieval_method: activeMethod,
        top_k: topK,
        hybrid_alpha: 0.55,
        abstention_threshold: threshold,
      })
      setEvalResult(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Evaluation run failed')
    } finally {
      setRunningEval(false)
    }
  }

  const runABComparison = async () => {
    setRunningCompare(true)
    setError(null)
    try {
      const data = await api.compareStrategies({
        top_k: topK,
        hybrid_alpha: 0.55,
        abstention_threshold: threshold,
      })
      setComparison(data)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Strategy comparison failed')
    } finally {
      setRunningCompare(false)
    }
  }

  // Auto-run both on initial mount so recruiter sees live quantitative metrics immediately
  useEffect(() => {
    runBenchmark('hybrid_rrf')
    runABComparison()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const chartData = comparison
    ? [
        {
          metric: 'Pass Rate',
          BM25: Number(((comparison.strategies.find((s) => s.retrieval_method === 'bm25')?.pass_rate ?? 0) * 100).toFixed(1)),
          Vector: Number(((comparison.strategies.find((s) => s.retrieval_method === 'vector')?.pass_rate ?? 0) * 100).toFixed(1)),
          'Hybrid RRF': Number(((comparison.strategies.find((s) => s.retrieval_method === 'hybrid_rrf')?.pass_rate ?? 0) * 100).toFixed(1)),
        },
        {
          metric: `Recall@${comparison.top_k}`,
          BM25: Number(((comparison.strategies.find((s) => s.retrieval_method === 'bm25')?.avg_recall_at_k ?? 0) * 100).toFixed(1)),
          Vector: Number(((comparison.strategies.find((s) => s.retrieval_method === 'vector')?.avg_recall_at_k ?? 0) * 100).toFixed(1)),
          'Hybrid RRF': Number(((comparison.strategies.find((s) => s.retrieval_method === 'hybrid_rrf')?.avg_recall_at_k ?? 0) * 100).toFixed(1)),
        },
        {
          metric: 'MRR',
          BM25: Number(((comparison.strategies.find((s) => s.retrieval_method === 'bm25')?.avg_mrr ?? 0) * 100).toFixed(1)),
          Vector: Number(((comparison.strategies.find((s) => s.retrieval_method === 'vector')?.avg_mrr ?? 0) * 100).toFixed(1)),
          'Hybrid RRF': Number(((comparison.strategies.find((s) => s.retrieval_method === 'hybrid_rrf')?.avg_mrr ?? 0) * 100).toFixed(1)),
        },
        {
          metric: 'Faithfulness',
          BM25: Number(((comparison.strategies.find((s) => s.retrieval_method === 'bm25')?.avg_faithfulness ?? 0) * 100).toFixed(1)),
          Vector: Number(((comparison.strategies.find((s) => s.retrieval_method === 'vector')?.avg_faithfulness ?? 0) * 100).toFixed(1)),
          'Hybrid RRF': Number(((comparison.strategies.find((s) => s.retrieval_method === 'hybrid_rrf')?.avg_faithfulness ?? 0) * 100).toFixed(1)),
        },
        {
          metric: 'Fact Match',
          BM25: Number(((comparison.strategies.find((s) => s.retrieval_method === 'bm25')?.avg_fact_match ?? 0) * 100).toFixed(1)),
          Vector: Number(((comparison.strategies.find((s) => s.retrieval_method === 'vector')?.avg_fact_match ?? 0) * 100).toFixed(1)),
          'Hybrid RRF': Number(((comparison.strategies.find((s) => s.retrieval_method === 'hybrid_rrf')?.avg_fact_match ?? 0) * 100).toFixed(1)),
        },
        {
          metric: 'Abstention',
          BM25: Number(((comparison.strategies.find((s) => s.retrieval_method === 'bm25')?.abstention_accuracy ?? 0) * 100).toFixed(1)),
          Vector: Number(((comparison.strategies.find((s) => s.retrieval_method === 'vector')?.abstention_accuracy ?? 0) * 100).toFixed(1)),
          'Hybrid RRF': Number(((comparison.strategies.find((s) => s.retrieval_method === 'hybrid_rrf')?.abstention_accuracy ?? 0) * 100).toFixed(1)),
        },
      ]
    : []

  const filteredResults = (evalResult?.results ?? []).filter((r) => {
    if (filterMode === 'passed') return r.passed
    if (filterMode === 'failed') return !r.passed
    if (filterMode === 'adversarial') return r.should_abstain
    return true
  })

  const summary = evalResult?.summary

  return (
    <div className="space-y-5">
      {/* Control Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-slate-200 bg-white px-5 py-4 shadow-xs">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            RAG Evaluation &amp; A/B Retrieval Benchmark Suite
          </h2>
          <p className="mt-0.5 text-xs text-slate-500">
            15 curated Banking &amp; Fintech golden test cases (12 factual + 3 adversarial
            out-of-scope anti-hallucination traps).
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            value={evalMethod}
            onChange={(e) => setEvalMethod(e.target.value as RetrievalMethod)}
            className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 text-xs font-medium text-slate-800 focus:border-teal-500 focus:outline-none"
          >
            <option value="hybrid_rrf">Strategy: Hybrid RRF</option>
            <option value="vector">Strategy: Dense Vector</option>
            <option value="bm25">Strategy: BM25 Sparse</option>
          </select>

          <select
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-xs font-medium text-slate-800"
          >
            <option value={3}>Top-K = 3</option>
            <option value={5}>Top-K = 5</option>
            <option value={8}>Top-K = 8</option>
          </select>

          <select
            value={threshold}
            onChange={(e) => setThreshold(Number(e.target.value))}
            className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-xs font-medium text-slate-800"
          >
            <option value={0.25}>Gate = 0.25</option>
            <option value={0.35}>Gate = 0.35</option>
            <option value={0.45}>Gate = 0.45</option>
          </select>

          <button
            type="button"
            disabled={runningEval}
            onClick={() => runBenchmark()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-teal-600 px-3.5 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-teal-700 disabled:opacity-50 cursor-pointer"
          >
            <Play className="h-3.5 w-3.5" />
            {runningEval ? 'Evaluating...' : 'Run Benchmark'}
          </button>

          <button
            type="button"
            disabled={runningCompare}
            onClick={runABComparison}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-50 cursor-pointer"
          >
            <BarChart3 className="h-3.5 w-3.5 text-teal-600" />
            {runningCompare ? 'Comparing...' : 'A/B Compare All'}
          </button>
        </div>
      </div>

      {error && (
        <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-700">
          {error}
        </div>
      )}

      {/* Executive KPI Cards */}
      {summary && (
        <div className="grid grid-cols-2 gap-4 lg:grid-cols-6">
          {[
            {
              label: 'Overall Pass Rate',
              value: `${(summary.pass_rate * 100).toFixed(1)}%`,
              sub: `${Math.round(summary.pass_rate * summary.total_cases)}/${summary.total_cases} cases passed`,
              accent: 'text-teal-700',
              icon: Award,
            },
            {
              label: 'Faithfulness',
              value: `${(summary.avg_faithfulness * 100).toFixed(1)}%`,
              sub: 'Claim & number grounding',
              accent: 'text-emerald-700',
              icon: ShieldCheck,
            },
            {
              label: `Recall@${topK} / MRR`,
              value: `${(summary.avg_recall_at_k * 100).toFixed(0)}% / ${summary.avg_mrr.toFixed(2)}`,
              sub: 'Source & page precision',
              accent: 'text-blue-700',
              icon: Sparkles,
            },
            {
              label: 'Abstention Acc.',
              value: `${(summary.abstention_accuracy * 100).toFixed(0)}%`,
              sub: `${summary.unanswerable_cases} adversarial traps`,
              accent: 'text-amber-700',
              icon: ShieldCheck,
            },
            {
              label: 'P95 Latency',
              value: `${summary.p95_latency_ms.toFixed(1)} ms`,
              sub: `Avg ${summary.avg_latency_ms.toFixed(1)} ms`,
              accent: 'text-slate-900',
              icon: Clock,
            },
            {
              label: 'Est. Cost / 1K',
              value: `$${summary.estimated_cost_per_1k_queries_usd.toFixed(3)}`,
              sub: `~${Math.round(summary.avg_tokens_per_query)} tok/query`,
              accent: 'text-slate-900',
              icon: Coins,
            },
          ].map((kpi) => (
            <div
              key={kpi.label}
              className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs"
            >
              <div className="flex items-center justify-between">
                <span className="text-[11px] font-medium text-slate-500">{kpi.label}</span>
                <kpi.icon className="h-3.5 w-3.5 text-slate-400" />
              </div>
              <div className={`mt-1.5 font-mono text-xl font-bold ${kpi.accent}`}>{kpi.value}</div>
              <div className="mt-0.5 text-[11px] text-slate-400">{kpi.sub}</div>
            </div>
          ))}
        </div>
      )}

      {/* A/B Strategy Comparison Chart + Summary Table */}
      {comparison && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <div className="rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-8">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-900">
                  Retrieval Strategy A/B Benchmark (BM25 vs. Dense Vector vs. Hybrid RRF)
                </h3>
                <p className="text-xs text-slate-500">
                  All metrics normalized to 0–100% across the 15-case banking golden dataset.
                </p>
              </div>
              <span className="rounded-full bg-teal-50 px-2.5 py-1 font-mono text-[11px] font-semibold text-teal-700 ring-1 ring-teal-200">
                Top Strategy: {comparison.winner}
              </span>
            </div>

            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="metric" tick={{ fontSize: 11, fill: '#475569' }} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#475569' }} unit="%" />
                  <Tooltip
                    formatter={(value: number) => `${value}%`}
                    contentStyle={{
                      borderRadius: '10px',
                      borderColor: '#e2e8f0',
                      fontSize: '12px',
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="BM25" fill="#64748b" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Vector" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="Hybrid RRF" fill="#0d9488" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-5 shadow-xs lg:col-span-4">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">Benchmark Engineering Insight</h3>
              <p className="mt-2 text-xs leading-relaxed text-slate-600">{comparison.insight}</p>

              <div className="mt-4 space-y-2.5">
                {comparison.strategies.map((s) => (
                  <div
                    key={s.retrieval_method}
                    className={`rounded-lg border p-3 ${
                      s.retrieval_method === comparison.winner
                        ? 'border-teal-300 bg-teal-50/40'
                        : 'border-slate-200 bg-slate-50/50'
                    }`}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-mono text-xs font-semibold text-slate-900">
                        {s.retrieval_method}
                      </span>
                      <span className="font-mono text-xs font-bold text-teal-700">
                        {(s.pass_rate * 100).toFixed(1)}% pass
                      </span>
                    </div>
                    <div className="mt-1.5 flex justify-between font-mono text-[11px] text-slate-500">
                      <span>Fact: {(s.avg_fact_match * 100).toFixed(1)}%</span>
                      <span>Rel: {(s.avg_answer_relevance * 100).toFixed(1)}%</span>
                      <span>Lat: {s.avg_latency_ms.toFixed(1)}ms</span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Case-by-Case Audit Table */}
      {evalResult && (
        <div className="rounded-xl border border-slate-200 bg-white shadow-xs">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 px-5 py-3.5">
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Query-by-Query Evaluation Audit ({evalResult.summary.retrieval_method})
              </h3>
              <p className="text-xs text-slate-500">
                Click any test case row to inspect ground-truth expected answer vs. RAG output.
              </p>
            </div>
            <div className="inline-flex rounded-lg bg-slate-100 p-0.5 text-xs">
              {(
                [
                  { id: 'all', label: `All (${evalResult.results.length})` },
                  {
                    id: 'passed',
                    label: `Passed (${evalResult.results.filter((r) => r.passed).length})`,
                  },
                  {
                    id: 'failed',
                    label: `Failed (${evalResult.results.filter((r) => !r.passed).length})`,
                  },
                  {
                    id: 'adversarial',
                    label: `Adversarial (${evalResult.results.filter((r) => r.should_abstain).length})`,
                  },
                ] as const
              ).map((tab) => (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setFilterMode(tab.id)}
                  className={`rounded-md px-2.5 py-1 font-medium transition cursor-pointer ${
                    filterMode === tab.id
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-200 bg-slate-50 text-[11px] font-semibold uppercase tracking-wider text-slate-500">
                <tr>
                  <th className="px-4 py-3">Case</th>
                  <th className="px-4 py-3">Category</th>
                  <th className="px-4 py-3">Question</th>
                  <th className="px-4 py-3 text-center">Status</th>
                  <th className="px-4 py-3 text-right">Faith.</th>
                  <th className="px-4 py-3 text-right">Fact Match</th>
                  <th className="px-4 py-3 text-right">Conf.</th>
                  <th className="px-4 py-3 text-right">Latency</th>
                  <th className="px-4 py-3"></th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {filteredResults.map((row) => {
                  const isOpen = expandedId === row.id
                  return (
                    <React.Fragment key={row.id}>
                      <tr
                        onClick={() => setExpandedId(isOpen ? null : row.id)}
                        className="transition hover:bg-slate-50 cursor-pointer"
                      >
                        <td className="px-4 py-3 font-mono font-semibold text-slate-800">
                          {row.id}
                        </td>
                        <td className="px-4 py-3">
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                              row.should_abstain
                                ? 'bg-amber-50 text-amber-800 ring-1 ring-amber-200'
                                : 'bg-slate-100 text-slate-700'
                            }`}
                          >
                            {row.category}
                          </span>
                        </td>
                        <td className="max-w-md truncate px-4 py-3 text-slate-700">
                          {row.question}
                        </td>
                        <td className="px-4 py-3 text-center">
                          {row.passed ? (
                            <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-semibold text-emerald-700">
                              <CheckCircle2 className="h-3 w-3" />
                              {row.should_abstain ? 'Abstained' : 'Pass'}
                            </span>
                          ) : (
                            <span className="inline-flex items-center gap-1 rounded-full bg-red-50 px-2 py-0.5 text-[11px] font-semibold text-red-700">
                              <XCircle className="h-3 w-3" />
                              Fail
                            </span>
                          )}
                        </td>
                        <td className="px-4 py-3 text-right font-mono text-slate-700">
                          {(row.faithfulness * 100).toFixed(0)}%
                        </td>
                        <td className="px-4 py-3 text-right font-mono text-slate-700">
                          {(row.fact_match_score * 100).toFixed(0)}%
                        </td>
                        <td className="px-4 py-3 text-right font-mono text-slate-600">
                          {(row.top_confidence * 100).toFixed(0)}%
                        </td>
                        <td className="px-4 py-3 text-right font-mono text-slate-500">
                          {row.latency_ms.toFixed(1)} ms
                        </td>
                        <td className="px-4 py-3 text-slate-400">
                          {isOpen ? (
                            <ChevronUp className="h-4 w-4" />
                          ) : (
                            <ChevronDown className="h-4 w-4" />
                          )}
                        </td>
                      </tr>

                      {isOpen && (
                        <tr className="bg-slate-50/70">
                          <td colSpan={9} className="px-5 py-4">
                            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                              <div className="rounded-lg border border-slate-200 bg-white p-3">
                                <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                                  Expected Ground Truth
                                </div>
                                <p className="mt-1 text-xs leading-relaxed text-slate-700">
                                  {row.expected_answer}
                                </p>
                              </div>
                              <div className="rounded-lg border border-teal-200 bg-white p-3">
                                <div className="flex items-center justify-between">
                                  <span className="text-[10px] font-semibold uppercase tracking-wider text-teal-700">
                                    Generated RAG Output
                                  </span>
                                  {row.top_source && (
                                    <span className="font-mono text-[10px] text-slate-500">
                                      Top Source: {row.top_source}
                                    </span>
                                  )}
                                </div>
                                <p className="mt-1 text-xs leading-relaxed text-slate-800">
                                  {row.generated_answer}
                                </p>
                              </div>
                            </div>
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  )
}
