import React, { useRef, useState } from 'react'
import {
  CheckCircle2,
  Eye,
  FileCode,
  FileText,
  Layers,
  RefreshCw,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react'
import { api } from '../api/client'
import type { DocumentChunk, DocumentInfo } from '../types/rag'

interface KnowledgeBaseProps {
  documents: DocumentInfo[]
  onCorpusChanged: () => void
}

export function KnowledgeBase({ documents, onCorpusChanged }: KnowledgeBaseProps) {
  const [uploading, setUploading] = useState(false)
  const [resetting, setResetting] = useState(false)
  const [dragActive, setDragActive] = useState(false)
  const [banner, setBanner] = useState<{ type: 'success' | 'error'; text: string } | null>(null)

  // Chunk Inspector state
  const [inspectedDoc, setInspectedDoc] = useState<DocumentInfo | null>(null)
  const [chunks, setChunks] = useState<DocumentChunk[]>([])
  const [loadingChunks, setLoadingChunks] = useState(false)

  const fileInputRef = useRef<HTMLInputElement | null>(null)

  const handleUploadFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return
    setUploading(true)
    setBanner(null)
    try {
      const messages: string[] = []
      for (const file of Array.from(files)) {
        const res = await api.uploadDocument(file)
        messages.push(res.message)
      }
      setBanner({ type: 'success', text: messages.join(' ') })
      onCorpusChanged()
    } catch (err) {
      setBanner({
        type: 'error',
        text: err instanceof Error ? err.message : 'Failed to upload document',
      })
    } finally {
      setUploading(false)
      if (fileInputRef.current) fileInputRef.current.value = ''
    }
  }

  const handleDelete = async (doc: DocumentInfo) => {
    try {
      await api.deleteDocument(doc.doc_id)
      if (inspectedDoc?.doc_id === doc.doc_id) {
        setInspectedDoc(null)
        setChunks([])
      }
      setBanner({ type: 'success', text: `Removed '${doc.filename}' from hybrid index.` })
      onCorpusChanged()
    } catch (err) {
      setBanner({
        type: 'error',
        text: err instanceof Error ? err.message : 'Failed to delete document',
      })
    }
  }

  const handleResetSamples = async () => {
    setResetting(true)
    setBanner(null)
    try {
      await api.resetSamples()
      setInspectedDoc(null)
      setChunks([])
      setBanner({
        type: 'success',
        text: 'Restored default Banking & Fintech PDF corpus (3 documents re-indexed).',
      })
      onCorpusChanged()
    } catch (err) {
      setBanner({
        type: 'error',
        text: err instanceof Error ? err.message : 'Failed to reset samples',
      })
    } finally {
      setResetting(false)
    }
  }

  const inspectChunks = async (doc: DocumentInfo) => {
    setInspectedDoc(doc)
    setLoadingChunks(true)
    try {
      const data = await api.getDocumentChunks(doc.doc_id)
      setChunks(data)
    } catch {
      setChunks([])
    } finally {
      setLoadingChunks(false)
    }
  }

  const totalPages = documents.reduce((acc, d) => acc + d.page_count, 0)
  const totalChunks = documents.reduce((acc, d) => acc + d.chunk_count, 0)
  const totalTokens = documents.reduce((acc, d) => acc + d.total_tokens, 0)

  return (
    <div className="space-y-5">
      {/* KPI Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
        {[
          { label: 'Indexed Documents', value: documents.length, sub: 'PDF, TXT, Markdown' },
          { label: 'Total Pages / Sections', value: totalPages, sub: 'Page-preserving parser' },
          {
            label: 'Searchable Chunks',
            value: totalChunks,
            sub: `${totalTokens.toLocaleString()} indexed tokens`,
          },
        ].map((kpi) => (
          <div
            key={kpi.label}
            className="rounded-xl border border-slate-200 bg-white px-5 py-4 shadow-xs"
          >
            <div className="text-xs font-medium text-slate-500">{kpi.label}</div>
            <div className="mt-1 font-mono text-2xl font-bold text-slate-900">{kpi.value}</div>
            <div className="mt-0.5 text-xs text-slate-400">{kpi.sub}</div>
          </div>
        ))}
      </div>

      {/* Upload Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault()
          setDragActive(true)
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault()
          setDragActive(false)
          handleUploadFiles(e.dataTransfer.files)
        }}
        className={`rounded-xl border-2 border-dashed p-6 text-center transition ${
          dragActive
            ? 'border-teal-500 bg-teal-50/60'
            : 'border-slate-300 bg-white hover:border-teal-400'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,.txt,.md,.markdown"
          multiple
          onChange={(e) => handleUploadFiles(e.target.files)}
          className="hidden"
        />
        <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-xl bg-teal-50 text-teal-600">
          <UploadCloud className="h-5 w-5" />
        </div>
        <h3 className="mt-3 text-sm font-semibold text-slate-900">
          Upload Financial Reports, SOPs, Contracts, or Compliance Policies
        </h3>
        <p className="mt-1 text-xs text-slate-500">
          Drag &amp; drop <span className="font-mono font-medium">.pdf</span>,{' '}
          <span className="font-mono font-medium">.txt</span>, or{' '}
          <span className="font-mono font-medium">.md</span> files (up to 15 MB). Chunks are
          immediately indexed into BM25 + Dense Vector storage.
        </p>
        <div className="mt-4 flex flex-wrap items-center justify-center gap-2.5">
          <button
            type="button"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
            className="inline-flex items-center gap-1.5 rounded-lg bg-teal-600 px-4 py-2 text-xs font-semibold text-white shadow-xs transition hover:bg-teal-700 disabled:opacity-50 cursor-pointer"
          >
            <UploadCloud className="h-4 w-4" />
            {uploading ? 'Parsing & Indexing...' : 'Select Files to Index'}
          </button>
          <button
            type="button"
            disabled={resetting}
            onClick={handleResetSamples}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 disabled:opacity-50 cursor-pointer"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${resetting ? 'animate-spin' : ''}`} />
            Reset Sample Banking Corpus
          </button>
        </div>
      </div>

      {banner && (
        <div
          className={`flex items-center gap-2 rounded-lg border px-4 py-2.5 text-xs font-medium ${
            banner.type === 'success'
              ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
              : 'border-red-200 bg-red-50 text-red-700'
          }`}
        >
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{banner.text}</span>
        </div>
      )}

      {/* Documents List + Optional Chunk Inspector */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div
          className={`rounded-xl border border-slate-200 bg-white shadow-xs ${
            inspectedDoc ? 'lg:col-span-6' : 'lg:col-span-12'
          }`}
        >
          <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
            <h3 className="text-sm font-semibold text-slate-900">Indexed Knowledge Base</h3>
            <span className="font-mono text-xs text-slate-500">
              {documents.length} active {documents.length === 1 ? 'document' : 'documents'}
            </span>
          </div>

          <div className="divide-y divide-slate-100">
            {documents.map((doc) => (
              <div
                key={doc.doc_id}
                className="flex flex-wrap items-center justify-between gap-3 px-5 py-4 transition hover:bg-slate-50/70"
              >
                <div className="flex items-start gap-3">
                  <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-slate-100 text-slate-700">
                    {doc.file_type === 'pdf' ? (
                      <FileText className="h-4 w-4 text-teal-700" />
                    ) : (
                      <FileCode className="h-4 w-4 text-blue-700" />
                    )}
                  </div>
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="text-sm font-semibold text-slate-900">{doc.filename}</span>
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold uppercase ${
                          doc.is_sample
                            ? 'bg-teal-50 text-teal-700 ring-1 ring-teal-200'
                            : 'bg-blue-50 text-blue-700 ring-1 ring-blue-200'
                        }`}
                      >
                        {doc.is_sample ? 'Sample Corpus' : 'Uploaded'}
                      </span>
                    </div>
                    <div className="mt-1 flex flex-wrap items-center gap-3 font-mono text-[11px] text-slate-500">
                      <span>{doc.page_count} pages</span>
                      <span>&bull;</span>
                      <span>{doc.chunk_count} chunks</span>
                      <span>&bull;</span>
                      <span>{doc.total_tokens.toLocaleString()} tokens</span>
                      <span>&bull;</span>
                      <span className="text-slate-400">{doc.doc_id}</span>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => inspectChunks(doc)}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 transition hover:border-teal-300 hover:text-teal-700 cursor-pointer"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    Inspect Chunks
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDelete(doc)}
                    className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-500 transition hover:border-red-200 hover:bg-red-50 hover:text-red-700 cursor-pointer"
                    title="Delete document"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))}

            {documents.length === 0 && (
              <div className="px-5 py-10 text-center text-sm text-slate-500">
                No documents indexed. Upload a file or click "Reset Sample Banking Corpus".
              </div>
            )}
          </div>
        </div>

        {/* Chunk Inspector Drawer */}
        {inspectedDoc && (
          <div className="rounded-xl border border-slate-200 bg-white shadow-xs lg:col-span-6">
            <div className="flex items-center justify-between border-b border-slate-200 px-5 py-3.5">
              <div className="flex items-center gap-2">
                <Layers className="h-4 w-4 text-teal-600" />
                <div>
                  <h3 className="text-sm font-semibold text-slate-900">
                    Chunk Inspector — {inspectedDoc.filename}
                  </h3>
                  <p className="font-mono text-[11px] text-slate-500">
                    {chunks.length} structure-aware chunks (recursive overlap)
                  </p>
                </div>
              </div>
              <button
                type="button"
                onClick={() => setInspectedDoc(null)}
                className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700 cursor-pointer"
              >
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="max-h-[480px] space-y-3 overflow-y-auto p-4">
              {loadingChunks ? (
                <div className="py-10 text-center text-xs text-slate-500">Loading chunks...</div>
              ) : (
                chunks.map((chunk) => (
                  <div
                    key={chunk.chunk_id}
                    className="rounded-lg border border-slate-200 bg-slate-50/60 p-3"
                  >
                    <div className="mb-1.5 flex flex-wrap items-center justify-between gap-2">
                      <span className="font-mono text-[11px] font-semibold text-teal-700">
                        {chunk.chunk_id} &bull; Page {chunk.page_number}
                      </span>
                      <span className="rounded bg-white px-2 py-0.5 font-mono text-[10px] text-slate-500 ring-1 ring-slate-200">
                        {chunk.token_count} tok
                      </span>
                    </div>
                    <div className="mb-1 text-[11px] font-semibold text-slate-700">
                      {chunk.section_title}
                    </div>
                    <p className="text-xs leading-relaxed text-slate-600">{chunk.text}</p>
                  </div>
                ))
              )}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
