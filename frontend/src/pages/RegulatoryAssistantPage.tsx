import React, { useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  BookOpen,
  BookOpenCheck,
  Check,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  Database,
  FileText,
  Layers,
  Loader2,
  Search,
  Sparkles,
  Square,
  Trash2,
} from 'lucide-react';
import { PageHeader } from '../components/PageHeader';
import { api } from '../services/api';
import {
  RagAskResponse,
  RagDocumentInfo,
  RagStatusResponse,
} from '../types';

const SUGGESTED_QUERIES = [
  'How should expired medicines be segregated?',
  'Schedule III duties of prescribed authorities',
  'Responsibilities of manufacturers for expired drugs',
  'Disposal of unused drugs by general public',
  'Biomedical waste color-coding categories',
];

export const RegulatoryAssistantPage: React.FC = () => {
  const [status, setStatus] = useState<RagStatusResponse | null>(null);
  const [documents, setDocuments] = useState<RagDocumentInfo[]>([]);
  const [statusError, setStatusError] = useState<string | null>(null);

  const [question, setQuestion] = useState('');
  const [mode, setMode] = useState<'search' | 'generate'>('search');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<RagAskResponse | null>(null);

  const [expandedPassages, setExpandedPassages] = useState<Record<string, boolean>>({});
  const [showTechDetails, setShowTechDetails] = useState(false);
  const [copied, setCopied] = useState(false);

  const abortRef = useRef<AbortController | null>(null);
  const passageRefs = useRef<Record<string, HTMLDivElement | null>>({});

  const loadMetadata = async () => {
    try {
      setStatusError(null);
      const [s, d] = await Promise.all([api.getRagStatus(), api.getRagDocuments()]);
      setStatus(s);
      setDocuments(d);
    } catch (err: any) {
      setStatusError(err?.message || 'Unable to reach Regulatory Intelligence service.');
    }
  };

  useEffect(() => {
    loadMetadata();
  }, []);

  const handleSubmit = async (queryOverride?: string) => {
    const q = (queryOverride ?? question).trim();
    if (q.length < 2 || loading) return;
    if (queryOverride !== undefined) setQuestion(queryOverride);

    if (abortRef.current) abortRef.current.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    setLoading(true);
    setError(null);
    setCopied(false);

    try {
      const resp = await api.askRegulatoryAssistant(
        { question: q, mode, top_k: 5, rerank: true },
        controller.signal
      );
      setResult(resp);
      setExpandedPassages({});
      // Refresh model loaded flags live
      api.getRagStatus().then(setStatus).catch(() => {});
    } catch (err: any) {
      if (err?.name === 'AbortError') {
        setError('Request cancelled.');
      } else {
        setError(err?.message || 'Failed to query the Regulatory Intelligence service.');
      }
    } finally {
      setLoading(false);
      abortRef.current = null;
    }
  };

  const handleCancel = () => {
    if (abortRef.current) {
      abortRef.current.abort();
    }
  };

  const handleClear = () => {
    handleCancel();
    setQuestion('');
    setResult(null);
    setError(null);
    setExpandedPassages({});
    setCopied(false);
  };

  const handleCopyAnswer = async () => {
    if (!result?.answer) return;
    try {
      await navigator.clipboard.writeText(result.answer);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    } catch {
      // ignore clipboard errors
    }
  };

  const jumpToCitation = (citationId: number) => {
    if (!result) return;
    const cit = result.citations.find((c) => c.citation_id === citationId);
    if (!cit) return;
    setExpandedPassages((prev) => ({ ...prev, [cit.chunk_id]: true }));
    const el = passageRefs.current[cit.chunk_id];
    if (el) {
      el.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
  };

  const renderAnswerWithCitations = (text: string) => {
    const parts = text.split(/(\[\d+\])/g);
    return parts.map((part, idx) => {
      const match = /^\[(\d+)\]$/.exec(part);
      if (match) {
        const cid = Number(match[1]);
        return (
          <button
            key={idx}
            type="button"
            onClick={() => jumpToCitation(cid)}
            className="inline-flex items-center px-1.5 py-0.5 mx-0.5 text-[11px] font-bold rounded bg-clinical-50 text-clinical-700 border border-clinical-200 hover:bg-clinical-100 transition cursor-pointer"
            title={`Jump to source [${cid}]`}
          >
            [{cid}]
          </button>
        );
      }
      return <span key={idx}>{part}</span>;
    });
  };

  const togglePassage = (chunkId: string) => {
    setExpandedPassages((prev) => ({ ...prev, [chunkId]: !prev[chunkId] }));
  };

  const isReady = status?.status === 'ready';

  return (
    <div className="space-y-6 animate-fade-in">
      {/* 1. Header */}
      <PageHeader
        title="Regulatory Intelligence"
        subtitle="Search and understand pharmaceutical disposal regulations using AI-assisted document retrieval."
        icon={<BookOpenCheck className="w-5 h-5" />}
        badge={isReady ? 'Index Ready' : status ? 'Index Missing' : 'Connecting...'}
      >
        <div
          className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold border ${
            isReady
              ? 'bg-success-50 text-success-800 border-success-200'
              : 'bg-warning-50 text-warning-800 border-warning-200'
          }`}
        >
          <span
            className={`w-2 h-2 rounded-full ${isReady ? 'bg-success-500' : 'bg-warning-500'}`}
          />
          <span>{isReady ? 'System Available (CPU)' : 'Unavailable'}</span>
        </div>
      </PageHeader>

      {/* Disclaimer Banner */}
      <div className="bg-clinical-50 border border-clinical-200 rounded-lg px-4 py-2.5 flex items-center gap-2.5 text-xs text-clinical-900">
        <AlertTriangle className="w-4 h-4 text-clinical-700 shrink-0" />
        <span>
          AI-assisted regulatory lookup. Verify the cited official documents before making compliance decisions.
        </span>
      </div>

      {/* 2. Knowledge Base Overview (live from backend) */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <div className="card !p-4">
          <div className="flex items-center gap-2 text-xs text-navy-500 font-medium">
            <FileText className="w-4 h-4 text-clinical-600" />
            Documents Indexed
          </div>
          <p className="text-2xl font-bold text-navy-900 mt-1">
            {status ? status.documents_indexed : '—'}
          </p>
        </div>
        <div className="card !p-4">
          <div className="flex items-center gap-2 text-xs text-navy-500 font-medium">
            <Layers className="w-4 h-4 text-teal-600" />
            Knowledge Chunks
          </div>
          <p className="text-2xl font-bold text-navy-900 mt-1">
            {status ? status.chunks_indexed : '—'}
          </p>
        </div>
        <div className="card !p-4">
          <div className="flex items-center gap-2 text-xs text-navy-500 font-medium">
            <Database className="w-4 h-4 text-clinical-600" />
            Embedding Dimensions
          </div>
          <p className="text-2xl font-bold text-navy-900 mt-1">
            {status?.embedding_dimension ?? '—'}
          </p>
        </div>
        <div className="card !p-4">
          <div className="flex items-center gap-2 text-xs text-navy-500 font-medium">
            <BookOpen className="w-4 h-4 text-teal-600" />
            System Status
          </div>
          <p className="text-lg font-bold text-navy-900 mt-1.5 capitalize">
            {statusError ? 'Offline' : status?.status?.replace('_', ' ') ?? 'Loading...'}
          </p>
        </div>
      </div>

      {/* 3. Search Interface */}
      <div className="card space-y-4">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div>
            <h2 className="text-base font-bold text-navy-900">Ask a Regulatory Question</h2>
            <p className="text-xs text-navy-500">
              Fast Search returns reranked original regulatory excerpts in ~2s. AI Assistant synthesizes a cited answer on CPU (may take several minutes).
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-navy-200 p-0.5 bg-navy-50 self-start">
            <button
              type="button"
              onClick={() => setMode('search')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition ${
                mode === 'search'
                  ? 'bg-white text-clinical-800 shadow-xs border border-navy-200'
                  : 'text-navy-600 hover:text-navy-900'
              }`}
            >
              <Search className="w-3.5 h-3.5" />
              Fast Search
            </button>
            <button
              type="button"
              onClick={() => setMode('generate')}
              className={`inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-semibold transition ${
                mode === 'generate'
                  ? 'bg-white text-teal-800 shadow-xs border border-navy-200'
                  : 'text-navy-600 hover:text-navy-900'
              }`}
            >
              <Sparkles className="w-3.5 h-3.5" />
              AI Assistant
            </button>
          </div>
        </div>

        <textarea
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
              e.preventDefault();
              handleSubmit();
            }
          }}
          rows={3}
          placeholder="Example: How should expired medicines and cytotoxic drugs be segregated and disposed of under Indian rules?"
          className="w-full p-3 text-sm rounded-lg border border-navy-200 focus:border-clinical-600 resize-y"
        />

        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-[11px] font-semibold text-navy-400 uppercase tracking-wider">
              Suggested:
            </span>
            {SUGGESTED_QUERIES.map((sq) => (
              <button
                key={sq}
                type="button"
                disabled={loading}
                onClick={() => handleSubmit(sq)}
                className="text-[11px] font-medium px-2.5 py-1 rounded-full bg-navy-50 text-navy-700 border border-navy-200 hover:bg-clinical-50 hover:text-clinical-700 hover:border-clinical-200 transition disabled:opacity-50"
              >
                {sq}
              </button>
            ))}
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleClear}
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg text-xs font-semibold text-navy-700 bg-white border border-navy-200 hover:bg-navy-50 transition"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear
            </button>
            {loading ? (
              <button
                type="button"
                onClick={handleCancel}
                className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg text-xs font-semibold text-white bg-critical-600 hover:bg-critical-700 transition"
              >
                <Square className="w-3.5 h-3.5" />
                Cancel
              </button>
            ) : (
              <button
                type="button"
                disabled={question.trim().length < 2 || !isReady}
                onClick={() => handleSubmit()}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-semibold text-white bg-clinical-600 hover:bg-clinical-700 disabled:opacity-50 transition shadow-xs"
              >
                {mode === 'generate' ? (
                  <Sparkles className="w-3.5 h-3.5" />
                ) : (
                  <Search className="w-3.5 h-3.5" />
                )}
                {mode === 'generate' ? 'Generate Answer' : 'Search Evidence'}
              </button>
            )}
          </div>
        </div>
        <p className="text-[11px] text-navy-400">Tip: Press Ctrl+Enter (or Cmd+Enter) to submit.</p>
      </div>

      {/* Loading indicator (honest — no fake percentage) */}
      {loading && (
        <div className="card flex items-center gap-3 bg-clinical-50/50 border-clinical-200">
          <Loader2 className="w-5 h-5 text-clinical-700 animate-spin shrink-0" />
          <div>
            <p className="text-sm font-semibold text-navy-900">
              {mode === 'generate'
                ? 'Running hybrid retrieval, cross-encoder reranking, and local CPU LLM generation...'
                : 'Searching hybrid BM25 + FAISS index and reranking top candidates...'}
            </p>
            <p className="text-xs text-navy-500 mt-0.5">
              {mode === 'generate'
                ? 'CPU inference with Qwen2.5-1.5B-Instruct may take several minutes on first or full generation. You can cancel anytime.'
                : 'Returning original retrieved evidence excerpts.'}
            </p>
          </div>
        </div>
      )}

      {/* Error */}
      {(error || statusError) && (
        <div className="alert alert-critical text-sm flex items-start gap-2.5">
          <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{error || statusError}</span>
        </div>
      )}

      {/* 4. Results Section */}
      {result && !loading && (
        <div className="space-y-4">
          {/* Generated Answer / Abstention / Warning */}
          {result.generation_status === 'verified' && result.answer && (
            <div className="card border-teal-200 bg-teal-50/30 space-y-3">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <Sparkles className="w-4 h-4 text-teal-700" />
                  <h3 className="text-sm font-bold text-navy-900">Verified Cited Answer</h3>
                </div>
                <button
                  type="button"
                  onClick={handleCopyAnswer}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md text-xs font-medium bg-white border border-navy-200 text-navy-700 hover:bg-navy-50 transition"
                >
                  {copied ? <Check className="w-3.5 h-3.5 text-success-600" /> : <Copy className="w-3.5 h-3.5" />}
                  {copied ? 'Copied' : 'Copy answer'}
                </button>
              </div>
              <p className="text-sm text-navy-800 leading-relaxed whitespace-pre-line">
                {renderAnswerWithCitations(result.answer)}
              </p>
              {result.citations.length > 0 && (
                <div className="pt-2 border-t border-teal-200/70 flex flex-wrap gap-2">
                  {result.citations.map((c) => (
                    <button
                      key={c.citation_id}
                      type="button"
                      onClick={() => jumpToCitation(c.citation_id)}
                      className="text-[11px] font-medium px-2 py-1 rounded bg-white border border-teal-200 text-teal-900 hover:bg-teal-50 transition"
                    >
                      [{c.citation_id}] {c.document_name} (p.{c.page_range})
                    </button>
                  ))}
                </div>
              )}
            </div>
          )}

          {result.generation_status === 'abstained' && (
            <div className="alert alert-warning text-sm space-y-1">
              <p className="font-bold">Not found in the rules</p>
              <p className="text-xs">
                {result.warning || 'Retrieved evidence did not meet the provisional sufficiency threshold.'}
              </p>
            </div>
          )}

          {result.warning && result.generation_status !== 'abstained' && (
            <div className="alert alert-warning text-xs flex items-start gap-2">
              <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
              <span>{result.warning}</span>
            </div>
          )}

          {/* Evidence Cards */}
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-bold text-navy-900">
                Retrieved Evidence ({result.retrieved_passages.length})
              </h3>
              <span className="text-[11px] font-medium px-2 py-0.5 rounded bg-navy-100 text-navy-700">
                Original source excerpts
              </span>
            </div>

            {result.retrieved_passages.map((p) => {
              const isExpanded = !!expandedPassages[p.chunk_id];
              const pageLabel =
                p.page_start === p.page_end
                  ? `p.${p.page_start}`
                  : `p.${p.page_start}–${p.page_end}`;

              return (
                <div
                  key={p.chunk_id}
                  ref={(el) => {
                    passageRefs.current[p.chunk_id] = el;
                  }}
                  className="card !p-4 space-y-2.5"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="space-y-1">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="inline-flex items-center justify-center px-2 py-0.5 rounded bg-clinical-50 text-clinical-800 border border-clinical-200 text-xs font-bold">
                          #{p.rank}
                        </span>
                        <span className="text-sm font-semibold text-navy-900">
                          {p.document_name}
                        </span>
                        {p.document_type && (
                          <span className="text-[10px] font-semibold uppercase tracking-wider px-1.5 py-0.5 rounded bg-navy-100 text-navy-700">
                            {p.document_type}
                          </span>
                        )}
                        {p.year && (
                          <span className="text-xs text-navy-500">({p.year})</span>
                        )}
                      </div>
                      <p className="text-xs text-navy-600">
                        <span className="font-medium">Section:</span> {p.section || 'Unspecified'} •{' '}
                        <span className="font-medium">Pages:</span> {pageLabel}
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => togglePassage(p.chunk_id)}
                      className="inline-flex items-center gap-1 text-xs font-semibold text-clinical-700 hover:text-clinical-900"
                    >
                      {isExpanded ? 'Collapse' : 'Expand'}
                      {isExpanded ? (
                        <ChevronUp className="w-3.5 h-3.5" />
                      ) : (
                        <ChevronDown className="w-3.5 h-3.5" />
                      )}
                    </button>
                  </div>

                  <p className="text-xs text-navy-700 leading-relaxed whitespace-pre-line">
                    {isExpanded ? p.text : `${p.text.slice(0, 320)}${p.text.length > 320 ? '…' : ''}`}
                  </p>

                  {isExpanded && (
                    <div className="pt-2 border-t border-navy-100 flex flex-wrap gap-3 text-[11px] text-navy-500">
                      <span>Chunk ID: <code className="font-mono">{p.chunk_id}</code></span>
                      {p.bm25_score !== null && <span>BM25: {p.bm25_score.toFixed(3)}</span>}
                      {p.dense_score !== null && <span>Dense cos: {p.dense_score.toFixed(4)}</span>}
                      {p.rrf_score !== null && <span>RRF: {p.rrf_score.toFixed(6)}</span>}
                      {p.rerank_score !== null && <span>CE logit: {p.rerank_score.toFixed(4)}</span>}
                    </div>
                  )}
                </div>
              );
            })}
          </div>

          {/* 6. Technical Details (Collapsible) */}
          <div className="card !p-4">
            <button
              type="button"
              onClick={() => setShowTechDetails((prev) => !prev)}
              className="w-full flex items-center justify-between text-xs font-bold text-navy-800"
            >
              <span className="inline-flex items-center gap-2">
                <Clock className="w-4 h-4 text-clinical-600" />
                Technical Details & Latency Breakdown
              </span>
              {showTechDetails ? (
                <ChevronUp className="w-4 h-4 text-navy-500" />
              ) : (
                <ChevronDown className="w-4 h-4 text-navy-500" />
              )}
            </button>
            {showTechDetails && (
              <div className="mt-3 pt-3 border-t border-navy-100 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs text-navy-700">
                <div>
                  <span className="text-navy-400 block">Embedding Model</span>
                  <span className="font-mono text-[11px]">{result.embedding_model}</span>
                </div>
                <div>
                  <span className="text-navy-400 block">Reranker Model</span>
                  <span className="font-mono text-[11px]">{result.reranker_model || 'Disabled'}</span>
                </div>
                <div>
                  <span className="text-navy-400 block">Generation Model</span>
                  <span className="font-mono text-[11px]">{result.generation_model || 'Disabled (Fast Search)'}</span>
                </div>
                <div>
                  <span className="text-navy-400 block">Retrieval Method</span>
                  <span className="font-medium">{result.retrieval_mode}</span>
                </div>
                <div>
                  <span className="text-navy-400 block">Retrieval Latency</span>
                  <span className="font-semibold">{result.latency_ms.retrieval.toFixed(2)} ms</span>
                </div>
                <div>
                  <span className="text-navy-400 block">Reranking Latency</span>
                  <span className="font-semibold">{result.latency_ms.reranking.toFixed(2)} ms</span>
                </div>
                <div>
                  <span className="text-navy-400 block">Generation Latency</span>
                  <span className="font-semibold">{result.latency_ms.generation.toFixed(2)} ms</span>
                </div>
                <div>
                  <span className="text-navy-400 block">Total Time</span>
                  <span className="font-semibold">{result.latency_ms.total.toFixed(2)} ms</span>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* 5. Regulatory Sources */}
      <div className="card space-y-3">
        <h3 className="text-sm font-bold text-navy-900">Indexed Regulatory Sources</h3>
        {documents.length === 0 ? (
          <p className="text-xs text-navy-500">No indexed documents reported by backend.</p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse text-xs">
              <thead>
                <tr className="border-b border-navy-200 text-navy-500">
                  <th className="py-2 pr-4 font-semibold">Document Name</th>
                  <th className="py-2 px-3 font-semibold">Type</th>
                  <th className="py-2 px-3 font-semibold">Year</th>
                  <th className="py-2 px-3 font-semibold text-right">Pages</th>
                  <th className="py-2 pl-3 font-semibold text-right">Indexed Chunks</th>
                </tr>
              </thead>
              <tbody>
                {documents.map((d) => (
                  <tr key={d.document_name} className="border-b border-navy-100 last:border-0">
                    <td className="py-2.5 pr-4 font-medium text-navy-900">{d.document_name}</td>
                    <td className="py-2.5 px-3 capitalize text-navy-600">{d.document_type || '—'}</td>
                    <td className="py-2.5 px-3 text-navy-600">{d.year ?? '—'}</td>
                    <td className="py-2.5 px-3 text-right text-navy-600">{d.total_pages ?? '—'}</td>
                    <td className="py-2.5 pl-3 text-right font-semibold text-navy-900">{d.indexed_chunks}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
