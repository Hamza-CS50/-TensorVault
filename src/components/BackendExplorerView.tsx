import { useEffect, useState } from 'react';
import { Check, Copy, Download, FileCode, Loader2 } from 'lucide-react';
import { fetchBackendFileContentApi, fetchBackendFilesApi } from '../lib/api';
import type { BackendFileSummary } from '../lib/types';

export function BackendExplorerView() {
  const [files, setFiles] = useState<BackendFileSummary[]>([]);
  const [selectedPath, setSelectedPath] = useState<string>('');
  const [content, setContent] = useState<string>('');
  const [loadingList, setLoadingList] = useState(true);
  const [loadingFile, setLoadingFile] = useState(false);
  const [copied, setCopied] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchBackendFilesApi()
      .then((res) => {
        if (!active) return;
        setFiles(res.files);
        const preferred =
          res.files.find((f) => f.path === 'app/main.py')?.path || res.files[0]?.path || '';
        setSelectedPath(preferred);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : 'Unable to load backend file tree.');
      })
      .finally(() => {
        if (active) setLoadingList(false);
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedPath) return;
    let active = true;
    setLoadingFile(true);
    setError(null);
    fetchBackendFileContentApi(selectedPath)
      .then((res) => {
        if (active) setContent(res.content);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Unable to load source file.');
      })
      .finally(() => {
        if (active) setLoadingFile(false);
      });
    return () => {
      active = false;
    };
  }, [selectedPath]);

  const handleCopy = async () => {
    await navigator.clipboard.writeText(content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#0F172A]">
            FastAPI, PostgreSQL, and Redis architecture
          </h1>
          <p className="mt-1 text-sm text-[#475569] max-w-2xl leading-relaxed">
            Production Python 3.12 backend included in this workspace with SQLAlchemy 2.0 async,
            pgvector HNSW indexing, Redis singleflight locks, dynamic batching for timm ConvNeXt
            and OpenCLIP, Alembic migrations, Docker Compose, and pytest tests.
          </p>
        </div>

        <a
          href="/api/v1/backend/archive"
          download="tensorvault-fastapi-backend.zip"
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-md bg-[#1D4ED8] text-white hover:bg-[#1E40AF] transition-colors whitespace-nowrap shrink-0"
        >
          <Download className="w-4 h-4" />
          <span>Download ZIP bundle</span>
        </a>
      </div>

      {/* System architecture SVG diagram */}
      <section className="bg-white border border-[#E2E5EB] rounded-lg p-5 overflow-x-auto">
        <div className="min-w-[760px]">
          <svg viewBox="0 0 880 148" className="w-full h-auto" role="img" aria-label="TensorVault FastAPI system architecture diagram">
            <defs>
              <marker id="arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto">
                <path d="M0,0 L8,4 L0,8 Z" fill="#64748B" />
              </marker>
            </defs>

            {/* Box 1: Client */}
            <rect x="8" y="34" width="136" height="80" rx="6" fill="#F8FAFC" stroke="#CBD5E1" />
            <text x="76" y="64" textAnchor="middle" fill="#0F172A" fontSize="13" fontWeight="600" fontFamily="Manrope, sans-serif">Client / SDK</text>
            <text x="76" y="84" textAnchor="middle" fill="#475569" fontSize="11" fontFamily="JetBrains Mono, monospace">REST + Multipart</text>
            <text x="76" y="100" textAnchor="middle" fill="#64748B" fontSize="10" fontFamily="JetBrains Mono, monospace">X-API-Key</text>

            <line x1="144" y1="74" x2="184" y2="74" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrow)" />

            {/* Box 2: FastAPI */}
            <rect x="188" y="34" width="156" height="80" rx="6" fill="#EFF6FF" stroke="#1D4ED8" />
            <text x="266" y="64" textAnchor="middle" fill="#0F172A" fontSize="13" fontWeight="600" fontFamily="Manrope, sans-serif">FastAPI Async</text>
            <text x="266" y="84" textAnchor="middle" fill="#1D4ED8" fontSize="11" fontFamily="JetBrains Mono, monospace">Pydantic v2 + ASGI</text>
            <text x="266" y="100" textAnchor="middle" fill="#475569" fontSize="10" fontFamily="JetBrains Mono, monospace">RFC 9457 + Metrics</text>

            <line x1="344" y1="54" x2="394" y2="38" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrow)" />
            <line x1="344" y1="74" x2="394" y2="74" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrow)" />
            <line x1="344" y1="94" x2="394" y2="112" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrow)" />

            {/* Box 3: Redis */}
            <rect x="398" y="8" width="210" height="40" rx="6" fill="#FFFFFF" stroke="#CBD5E1" />
            <text x="503" y="26" textAnchor="middle" fill="#0F172A" fontSize="12" fontWeight="600" fontFamily="Manrope, sans-serif">Redis 7.4 Async Cache</text>
            <text x="503" y="40" textAnchor="middle" fill="#64748B" fontSize="10" fontFamily="JetBrains Mono, monospace">Singleflight Lock · Rate Limit</text>

            {/* Box 4: ML Engine */}
            <rect x="398" y="54" width="210" height="40" rx="6" fill="#FFFFFF" stroke="#CBD5E1" />
            <text x="503" y="72" textAnchor="middle" fill="#0F172A" fontSize="12" fontWeight="600" fontFamily="Manrope, sans-serif">PyTorch Batch Worker</text>
            <text x="503" y="86" textAnchor="middle" fill="#64748B" fontSize="10" fontFamily="JetBrains Mono, monospace">ConvNeXt + OpenCLIP ViT-B/32</text>

            {/* Box 5: Postgres */}
            <rect x="398" y="100" width="210" height="40" rx="6" fill="#FFFFFF" stroke="#CBD5E1" />
            <text x="503" y="118" textAnchor="middle" fill="#0F172A" fontSize="12" fontWeight="600" fontFamily="Manrope, sans-serif">PostgreSQL 17 + pgvector</text>
            <text x="503" y="132" textAnchor="middle" fill="#64748B" fontSize="10" fontFamily="JetBrains Mono, monospace">SQLAlchemy 2.0 · HNSW Cosine</text>

            <line x1="608" y1="74" x2="652" y2="74" stroke="#64748B" strokeWidth="1.5" markerEnd="url(#arrow)" />

            {/* Box 6: Observability */}
            <rect x="656" y="34" width="216" height="80" rx="6" fill="#F8FAFC" stroke="#CBD5E1" />
            <text x="764" y="64" textAnchor="middle" fill="#0F172A" fontSize="13" fontWeight="600" fontFamily="Manrope, sans-serif">Observability & Ops</text>
            <text x="764" y="84" textAnchor="middle" fill="#475569" fontSize="11" fontFamily="JetBrains Mono, monospace">structlog JSON · /metrics</text>
            <text x="764" y="100" textAnchor="middle" fill="#64748B" fontSize="10" fontFamily="JetBrains Mono, monospace">Alembic · Docker · pytest</text>
          </svg>
        </div>
      </section>

      {error && (
        <div className="px-4 py-3 text-sm bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] rounded-md">
          {error}
        </div>
      )}

      {/* Split source code browser */}
      <section className="grid grid-cols-1 lg:grid-cols-12 bg-white border border-[#E2E5EB] rounded-lg overflow-hidden min-h-[520px]">
        <aside className="lg:col-span-4 xl:col-span-3 border-b lg:border-b-0 lg:border-r border-[#E2E5EB] bg-[#F8FAFC] max-h-[560px] overflow-y-auto">
          <div className="px-4 py-3 border-b border-[#E2E5EB] text-xs font-semibold text-[#0F172A]">
            backend/ ({files.length} files)
          </div>
          {loadingList ? (
            <div className="p-4 flex items-center gap-2 text-xs text-[#64748B]">
              <Loader2 className="w-4 h-4 animate-spin" />
              <span>Loading files...</span>
            </div>
          ) : (
            <nav className="py-1.5">
              {files.map((file) => {
                const active = selectedPath === file.path;
                return (
                  <button
                    key={file.path}
                    type="button"
                    onClick={() => setSelectedPath(file.path)}
                    className={`w-full px-4 py-2 text-left flex items-center gap-2 text-xs font-mono transition-colors ${
                      active
                        ? 'bg-[#EFF6FF] text-[#1D4ED8] font-medium'
                        : 'text-[#334155] hover:bg-[#F1F5F9]'
                    }`}
                  >
                    <FileCode className="w-3.5 h-3.5 shrink-0 opacity-70" />
                    <span className="truncate">{file.path}</span>
                  </button>
                );
              })}
            </nav>
          )}
        </aside>

        <div className="lg:col-span-8 xl:col-span-9 flex flex-col min-w-0">
          <div className="px-4 py-3 border-b border-[#E2E5EB] flex items-center justify-between gap-3 bg-white">
            <span className="text-xs font-mono text-[#0F172A] truncate">
              {selectedPath ? `backend/${selectedPath}` : 'Select a file'}
            </span>
            <button
              type="button"
              disabled={!content}
              onClick={() => void handleCopy()}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium rounded border border-[#E2E5EB] text-[#334155] hover:bg-[#F8FAFC] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              {copied ? (
                <Check className="w-3.5 h-3.5 text-[#15803D]" />
              ) : (
                <Copy className="w-3.5 h-3.5" />
              )}
              <span>{copied ? 'Copied' : 'Copy'}</span>
            </button>
          </div>

          <div className="flex-1 bg-[#0F172A] text-[#E2E8F0] overflow-auto max-h-[520px] p-4">
            {loadingFile ? (
              <div className="flex items-center gap-2 text-xs font-mono text-[#94A3B8]">
                <Loader2 className="w-4 h-4 animate-spin" />
                <span>Reading file...</span>
              </div>
            ) : (
              <pre className="text-xs font-mono leading-relaxed whitespace-pre">
                <code>{content}</code>
              </pre>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
