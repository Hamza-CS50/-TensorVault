import { useRef, useState } from 'react';
import { Loader2, Search, Trash2, Upload } from 'lucide-react';
import {
  SAMPLE_ASSETS,
  type SimilarityMatch,
  type VectorEntry,
} from '../lib/types';

interface VectorSearchViewProps {
  vectors: VectorEntry[];
  matches: SimilarityMatch[];
  queryMode: 'text' | 'image' | null;
  searchLatencyMs: number | null;
  isSearching: boolean;
  isIndexingSamples: boolean;
  error: string | null;
  onSearchText: (query: string) => void;
  onSearchSample: (samplePath: string) => void;
  onSearchFile: (file: File) => void;
  onIndexAllSamples: () => void;
  onDeleteVector: (id: string) => void;
}

export function VectorSearchView({
  vectors,
  matches,
  queryMode,
  searchLatencyMs,
  isSearching,
  isIndexingSamples,
  error,
  onSearchText,
  onSearchSample,
  onSearchFile,
  onIndexAllSamples,
  onDeleteVector,
}: VectorSearchViewProps) {
  const [queryText, setQueryText] = useState('minimalist concrete building');
  const fileRef = useRef<HTMLInputElement>(null);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = queryText.trim();
    if (trimmed) onSearchText(trimmed);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#0F172A]">
            Vector similarity search
          </h1>
          <p className="mt-1 text-sm text-[#475569] max-w-2xl leading-relaxed">
            Query indexed multimodal embeddings using natural language or an image. Matches are
            ranked by exact cosine similarity, mirroring the FastAPI pgvector HNSW query.
          </p>
        </div>

        <button
          type="button"
          disabled={isIndexingSamples}
          onClick={onIndexAllSamples}
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-md border border-[#E2E5EB] bg-white text-[#0F172A] hover:bg-[#F8FAFC] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
        >
          {isIndexingSamples && <Loader2 className="w-4 h-4 animate-spin" />}
          <span>{isIndexingSamples ? 'Indexing samples...' : 'Index 4 sample images'}</span>
        </button>
      </div>

      {error && (
        <div
          role="alert"
          className="px-4 py-3 text-sm bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] rounded-md"
        >
          {error}
        </div>
      )}

      {/* Search controls */}
      <section className="bg-white border border-[#E2E5EB] rounded-lg p-5 space-y-4">
        <form onSubmit={handleSubmit} className="flex flex-col sm:flex-row gap-3">
          <div className="relative flex-1">
            <Search className="w-4 h-4 text-[#94A3B8] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={queryText}
              onChange={(e) => setQueryText(e.target.value)}
              placeholder="Describe a visual concept (e.g. hot ceramic coffee, green fern leaf)"
              className="w-full pl-9 pr-3 py-2 text-sm bg-[#F8FAFC] border border-[#E2E5EB] rounded-md text-[#0F172A] placeholder:text-[#94A3B8] focus:outline-none focus:ring-2 focus:ring-[#1D4ED8]/20 focus:border-[#1D4ED8]"
            />
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="submit"
              disabled={isSearching || vectors.length === 0 || !queryText.trim()}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-md bg-[#1D4ED8] text-white hover:bg-[#1E40AF] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              {isSearching && <Loader2 className="w-4 h-4 animate-spin" />}
              <span>Search text</span>
            </button>
            <button
              type="button"
              disabled={isSearching || vectors.length === 0}
              onClick={() => fileRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-3 py-2 text-sm font-medium rounded-md border border-[#E2E5EB] text-[#0F172A] hover:bg-[#F8FAFC] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              <Upload className="w-4 h-4" />
              <span>By image</span>
            </button>
            <input
              ref={fileRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="sr-only"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onSearchFile(file);
                e.target.value = '';
              }}
            />
          </div>
        </form>

        <div className="flex flex-wrap items-center gap-x-2 gap-y-2 text-xs text-[#64748B]">
          <span>Quick sample query:</span>
          {SAMPLE_ASSETS.map((s) => (
            <button
              key={s.id}
              type="button"
              disabled={isSearching || vectors.length === 0}
              onClick={() => onSearchSample(s.path)}
              className="px-2.5 py-1 rounded bg-[#F1F4F9] text-[#334155] hover:bg-[#E2E8F0] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
            >
              {s.title}
            </button>
          ))}
        </div>
      </section>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Ranked cosine similarity results */}
        <section className="xl:col-span-7 bg-white border border-[#E2E5EB] rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[#E2E5EB] flex items-center justify-between gap-4">
            <h2 className="text-sm font-semibold text-[#0F172A]">Ranked matches</h2>
            {searchLatencyMs !== null && queryMode && (
              <span className="text-xs font-mono tabular-nums text-[#64748B]">
                {queryMode} query · {searchLatencyMs.toFixed(1)} ms
              </span>
            )}
          </div>

          {matches.length > 0 ? (
            <div className="divide-y divide-[#E2E5EB]">
              {matches.map((match, idx) => {
                const pct = Math.max(0, Math.min(100, match.cosineSimilarity * 100));
                return (
                  <div key={match.id} className="px-5 py-4 flex items-center gap-4">
                    <span className="text-xs font-mono tabular-nums text-[#64748B] w-5 shrink-0">
                      {idx + 1}
                    </span>
                    <div className="w-16 h-12 rounded overflow-hidden bg-[#F1F4F9] shrink-0 border border-[#E2E5EB]">
                      {match.samplePath ? (
                        <img
                          src={match.samplePath}
                          alt={match.label}
                          referrerPolicy="no-referrer"
                          className="w-full h-full object-cover"
                        />
                      ) : (
                        <div className="w-full h-full flex items-center justify-center text-[10px] font-mono text-[#64748B]">
                          IMG
                        </div>
                      )}
                    </div>
                    <div className="flex-1 min-w-0 space-y-1.5">
                      <div className="flex items-baseline justify-between gap-3">
                        <div className="min-w-0 truncate">
                          <span className="text-sm font-medium text-[#0F172A]">{match.label}</span>
                          <span className="mx-1.5 text-[#CBD5E1]">·</span>
                          <span className="text-xs text-[#64748B]">{match.category}</span>
                        </div>
                        <span className="text-xs font-mono tabular-nums text-[#0F172A] shrink-0">
                          cos {match.cosineSimilarity.toFixed(4)}
                        </span>
                      </div>
                      <div className="h-1.5 w-full bg-[#F1F4F9] rounded-sm overflow-hidden">
                        <div
                          className={`h-full rounded-sm ${
                            idx === 0 ? 'bg-[#1D4ED8]' : 'bg-[#64748B]'
                          }`}
                          style={{ width: `${Math.max(3, pct)}%` }}
                        />
                      </div>
                      <div className="text-[11px] font-mono tabular-nums text-[#64748B]">
                        distance {match.cosineDistance.toFixed(4)} · hash{' '}
                        {match.imageHash.slice(0, 10)}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="px-5 py-12 text-center">
              <p className="text-sm font-medium text-[#0F172A]">
                {vectors.length === 0
                  ? 'Vector index is empty'
                  : 'Run a text or image query'}
              </p>
              <p className="mt-1 text-xs text-[#64748B] max-w-sm mx-auto">
                {vectors.length === 0
                  ? 'Click "Index 4 sample images" above or save an embedded image from the Classify & Embed view.'
                  : 'Enter a semantic description or click a sample image to compute exact cosine similarity scores.'}
              </p>
            </div>
          )}
        </section>

        {/* Indexed vector catalog */}
        <section className="xl:col-span-5 bg-white border border-[#E2E5EB] rounded-lg overflow-hidden">
          <div className="px-5 py-3.5 border-b border-[#E2E5EB] flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[#0F172A]">Indexed vectors</h2>
            <span className="text-xs font-mono tabular-nums text-[#64748B]">
              {vectors.length} items
            </span>
          </div>

          {vectors.length === 0 ? (
            <div className="px-5 py-10 text-center text-xs text-[#64748B]">
              No vectors indexed yet.
            </div>
          ) : (
            <div className="divide-y divide-[#E2E5EB] max-h-[440px] overflow-y-auto">
              {vectors.map((entry) => (
                <div
                  key={entry.id}
                  className="px-5 py-3 flex items-center justify-between gap-3 hover:bg-[#F8FAFC]"
                >
                  <div className="min-w-0">
                    <div className="text-sm font-medium text-[#0F172A] truncate">{entry.label}</div>
                    <div className="text-[11px] font-mono tabular-nums text-[#64748B]">
                      {entry.category} · {entry.dimensions}d · {entry.imageHash.slice(0, 8)}
                    </div>
                  </div>
                  <button
                    type="button"
                    onClick={() => onDeleteVector(entry.id)}
                    aria-label={`Remove ${entry.label}`}
                    className="p-1.5 text-[#94A3B8] hover:text-[#DC2626] rounded transition-colors shrink-0"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
