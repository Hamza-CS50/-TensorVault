import { useRef, useState } from 'react';
import {
  Check,
  Copy,
  Database,
  Image as ImageIcon,
  Loader2,
  Play,
  RotateCw,
  Upload,
} from 'lucide-react';
import {
  SAMPLE_ASSETS,
  type ClassificationResult,
  type EmbeddingResult,
  type SampleAsset,
} from '../lib/types';

interface WorkbenchViewProps {
  selectedSample: SampleAsset | null;
  uploadedPreview: string | null;
  uploadedName: string;
  classification: ClassificationResult | null;
  embedding: EmbeddingResult | null;
  isRunning: boolean;
  error: string | null;
  isSignedIn: boolean;
  onSelectSample: (sample: SampleAsset) => void;
  onUploadFile: (file: File) => void;
  onRunInference: () => void;
  onIndexVector: () => Promise<void>;
  isIndexed: boolean;
}

function EmbeddingHeatmap({ values }: { values: number[] }) {
  if (values.length === 0) return null;
  const maxAbs = Math.max(...values.map((v) => Math.abs(v)), 0.0001);
  return (
    <div
      className="grid grid-cols-16 gap-0.5 rounded bg-[#F1F4F9] p-1"
      aria-label="Normalized embedding dimension preview"
    >
      {values.slice(0, 64).map((val, idx) => {
        const norm = val / maxAbs;
        const intensity = Math.min(1, Math.abs(norm));
        const color =
          norm >= 0
            ? `rgba(29, 78, 216, ${(0.14 + intensity * 0.86).toFixed(2)})`
            : `rgba(15, 23, 42, ${(0.12 + intensity * 0.7).toFixed(2)})`;
        return (
          <div
            key={idx}
            className="h-4 rounded-[2px]"
            style={{ backgroundColor: color }}
            title={`dim[${idx}] = ${val.toFixed(5)}`}
          />
        );
      })}
    </div>
  );
}

export function WorkbenchView({
  selectedSample,
  uploadedPreview,
  uploadedName,
  classification,
  embedding,
  isRunning,
  error,
  isSignedIn,
  onSelectSample,
  onUploadFile,
  onRunInference,
  onIndexVector,
  isIndexed,
}: WorkbenchViewProps) {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [dragging, setDragging] = useState(false);
  const [copiedHash, setCopiedHash] = useState(false);
  const [indexing, setIndexing] = useState(false);

  const previewUrl = uploadedPreview || selectedSample?.path || '';
  const activeTitle = uploadedPreview ? uploadedName : selectedSample?.title || 'Select an image';

  const handleDrop = (event: React.DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) onUploadFile(file);
  };

  const handleCopyHash = async () => {
    const hash = classification?.imageHash || embedding?.imageHash;
    if (!hash) return;
    await navigator.clipboard.writeText(hash);
    setCopiedHash(true);
    setTimeout(() => setCopiedHash(false), 1800);
  };

  const handleIndexClick = async () => {
    setIndexing(true);
    try {
      await onIndexVector();
    } finally {
      setIndexing(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#0F172A]">
            Classify and embed images
          </h1>
          <p className="mt-1 text-sm text-[#475569] max-w-2xl leading-relaxed">
            Run pretrained image classification and normalized vector extraction backed by a
            content-addressed SHA-256 cache. Re-run the same image to verify cache hits.
          </p>
        </div>
        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            disabled={isRunning || !previewUrl}
            onClick={onRunInference}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-md bg-[#1D4ED8] text-white hover:bg-[#1E40AF] disabled:opacity-50 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0"
          >
            {isRunning ? (
              <Loader2 className="w-4 h-4 animate-spin" />
            ) : classification ? (
              <RotateCw className="w-4 h-4" />
            ) : (
              <Play className="w-4 h-4" />
            )}
            <span>
              {isRunning
                ? 'Running inference...'
                : classification
                  ? 'Re-run inference'
                  : 'Run inference'}
            </span>
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="px-4 py-3 text-sm bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] rounded-md"
        >
          {error}
        </div>
      )}

      {/* Main 2-column split */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left: Input image & sample picker */}
        <section className="xl:col-span-5 bg-white border border-[#E2E5EB] rounded-lg p-5 space-y-5">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-semibold text-[#0F172A]">Input image</h2>
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              className="inline-flex items-center gap-1.5 text-xs font-medium text-[#1D4ED8] hover:text-[#1E40AF] whitespace-nowrap shrink-0"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>Browse file</span>
            </button>
            <input
              ref={fileInputRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="sr-only"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) onUploadFile(file);
                e.target.value = '';
              }}
            />
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragging(true);
            }}
            onDragLeave={() => setDragging(false)}
            onDrop={handleDrop}
            className={`relative aspect-[4/3] w-full overflow-hidden rounded-md border border-dashed transition-colors ${
              dragging ? 'border-[#1D4ED8] bg-[#EFF6FF]' : 'border-[#CBD5E1] bg-[#F1F4F9]'
            }`}
          >
            {previewUrl ? (
              <img
                src={previewUrl}
                alt={activeTitle}
                referrerPolicy="no-referrer"
                className="h-full w-full object-cover"
              />
            ) : (
              <div className="h-full w-full flex flex-col items-center justify-center p-6 text-center">
                <ImageIcon className="w-8 h-8 text-[#94A3B8]" />
                <p className="mt-2 text-sm font-medium text-[#334155]">Drop JPEG, PNG, or WebP</p>
                <p className="mt-1 text-xs text-[#64748B]">Up to 10 MB, validated server-side</p>
              </div>
            )}
          </div>

          <div className="flex items-center justify-between text-xs text-[#64748B]">
            <span className="font-medium text-[#0F172A] truncate">{activeTitle}</span>
            <span className="whitespace-nowrap shrink-0">
              {uploadedPreview ? 'Local upload' : selectedSample?.category || 'No source'}
            </span>
          </div>

          <div className="pt-4 border-t border-[#E2E5EB]">
            <p className="text-xs font-medium text-[#475569] mb-3">Sample images</p>
            <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-2 gap-2.5">
              {SAMPLE_ASSETS.map((sample) => {
                const active = !uploadedPreview && selectedSample?.id === sample.id;
                return (
                  <button
                    key={sample.id}
                    type="button"
                    onClick={() => onSelectSample(sample)}
                    className={`group text-left rounded-md overflow-hidden border transition-colors ${
                      active
                        ? 'border-[#1D4ED8] ring-1 ring-[#1D4ED8]'
                        : 'border-[#E2E5EB] hover:border-[#94A3B8]'
                    }`}
                  >
                    <div className="aspect-[4/3] w-full bg-[#F1F4F9] overflow-hidden">
                      <img
                        src={sample.path}
                        alt={sample.title}
                        referrerPolicy="no-referrer"
                        className="h-full w-full object-cover group-hover:scale-[1.03] transition-transform duration-200"
                      />
                    </div>
                    <div className="px-2.5 py-2 bg-white">
                      <div className="text-xs font-medium text-[#0F172A] truncate">
                        {sample.title}
                      </div>
                      <div className="text-[11px] text-[#64748B] truncate">{sample.category}</div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* Right: Results */}
        <section className="xl:col-span-7 bg-white border border-[#E2E5EB] rounded-lg divide-y divide-[#E2E5EB]">
          {/* Telemetry strip */}
          <div className="px-5 py-4 flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[#475569]">
              <span className="font-medium text-[#0F172A]">Classification output</span>
              {classification && (
                <>
                  <span aria-hidden="true">·</span>
                  <span
                    className={`font-mono font-semibold ${
                      classification.cacheHit ? 'text-[#15803D]' : 'text-[#B45309]'
                    }`}
                  >
                    {classification.cacheHit
                      ? classification.coalesced
                        ? 'CACHE HIT (COALESCED)'
                        : 'CACHE HIT'
                      : 'CACHE MISS'}
                  </span>
                  <span aria-hidden="true">·</span>
                  <span className="font-mono tabular-nums text-[#0F172A]">
                    {classification.latencyMs.toFixed(1)} ms
                  </span>
                </>
              )}
            </div>

            {(classification || embedding) && (
              <button
                type="button"
                onClick={handleCopyHash}
                className="inline-flex items-center gap-1.5 text-xs font-mono text-[#475569] hover:text-[#0F172A] whitespace-nowrap shrink-0"
                title="Copy SHA-256 content hash"
              >
                {copiedHash ? (
                  <Check className="w-3.5 h-3.5 text-[#15803D]" />
                ) : (
                  <Copy className="w-3.5 h-3.5" />
                )}
                <span>
                  {(classification?.imageHash || embedding?.imageHash || '').slice(0, 12)}
                </span>
              </button>
            )}
          </div>

          {/* Classification predictions */}
          <div className="p-5">
            {isRunning && !classification ? (
              <div className="space-y-4 animate-pulse">
                {[1, 2, 3, 4, 5].map((n) => (
                  <div key={n} className="space-y-1.5">
                    <div className="flex justify-between">
                      <div className="h-3.5 w-36 bg-[#E2E5EB] rounded" />
                      <div className="h-3.5 w-12 bg-[#E2E5EB] rounded" />
                    </div>
                    <div className="h-2 w-full bg-[#F1F4F9] rounded" />
                  </div>
                ))}
              </div>
            ) : classification ? (
              <div className="space-y-5">
                <p className="text-sm text-[#334155] leading-relaxed">{classification.summary}</p>
                <div className="space-y-3.5">
                  {classification.predictions.map((pred, idx) => (
                    <div key={`${pred.label}-${idx}`} className="space-y-1.5">
                      <div className="flex items-baseline justify-between gap-4">
                        <span className="text-sm font-medium text-[#0F172A] capitalize">
                          {pred.label}
                        </span>
                        <span className="text-xs font-mono tabular-nums text-[#334155]">
                          {(pred.confidence * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="h-2 w-full bg-[#F1F4F9] rounded-sm overflow-hidden">
                        <div
                          className={`h-full rounded-sm transition-all duration-300 ${
                            idx === 0 ? 'bg-[#1D4ED8]' : 'bg-[#64748B]'
                          }`}
                          style={{ width: `${Math.max(2, pred.confidence * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
                <div className="pt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-[#64748B]">
                  <span className="font-mono">{classification.modelName}</span>
                  <span aria-hidden="true">·</span>
                  <span>Top-5 calibrated probabilities</span>
                </div>
              </div>
            ) : (
              <div className="py-10 text-center">
                <p className="text-sm font-medium text-[#0F172A]">Ready to run inference</p>
                <p className="mt-1 text-xs text-[#64748B]">
                  Select a sample or drop an image, then click Run inference to generate top-5
                  labels and a multimodal embedding vector.
                </p>
              </div>
            )}
          </div>

          {/* Vector embedding block */}
          <div className="p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="text-sm font-semibold text-[#0F172A]">Vector embedding</h3>
                {embedding && (
                  <p className="mt-0.5 text-xs text-[#64748B] font-mono tabular-nums">
                    {embedding.modelName} · {embedding.dimensions} dims · L2 norm{' '}
                    {embedding.norm.toFixed(4)} ·{' '}
                    <span
                      className={embedding.cacheHit ? 'text-[#15803D]' : 'text-[#B45309]'}
                    >
                      {embedding.cacheHit ? 'HIT' : 'MISS'}
                    </span>
                  </p>
                )}
              </div>

              {embedding && (
                <button
                  type="button"
                  disabled={indexing || isIndexed}
                  onClick={handleIndexClick}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-md border border-[#E2E5EB] text-[#0F172A] hover:bg-[#F8FAFC] disabled:opacity-60 transition-colors whitespace-nowrap shrink-0"
                >
                  {indexing ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin" />
                  ) : isIndexed ? (
                    <Check className="w-3.5 h-3.5 text-[#15803D]" />
                  ) : (
                    <Database className="w-3.5 h-3.5" />
                  )}
                  <span>
                    {isIndexed
                      ? 'Indexed for search'
                      : isSignedIn
                        ? 'Save to vector index'
                        : 'Add to session index'}
                  </span>
                </button>
              )}
            </div>

            {embedding ? (
              <div className="space-y-3">
                <EmbeddingHeatmap values={embedding.compactVector} />
                <div className="flex flex-wrap gap-x-3 gap-y-1 text-[11px] font-mono tabular-nums text-[#475569] bg-[#F8FAFC] border border-[#E2E5EB] rounded-md px-3 py-2">
                  <span>[</span>
                  {embedding.preview.slice(0, 8).map((v, i) => (
                    <span key={i}>{v.toFixed(4)},</span>
                  ))}
                  <span className="text-[#94A3B8]">
                    ... {embedding.dimensions - 8} more dims ]
                  </span>
                </div>
              </div>
            ) : (
              <p className="text-xs text-[#64748B]">
                Normalized vector coordinates appear here after inference completes.
              </p>
            )}
          </div>
        </section>
      </div>
    </div>
  );
}
