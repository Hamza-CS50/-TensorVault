import { useState } from 'react';
import { Loader2, RefreshCw, Trash2, Zap } from 'lucide-react';
import { classifyImageApi } from '../lib/api';
import { SAMPLE_ASSETS, type CacheStats } from '../lib/types';

interface CacheLabViewProps {
  stats: CacheStats | null;
  onRefresh: () => Promise<void>;
  onInvalidate: (namespace?: 'classify' | 'embed') => Promise<void>;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function CacheLabView({ stats, onRefresh, onInvalidate }: CacheLabViewProps) {
  const [testingStampede, setTestingStampede] = useState(false);
  const [stampedeResult, setStampedeResult] = useState<{
    total: number;
    hits: number;
    misses: number;
    coalesced: number;
    elapsedMs: number;
  } | null>(null);
  const [flushing, setFlushing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runSingleflightTest = async () => {
    setTestingStampede(true);
    setError(null);
    setStampedeResult(null);
    try {
      await onInvalidate('classify');
      const target = SAMPLE_ASSETS[0];
      const started = performance.now();
      const results = await Promise.all(
        Array.from({ length: 5 }, () =>
          classifyImageApi({ samplePath: target.path, title: target.title })
        )
      );
      const elapsedMs = Number((performance.now() - started).toFixed(1));
      setStampedeResult({
        total: results.length,
        hits: results.filter((r) => r.cacheHit).length,
        misses: results.filter((r) => !r.cacheHit).length,
        coalesced: results.filter((r) => r.coalesced).length,
        elapsedMs,
      });
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Singleflight test failed.');
    } finally {
      setTestingStampede(false);
    }
  };

  const handleFlush = async (ns?: 'classify' | 'embed') => {
    setFlushing(true);
    setError(null);
    try {
      await onInvalidate(ns);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Cache flush failed.');
    } finally {
      setFlushing(false);
    }
  };

  const hitPct = stats ? (stats.hitRate * 100).toFixed(1) : '0.0';

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#0F172A]">Cache lab</h1>
          <p className="mt-1 text-sm text-[#475569] max-w-2xl leading-relaxed">
            Inspect the live SHA-256 content-addressed cache implementing singleflight request
            coalescing, LRU eviction, and TTL expiry matching the Redis backend module.
          </p>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => void onRefresh()}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-sm font-medium rounded-md border border-[#E2E5EB] bg-white text-[#0F172A] hover:bg-[#F8FAFC] transition-colors whitespace-nowrap shrink-0"
          >
            <RefreshCw className="w-4 h-4" />
            <span>Refresh</span>
          </button>
          <button
            type="button"
            disabled={flushing}
            onClick={() => void handleFlush()}
            className="inline-flex items-center gap-1.5 px-3 py-2 text-sm font-medium rounded-md border border-[#E2E5EB] bg-white text-[#DC2626] hover:bg-[#FEF2F2] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
          >
            <Trash2 className="w-4 h-4" />
            <span>Flush all</span>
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

      {/* Metrics row */}
      <div className="grid grid-cols-2 lg:grid-cols-4 bg-white border border-[#E2E5EB] rounded-lg divide-y lg:divide-y-0 lg:divide-x divide-[#E2E5EB]">
        <div className="p-5">
          <div className="text-xs text-[#64748B]">Hit rate</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-[#0F172A]">
            {hitPct}%
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-[#64748B]">
            {stats?.hits ?? 0} hits · {stats?.misses ?? 0} misses
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs text-[#64748B]">Coalesced requests</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-[#0F172A]">
            {stats?.coalesced ?? 0}
          </div>
          <div className="mt-1 text-xs text-[#64748B]">Prevented duplicate compute</div>
        </div>
        <div className="p-5">
          <div className="text-xs text-[#64748B]">Active keys</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-[#0F172A]">
            {stats?.entryCount ?? 0}
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-[#64748B]">
            Max {stats?.maxEntries ?? 256} LRU slots
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs text-[#64748B]">Payload memory</div>
          <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-[#0F172A]">
            {formatBytes(stats?.memoryBytes ?? 0)}
          </div>
          <div className="mt-1 text-xs font-mono tabular-nums text-[#64748B]">
            TTL {stats?.ttlSeconds ?? 3600}s · {stats?.evictions ?? 0} evicted
          </div>
        </div>
      </div>

      {/* Singleflight stampede protection test */}
      <section className="bg-white border border-[#E2E5EB] rounded-lg p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <h2 className="text-sm font-semibold text-[#0F172A]">Singleflight stampede test</h2>
          <p className="text-xs text-[#475569] max-w-xl leading-relaxed">
            Flushes the classification cache and dispatches 5 concurrent requests for the same
            image. Only 1 request invokes the model; the other 4 coalesce onto the in-flight
            promise.
          </p>
          {stampedeResult && (
            <p className="pt-1 text-xs font-mono tabular-nums text-[#15803D]">
              Sent {stampedeResult.total} concurrent requests · {stampedeResult.misses} model
              call · {stampedeResult.coalesced} coalesced hits · {stampedeResult.elapsedMs} ms
              total
            </p>
          )}
        </div>

        <button
          type="button"
          disabled={testingStampede}
          onClick={() => void runSingleflightTest()}
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-md bg-[#1D4ED8] text-white hover:bg-[#1E40AF] disabled:opacity-50 transition-colors whitespace-nowrap shrink-0"
        >
          {testingStampede ? (
            <Loader2 className="w-4 h-4 animate-spin" />
          ) : (
            <Zap className="w-4 h-4" />
          )}
          <span>{testingStampede ? 'Testing...' : 'Run 5x concurrent test'}</span>
        </button>
      </section>

      {/* Active keys table */}
      <section className="bg-white border border-[#E2E5EB] rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[#E2E5EB] flex items-center justify-between gap-4">
          <h2 className="text-sm font-semibold text-[#0F172A]">Cached entries</h2>
          <div className="flex items-center gap-3 text-xs">
            <button
              type="button"
              disabled={flushing}
              onClick={() => void handleFlush('classify')}
              className="text-[#475569] hover:text-[#0F172A] whitespace-nowrap shrink-0"
            >
              Clear classify
            </button>
            <span className="text-[#CBD5E1]">·</span>
            <button
              type="button"
              disabled={flushing}
              onClick={() => void handleFlush('embed')}
              className="text-[#475569] hover:text-[#0F172A] whitespace-nowrap shrink-0"
            >
              Clear embed
            </button>
          </div>
        </div>

        {!stats || stats.entries.length === 0 ? (
          <div className="px-5 py-10 text-center text-xs text-[#64748B]">
            Cache is currently empty. Run an inference or the singleflight test to populate keys.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-[#E2E5EB] bg-[#F8FAFC] text-[12px] font-medium text-[#475569]">
                  <th className="py-2.5 px-5">Namespace</th>
                  <th className="py-2.5 px-4">Label</th>
                  <th className="py-2.5 px-4">SHA-256 prefix</th>
                  <th className="py-2.5 px-4 text-right">Hits</th>
                  <th className="py-2.5 px-4 text-right">Size</th>
                  <th className="py-2.5 px-5 text-right">TTL remaining</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E5EB] text-sm">
                {stats.entries.map((entry) => (
                  <tr key={entry.key} className="hover:bg-[#F8FAFC]">
                    <td className="py-2.5 px-5 font-mono text-xs text-[#0F172A]">
                      {entry.namespace}
                    </td>
                    <td className="py-2.5 px-4 text-[#334155] capitalize truncate max-w-[180px]">
                      {entry.label}
                    </td>
                    <td className="py-2.5 px-4 font-mono text-xs text-[#64748B]">
                      {entry.imageHash.slice(0, 14)}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-[#0F172A]">
                      {entry.hits}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-[#475569]">
                      {formatBytes(entry.byteSize)}
                    </td>
                    <td className="py-2.5 px-5 text-right font-mono tabular-nums text-[#475569]">
                      {entry.ttlRemainingSeconds}s
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
