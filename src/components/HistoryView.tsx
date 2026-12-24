import { useMemo, useState } from 'react';
import { LogIn, Search, Trash2 } from 'lucide-react';
import type { InferenceRecord } from '../lib/types';

interface HistoryViewProps {
  records: InferenceRecord[];
  isSignedIn: boolean;
  onSignIn: () => void;
  onDelete: (id: string) => void;
}

export function HistoryView({ records, isSignedIn, onSignIn, onDelete }: HistoryViewProps) {
  const [search, setSearch] = useState('');
  const [cacheFilter, setCacheFilter] = useState<'all' | 'hit' | 'miss'>('all');

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    return records.filter((rec) => {
      if (cacheFilter === 'hit' && !rec.cacheHit) return false;
      if (cacheFilter === 'miss' && rec.cacheHit) return false;
      if (!q) return true;
      return (
        rec.title.toLowerCase().includes(q) ||
        rec.topLabel.toLowerCase().includes(q) ||
        rec.imageHash.toLowerCase().includes(q)
      );
    });
  }, [records, search, cacheFilter]);

  return (
    <div className="space-y-6">
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight text-[#0F172A]">
            Inference history
          </h1>
          <p className="mt-1 text-sm text-[#475569] max-w-2xl leading-relaxed">
            {isSignedIn
              ? 'Records are saved privately to your account across sessions and devices.'
              : 'Showing records from this session. Sign in with Google to save records across sessions.'}
          </p>
        </div>

        {!isSignedIn && (
          <button
            type="button"
            onClick={onSignIn}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-md bg-[#1D4ED8] text-white hover:bg-[#1E40AF] transition-colors whitespace-nowrap shrink-0"
          >
            <LogIn className="w-4 h-4" />
            <span>Sign in to sync</span>
          </button>
        )}
      </div>

      <section className="bg-white border border-[#E2E5EB] rounded-lg overflow-hidden">
        <div className="px-5 py-3.5 border-b border-[#E2E5EB] flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="relative w-full sm:max-w-xs">
            <Search className="w-4 h-4 text-[#94A3B8] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Filter by label, title, or hash"
              className="w-full pl-9 pr-3 py-1.5 text-sm bg-[#F8FAFC] border border-[#E2E5EB] rounded-md text-[#0F172A] placeholder:text-[#94A3B8] focus:outline-none focus:ring-2 focus:ring-[#1D4ED8]/20 focus:border-[#1D4ED8]"
            />
          </div>

          <div className="inline-flex items-center p-1 bg-[#F1F4F9] rounded-md self-start sm:self-auto">
            {(['all', 'hit', 'miss'] as const).map((tab) => (
              <button
                key={tab}
                type="button"
                onClick={() => setCacheFilter(tab)}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  cacheFilter === tab
                    ? 'bg-white text-[#0F172A] shadow-sm'
                    : 'text-[#475569] hover:text-[#0F172A]'
                }`}
              >
                {tab === 'all' ? 'All runs' : tab === 'hit' ? 'Cache hits' : 'Cache misses'}
              </button>
            ))}
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="px-5 py-12 text-center">
            <p className="text-sm font-medium text-[#0F172A]">No matching records</p>
            <p className="mt-1 text-xs text-[#64748B]">
              Run an inference from the Classify & Embed view to record labels, hashes, and
              latencies.
            </p>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left border-collapse">
              <thead>
                <tr className="border-b border-[#E2E5EB] bg-[#F8FAFC] text-[12px] font-medium text-[#475569]">
                  <th className="py-2.5 px-5">Image</th>
                  <th className="py-2.5 px-4">Top label</th>
                  <th className="py-2.5 px-4 text-right">Confidence</th>
                  <th className="py-2.5 px-4">Cache</th>
                  <th className="py-2.5 px-4 text-right">Latency</th>
                  <th className="py-2.5 px-4">Hash</th>
                  <th className="py-2.5 px-5 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E5EB] text-sm">
                {filtered.map((rec) => (
                  <tr key={rec.id} className="hover:bg-[#F8FAFC]">
                    <td className="py-2.5 px-5 font-medium text-[#0F172A] max-w-[200px] truncate">
                      {rec.title}
                    </td>
                    <td className="py-2.5 px-4 text-[#334155] capitalize max-w-[200px] truncate">
                      {rec.topLabel}
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-[#0F172A]">
                      {(rec.topConfidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-4 font-mono text-xs font-semibold">
                      <span className={rec.cacheHit ? 'text-[#15803D]' : 'text-[#B45309]'}>
                        {rec.cacheHit ? 'HIT' : 'MISS'}
                      </span>
                    </td>
                    <td className="py-2.5 px-4 text-right font-mono tabular-nums text-[#334155]">
                      {rec.latencyMs.toFixed(1)} ms
                    </td>
                    <td className="py-2.5 px-4 font-mono text-xs text-[#64748B]">
                      {rec.imageHash.slice(0, 10)}
                    </td>
                    <td className="py-2.5 px-5 text-right">
                      <button
                        type="button"
                        onClick={() => onDelete(rec.id)}
                        aria-label={`Delete ${rec.title}`}
                        className="p-1.5 text-[#94A3B8] hover:text-[#DC2626] rounded transition-colors"
                      >
                        <Trash2 className="w-4 h-4" />
                      </button>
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
