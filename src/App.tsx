import { useCallback, useEffect, useRef, useState } from 'react';
import { onAuthStateChanged, type User } from 'firebase/auth';
import {
  Code2,
  Database,
  History,
  Layers,
  LogIn,
  LogOut,
  Menu,
  Search,
  Upload,
  X,
} from 'lucide-react';
import { BackendExplorerView } from './components/BackendExplorerView';
import { CacheLabView } from './components/CacheLabView';
import { ErrorBoundary } from './components/ErrorBoundary';
import { HistoryView } from './components/HistoryView';
import { VectorSearchView } from './components/VectorSearchView';
import { WorkbenchView } from './components/WorkbenchView';
import {
  classifyImageApi,
  embedImageApi,
  fetchCacheStatsApi,
  invalidateCacheApi,
  searchSimilarApi,
} from './lib/api';
import {
  auth,
  deleteInferenceRecord,
  deleteVectorEntry,
  listInferenceRecords,
  listVectorEntries,
  saveInferenceRecord,
  saveVectorEntry,
  signInWithGoogle,
  signOutUser,
} from './lib/firebase';
import {
  SAMPLE_ASSETS,
  type CacheStats,
  type ClassificationResult,
  type EmbeddingResult,
  type InferenceRecord,
  type SampleAsset,
  type SimilarityMatch,
  type VectorEntry,
} from './lib/types';

type ActiveSection = 'workbench' | 'search' | 'history' | 'cache' | 'backend';

const NAV_ITEMS: Array<{ id: ActiveSection; label: string; icon: typeof Layers }> = [
  { id: 'workbench', label: 'Classify & Embed', icon: Layers },
  { id: 'search', label: 'Vector Search', icon: Search },
  { id: 'history', label: 'History', icon: History },
  { id: 'cache', label: 'Cache Lab', icon: Database },
  { id: 'backend', label: 'FastAPI Backend', icon: Code2 },
];

function readFileAsBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ''));
    reader.onerror = () => reject(new Error('Failed to read image file.'));
    reader.readAsDataURL(file);
  });
}

function TensorVaultWorkspace() {
  const [section, setSection] = useState<ActiveSection>('workbench');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  // Auth state
  const [user, setUser] = useState<User | null>(null);
  const [authReady, setAuthReady] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);

  // Workbench state
  const [selectedSample, setSelectedSample] = useState<SampleAsset | null>(SAMPLE_ASSETS[0]);
  const [uploadedBase64, setUploadedBase64] = useState<string | null>(null);
  const [uploadedName, setUploadedName] = useState('');
  const [classification, setClassification] = useState<ClassificationResult | null>(null);
  const [embedding, setEmbedding] = useState<EmbeddingResult | null>(null);
  const [isRunning, setIsRunning] = useState(false);
  const [workbenchError, setWorkbenchError] = useState<string | null>(null);

  // Persisted/session collections
  const [records, setRecords] = useState<InferenceRecord[]>([]);
  const [vectors, setVectors] = useState<VectorEntry[]>([]);

  // Vector search state
  const [matches, setMatches] = useState<SimilarityMatch[]>([]);
  const [queryMode, setQueryMode] = useState<'text' | 'image' | null>(null);
  const [searchLatencyMs, setSearchLatencyMs] = useState<number | null>(null);
  const [isSearching, setIsSearching] = useState(false);
  const [isIndexingSamples, setIsIndexingSamples] = useState(false);
  const [searchError, setSearchError] = useState<string | null>(null);

  // Cache stats
  const [cacheStats, setCacheStats] = useState<CacheStats | null>(null);

  const headerFileRef = useRef<HTMLInputElement>(null);

  const refreshCacheStats = useCallback(async () => {
    try {
      const next = await fetchCacheStatsApi();
      setCacheStats(next);
    } catch (err) {
      console.error('Failed to fetch cache stats:', err);
    }
  }, []);

  useEffect(() => {
    const unsubscribe = onAuthStateChanged(auth, (nextUser) => {
      setUser(nextUser);
      setAuthReady(true);
    });
    return unsubscribe;
  }, []);

  useEffect(() => {
    if (!authReady || !user) return;
    let active = true;
    Promise.all([listInferenceRecords(user.uid), listVectorEntries(user.uid)])
      .then(([loadedRecords, loadedVectors]) => {
        if (!active) return;
        setRecords(loadedRecords);
        setVectors(loadedVectors);
      })
      .catch((err) => {
        if (active) {
          setAuthError(err instanceof Error ? err.message : 'Unable to sync saved records.');
        }
      });
    return () => {
      active = false;
    };
  }, [authReady, user]);

  useEffect(() => {
    void refreshCacheStats();
  }, [refreshCacheStats]);

  const handleSignIn = async () => {
    setAuthError(null);
    try {
      await signInWithGoogle();
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Sign-in was canceled or failed.');
    }
  };

  const handleSignOut = async () => {
    setAuthError(null);
    try {
      await signOutUser();
      setRecords([]);
      setVectors([]);
      setMatches([]);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Sign-out failed.');
    }
  };

  const handleSelectSample = (sample: SampleAsset) => {
    setSelectedSample(sample);
    setUploadedBase64(null);
    setUploadedName('');
    setClassification(null);
    setEmbedding(null);
    setWorkbenchError(null);
  };

  const handleUploadFile = async (file: File) => {
    if (!['image/jpeg', 'image/png', 'image/webp'].includes(file.type)) {
      setWorkbenchError('Upload a JPEG, PNG, or WebP image.');
      return;
    }
    if (file.size > 10 * 1024 * 1024) {
      setWorkbenchError('Image must be 10 MB or smaller.');
      return;
    }
    try {
      const dataUrl = await readFileAsBase64(file);
      setUploadedBase64(dataUrl);
      setUploadedName(file.name);
      setSelectedSample(null);
      setClassification(null);
      setEmbedding(null);
      setWorkbenchError(null);
      setSection('workbench');
    } catch (err) {
      setWorkbenchError(err instanceof Error ? err.message : 'Could not read image.');
    }
  };

  const handleRunInference = async () => {
    const title = uploadedBase64 ? uploadedName || 'Uploaded Image' : selectedSample?.title || 'Sample';
    const requestPayload = uploadedBase64
      ? { imageBase64: uploadedBase64, title }
      : selectedSample
        ? { samplePath: selectedSample.path, title }
        : null;

    if (!requestPayload) return;

    setIsRunning(true);
    setWorkbenchError(null);

    try {
      const [clsRes, embRes] = await Promise.all([
        classifyImageApi(requestPayload),
        embedImageApi(requestPayload),
      ]);
      setClassification(clsRes);
      setEmbedding(embRes);
      await refreshCacheStats();

      const recordDraft: Omit<InferenceRecord, 'id' | 'ownerId' | 'createdAtMs'> = {
        title,
        imageHash: clsRes.imageHash,
        sourceKind: uploadedBase64 ? 'upload' : 'sample',
        samplePath: uploadedBase64 ? '' : selectedSample?.path || '',
        modelName: clsRes.modelName,
        embeddingModel: embRes.modelName,
        topLabel: clsRes.topLabel,
        topConfidence: clsRes.topConfidence,
        predictions: clsRes.predictions,
        embeddingDimensions: embRes.dimensions,
        embeddingNorm: embRes.norm,
        embeddingPreview: embRes.preview,
        summary: clsRes.summary,
        cacheHit: clsRes.cacheHit,
        latencyMs: clsRes.latencyMs,
      };

      if (user?.emailVerified) {
        const saved = await saveInferenceRecord(user.uid, recordDraft);
        setRecords((prev) => [saved, ...prev]);
      } else {
        setRecords((prev) => [
          {
            ...recordDraft,
            id: `local_${Date.now()}`,
            ownerId: 'session',
            createdAtMs: Date.now(),
          },
          ...prev,
        ]);
      }
    } catch (err) {
      setWorkbenchError(err instanceof Error ? err.message : 'Inference request failed.');
    } finally {
      setIsRunning(false);
    }
  };

  const handleIndexCurrentVector = async () => {
    if (!embedding) return;
    const label = uploadedBase64
      ? uploadedName || classification?.topLabel || 'Uploaded Image'
      : selectedSample?.title || classification?.topLabel || 'Indexed Image';
    const category = selectedSample?.category || classification?.topLabel || 'General';
    const draft: Omit<VectorEntry, 'id' | 'ownerId' | 'createdAtMs'> = {
      label,
      category,
      imageHash: embedding.imageHash,
      samplePath: uploadedBase64 ? '' : selectedSample?.path || '',
      dimensions: embedding.dimensions,
      vector: embedding.compactVector,
      notes: classification?.summary || '',
    };

    try {
      if (user?.emailVerified) {
        const saved = await saveVectorEntry(user.uid, draft);
        setVectors((prev) => [saved, ...prev.filter((v) => v.id !== saved.id)]);
      } else {
        const id = `vec_${embedding.imageHash.slice(0, 16)}`;
        setVectors((prev) => [
          { ...draft, id, ownerId: 'session', createdAtMs: Date.now() },
          ...prev.filter((v) => v.id !== id),
        ]);
      }
    } catch (err) {
      setWorkbenchError(err instanceof Error ? err.message : 'Could not save vector.');
    }
  };

  const handleIndexAllSamples = async () => {
    setIsIndexingSamples(true);
    setSearchError(null);
    try {
      const nextEntries: VectorEntry[] = [];
      for (const sample of SAMPLE_ASSETS) {
        const emb = await embedImageApi({ samplePath: sample.path, title: sample.title });
        const draft: Omit<VectorEntry, 'id' | 'ownerId' | 'createdAtMs'> = {
          label: sample.title,
          category: sample.category,
          imageHash: emb.imageHash,
          samplePath: sample.path,
          dimensions: emb.dimensions,
          vector: emb.compactVector,
          notes: `${sample.category} sample asset`,
        };
        if (user?.emailVerified) {
          const saved = await saveVectorEntry(user.uid, draft);
          nextEntries.push(saved);
        } else {
          nextEntries.push({
            ...draft,
            id: `vec_${emb.imageHash.slice(0, 16)}`,
            ownerId: 'session',
            createdAtMs: Date.now(),
          });
        }
      }
      setVectors((prev) => {
        const byId = new Map(prev.map((item) => [item.id, item]));
        for (const item of nextEntries) byId.set(item.id, item);
        return Array.from(byId.values());
      });
      await refreshCacheStats();
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : 'Failed to index sample images.');
    } finally {
      setIsIndexingSamples(false);
    }
  };

  const handleSearchText = async (queryText: string) => {
    setIsSearching(true);
    setSearchError(null);
    try {
      const res = await searchSimilarApi({ queryText, candidates: vectors, topK: 5 });
      setMatches(res.matches);
      setQueryMode(res.queryMode);
      setSearchLatencyMs(res.latencyMs);
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : 'Similarity search failed.');
    } finally {
      setIsSearching(false);
    }
  };

  const handleSearchSample = async (samplePath: string) => {
    setIsSearching(true);
    setSearchError(null);
    try {
      const res = await searchSimilarApi({ samplePath, candidates: vectors, topK: 5 });
      setMatches(res.matches);
      setQueryMode(res.queryMode);
      setSearchLatencyMs(res.latencyMs);
      await refreshCacheStats();
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : 'Image similarity search failed.');
    } finally {
      setIsSearching(false);
    }
  };

  const handleSearchFile = async (file: File) => {
    setIsSearching(true);
    setSearchError(null);
    try {
      const imageBase64 = await readFileAsBase64(file);
      const res = await searchSimilarApi({ imageBase64, candidates: vectors, topK: 5 });
      setMatches(res.matches);
      setQueryMode(res.queryMode);
      setSearchLatencyMs(res.latencyMs);
      await refreshCacheStats();
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : 'Image search failed.');
    } finally {
      setIsSearching(false);
    }
  };

  const handleDeleteRecord = async (id: string) => {
    try {
      if (user?.emailVerified && !id.startsWith('local_')) {
        await deleteInferenceRecord(user.uid, id);
      }
      setRecords((prev) => prev.filter((r) => r.id !== id));
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : 'Failed to delete record.');
    }
  };

  const handleDeleteVector = async (id: string) => {
    try {
      if (user?.emailVerified) {
        await deleteVectorEntry(user.uid, id);
      }
      setVectors((prev) => prev.filter((v) => v.id !== id));
      setMatches((prev) => prev.filter((m) => m.id !== id));
    } catch (err) {
      setSearchError(err instanceof Error ? err.message : 'Failed to remove vector.');
    }
  };

  const handleInvalidateCache = async (namespace?: 'classify' | 'embed') => {
    await invalidateCacheApi(namespace);
    await refreshCacheStats();
  };

  const activeNav = NAV_ITEMS.find((item) => item.id === section) || NAV_ITEMS[0];
  const currentHash = embedding?.imageHash || '';
  const isIndexed = Boolean(currentHash && vectors.some((v) => v.imageHash === currentHash));

  return (
    <div className="min-h-screen bg-[#F7F8FA] text-[#0F172A] flex">
      {/* Desktop sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-60 lg:shrink-0 bg-white border-r border-[#E2E5EB]">
        <div className="h-14 px-5 flex items-center border-b border-[#E2E5EB]">
          <span className="font-display text-base font-bold tracking-tight text-[#0F172A] whitespace-nowrap shrink-0">
            TensorVault
          </span>
        </div>

        <nav className="flex-1 p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = section === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  setSection(item.id);
                  if (item.id === 'cache') void refreshCacheStats();
                }}
                className={`w-full flex items-center gap-2.5 px-3 py-2 text-sm font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-[#EFF6FF] text-[#1D4ED8]'
                    : 'text-[#475569] hover:text-[#0F172A] hover:bg-[#F8FAFC]'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-3 border-t border-[#E2E5EB]">
          {user ? (
            <div className="px-3 py-2 space-y-2">
              <div className="text-xs font-medium text-[#0F172A] truncate">
                {user.displayName || user.email}
              </div>
              <button
                type="button"
                onClick={() => void handleSignOut()}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-[#475569] hover:text-[#0F172A]"
              >
                <LogOut className="w-3.5 h-3.5" />
                <span>Sign out</span>
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => void handleSignIn()}
              className="w-full flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium rounded-md border border-[#E2E5EB] text-[#0F172A] hover:bg-[#F8FAFC] transition-colors whitespace-nowrap shrink-0"
            >
              <LogIn className="w-3.5 h-3.5" />
              <span>Sign in with Google</span>
            </button>
          )}
        </div>
      </aside>

      {/* Mobile slide-over drawer */}
      {mobileMenuOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-[#0F172A]/40"
            onClick={() => setMobileMenuOpen(false)}
          />
          <aside className="relative w-64 max-w-[80vw] bg-white h-full flex flex-col border-r border-[#E2E5EB]">
            <div className="h-14 px-5 flex items-center justify-between border-b border-[#E2E5EB]">
              <span className="font-display text-base font-bold text-[#0F172A]">TensorVault</span>
              <button
                type="button"
                aria-label="Close navigation"
                onClick={() => setMobileMenuOpen(false)}
                className="p-1 text-[#475569]"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 p-3 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = section === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setSection(item.id);
                      setMobileMenuOpen(false);
                      if (item.id === 'cache') void refreshCacheStats();
                    }}
                    className={`w-full flex items-center gap-2.5 px-3 py-2.5 text-sm font-medium rounded-md ${
                      active ? 'bg-[#EFF6FF] text-[#1D4ED8]' : 'text-[#475569]'
                    }`}
                  >
                    <Icon className="w-4 h-4" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
            <div className="p-3 border-t border-[#E2E5EB]">
              {user ? (
                <button
                  type="button"
                  onClick={() => {
                    void handleSignOut();
                    setMobileMenuOpen(false);
                  }}
                  className="w-full flex items-center gap-2 px-3 py-2 text-xs font-medium text-[#475569]"
                >
                  <LogOut className="w-3.5 h-3.5" />
                  <span>Sign out ({user.displayName || user.email})</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => {
                    void handleSignIn();
                    setMobileMenuOpen(false);
                  }}
                  className="w-full flex items-center justify-center gap-2 px-3 py-2 text-xs font-medium rounded-md border border-[#E2E5EB]"
                >
                  <LogIn className="w-3.5 h-3.5" />
                  <span>Sign in with Google</span>
                </button>
              )}
            </div>
          </aside>
        </div>
      )}

      {/* Main workspace column */}
      <div className="flex-1 min-w-0 flex flex-col">
        {/* Strict 3-zone top bar */}
        <header className="h-14 bg-white border-b border-[#E2E5EB] px-4 sm:px-6 flex items-center justify-between gap-4 sticky top-0 z-20">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-1.5 text-[#475569] hover:text-[#0F172A] shrink-0"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0 truncate">
              <span className="text-[#64748B] whitespace-nowrap shrink-0">TensorVault</span>
              <span className="text-[#CBD5E1]" aria-hidden="true">
                /
              </span>
              <span className="font-medium text-[#0F172A] truncate">{activeNav.label}</span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={() => headerFileRef.current?.click()}
              className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium rounded-md bg-[#0F172A] text-white hover:bg-[#1E293B] transition-colors whitespace-nowrap shrink-0"
            >
              <Upload className="w-3.5 h-3.5" />
              <span>Upload image</span>
            </button>
            <input
              ref={headerFileRef}
              type="file"
              accept="image/jpeg,image/png,image/webp"
              className="sr-only"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleUploadFile(file);
                e.target.value = '';
              }}
            />
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 lg:p-8 max-w-[1320px] w-full mx-auto">
          {authError && (
            <div
              role="alert"
              className="mb-5 px-4 py-3 text-sm bg-[#FEF2F2] border border-[#FECACA] text-[#991B1B] rounded-md flex items-center justify-between gap-4"
            >
              <span>{authError}</span>
              <button
                type="button"
                onClick={() => setAuthError(null)}
                className="text-xs font-medium underline shrink-0"
              >
                Dismiss
              </button>
            </div>
          )}

          {section === 'workbench' && (
            <WorkbenchView
              selectedSample={selectedSample}
              uploadedPreview={uploadedBase64}
              uploadedName={uploadedName}
              classification={classification}
              embedding={embedding}
              isRunning={isRunning}
              error={workbenchError}
              isSignedIn={Boolean(user)}
              onSelectSample={handleSelectSample}
              onUploadFile={(f) => void handleUploadFile(f)}
              onRunInference={() => void handleRunInference()}
              onIndexVector={handleIndexCurrentVector}
              isIndexed={isIndexed}
            />
          )}

          {section === 'search' && (
            <VectorSearchView
              vectors={vectors}
              matches={matches}
              queryMode={queryMode}
              searchLatencyMs={searchLatencyMs}
              isSearching={isSearching}
              isIndexingSamples={isIndexingSamples}
              error={searchError}
              onSearchText={(q) => void handleSearchText(q)}
              onSearchSample={(p) => void handleSearchSample(p)}
              onSearchFile={(f) => void handleSearchFile(f)}
              onIndexAllSamples={() => void handleIndexAllSamples()}
              onDeleteVector={(id) => void handleDeleteVector(id)}
            />
          )}

          {section === 'history' && (
            <HistoryView
              records={records}
              isSignedIn={Boolean(user)}
              onSignIn={() => void handleSignIn()}
              onDelete={(id) => void handleDeleteRecord(id)}
            />
          )}

          {section === 'cache' && (
            <CacheLabView
              stats={cacheStats}
              onRefresh={refreshCacheStats}
              onInvalidate={handleInvalidateCache}
            />
          )}

          {section === 'backend' && <BackendExplorerView />}
        </main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <ErrorBoundary>
      <TensorVaultWorkspace />
    </ErrorBoundary>
  );
}
