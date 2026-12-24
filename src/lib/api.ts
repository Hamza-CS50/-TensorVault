import type {
  BackendFileSummary,
  CacheStats,
  ClassificationResult,
  EmbeddingResult,
  SimilarityMatch,
  VectorEntry,
} from './types';

async function readJson<T>(res: Response): Promise<T> {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const msg =
      typeof data?.error === 'string'
        ? data.error
        : `Request failed with status ${res.status}`;
    throw new Error(msg);
  }
  return data as T;
}

export async function classifyImageApi(params: {
  imageBase64?: string;
  samplePath?: string;
  title?: string;
}): Promise<ClassificationResult> {
  const res = await fetch('/api/v1/classify', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  return readJson<ClassificationResult>(res);
}

export async function embedImageApi(params: {
  imageBase64?: string;
  samplePath?: string;
  title?: string;
}): Promise<EmbeddingResult> {
  const res = await fetch('/api/v1/embed', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  return readJson<EmbeddingResult>(res);
}

export async function searchSimilarApi(params: {
  queryText?: string;
  samplePath?: string;
  imageBase64?: string;
  topK?: number;
  candidates: VectorEntry[];
}): Promise<{ queryMode: 'text' | 'image'; latencyMs: number; matches: SimilarityMatch[] }> {
  const res = await fetch('/api/v1/search/similar', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      queryText: params.queryText,
      samplePath: params.samplePath,
      imageBase64: params.imageBase64,
      topK: params.topK ?? 5,
      candidates: params.candidates.map((c) => ({
        id: c.id,
        label: c.label,
        category: c.category,
        imageHash: c.imageHash,
        samplePath: c.samplePath,
        vector: c.vector,
      })),
    }),
  });
  return readJson(res);
}

export async function fetchCacheStatsApi(): Promise<CacheStats> {
  const res = await fetch('/api/v1/cache/stats');
  return readJson<CacheStats>(res);
}

export async function invalidateCacheApi(
  namespace?: 'classify' | 'embed'
): Promise<{ deleted: number; namespace: string }> {
  const res = await fetch('/api/v1/cache/invalidate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(namespace ? { namespace } : {}),
  });
  return readJson(res);
}

export async function fetchBackendFilesApi(): Promise<{
  root: string;
  files: BackendFileSummary[];
}> {
  const res = await fetch('/api/v1/backend/files');
  return readJson(res);
}

export async function fetchBackendFileContentApi(filePath: string): Promise<{
  path: string;
  sizeBytes: number;
  content: string;
}> {
  const res = await fetch(`/api/v1/backend/file?path=${encodeURIComponent(filePath)}`);
  return readJson(res);
}
