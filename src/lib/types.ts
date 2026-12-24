export interface Prediction {
  label: string;
  confidence: number;
}

export interface ClassificationResult {
  imageHash: string;
  cacheKey: string;
  cacheHit: boolean;
  coalesced: boolean;
  latencyMs: number;
  modelName: string;
  topLabel: string;
  topConfidence: number;
  predictions: Prediction[];
  summary: string;
}

export interface EmbeddingResult {
  imageHash: string;
  cacheKey: string;
  cacheHit: boolean;
  coalesced: boolean;
  latencyMs: number;
  modelName: string;
  dimensions: number;
  norm: number;
  preview: number[];
  compactVector: number[];
}

export interface InferenceRecord {
  id: string;
  ownerId: string;
  title: string;
  imageHash: string;
  sourceKind: 'upload' | 'sample';
  samplePath: string;
  modelName: string;
  embeddingModel: string;
  topLabel: string;
  topConfidence: number;
  predictions: Prediction[];
  embeddingDimensions: number;
  embeddingNorm: number;
  embeddingPreview: number[];
  summary: string;
  cacheHit: boolean;
  latencyMs: number;
  createdAtMs: number;
}

export interface VectorEntry {
  id: string;
  ownerId: string;
  label: string;
  category: string;
  imageHash: string;
  samplePath: string;
  dimensions: number;
  vector: number[];
  notes: string;
  createdAtMs: number;
}

export interface SimilarityMatch {
  id: string;
  label: string;
  category: string;
  imageHash: string;
  samplePath: string;
  cosineSimilarity: number;
  cosineDistance: number;
}

export interface CacheEntryMeta {
  key: string;
  namespace: 'classify' | 'embed';
  model: string;
  imageHash: string;
  label: string;
  byteSize: number;
  hits: number;
  createdAt: number;
  expiresAt: number;
  lastAccessedAt: number;
  ttlRemainingSeconds: number;
}

export interface CacheStats {
  hits: number;
  misses: number;
  coalesced: number;
  evictions: number;
  hitRate: number;
  entryCount: number;
  maxEntries: number;
  memoryBytes: number;
  ttlSeconds: number;
  entries: CacheEntryMeta[];
}

export interface BackendFileSummary {
  path: string;
  sizeBytes: number;
}

export interface SampleAsset {
  id: string;
  title: string;
  category: string;
  path: string;
}

export const SAMPLE_ASSETS: SampleAsset[] = [
  {
    id: 'brutalist',
    title: 'Concrete Pavilion',
    category: 'Architecture',
    path: '/src/assets/images/sample_architecture_brutalist_1798145229157.jpg',
  },
  {
    id: 'espresso',
    title: 'Stoneware Espresso',
    category: 'Product',
    path: '/src/assets/images/sample_espresso_ceramic_1798145231222.jpg',
  },
  {
    id: 'fern',
    title: 'Sword Fern Fronds',
    category: 'Botanical',
    path: '/src/assets/images/sample_botanical_fern_1798145229900.jpg',
  },
  {
    id: 'watch',
    title: 'Steel Chronograph',
    category: 'Horology',
    path: '/src/assets/images/sample_mechanical_watch_1798145230277.jpg',
  },
];
