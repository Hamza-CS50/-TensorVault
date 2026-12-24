/**
 * Content-addressed LRU + TTL cache with singleflight inflight request coalescing.
 * Mirrors the Redis cache-aside & distributed lock strategy in backend/app/cache/redis_client.py.
 */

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
}

interface StoredEntry<T> {
  value: T;
  meta: CacheEntryMeta;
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
  entries: Array<CacheEntryMeta & { ttlRemainingSeconds: number }>;
}

export class SingleflightCache {
  private readonly store = new Map<string, StoredEntry<unknown>>();
  private readonly inflight = new Map<string, Promise<unknown>>();
  private hits = 0;
  private misses = 0;
  private coalesced = 0;
  private evictions = 0;
  private readonly maxEntries: number;
  private readonly defaultTtlMs: number;

  constructor(maxEntries = 256, defaultTtlSeconds = 3600) {
    this.maxEntries = maxEntries;
    this.defaultTtlMs = defaultTtlSeconds * 1000;
  }

  buildKey(namespace: 'classify' | 'embed', model: string, imageHash: string): string {
    return `tv:v1:${namespace}:${model}:${imageHash}`;
  }

  private pruneExpired(): void {
    const now = Date.now();
    for (const [key, entry] of this.store.entries()) {
      if (entry.meta.expiresAt <= now) {
        this.store.delete(key);
        this.evictions += 1;
      }
    }
  }

  private enforceCapacity(): void {
    while (this.store.size >= this.maxEntries) {
      const oldestKey = this.store.keys().next().value;
      if (!oldestKey) break;
      this.store.delete(oldestKey);
      this.evictions += 1;
    }
  }

  async getOrCompute<T>(params: {
    namespace: 'classify' | 'embed';
    model: string;
    imageHash: string;
    labelHint?: string;
    extractLabel?: (val: T) => string;
    compute: () => Promise<T>;
  }): Promise<{ value: T; cacheHit: boolean; coalesced: boolean; key: string }> {
    this.pruneExpired();
    const key = this.buildKey(params.namespace, params.model, params.imageHash);
    const now = Date.now();

    const existing = this.store.get(key) as StoredEntry<T> | undefined;
    if (existing) {
      // Refresh LRU position by deleting and re-inserting
      this.store.delete(key);
      existing.meta.hits += 1;
      existing.meta.lastAccessedAt = now;
      this.store.set(key, existing);
      this.hits += 1;
      return { value: existing.value, cacheHit: true, coalesced: false, key };
    }

    const pending = this.inflight.get(key) as Promise<T> | undefined;
    if (pending) {
      const value = await pending;
      this.coalesced += 1;
      this.hits += 1;
      return { value, cacheHit: true, coalesced: true, key };
    }

    this.misses += 1;
    const work = params
      .compute()
      .then((value) => {
        this.enforceCapacity();
        const serialized = JSON.stringify(value);
        const label =
          params.extractLabel?.(value) || params.labelHint || params.imageHash.slice(0, 12);
        const entryNow = Date.now();
        this.store.set(key, {
          value,
          meta: {
            key,
            namespace: params.namespace,
            model: params.model,
            imageHash: params.imageHash,
            label,
            byteSize: Buffer.byteLength(serialized, 'utf8'),
            hits: 0,
            createdAt: entryNow,
            expiresAt: entryNow + this.defaultTtlMs,
            lastAccessedAt: entryNow,
          },
        });
        return value;
      })
      .finally(() => {
        this.inflight.delete(key);
      });

    this.inflight.set(key, work);
    const value = await work;
    return { value, cacheHit: false, coalesced: false, key };
  }

  invalidate(namespace?: 'classify' | 'embed'): number {
    if (!namespace) {
      const count = this.store.size;
      this.store.clear();
      return count;
    }
    let deleted = 0;
    const prefix = `tv:v1:${namespace}:`;
    for (const key of this.store.keys()) {
      if (key.startsWith(prefix)) {
        this.store.delete(key);
        deleted += 1;
      }
    }
    return deleted;
  }

  getStats(): CacheStats {
    this.pruneExpired();
    const now = Date.now();
    let memoryBytes = 0;
    const entries: Array<CacheEntryMeta & { ttlRemainingSeconds: number }> = [];

    for (const entry of this.store.values()) {
      memoryBytes += entry.meta.byteSize;
      entries.push({
        ...entry.meta,
        ttlRemainingSeconds: Math.max(0, Math.round((entry.meta.expiresAt - now) / 1000)),
      });
    }

    entries.sort((a, b) => b.lastAccessedAt - a.lastAccessedAt);
    const total = this.hits + this.misses;

    return {
      hits: this.hits,
      misses: this.misses,
      coalesced: this.coalesced,
      evictions: this.evictions,
      hitRate: total > 0 ? Number((this.hits / total).toFixed(4)) : 0,
      entryCount: this.store.size,
      maxEntries: this.maxEntries,
      memoryBytes,
      ttlSeconds: Math.round(this.defaultTtlMs / 1000),
      entries,
    };
  }
}
