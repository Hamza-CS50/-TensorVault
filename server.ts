import 'dotenv/config';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import express, { type NextFunction, type Request, type Response } from 'express';
import JSZip from 'jszip';
import { createServer as createViteServer } from 'vite';
import { z } from 'zod';
import { SingleflightCache } from './server/cache.ts';
import {
  classifyImageWithGemini,
  cosineSimilarity,
  embedImageWithGemini,
  embedTextWithGemini,
} from './server/gemini.ts';

const PORT = 3000;
const WORKSPACE_ROOT = path.resolve(process.cwd());
const BACKEND_DIR = path.resolve(WORKSPACE_ROOT, 'backend');
const SAMPLES_DIR = path.resolve(WORKSPACE_ROOT, 'src', 'assets', 'images');
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

const cache = new SingleflightCache(
  Number(process.env.CACHE_MAX_ENTRIES) || 256,
  Number(process.env.CACHE_TTL_SECONDS) || 3600
);

function detectImageMime(buffer: Buffer): 'image/jpeg' | 'image/png' | 'image/webp' | null {
  if (buffer.length >= 3 && buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff) {
    return 'image/jpeg';
  }
  if (
    buffer.length >= 8 &&
    buffer[0] === 0x89 &&
    buffer[1] === 0x50 &&
    buffer[2] === 0x4e &&
    buffer[3] === 0x47
  ) {
    return 'image/png';
  }
  if (
    buffer.length >= 12 &&
    buffer.subarray(0, 4).toString('ascii') === 'RIFF' &&
    buffer.subarray(8, 12).toString('ascii') === 'WEBP'
  ) {
    return 'image/webp';
  }
  return null;
}

function decodeImageInput(params: {
  imageBase64?: string;
  samplePath?: string;
}): { buffer: Buffer; mimeType: 'image/jpeg' | 'image/png' | 'image/webp'; hash: string } {
  let buffer: Buffer;

  if (params.samplePath) {
    if (!/^\/src\/assets\/images\/[a-zA-Z0-9_-]+\.(jpg|png|webp)$/.test(params.samplePath)) {
      throw new Error('Invalid sample image path.');
    }
    const filename = path.basename(params.samplePath);
    const resolved = path.resolve(SAMPLES_DIR, filename);
    if (!resolved.startsWith(SAMPLES_DIR + path.sep) || !fs.existsSync(resolved)) {
      throw new Error('Sample image not found.');
    }
    buffer = fs.readFileSync(resolved);
  } else if (params.imageBase64) {
    const cleaned = params.imageBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '').trim();
    if (!cleaned) {
      throw new Error('Image payload is empty.');
    }
    buffer = Buffer.from(cleaned, 'base64');
  } else {
    throw new Error('Provide either an uploaded image or a sample image path.');
  }

  if (buffer.length === 0 || buffer.length > MAX_IMAGE_BYTES) {
    throw new Error('Image exceeds the 10 MB size limit.');
  }

  const mimeType = detectImageMime(buffer);
  if (!mimeType) {
    throw new Error('Unsupported image format. Upload JPEG, PNG, or WebP.');
  }

  const hash = crypto.createHash('sha256').update(buffer).digest('hex');
  return { buffer, mimeType, hash };
}

function collectBackendFiles(dir: string, prefix = ''): string[] {
  if (!fs.existsSync(dir)) return [];
  const out: string[] = [];
  const entries = fs.readdirSync(dir, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (entry.name.startsWith('__pycache__') || entry.name === '.venv') continue;
    const rel = prefix ? `${prefix}/${entry.name}` : entry.name;
    const abs = path.resolve(dir, entry.name);
    if (!abs.startsWith(BACKEND_DIR + path.sep)) continue;
    if (entry.isDirectory()) {
      out.push(...collectBackendFiles(abs, rel));
    } else if (entry.isFile()) {
      out.push(rel);
    }
  }
  return out;
}

const ImageRequestSchema = z.object({
  imageBase64: z.string().max(15_000_000).optional(),
  samplePath: z.string().max(200).optional(),
  title: z.string().max(120).optional(),
});

const SimilaritySearchSchema = z.object({
  queryText: z.string().min(1).max(400).optional(),
  samplePath: z.string().max(200).optional(),
  imageBase64: z.string().max(15_000_000).optional(),
  topK: z.number().int().min(1).max(20).default(5),
  candidates: z
    .array(
      z.object({
        id: z.string().max(128),
        label: z.string().max(120),
        category: z.string().max(80),
        imageHash: z.string().max(64),
        samplePath: z.string().max(200),
        vector: z.array(z.number().finite()).min(1).max(128),
      })
    )
    .max(200),
});

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '16mb' }));

  app.get('/api/v1/health/ready', (_req, res) => {
    res.json({
      status: process.env.GEMINI_API_KEY ? 'ready' : 'degraded',
      inferenceConfigured: Boolean(process.env.GEMINI_API_KEY),
      classifierModel: 'gemini-helium',
      embeddingModel: 'gemini-embedding-2',
      cache: cache.getStats(),
    });
  });

  app.post('/api/v1/classify', async (req, res, next) => {
    const started = performance.now();
    try {
      const body = ImageRequestSchema.parse(req.body);
      const { buffer, mimeType, hash } = decodeImageInput(body);
      const base64 = buffer.toString('base64');

      const { value, cacheHit, coalesced, key } = await cache.getOrCompute({
        namespace: 'classify',
        model: 'gemini-helium',
        imageHash: hash,
        labelHint: body.title,
        extractLabel: (v) => v.topLabel,
        compute: () => classifyImageWithGemini(base64, mimeType),
      });

      const latencyMs = Number((performance.now() - started).toFixed(2));
      res.setHeader('X-Cache', cacheHit ? 'HIT' : 'MISS');
      res.setHeader('X-Image-Hash', hash);

      res.json({
        imageHash: hash,
        cacheKey: key,
        cacheHit,
        coalesced,
        latencyMs,
        ...value,
      });
    } catch (err) {
      next(err);
    }
  });

  app.post('/api/v1/embed', async (req, res, next) => {
    const started = performance.now();
    try {
      const body = ImageRequestSchema.parse(req.body);
      const { buffer, mimeType, hash } = decodeImageInput(body);
      const base64 = buffer.toString('base64');

      const { value, cacheHit, coalesced, key } = await cache.getOrCompute({
        namespace: 'embed',
        model: 'gemini-embedding-2',
        imageHash: hash,
        labelHint: body.title || 'embedding',
        compute: () => embedImageWithGemini(base64, mimeType),
      });

      const latencyMs = Number((performance.now() - started).toFixed(2));
      res.setHeader('X-Cache', cacheHit ? 'HIT' : 'MISS');
      res.setHeader('X-Image-Hash', hash);

      res.json({
        imageHash: hash,
        cacheKey: key,
        cacheHit,
        coalesced,
        latencyMs,
        modelName: value.modelName,
        dimensions: value.dimensions,
        norm: value.norm,
        preview: value.preview,
        compactVector: value.compactVector,
      });
    } catch (err) {
      next(err);
    }
  });

  app.post('/api/v1/search/similar', async (req, res, next) => {
    const started = performance.now();
    try {
      const body = SimilaritySearchSchema.parse(req.body);
      let queryCompact: number[];
      let queryMode: 'text' | 'image';

      if (body.queryText) {
        queryMode = 'text';
        const emb = await embedTextWithGemini(body.queryText);
        queryCompact = emb.compactVector;
      } else {
        queryMode = 'image';
        const { buffer, mimeType, hash } = decodeImageInput(body);
        const base64 = buffer.toString('base64');
        const { value } = await cache.getOrCompute({
          namespace: 'embed',
          model: 'gemini-embedding-2',
          imageHash: hash,
          compute: () => embedImageWithGemini(base64, mimeType),
        });
        queryCompact = value.compactVector;
      }

      const matches = body.candidates
        .map((candidate) => {
          const score = cosineSimilarity(queryCompact, candidate.vector);
          return {
            id: candidate.id,
            label: candidate.label,
            category: candidate.category,
            imageHash: candidate.imageHash,
            samplePath: candidate.samplePath,
            cosineSimilarity: Number(score.toFixed(4)),
            cosineDistance: Number((1 - score).toFixed(4)),
          };
        })
        .sort((a, b) => b.cosineSimilarity - a.cosineSimilarity)
        .slice(0, body.topK);

      res.json({
        queryMode,
        latencyMs: Number((performance.now() - started).toFixed(2)),
        matches,
      });
    } catch (err) {
      next(err);
    }
  });

  app.get('/api/v1/cache/stats', (_req, res) => {
    res.json(cache.getStats());
  });

  app.post('/api/v1/cache/invalidate', (req, res) => {
    const schema = z.object({
      namespace: z.enum(['classify', 'embed']).optional(),
    });
    const parsed = schema.safeParse(req.body ?? {});
    const namespace = parsed.success ? parsed.data.namespace : undefined;
    const deleted = cache.invalidate(namespace);
    res.json({ deleted, namespace: namespace ?? 'all' });
  });

  app.get('/api/v1/backend/files', (_req, res) => {
    const files = collectBackendFiles(BACKEND_DIR).map((relPath) => {
      const abs = path.resolve(BACKEND_DIR, relPath);
      const stat = fs.statSync(abs);
      return { path: relPath, sizeBytes: stat.size };
    });
    res.json({ root: 'backend', files });
  });

  app.get('/api/v1/backend/file', (req, res) => {
    const rawPath = typeof req.query.path === 'string' ? req.query.path : '';
    if (!rawPath || rawPath.includes('\0')) {
      res.status(400).json({ error: 'Invalid file path.' });
      return;
    }
    const resolved = path.resolve(BACKEND_DIR, rawPath);
    if (!resolved.startsWith(BACKEND_DIR + path.sep) || !fs.existsSync(resolved)) {
      res.status(404).json({ error: 'File not found.' });
      return;
    }
    const stat = fs.statSync(resolved);
    if (!stat.isFile()) {
      res.status(400).json({ error: 'Requested path is not a file.' });
      return;
    }
    res.json({
      path: rawPath,
      sizeBytes: stat.size,
      content: fs.readFileSync(resolved, 'utf8'),
    });
  });

  app.get('/api/v1/backend/archive', async (_req, res, next) => {
    try {
      const zip = new JSZip();
      const files = collectBackendFiles(BACKEND_DIR);
      for (const relPath of files) {
        const abs = path.resolve(BACKEND_DIR, relPath);
        if (abs.startsWith(BACKEND_DIR + path.sep)) {
          zip.file(`tensorvault-fastapi-backend/${relPath}`, fs.readFileSync(abs));
        }
      }
      const buffer = await zip.generateAsync({ type: 'nodebuffer', compression: 'DEFLATE' });
      res.setHeader('Content-Type', 'application/zip');
      res.setHeader(
        'Content-Disposition',
        'attachment; filename="tensorvault-fastapi-backend.zip"'
      );
      res.send(buffer);
    } catch (err) {
      next(err);
    }
  });

  app.use((err: unknown, _req: Request, res: Response, _next: NextFunction) => {
    if (err instanceof z.ZodError) {
      res.status(400).json({ error: 'Invalid request payload.', details: err.issues });
      return;
    }
    const message = err instanceof Error ? err.message : 'Unexpected server error.';
    const status = message.includes('size limit')
      ? 413
      : message.includes('Unsupported image') || message.includes('Provide either')
        ? 415
        : message.includes('GEMINI_API_KEY')
          ? 503
          : 500;
    console.error('[api-error]', message);
    res.status(status).json({ error: message });
  });

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(WORKSPACE_ROOT, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`TensorVault running on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
