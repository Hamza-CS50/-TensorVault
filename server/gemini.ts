import { GoogleGenAI } from '@google/genai';

const CLASSIFICATION_MODEL = 'gemini-helium';
const EMBEDDING_MODEL = 'gemini-embedding-2';

let cachedClient: GoogleGenAI | null = null;

export function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in server environment secrets.');
  }
  if (!cachedClient) {
    cachedClient = new GoogleGenAI({
      apiKey,
      httpOptions: { headers: { 'User-Agent': 'aistudio-build' } },
    });
  }
  return cachedClient;
}

export interface Prediction {
  label: string;
  confidence: number;
}

export interface ClassificationPayload {
  modelName: string;
  topLabel: string;
  topConfidence: number;
  predictions: Prediction[];
  summary: string;
}

export interface EmbeddingPayload {
  modelName: string;
  dimensions: number;
  norm: number;
  vector: number[];
  preview: number[];
  compactVector: number[];
}

export function l2Normalize(values: number[]): { normalized: number[]; norm: number } {
  let sumSq = 0;
  for (const v of values) sumSq += v * v;
  const norm = Math.sqrt(sumSq);
  if (norm === 0) return { normalized: values.map(() => 0), norm: 0 };
  return {
    normalized: values.map((v) => v / norm),
    norm,
  };
}

export function compactProjection(values: number[], targetDims = 128): number[] {
  if (values.length <= targetDims) {
    const { normalized } = l2Normalize(values);
    return normalized.map((v) => Number(v.toFixed(5)));
  }
  const bucketSize = values.length / targetDims;
  const out: number[] = new Array(targetDims);
  for (let i = 0; i < targetDims; i++) {
    const start = Math.floor(i * bucketSize);
    const end = Math.min(values.length, Math.floor((i + 1) * bucketSize));
    let sum = 0;
    let count = 0;
    for (let j = start; j < end; j++) {
      sum += values[j] ?? 0;
      count += 1;
    }
    out[i] = count > 0 ? sum / count : 0;
  }
  const { normalized } = l2Normalize(out);
  return normalized.map((v) => Number(v.toFixed(5)));
}

export function cosineSimilarity(a: number[], b: number[]): number {
  const len = Math.min(a.length, b.length);
  if (len === 0) return 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let i = 0; i < len; i++) {
    const av = a[i] ?? 0;
    const bv = b[i] ?? 0;
    dot += av * bv;
    normA += av * av;
    normB += bv * bv;
  }
  const denom = Math.sqrt(normA) * Math.sqrt(normB);
  if (denom === 0) return 0;
  return dot / denom;
}

export async function classifyImageWithGemini(
  base64Data: string,
  mimeType: string
): Promise<ClassificationPayload> {
  const ai = getGeminiClient();

  const interaction = await ai.interactions.create({
    model: CLASSIFICATION_MODEL,
    system_instruction:
      'You are an image classification model. Return strictly the top 5 concise object/scene labels ordered from highest to lowest probability (probabilities summing close to 1.0) and a crisp one-sentence factual visual summary.',
    input: [
      {
        type: 'image',
        mime_type: mimeType,
        data: base64Data,
      },
      {
        type: 'text',
        text: 'Classify this image and output top 5 labels with calibrated confidence scores between 0 and 1 plus a brief visual summary.',
      },
    ],
    store: false,
    response_format: {
      type: 'text',
      mime_type: 'application/json',
      schema: {
        type: 'object',
        properties: {
          predictions: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                label: { type: 'string' },
                confidence: { type: 'number' },
              },
              required: ['label', 'confidence'],
            },
          },
          summary: { type: 'string' },
        },
        required: ['predictions', 'summary'],
      },
    },
  });

  const text = interaction.output_text?.trim();
  if (!text) {
    throw new Error('Classification model returned an empty response.');
  }

  const parsed = JSON.parse(text) as {
    predictions?: Array<{ label?: unknown; confidence?: unknown }>;
    summary?: unknown;
  };

  const rawList = Array.isArray(parsed.predictions) ? parsed.predictions : [];
  const cleaned: Prediction[] = rawList
    .slice(0, 5)
    .map((item) => ({
      label: String(item.label ?? 'unknown').trim().slice(0, 80) || 'unknown',
      confidence: Math.max(0, Math.min(1, Number(item.confidence) || 0)),
    }))
    .sort((a, b) => b.confidence - a.confidence);

  if (cleaned.length === 0) {
    throw new Error('Classification response contained no valid predictions.');
  }

  return {
    modelName: CLASSIFICATION_MODEL,
    topLabel: cleaned[0].label,
    topConfidence: Number(cleaned[0].confidence.toFixed(4)),
    predictions: cleaned.map((p) => ({
      label: p.label,
      confidence: Number(p.confidence.toFixed(4)),
    })),
    summary: String(parsed.summary ?? '').trim().slice(0, 400),
  };
}

export async function embedImageWithGemini(
  base64Data: string,
  mimeType: string
): Promise<EmbeddingPayload> {
  const ai = getGeminiClient();
  const result = await ai.models.embedContent({
    model: EMBEDDING_MODEL,
    contents: [
      {
        inlineData: {
          data: base64Data,
          mimeType,
        },
      },
    ],
  });

  const rawValues = result.embeddings?.[0]?.values;
  if (!rawValues || rawValues.length === 0) {
    throw new Error('Embedding model returned an empty vector.');
  }

  const { normalized, norm } = l2Normalize(rawValues);
  return {
    modelName: EMBEDDING_MODEL,
    dimensions: normalized.length,
    norm: Number(norm.toFixed(6)),
    vector: normalized,
    preview: normalized.slice(0, 16).map((v) => Number(v.toFixed(5))),
    compactVector: compactProjection(normalized, 128),
  };
}

export async function embedTextWithGemini(text: string): Promise<EmbeddingPayload> {
  const ai = getGeminiClient();
  const result = await ai.models.embedContent({
    model: EMBEDDING_MODEL,
    contents: [text],
  });

  const rawValues = result.embeddings?.[0]?.values;
  if (!rawValues || rawValues.length === 0) {
    throw new Error('Text embedding model returned an empty vector.');
  }

  const { normalized, norm } = l2Normalize(rawValues);
  return {
    modelName: EMBEDDING_MODEL,
    dimensions: normalized.length,
    norm: Number(norm.toFixed(6)),
    vector: normalized,
    preview: normalized.slice(0, 16).map((v) => Number(v.toFixed(5))),
    compactVector: compactProjection(normalized, 128),
  };
}
