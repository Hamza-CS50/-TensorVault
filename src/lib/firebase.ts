import { initializeApp } from 'firebase/app';
import {
  GoogleAuthProvider,
  getAuth,
  signInWithPopup,
  signOut,
  type User,
} from 'firebase/auth';
import {
  collection,
  deleteDoc,
  doc,
  getDocFromServer,
  getDocs,
  getFirestore,
  limit,
  orderBy,
  query,
  serverTimestamp,
  setDoc,
  where,
  type Timestamp,
} from 'firebase/firestore';
import firebaseConfig from '../../firebase-applet-config.json';
import type { InferenceRecord, VectorEntry } from './types';

const app = initializeApp(firebaseConfig);
export const db = getFirestore(app, firebaseConfig.firestoreDatabaseId);
export const auth = getAuth(app);
const googleProvider = new GoogleAuthProvider();

export enum OperationType {
  CREATE = 'create',
  UPDATE = 'update',
  DELETE = 'delete',
  LIST = 'list',
  GET = 'get',
  WRITE = 'write',
}

interface FirestoreErrorInfo {
  error: string;
  operationType: OperationType;
  path: string | null;
  authInfo: {
    userId?: string | null;
    email?: string | null;
    emailVerified?: boolean | null;
    isAnonymous?: boolean | null;
    tenantId?: string | null;
    providerInfo?: {
      providerId?: string | null;
      email?: string | null;
    }[];
  };
}

export function handleFirestoreError(
  error: unknown,
  operationType: OperationType,
  path: string | null
): never {
  const errInfo: FirestoreErrorInfo = {
    error: error instanceof Error ? error.message : String(error),
    authInfo: {
      userId: auth.currentUser?.uid,
      email: auth.currentUser?.email,
      emailVerified: auth.currentUser?.emailVerified,
      isAnonymous: auth.currentUser?.isAnonymous,
      tenantId: auth.currentUser?.tenantId,
      providerInfo:
        auth.currentUser?.providerData?.map((provider) => ({
          providerId: provider.providerId,
          email: provider.email,
        })) || [],
    },
    operationType,
    path,
  };
  console.error('Firestore Error:', JSON.stringify(errInfo));
  throw new Error(JSON.stringify(errInfo));
}

async function testConnection(): Promise<void> {
  try {
    await getDocFromServer(doc(db, 'test', 'connection'));
  } catch (error) {
    if (error instanceof Error && error.message.includes('the client is offline')) {
      console.error('Please check your Firebase configuration.');
    }
  }
}

void testConnection();

export async function signInWithGoogle(): Promise<User> {
  const result = await signInWithPopup(auth, googleProvider);
  const user = result.user;
  if (user.emailVerified) {
    const profilePath = `users/${user.uid}/profile/info`;
    const ref = doc(db, profilePath);
    try {
      const snap = await getDocFromServer(ref);
      const displayName = (user.displayName || user.email || 'Operator').slice(0, 100);
      if (snap.exists()) {
        await setDoc(
          ref,
          {
            displayName,
            updatedAt: serverTimestamp(),
          },
          { merge: true }
        );
      } else {
        await setDoc(ref, {
          ownerId: user.uid,
          displayName,
          createdAt: serverTimestamp(),
          updatedAt: serverTimestamp(),
        });
      }
    } catch (error) {
      console.warn('Profile sync skipped:', error instanceof Error ? error.message : error);
    }
  }
  return user;
}

export async function signOutUser(): Promise<void> {
  await signOut(auth);
}

function safeSamplePath(samplePath: string): string {
  return /^\/src\/assets\/images\/[a-zA-Z0-9_-]+\.(jpg|png|webp)$/.test(samplePath)
    ? samplePath
    : '';
}

function toMillis(val: unknown): number {
  if (val && typeof val === 'object' && 'toMillis' in val && typeof (val as Timestamp).toMillis === 'function') {
    return (val as Timestamp).toMillis();
  }
  return Date.now();
}

export async function saveInferenceRecord(
  userId: string,
  record: Omit<InferenceRecord, 'id' | 'ownerId' | 'createdAtMs'>
): Promise<InferenceRecord> {
  const id = `inf_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
  const path = `users/${userId}/inferences/${id}`;
  const cleanPredictions = record.predictions.slice(0, 5).map((p) => ({
    label: p.label.slice(0, 80) || 'unknown',
    confidence: Math.max(0, Math.min(1, Number(p.confidence) || 0)),
  }));
  const payload = {
    ownerId: userId,
    title: record.title.slice(0, 120) || 'Untitled Image',
    imageHash: record.imageHash,
    sourceKind: record.sourceKind,
    samplePath: safeSamplePath(record.samplePath),
    modelName: record.modelName.slice(0, 64),
    embeddingModel: record.embeddingModel.slice(0, 64),
    topLabel: record.topLabel.slice(0, 80),
    topConfidence: Math.max(0, Math.min(1, Number(record.topConfidence) || 0)),
    predictions: cleanPredictions,
    embeddingDimensions: Math.max(1, Math.min(8192, record.embeddingDimensions)),
    embeddingNorm: Math.max(0, Math.min(100, Number(record.embeddingNorm) || 0)),
    embeddingPreview: record.embeddingPreview.slice(0, 16),
    summary: record.summary.slice(0, 400),
    cacheHit: Boolean(record.cacheHit),
    latencyMs: Math.max(0, Math.min(120000, Number(record.latencyMs) || 0)),
    createdAt: serverTimestamp(),
    updatedAt: serverTimestamp(),
  };

  try {
    await setDoc(doc(db, path), payload);
    return {
      ...record,
      id,
      ownerId: userId,
      predictions: cleanPredictions,
      samplePath: payload.samplePath,
      createdAtMs: Date.now(),
    };
  } catch (error) {
    handleFirestoreError(error, OperationType.CREATE, path);
  }
}

export async function listInferenceRecords(userId: string): Promise<InferenceRecord[]> {
  const colPath = `users/${userId}/inferences`;
  try {
    const q = query(
      collection(db, colPath),
      where('ownerId', '==', userId),
      orderBy('createdAt', 'desc'),
      limit(50)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        ownerId: String(data.ownerId ?? userId),
        title: String(data.title ?? 'Untitled'),
        imageHash: String(data.imageHash ?? ''),
        sourceKind: data.sourceKind === 'sample' ? 'sample' : 'upload',
        samplePath: String(data.samplePath ?? ''),
        modelName: String(data.modelName ?? ''),
        embeddingModel: String(data.embeddingModel ?? ''),
        topLabel: String(data.topLabel ?? ''),
        topConfidence: Number(data.topConfidence ?? 0),
        predictions: Array.isArray(data.predictions) ? data.predictions : [],
        embeddingDimensions: Number(data.embeddingDimensions ?? 0),
        embeddingNorm: Number(data.embeddingNorm ?? 0),
        embeddingPreview: Array.isArray(data.embeddingPreview) ? data.embeddingPreview : [],
        summary: String(data.summary ?? ''),
        cacheHit: Boolean(data.cacheHit),
        latencyMs: Number(data.latencyMs ?? 0),
        createdAtMs: toMillis(data.createdAt),
      };
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, colPath);
  }
}

export async function deleteInferenceRecord(userId: string, recordId: string): Promise<void> {
  const path = `users/${userId}/inferences/${recordId}`;
  try {
    await deleteDoc(doc(db, path));
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, path);
  }
}

export async function saveVectorEntry(
  userId: string,
  entry: Omit<VectorEntry, 'id' | 'ownerId' | 'createdAtMs'>
): Promise<VectorEntry> {
  const id = `vec_${entry.imageHash.slice(0, 16)}`;
  const path = `users/${userId}/vectors/${id}`;
  const cleanVector = entry.vector.slice(0, 128).map((v) => Number(v.toFixed(5)));
  const payload = {
    ownerId: userId,
    label: entry.label.slice(0, 100) || 'Indexed Image',
    category: entry.category.slice(0, 60) || 'General',
    imageHash: entry.imageHash,
    samplePath: safeSamplePath(entry.samplePath),
    dimensions: Math.max(1, Math.min(8192, entry.dimensions)),
    vector: cleanVector,
    notes: entry.notes.slice(0, 300),
    createdAt: serverTimestamp(),
  };

  try {
    await setDoc(doc(db, path), payload);
    return {
      ...entry,
      id,
      ownerId: userId,
      samplePath: payload.samplePath,
      vector: cleanVector,
      createdAtMs: Date.now(),
    };
  } catch (error) {
    handleFirestoreError(error, OperationType.CREATE, path);
  }
}

export async function listVectorEntries(userId: string): Promise<VectorEntry[]> {
  const colPath = `users/${userId}/vectors`;
  try {
    const q = query(
      collection(db, colPath),
      where('ownerId', '==', userId),
      orderBy('createdAt', 'desc'),
      limit(100)
    );
    const snap = await getDocs(q);
    return snap.docs.map((d) => {
      const data = d.data();
      return {
        id: d.id,
        ownerId: String(data.ownerId ?? userId),
        label: String(data.label ?? 'Untitled'),
        category: String(data.category ?? 'General'),
        imageHash: String(data.imageHash ?? ''),
        samplePath: String(data.samplePath ?? ''),
        dimensions: Number(data.dimensions ?? 0),
        vector: Array.isArray(data.vector) ? data.vector.map(Number) : [],
        notes: String(data.notes ?? ''),
        createdAtMs: toMillis(data.createdAt),
      };
    });
  } catch (error) {
    handleFirestoreError(error, OperationType.LIST, colPath);
  }
}

export async function deleteVectorEntry(userId: string, vectorId: string): Promise<void> {
  const path = `users/${userId}/vectors/${vectorId}`;
  try {
    await deleteDoc(doc(db, path));
  } catch (error) {
    handleFirestoreError(error, OperationType.DELETE, path);
  }
}
