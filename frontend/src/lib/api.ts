/** Thin client for the FastAPI backend. Every call can fail (backend is optional); callers handle that. */
import { API_BASE } from '../config';
import type { PhrasePack } from '../types';

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

const TOKEN_KEY = 'sb_admin_token';
export const getAdminToken = (): string => sessionStorage.getItem(TOKEN_KEY) ?? '';
export const setAdminToken = (t: string): void => { t ? sessionStorage.setItem(TOKEN_KEY, t) : sessionStorage.removeItem(TOKEN_KEY); };

async function req<T>(path: string, init: RequestInit = {}): Promise<T> {
  const token = getAdminToken();
  const res = await fetch(API_BASE + path, {
    ...init,
    signal: AbortSignal.timeout(8000),
    headers: { 'Content-Type': 'application/json', ...(token ? { 'X-Admin-Token': token } : {}), ...(init.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { const j = await res.json(); detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail); } catch { /* not JSON */ }
    throw new ApiError(res.status, detail || `HTTP ${res.status}`);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}
const json = (method: string, body?: unknown): RequestInit => ({ method, body: body === undefined ? undefined : JSON.stringify(body) });

export interface SignSummary { gloss: string; frames: number; updatedAt?: string }
export interface CorrectionSummary {
  id: string; predicted: string | null; corrected: string; confidence: number; createdAt: string; hasFrames: boolean; promoted: boolean;
}
export interface SampleIn { label: string; frames: number[][]; signer?: string; session?: string; language?: string }

export const api = {
  health: () => req<{ status: string; adminProtected: boolean; aiSentences?: boolean; aiProvider?: string | null }>('/api/health'),
  /** Gloss words -> one English sentence (Gemini or Claude on the server). 503 when the server has no AI key. */
  /** Staff English -> sign gloss using only the given signs (Gemini or Claude on the server). 503 when the server has no AI key. */
  gloss: (text: string, motion: string[], card: string[]) =>
    req<{ tokens: { gloss: string; known: boolean }[]; source: 'ai'; provider?: string }>('/api/gloss', json('POST', { text, motion, card })),
  sentence: (glosses: string[]) => req<{ text: string; source: 'ai'; provider?: string }>('/api/sentence', json('POST', { glosses })),
  getPacks: () => req<PhrasePack[]>('/api/phrase-packs'),
  putPack: (p: PhrasePack) => req<PhrasePack>(`/api/phrase-packs/${p.id}`, json('PUT', p)),
  deletePack: (id: string) => req<void>(`/api/phrase-packs/${id}`, json('DELETE')),
  listSigns: () => req<SignSummary[]>('/api/signs'),
  getSign: (gloss: string) => req<{ gloss: string; frames: number[][] }>(`/api/signs/${gloss}`),
  putSign: (gloss: string, frames: number[][]) => req<unknown>(`/api/signs/${gloss}`, json('PUT', { frames })),
  deleteSign: (gloss: string) => req<void>(`/api/signs/${gloss}`, json('DELETE')),
  addSample: (s: SampleIn) => req<{ id: string }>('/api/dataset/samples', json('POST', s)),
  datasetSummary: () => req<{ total: number; labels: Record<string, number> }>('/api/dataset/summary'),
  postCorrection: (c: { predicted: string | null; corrected: string; confidence: number; frames?: number[][] }) =>
    req<{ id: string }>('/api/corrections', json('POST', { ...c, consent: true })),
  listCorrections: () => req<CorrectionSummary[]>('/api/corrections'),
  deleteCorrection: (id: string) => req<void>(`/api/corrections/${id}`, json('DELETE')),
  promoteCorrection: (id: string) => req<{ sampleId: string }>(`/api/corrections/${id}/promote`, json('POST')),
};

/** Load every sign animation into one gloss -> frames map. Fails soft: returns {} if the backend is down. */
export async function loadLibrary(): Promise<Record<string, number[][]>> {
  try {
    const list = await api.listSigns();
    const entries = await Promise.all(list.map(async (s) => [s.gloss, (await api.getSign(s.gloss)).frames] as const));
    return Object.fromEntries(entries);
  } catch {
    return {};
  }
}

/**
 * The sign motions shipped with the app: one real signer's recording per sign, chosen from the training
 * data. Works without the server. Signs saved on the server replace these.
 *
 * Only the list of signs (public/signs/index.json, a few KB) is loaded at start. Each built-in sign is
 * in the returned library as an EMPTY frame list, meaning "has motion, not downloaded yet"; call
 * withFrames before playing to download the ones needed (public/signs/motion/<GLOSS>.json).
 */
export async function loadBuiltInLibrary(): Promise<Record<string, number[][]>> {
  try {
    const res = await fetch(`${import.meta.env.BASE_URL}signs/index.json`);
    if (!res.ok) return {};
    const data = (await res.json()) as { signs?: string[] };
    return Object.fromEntries((data.signs ?? []).map((g) => [g, [] as number[][]]));
  } catch {
    return {};
  }
}

const motionCache = new Map<string, Promise<number[][] | null>>();

/** Download one built-in sign's motion (cached; null if it cannot be loaded). */
export function builtInMotion(gloss: string): Promise<number[][] | null> {
  let p = motionCache.get(gloss);
  if (!p) {
    p = fetch(`${import.meta.env.BASE_URL}signs/motion/${encodeURIComponent(gloss)}.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then((d: { frames?: number[][] } | null) => d?.frames ?? null)
      .catch(() => null);
    p.then((f) => { if (!f) motionCache.delete(gloss); });   // try again next time
    motionCache.set(gloss, p);
  }
  return p;
}

/** A copy of `library` in which every needed built-in sign that is not downloaded yet has its frames. */
export async function withFrames(library: Record<string, number[][]>, glosses: string[]): Promise<Record<string, number[][]>> {
  const need = [...new Set(glosses)].filter((g) => library[g]?.length === 0);
  if (need.length === 0) return library;
  const loaded = await Promise.all(need.map(async (g) => [g, await builtInMotion(g)] as const));
  const out = { ...library };
  for (const [g, f] of loaded) if (f) out[g] = f;
  return out;
}
