// Typed calls to the LyriX REST API. Every error the server sends is
// {"detail": "<a sentence for the user>"}; ApiError carries that sentence.

import type { Health, Parody, ParodyCreated, ParodyRequest, Phrase, PhrasesResult, PlannedLine, SiteInfo, Song, SongCreated } from "./types";

export const NETWORK_ERROR = "We couldn't reach LyriX. Please check that the server is running and try again.";
export const GENERIC_ERROR = "Something went wrong. Please try again.";

/**
 * Where the API lives. Empty (the default) means the same origin, which is
 * how `npm run dev` works through the Vite proxy. A deployed frontend (e.g. on
 * Netlify) sets VITE_API_URL at build time to the GPU server's address.
 */
export const API_BASE = normaliseBase(import.meta.env.VITE_API_URL);

export function normaliseBase(value: string | undefined): string {
  return (value ?? "").trim().replace(/\/+$/, "");
}

/** Full URL for an API path such as "/api/songs". */
export function apiUrl(path: string, base: string = API_BASE): string {
  return `${base}${path}`;
}

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

/** The sentence to show for any error thrown by this module (or anything else). */
export function userMessage(error: unknown): string {
  return error instanceof ApiError ? error.message : GENERIC_ERROR;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(apiUrl(path), { ...init, headers: { Accept: "application/json", ...init?.headers } });
  } catch (error) {
    if ((error as { name?: unknown } | null)?.name === "AbortError") throw error;
    console.error(`LyriX API ${path} unreachable`, error);
    throw new ApiError(0, NETWORK_ERROR);
  }
  if (!response.ok) throw new ApiError(response.status, await errorDetail(response));
  return (await response.json()) as T;
}

async function errorDetail(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (body && typeof body === "object" && "detail" in body && typeof body.detail === "string") {
      return body.detail;
    }
  } catch {
    // not JSON (e.g. a proxy error page)
  }
  console.error(`LyriX API ${response.url} failed with ${response.status}`);
  return response.status === 413 ? "That file is too big." : GENERIC_ERROR;
}

export type SongSource = { kind: "upload"; file: File } | { kind: "youtube"; url: string };

export function createSong(source: SongSource, signal?: AbortSignal): Promise<SongCreated> {
  const form = new FormData();
  if (source.kind === "upload") form.append("file", source.file, source.file.name);
  else form.append("youtube_url", source.url.trim());
  return request<SongCreated>("/api/songs", { method: "POST", body: form, signal });
}

export function getSong(songId: string, signal?: AbortSignal): Promise<Song> {
  return request<Song>(`/api/songs/${encodeURIComponent(songId)}`, { signal });
}

export function instrumentalUrl(songId: string): string {
  return apiUrl(`/api/songs/${encodeURIComponent(songId)}/instrumental`);
}

/** The original singer without the music. */
export function vocalsUrl(songId: string): string {
  return apiUrl(`/api/songs/${encodeURIComponent(songId)}/vocals`);
}

const phrasesPath = (songId: string) => `/api/songs/${encodeURIComponent(songId)}/phrases`;

export function savePhrases(songId: string, phrases: readonly Phrase[]): Promise<PhrasesResult> {
  return request<PhrasesResult>(phrasesPath(songId), {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ phrases: phrases.map(({ start, end }) => ({ start, end })) }),
  });
}

/** Brings back the phrases LyriX detected. */
export function resetPhrases(songId: string): Promise<PhrasesResult> {
  return request<PhrasesResult>(phrasesPath(songId), { method: "DELETE" });
}

/** Where the server would sing each lyric line, in the order they were typed. */
export async function planLyrics(songId: string, lyrics: string, signal?: AbortSignal): Promise<PlannedLine[]> {
  const plan = await request<{ lines: PlannedLine[] }>(`/api/songs/${encodeURIComponent(songId)}/plan`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lyrics }),
    signal,
  });
  return plan.lines;
}

export function createParody(songId: string, body: ParodyRequest, signal?: AbortSignal): Promise<ParodyCreated> {
  return request<ParodyCreated>(`/api/songs/${encodeURIComponent(songId)}/parodies`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
    signal,
  });
}

export function getParody(parodyId: string, signal?: AbortSignal): Promise<Parody> {
  return request<Parody>(`/api/parodies/${encodeURIComponent(parodyId)}`, { signal });
}

export function parodyDownloadUrl(parodyId: string): string {
  return apiUrl(`/api/parodies/${encodeURIComponent(parodyId)}/download`);
}

export function getSite(signal?: AbortSignal): Promise<SiteInfo> {
  return request<SiteInfo>("/api/site", { signal });
}

export function getHealth(signal?: AbortSignal): Promise<Health> {
  return request<Health>("/api/health", { signal });
}
