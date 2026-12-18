// Typed calls to the LyriX REST API. Every error the server sends is
// {"detail": "<a sentence for the user>"}; ApiError carries that sentence.

import type { Health, Song, SongCreated } from "./types";

export const NETWORK_ERROR = "We couldn't reach LyriX. Please check that the server is running and try again.";
export const GENERIC_ERROR = "Something went wrong. Please try again.";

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
    response = await fetch(path, { ...init, headers: { Accept: "application/json", ...init?.headers } });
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
  return `/api/songs/${encodeURIComponent(songId)}/instrumental`;
}

export function getHealth(signal?: AbortSignal): Promise<Health> {
  return request<Health>("/api/health", { signal });
}
