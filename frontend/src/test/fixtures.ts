import { vi } from "vitest";
import type { Parody, Song } from "../api/types";

export function makeSong(overrides: Partial<Song> = {}): Song {
  return {
    song_id: "abc123",
    status: "queued",
    stage: null,
    progress: 0,
    title: null,
    duration: null,
    phrase_count: null,
    phrases: [],
    phrases_edited: false,
    queue_position: 0,
    error: null,
    ...overrides,
  };
}

export const doneSong = (overrides: Partial<Song> = {}) =>
  makeSong({
    status: "done",
    stage: "analyse",
    progress: 100,
    title: "Naatu Song",
    duration: 200,
    phrase_count: 3,
    phrases: [
      { index: 0, start: 10, end: 14.5 },
      { index: 1, start: 15, end: 20 },
      { index: 2, start: 62, end: 70.25 },
    ],
    ...overrides,
  });

export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

type Responder = Response | Error | DOMException | ((input: string, init?: RequestInit) => Response | Promise<Response>);

/** Replaces global fetch; each call takes the next responder (the last one repeats). */
export function mockFetch(...responders: Responder[]) {
  let i = 0;
  const fn = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const r = responders[Math.min(i++, responders.length - 1)]!;
    if (typeof r === "function") return r(String(input), init);
    if (!(r instanceof Response)) throw r;
    return r.clone();
  });
  vi.stubGlobal("fetch", fn);
  return fn;
}

export function makeParody(overrides: Partial<Parody> = {}): Parody {
  return {
    parody_id: "p1",
    song_id: "abc123",
    status: "queued",
    stage: null,
    progress: 0,
    queue_position: 0,
    eta_seconds: 90,
    timings: {},
    error: null,
    download_url: null,
    ...overrides,
  };
}

export const doneParody = (overrides: Partial<Parody> = {}) =>
  makeParody({
    status: "done",
    stage: "mix",
    progress: 100,
    eta_seconds: null,
    timings: { align: 0.2, guide: 20, convert: 70, mix: 5 },
    download_url: "/api/parodies/p1/download",
    ...overrides,
  });
