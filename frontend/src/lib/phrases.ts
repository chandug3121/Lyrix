// Moving phrase boundaries. The rules mirror backend/lyrix/stages/phrases.py:
// phrases stay in order, never overlap and keep a minimum length.

import type { Phrase, Song } from "../api/types";

export const MIN_PHRASE_SECONDS = 0.5;

export type Edge = "start" | "end";

export interface Span {
  start: number;
  end: number;
}

export function songLength(song: Song): number {
  const lastEnd = song.phrases.reduce((max, p) => Math.max(max, p.end), 0);
  return Math.max(song.duration ?? 0, lastEnd, 1);
}

const clamp = (t: number, lo: number, hi: number) => Math.min(Math.max(t, lo), hi);
const round3 = (t: number) => Math.round(t * 1000) / 1000;

/** The earliest and latest time an edge can move to. */
export function edgeLimits(phrases: readonly Phrase[], index: number, edge: Edge, length: number): [number, number] {
  const p = phrases[index]!;
  const [lo, hi] =
    edge === "start"
      ? [phrases[index - 1]?.end ?? 0, p.end - MIN_PHRASE_SECONDS]
      : [p.start + MIN_PHRASE_SECONDS, phrases[index + 1]?.start ?? length];
  // where it is now is always allowed
  return [round3(Math.min(lo, p[edge])), round3(Math.max(hi, p[edge]))];
}

/** `phrases` with one edge moved as close to `time` as the limits allow. */
export function moveEdge(phrases: readonly Phrase[], index: number, edge: Edge, time: number, length: number): Phrase[] {
  const [lo, hi] = edgeLimits(phrases, index, edge, length);
  const t = clamp(Math.round(time * 100) / 100, lo, hi);
  return phrases.map((p, i) => (i === index ? { ...p, [edge]: t } : p));
}

/** The stretch of song the editor zooms in on: the phrase with some room on both sides. */
export function editWindow(phrase: Span, length: number, room = 4): Span {
  return { start: Math.max(0, phrase.start - room), end: Math.min(length, phrase.end + room) };
}

/** False when an edge has come so close to the window's side that there's little room to go on. */
export function hasRoom(view: Span, phrase: Span, length: number, margin = 1): boolean {
  const left = view.start <= 0 || phrase.start - view.start >= margin;
  const right = view.end >= length || view.end - phrase.end >= margin;
  return left && right;
}
