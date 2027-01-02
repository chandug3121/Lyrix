// Client-side reading of parody lyrics. Mirrors backend/lyrix/stages/align.py
// (`parse_lyrics`, `fit_phrases`) and the limits in api/schemas.py, so the
// editor can show problems and line timings before anything is sent. The
// server's own plan (POST /api/songs/{id}/plan) replaces these timings when it
// answers; it also knows the pauses between the singer's words.

import type { Phrase, PlannedLine } from "../api/types";

export const MAX_LYRICS_CHARS = 5000;
export const MAX_LYRIC_LINES = 200;

const TIMESTAMP = /^\s*\[(\d{1,2}):(\d{1,2}(?:\.\d+)?)\]\s*(.*)$/;

export interface LyricRow {
  /** Index of the row in the textarea (0-based, counting blank rows). */
  row: number;
  text: string;
  /** Seconds from a leading [mm:ss] stamp, or null. */
  timestamp: number | null;
  /** True when the stamp's seconds are 60 or more. */
  badStamp: boolean;
}

/** Non-blank rows of `raw`, with their optional timestamps. Stamped rows with no words are skipped, as on the server. */
export function parseLyrics(raw: string): LyricRow[] {
  const rows: LyricRow[] = [];
  raw.replace(/\r\n/g, "\n").split("\n").forEach((line, row) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    const m = TIMESTAMP.exec(trimmed);
    if (!m) {
      rows.push({ row, text: trimmed, timestamp: null, badStamp: false });
      return;
    }
    const seconds = Number(m[2]);
    const text = (m[3] ?? "").trim();
    if (text) rows.push({ row, text, timestamp: Number(m[1]) * 60 + seconds, badStamp: seconds >= 60 });
  });
  return rows;
}

/** A friendly sentence if these lyrics can't be sent, otherwise null. */
export function checkLyrics(raw: string, songLength: number | null): string | null {
  const text = raw.replace(/\r\n/g, "\n").trim();
  if (!text) return "Please type your lyrics first.";
  if (text.length > MAX_LYRICS_CHARS) {
    return `Lyrics are too long. Please keep them under ${MAX_LYRICS_CHARS} characters.`;
  }
  const rows = parseLyrics(text);
  if (rows.length === 0) return "Please enter at least one lyric line.";
  if (rows.length > MAX_LYRIC_LINES) return `Please use at most ${MAX_LYRIC_LINES} lines of lyrics.`;
  const bad = rows.find((r) => r.badStamp);
  if (bad) return `Line ${bad.row + 1}: timestamps must look like [mm:ss], with seconds under 60.`;
  if (songLength != null) {
    const late = rows.find((r) => r.timestamp != null && r.timestamp >= songLength);
    if (late) return `Line ${late.row + 1}: that timestamp is later than the end of the song.`;
  }
  return null;
}

/** 72.5 -> "[01:12.5]", the stamp format the server reads. */
export function formatStamp(seconds: number): string {
  const tenths = Math.max(0, Math.round(seconds * 10));
  const m = Math.min(99, Math.floor(tenths / 600));
  const s = (tenths - m * 600) / 10;
  return `[${m.toString().padStart(2, "0")}:${s.toFixed(1).padStart(4, "0")}]`;
}

/** Puts a stamp for `seconds` at the start of row `row`, replacing any stamp already there. */
export function stampRow(raw: string, row: number, seconds: number): string {
  const lines = raw.split("\n");
  if (row < 0 || row >= lines.length) return raw;
  const current = lines[row] ?? "";
  const m = TIMESTAMP.exec(current);
  const words = (m ? m[3] ?? "" : current).trim();
  lines[row] = words ? `${formatStamp(seconds)} ${words}` : formatStamp(seconds) + " ";
  return lines.join("\n");
}

/** Index of the textarea row that holds character `offset`. */
export function rowAt(raw: string, offset: number): number {
  return raw.slice(0, Math.max(0, offset)).split("\n").length - 1;
}

/** Same as the server's fit_phrases: merge the closest neighbours or split the longest phrase until there are `count`. */
export function fitPhrases(count: number, phrases: readonly Phrase[]): { start: number; end: number }[] {
  if (count <= 0 || phrases.length === 0) return [];
  const spans = [...phrases].sort((a, b) => a.start - b.start).map((p) => ({ start: p.start, end: p.end }));
  while (spans.length > count) {
    let k = 0;
    for (let i = 1; i < spans.length - 1; i++) {
      if (spans[i + 1]!.start - spans[i]!.end < spans[k + 1]!.start - spans[k]!.end) k = i;
    }
    spans.splice(k, 2, { start: spans[k]!.start, end: spans[k + 1]!.end });
  }
  while (spans.length < count) {
    let k = 0;
    spans.forEach((p, i) => {
      if (p.end - p.start > spans[k]!.end - spans[k]!.start) k = i;
    });
    const p = spans[k]!;
    const mid = (p.start + p.end) / 2;
    spans.splice(k, 1, { start: p.start, end: mid }, { start: mid, end: p.end });
  }
  return spans;
}

export interface LinePlan {
  row: number;
  text: string;
  /** Where the line will start, or null when only the server can tell (mixed stamped and unstamped lines). */
  start: number | null;
  /** Where it will end; only known from the server's plan. */
  end: number | null;
  stamped: boolean;
}

/**
 * The browser's own guess at where each line will be sung, for when the server
 * hasn't answered. With stamps, only stamped lines have a known start.
 */
export function planLines(raw: string, phrases: readonly Phrase[]): LinePlan[] {
  const rows = parseLyrics(raw);
  const anyStamp = rows.some((r) => r.timestamp != null);
  const fitted = anyStamp ? [] : fitPhrases(rows.length, phrases);
  return rows.map((r, i) => ({
    row: r.row,
    text: r.text,
    start: r.timestamp ?? fitted[i]?.start ?? null,
    end: null,
    stamped: r.timestamp != null,
  }));
}

/** The server's timings with the words as typed now (null if they are for other lines). */
export function applyPlan(raw: string, planned: readonly PlannedLine[]): LinePlan[] | null {
  const rows = parseLyrics(raw);
  if (rows.length !== planned.length) return null;
  return rows.map(({ row, text }, i) => {
    const { start, end, stamped } = planned[i]!;
    return { row, text, start, end, stamped };
  });
}

/** True when two drafts get the same timings: as many lines, with the same stamps. Only words differ. */
export function sameTimings(a: string, b: string): boolean {
  const stamps = (raw: string) => parseLyrics(raw).map((r) => r.timestamp);
  const [x, y] = [stamps(a), stamps(b)];
  return x.length === y.length && x.every((t, i) => t === y[i]);
}

/** One sentence about how the lines will be matched to the singer's phrases. */
export function fitSummary(raw: string, phraseCount: number): string | null {
  const rows = parseLyrics(raw);
  if (rows.length === 0) return null;
  const untimed = rows.filter((r) => r.timestamp == null).length;
  if (untimed < rows.length) {
    return untimed === 0
      ? "Every line has a timestamp, so each one starts there."
      : "Lines with a timestamp start there; the others share the phrases around them.";
  }
  if (phraseCount === 0) return "No sung phrases were found, so the lines are spread evenly over the song. Timestamps give better results.";
  if (rows.length === phraseCount) return "One line for each phrase. Nice.";
  if (rows.length < phraseCount) {
    return `${rows.length} lines for ${phraseCount} phrases: some neighbouring phrases will be joined so each line gets one.`;
  }
  return `${rows.length} lines for ${phraseCount} phrases: the longest phrases will be split in two.`;
}
