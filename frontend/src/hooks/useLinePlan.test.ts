import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { doneSong, jsonResponse, mockFetch } from "../test/fixtures";
import { PLAN_DELAY_MS, useLinePlan } from "./useLinePlan";

beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => { vi.useRealTimers(); });

const wait = (ms = PLAN_DELAY_MS) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
const song = doneSong();
const line = (text: string, start: number) => ({ text, start, end: start + 2, stamped: false });
const sent = (fetch: ReturnType<typeof mockFetch>) =>
  fetch.mock.calls.map((c) => (JSON.parse(c[1]!.body as string) as { lyrics: string }).lyrics);

function setup(lyrics: string, saved = true) {
  return renderHook((p) => useLinePlan(p.song, p.lyrics, p.saved), { initialProps: { song, lyrics, saved } });
}

describe("useLinePlan", () => {
  it("asks once after a burst of typing", async () => {
    const fetch = mockFetch(jsonResponse({ lines: [line("abc", 10)] }));
    const { result, rerender } = setup("a");
    rerender({ song, lyrics: "ab", saved: true });
    rerender({ song, lyrics: "abc", saved: true });
    expect(result.current.lines).toBeNull();
    await wait();
    expect(fetch.mock.calls[0]![0]).toBe("/api/songs/abc123/plan");
    expect(sent(fetch)).toEqual(["abc"]);
    expect(result.current).toEqual({ lines: [line("abc", 10)], problem: null });
  });

  it("keeps the timings while words change, and drops them when lines or stamps do", async () => {
    mockFetch(jsonResponse({ lines: [line("a", 10)] }));
    const { result, rerender } = setup("a");
    await wait();
    rerender({ song, lyrics: "ab", saved: true });
    expect(result.current.lines).not.toBeNull();
    rerender({ song, lyrics: "ab\nc", saved: true });
    expect(result.current.lines).toBeNull();
    rerender({ song, lyrics: "[00:12] ab", saved: true });
    expect(result.current.lines).toBeNull();
  });

  it("waits for phrase edits to be saved, then asks again", async () => {
    const fetch = mockFetch(jsonResponse({ lines: [line("a", 10)] }), jsonResponse({ lines: [line("a", 11)] }));
    const { result, rerender } = setup("a");
    await wait();
    const moved = { ...song, phrases: song.phrases.map((p) => ({ ...p })) };
    rerender({ song: moved, lyrics: "a", saved: false });
    await wait();
    expect(result.current.lines).toBeNull();
    expect(fetch).toHaveBeenCalledTimes(1);
    rerender({ song: moved, lyrics: "a", saved: true });
    await wait();
    expect(result.current.lines?.[0]?.start).toBe(11);
  });

  it("ignores a late answer for an older draft", async () => {
    let answerFirst!: () => void;
    mockFetch(
      () => new Promise<Response>((resolve) => { answerFirst = () => resolve(jsonResponse({ lines: [line("a", 1)] })); }),
      jsonResponse({ lines: [line("a", 10), line("b", 15)] }),
    );
    const { result, rerender } = setup("a");
    await wait();
    rerender({ song, lyrics: "a\nb", saved: true });
    await wait();
    await act(async () => { answerFirst(); });
    expect(result.current.lines).toHaveLength(2);
  });

  it("passes on why the lyrics can't be sung", async () => {
    const detail = "Some timestamps are too close together for the lines between them.";
    mockFetch(jsonResponse({ detail }, 400));
    const { result } = setup("[00:10] a\nb\n[00:10.1] c");
    await wait();
    expect(result.current).toEqual({ lines: null, problem: detail });
  });

  it.each([404, 500])("stays quiet on a %i so the editor uses its own guess", async (status) => {
    mockFetch(jsonResponse({ detail: "no" }, status));
    const { result } = setup("a");
    await wait();
    expect(result.current).toEqual({ lines: null, problem: null });
  });

  it("doesn't ask about lyrics that can't be sent", async () => {
    const fetch = mockFetch(jsonResponse({ lines: [] }));
    const { rerender } = setup("  ");
    rerender({ song, lyrics: "[09:00] too late", saved: true });
    await wait();
    expect(fetch).not.toHaveBeenCalled();
  });
});
