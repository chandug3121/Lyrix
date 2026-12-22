import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { moveEdge } from "../lib/phrases";
import { doneSong, jsonResponse, mockFetch } from "../test/fixtures";
import { SAVE_DELAY_MS, usePhraseEdits } from "./usePhraseEdits";

beforeEach(() => { vi.useFakeTimers(); });
afterEach(() => { vi.useRealTimers(); });

const wait = (ms = SAVE_DELAY_MS) => act(async () => { await vi.advanceTimersByTimeAsync(ms); });
const song = doneSong();
const to = (end: number) => moveEdge(song.phrases, 0, "end", end, 200);
const echo = (_url: string, init?: RequestInit) => {
  if (init?.method === "DELETE") return jsonResponse({ phrases: song.phrases, phrases_edited: false });
  const { phrases } = JSON.parse(init!.body as string) as { phrases: object[] };
  return jsonResponse({ phrases: phrases.map((p, index) => ({ index, ...p })), phrases_edited: true });
};
const sentEnds = (fetch: ReturnType<typeof mockFetch>) =>
  fetch.mock.calls.map((c) => (c[1]!.method === "DELETE" ? "reset" : JSON.parse(c[1]!.body as string).phrases[0].end));

describe("usePhraseEdits", () => {
  it("shows a change at once and saves a burst of changes once", async () => {
    const fetch = mockFetch(echo);
    const { result } = renderHook(() => usePhraseEdits(song));
    act(() => result.current.change(to(12)));
    act(() => result.current.change(to(13)));
    expect(result.current.song!.phrases[0]!.end).toBe(13);
    expect(result.current.status).toBe("saving");
    expect(fetch).not.toHaveBeenCalled();

    await wait();
    expect(sentEnds(fetch)).toEqual([13]);
    expect(result.current.status).toBe("saved");
  });

  it("sends a change made during a save after it, and never shows the older one", async () => {
    let answer!: () => void;
    let first = true;
    const fetch = mockFetch((url, init) => {
      if (!first) return echo(url, init);
      first = false;
      return new Promise<Response>((resolve) => { answer = () => resolve(echo(url, init)); });
    });
    const { result } = renderHook(() => usePhraseEdits(song));
    act(() => result.current.change(to(12)));
    await wait();
    act(() => result.current.change(to(13)));
    await wait();
    expect(sentEnds(fetch)).toEqual([12]); // one at a time
    await act(async () => { answer(); });
    await wait(0);
    expect(sentEnds(fetch)).toEqual([12, 13]);
    expect(result.current.song!.phrases[0]!.end).toBe(13);
    expect(result.current.status).toBe("saved");
  });

  it("keeps a failed change and saves it on the next flush", async () => {
    const fetch = mockFetch(jsonResponse({ detail: "Please try later." }, 503), echo);
    const { result } = renderHook(() => usePhraseEdits(song));
    act(() => result.current.change(to(12)));
    await act(async () => { await expect(result.current.flush()).rejects.toThrow("Please try later."); });
    expect(result.current).toMatchObject({ status: "failed", error: "Please try later." });
    expect(result.current.song!.phrases[0]!.end).toBe(12);

    await act(() => result.current.flush());
    expect(sentEnds(fetch)).toEqual([12, 12]);
    expect(result.current).toMatchObject({ status: "saved", error: null });
  });

  it("reset replaces an unsaved change", async () => {
    const fetch = mockFetch(echo);
    const { result } = renderHook(() => usePhraseEdits(song));
    act(() => result.current.change(to(12)));
    act(() => result.current.reset());
    await wait();
    expect(sentEnds(fetch)).toEqual(["reset"]);
    expect(result.current.song).toMatchObject({ phrases: song.phrases, phrases_edited: false });
  });

  it("still saves for the old song after switching to another", async () => {
    const fetch = mockFetch(echo);
    const other = doneSong({ song_id: "other" });
    const { result, rerender } = renderHook(({ s }) => usePhraseEdits(s), { initialProps: { s: song } });
    act(() => result.current.change(to(12)));
    rerender({ s: other });
    expect(result.current.song).toBe(other);
    await wait();
    expect(fetch.mock.calls[0]![0]).toBe("/api/songs/abc123/phrases");
    expect(result.current).toMatchObject({ song: other, status: "idle" });
  });

  it("flush does nothing when there is nothing to save", async () => {
    const fetch = mockFetch(echo);
    const { result } = renderHook(() => usePhraseEdits(song));
    await act(() => result.current.flush());
    expect(fetch).not.toHaveBeenCalled();
  });
});
