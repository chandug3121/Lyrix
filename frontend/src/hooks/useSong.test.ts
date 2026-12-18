import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NETWORK_ERROR } from "../api/client";
import { doneSong, jsonResponse, makeSong, mockFetch } from "../test/fixtures";
import { POLL_MS, useSong } from "./useSong";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

const flush = () => act(async () => {});
const tick = () => act(async () => { await vi.advanceTimersByTimeAsync(POLL_MS); });

describe("useSong", () => {
  it("does nothing without a song id", async () => {
    const fetch = mockFetch(jsonResponse(makeSong()));
    const { result } = renderHook(() => useSong(null));
    await flush();
    expect(fetch).not.toHaveBeenCalled();
    expect(result.current).toEqual({ song: null, error: null, stopped: false });
  });

  it("polls every two seconds until the song is done", async () => {
    const fetch = mockFetch(
      jsonResponse(makeSong({ status: "queued", queue_position: 1 })),
      jsonResponse(makeSong({ status: "running", stage: "separate", progress: 50 })),
      jsonResponse(doneSong()),
    );
    const { result } = renderHook(() => useSong("abc123"));

    await flush();
    expect(result.current.song?.status).toBe("queued");
    await tick();
    expect(result.current.song?.progress).toBe(50);
    await tick();
    expect(result.current.song?.status).toBe("done");
    expect(result.current.stopped).toBe(true);

    await tick();
    await tick();
    expect(fetch).toHaveBeenCalledTimes(3);
  });

  it("stops when the song failed", async () => {
    const fetch = mockFetch(jsonResponse(makeSong({ status: "failed", error: "Too long." })));
    const { result } = renderHook(() => useSong("abc123"));
    await flush();
    await tick();
    expect(result.current.stopped).toBe(true);
    expect(result.current.song?.error).toBe("Too long.");
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("keeps polling through a network hiccup and keeps the last song", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    mockFetch(
      jsonResponse(makeSong({ status: "running", stage: "fetch", progress: 5 })),
      new TypeError("Failed to fetch"),
      jsonResponse(doneSong()),
    );
    const { result } = renderHook(() => useSong("abc123"));
    await flush();
    await tick();
    expect(result.current).toMatchObject({ error: NETWORK_ERROR, stopped: false });
    expect(result.current.song?.progress).toBe(5);
    await tick();
    expect(result.current).toMatchObject({ error: null, stopped: true });
    expect(result.current.song?.status).toBe("done");
  });

  it("stops on 404 with the server's message", async () => {
    const fetch = mockFetch(jsonResponse({ detail: "We couldn't find that song." }, 404));
    const { result } = renderHook(() => useSong("gone"));
    await flush();
    await tick();
    expect(result.current).toEqual({ song: null, error: "We couldn't find that song.", stopped: true });
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("stops polling after unmount", async () => {
    const fetch = mockFetch(jsonResponse(makeSong()));
    const { unmount } = renderHook(() => useSong("abc123"));
    await flush();
    unmount();
    await tick();
    await tick();
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it("starts fresh when the id changes", async () => {
    const fetch = mockFetch((url) => jsonResponse(makeSong({ song_id: url.split("/").pop()! })));
    const { result, rerender } = renderHook(({ id }) => useSong(id), { initialProps: { id: "one" } });
    await flush();
    expect(result.current.song?.song_id).toBe("one");
    rerender({ id: "two" });
    await flush();
    expect(result.current.song?.song_id).toBe("two");
    expect(fetch.mock.calls.map((c) => c[0])).toEqual(["/api/songs/one", "/api/songs/two"]);
  });
});
