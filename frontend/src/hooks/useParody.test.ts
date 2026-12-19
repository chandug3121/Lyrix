import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { doneParody, jsonResponse, makeParody, mockFetch } from "../test/fixtures";
import { POLL_MS } from "./usePolling";
import { useParody } from "./useParody";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

const flush = () => act(async () => {});
const tick = () => act(async () => { await vi.advanceTimersByTimeAsync(POLL_MS); });

describe("useParody", () => {
  it("polls until the parody is done", async () => {
    const fetch = mockFetch(
      jsonResponse(makeParody()),
      jsonResponse(makeParody({ status: "running", stage: "convert", progress: 60 })),
      jsonResponse(doneParody()),
    );
    const { result } = renderHook(() => useParody("p1"));
    await flush();
    expect(result.current.parody?.status).toBe("queued");
    await tick();
    expect(result.current.parody?.stage).toBe("convert");
    await tick();
    expect(result.current.stopped).toBe(true);
    await tick();
    expect(fetch).toHaveBeenCalledTimes(3);
    expect(fetch.mock.calls[0]![0]).toBe("/api/parodies/p1");
  });

  it("stops on a missing parody", async () => {
    mockFetch(jsonResponse({ detail: "We couldn't find that parody. It may have expired." }, 404));
    const { result } = renderHook(() => useParody("gone"));
    await flush();
    expect(result.current).toEqual({ parody: null, error: "We couldn't find that parody. It may have expired.", stopped: true });
  });

  it("keeps polling through a server hiccup", async () => {
    mockFetch(jsonResponse({ detail: "Oops." }, 503), jsonResponse(doneParody()));
    const { result } = renderHook(() => useParody("p1"));
    await flush();
    expect(result.current.stopped).toBe(false);
    expect(result.current.error).toBe("Oops.");
    await tick();
    expect(result.current.parody?.status).toBe("done");
    expect(result.current.error).toBeNull();
  });
});
