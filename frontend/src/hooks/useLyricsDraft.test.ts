import { act, renderHook } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EMPTY_DRAFT, useLyricsDraft } from "./useLyricsDraft";

afterEach(() => window.localStorage.clear());

describe("useLyricsDraft", () => {
  it("starts empty and saves each change for the song", () => {
    const { result } = renderHook(() => useLyricsDraft("s1"));
    expect(result.current[0]).toEqual(EMPTY_DRAFT);
    act(() => result.current[1]({ lyrics: "కొత్త", pitch_shift: 1, vocal_gain_db: -2 }));
    expect(result.current[0].lyrics).toBe("కొత్త");
    expect(JSON.parse(window.localStorage.getItem("lyrix:draft:s1")!)).toEqual({ lyrics: "కొత్త", pitch_shift: 1, vocal_gain_db: -2 });
  });

  it("loads a saved draft and keeps songs apart", () => {
    window.localStorage.setItem("lyrix:draft:s1", JSON.stringify({ lyrics: "one", pitch_shift: 2 }));
    const { result, rerender } = renderHook(({ id }) => useLyricsDraft(id), { initialProps: { id: "s1" } });
    expect(result.current[0]).toEqual({ lyrics: "one", pitch_shift: 2, vocal_gain_db: 0 });
    rerender({ id: "s2" });
    expect(result.current[0]).toEqual(EMPTY_DRAFT);
  });

  it("survives broken or blocked storage", () => {
    window.localStorage.setItem("lyrix:draft:s1", "{not json");
    const { result } = renderHook(() => useLyricsDraft("s1"));
    expect(result.current[0]).toEqual(EMPTY_DRAFT);

    vi.spyOn(Storage.prototype, "setItem").mockImplementation(() => {
      throw new Error("quota");
    });
    act(() => result.current[1]({ ...EMPTY_DRAFT, lyrics: "still here" }));
    expect(result.current[0].lyrics).toBe("still here");
  });
});
