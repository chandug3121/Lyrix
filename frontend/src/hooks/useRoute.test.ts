import { act, renderHook } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { useRoute } from "./useRoute";

describe("useRoute", () => {
  it("reads song and parody from the address bar", () => {
    window.history.replaceState(null, "", "/?song=s1&parody=p1");
    const { result } = renderHook(() => useRoute());
    expect(result.current.songId).toBe("s1");
    expect(result.current.parodyId).toBe("p1");
  });

  it("ignores a parody without a song", () => {
    window.history.replaceState(null, "", "/?parody=p1");
    const { result } = renderHook(() => useRoute());
    expect(result.current).toMatchObject({ songId: null, parodyId: null });
  });

  it("opens a parody on the current song and goes back to the lyrics", () => {
    const { result } = renderHook(() => useRoute());
    act(() => result.current.openSong("s1"));
    expect(window.location.search).toBe("?song=s1");
    act(() => result.current.openParody("p1"));
    expect(window.location.search).toBe("?song=s1&parody=p1");
    expect(result.current.parodyId).toBe("p1");
    act(() => result.current.openParody(null));
    expect(window.location.search).toBe("?song=s1");
    expect(result.current.parodyId).toBeNull();
  });

  it("drops the parody when the song changes, and follows Back", () => {
    window.history.replaceState(null, "", "/?song=s1&parody=p1");
    const { result } = renderHook(() => useRoute());
    act(() => result.current.openSong(null));
    expect(window.location.search).toBe("");
    expect(result.current).toMatchObject({ songId: null, parodyId: null });

    act(() => {
      window.history.replaceState(null, "", "/?song=s1&parody=p1");
      window.dispatchEvent(new PopStateEvent("popstate"));
    });
    expect(result.current).toMatchObject({ songId: "s1", parodyId: "p1" });
  });
});
