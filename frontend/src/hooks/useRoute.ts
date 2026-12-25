import { useCallback, useEffect, useState } from "react";

/** Where the user is: no song yet, a song (preparing or writing lyrics), or a parody render. */
export interface Route {
  songId: string | null;
  parodyId: string | null;
  /** The takedown page, shown over whatever song or parody is open. */
  takedown: boolean;
}

export const TAKEDOWN_PAGE = "takedown";

function read(): Route {
  const params = new URLSearchParams(window.location.search);
  const songId = params.get("song");
  return { songId, parodyId: songId ? params.get("parody") : null, takedown: params.get("page") === TAKEDOWN_PAGE };
}

/**
 * Keeps the current song and parody in the address bar (?song=...&parody=...),
 * so a reload or a shared link comes back to the same screen and Back steps
 * from the result to the lyrics editor to the start. ?page=takedown is the
 * takedown page; it can be linked to directly.
 */
export function useRoute() {
  const [route, setRoute] = useState<Route>(read);

  useEffect(() => {
    const onPop = () => setRoute(read());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const go = useCallback((next: Route) => {
    const url = new URL(window.location.href);
    url.searchParams.delete("song");
    url.searchParams.delete("parody");
    url.searchParams.delete("page");
    if (next.songId) url.searchParams.set("song", next.songId);
    if (next.songId && next.parodyId) url.searchParams.set("parody", next.parodyId);
    if (next.takedown) url.searchParams.set("page", TAKEDOWN_PAGE);
    window.history.pushState(null, "", url);
    setRoute({ ...next, parodyId: next.songId ? next.parodyId : null });
  }, []);

  const openSong = useCallback((songId: string | null) => go({ songId, parodyId: null, takedown: false }), [go]);
  const openParody = useCallback(
    (parodyId: string | null) => go({ songId: read().songId, parodyId, takedown: false }),
    [go],
  );
  const openTakedown = useCallback(() => go({ ...read(), takedown: true }), [go]);
  const closeTakedown = useCallback(() => go({ ...read(), takedown: false }), [go]);

  return { ...route, openSong, openParody, openTakedown, closeTakedown };
}
