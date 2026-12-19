import { useCallback, useEffect, useState } from "react";

/** Where the user is: no song yet, a song (preparing or writing lyrics), or a parody render. */
export interface Route {
  songId: string | null;
  parodyId: string | null;
}

function read(): Route {
  const params = new URLSearchParams(window.location.search);
  const songId = params.get("song");
  return { songId, parodyId: songId ? params.get("parody") : null };
}

/**
 * Keeps the current song and parody in the address bar (?song=...&parody=...),
 * so a reload or a shared link comes back to the same screen and Back steps
 * from the result to the lyrics editor to the start.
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
    if (next.songId) url.searchParams.set("song", next.songId);
    if (next.songId && next.parodyId) url.searchParams.set("parody", next.parodyId);
    window.history.pushState(null, "", url);
    setRoute({ songId: next.songId, parodyId: next.songId ? next.parodyId : null });
  }, []);

  const openSong = useCallback((songId: string | null) => go({ songId, parodyId: null }), [go]);
  const openParody = useCallback(
    (parodyId: string | null) => go({ songId: read().songId, parodyId }),
    [go],
  );

  return { ...route, openSong, openParody };
}
