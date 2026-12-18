import { useCallback, useEffect, useState } from "react";

const PARAM = "song";

function read(): string | null {
  return new URLSearchParams(window.location.search).get(PARAM);
}

/** Keeps the current song id in the address bar (?song=...), so a reload or a
 * shared link comes back to the same song, and Back returns to the start. */
export function useSongIdParam(): [string | null, (id: string | null) => void] {
  const [songId, setSongIdState] = useState<string | null>(read);

  useEffect(() => {
    const onPop = () => setSongIdState(read());
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const setSongId = useCallback((id: string | null) => {
    const url = new URL(window.location.href);
    if (id) url.searchParams.set(PARAM, id);
    else url.searchParams.delete(PARAM);
    window.history.pushState(null, "", url);
    setSongIdState(id);
  }, []);

  return [songId, setSongId];
}
