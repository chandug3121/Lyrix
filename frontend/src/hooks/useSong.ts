import { useEffect, useState } from "react";
import { ApiError, getSong, userMessage } from "../api/client";
import { isFinished, type Song } from "../api/types";

export const POLL_MS = 2000;

export interface SongState {
  song: Song | null;
  /** A sentence to show. With `stopped` false it's a temporary hiccup and polling goes on. */
  error: string | null;
  /** True once polling has ended: the song is done or failed, or the server said it doesn't exist. */
  stopped: boolean;
}

const EMPTY: SongState = { song: null, error: null, stopped: false };

function retryable(error: unknown): boolean {
  return error instanceof ApiError && (error.status === 0 || error.status >= 500);
}

/** Polls GET /api/songs/{id} every two seconds until the song is done or failed. */
export function useSong(songId: string | null, intervalMs: number = POLL_MS): SongState {
  const [state, setState] = useState<SongState>(EMPTY);

  useEffect(() => {
    setState(EMPTY);
    if (!songId) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;

    const poll = async () => {
      try {
        const song = await getSong(songId, controller.signal);
        if (controller.signal.aborted) return;
        const stopped = isFinished(song.status);
        setState({ song, error: null, stopped });
        if (!stopped) timer = setTimeout(poll, intervalMs);
      } catch (error) {
        if (controller.signal.aborted) return;
        const keepGoing = retryable(error);
        setState((prev) => ({ song: prev.song, error: userMessage(error), stopped: !keepGoing }));
        if (keepGoing) timer = setTimeout(poll, intervalMs);
      }
    };
    void poll();

    return () => {
      controller.abort();
      clearTimeout(timer);
    };
  }, [songId, intervalMs]);

  return state;
}
