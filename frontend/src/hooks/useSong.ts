import { getSong } from "../api/client";
import { isFinished, type Song } from "../api/types";
import { POLL_MS, usePolling } from "./usePolling";

export { POLL_MS };

export interface SongState {
  song: Song | null;
  /** A sentence to show. With `stopped` false it's a temporary hiccup and polling goes on. */
  error: string | null;
  /** True once polling has ended: the song is done or failed, or the server said it doesn't exist. */
  stopped: boolean;
}

const songDone = (song: Song) => isFinished(song.status);

/** Polls GET /api/songs/{id} every two seconds until the song is done or failed. */
export function useSong(songId: string | null, intervalMs: number = POLL_MS): SongState {
  const { data, error, stopped } = usePolling(songId, getSong, songDone, intervalMs);
  return { song: data, error, stopped };
}
