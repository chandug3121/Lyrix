import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { resetPhrases, savePhrases, userMessage } from "../api/client";
import type { Phrase, Song } from "../api/types";

export const SAVE_DELAY_MS = 500;

export type SaveStatus = "idle" | "saving" | "saved" | "failed";

export interface PhraseEdits {
  /** The loaded song with the user's edits applied. */
  song: Song | null;
  status: SaveStatus;
  /** A sentence to show when the last save failed. */
  error: string | null;
  /** Shows the new phrases at once and saves them shortly after the last change. */
  change: (phrases: Phrase[]) => void;
  /** Goes back to the phrases LyriX detected. */
  reset: () => void;
  /** Saves anything unsaved now. Rejects if that fails; the changes stay and can be flushed again. */
  flush: () => Promise<void>;
}

interface Edited {
  /** The song as loaded: a freshly loaded song drops the edits made to an earlier copy. */
  base: Song;
  song: Song;
  status: SaveStatus;
  error: string | null;
}

/** Work for the server. Only the newest matters: each one replaces all the phrases. */
interface Unsent {
  base: Song;
  phrases: Phrase[] | "detected";
}

export function usePhraseEdits(loaded: Song | null, delayMs: number = SAVE_DELAY_MS): PhraseEdits {
  const [edited, setEdited] = useState<Edited | null>(null);
  const unsent = useRef<Unsent | null>(null);
  const running = useRef<Promise<void> | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  /** Updates the state for `base`, unless another song is being edited by now. */
  const patch = useCallback((base: Song, next: (now: Edited) => Partial<Edited>) => {
    setEdited((prev) => (prev?.base === base ? { ...prev, ...next(prev) } : prev));
  }, []);

  const flush = useCallback((): Promise<void> => {
    clearTimeout(timer.current);
    // one request at a time, so an older save can't land after a newer one
    const send = async () => {
      while (unsent.current) {
        const work = unsent.current;
        unsent.current = null;
        const { base, phrases } = work;
        patch(base, () => ({ status: "saving", error: null }));
        try {
          const saved = await (phrases === "detected"
            ? resetPhrases(base.song_id)
            : savePhrases(base.song_id, phrases));
          if (!unsent.current) patch(base, ({ song }) => ({ status: "saved", song: { ...song, ...saved } }));
        } catch (error) {
          unsent.current ??= work;
          patch(base, () => ({ status: "failed", error: userMessage(error) }));
          throw error;
        }
      }
    };
    running.current ??= send().finally(() => {
      running.current = null;
    });
    return running.current;
  }, [patch]);

  const flushQuietly = useCallback(() => {
    flush().catch(() => {
      // shown through `error`
    });
  }, [flush]);

  const change = useCallback(
    (phrases: Phrase[]) => {
      if (!loaded) return;
      setEdited((prev) => ({
        base: loaded,
        song: { ...(prev?.base === loaded ? prev.song : loaded), phrases, phrases_edited: true },
        status: "saving",
        error: null,
      }));
      unsent.current = { base: loaded, phrases };
      clearTimeout(timer.current);
      timer.current = setTimeout(flushQuietly, delayMs);
    },
    [loaded, delayMs, flushQuietly],
  );

  const reset = useCallback(() => {
    if (!loaded) return;
    setEdited((prev) => (prev?.base === loaded ? prev : { base: loaded, song: loaded, status: "saving", error: null }));
    unsent.current = { base: loaded, phrases: "detected" };
    flushQuietly();
  }, [loaded, flushQuietly]);

  useEffect(() => () => clearTimeout(timer.current), []);

  const current = edited && edited.base === loaded ? edited : null;
  const song = current?.song ?? loaded;
  const status = current?.status ?? "idle";
  const error = current?.error ?? null;
  return useMemo(() => ({ song, status, error, change, reset, flush }), [song, status, error, change, reset, flush]);
}
