import { useEffect, useState } from "react";
import { ApiError, planLyrics } from "../api/client";
import type { Phrase, PlannedLine, Song } from "../api/types";
import { checkLyrics, sameTimings } from "../lib/lyrics";

export const PLAN_DELAY_MS = 400;

export interface ServerPlan {
  /** Where each line will be sung, in typed order; null until the server has answered for this draft. */
  lines: PlannedLine[] | null;
  /** Why these lyrics can't be sung as they are, e.g. timestamps too close together. */
  problem: string | null;
}

export const NO_PLAN: ServerPlan = { lines: null, problem: null };

interface Answer {
  songId: string;
  phrases: Phrase[];
  lyrics: string;
  plan: ServerPlan;
}

/**
 * Asks the server where each line will be sung, shortly after the last change.
 *
 * An answer is kept while only words change, since timings depend on the line
 * count, the stamps and the phrases. When the server can't say (offline, older
 * version, phrase edits not saved yet) the result is empty and the editor shows
 * its own guess.
 */
export function useLinePlan(song: Song, lyrics: string, phrasesSaved: boolean, delayMs: number = PLAN_DELAY_MS): ServerPlan {
  const [answer, setAnswer] = useState<Answer | null>(null);
  const { song_id: songId, phrases, duration } = song;
  const askable = phrasesSaved && checkLyrics(lyrics, duration) === null;

  useEffect(() => {
    if (!askable) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      let plan = NO_PLAN;
      try {
        plan = { lines: await planLyrics(songId, lyrics, controller.signal), problem: null };
      } catch (error) {
        // 400: the render would fail with this same sentence
        if (error instanceof ApiError && error.status === 400) plan = { lines: null, problem: error.message };
      }
      if (!controller.signal.aborted) setAnswer({ songId, phrases, lyrics, plan });
    }, delayMs);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [askable, songId, phrases, lyrics, delayMs]);

  const current =
    askable && answer?.songId === songId && answer.phrases === phrases && sameTimings(answer.lyrics, lyrics);
  return current ? answer.plan : NO_PLAN;
}
