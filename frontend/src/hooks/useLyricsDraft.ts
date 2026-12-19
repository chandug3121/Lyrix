import { useCallback, useState } from "react";
import type { ParodyRequest } from "../api/types";

export const EMPTY_DRAFT: ParodyRequest = { lyrics: "", pitch_shift: 0, vocal_gain_db: 0 };

const key = (songId: string) => `lyrix:draft:${songId}`;

function load(songId: string | null): ParodyRequest {
  if (!songId) return EMPTY_DRAFT;
  try {
    const raw = window.localStorage.getItem(key(songId));
    if (!raw) return EMPTY_DRAFT;
    const saved = JSON.parse(raw) as Partial<ParodyRequest>;
    return {
      lyrics: typeof saved.lyrics === "string" ? saved.lyrics : "",
      pitch_shift: typeof saved.pitch_shift === "number" ? saved.pitch_shift : 0,
      vocal_gain_db: typeof saved.vocal_gain_db === "number" ? saved.vocal_gain_db : 0,
    };
  } catch {
    return EMPTY_DRAFT; // storage blocked or a broken value
  }
}

/** The lyrics being written for a song, kept in this browser so a reload or
 * going back from a finished parody doesn't lose them. */
export function useLyricsDraft(songId: string | null): [ParodyRequest, (draft: ParodyRequest) => void] {
  const [state, setState] = useState(() => ({ songId, draft: load(songId) }));

  const setDraft = useCallback(
    (draft: ParodyRequest) => {
      setState({ songId, draft });
      if (!songId) return;
      try {
        window.localStorage.setItem(key(songId), JSON.stringify(draft));
      } catch {
        // storage full or blocked: the draft still lives in memory
      }
    },
    [songId],
  );

  // after a switch to another song, its own saved draft shows until the first edit
  return [state.songId === songId ? state.draft : load(songId), setDraft];
}
