import { getParody } from "../api/client";
import { isFinished, type Parody } from "../api/types";
import { POLL_MS, usePolling } from "./usePolling";

export interface ParodyState {
  parody: Parody | null;
  error: string | null;
  stopped: boolean;
}

const parodyDone = (parody: Parody) => isFinished(parody.status);

/** Polls GET /api/parodies/{id} every two seconds until the render is done or failed. */
export function useParody(parodyId: string | null, intervalMs: number = POLL_MS): ParodyState {
  const { data, error, stopped } = usePolling(parodyId, getParody, parodyDone, intervalMs);
  return { parody: data, error, stopped };
}
